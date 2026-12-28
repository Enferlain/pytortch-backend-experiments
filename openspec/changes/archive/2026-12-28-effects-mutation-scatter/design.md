# Design: Effects — Mutation, Extended Atomic Scatter, Masked Scatter, and In-Place Buffer Reuse

## Context

See `proposal.md` for motivation and scope. Empirically verified codebase constraints that shape this design:

1. **CUDA `__restrict__` emission (`sources/cubecl/crates/cubecl-cpp/src/cuda/signature.rs:87-89`):** CubeCL emits `__restrict__` on every buffer pointer parameter (`!func.has_arg_attr(ctx, i, &ATTR_PEER_BINDING)`). Passing one mutated tensor as two distinct kernel parameters (`in_ptr0`, `out_ptr0`) is C++ `__restrict__` undefined behavior under NVRTC.
2. **Existing Inductor lowering behavior (verified live against pinned PyTorch 2.14.1):**
   - Intermediate mutations (`rms_value.add_(1e-16)`) are completely functionalized by AOTAutograd (`muts=[]`, `mut_real={}`); only `admission.check_graph` lines 854–875 currently block them.
   - User-visible mutations (`x.add_(1.0)`, `x[:, 1:].add_(1.0)`, `torch.add(x, y, out=z)`, `adamw_step`, `x.add_(x.sum(-1, keepdim=True))`, `F.dropout(x, 0.25, True, inplace=True)`) are functionalized by AOTAutograd with trailing `copy_` back into `arg*` (`mutation_real_name`), and Inductor fuses them so the mutated buffer appears in both `self.args.input_buffers` and `self.args.output_buffers`.
   - Aliased inputs (`fn(t, t)`) are deduplicated by AOTAutograd; unsafe reversals/transposes (`x.copy_(x.flip(0))`, `x.copy_(x.T)`) are NOT fused by Inductor (two separate kernels).
   - **Critical data-race catch:** `x[1:].copy_(x[:-1])` lowers in Inductor to **one single `SchedulerNode`** that loads `arg0_1` at `linear` and stores `arg0_1` at `linear + stride` (whereas eager PyTorch raises `RuntimeError` for overlapping input/output). Furthermore, `fallback.py:375-389` (`classify_recoverable_exception`) recovers `UnsupportedCubeCL` and intentionally does NOT recover `MalformedDescriptor`.
3. **Schema-3 reduction store ordering (`cubecl_torch/native/src/reduction/emit/combine.rs:274-330`, `mod.rs:567-574`):**
   - `stores()` emits `group(true)` (`outer` stores on `unit == 0`) BEFORE `group(false)` (`per_element` stores across all threads) with no barrier between them, rebuilding each group's dependency closure separately. An `outer`-scope `"read_write"` buffer `y` also read inside `group(false)` would reload the overwritten `y` without a barrier.
   - `independent_planes` uses warp shuffles (`shfl.sync`) without a trailing memory fence before `stores()`; partial last blocks execute with warp-uniform `valid` on `independent_planes` (`lane_outer = UnitPosY`) and lane-guarded `valid` on `coalesced_columns` (`planes == false`).
4. **Hardware-verified PTX atomic ISA (`sources/cubecl/crates/cubecl-cpp/src/cuda/atomic.rs` on `sm_86`, CUDA 13.0 NVRTC + `cuModuleLoadData`):**
   - `AtomicFAddOp` lowers `f32`, `f64`, `f16` (`.noftz` via u16 register reinterpret), and `bf16` (`.noftz`, `sm_90+` only) to `red.relaxed.gpu.add{.noftz}.{ty}` (unread) / `atom.relaxed.add{.noftz}.{ty}`.
   - `AtomicIAddOp` lowers `i32`/`u32` → `u32` and `i64`/`u64` → `u64` (`red.relaxed.gpu.add.u32` / `.u64`).
   - On `sm_86`, `f32`, `f64`, `f16`, `u32`, `u64` PTX loads cleanly; `bf16` fails with `CUDA_ERROR_INVALID_PTX (218)`.
   - Inductor's `utils.py:3531-3575` (`needs_fallback_due_to_atomic_add_limitations`) natively falls back `bfloat16` (on `cc < (9, 0)`), `int64`, and `bool` to ATen `IndexPutFallback`/`ScatterFallback`, while generating `store(..., mode="atomic_add")` for `float32`, `float64`, `float16`, `int32`, `int8`, `int16`, `uint8` (and `bfloat16` on `sm_90+`).
   - `scatter_reduce(reduce="sum", include_self=False)` (`lowering.py:5281-5295`) emits a non-atomic indirect zeroing store followed by `atomic_add`.
5. **Vector pointwise load hoisting (`cubecl_torch/native/src/pointwise/physical.rs:212-330`):** In `width > 1` `vector_pointwise`, all `load` ops are hoisted before the lane loop and all `store` ops are emitted after it. This is exact for `"read_write"` buffers iff every `load` precedes every `store`, uses `{"op": "linear"}`, and `numel <= span_elems` is proven at launch.
6. **Non-repeatable kernel tuning hazard (`tuning.py:732, 826`, `launch.py:678`):** `LoadedKernel.prepared()` refuses `artifact.repeatable == False`; cloning multi-GB AdamW state (`p, m, v`) into `scratch` during first-use tuning would spike VRAM by +100%; partial-write buffers (`x[:, 1:].copy_(y)`) would leave untouched `scratch` slices uninitialized.
7. **CubeK bridge separation (`bridged.py:90,438,594`, `fused.rs:94-97`, `composed/semantic.rs:412-415`):** Bridged kernels hardcode `repeatable=True`, omit `"partial_write"` guards, and pass separate input/output handles to CubeK's `ReduceClient` / `ComposeRoutineProblem`. Both `"read_write"` and `"partial_write"` must be explicitly refused by all CubeK bridge plans.
8. **Inductor `InplacedBuffer` protocol (`torch._inductor.codegen.common:1722-1745, 1937-1956`, `wrapper.py:4465-4477`):** `self.args.inplace_buffers` stores `InplacedBuffer(inner_name, other_names)` (and `RemovedArg` for removed entries). `WrapperCodeGen.codegen_inplace_reuse` emits `ReuseLine` (`buf_out = buf_in; del buf_in`) before `call_kernel`, so `KernelArgs.python_argdefs()` passes **`inplaced.other_names[-1]`** (NOT `other_names[0]`). Moreover, `can_match_buffer_size` allows up to 5% storage slack (`0.95 * in_size <= out_size <= in_size`).

## Goals / Non-Goals

**Goals:**
- Provide one unified `"read_write"` buffer access contract serving both Checkpoint 1 (`4z8.9` user-visible mutation) and Checkpoint 2 (`4z8.31` `INPLACE_BUFFERS`), with zero `__restrict__` UB and zero diffs on existing pure-kernel manifests in Checkpoint 1.
- Guarantee compile-time + runtime race freedom, inter-thread coordinate injectivity, and address confinement on all `"read_write"` and `"partial_write"` buffers before GPU launch.
- Achieve Triton-parity 16B vectorized performance on aligned in-place pointwise kernels (including AdamW and `F.dropout(..., inplace=True)`) without cloning mutated tensors during tuning.
- Extend `atomic_add` to `float16`, `int32`, `int64` (`sm_80+`) and `bfloat16` (`sm_90+`), support partial-index non-atomic indirect stores across all storage dtypes, and enable `BackendFeature.MASKED_SCATTER_WITH_INDEX`.
- Land Checkpoint 2 (`INPLACE_BUFFERS`) on the exact same `"read_write"` mechanism, gated on verified peak-VRAM reduction and zero reduction performance regressions.

**Non-Goals:**
- Patching `sources/cubecl` or `sources/cubek` (existing PTX atomic lowering already covers all target dtypes; CubeK bridge refuses `"read_write"` and `"partial_write"`).
- Deterministic scatter via sort + segmented reduce (`fm5`) or cross-node atomic/indirect fusion (`8c8`).
- Supporting `scatter_reduce` `prod`/`amax`/`amin` or sub-32-bit atomic adds (`int8`/`int16`/`uint8`/`bool`).

## Decisions

### Decision 1: Unified `"read_write"` buffer slot in `read` → `read_write` → `write` order

**Choice:** Extend `buffers[i]["access"]` from `{"read", "write"}` to `{"read", "read_write", "write"}` with strict canonical ordering: all `"read"` buffers first, then all `"read_write"` buffers, then all `"write"` buffers. Update `TensorParam.__post_init__` (`runtime/artifact.py:52`), `compiler/descriptor.py`, `native/src/semantic/validate.rs:14-75,491`, and `native/src/effects.rs:355-390`.

In `CubeCLKernel.codegen_kernel`, after canonicalizing `buffer_name` via `V.graph.scheduler.mutation_real_name`, compute:
- `raw_inputs` = non-removed `self.args.input_buffers`
- `raw_outputs` = non-removed `self.args.output_buffers`
- `read_write_names` = `[n for n in raw_inputs if n in raw_outputs_set]` (preserving deterministic order)
- `read_names` = `[n for n in raw_inputs if n not in read_write_set]`
- `write_names` = `[n for n in raw_outputs if n not in read_write_set]`
- `names = read_names + read_write_names + write_names`

`call_kernel` passes `names` in that exact order (one pointer per physical buffer).

**Buffer-count & fusion accounting fixes:**
- `codegen.py:1199-1205`: replace `len(self.input_names) not in self.supported_input_counts` (`0..15`) with `not (read_write_names or write_names) or len(names) > MAX_BUFFERS` so a 16-buffer all-`"read_write"` kernel is admitted cleanly.
- `admission.py::body_reasons` (`1022`) & `admission.py::fusion_allowed` (`1385-1462`): canonicalize `reads`, `writes`, and `outputs` through `V.graph.scheduler.mutation_real_name`, count unique total buffers `len((reads - writes) | outputs) <= MAX_BUFFERS`, allow `0` read-only inputs whenever `reads & outputs` is non-empty, and reject fusion of ANY node containing `atomic_add` (direct or indirect).
- `native/src/reduction/analysis.rs:146`: replace `buffers.len() < 2` with requiring at least one readable buffer (`read | read_write`) and at least one writable buffer (`write | read_write`), enabling single-buffer `"read_write"` reductions such as `x.add_(x.sum(-1, keepdim=True))`.

**Why over separate `in_ptr` + `out_ptr` with peer/no-restrict attributes:**
- Zero changes to `sources/cubecl` `__restrict__` emission (`signature.rs` stays untouched and NVRTC retains alias-free optimization across distinct parameters `i != j`).
- Conserves `MAX_BUFFERS = 16` slots (e.g., AdamW `p, g, m, v` uses 4 slots instead of 7).
- Serves Checkpoint 2 (`INPLACE_BUFFERS`) directly without a second ABI.

### Decision 2: Compile-time race-freedom, schema-3 barrier ordering, and runtime injectivity + confinement proofs

**Choice:** Enforce layered compile-time AND runtime proofs so no `"read_write"` or `"partial_write"` kernel can ever race or write OOB:

1. **Compile-time descriptor invariants** (enforced in `CubeCLKernel.codegen_kernel` raising **`UnsupportedCubeCL`** so `fallback="graceful"` recovers cleanly per `fallback.py:375-389`, AND mirrored in `compiler/descriptor.py` + `native/src/semantic/validate.rs::check_buffers` raising `MalformedDescriptor` / Rust error for hand-authored descriptors):
   - Every `"read_write"` buffer MUST be loaded at least once and stored at least once.
   - Every `load` and every `store` on a `"read_write"` buffer `b` MUST use the **exact same direct index AST** (structural equality; no `"value"` indirect leaves allowed anywhere in the index). This catches `x[1:].copy_(x[:-1])` immediately.
   - No `load` of a `"read_write"` buffer `b` may appear **after** any `store` to `b` in program order (top-level and recursively across `masked` bodies, conservatively propagating `stored_rw` across blocks).
   - `atomic_add` is forbidden on `"read_write"` buffers (only allowed on `"write"` buffers).
   - **Schema-3 reduction cross-phase rule (`check_buffers` / `reduction/analysis.rs` + `descriptor.py`):** A `"read_write"` buffer still obeys single-store-per-output, AND if an `outer`-scope `"read_write"` buffer `b` is stored in `group(true)`, NO `reduction`-scope (`per_element`) store closure may depend on `load(b)` (preventing `group(false)` from reloading `b` after unit 0 overwrites `b` in `combine.rs:274-330`).
   - **Schema-3 explicit barrier (`native/src/reduction/emit/mod.rs`):** Whenever a schema-3 descriptor contains any `"read_write"` buffer, emit an explicit synchronization barrier (`sync(s)` when `!planes`, covering `plane_shared`/`shared_tree`/`coalesced_columns`; `SyncOp(Plane)` when `planes`, covering `independent_planes` where all 32 warp lanes share identical `valid` predicate on partial last blocks) immediately before `kernel.stores(s, &ready)`. Zero codegen diff on non-`"read_write"` reduction kernels.

2. **Runtime strided-layout injectivity + inter-thread coordinate injectivity + address confinement (`runtime/validation.py`, cached per geometry key in `LoadedKernel._layout()`):**
   - **Strided-layout injectivity (`layout_is_injective(size, stride)`):** For every non-empty `"read_write"` and `"write"` tensor (`0 not in size`), ignore dims with `size <= 1`, reject any active dim (`size > 1`) with `stride == 0` (broadcast), sort active dims `(s_k, st_k)` ascending by `st_k`, and require `sum_{j < k} (s_j - 1) * st_j < st_k` for all `k >= 1`. `O(rank log rank)`, pure Python, rejects all broadcasts and internal overlaps (`as_strided((4,4),(1,1))`, `as_strided((4,4),(2,1))`).
   - **Inter-thread coordinate injectivity + address confinement (`write_indices_injective_and_confined(...)`):** For every `"read_write"` buffer AND every `"partial_write"` buffer (where `output_numel == kernel_numel` is not enforced), prove over the active iteration domain (`0 <= linear < numel` for schema 4; `0 <= outer < outer_extent` for `outer`-scope schema 3; `0 <= outer < outer_extent, 0 <= r < reduction_extent` for `reduction`-scope schema 3) that:
     1. Every store index AST evaluates in signed `int64` without overflow and stays **strictly confined** inside `[0, span_elems)` (extending `_extract_affine_terms` / `store_indices_confined_to_view` to allow non-negative constant slice offset `const_off >= 0` with `const_off + sum(coeff * hi) < span_elems` and per-dimension bounds inside the buffer's coalesced `(size, stride)` footprint). This catches OOB launches such as `numel = 8` on a 4-element linear target (including `vector_pointwise`) before GPU submission!
     2. The extracted mixed-radix coordinate terms `(divisor, mod)` bijectively cover the active iteration domain (`product(hi + 1) == domain_size` with non-overlapping radices) and map via strictly nested non-zero strides — proving no two distinct threads/coordinates map to the same memory address. This catches inter-thread races such as `index = constant(0)` or `index = linear % 2` even on contiguous storage!
   - Failure of either check raises `LaunchContractError("layout", ...)` before GPU submission (unlike periodic strided-view aliasing, where confinement failure only disables the periodic optimization).

### Decision 3: Optional `"partial_write": true`, `output_numel` guard rule, aliasing rule, and `repeatable = False`

**Choice:**
- Allow optional `"partial_write": true` on `"write"` buffers (omitted unless `true`, preserving **zero** manifest diffs on existing pure kernels; reflected as `partial_write: bool = False` on `TensorParam`). `codegen.py` sets `"partial_write": true` ONLY when a write-only mutated buffer's symbolic `sympy.prod(layout.size)` cannot be proven equal to the kernel's expected store domain (`numel` for pointwise, `outer` or `outer * r0_` for reduction), e.g., `x[:, 1:].copy_(y)` or `x[:, 1:].zero_()`.
- **Recursive scans across `masked` bodies:** Both `has_atomic_add(ops)` and `buffer_has_indirect_store(ops, buf)` recurse into `masked` `body` lists everywhere (`codegen.py:1326`, `descriptor.py:321,335`, `binding.py`, matching Rust `effects.rs:678`).
- In `compiler/binding.py` (**BOTH schema-3 lines 136–154 AND schema-4 line 158**):
  - Emit `Guard("output_numel", ...)` ONLY for plain direct full-extent `"write"` buffers (skip when `effects.get("mutation")` is true, `b["access"] == "read_write"`, `b.get("partial_write")` is true, or `buffer_has_indirect_store(ops, buf)` is true). Mandatory `(size, stride, offset)`, byte-bounds, `layout_is_injective`, and (for `"read_write"`/`"partial_write"`) `write_indices_injective_and_confined` checks guard every launch.
  - Set `artifact.repeatable = False` whenever `effects.get("rng")`, `effects.get("mutation")`, any `"read_write"` buffer, any `"partial_write"` buffer, or any indirect `store` (including inside `masked` bodies) is present.
- **Unified aliasing contract (`runtime/launch.py:275,394`, `runtime/bridge/launch.py:460`, `runtime/validation.py:919-934`):**
  - `self._outputs = tuple(i for i, p in enumerate(artifact.tensors) if p.access in ("write", "read_write"))`.
  - Any writable parameter `i` (`"write"` or `"read_write"`) sharing storage with ANY read-only parameter `j != i` (regardless of slice offset) is strictly refused (`"input_alias"`).
  - Two distinct non-empty writable parameters `i != j` (`"write"` or `"read_write"`) sharing storage are permitted **only** when their accessed byte sets are provably disjoint (via 1D flat bounding boxes or conservative periodic strided-view separation over confined zero-offset views); overlapping or unprovably disjoint writable views are refused (`"output_overlap"`).
  - `inductor/compare.py:127`: `outputs = [b for b in semantic["buffers"] if b["access"] in ("write", "read_write")]`.

### Decision 4: Zero-clone deterministic plan selection for `"read_write"` and `"partial_write"` kernels

**Choice:** Keep `effects["mutation"] == has_atomic_add(ops)` (recursive across `masked` bodies; 0 diffs on existing pure manifests). In `inductor/tuning.py`:
- `effect_bypass` stays `True` for `effects.get("mutation")` (`atomic_add`), non-reduction `indirect`, and non-explicit RNG (always `scalar_pointwise_baseline`).
- Add `read_write_or_partial = has_read_write or has_partial_write`. When `read_write_or_partial and not self.effect_bypass`:
  - **Pointwise (schema 4, composing cleanly with `pure_rng_deterministic` for `F.dropout(..., inplace=True)`):** Select deterministically via `max(plans, key=lambda p: (p.vector_width, p.units))` over legal candidates from `legality.candidates(...)` (restricting `vector_pointwise` to `workgroup == (256, 1, 1)` and `elements_per_unit == 1`). Aligned direct linear `"read_write"` kernels (`AdamW`, `x.add_(1.0)`, `F.dropout(..., inplace=True)`) select 16B `vector_pointwise` (`width=4` for `f32`, `width=8` for `f16`/`bf16`, `width=2` for `f64`) immediately with zero tuning overhead and zero `scratch` memory allocation; non-linear or misaligned kernels select `scalar_pointwise_baseline`.
  - **Reduction (schema 3):** Select deterministically via an in-band native reduction selector (reusing `welford_fallback` / `shared_tree_compensated` for long-row float32 sums / `indirect_reduction_plan` thresholds + widest legal aligned `plane_shared` vector).
  - **Dynamic cache key alignment (`inductor/legality.py:583-585`):** Append `(extent <= 128, outer >= 4, extent <= 1024, outer >= 256)` to `legality.signature(...)` for `"read_write"`/`"partial_write"` schema-3 reductions (not only `has_indirect`) so cached `_legality` / `_fast_dispatch` hits always match the deterministic selector's shape thresholds.
- **CubeK bridge exclusion (`inductor/bridge_legality.py`, `native/bridge/src/fused.rs:94-97`, `native/bridge/src/composed/semantic.rs:412-415`):** Explicitly refuse any descriptor declaring a `"read_write"` or `"partial_write"` buffer in `cubek_reduce`, `fused_reduce`, and `composed_reduce` (both Python legality and Rust bridge constructors).

### Decision 5: Extended PTX `atomic_add` dtypes, capability gating, non-atomic indirect stores, and Pass 1 alignment

**Choice:**
- **Supported `atomic_add` dtypes:**
  - `sm_80+`: `float32`, `float64`, `float16` (via `AtomicFAddOp`), `int32`, `int64` (via `AtomicIAddOp`).
  - `sm_90+`: add `bfloat16` (via `AtomicFAddOp`).
  - Refused everywhere: `int8`, `int16`, `uint8`, `bool`, `float8_e4m3fn`, `float8_e5m2`, and `bfloat16` on `cc < (9, 0)`.
- **Rust lowering (`native/src/effects.rs`):**
  - `validate_region`: admit `float32 | float64 | float16 | bfloat16 | int32 | int64` for `atomic_add` (forbidding `"read_write"` buffers).
  - `emit`: emit `AtomicFAddOp` for `float32 | float64 | float16 | bfloat16` and `AtomicIAddOp` for `int32 | int64`.
- **Capability & deterministic enforcement (frontend + compiler before cache lookup):**
  - `inductor/admission.py`: in `node_reasons`, route any node containing `atomic_add` (direct OR indirect) through atomic admission checks (refusing `atomic_add` combined with `is_reduction()` or `RNG_OPS`), gate `bfloat16` `atomic_add` on `torch.cuda.get_device_capability(node.get_device()) >= (9, 0)`, refuse `atomic_add` under `torch.are_deterministic_algorithms_enabled()`, and refuse fusing any `atomic_add` node in `fusion_allowed`.
  - `compiler/build.py:179-184`: **before cache lookup or `cubecl-stage0` invocation**, recursively inspect `semantic["ops"]` (including `masked` bodies) and reject `bfloat16` `atomic_add` when `tuple(record["capability"]) < (9, 0)` with `UnsupportedCubeCL` (never triggering `CUDA_ERROR_INVALID_PTX` or polluting the cache).
- **Inductor generated vs extern routing separation:**
  - On `sm_86`, Inductor generates `store(..., mode="atomic_add")` for `float32`, `float64`, `float16`, and `int32`, while `utils.py:3531-3575` natively routes `bfloat16` (`cc < (9, 0)`), `int64`, `bool`, and deterministic-mode scatters to ATen `IndexPutFallback`/`ScatterFallback`.
  - Therefore: test Inductor end-to-end for `f32`/`f64`/`f16`/`i32` generated `atomic_add`, test native `int64` `atomic_add` directly via `compile_descriptor` on GPU (plus any Inductor path that generates it), test `sm_86` `bf16` refusal via `compile_descriptor`, and verify `sm_90` `bf16` PTX (`red.relaxed.gpu.add.noftz.bf16`) via offline NVRTC (`compute_90`).
- **Non-atomic indirect scatter policy:**
  - `index_put_(accumulate=False)`, `scatter_(reduce=None)`, and the zeroing pass of `scatter_reduce(..., reduce="sum", include_self=False)` (`lowering.py:5281-5295`) lower to bounds-checked non-atomic indirect stores (`RequireOp` on `[0, size)`). Duplicate destinations follow PyTorch/Triton's nondeterministic race semantics in non-deterministic mode; under `torch.use_deterministic_algorithms(True)`, Inductor routes to deterministic ATen externs or raises.
- **Graceful Pass 1 alignment (`inductor/node_fallback.py:555-610`):**
  - Update `_ATOMIC_SCATTER_OP_NAMES` in `classify_pass1_node`: do NOT force `FallbackKernel` on `float16` or `int32` (or `bfloat16` when `torch.cuda.get_device_capability(inp.device) >= (9, 0)`), and do NOT force Pass 1 `FallbackKernel` on dtypes/modes that Inductor natively routes to `IndexPutFallback`/`ScatterFallback` (`bfloat16` on `cc < (9, 0)`, `int64`, `bool`, deterministic mode) so native `inductor_extern` ops are never miscounted as `node_fallback`. Keep Pass 1 pre-lowering for genuinely unsupported generated cases (`int8`/`int16`/`uint8` `atomic_add`, `scatter_reduce` `prod`/`amax`/`amin`).

### Decision 6: `BackendFeature.MASKED_SCATTER_WITH_INDEX` (Checkpoint 1)

**Choice:** Return `OrderedSet([BackendFeature.MASKED_SCATTER_WITH_INDEX])` from `CubeCLScheduling.get_backend_features(cls, device)` in Checkpoint 1.

**Why:** PyTorch's `decomposition.py:1189` and `lowering.py:5075-5086` lower `masked_scatter` into `mask.reshape(-1).cumsum(0) - 1` (`ExternKernelSchedulerNode` ATen `cumsum`) + `aten._unsafe_masked_index` (`ops.masked(mask, lambda: load(src, indirect_indexing(idx, src_numel)), other)`). CubeCL already supports `ops.masked` guarding `indirect_indexing` (`RequireOp` runs only inside the True branch, so `-1` indices on False positions and empty sources with all-False masks succeed safely, while insufficient sources on True positions trap cleanly on device).

### Decision 7: Checkpoint 2 — `BackendFeature.INPLACE_BUFFERS` (`4z8.31`)

**Choice:** Implement `INPLACE_BUFFERS` as Checkpoint 2 inside this change, reusing the exact `"read_write"` slot mechanism from Checkpoint 1 and following PyTorch 2.14.1's `InplacedBuffer` protocol (`common.py:1722-1745, 1937-1956`, `wrapper.py:4465-4477`, `scheduler.py:1651-1667`):
1. **Deduplication, `RemovedArg`, and call-argument identity (`CubeCLKernel.codegen_kernel` & `call_kernel`):**
   - Iterate `self.args.inplace_buffers.values()`, skipping `RemovedArg` entries and deduplicating chained `InplacedBuffer(inner_name, other_names)` instances (3+ chained buffers share one `InplacedBuffer`).
   - Map every logical buffer name in `inplaced.other_names` onto ONE `"read_write"` buffer slot.
   - Emit **`inplaced.other_names[-1]`** in `call_kernel` (NOT `other_names[0]`), because `WrapperCodeGen.codegen_inplace_reuse` emits `ReuseLine` (`buf_out = buf_in; del buf_in`) before the kernel call.
   - Populate the `"read_write"` slot's `(dtype, size, stride, offset)` from `inplaced.other_names[-1]` and verify exact compatibility with `inplaced.other_names[0]` (because `can_match_buffer_size` permits up to 5% storage slack between input and output sizes; gate incompatible layout/size-slack reuse before `scheduler.py:1651-1667` or refuse cleanly with `UnsupportedCubeCL` in `codegen_kernel`!).
2. **Reduction & CubeK performance gate:**
   - Advertise `BackendFeature.INPLACE_BUFFERS` in `CubeCLScheduling.get_backend_features` and qualify `inplace_buffers=True` on RTX 3080 and RTX 3090 across AdamW, pointwise chains, LayerNorm, GroupNorm, Softmax, and `var_mean`.
   - If Inductor's `decide_inplace_update` reuses an input buffer on a schema-3 reduction and displaces a faster CubeK plan onto a slower native plan, gate reduction in-place reuse explicitly (before `scheduler.py:1651-1667` / scheduler override) and record the measured evidence rather than accepting a regression.

## Risks / Trade-offs

- **[Risk] `layout_is_injective` or coordinate-injectivity rejecting an exotic valid `as_strided` layout** → A synthetic interleaved non-overlapping view whose strides are not strictly nested (e.g., `size=(3, 2), stride=(2, 3)` where `(3-1)*2 = 4 >= 3`, offsets `{0, 2, 3, 4, 5, 7}`) is conservatively rejected. **Mitigation:** Strictly nested strides cover 100% of PyTorch contiguous, transposed, permuted, sliced, narrowed, stepped, and channels-last views; conservative refusal of exotic `as_strided` layouts is safe and matches PyTorch's conservative internal-overlap checks.
- **[Risk] `InplacedBuffer` 5% size slack or reduction CubeK displacement in Checkpoint 2** → **Mitigation:** Verify layout/size agreement on `InplacedBuffer` chains before mapping to `"read_write"`, and run explicit dual-GPU timing on LayerNorm, GroupNorm, Softmax, and `var_mean` before enabling `inplace_buffers=True` by default.
- **[Risk] `bfloat16` `atomic_add` on `sm_90+` cannot be hardware-executed on this machine (`sm_86` RTX 3080/3090)** → **Mitigation:** On `sm_86`, test the negative capability gate end-to-end (admission + `compile_descriptor` refuse cleanly before cache lookup with zero `CUDA_ERROR_INVALID_PTX`), and verify `sm_90` PTX emission offline via `cubecl-stage0` + NVRTC (`--gpu-architecture=compute_90`) inspecting the emitted `red.relaxed.gpu.add.noftz.bf16` instruction.
- **[Risk] Removing pre-AOT mutation ban changes expectations in existing fallback tests** → **Mitigation:** Explicitly update contrary assertions in `test_contracts_effects.py`, `test_narrow_integer_storage.py`, `test_node_fallback.py`, and `test_graceful_fallback.py`, replacing legacy mutation/atomic fallback fixtures with truly unsupported counterparts (`x[1:].copy_(x[:-1])`, `int8` `scatter_add`, `scatter_reduce(reduce="amax")`).

## Migration Plan

1. **Checkpoint 1:** Land unified `"read_write"` + `"partial_write"` contract (including coordinate injectivity, address confinement, and schema-3 barriers) across Rust and Python, remove pre-AOT mutation ban (`4z8.9`), extend PTX `atomic_add` dtypes + partial non-atomic indirect stores (`4x9.12`), align graceful Pass 1, enable `MASKED_SCATTER_WITH_INDEX`, update legacy contrary test assertions, verify `manifest_check` (0 diffs on pure corpus regions), and run dual-GPU Triton parity timing (AdamW, `x.add_(1.0)`, `scatter_add` `f16`/`i32`/`f32`/`f64`, `masked_scatter`).
2. **Checkpoint 2:** Wire `InplacedBuffer` (`other_names[-1]`, `RemovedArg` skip, layout/size-slack gating) onto `"read_write"` (`4z8.31`), verify peak-VRAM savings and zero reduction regressions vs Triton on RTX 3080 + RTX 3090, review/explain all manifest diffs before updating the manifest, and update live docs (`docs/architecture.md`, `coverage_inventory.{py,md}`).
3. **Rollback:** Checkpoint 2 can be disabled cleanly by flipping `inplace_buffers` back to `False` without touching Checkpoint 1's unified `"read_write"` contract.
