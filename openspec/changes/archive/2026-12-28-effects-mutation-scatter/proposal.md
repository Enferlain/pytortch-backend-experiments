# Proposal: Effects — User-Visible Mutation, Extended Atomic Scatter, Masked Scatter, and In-Place Buffer Reuse

## Why

The `effects` family is the last major feature-completion gap in CubeCL's Inductor backend (`4z8.9`, `4x9.12`, `4z8.31`, plus `BackendFeature.MASKED_SCATTER_WITH_INDEX`). Today `admission.check_graph` blanket-rejects every FX graph containing an in-place op (`add_`, `mul_`, `copy_`, `out=`, `inplace=True`)—even functionalized intermediates like `rms_value.add_(1e-16)` and standard optimizers (`AdamW`, `SGD`)—while `atomic_add` is restricted to `float32`/`float64`, partial-slice/indirect stores trip the `output_numel` guard, and `BackendFeature.INPLACE_BUFFERS` / `MASKED_SCATTER_WITH_INDEX` remain disabled. Implementing these together around one unified `"read_write"` buffer contract resolves C++ `__restrict__` aliasing soundness once for both user-visible mutations and Inductor buffer reuse instead of building ad-hoc workarounds.

## What Changes

Two staged checkpoints within one coherent change:

### Checkpoint 1 — Unified `"read_write"` contract, user-visible mutation (`4z8.9`), extended scatter/atomics (`4x9.12`), and `MASKED_SCATTER_WITH_INDEX`

- **Unified `"read_write"` buffer access contract (Python + Rust + runtime):** Extend descriptor buffer access from `{"read", "write"}` to `{"read", "read_write", "write"}` in strict parameter order (`read` → `read_write` → `write`). Any buffer both read and written by one kernel collapses into a single `"read_write"` pointer parameter, avoiding CUDA `__restrict__` undefined behavior across duplicate pointer parameters while preserving `check_output_aliasing` (`i != j`) and saving `MAX_BUFFERS = 16` slots.
- **Compile-time and runtime race-freedom, injectivity, and confinement invariants:**
  - Every `load` and every `store` on a `"read_write"` buffer MUST share the exact same direct (non-indirect) index AST, all `load`s on that buffer MUST precede all `store`s in program order, and `atomic_add` is forbidden on `"read_write"` buffers. Unsafe self-overlapping mutations such as `x[1:].copy_(x[:-1])` raise `UnsupportedCubeCL` in `codegen_kernel` (allowing graceful fallback recovery) and `MalformedDescriptor` in hand-authored descriptors rather than launching a GPU data race.
  - In schema-3 reductions, an `outer`-scope `"read_write"` buffer MUST NOT be read by any `reduction`-scope (`per_element`) store closure (preventing cross-phase reloads after unit 0 writes the outer result), and any schema-3 reduction declaring a `"read_write"` buffer emits an explicit synchronization barrier (`sync(s)` / `SyncOp(Plane)`) immediately before `stores()`.
  - Runtime validation enforces both strided-layout injectivity (`layout_is_injective`, rejecting broadcast `stride == 0` with `size > 1` and internal stride overlap) AND **inter-thread coordinate injectivity + address confinement** over the active iteration domain for `"read_write"` and `"partial_write"` buffers (catching races like `index = 0` or `linear % 2` and OOB launches like `numel = 8` on a 4-element target before GPU submission).
  - Partial-slice write-only targets (`x[:, 1:].copy_(y)`, `x[:, 1:].zero_()`) declare optional `"partial_write": true` (omitted on existing pure kernels, preserving zero manifest diffs); `binding.py` skips `output_numel == kernel_numel` on `"read_write"`, `"partial_write"`, `atomic_add`, and indirect-store targets (in both schema-3 and schema-4 branches) while enforcing full `(size, stride, offset)`, storage-byte bounds, and confinement checks.
  - `artifact.repeatable` is `False` whenever RNG, `atomic_add`, `"read_write"`, `"partial_write"`, or indirect stores (including inside `masked` bodies) are present; deterministic plan selection avoids speculative mutation, `prepared()` conflicts, and VRAM-doubling scratch clones of optimizer state while achieving 16B `vector_pointwise` bandwidth on aligned direct linear `"read_write"` kernels (including `AdamW` and `F.dropout(..., inplace=True)`).
- **Remove pre-AOT mutation blanket ban (`4z8.9`):** Remove the pre-AOT mutation scan in `admission.check_graph`, canonicalize `reads`/`writes`/`outputs` through `mutation_real_name` in `fusion_allowed`, fix `supported_input_counts` for all-`"read_write"` kernels up to 16 buffers, and let AOTAutograd functionalize intermediate mutations (`rms_value.add_(1e-16)`) and lower user-visible mutations (`x.add_(1.0)`, `x[:, 1:].add_(1.0)`, `x[:, 1:].copy_(y)`, `x[:, 1:].zero_()`, `torch.add(x, y, out=z)`, `F.relu(x, inplace=True)`, `F.dropout(x, 0.25, True, inplace=True)`, `AdamW`/`SGD` steps, `x.add_(x.sum(-1, keepdim=True))`, `y.add_(x.sum(-1))`) through CubeCL. CubeK reduction bridge plans explicitly refuse both `"read_write"` and `"partial_write"` buffers and fall back to native schema-3 plans.
- **Extended `atomic_add` dtypes & non-atomic indirect stores (`4x9.12`):**
  - Extend `atomic_add` across admission, codegen, descriptor validation, and Rust lowering (`AtomicFAddOp` for `float32`/`float64`/`float16`, plus `bfloat16` capability-gated on `sm_90+` before cache lookup; `AtomicIAddOp` for `int32`/`int64` on `sm_80+`), distinguishing generated Inductor paths (`f32`/`f64`/`f16`/`i32` on `sm_86`) from Inductor's native `needs_fallback_due_to_atomic_add_limitations` extern routes (`i64`/`bool`/pre-`sm_90` `bf16`) while validating native `int64` `atomic_add` via direct descriptor tests.
  - Explicitly refuse `int8`/`int16`/`uint8`/`bool`/FP8 atomics, `bfloat16` on `cc < (9, 0)`, unsupported `scatter_reduce` modes (`prod`, `amax`, `amin`), direct or indirect `atomic_add` in reductions/RNG, and `atomic_add` under `torch.use_deterministic_algorithms(True)`. Keep all direct and indirect `atomic_add` nodes unfused (`multi-output-kernels` contract; effectful fusion stays on bead `8c8`).
  - Support partial-index non-atomic indirect stores (`index_put_(accumulate=False)`, `scatter_(reduce=None)`, and the zeroing pass of `scatter_reduce(..., reduce="sum", include_self=False)`) across all storage dtypes with PyTorch/Triton non-deterministic duplicate-destination semantics in non-deterministic mode and deterministic ATen externs / refusal under deterministic mode.
  - Align graceful-mode Pass 1 (`node_fallback.py`) with the newly admitted atomic dtypes without intercepting dtypes Inductor natively lowers to `IndexPutFallback`/`ScatterFallback`.
- **Enable `BackendFeature.MASKED_SCATTER_WITH_INDEX`:** Advertise `BackendFeature.MASKED_SCATTER_WITH_INDEX` in `CubeCLScheduling.get_backend_features`, allowing Inductor's existing `cumsum` + `ops.masked(indirect_indexing(...))` decomposition to compile on CubeCL (including empty-source all-False masks and device bounds traps on insufficient source with True masks).

### Checkpoint 2 — `BackendFeature.INPLACE_BUFFERS` (`4z8.31`)

- Map Inductor's `self.args.inplace_buffers` (`InplacedBuffer(inner_name, other_names)`, skipping `RemovedArg`, emitting `other_names[-1]` and matching its layout after `WrapperCodeGen.codegen_inplace_reuse`'s `ReuseLine`) onto the same unified `"read_write"` buffer slot contract in `CubeCLKernel.codegen_kernel` and `call_kernel`, gating unsafe layout/size-slack reuse (`can_match_buffer_size` 5% slack) cleanly.
- Advertise `BackendFeature.INPLACE_BUFFERS` and enable `inplace_buffers=True` gated by verified peak-VRAM reduction and dual-GPU performance qualification confirming no regression on CubeK-bridged reductions or corpus models.

## Capabilities

### New Capabilities

- `effects-mutation-scatter`: User-visible in-place mutations (including partial slices, `out=`, `inplace=True`, optimizer steps, and in-place reductions), race-free `"read_write"` and `"partial_write"` invariants (coordinate injectivity, address confinement, and reduction barriers), extended PTX `atomic_add` dtypes (`float32`, `float64`, `float16`, `int32`, `int64`, and `sm_90+` `bfloat16`), non-atomic indirect scatters, `BackendFeature.MASKED_SCATTER_WITH_INDEX`, and `BackendFeature.INPLACE_BUFFERS` reuse with explicit deterministic-mode and fusion boundaries.

### Modified Capabilities

- `multi-output-kernels`: Update `Descriptor buffer contract`, `Selection compares every output`, and `Single-output kernels unchanged` for `"read_write"` / `"partial_write"` buffers, zero-clone deterministic selection, and Checkpoint 2 manifest review.
- `kernel-runtime`: Extend `Contract-driven launch validation` and add dedicated read-write/partial-write/indirect-store launch validation rules (parameter aliasing across writable buffers, strided-layout injectivity, inter-thread coordinate injectivity + address confinement, and extent-guard rules).
- `narrow-integer-storage`: Update `Public int32 indexing operators and internal narrow-integer address expressions` so `atomic_add` admits `int32` and `int64` (`sm_80+`) while continuing to refuse sub-32-bit integers (`int8`, `int16`, `uint8`) and `bool`.

## Impact

- **Python compiler / runtime / Inductor:** `cubecl_torch/compiler/{descriptor,binding,build}.py`, `cubecl_torch/runtime/{artifact,validation,launch}.py`, `cubecl_torch/runtime/bridge/launch.py`, `cubecl_torch/inductor/{admission,codegen,legality,bridge_legality,tuning,compare,backend,node_fallback}.py`.
- **Native Rust compiler & bridge:** `cubecl_torch/native/src/{semantic/validate.rs,semantic/emit.rs,effects.rs,plan.rs,pointwise/physical.rs,reduction/analysis.rs,reduction/emit/mod.rs}` and `cubecl_torch/native/bridge/src/{fused.rs,composed/semantic.rs}` (explicitly refuse `"read_write"` and `"partial_write"`).
- **CubeCL / CubeK sources (`sources/`):** No patch expected — `sources/cubecl/crates/cubecl-cpp/src/cuda/atomic.rs` already lowers `AtomicFAddOp` (`f32`/`f64`/`f16`/`bf16`) and `AtomicIAddOp` (`u32`/`u64`) directly to PTX `red.relaxed.gpu.add` / `atom.relaxed.add`.
- **Tests, manifests & docs:** Existing pure-kernel manifests remain unchanged in Checkpoint 1 (0 unintended diffs); Checkpoint 2 diffs from dead-intermediate reuse are reviewed and explained before re-recording. Updates existing contrary refusal tests (`test_contracts_effects.py`, `test_narrow_integer_storage.py`, `test_node_fallback.py`, `test_graceful_fallback.py`), `docs/architecture.md`, `cubecl_torch/testing/coverage_inventory.{py,md}`, and beads `4z8.9`, `4x9.12`, `4z8.31`.

## Non-Goals

- **Deterministic scatter via sort + segmented reduce (`fm5`):** Deferred to its own change; deterministic mode continues using Inductor's existing deterministic ATen extern path (`IndexPutFallback`/`ScatterFallback`) while CubeCL refuses `atomic_add` in deterministic mode.
- **Effectful atomic/indirect fusion and richer fusion diagnostics (`8c8`):** Atomic and indirect nodes stay single-node/unfused; cross-node effect-safe fusion proofs remain separate work.
- **Unsupported atomic modes (`scatter_reduce` `prod`/`amax`/`amin`) and sub-32-bit integer atomics (`int8`/`int16`/`uint8`/`bool`):** Remain cleanly refused (handled by ATen fallback in graceful mode).
- **In-place CubeK reduction bridge execution:** CubeK bridge plans explicitly refuse `"read_write"` and `"partial_write"` buffers; if Checkpoint 2 discovers a reduction where `INPLACE_BUFFERS` would displace a faster CubeK plan, reduction in-place reuse will be gated explicitly to preserve CubeK parity rather than patching CubeK in this change.
