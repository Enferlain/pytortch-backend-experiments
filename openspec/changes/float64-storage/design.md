# Design

## Context

See `proposal.md` for motivation and scope. On the current baseline (`sources/cubecl` `831ada82c` + local patches, `sources/cubek` `c43230fd4` + local patches):
- `float64` is already declared in both authoritative static dtype tables (`cubecl_torch/runtime/dtypes.py::SPECS` and `cubecl_torch/native/src/ir.rs::DTYPE_FACTS`) with 8-byte itemsize, `"float"` kind, signedness `True`, 64-bit width, and `ElemType::Float(FloatKind::F64)`.
- CubeCL's CUDA C++ backend (`cubecl-cpp`) already lowers `f64` for arithmetic (`+`, `-`, `*`, `/`, `fma`, `__dmul_rn`, `__ddiv_rn`, `fmod`, `fabs`, `floor`, `ceil`, `trunc`, `rint`), comparisons, `isnan`/`isinf`, all 24 transcendentals (`exp2`, `erfc`, `erfinv`, `lgamma`, `pow`, `hypot`, `atan2`, etc.), `ReinterpretCastOp` (`double <-> int64`), `CastOp`, `AtomicFAddOp` (`red.relaxed.gpu.add.f64` / `atom.relaxed.add.f64`, supported on `sm_60+`), and warp shuffles (`__shfl_xor_sync` / `__shfl_sync`).
- CubeCL's `cubecl-tile::Welford<E, N>` is already generic over any floating-point `E: Numeric`, and CubeK's `cubek-reduce` (`ReduceRoutineProblem`, `ComposeProgram`, `ReduceElements`) already widens `F64` to `F64` and `bridge/src/composed.rs` already packs/unpacks `F64` across 2 `u32` `outer_live` words.
- `cubecl_torch` currently restricts `FLOATS`, `REDUCTION_STORAGE`, `STORAGE`, `BRIDGE_FLOATS`, `SUPPORTED_FLOATS`, `semantic.rs::FLOAT`, `effects.rs::masked/atomic_add`, `reduction/{analysis,combiner,emit}.rs`, and `inductor/legality.py` to 32-bit/16-bit floats (using `float64` only for lifted 0-d CPU `scalar_value` inputs).

## Goals / Non-Goals

**Goals:**
- Generalize existing conventional IEEE floating-point pipelines across `float32` and `float64` without duplicating `float32` code paths or redesigning the descriptor schema.
- Preserve **zero IR, CUDA, and PTX diffs** across all 336 existing non-`float64` corpus manifest cases.
- Reuse CubeK (`cubek-reduce` / `ComposeProgram` / `Welford<f64>`) directly for `float64` reductions rather than building a separate `float64` reduction runtime.
- Preserve Change B's fail-closed boundary refusing `float64 <-> float8_e4m3fn/float8_e5m2` conversions.

**Non-Goals:**
- No universal floating-point descriptor abstraction (deferred to Track B `uaj`).
- No `float64 <-> FP8` conversion lowering (`uaj.3`).
- No conflation of `4z8.8` (`float64` constants in Inductor index arithmetic / Upsample2D) into Change C's acceptance criteria.
- No changes to existing `final9` or `reference512` `float32`-specific reduction templates.

## Decisions

### Decision 1: Generalize conventional IEEE floats (`float32` + `float64`) in-place; keep `float64 <-> FP8` fail-closed

- **Choice:** Add `torch.float64` to `admission.FLOATS` (which flows into `VALUES`, `NUMBERS`, `REDUCTION_STORAGE`, `STORAGE`, `OP_RULES`, `codegen.FLOAT_BITS`), add `"float64"` to `descriptor.DTYPES`, `artifact.DTYPES`, `launch._STORAGE_DTYPE_NAMES`, `binding._buffer_alignments` (`vec_stores`), `bridge.SUPPORTED_FLOATS`, `legality.BRIDGE_FLOATS`, `plan.rs` (both pointwise and reduction vector storage lists), and `semantic.rs` (`FLOAT` = `&["float32", "float64"]`, `NUMBER`, `ANY`, `size`, `value_kind`, `validate_ops`, `validate_description`, `reciprocal` `1.0` constant). Remove the five scalar-only `float64` guards in `admission.py` (`to_dtype`, `where`, `operation_result`, `WELFORD` check, Welford `getitem` component type) and `semantic.rs` (`bitcast`/`cast`/`value`), replacing `to_dtype`'s `float64` restriction with an explicit `float64 <-> FP8` refusal.
- **Rationale:** Every conventional float op in `OP_RULES` and `VALUE_OPS` already enforces same-dtype operands (Python's `promoted()` promotes mixed `f32`/`f64` operands to `f64` via `torch.promote_types` and `get_computation_dtype(torch.float64) == torch.float64`). Extending `FLOAT` from `&["float32"]` to `&["float32", "float64"]` generalizes all ~40 float ops with zero duplication.
- **FP8 boundary:** Explicitly reject `float64 <-> FP8` in `admission.py` (`to_dtype` check), `codegen.py` (`CubeCLOps.to_dtype`), `semantic.rs` (`cast` validation), and keep CubeCL's `FpCastOp::verify` rejection unchanged.
- **0-d CPU `float64` lifted scalars:** `admission.cpu_scalar(x)` checks `x.device.type == "cpu" and x.ndim == 0 and x.dtype == torch.float64` and `scalar_input(name)` checks `V.graph.is_unspec_arg(name) and V.graph.get_dtype(name) == torch.float64`. Neither collides with CUDA `float64` storage tensors; `scalar_value` continues to emit `dtype: "float64"` and cast to compute dtype (or pass directly to `float64` ops when compute dtype is `float64`).
- **Alternative considered:** Creating a separate `DOUBLE_OP_RULES` / `DOUBLE_VALUE_OPS` table. Rejected as unnecessary duplication that violates the audit guidance.

### Decision 2: Generalize bit-level float decompositions (`signbit`, `copysign`, `nextafter`, `ldexp`, `frexp`) to 64-bit IEEE width

- **Choice:**
  - `FLOAT_BITS` already maps `torch.float64 -> torch.int64` via `dtypes.BY_NAME[f"int{bits}"]`.
  - `compute_bits(x)` uses `x.dtype` (`torch.float64 -> torch.int64`, else `torch.float32 -> torch.int32`), and `copysign` uses `x.dtype` and `FLOAT_BITS[x.dtype]` (`torch.iinfo(bits_dt)` + `to_dtype_bitcast(bits, x.dtype, bits_dt)`) so `signbit` and `copysign` operate natively on 64-bit bits for `float64` and stay byte-identical on `float32`/`float16`/`bfloat16`.
  - `nextafter` already uses `float_bits(x)` / `from_bits` / `torch.iinfo(bx.semantic_dtype)` and works for `float64` without modification.
  - `ldexp(x, n)`: for `float64`, use 64-bit musl `scalbn` (`2**1023`/`2**-1022` scaling factors, bias `1023`, shift `52`, `int64` bitcast) — or verify CubeCL's native `LdexpOp` (`ldexp(double, int)` in CUDA libdevice) against eager CUDA across subnormals, huge/tiny exponents (`i32::MIN`, `i32::MAX`), `-0.0`, `±inf`, and `NaN` (using `LdexpOp` only if 0-bit-diff with eager CUDA and zero regression on `f32`; otherwise 64-bit musl `scalbn` keeps the exact same portable bit-exact mechanism with zero `cubecl` changes).
  - `frexp(x)`: parameterize the existing musl `frexp` decomposition over `(float_dtype, bits_dtype, shift, exp_mask, bias_minus_1, mantissa_mask, half_exp_bits, subnormal_scale, subnormal_shift)` so `float32` emits identical ops (`23, 0xFF, 126, -0x7F800001, 0x3F000000, 2**64, 64`) and `float64` emits the exact 64-bit IEEE equivalent (`52, 0x7FF, 1022, ~0x7FF0_0000_0000_0000, 0x3FE0_0000_0000_0000, 2**64, 64`, `int32` exponent output).
- **Rationale:** Matches eager CUDA bit for bit on subnormals and `-0.0` (where Triton's `ldexp`/`frexp` flush subnormals) while guaranteeing 0-diff on all existing `float32`/`float16`/`bfloat16` kernels.

### Decision 3: Verify and guarantee `float64` `FMinNanOp` / `FMaxNanOp` `-0.0 < +0.0` and NaN propagation on `sm_86`

- **Choice:** On `Target::Cuda`, `cubecl-cpp` currently lowers `FMinNanOp` / `FMaxNanOp` for `f64` through `polyfills::min_nan_fallback` / `max_nan_fallback`, which calls `min(double, double)` -> PTX `min.f64` / `max.f64` plus `is_nan` selects. Empirical probing on pinned PyTorch eager CUDA and Inductor+Triton confirmed `min(+0.0, -0.0) == -0.0` and `max(-0.0, +0.0) == +0.0` in both.
- **Verification & fallback:** Group 1 will directly verify hardware `sm_86` `min.f64` / `max.f64` behavior on `(+0.0, -0.0)` and `(-0.0, +0.0)` in both orders. If `min.f64`/`max.f64` does not guarantee `-0.0 < +0.0` on `sm_86` (or if PTX leaves signed-zero ordering implementation-defined), handle `f64` signed-zero tie-breaking explicitly in `cubecl-cpp` CUDA lowering for `FMinNanOp`/`FMaxNanOp` (`f64` only, leaving `f32`/`f16`/`bf16` untouched).

### Decision 4: Native `float64` `atomic_add` (non-deterministic only)

- **Choice:** Admit `float64` alongside `float32` in `admission.py::indirect_reasons`, `codegen.py::store(..., mode="atomic_add")`, and `native/src/effects.rs::validate_region`. Keep deterministic-mode refusal (`torch.are_deterministic_algorithms_enabled()`).
- **Rationale:** CubeCL's `cubecl-cpp/src/cuda/atomic.rs` already lowers `AtomicFAddOp` on `f64` to PTX `red.relaxed.gpu.add.f64` / `atom.relaxed.add.f64`, which is hardware-native on `sm_60+` (including Ampere `sm_86`). `atomic_add` remains refused for `float16`, `bfloat16`, `fp8`, `bool`, and integers.

### Decision 5: Native and CubeK `float64` reductions (CubeK first, zero-diff on `float32`)

- **Choice:**
  - **CubeK first:** Reuse `cubek-reduce` (`CUBEK_REDUCE`, `FUSED_REDUCE`, `COMPOSED_REDUCE`) directly for uniform-accumulator `float64` reductions:
    - Add `torch.float64` to `runtime/bridge.py::SUPPORTED_FLOATS` and `"float64"` to `inductor/legality.py::BRIDGE_FLOATS` / `REDUCTION_VECTOR_DTYPES`.
    - Parameterize `inductor/codegen.py` (`reduction`, `emit_reduction`, `welford_two_pass`, ensuring `emulate_precision_casts` only applies to 16-bit floats `float16`/`bfloat16` and never downcasts `float64` to `float32`), `inductor/legality.py` (`cubek_reason`, `fused_reduce_reason`, `composed_reduce_reason`, `cubek_candidates` passing dynamic `acc_dtype`, `cubek_qualification_reason`), and `inductor/bridged.py::BridgedKernel` (`_acc_dtype` read from descriptor's reduction op and passed to both `bridge.reduce_candidates` and `bridge._prepare_reduce_raw`).
    - Relax `bridge/src/composed.rs:735` to accept `"float32"` or `"float64"` accumulators **while explicitly requiring every reduction in a `COMPOSED_REDUCE` kernel to share the same `accumulator_dtype`** (in both `legality.py::composed_reduce_reason` and `composed.rs`), because `cubek-reduce::compose::kernels` is parameterized by a single `<Acc: Numeric>`. Mixed `float32`+`float64` multi-reduction kernels therefore refuse `COMPOSED_REDUCE` cleanly without downcasting and fall back to native cooperative `emit.rs`.
  - **Native cooperative fallback & multi-reductions:**
    - Generalize `native/src/reduction/combiner.rs::Combiner` (including `welford_combine`, `compensated_add`, `identity`, `lift`, `accumulate`) to carry its accumulator float width (`F32` or `F64`), emitting `0.0`, `1.0`, `-inf`, `inf`, `f32::MAX`/`f64::MAX` in that width.
    - Generalize `native/src/reduction/analysis.rs` (buffer whitelist, `reduction` / `reduction_component` dtype rules) and `native/src/reduction/emit.rs` to allocate `shared_f32` only when any reduction uses `float32` and `shared_f64` only when any reduction uses `float64`, bind per-reduction `correction` / `private_chains` / `strided_chains` / `plane_shared` locals to each combiner's `acc_dtype`, fix `emit.rs:1459` (`let size = crate::ir::elem_bytes(dtype)?;`), and update `vector_stores` (allowing `"float64"` only when `width <= 2`). Keep `final9` and `reference512` strictly `float32`-only (`acc_dtype == "float32"`).
    - Because existing `float32` reduction descriptors emit only `shared_f32` with the exact same `Combiner` IR, all 336 existing corpus manifest cases remain bit-identical.
  - **Tuning & numerical policy:**
    - Add `torch.float64: torch.int64` to `tuning.py::BITS` (enabling exact 64-bit comparison for `max`/`min` and Welford weights).
    - Update `tuning.py::tolerances()` (`(1e-11, 1e-11)` for schema-3 `float64`, `(1e-12, 1e-12)` for pointwise `float64`) and `reduction_policy.py::TOLERANCES["torch.float64"] = (1e-11, 1e-11)`.
    - Keep `sixteen_bit_rows` and `long_float32` Welford lane-accumulator rules scoped to their respective dtypes without breaking `float64` candidate legality.

### Decision 6: 16-byte transaction ceiling for `float64` vectorization

- **Choice:** `float64` is 8 bytes, so `vector_width = 2` (`16` bytes) is the maximum legal vector width in both `inductor/legality.py` and `native/src/plan.rs` (matching `int64`). `vector_width = 4` (`32` bytes) and `vector_width = 8` (`64` bytes) are refused by the existing `width * elem_size > 16` check.
- **Note on reduction vectorization & alignment:** Enforce `elem_size * width <= 16` for `float64` per-element reduction stores too (so a mixed `float16` load + `float64` store kernel never emits a 32/64-byte `float64` vector store when `width > 2`; force scalar stores or cap `width <= 2`), and add `"float64"` to `compiler/binding.py::_buffer_alignments` (`vec_stores`) so vectorized `float64` reduction stores enforce 16-byte `TensorParam.alignment`.

## Risks / Trade-offs

- **[Risk] `min.f64`/`max.f64` signed-zero tie-breaking on `sm_86`** → Verified empirically in Group 1; if hardware `min.f64`/`max.f64` ever violates `-0.0 < +0.0`, add explicit CUDA `f64` signed-zero tie handling in `cubecl-cpp` `FMinNanOp`/`FMaxNanOp` lowering.
- **[Risk] Shared memory pressure for `float64` reductions** → `f64` doubles shared memory per accumulator (`3 * 8 = 24` bytes/thread for Welford vs `12` bytes for `f32`). At `workgroup = 256`, `256 * 24 = 6,144` bytes (well inside 48 KB static shared memory), and CubeK's `ComposeCandidate` already computes shared memory dynamically from `acc_elem.size()`.
- **[Risk] Updating existing negative tests that used `torch.float64` as a stand-in unsupported dtype** → (`test_rejections.py`, `test_contracts_effects.py`, `test_float_arithmetic.py`, `test_fused_reduce_legality.py`, `test_dtype_consistency.py`). Replace `float64` negative assertions with genuinely unsupported dtypes (e.g. `complex64`, `float8_e4m3fn` in arithmetic/reductions, `float64 <-> fp8`, `float16` accumulator) so negative-path coverage never weakens.
- **[Risk] `4z8.8` scope creep (`F.interpolate` nearest upsample)** → Keep `4z8.8` separately tracked; do not close `4z8.8` as a side effect of `4x9.11.3` without running its own SDXL Upsample2D acceptance verification.
- **[Risk] GeForce RTX 3080/3090 FP64 throughput (1:64 FP64:FP32 rate on Ampere gaming GPUs)** → Compute-bound FP64 transcendentals run at hardware 1:64 rate on both CubeCL and Triton; timing comparisons against Inductor+Triton on matched `sm_86` GPUs are still fair apples-to-apples comparisons, and bandwidth-bound `float64` pointwise/reduction kernels should match Triton's 16-byte `double2` transaction efficiency.
