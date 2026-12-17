# Proposal

## Why

`4x9.11` (Inductor storage dtypes beyond `float32`/`float16`/`bfloat16`, `bool`, and `int64`) has two of its three scoped changes archived: Change A (`4x9.11.1`, narrow integer storage) and Change B (`4x9.11.2`, FP8 `e4m3fn`/`e5m2` storage and conversion contracts). `float64` storage, compute, and reductions (`4x9.11.3`, Change C) is the final remaining child of `4x9.11` and the last missing item in the `dtypes` coverage family.

CubeCL (`cubecl-cpp` CUDA backend, `cubecl-tile::Welford<E, N>`) and CubeK (`cubek-reduce` `ReduceRoutineProblem` and `ComposeProgram`) already support `ElemType::Float(FloatKind::F64)` natively, and `float64` is already registered in the synchronized Python/Rust static dtype tables (`dtypes.py` / `ir.rs`). Generalizing the remaining conventional IEEE floating-point paths in `cubecl_torch` closes the entire `dtypes` family cleanly without duplicating the `float32` pipeline or prematurely designing a universal floating-point descriptor.

## What Changes

- **Storage, runtime ABI, and static dtype policy coherence**: Admit `float64` (8-byte IEEE binary64) as a first-class storage dtype across `compiler/descriptor.py`, `runtime/artifact.py`, `runtime/launch.py`, `runtime/bridge.py`, and `inductor/admission.py` (`FLOATS`, `REDUCTION_STORAGE`, `STORAGE`, `VALUES`, `NUMBERS`, `OP_RULES`), while preserving existing 0-d CPU `float64` lifted-scalar (`scalar_value`) handling and enforcing full runtime ABI guards (dtype, mandatory alignment up to 16 bytes for `vector_width = 2`, backing-storage byte span, and output aliasing).
- **Pointwise `float64` compute, bit-level float ops, conversions, and effects**:
  - Generalize `native/src/semantic.rs` (`FLOAT`, `NUMBER`, `ANY`, `VALUE_OPS`) and `inductor/codegen.py` so all admitted basic arithmetic, extrema, rounding, remainder, comparison/predicate, and 24 transcendental operations execute in native `float64` precision (`get_computation_dtype(torch.float64) == torch.float64`) without downcasting to `float32`.
  - Generalize bit-level float decompositions (`to_dtype_bitcast` `float64 <-> int64`, `signbit`, `copysign`, `nextafter`, `ldexp`, `frexp`) to 64-bit IEEE bit widths.
  - Support `to_dtype` conversions between `float64` and `float32`/`float16`/`bfloat16`/`bool`/`int8`/`int16`/`int32`/`int64`/`uint8` matching pinned PyTorch eager CUDA semantics, while keeping `float64 <-> float8_e4m3fn/float8_e5m2` explicitly refused at both Python admission/codegen and the CubeCL `FpCastOp` IR verifier.
  - Admit `float64` in `masked` regions (`native/src/effects.rs`), non-atomic indirect gather/scatter, and non-deterministic `atomic_add` (`sm_60+` hardware `red.relaxed.gpu.add.f64` / `atom.relaxed.add.f64`, still refused under deterministic mode).
  - Admit 16-byte vectorized `float64` pointwise transactions (`vector_width = 2` only; `vector_width = 4, 8` refused in both `legality.py` and `plan.rs`).
- **`float64` reductions across native cooperative plans and CubeK bridge**:
  - Generalize `native/src/reduction/{analysis.rs,combiner.rs,emit.rs}` to support `"float64"` accumulation alongside `"float32"` (preserving 0-diff IR/CUDA/PTX on all existing `float32` kernels and keeping `final9` and `reference512` strictly `float32`-only).
  - Wire `"float64"` accumulation and storage through `compiler/binding.py`, `inductor/codegen.py` (reduction/Welford paths), `inductor/legality.py`, `inductor/bridged.py`, `runtime/bridge.py`, `native/src/plan.rs` (reduction vector loads), and CubeK's reduction paths: plain `CUBEK_REDUCE` and `FUSED_REDUCE` generalize their existing `ReduceOperation::Sum`-only domain to `float64` (`vector_width = 2` max), while uniform-accumulator `COMPOSED_REDUCE` and native cooperative `emit.rs` cover `sum`, `max`, `min`, `welford_reduce`, and `welford_combine` (`COMPOSED_REDUCE` requires a uniform accumulator dtype, so mixed `float32`+`float64` multi-reductions fall back cleanly to native cooperative `emit.rs`).
  - Scope `reduction_policy.py::qualified_for_runtime` and `legality.py::cubek_qualification_reason` by numerical domain (accumulator dtype) rather than strategy alone so `float64` and mixed-accumulator reductions do not automatically inherit FP32's coarse corruption guard; add `float64` tolerances and `BITS[torch.float64] = torch.int64` exact-reduction bit comparison in `inductor/tuning.py` and `inductor/reduction_policy.py`.
- **Qualification, dual-GPU timing evidence, and coverage inventory**:
  - Add comprehensive CPU/GPU qualification separating exact-bit operations, ULP-sensitive operations, and approximate/reassociated reduction algorithms against a bounded independent higher-precision (`Fraction`/high-precision `Decimal`) oracle as well as eager CUDA and Triton, covering storage, runtime ABI, explicit and fused `float64 -> float16/bfloat16` midpoint conversion boundaries, arithmetic/transcendental/bit-level/extrema/rounding/remainder/conversion accuracy, `float64` atomics, `vector_width = 2` tail/canary equivalence, native + CubeK reductions (`sum`/`max`/`min`/`Welford<f64>` + mixed `f32`/`f64` multi-reductions), `compute-sanitizer`, and 0-diff 336-case corpus manifest check.
  - Collect dual-GPU (RTX 3080 primary, RTX 3090 confirmation) `float64` pointwise and reduction timing evidence against Inductor+Triton and update `coverage_inventory.{py,md}` to mark `float64` storage implemented (completing `4x9.11`).

## Non-Goals

- **`float64 <-> FP8` (`float8_e4m3fn`, `float8_e5m2`) conversions**: Remain fail-closed and refused to prevent double-rounding through `float32` (deferred to Track B `uaj.3`).
- **`4z8.8` (`float64` constants in Inductor index/upsample arithmetic)**: Kept separately identifiable with its own acceptance criteria (`F.interpolate` nearest upsample); Change C does not conflate `4z8.8` into `4x9.11.3`.
- **Complex types (`complex64`, `complex128`) and universal floating-point descriptor redesign**: Complex remains extern-only (`uaj.9`); existing `float32`/`float16`/`bfloat16` descriptor structure stays unchanged.
- **FP64 special functions (`4x9.4`), argmax/argmin (`4x9.8`), or `any`/`prod`/`xor_sum` (`4x9.9`)**: Out of scope for Change C.

## Capabilities

### New Capabilities

- `float64-storage`: First-class IEEE `float64` tensor storage, native 64-bit pointwise compute and bit-level ops, `float64` reductions across native cooperative and CubeK bridge paths, `float64` `atomic_add`, runtime ABI enforcement, and dual-GPU qualification.

### Modified Capabilities

<!-- Canonical spec synchronization at archive time will also update superseded FP32-only atomic_add and reduction-accumulator wording in openspec/specs/{fp8-storage,narrow-integer-storage,composed-reductions}/spec.md while keeping fp8-storage's explicit refusal of float64 <-> fp8 conversions unchanged. -->

## Impact

- **Python (`cubecl_torch/`)**: `compiler/{descriptor.py,binding.py}`, `runtime/{artifact.py,launch.py,bridge.py}`, `inductor/{admission.py,codegen.py,legality.py,bridged.py,tuning.py,reduction_policy.py}`, `testing/{test_dtype_consistency.py,test_rejections.py,test_contracts_effects.py,test_float_arithmetic.py,test_fused_reduce_legality.py,test_composed_reduce_legality.py,coverage_inventory.py,coverage_inventory.md}`, plus new `testing/test_float64_storage.py` and `testing/float64_timing.py`.
- **Rust (`cubecl_torch/native/`)**: `src/{semantic.rs,effects.rs,plan.rs,reduction/{analysis.rs,combiner.rs,emit.rs}}`, `bridge/src/{fused.rs,composed.rs}`.
- **CubeCL / CubeK (`sources/`)**: Expected zero or minimal targeted changes (only if hardware verification exposes an `f64` edge case such as `FMinNanOp`/`FMaxNanOp` `-0.0` vs `+0.0` ordering or `f64` literal/const-eval behavior).
- **Existing tests**: Negative tests that previously asserted `float64` rejection (`test_rejections.py`, `test_contracts_effects.py`, `test_float_arithmetic.py`, `test_fused_reduce_legality.py`, `test_composed_reduce_legality.py`, `test_dtype_consistency.py`) will be updated to reflect `float64` admission while retaining invalid-dtype tests using genuinely unsupported dtypes (e.g. `complex64`, `float8_e4m3fn` in arithmetic/reductions, `float64 <-> fp8`, `float16` or mixed `float32`/`float64` accumulators).
