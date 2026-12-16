# Proposal

## Why

`cubecl_torch` currently rejects `torch.float8_e4m3fn` and `torch.float8_e5m2` at backend selection and across descriptor, compiler, and runtime layers, blocking quantized/low-precision storage workloads and leaving our first alternative floating-point representation unqualified. Meanwhile, CubeCL's existing `CastOp` and CUDA/software FP8 lowerings unconditionally saturate `E5M2` overflow and `±inf` to `±57344.0` (`0x7b`/`0xfb`), disagreeing with PyTorch eager CUDA's `E5M2` overflow-to-infinity contract (`0x7c`/`0xfc`), while upstream Triton `3.8.0` on `sm_86` miscompiles `E5M2` NaNs to `-0.0` (`0x80`) and misrounds 124 midpoint ties.

## What Changes

- **Explicit IR conversion policy in CubeCL (`sources/cubecl`):** Introduce a dedicated, fail-closed `FpCastOp` (`cube.fp_cast`) carrying an explicit `FloatOverflowPolicyAttr` (`SaturateFinite` | `OverflowToInf`) for deterministic round-to-nearest-even (RTNE) floating-point conversions, leaving existing `CastOp` callers (Burn/CubeK) bit-identical. Ensure the policy participates in constant evaluation, CSE (`SimpleCSEPass`), simplification (`SimplifyOpsPass`), cloning, vector unrolling (`TriviallyUnrollable`, `CppUnrollPass`), IR printing/parsing, and compilation cache identity.
- **Portable FP8 software lowering via CubeCL's existing codec (`LowerMinifloatCastPass`):** Extend `f32_to_fp8_bits` (`sources/cubecl/crates/cubecl-core/src/post_processing/minifloat.rs`) with the verified `OverflowToInf` branch for `Fp8Format::E5M2` (`mag_bits >= 0x47700000` → `0x7c`), guard the subnormal `f32 -> u32` intermediate against out-of-range inputs, and lower `FpCastOp` targeting/decoding `E4M3` and `E5M2` through `LowerMinifloatCastPass` (`Fp8Container::Bytes`) as the portable baseline on local Ampere (`sm_86`) hardware. Keep `f32`-mediated source-domain boundaries explicit (no silent `float64 -> fp8` generalization) and do **not** modify `cubecl-cuda/src/runtime.rs` `emulated_conversion` registrations (coupled to `cubecl-tile`'s `PlacedByte` E4M3 NaN decoder, tracked under `uaj.1`).
- **FP8 storage, bitcast, select, constant, and conversion admission in `cubecl_torch`:**
  - Declare `float8_e4m3fn` and `float8_e5m2` static dtype facts in `runtime/dtypes.py` and `native/src/ir.rs` (`DTYPE_FACTS`), verified by complete-domain CPU-only Python/Rust parity tests.
  - Admit `float8_e4m3fn` and `float8_e5m2` as pointwise/indirect-non-atomic/RNG storage dtypes (`STORAGE`, `artifact.DTYPES`, `launch.STORAGE_DTYPES`, `descriptor.DTYPES`, `codegen.DTYPES`, `legality.POINTWISE_VECTOR_DTYPES` up to 8 lanes / 8 bytes within the 16-byte transaction limit and mandatory `TensorParam.alignment`).
  - Keep `admission.FLOATS` scoped to conventional compute floats (`float32`, `float16`, `bfloat16`), keep `PATHS["reduction"]` scoped to non-FP8 storage, keep `atomic_add` `float32`-only, and refuse FP8 arithmetic/comparisons/reductions and direct `float64 -> fp8` casts cleanly with named reasons.
  - Require explicit `"overflow"` conversion policy (`"saturate_finite"` for `float8_e4m3fn`, `"overflow_to_inf"` or `"saturate_finite"` for `float8_e5m2`) on descriptor `"cast"` ops targeting FP8; preserve exact encoded bits across storage identity (`clone`, `where(bool, fp8, fp8)`, `masked`), same-size 1-byte bitcasts (`fp8 <-> uint8/int8/other_fp8`), and policy-compliant FP8 constants (including `±inf` on `e5m2` and `-0.0`).
  - Update `inductor/tuning.py::compare()` and `exclusion()` to compare FP8 outputs bit-accurately without invoking unsupported CUDA FP8 `isinf`/`signbit` ops.
- **Reusable FP8 qualification & dual-GPU timing (`fp8_probe.py` + test suite + `coverage_inventory.py`):**
  - Build reusable qualification covering exhaustive 256-code decode/identity/bitcast, exhaustive 65,536-pattern `float16 -> fp8` and `bfloat16 -> fp8` encode against the independent `Fraction` reference codec and eager CUDA, generated `float32` midpoint/predecessor/successor/special sweeps, constant-folded vs. runtime equivalence, scalar vs. vectorized (`width = 1, 2, 4, 8`) with tail canaries and mixed-width kernels, policy-distinct casts in one kernel (CSE separation), fused low-precision round trips, direct `LoadedKernel` runtime ABI guards, and dual-GPU timing against Inductor+Triton on RTX 3080 and RTX 3090 with full provenance and honest oracle separation.

## Capabilities

### New Capabilities

- `fp8-storage`: Pointwise tensor storage, exact encoded-bit identity and bitcasts, explicit overflow-policy RTNE conversions, portable software lowering, runtime ABI validation, and reusable numerical/performance qualification for `float8_e4m3fn` and `float8_e5m2`.

### Modified Capabilities

<!-- None: existing canonical specs remain unchanged; existing non-FP8 descriptor/IR/CUDA/PTX codegen, Burn/CubeK CastOp defaults, and reduction/runtime contracts are preserved. -->

## Impact

- **CubeCL (`sources/cubecl`):** `cubecl-ir` (`FloatOverflowPolicy`, `FloatOverflowPolicyAttr`, `FpCastOp`, `Fp8Format` policy-aware host encoding, `const_eval!`, `simplify!`, `TriviallyUnrollable`), `cubecl-core` (`minifloat.rs` `LowerMinifloatCast`, `f32_to_fp8_bits`), `cubecl-cpp` (`shared/base.rs`, `shared/unary.rs`, `shared/value.rs` tests), `cubecl-opt` (CSE/SCCP/unroll unit tests). Recorded in `sources/NOTES.md`.
- **Native compiler (`cubecl_torch/native`):** `src/ir.rs` (`DTYPE_FACTS`, policy-aware FP8 constant construction), `src/semantic.rs` (FP8 value/storage/bitcast/where/masked/cast `"overflow"` validation and `FpCastOp` emission), `src/plan.rs` (1-byte FP8 pointwise vector widths `2, 4, 8`).
- **Python runtime, compiler & Inductor frontend (`cubecl_torch`):** `runtime/dtypes.py`, `runtime/artifact.py`, `runtime/launch.py`, `compiler/descriptor.py`, `inductor/admission.py`, `inductor/codegen.py`, `inductor/legality.py`, `inductor/tuning.py`, `testing/coverage_inventory.py`, `testing/fp8_probe.py`, new `testing/test_fp8_storage.py` and `testing/fp8_timing.py`, plus qualification/timing reports in `testing/results/coverage-families/`.
- **Non-goals (deferred & tracked separately):** Native `sm_89+` FP8 hardware conversion path (deferred until cloud Ada/Hopper/Blackwell testing under `uaj.3`), `emulated_conversion` tile-decoder registration audit (`uaj.1`), FP8 reductions/matmul/scaled-FP8/quantization (`uaj.2`), `float64 -> fp8` (`uaj.3` / `4x9.11.3`), and directed/stochastic rounding (`uaj.3` / `uaj.4`).
