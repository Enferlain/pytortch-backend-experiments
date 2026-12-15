# Proposal

## Why

The live 10-workload coverage inventory (`scoreboard/results/post-warm-dispatch-inventory/`, rev `d2064a72c`) shows that missing transcendental float operations (bead `4x9.3`) are the single remaining blocker preventing `moss_image` from compiling 100% of its Dynamo training region (`_Block`: 0 graph breaks, rejected solely on `sigmoid` and `tanh`), and block regions across `anima`, `sdxl`, `qwen_image21`, `krea2`, `minimax_h3`, `kohaku_moss_ops`, `wan22`, and `cosyvoice3`. Implementing all 23 remaining operations in the `transcendental` family as one coherent semantic unit establishes the first fully CubeCL-accepted real model training region (`moss_image`) and clears a pervasive coverage blocker across the entire workload suite.

## What Changes

- **Add backend-independent transcendental IR operations to `sources/cubecl`** (`cubecl-ir` and target backends):
  - Introduce a separate accuracy-defined `Exp2PreciseOp` (`math.exp2_precise`) with IEEE/libm precision and subnormal preservation, leaving existing approximate `Exp2Op` (`math.exp2`, `ex2.approx.ftz.f32` on CUDA) untouched for `cubecl-tile` callers.
  - Introduce `Log2Op` (`math.log2`), `Log10Op` (`math.log10`), `ErfcOp` (`math.erfc`), `ErfinvOp` (`math.erfinv`), and `LgammaOp` (`math.lgamma`).
  - Wire native target lowerings where the target provides matching semantics (CUDA/HIP libm for all six; Metal `log2`/`log10`; LLVM `llvm.exp2`/`llvm.log2`/`llvm.log10`; WGSL `log2`; SPIR-V `gl::Log2Op`) and explicitly decline unsupported targets with compilation errors rather than silently weakening numerical semantics (e.g., no FTZ aliasing for `Exp2PreciseOp`, no catastrophic-cancellation `1 - erf(x)` fallback for `ErfcOp`).
  - Audit constant-folded (`const_eval!`) versus runtime evaluation across all transcendental operations for signed zero, subnormals, infinities, NaNs, and domain boundaries; leave `ErfcOp`, `ErfinvOp`, and `LgammaOp` unfolded (matching `ErfOp`) so compile-time constants evaluate through target libm.
- **Admit and replay all 23 remaining transcendental operations through the shared semantic layer** (`cubecl_torch`):
  - Add the 22 descriptor value ops (`pow`, `exp2`, `expm1`, `log2`, `log10`, `log1p`, `tan`, `tanh`, `sigmoid` excluded from descriptor, `sinh`, `cosh`, `asin`, `acos`, `atan`, `atan2`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `erfinv`, `lgamma`, `hypot`) to `admission.OP_RULES` and Rust `semantic.rs` (`VALUE_OPS` + `emit_with`), automatically covering pointwise, fused, native reduction, fused reduction, composed reduction, RNG, and indirect kernels through shared replay without workload-specific special cases.
  - Update the composed-reduction compute-cost model (`native/bridge/src/composed.rs`) to account for the new transcendental ops.
  - Decompose `sigmoid(x)` in `CubeCLOps` into `div_rn(1.0, add(1.0, exp(neg(x))))` in `float32` compute, verified against both PyTorch eager CUDA (bit-for-bit agreement) and pinned Triton `tl.sigmoid` (`ex2.approx` + `div.full`).
  - Update `coverage_inventory.py` and `coverage_inventory.md` to record all 24/24 `transcendental` ops as implemented with their stated accuracy contracts.
- **Qualify accuracy, performance, and milestone model training**:
  - Record Inductor+Triton and eager CUDA references and test all 23 ops across `float32`, `float16`, and `bfloat16` (special values, signed zero, subnormals, domain boundaries, constant folding vs runtime, fused/composed reductions, `gelu`/`silu`/`softplus`, and `ldexp` with float exponents).
  - Run dual-GPU (RTX 3080 and RTX 3090) kernel timing against Inductor+Triton on representative transcendental and activation kernels.
  - Qualify **`moss_image` end-to-end forward/backward training** as a milestone integration gate with 100% CubeCL region acceptance, non-zero generated CubeCL kernel counts, gradient parity against eager/Triton, and GIL-off execution.
  - Run and commit a fresh 10-workload coverage inventory (`cubecl_torch/testing/results/`) preserving full rejection reasons, accepted region counts, and generated kernel counts.

## Capabilities

### New Capabilities
- `float-transcendental`: Accuracy, special-value, constant-folding, portability/refusal, admission/replay, kernel-performance, and MOSS Image milestone integration requirements for the 23 newly supported transcendental float math operations (`pow`, `exp2`, `expm1`, `log2`, `log10`, `log1p`, `tan`, `tanh`, `sigmoid`, `sinh`, `cosh`, `asin`, `acos`, `atan`, `atan2`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `erfinv`, `lgamma`, `hypot`), completing the 24-op transcendental family alongside existing `log` in `float-arithmetic`.

### Modified Capabilities
- `float-sign-exponent`: Update the `Scaling by a power of two` (`ldexp`) `Non-integer exponent` scenario now that `pow`/`exp2` are supported and `torch.ldexp(x, n)` with a float exponent compiles instead of being rejected naming `pow`.

## Impact

- **CubeCL (`sources/cubecl`)**: `cubecl-ir` (`dialect/math.rs`), `cubecl-cpp` (`shared/unary.rs`, `cuda/unary.rs`, `hip/unary.rs`), `cubecl-llvm` (`shared/to_llvm/math.rs`), `cubecl-wgpu` (`compiler/wgsl/ops/math.rs`), `cubecl-spirv` (`ops/math.rs`), and `sources/NOTES.md`. Existing `Exp2Op` and all existing 336 manifest kernels remain untouched.
- **CubeCL PyTorch backend (`cubecl_torch`)**: `inductor/admission.py`, `inductor/codegen.py`, `native/src/semantic.rs`, `native/bridge/src/composed.rs`, `testing/coverage_inventory.{py,md}`, `testing/test_float_sign_exponent.py`, new transcendental reference/test/timing modules, and committed qualification/inventory artifacts under `cubecl_torch/testing/results/`.
- **Explicit non-goals (out of scope)**:
  - `float64` storage or arithmetic (`4x9.11`).
  - Complex dtype inputs/ops (`4z8.24`).
  - In-place mutation (`4z8.9`), multi-dim reductions (`4z8.7`), online softmax reductions (`4x9.10`), or special functions (`4x9.4`: Bessel, `erfcx`, `digamma`, etc.).
  - Host dispatch / Python launcher overhead optimization (`eza`).
  - Wan 2.2 first-use `tuning.py:compare()` failure investigation (tracked separately on bead `zf1`).
