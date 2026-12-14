# Design

## Context

See `proposal.md` for motivation and scope, and `specs/float-transcendental/spec.md` and `specs/float-sign-exponent/spec.md` for behavioral contracts.

Current state across the stack:
- **`sources/cubecl`**: `cubecl-ir` (`dialect/math.rs`) and `cubecl-cpp` (`shared/unary.rs`, `shared/binary.rs`) already define 16 of the 23 missing ops (`PowfOp`, `Expm1Op`, `Log1pOp`, `TanOp`, `TanhOp`, `SinhOp`, `CoshOp`, `ArcSinOp`, `ArcCosOp`, `ArcTanOp`, `ArcTan2Op`, `ArcSinhOp`, `ArcCoshOp`, `ArcTanhOp`, `ErfOp`, `HypotOp`), lowering to CUDA/HIP libm on `f32`/`f64` with `no_half`. `Exp2Op` lowers on CUDA `f32` to inline `ex2.approx.ftz.f32` (flushing subnormals for `cubecl-tile` online softmax). Five ops (`log2`, `log10`, `erfc`, `erfinv`, `lgamma`) do not exist in `cubecl-ir`.
- **CUDA 13.0 NVRTC verification**: All 22 C++ device math functions (`exp2`, `expm1`, `log2`, `log10`, `log1p`, `tan`, `tanh`, `sinh`, `cosh`, `asin`, `acos`, `atan`, `atan2`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `erfinv`, `lgamma`, `pow`, `hypot`) compile cleanly in PyTorch's CUDA 13.0 NVRTC with zero extra headers, and produce byte-identical PTX under `--prec-div=false` and `--prec-div=true`.
- **`cubecl_torch`**: All kernel classes (pointwise, fused, native/fused/composed reductions, RNG, indirect) share `inductor/admission.py` (`OP_RULES`), `inductor/codegen.py` (`CubeCLOps`), and Rust `native/src/semantic.rs` (`VALUE_OPS`, `emit_with`). `cubecl_torch` widens `float16` and `bfloat16` loads to `float32` compute and rounds once at store, matching Inductor+Triton's `@maybe_upcast_float32()` contract.

## Goals / Non-Goals

**Goals:**
- Provide clean, backend-independent IR ops in `sources/cubecl` with accurate target lowerings and explicit compilation refusal on unsupported targets.
- Route all 23 remaining transcendental ops through the single shared semantic admission and replay path so every kernel class gets them uniformly.
- Guarantee verified numerical contracts against both PyTorch eager CUDA and pinned Inductor+Triton, including constant folding vs runtime evaluation.
- Reach 100% CubeCL acceptance and qualified forward/backward execution on `moss_image`, and record a fresh 10-workload coverage inventory.

**Non-Goals:**
- Changing approximate `Exp2Op` (`math.exp2`), tile softmax, or any existing manifest kernel.
- Implementing `float64` arithmetic/storage (`4x9.11`), complex dtypes (`4z8.24`), mutation (`4z8.9`), multi-dim reductions (`4z8.7`), online softmax (`4x9.10`), special functions (`4x9.4`), or host dispatch optimization (`eza`).
- Investigating the unrelated Wan 2.2 first-use `tuning.py:compare()` failure (tracked separately on bead `zf1`).

## Decisions

### 1. Separate accuracy-defined `Exp2PreciseOp` (`math.exp2_precise`) preserving `Exp2Op`

- **Decision:** Add `pure_unop!("math.exp2_precise", Exp2PreciseOp)` alongside existing `Exp2Op` (`math.exp2`), rather than changing `Exp2Op` or adding a mode attribute to it.
- **Rationale:** `Exp2Op` is documented in `cubecl-ir` as hardware-precision `2^x` that may flush subnormals (`ex2.approx.ftz.f32` on CUDA), which `cubecl-tile` online softmax relies on for performance. Introducing a distinct accuracy-defined op mirrors our established `FMulRnOp`/`FDivRnOp` pattern (`math.f_mul_rn`/`math.f_div_rn`), keeps all 336 recorded manifest kernels byte-identical, and lets every backend opt in only when it can satisfy subnormal-preserving IEEE-class `2^x` semantics.
- **Alternatives considered:** Changing `Exp2Op` globally (breaks `cubecl-tile` softmax perf and manifest) or using `FastMath` flags (not plumbed through `cubecl-cpp` unary lowering and easy to drop across rewrites).

### 2. Backend-independent IR ops and per-target lowering vs explicit refusal

Add six backend-independent ops to `sources/cubecl/crates/cubecl-ir/src/dialect/math.rs`:
`Exp2PreciseOp` (`math.exp2_precise`), `Log2Op` (`math.log2`), `Log10Op` (`math.log10`), `ErfcOp` (`math.erfc`), `ErfinvOp` (`math.erfinv`), and `LgammaOp` (`math.lgamma`).

Per-target lowering matrix:

| IR op | CUDA (`cubecl-cpp`) | HIP (`cubecl-cpp`) | Metal (`cubecl-cpp`) | LLVM (`cubecl-llvm`) | WGSL (`cubecl-wgpu`) | SPIR-V (`cubecl-spirv`) |
| --- | --- | --- | --- | --- | --- | --- |
| `Exp2PreciseOp` | `exp2(x)` (`no_half`, CUDA libm) | `exp2(x)` (`no_half`, OCML) | Explicit refusal | `llvm.exp2` (libm) | Explicit refusal | Explicit refusal |
| `Log2Op` | `log2(x)` (`no_half`) | `log2(x)` (`no_half`) | `log2(x)` (`no_half`, native MSL) | `llvm.log2` | `log2(x)` (native WGSL) | `gl::Log2Op` (native GLSL.std.450) |
| `Log10Op` | `log10(x)` (`no_half`) | `log10(x)` (`no_half`) | `log10(x)` (`no_half`, native MSL) | `llvm.log10` | Explicit refusal | Explicit refusal |
| `ErfcOp` | `erfc(x)` (`no_half`, CUDA libm) | `erfc(x)` (`no_half`, OCML) | Explicit refusal | Explicit refusal | Explicit refusal | Explicit refusal |
| `ErfinvOp` | `erfinv(x)` (`no_half`, CUDA libm) | `erfinv(x)` (`no_half`, OCML) | Explicit refusal | Explicit refusal | Explicit refusal | Explicit refusal |
| `LgammaOp` | `lgamma(x)` (`no_half`, CUDA libm) | `lgamma(x)` (`no_half`, OCML) | Explicit refusal | Explicit refusal | Explicit refusal | Explicit refusal |

- **Refusal mechanism:** In `cubecl-cpp`, register `Exp2PreciseOp`, `ErfcOp`, `ErfinvOp`, and `LgammaOp` with target-specific `cuda_op_with_out!` and `hip_op_with_out!` (plus `unrolling!` and `no_half!`) instead of `shared_op_with_out!`, so `Target::Metal` cleanly returns `Err(CompilationError::UnsupportedOperation(...))` instead of panicking or emitting invalid MSL. Register `Log2Op` and `Log10Op` with `function!(..., no_half)` because CUDA, HIP, and Metal all provide native `log2`/`log10`. In `cubecl-wgpu`, `cubecl-spirv`, and `cubecl-llvm`, omit `ToWgsl`/`ToSpirvDialectOp`/`ToLLVMDialect`/`LowerOp` for unsupported ops so compilation fails explicitly with an unsupported-operation error.
- **Why decline rather than polyfill weak approximations:** WGSL/SPIR-V `exp2` permits FTZ and `3 + 2|x|` ULP error; naive `log2(x) * log10(2)` loses accuracy on exact powers of 10; naive `1 - erf(x)` suffers catastrophic cancellation for `erfc(x)` at `x > 2`; and `erfinv`/`lgamma` require carefully qualified piecewise rational approximations with full pole/domain testing. Explicit refusal preserves semantic integrity until a target gets a verified native or qualified polyfill.
- **Implemented lowerings vs hardware-qualified implementations:** Only CUDA 13.0 (`cubecl-cpp` `Target::Cuda`) is numerically hardware-qualified in this change. HIP (`cubecl-cpp`), Metal (`log2`/`log10`), LLVM (`llvm.exp2`/`llvm.log2`/`llvm.log10` — note LLVM currently maps both `Exp2Op` and `Exp2PreciseOp` to `llvm.exp2`, so subnormal preservation through LLVM target codegen remains unverified), WGSL (`log2`, where the WGSL specification permits subnormal flushing), and SPIR-V (`gl::Log2Op`) are implemented backend lowerings that remain **hardware-unqualified** until explicitly tested on those targets.
- **Note on `TanhOp`:** `cubecl-cpp`'s `cuda/unary.rs` `fast_tanh` lowering (`htanh`/`h2tanh`) applies only when `op.get_result(ctx).is_half(ctx)`. Because `cubecl_torch` computes transcendentals in `float32`, `TanhOp` always emits CUDA `tanh(float)` (`__nv_tanhf`).

### 3. Sigmoid decomposition verified against pinned Triton and eager CUDA

- **Empirical audit of pinned Triton 3.8.0 (`tl.sigmoid`):** Inspected PTX of `triton.language.standard.sigmoid` (`1 / (1 + math.exp(-x))`) on RTX 3080:
  - Emits `mul.f32(-x, -log2(e))`, `ex2.approx.f32`, `add.f32(..., 1.0)`, `div.full.f32(1.0, ...)`.
  - Over 100,001 points in `[-90, 90]` (where `f64` is nonzero): pinned Triton gets 48,024 exact `f64` matches and 42,573 points with `> 1 ULP` error (reaching 8 ULP at `x = -88`).
  - CubeCL with `truediv(1.0, add(1.0, exp(neg(x))))` (`expf` + `div.full`) gets 74,780 exact matches and 1,578 `> 1 ULP` points (7,860 1-ULP diffs vs eager).
  - PyTorch eager CUDA `torch.sigmoid(x)` computes `1.0f / (1.0f + expf(-x))` with IEEE `div.rn` (75,854 exact `f64` matches; zero `> 1 ULP` points in the normal range `[-88.72, 90]`, with `1,298` points in `(-89.4, -88.72]` where `expf(-x)` overflows to `+inf`).
- **Decision:** Decompose `CubeCLOps.sigmoid(x)` into `div_rn(1.0, add(1.0, exp(neg(x))))` in `float32` compute (with `float16`/`bfloat16` widening via `V.kernel.operation` and rounding once at store).
- **Rationale:** Matches PyTorch eager CUDA **bit for bit** on every tested `f32`/`f16`/`bf16` input under both default and `division_rounding` modes, strictly beats pinned Triton's accuracy against `float64` truth, requires zero new IR or descriptor ops, and flows automatically through pointwise, fused, and composed reduction kernels. `div.rn` adds only ~4 scalar instructions on top of `expf` (~18 instructions), which is hidden by memory bandwidth on pointwise `sigmoid`/`silu` (verified by dual-GPU timing in Group 3).
- **Alternatives considered:** Using `truediv` (`div.full`) — saves ~4 scalar instructions but introduces 7,860 1-ULP diffs vs eager and 280 `> 1 ULP` points in the normal range. Using `ex2.approx` — would replicate Triton's 8-ULP error.

### 4. Constant-folding (`const_eval!`) vs runtime evaluation audit

- **Empirical audit:** Compared host glibc `libm` `f32` (called by Rust `f32::*` in `cubecl-ir` `const_eval!`) against PyTorch eager CUDA 13.0 across 26 unary specials (`±NaN`, `±inf`, `±1e38`, `±100`, `±2.5`, `±2.0`, `±1.5`, `±1.0`, `±0.5`, `±1e-6`, `±smallest_normal`, `±smallest_subnormal`, `±0.0`) and 225 binary special pairs (`pow`, `atan2`, `hypot`).
  - **Result:** 100% bit-for-bit agreement on every signed zero, subnormal, infinity, NaN class, domain boundary, and branch cut; finite differences are strictly `<= 1 ULP` (glibc is correctly rounded `0.5 ULP`, CUDA libm is `1-2 ULP`).
- **Decision:**
  - Add `const_eval!` for `Exp2PreciseOp` (`inp.exp2()`), `Log2Op` (`inp.log2()`), and `Log10Op` (`inp.log10()`), matching `ExpOp`/`LogOp`/`Log1pOp`/`Expm1Op`.
  - Omit `const_eval!` for `ErfcOp`, `ErfinvOp`, and `LgammaOp` (matching existing `ErfOp` in `math.rs:208`) because Rust `std` lacks them; constant operands evaluate at runtime through CUDA/HIP libm with zero fold-vs-runtime divergence.
  - Keep existing `const_eval!` on the 16 pre-existing ops and qualify constant-vs-runtime agreement in both Rust `cubecl-ir` tests and CUDA end-to-end tests.

### 5. Shared semantic admission, replay, `pow` typing, and composed-reduction cost

- **Admission (`cubecl_torch/inductor/admission.py`):** Add all 23 op names to `OP_RULES` typed as `ARITHMETIC` (`FLOATS -> "same"`, rejecting integer/bool with an explicit reason; `float64` is already rejected at storage/constant/cast boundaries). Note Inductor's `lowering.py:7622-7667` already lowers integer `pow` via `pow_recursive` or ATen fallbacks and `pow(2, float)` via `exp2`, so float `pow` reaches `ops.pow` while any stray non-float `pow` is cleanly rejected.
- **Descriptor compiler (`cubecl_torch/native/src/semantic.rs`):** Add the 22 descriptor ops (`pow`, `exp2`, `expm1`, `log2`, `log10`, `log1p`, `tan`, `tanh`, `sinh`, `cosh`, `asin`, `acos`, `atan`, `atan2`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `erfinv`, `lgamma`, `hypot`) to `VALUE_OPS` (all `FLOAT` compute, arity 1 except `pow`/`atan2`/`hypot` arity 2) and `emit_with` (`"exp2"` -> `Exp2PreciseOp`, `"pow"` -> `PowfOp`, `"atan2"` -> `ArcTan2Op`, etc.). Because `cubecl_torch/native/bridge` replays value ops via `cubecl_stage0::replay`, fused and composed reductions support all 23 ops automatically without special casing.
- **Composed-reduction cost model (`cubecl_torch/native/bridge/src/composed.rs`):** Update `stage_compute_cost` (`composed.rs:1019`) so all transcendental ops carry compute weight `4`, keeping `HeldRow` vs `Streaming` recomputation estimates accurate when transcendentals appear in reduction prologues.

### 6. Reference comparison contract against eager CUDA and pinned Triton

- **Empirical audit of eager CUDA vs pinned Triton 3.8.0:**
  - Triton's bundled `libdevice.10.bc` runs with FTZ enabled, flushing subnormals to zero for `expm1`, `log1p`, `tan`, `tanh`, `sinh`, `asin`, `asinh`, `atanh`, `erf`, turning `lgamma(±2^-149)` from `103.28` into `+inf`, and turning `pow(2^-149, 0.5)` from `3.74e-23` into `7.67e-20` (2048× error).
  - Triton also differs by 1 ULP on `acos`, `asinh`, `acosh`, `erf`, `atan2`, `hypot`, and up to 8 ULP on `sigmoid`.
  - Meanwhile, Inductor's `_cuda_atanf` workaround exists specifically to match CUDA's `atanf`, which our CUDA 13.0 NVRTC `atan(float)` emits directly.
- **Decision:** Follow the established `float-sign-exponent` / `float-arithmetic` pattern (`transcendental_reference.py` recording both Inductor+Triton and eager CUDA outputs into a committed reference `.pt` or deterministic reference module):
  - Assert bit-for-bit agreement with eager CUDA across all 23 ops (including subnormals and `sigmoid`), except where `NaN` payloads/half-precision canonicalization are left open.
  - Assert paired finite accuracy against `float64` truth matches or beats Inductor+Triton (with zero tolerance margin), explicitly recording every subnormal/precision case where Triton is wrong.

### 7. MOSS Image milestone gate and fresh 10-workload inventory

- Run `moss_image` under strict `cubecl` mode (no `--on-reject record`) on RTX 3090 (GIL off), verifying complete CubeCL acceptance (`rejected == 0`; legitimate Dynamo analysis restarts are permitted), non-zero CubeCL kernel calls in forward+backward, finite gradients matching eager/Triton, and recording steady-state step timing.
- Re-run all 10 scoreboard workloads with `--paths cubecl --on-reject record` and commit the structured inventory JSON and markdown report under `cubecl_torch/testing/results/transcendental-float-math.{json,md}` to drive the next coverage priority decision.
- Do not fold Wan 2.2's `tuning.py:compare()` failure into this change; track it on bead `zf1`.

## Risks / Trade-offs

- **[Risk] `moss_image` forward or backward exposes a post-fusion, reduction, or dynamic-shape issue once `sigmoid`/`tanh` pass pre-fusion admission** → **Mitigation:** Group 4 makes strict `moss_image` end-to-end forward/backward execution an explicit milestone gate. Any real bug within `4x9.3`'s scope is fixed inside the change; any out-of-scope blocker (e.g., `float64`/complex/mutation) is documented with exact region diagnostics and tracked on its bead.
- **[Risk] `div_rn` in `sigmoid` could add measurable compute cost in dense activation/attention-gate chains** → **Mitigation:** Dual-GPU timing in Group 3 benchmarks standalone `sigmoid`, `silu`, and `gelu` against Inductor+Triton on both RTX 3080 and RTX 3090. If a real slowdown attributable to `div_rn` appears, measure `truediv` vs `div_rn` with `ncu` before deciding.
- **[Risk] `cubecl-cpp` `no_half` / `unrolling` macros interact subtly with `cuda_op_with_out!` + `hip_op_with_out!` when `OpToCPP<Shared>` is absent** → **Mitigation:** Add explicit `cubecl-cpp` unit tests in Group 1 compiling `Exp2PreciseOp`, `Log2Op`, `Log10Op`, `ErfcOp`, `ErfinvOp`, and `LgammaOp` for CUDA, HIP, and Metal (verifying exact emitted C++ on CUDA/HIP, native `log2`/`log10` on Metal, and clean `Err(UnsupportedOperation)` refusal on Metal for the four unsupported ops), plus `cubecl-wgpu`, `cubecl-spirv`, and `cubecl-llvm` compilation/refusal tests.
- **[Risk] Existing `test_float_sign_exponent.py` explicitly asserts `torch.ldexp(x, float_n)` fails with `"operation pow unsupported"`** → **Mitigation:** Update `test_float_sign_exponent.py` in Group 2/3 alongside the `float-sign-exponent` delta spec to verify `torch.ldexp(x, float_n)` now compiles and matches eager/Triton.
- **[Risk] Heavy NVRTC/Triton reference generation and 10-workload scoreboard runs consume disk in `/tmp`** → **Mitigation:** Clean temporary caches and `/tmp/pytest-of-$USER` after qualification runs and commit only compact summary/reference artifacts.
