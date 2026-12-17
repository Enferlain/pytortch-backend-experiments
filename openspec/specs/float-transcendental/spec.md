# float-transcendental Specification

## Purpose

Defines the numerical, special-value, constant-folding, portability/refusal, admission, replay, performance, and model-training integration contracts for the 23 remaining transcendental float math operations (`pow`, `exp2`, `expm1`, `log2`, `log10`, `log1p`, `tan`, `tanh`, `sigmoid`, `sinh`, `cosh`, `asin`, `acos`, `atan`, `atan2`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `erfinv`, `lgamma`, `hypot`), completing the 24-operation transcendental family alongside `log` (`float-arithmetic`).

## Requirements

### Requirement: Exponential and logarithmic transcendentals

Float `exp2`, `expm1`, `log2`, `log10`, and `log1p` SHALL compute in `float32` (widening `float16`/`bfloat16` and rounding once at store). `exp2` SHALL use precise subnormal-preserving semantics rather than approximate flush-to-zero `exp2`. Special values, signed zeros, domain boundaries, and subnormals SHALL match eager CUDA (preserving subnormals where Triton's FTZ libdevice flushes to zero), and finite accuracy SHALL match or beat Inductor+Triton against `float64` truth.

#### Scenario: Special values, subnormals, and domain boundaries

- **WHEN** `torch.exp2`, `torch.expm1`, `torch.log2`, `torch.log10`, and `torch.log1p` are compiled for `float32`, `float16`, and `bfloat16` tensors covering `±0.0`, smallest and largest subnormals, `±inf`, `NaN`, logarithmic domain boundaries (`0`, `-1`, negative values), subnormal-output exponents (`exp2(-130.0)`), and ordinary finite values
- **THEN** special-value classes, signed zeros, and subnormals match eager CUDA (preserving subnormals for `expm1`, `log1p`, and `exp2` where Triton flushes to zero), and finite errors against `float64` are within or better than Inductor+Triton's accuracy band

### Requirement: Trigonometric and hyperbolic transcendentals

Float `tan`, `tanh`, `sinh`, `cosh`, `asin`, `acos`, `atan`, `atan2`, `asinh`, `acosh`, and `atanh` SHALL compute in `float32` (widening `float16`/`bfloat16` and rounding once at store). Special values, signed zeros, branch cuts, inverse domain boundaries, and subnormals SHALL match eager CUDA (including CUDA `atanf` precision and subnormal preservation where Triton flushes to zero), and finite accuracy SHALL match or beat Inductor+Triton against `float64` truth.

#### Scenario: Special values, quadrant cuts, and inverse domain boundaries

- **WHEN** `torch.tan`, `torch.tanh`, `torch.sinh`, `torch.cosh`, `torch.asin`, `torch.acos`, `torch.atan`, `torch.atan2`, `torch.asinh`, `torch.acosh`, and `torch.atanh` are compiled for `float32`, `float16`, and `bfloat16` tensors covering `±0.0`, subnormals, `±0.5`, `±1.0`, `±2.0`, large finite magnitudes, `±inf`, `NaN`, and the special-value Cartesian grid for `atan2`
- **THEN** special-value classes, signed zeros, quadrant branch cuts, domain-boundary NaNs/infinities, and subnormals (`tan`, `tanh`, `sinh`, `asin`, `asinh`, `atanh`) match eager CUDA, and finite errors against `float64` are within or better than Inductor+Triton's accuracy band

### Requirement: Sigmoid

Float `sigmoid(x)` SHALL compute `1 / (1 + exp(-x))` in `float32` using libm `exp` and correctly rounded IEEE division (`div_rn`), widening `float16`/`bfloat16` and rounding once at store. Results SHALL match PyTorch eager CUDA bit for bit across all non-NaN inputs and SHALL match or beat pinned Inductor+Triton (`tl.sigmoid`) against `float64` truth.

#### Scenario: Sigmoid exactness against eager and accuracy against pinned Triton

- **WHEN** `torch.sigmoid(x)` and `torch.nn.functional.silu(x)` are compiled for `float32`, `float16`, and `bfloat16` tensors spanning `[-1000, 1000]` (including `±88.72`, `±88`, `±10`, `±1`, `±0.0`, subnormals, `±inf`, and `NaN`)
- **THEN** `torch.sigmoid(x)` matches eager CUDA bit for bit on every non-NaN element, propagates `NaN`, and achieves strictly better paired accuracy against `float64` than pinned Inductor+Triton's `tl.sigmoid` (which uses `ex2.approx` and `div.full`)

### Requirement: Power and hypotenuse

Float `pow` and `hypot` SHALL compute in `float32` (widening `float16`/`bfloat16` and rounding once at store). Special values, signed zeros, subnormals, overflow/underflow-safe scaling, and branch cuts SHALL match IEEE-754 / C99 and eager CUDA (preserving subnormal `pow` bases where Triton's FTZ corrupts results), and finite accuracy SHALL match or beat Inductor+Triton against `float64` truth.

#### Scenario: Power and hypotenuse special grids and subnormal bases

- **WHEN** `torch.pow` and `torch.hypot` are compiled for `float32`, `float16`, and `bfloat16` operand grids covering `±0.0`, subnormals (`2^-149`), negative and positive integer/fractional exponents, `±1.0`, `1e38`, `±inf`, and `NaN`
- **THEN** `pow(1.0, NaN) = 1.0`, `pow(NaN, ±0.0) = 1.0`, `pow(-1.0, ±inf) = 1.0`, subnormal bases (`pow(2^-149, 0.5)`), `hypot(±inf, NaN) = +inf`, and `hypot(1e38, 1e38)` match eager CUDA, and finite errors against `float64` are within or better than Inductor+Triton's accuracy band

### Requirement: Error functions and log-gamma

Float `erf`, `erfc`, `erfinv`, and `lgamma` SHALL compute in `float32` (widening `float16`/`bfloat16` and rounding once at store). Special values, poles, tails, domain boundaries, and subnormals SHALL match eager CUDA (preserving large-`x` `erfc` tails without `1 - erf(x)` cancellation and preserving finite subnormal `lgamma` where Triton flushes to `+inf`), and finite accuracy SHALL match or beat Inductor+Triton against `float64` truth.

#### Scenario: Error function tails, inverse domain boundaries, and log-gamma poles

- **WHEN** `torch.erf`, `torch.erfc`, `torch.erfinv`, `torch.lgamma`, and exact/tanh `F.gelu` are compiled for `float32`, `float16`, and `bfloat16` tensors covering `±0.0`, subnormals (`±2^-149`), `erfinv(±1.0)`, `erfinv(|x| > 1)`, `erfc(5.0..9.0)`, non-positive integer poles of `lgamma`, `±inf`, and `NaN`
- **THEN** special-value classes, poles, subnormals, and tail values match eager CUDA, and finite errors against `float64` are within or better than Inductor+Triton's accuracy band

### Requirement: Approximate exp2 preservation and backend-independent refusal

Existing approximate `exp2` IR semantics SHALL remain unchanged so existing kernels produce byte-identical IR, CUDA, and PTX. New transcendental IR operations SHALL be backend-independent, lowering only to conforming native functions or qualified polyfills, and unsupported targets SHALL fail compilation explicitly rather than silently weakening semantics.

#### Scenario: Existing manifest unchanged

- **WHEN** the structural manifest check runs after adding the new transcendental IR operations and backend lowerings
- **THEN** all 336 recorded manifest cases pass with zero IR, CUDA, or PTX differences

#### Scenario: Unsupported target declines cleanly

- **WHEN** a CubeCL kernel containing an accuracy-defined transcendental IR operation without a conforming implementation on a target backend (such as precise `exp2` on Metal/WGSL/SPIR-V, `log10` on WGSL/SPIR-V, or `erfc`/`erfinv`/`lgamma` on Metal/LLVM/WGSL/SPIR-V) is compiled for that target
- **THEN** compilation fails with an explicit unsupported-operation error rather than emitting a degraded approximation

### Requirement: Constant-folded versus runtime transcendental evaluation

Compile-time constant folding of transcendental operations SHALL agree with runtime execution on value classes, signed zeros, subnormals, infinities, NaNs, and domain boundaries, and SHALL stay within each operation's finite accuracy contract. Operations without a verified host constant-folding implementation (`erf`, `erfc`, `erfinv`, `lgamma`) SHALL NOT be folded at compile time and SHALL evaluate via the target runtime lowering.

#### Scenario: Constant operands match runtime evaluation on specials and boundaries

- **WHEN** compiled kernels evaluate each transcendental operation on compile-time constant operands covering `±0.0`, subnormals, `±inf`, `NaN`, domain boundaries, and representative finite values, and on identical runtime tensor operands
- **THEN** constant-folded and runtime outputs agree on every special-value class, signed zero, subnormal, and domain boundary, and agree within the operation's finite accuracy contract

### Requirement: Shared admission and replay across kernel classes

All 23 transcendental operations SHALL be admitted for `float64`, `float32`, `float16`, and `bfloat16` operands across pointwise, fused, reduction, RNG, and indirect kernels through shared semantic validation and replay without workload-specific special cases (`float64` executes natively per `float64-storage`). Non-float and FP8 operands SHALL be rejected explicitly with a reason naming the operation and dtype.

#### Scenario: Transcendentals inside pointwise, fused, composed reduction, and indirect kernels

- **WHEN** transcendental operations appear in pointwise graphs, fused reduction prologues/epilogues (e.g., `torch.tanh(x).sum(-1)`), composed multi-reduction graphs (e.g., `sigmoid` and `tanh` fused with RMSNorm/LayerNorm reductions), and indirect gather kernels (e.g., `torch.erf(x[idx])`)
- **THEN** each compiles and executes through CubeCL via shared semantic replay without graph rejection or workload-specific code paths, and matches eager/Triton accuracy

#### Scenario: Non-float or FP8 operands are rejected with clear reasons

- **WHEN** a graph or descriptor applies a transcendental operation to integer, bool, or FP8 operands
- **THEN** admission or descriptor validation rejects it explicitly with a reason naming the operation and dtype

### Requirement: Transcendental kernel performance parity

Representative transcendental and activation kernels (`exp2`, `expm1`, `log2`, `log10`, `tanh`, `sigmoid`, `erf`, `erfc`, `erfinv`, `lgamma`, `pow`, `hypot`, `gelu`, `silu`) SHALL NOT be measurably slower than Inductor+Triton on the same GPU at matched settings under the repository's timing protocol.

#### Scenario: Dual-GPU timing against Inductor+Triton

- **WHEN** representative transcendental and activation kernels over 4M `float32` elements are timed under CubeCL and Inductor+Triton on the RTX 3080 and confirmed on the RTX 3090 with clock warm-up
- **THEN** each CubeCL kernel time is within Triton's spread or faster, or any real gap requiring out-of-scope compiler work is diagnosed and tracked on a bead

### Requirement: MOSS Image training milestone and fresh coverage inventory

Completing the transcendental family SHALL unlock end-to-end CubeCL compilation of the `moss_image` training workload (`_Block`, forward and backward) and SHALL be verified alongside a fresh 10-workload coverage inventory preserved in committed qualification artifacts.

#### Scenario: MOSS Image compiles and trains with 100% CubeCL acceptance

- **WHEN** `scoreboard/run_all.py --workloads moss_image --paths cubecl` runs on free-threaded CPython with the GIL disabled (without `--on-reject record`)
- **THEN** all final Dynamo regions in `moss_image` are accepted by CubeCL (`rejected == 0`; legitimate Dynamo analysis restarts are permitted and are not compilation rejections), generated CubeCL kernels execute non-zero calls during forward and backward, the GIL remains disabled from start to end, and output/gradient errors against eager/Triton stay within the scoreboard correctness contract with zero non-finite gradients

#### Scenario: Fresh ten-workload coverage inventory is preserved

- **WHEN** the 10-workload coverage inventory (`anima`, `cosyvoice3`, `kohaku_moss_ops`, `krea2`, `minimax_h3`, `moss_image`, `optimizer`, `qwen_image21`, `sdxl`, `wan22`) is re-run after completing the transcendental family
- **THEN** the full accepted region counts, generated kernel counts, and remaining per-region rejection reasons are preserved in committed qualification artifacts under `cubecl_torch/testing/results/`
