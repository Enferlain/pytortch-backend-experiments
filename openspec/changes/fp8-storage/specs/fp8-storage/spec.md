# Spec Delta

## Purpose

Defines pointwise tensor storage, exact encoded-bit identity and bitcasts, explicit overflow-policy round-to-nearest-even (RTNE) conversions, portable software lowering, runtime ABI enforcement, and reusable numerical and performance qualification for `float8_e4m3fn` and `float8_e5m2`.

## ADDED Requirements

### Requirement: FP8 static dtype synchronization and scoped layer policies

`float8_e4m3fn` and `float8_e5m2` SHALL be declared as 1-byte signed floating-point static dtype facts synchronized identically across Python and Rust via the CPU-only static metadata check, while each layer retains independent capability policies. Conventional compute float sets (`float32`, `float16`, `bfloat16`), reduction storage admission, and `float32`-only `atomic_add` policies SHALL NOT be implicitly expanded by declaring FP8 static facts.

#### Scenario: Complete-domain Python-Rust FP8 dtype parity

- **WHEN** the static dtype consistency suite compares the Python and Rust dtype-fact tables without initializing CUDA
- **THEN** `float8_e4m3fn` and `float8_e5m2` appear in both tables with identical canonical names, 1-byte itemsize, `"float"` kind, signedness `True`, and 8-bit width, and layer policy assertions verify that conventional float compute sets and reduction storage policies remain distinct from pointwise FP8 storage

#### Scenario: Out-of-scope FP8 operations are refused with named reasons

- **WHEN** a graph requests FP8 arithmetic (`add`, `sub`, `mul`, `div`, `abs`, `neg`, transcendentals), FP8 comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `isnan`, `isinf`), FP8 reductions or direct FP8 storage inside a reduction kernel, `atomic_add` into an FP8 buffer, mixed-dtype `where` across distinct FP8 formats or FP8/non-FP8, or a direct `float64`-scalar-to-FP8 conversion
- **THEN** compilation refuses the node with an unsupported-capability error naming the unsupported operation, dtype, or reduction restriction rather than silently lowering or miscompiling it

### Requirement: Exact encoded-bit FP8 storage identity, selection, and bitcasts

Pointwise kernels (including strided views, masked regions, non-atomic indirect ops, and RNG-fed stores) SHALL admit `float8_e4m3fn` and `float8_e5m2` storage and preserve all 256 encoded bit patterns across pure storage ops (`clone`, matching-dtype `where`, `masked`, and 1-byte non-bool bitcasts). FP8 constants and masked fills SHALL encode with the format's conversion policy, preserving `-0.0` (`0x80`), `NaN`, and `float8_e5m2` `±inf` (`0x7c`/`0xfc`).

#### Scenario: Exhaustive 256-code storage identity and bitcasts

- **WHEN** compiled kernels execute `clone`, `where(mask, a, b)`, `F.pad` / `masked`, and `to_dtype_bitcast` across all 256 raw byte values (`0x00..0xff`) for `float8_e4m3fn` and `float8_e5m2` (including `+0.0`, `-0.0`, all subnormals, `±inf`, and all `NaN` encodings such as `0x7f`/`0xff` and `0x7d..0x7f`/`0xfd..0xff`)
- **THEN** every output byte equals the corresponding input byte bit for bit with zero canonicalization or bit loss

#### Scenario: Policy-compliant FP8 constants and masked fills

- **WHEN** a kernel materializes FP8 constants or masked fills covering `+0.0`, `-0.0`, finite representable values, `NaN`, and (for `float8_e5m2`) `+inf` and `-inf`
- **THEN** the stored FP8 bytes equal eager CUDA bit for bit, including `0x80` for `-0.0` and `0x7c`/`0xfc` for `float8_e5m2` infinities

### Requirement: Explicit overflow-policy RTNE FP8 conversions and IR lifecycle

FP8 numerical conversions SHALL declare an explicit RTNE overflow policy (`saturate_finite` for `float8_e4m3fn`; `overflow_to_inf` or `saturate_finite` for `float8_e5m2`) at descriptor and IR layers, rejecting missing, unknown, or non-FP8 overflow policies. The policy SHALL participate in constant evaluation, CSE, simplification, IR cloning, vector unrolling, IR printing, and artifact cache identity. Existing non-FP8 casts and default Burn/CubeK cast behavior SHALL remain unchanged.

#### Scenario: Exhaustive decode and 16-bit/32-bit encode accuracy against reference oracle and eager CUDA

- **WHEN** compiled kernels decode all 256 `float8_e4m3fn` and `float8_e5m2` bit patterns to `float32`, `float16`, and `bfloat16`, and encode all 65,536 `float16` patterns, all 65,536 `bfloat16` patterns, and generated `float32` midpoint, predecessor, successor, finite-overflow, `±inf`, `±NaN`, and `±0.0` sweeps to `float8_e4m3fn` (`saturate_finite`) and `float8_e5m2` (`overflow_to_inf`)
- **THEN** every non-NaN output matches the independent exact mathematical reference oracle and eager CUDA bit for bit (0 mismatches), every NaN input produces a NaN output preserving sign under the portable software codec (declared independently of overflow and rounding), and `fp8 <-> bool` / integer conversions match eager CUDA semantics (`-0.0 -> False`, `NaN -> True`, finite in-range truncation toward zero, `uint8` wrap via `int64`, and `bool`/integer-to-FP8 via `float32`)

#### Scenario: Policy separation across CSE, constant folding, and artifact identity

- **WHEN** a single kernel converts the same `float32` SSA value to `float8_e5m2` twice — once under `saturate_finite` and once under `overflow_to_inf` — and when constant-folded inputs are compared with runtime-loaded inputs across boundary values (`61440.0`, `65536.0`, `±inf`, `±0.0`, `±NaN`, `464.0`, subnormal midpoints)
- **THEN** CSE never merges the two policy-distinct conversions (producing `0x7b`/`0xfb` vs. `0x7c`/`0xfc` from the same kernel), constant-folded and runtime executions produce identical output bytes, and descriptors differing only in overflow policy produce distinct artifact cache keys and generated IR

#### Scenario: Existing non-FP8 codegen stays bit-identical

- **WHEN** the 336-case structural corpus manifest runs after adding FP8 IR and lowering support
- **THEN** every existing non-FP8 corpus case reports zero IR, CUDA, and PTX differences and unchanged descriptor digests

### Requirement: Portable software FP8 lowering and safety on Ampere hardware

On local Ampere (`sm_86`) hardware and whenever policy requires portable lowering, FP8 conversions SHALL use CubeCL's reusable software minifloat codec over 1-byte containers without backend-local encoders, `cuda_fp8.h` conversions, `.f64` instructions, or `emulated_conversion` changes. The subnormal path SHALL avoid out-of-range float-to-integer casts on normal/non-finite lanes. Native `sm_89+` acceleration stays deferred pending cloud hardware testing.

#### Scenario: Portable lowering safety and PTX/sanitizer verification

- **WHEN** compiled FP8 encode and decode kernels execute across all finite, subnormal, overflow, `±inf`, and `±NaN` inputs on RTX 3080 (`sm_86`)
- **THEN** generated CUDA/PTX contains no `cuda_fp8.h` conversion calls and no `.f64` instructions, `compute-sanitizer` reports zero memory or synchronization errors, and no `emulated_conversion` tile-decoder behavior is altered

### Requirement: Vectorized FP8 memory operations, runtime ABI guards, and tuning comparison

Contiguous aligned FP8 pointwise kernels SHALL support vectorized transactions (`2`, `4`, `8` lanes within 16 bytes) matching scalar execution bit for bit across tails, canaries, mixed-width ops, and fused round trips. Direct runtime launches SHALL enforce exact FP8 dtype, mandatory alignment, backing-storage byte span, and aliasing guards pre-enqueue. Autotuner comparison SHALL compare FP8 outputs bit-accurately without calling unsupported CUDA FP8 `isinf`/`signbit` ops.

#### Scenario: Scalar and vectorized equivalence with tail canaries and fused round trips

- **WHEN** same-width (`clone`, `where`, `bitcast`), mixed-width (`f32 <-> fp8`, `f16 <-> fp8`, `bf16 <-> fp8`, `e4m3fn <-> e5m2`), and fused round-trip (`f32 -> fp8 -> f32`) kernels run across extents that are multiples and non-multiples of `2`, `4`, and `8` with leading and trailing storage canaries and shifted sub-slice pointers
- **THEN** scalar and vectorized plans produce identical output bytes matching eager CUDA, surrounding canary bytes remain untouched, and misaligned pointers never select an unaligned vector transaction

#### Scenario: Direct runtime launch refuses FP8 ABI violations pre-enqueue

- **WHEN** a compiled FP8 artifact is launched directly via `LoadedKernel` (without front-end `launch_check`) with a mismatched dtype (`float8_e4m3fn` passed for `float8_e5m2` or `uint8`/`int8`), a misaligned input or output pointer violating `TensorParam.alignment`, an undersized backing-storage byte span, or an overlapping output alias
- **THEN** the runtime refuses the launch before enqueue with a `LaunchContractError` naming the mismatch and zero GPU launches executed

### Requirement: Dual-GPU FP8 timing, provenance, and structured qualification record

Representative 4M-element FP8 pointwise kernels (copy, dequant, quant, `f16 -> fp8`, and fused round trips for `e4m3fn` and `e5m2`) SHALL be timed on RTX 3080 (primary) and RTX 3090 (confirmation) against Inductor+Triton with warm clocks, alternating rounds, full provenance, untimed correctness checks, honest oracle separation (ATen `e4m3fn` fallback and Triton `3.8.0` `e5m2` defects), and durable structured qualification evidence.

#### Scenario: Dual-GPU timing and qualification evidence capture

- **WHEN** the FP8 timing harness runs on RTX 3080 and RTX 3090 across common-semantics finite inputs and separate special-value compatibility cases
- **THEN** the recorded JSON and Markdown reports preserve full provenance, selected plans, kernel counts, effective algorithmic bandwidth (distinct from measured DRAM bandwidth), honest `slower` classifications without relabeling regressions as noise, and a durable structured qualification record alongside updated coverage inventory entries
