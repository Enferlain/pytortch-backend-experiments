# fp8-storage Specification

## Purpose

Defines pointwise tensor storage, exact encoded-bit identity and bitcasts, explicit overflow-policy round-to-nearest-even (RTNE) conversions, portable software lowering, runtime ABI enforcement, and reusable numerical and performance qualification for `float8_e4m3fn` and `float8_e5m2`.

## Requirements

### Requirement: FP8 static dtype synchronization and scoped layer policies

`float8_e4m3fn` and `float8_e5m2` SHALL be declared as 1-byte signed floating-point static dtype facts synchronized identically across Python and Rust via the CPU-only static metadata check, while each layer retains independent capability policies. Conventional compute float sets (`float64`, `float32`, `float16`, `bfloat16`), schema-3 reduction buffers and bodies (including nested `masked` regions), and floating-point `atomic_add` policies (`float32`, `float64`) SHALL NOT be expanded by declaring FP8 static facts.

#### Scenario: Complete-domain Python-Rust FP8 dtype parity

- **WHEN** the static dtype consistency suite compares the Python and Rust dtype-fact tables without initializing CUDA
- **THEN** `float8_e4m3fn` and `float8_e5m2` appear in both tables with identical canonical names, 1-byte itemsize, `"float"` kind, signedness `True`, and 8-bit width, and layer policy assertions verify that conventional float compute sets and reduction storage policies remain distinct from pointwise FP8 storage

#### Scenario: Out-of-scope FP8 operations and transient reduction values are refused

- **WHEN** a graph or descriptor requests FP8 arithmetic, FP8 comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `isnan`, `isinf`), FP8 reductions, direct FP8 storage or transient FP8 SSA values (such as `f32 -> fp8 -> f32`, at top level or nested inside a `masked` body) in a schema-3 reduction kernel, `atomic_add` into an FP8 buffer, mixed-dtype `where` across distinct FP8 formats or FP8/non-FP8, or a direct `float64 <-> FP8` conversion
- **THEN** admission and descriptor validation refuse the node or descriptor with an error naming the unsupported operation, dtype, or reduction restriction rather than silently lowering or miscompiling it

### Requirement: Exact encoded-bit FP8 storage identity, selection, and bitcasts

Pointwise kernels (including strided views, masked regions, non-atomic indirect ops, and RNG-fed stores) SHALL admit `float8_e4m3fn` and `float8_e5m2` storage and preserve all 256 encoded bit patterns across pure storage ops (`clone`, matching-dtype `where`, `masked`, and 1-byte non-bool bitcasts). FP8 constants and masked fills SHALL use a sign-preserving literal representation (`"nan"`/`"-nan"`, `-0.0`, and `e5m2` `±inf`) without altering existing non-FP8 descriptors.

#### Scenario: Exhaustive 256-code storage identity and bitcasts

- **WHEN** compiled kernels execute `clone`, `where(mask, a, b)`, `F.pad` / `masked`, and `to_dtype_bitcast` across all 256 raw byte values (`0x00..0xff`) for `float8_e4m3fn` and `float8_e5m2` (including `+0.0`, `-0.0`, all subnormals, `±inf`, and all `NaN` encodings such as `0x7f`/`0xff` and `0x7d..0x7f`/`0xfd..0xff`)
- **THEN** every output byte equals the corresponding input byte bit for bit with zero canonicalization or bit loss

#### Scenario: Sign-preserving FP8 constants and masked fills

- **WHEN** a kernel materializes FP8 constants or masked fills covering `+0.0`, `-0.0`, finite representable values (including round-to-odd boundary literals), `+NaN` (`"nan"`), `-NaN` (`"-nan"`), and (for `float8_e5m2`) `+inf` and `-inf`
- **THEN** the stored FP8 bytes match exact policy-encoded bits (`0x80` for `-0.0`, `0x7f`/`0xff` for `e4m3fn` `±NaN`, `0x7e`/`0xfe` for `e5m2` IEEE canonical quiet `±NaN`, `0x7c`/`0xfc` for `e5m2` `±inf`), matching exact mathematics and PyTorch's scalar contract where PyTorch accepts the literal (with `e5m2` canonical quiet NaN payload `0x7e`/`0xfe` distinct from eager's `0x7f`/`0xff`), while existing non-FP8 descriptors keep their unchanged `"nan"` representation

### Requirement: Explicit overflow-policy RTNE FP8 conversions and fail-closed IR lifecycle

FP8 numerical conversions SHALL declare an explicit RTNE policy (`saturate_finite` for `e4m3fn` encode, `overflow_to_inf` or `saturate_finite` for `e5m2` encode, `decode_preserve` — never clamping infinities — for FP8 decode). The CubeCL IR verifier SHALL fail closed on `float64` sources/targets, `UE8M0`, same-format policy casts, and invalid combinations. Policy SHALL participate in constant evaluation, CSE, simplification, cloning, unrolling, printing, and cache keys.

#### Scenario: Independent oracle, eager CUDA, and NaN-sign boundary qualification

- **WHEN** compiled kernels decode all 256 FP8 codes to `float32`, `float16`, and `bfloat16`, and encode all 65,536 raw `binary16` patterns, all 65,536 raw `bfloat16` patterns, symmetric positive and negative `float32` rounding-boundary sweeps, all representable finite FP8 values, deterministic randomized raw `float32` patterns, and `bool`/integer sweeps to `float8_e4m3fn` (`saturate_finite`) and `float8_e5m2` (`overflow_to_inf`)
- **THEN**:
  - Every non-NaN output matches both the independent raw-bit `Fraction` reference oracle (decoded directly from raw `u16`/`u32` bits without PyTorch widening) and eager CUDA bit for bit (0 mismatches), and `f16`/`bf16 -> f32` widening is qualified separately against the raw 16-bit oracle.
  - On NaN inputs: `f32 -> fp8` and `bf16 -> fp8` preserve NaN sign (`0x7f`/`0xff` for `e4m3fn`, `0x7e`/`0xfe` IEEE canonical quiet NaN for `e5m2` via `Fp8Format::nan_code()`, distinguishing `e5m2` canonical quiet NaN payload from eager's `0x7f`/`0xff`); `fp8 -> f32` decodes to signed canonical quiet NaN (`0x7fc00000`/`0xffc00000`, distinguishing intentional payload canonicalization from eager's `0x7ff00000`/`0xfff00000` and `0x7fffffff`/`0xffffffff`); `f16 -> fp8` and `fp8 -> f16/bf16` match eager CUDA's positive-NaN canonicalization from half widening/narrowing (explicitly cross-referenced to `ddu`, not misattributed to the FP8 codec).
  - `fp8 <-> bool` / integer conversions match eager CUDA semantics (`-0.0 -> False`, `NaN -> True`, finite in-range truncation toward zero, `uint8` wrap via `int64`, and `bool`/integer-to-FP8 via `float32`).
  - Explicit non-PyTorch `e5m2` `saturate_finite` conversions match the independent `saturate_finite` `Fraction` oracle and cross-realization consistency without requiring agreement with eager CUDA's default `overflow_to_inf`.

#### Scenario: Fail-closed IR matrix, CSE separation, constant folding, and artifact identity

- **WHEN** unit and end-to-end tests construct invalid IR conversions (`f64 -> fp8`, `fp8 -> f64`, `e4m3 -> e4m3`, `e5m2 -> e5m2`, `e4m3` with `overflow_to_inf`, decode with `saturate_finite`/`overflow_to_inf`, `UE8M0`), run a single kernel with both `saturate_finite` and `overflow_to_inf` `f32 -> e5m2` casts on the same SSA value, and compare constant-folded against runtime-loaded inputs across boundary values (including `-NaN` decode)
- **THEN** invalid IR ops are rejected by the CubeCL IR verifier, CSE never merges policy-distinct casts (`0x7b`/`0xfb` vs. `0x7c`/`0xfc` from one kernel), constant-folded and runtime executions produce identical bits under the backend's policy, and descriptors differing only in overflow policy produce distinct artifact cache keys and generated IR

#### Scenario: Existing non-FP8 codegen stays bit-identical

- **WHEN** the 336-case structural corpus manifest runs after adding FP8 IR and lowering support
- **THEN** every existing non-FP8 corpus case reports zero IR, CUDA, and PTX differences and unchanged descriptor digests

### Requirement: Portable software FP8 lowering and legacy consumer qualification

On local Ampere (`sm_86`) and whenever policy requires portable lowering, FP8 conversions SHALL use CubeCL's software minifloat codec over 1-byte containers without backend-local encoders, `cuda_fp8.h` conversions, `.f64` instructions, or `emulated_conversion` changes. The subnormal path SHALL guard against out-of-range float-to-int casts while preserving legacy semantics and qualifying software-codec/quantization consumers. Native `sm_89+` stays deferred.

#### Scenario: Portable lowering safety, PTX/sanitizer checks, and legacy codec compatibility

- **WHEN** compiled FP8 encode and decode kernels execute across all finite, subnormal, overflow, `±inf`, and `±NaN` inputs on RTX 3080 (`sm_86`), and CubeCL/CubeK software minifloat and quantization tests run
- **THEN** generated CUDA/PTX for `FpCastOp` contains no `cuda_fp8.h` conversion calls and no `.f64` instructions, `compute-sanitizer` reports zero errors, existing CUDA `CastOp` emission remains unchanged, legacy software-codec and quantization consumers preserve bit-identical observable semantics (distinguishing permitted subnormal-guard IR/code diffs from regressions), and no `emulated_conversion` registration is altered

### Requirement: Vectorized FP8 memory operations, fused chains, runtime ABI, and tuning

Contiguous aligned FP8 pointwise kernels SHALL support vectorized transactions (`2`, `4`, `8` lanes within 16 bytes) matching scalar execution bit for bit across tails, canaries, mixed-width ops, and fused conversion chains. Direct runtime launches SHALL enforce exact FP8 dtype, mandatory alignment, backing-storage byte span, and aliasing guards pre-enqueue. Autotuner comparison SHALL compare FP8 outputs bit-accurately without calling unsupported CUDA FP8 `isinf`/`signbit` ops.

#### Scenario: Scalar/vector equivalence, tail canaries, and fused conversion chains

- **WHEN** same-width (`clone`, `where`, `bitcast`), mixed-width (`f32 <-> fp8`, `f16 <-> fp8`, `bf16 <-> fp8`), and fused conversion-chain (`f32 -> fp8 -> f32`, `f32 -> f16 -> fp8`, `f32 -> bf16 -> fp8`, `fp8 -> f16/bf16 -> fp8`, `e4m3fn -> e5m2 -> e4m3fn`, `e5m2 -> e4m3fn -> e5m2`) kernels run across extents that are multiples and non-multiples of `2`, `4`, and `8` with storage canaries and shifted sub-slice pointers
- **THEN** scalar and vectorized plans produce identical bytes under the backend's policy, required explicit intermediate rounding barriers are preserved, surrounding canary bytes remain untouched, and misaligned pointers never select an unaligned vector transaction

#### Scenario: Direct runtime launch refuses FP8 ABI violations pre-enqueue

- **WHEN** a compiled FP8 artifact is launched directly via `LoadedKernel` (without front-end `launch_check`) with a mismatched dtype (`float8_e4m3fn` passed for `float8_e5m2` or `uint8`/`int8`), a misaligned input or output pointer violating `TensorParam.alignment`, an undersized backing-storage byte span, or an overlapping output alias
- **THEN** the runtime refuses the launch before enqueue with a `LaunchContractError` naming the mismatch and zero GPU launches executed

### Requirement: Dual-GPU FP8 timing evidence, storage/conversion split, and qualification record

Dual-GPU timing on RTX 3080 (primary) and RTX 3090 (confirmation) SHALL serve as an evidence-gathering and material-regression-tracking obligation, never requiring parity against incompatible Triton conversions. Pure FP8 storage kernels (`clone`, `where`, `bitcast`) SHALL be measured separately from conversion kernels and SHALL incur zero conversion instructions. Reports SHALL record provenance, honest oracle/regression classifications, and a durable qualification record.

#### Scenario: Dual-GPU timing evidence with pure storage vs. conversion separation

- **WHEN** the 4M-element FP8 timing harness runs on RTX 3080 and RTX 3090 with warm clocks and alternating rounds across pure storage kernels (`clone`, `where`, `bitcast`) and numerical conversion kernels (`fp8 -> f32`, `f32 -> fp8`, `f16 -> fp8`, fused `f32 -> fp8 -> f32` for `e4m3fn` and `e5m2`)
- **THEN** pure storage kernels confirm zero conversion instructions and are evaluated against 1-byte Triton storage baselines, conversion kernels document Inductor's ATen `e4m3fn` fallback and Triton `3.8.0`'s `e5m2` NaN/tie defects (clarifying that existing 16-bit Triton probes measure widened `f32 -> fp8`), material gaps are tracked on follow-up beads without relabeling regressions as noise, and durable JSON/Markdown reports and updated coverage inventory entries are recorded
