# float64-storage Specification

## Purpose

Defines IEEE `float64` tensor storage, native 64-bit pointwise compute and bit-level operations, `float64` reductions across native cooperative and CubeK bridge paths, `float64` `atomic_add`, runtime ABI enforcement, and dual-GPU qualification.

## Requirements

### Requirement: Float64 static dtype policy coherence and runtime ABI enforcement

`float64` SHALL be admitted as an 8-byte floating-point storage dtype across descriptor, artifact, runtime launcher, bridge, and Inductor admission layers without altering 0-d CPU `float64` lifted-scalar handling. Direct runtime launches SHALL enforce exact `float64` dtype, mandatory pointer alignment (8-byte scalar, 16-byte `vector_width = 2`), backing-storage byte span, and output aliasing pre-enqueue.

#### Scenario: Complete-domain Python-Rust parity and runtime ABI refusals

- **WHEN** the CPU-only static dtype consistency suite checks cross-layer tables, and direct `LoadedKernel` launches pass a mismatched dtype (`float32` or `int64` for `float64`), a misaligned pointer for `vector_width = 2`, an undersized backing-storage byte span, or an overlapping output alias
- **THEN** Python and Rust dtype facts remain in exact 1:1 domain parity with `float64` admitted in storage/reduction/bridge float policies, 0-d CPU `float64` scalars remain lifted `scalar_value` slots, and every ABI violation is refused pre-enqueue with `LaunchContractError` and zero GPU launches

### Requirement: Native float64 pointwise compute, bit-level ops, and conversions

Pointwise kernels SHALL execute all admitted float arithmetic, extrema, rounding, remainder, comparison, predicate, and transcendental operations in native `float64` precision without downcasting to `float32`. Bit-level float ops (`to_dtype_bitcast` `float64 <-> int64`, `signbit`, `copysign`, `nextafter`, `ldexp`, `frexp`) SHALL operate at 64-bit IEEE width. Conversions between `float64` and `float8_e4m3fn`/`float8_e5m2` SHALL remain explicitly refused.

#### Scenario: Precision, special values, bit-level ops, and conversion boundaries

- **WHEN** compiled `float64` pointwise kernels execute exact-bit ops (`to_dtype_bitcast`, `signbit`, `copysign`, `nextafter`, `ldexp` incl. `ldexp(1.375, -51)` at `n = -1023`, `frexp`, `neg`, `abs`, `floor`/`ceil`/`trunc`/`round`, `fmod`, `minimum`/`maximum` on `-0.0` vs `+0.0` and `NaN`), ULP-sensitive binary64 arithmetic and all 24 transcendentals, conversions to/from `float32`/`float16`/`bfloat16`/`bool`/`int8`/`int16`/`int32`/`int64`/`uint8`, and explicit plus fused `float64 -> float16/bfloat16` midpoint chains
- **THEN** exact-bit ops match eager CUDA bit for bit, ULP-sensitive ops meet binary64 ULP bounds against an independent higher-precision (`Decimal`/`Fraction`) oracle and match or beat Triton, `float64 -> int*`/`uint8`/`bool` matches eager CUDA, explicit/fused `float64 -> float16/bfloat16` midpoint boundaries preserve intended framework conversion semantics (single-rounded when `use_compute_types=False` via `LowerWideBf16CastPass`/`__double2half`, compute-type when `use_compute_types=True`), and `float64 <-> FP8` is rejected at Python and CubeCL `FpCastOp` boundaries

#### Scenario: Float64 masked regions, indirect indexing, and non-deterministic atomic_add

- **WHEN** compiled kernels execute `float64` `clone`, `where`, `masked` regions (with `float64` fill literals including `-0.0`, `±inf`, `nan`), indirect gathers/scatters, RNG-fed casts to `float64`, and non-deterministic `index_put(..., accumulate=True)` (`atomic_add`) into a `float64` destination
- **THEN** all operations produce eager-matching `float64` outputs, `atomic_add` lowers via native `f64` atomic instructions (`sm_60+`), and `atomic_add` into `float64` remains refused when deterministic algorithms are enabled

### Requirement: Vectorized float64 transactions within the 16-byte ceiling

Contiguous aligned `float64` pointwise and reduction kernels SHALL admit `vector_width = 2` (16-byte transactions) and SHALL refuse `vector_width = 4` and `vector_width = 8` across both Python legality and Rust plan validation. Vectorized `float64` kernels SHALL match scalar execution bit for bit across aligned and shifted pointers, non-multiple tail extents, and surrounding storage canaries.

#### Scenario: Scalar vs vector_width=2 equivalence, tail canaries, and width>2 refusal

- **WHEN** `float64` pointwise kernels (same-width and mixed-width `float64 <-> float32/int64/float16`) run under forced `scalar_pointwise_baseline` (`w = 1`) and `vector_pointwise` (`w = 2`) across even and odd tail extents with leading/trailing storage canaries, and when `vector_width = 4` or `8` is requested for `float64`
- **THEN** `w = 1` and `w = 2` match bit for bit with all surrounding canaries intact, misaligned pointers never select `w = 2`, and `w = 4` and `w = 8` are rejected by both Python legality and Rust `plan.rs`

### Requirement: Float64 reductions across native cooperative and CubeK bridge paths

Schema-3 `float64` reductions SHALL accumulate in `float64`: `CUBEK_REDUCE`/`FUSED_REDUCE` generalize their `sum`-only domain, while uniform-accumulator `COMPOSED_REDUCE` and native plans cover `sum`, `max`, `min`, and Welford (mixed `f32`+`f64` runs natively and is refused by `COMPOSED_REDUCE`). Runtime qualification SHALL stay accumulator-scoped (never inheriting FP32's coarse guard for `float64`), `final9`/`reference512` stay `float32`-only, and non-`float64` codegen stays bit-identical.

#### Scenario: Native and CubeK float64 reduction accuracy and zero non-float64 regression

- **WHEN** `float64` `sum` (across native, `CUBEK_REDUCE`, `FUSED_REDUCE`, `COMPOSED_REDUCE`, `CUBEK_RULE`), `max`/`min`/`var`/`std`/`var_mean` and composed LayerNorm/RMSNorm/softmax (across native and `COMPOSED_REDUCE`/`CUBEK_RULE`), mixed `float32`+`float64` multi-reductions (native only; refused by `COMPOSED_REDUCE`), and the 336-case corpus manifest execute
- **THEN** `max`/`min` and Welford weight outputs match bit for bit (`int64` bits, NaN-propagating, `-0.0 < +0.0`), `sum` and Welford `mean`/`var` are qualified against an independent higher-precision (`Fraction`/`Decimal`) oracle plus Triton's `float64` error band (including cancellation/large-offset cases proving binary64 precision), `qualified_for_runtime` stays FP32-scoped while `tuning.compare()` enforces an explicitly scoped elementwise `float64` guard (`fp64-elementwise-v1`, rejecting mixed-magnitude corruption on `sum` and Welford) and exact `int64` bits, `final9`/`reference512` reject `float64`, and all 336 non-`float64` corpus cases produce zero IR/CUDA/PTX diffs

### Requirement: Dual-GPU float64 timing evidence, sanitizer verification, and inventory sync

`float64` pointwise and reduction kernels SHALL be qualified with `compute-sanitizer` (`memcheck` and `initcheck`, zero errors) and dual-GPU timing against Inductor+Triton on RTX 3080 (primary) and RTX 3090 (confirmation) from a clean committed harness with full provenance, honest regression classification, and a durable qualification record. `coverage_inventory.{py,md}` SHALL record `float64` storage as implemented.

#### Scenario: Dual-GPU timing, sanitizer clean pass, and coverage inventory closure

- **WHEN** the `float64` timing harness runs on RTX 3080 and RTX 3090 across representative pointwise (`add`, `mul`, transcendentals, `where`, `to_dtype`) and reduction (`sum`, `max`, `min`, `var_mean`, LayerNorm) kernels, `compute-sanitizer` runs across scalar/vector/reduction/atomic kernels, and `coverage_inventory.py` is updated
- **THEN** `compute-sanitizer` reports zero `memcheck`/`initcheck` errors, timing results record full environment/plan/script-hash provenance and untimed accuracy checks with honest `slower` and high-variance disadvantage classifications against Inductor+Triton, any material performance gap is tracked explicitly on a bead, and `coverage_inventory.md` reflects `float64` storage implemented (`dtypes` family 3/3) while keeping `4z8.8` separately tracked
