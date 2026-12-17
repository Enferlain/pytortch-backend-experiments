# composed-reductions Specification

## Purpose

Defines how reduction kernels that combine reductions with per-element consumer passes (and optional
per-outer stores) are lowered generically from Inductor's recorded body into CubeK's ecosystem
composed-reduction realizations under PyTorch's runtime contracts and Triton's accuracy and speed floor.

## Requirements

### Requirement: Generic composed reduction offered to the ecosystem

For a schema-3 kernel with 1–4 uniform `float32`- or `float64`-accumulated reductions (`sum`, `max`, `min`,
`welford_reduce`, or `welford_combine`, matching frontend and shared descriptor validation; `mean`
lowers to `sum / N`) across independent or dependent barrier layers, with per-element operations
and reduction-scope or outer-only stores, the backend SHALL offer ecosystem composed-reduction
candidates derived directly from the recorded body without workload-specific templates.

#### Scenario: RMSNorm forward with dual-scope stores

- **WHEN** RMSNorm forward is compiled and Inductor emits one sum reduction followed by both an outer-scope `rstd` store and a reduction-scope normalized output store
- **THEN** the candidate set includes ecosystem composed-reduction candidates derived generically from the recorded body

#### Scenario: RMSNorm backward input gradient with shared intermediates

- **WHEN** RMSNorm backward input gradient (`dx`) is compiled with multiple full-domain loads, a shared intermediate expression (`dy * w`), an outer-domain `rstd` load, one sum reduction, and a reduction-scope `dx` store
- **THEN** the candidate set includes ecosystem composed-reduction candidates without workload-specific matching

#### Scenario: Non-normalization composed reductions

- **WHEN** a non-normalization reduction with per-element consumers (such as row-centering, L2 normalization, or gated row scaling) is compiled
- **THEN** the candidate set includes ecosystem composed-reduction candidates through the same generic path

#### Scenario: Dependent multi-barrier reductions

- **WHEN** a kernel containing sequential dependent reduction barriers (such as Softmax forward `max -> sum`, LogSoftmax `max -> sum`, persistent LayerNorm forward `sum -> div_rn -> sum`, or two-pass z-score normalization) is compiled
- **THEN** the candidate set includes ecosystem composed-reduction candidates derived generically from the recorded barrier DAG without workload-specific templates

#### Scenario: Independent parallel reductions in one barrier

- **WHEN** a kernel containing multiple independent reductions at the same barrier depth (such as LayerNorm backward `dx` with two parallel sums, `min`/`max` normalization, or dual-sum statistics) is compiled
- **THEN** the candidate set includes ecosystem composed-reduction candidates derived generically from the recorded barrier DAG

#### Scenario: Mixed independent/dependent and outer-only compositions

- **WHEN** a kernel combining parallel and dependent reduction barriers or producing only outer-scope stores (such as `cosine_similarity`, `logsumexp`, or persistent `var_mean`) is compiled on a supported memory layout
- **THEN** the candidate set includes ecosystem composed-reduction candidates without requiring a reduction-scope store

#### Scenario: Coupled Welford reductions and mixed Welford+scalar barriers

- **WHEN** an unmasked schema-3 kernel containing `welford_reduce` (such as LayerNorm forward at `D >= 1280`, unsplit `var_mean` at `D >= 1280`, or a mixed barrier combining `welford_reduce` with `sum`) or `welford_combine` (such as an unmasked split GroupNorm or split `var_mean` combine stage) with `reduction_component` projections is compiled on a supported contiguous layout
- **THEN** the candidate set includes ecosystem composed-reduction candidates derived generically from the recorded body without workload-specific templates

### Requirement: Semantic equivalence across producer and consumer regions

A composed reduction SHALL preserve the exact semantics of all recorded loads, intermediates,
casts, broadcasts, explicit rounding ops (`div_rn`, `mul_rn`, `fma`), nonfinite propagation,
coupled Welford `(mean, m2, weight)` updates/combines, and index expressions across all stages
under the backend's numerics policy, regardless of retention, dead-slot reuse, or recomputation.
Numerical acceptance SHALL come from Triton's band against a high-precision reference.

#### Scenario: Exact evaluation of shared intermediates and broadcasts

- **WHEN** a composed reduction with shared intermediates, outer-broadcast loads, reduction-broadcast loads, and both reduction-scope and outer-scope stores runs on inputs whose sums are exact in every summation order
- **THEN** every output element matches the float64 reference exactly and no element outside the declared outputs is modified

#### Scenario: Mixed-precision casts across reduction boundary

- **WHEN** a float16 or bfloat16 composed reduction casts inputs to float32 before reducing and casts consumer outputs back to low precision on store
- **THEN** accumulation uses the recorded uniform accumulator dtype (`float32` or `float64`) and all outputs preserve the recorded cast and storage dtypes

#### Scenario: Explicit rounded division and NaN-preserving extrema across barriers

- **WHEN** a two-pass variance kernel uses `div_rn` for its mean between `sum` barriers or a `max`/`min` composed reduction runs on inputs containing `NaN`, `+inf`, `-inf`, and signed zeros
- **THEN** `div_rn` preserves IEEE nearest-even division (keeping zero variance on constant rows), `max`/`min` propagate `NaN` rather than dropping it, and per-element nonfinite classifications match Inductor+Triton

#### Scenario: Coupled Welford special values, exact weight, and single row broadcast

- **WHEN** a composed `welford_reduce` or `welford_combine` kernel runs on rows containing `NaN` (including singleton `D = 1` rows and single-nonempty-partial `welford_combine` inputs), `+inf`, `-inf`, constant finite values, or zero-weight empty partials in either operand position (with arbitrary finite or nonfinite payloads) with outer-scope and reduction-scope stores
- **THEN** weights equal the exact reduced element count up to `2^24`, constant finite rows produce exact mean and `m2 == 0.0`, `NaN` propagates to both `mean` and `m2`, `±inf` never produces a finite mean or variance, zero-weight partials act as exact algebraic identities in both operand positions without corrupting valid or nonfinite operands (and two zero-weight partials yield `(0, 0, 0)`), and every unit in a row consumes the same broadcast `(mean, m2, weight)`

#### Scenario: Split Welford stage independence and mixed native-producer / ecosystem-combine execution

- **WHEN** a split Welford workload runs either with both stages on the ecosystem path (such as unmasked `GroupNorm 1x320x64x64`) or with a native masked producer handing `(mean, m2, weight)` partials to an ecosystem `welford_combine` stage (such as `GroupNorm 1x640x32x32`, `var_mean 8x300000`, or `var_mean 2x1048579`)
- **THEN** each split stage satisfies the numerical, exact-weight, and special-value contracts both independently and end-to-end, while masked producer stages preserve their explicit named refusal on the composed path

#### Scenario: Numerical acceptance against Triton band

- **WHEN** qualified composed-reduction candidates run single-, multi-, and Welford-reduction qualification workloads on random and offset inputs
- **THEN** their numerical verdict is taken from the paired band test against Inductor+Triton on both GPUs rather than agreement with a native plan

### Requirement: Ecosystem-owned physical realization and selection

The backend SHALL pass barrier regions, reduction items (both scalar monoids and coupled Welford
accumulators with result projections), cross-barrier liveness alternatives, and actual memory
layout to CubeK, consuming CubeK's candidate enumeration, cost estimation, and zero-tuning
selection generically. CubeK SHALL own traversal, synchronization, cooperative ownership, and
retention/slot-reuse/recomputation choices without backend routine catalogs or per-shape hacks.

#### Scenario: Register-held and streaming realizations coexist

- **WHEN** composed reductions span geometries from short rows fitting in per-unit registers to long rows or multi-barrier bodies exceeding register budgets
- **THEN** CubeK prepares and selects an applicable realization (such as register-held with dead-slot reuse or multi-pass streaming re-read) for each geometry rather than failing when register retention is inapplicable

#### Scenario: Dynamic shape transitions between realizations

- **WHEN** a compiled dynamic-shape composed reduction runs across runtime row extents that cross CubeK realization boundaries
- **THEN** each launch resolves CubeK's selection rule for its actual runtime geometry instead of reusing a stale shape-specific candidate

#### Scenario: Opaque candidate consumption

- **WHEN** a new physical routine or configuration is added in CubeK's composed-reduction candidate list
- **THEN** the backend exposes it for qualification, diagnostics, and explicit experimental pinning by opaque candidate name without Python-side routine catalog changes

#### Scenario: Shared traversal is a realization choice rather than a semantic constraint

- **WHEN** a kernel has multiple independent or dependent reductions
- **THEN** the semantic representation records only the barrier dependencies and cross-barrier liveness cuts, leaving shared-pass synchronization versus alternative multi-pass or independently scheduled realizations to CubeK

#### Scenario: Welford accumulator accounting inside existing candidate infrastructure

- **WHEN** a composed reduction contains `welford_reduce` or `welford_combine` items alongside optional scalar items
- **THEN** CubeK distinguishes internal accumulator state arity from projected result arity and accounts for coupled accumulator plus temporary register pressure in both `HeldRow` and `Streaming` preparation (`ComposeCandidate`, `estimate_prepared`, and `select_by_rule`) alongside `result_arity`-sized shared slabs without adding a parallel Welford candidate catalog

### Requirement: Coverage refused with a specific reason

A reduction kernel outside Milestone 2B composed-reduction coverage SHALL receive no
composed-reduction candidate, and the rejection record SHALL name the unsupported reduction
operation, effect, control-flow construct, or layout conflict.

#### Scenario: Multiple reductions or non-sum reduction

- **WHEN** a kernel containing an unsupported reduction operation (such as `argmax`, `argmin`, or an integer reduction) is compiled
- **THEN** no Milestone 2B composed-reduction candidate is offered and the rejection names the unsupported reduction type

#### Scenario: Disagreeing full-domain load layouts

- **WHEN** full-domain loads across producer, intermediate, consumer, or outer-only regions disagree on memory layout
- **THEN** no composed-reduction candidate is offered and the rejection names the layout disagreement rather than imposing a backend-chosen layout

#### Scenario: Unsupported non-contiguous reduction layout

- **WHEN** an outer-only or reduction-scope multi-reduction has a non-contiguous reduction stride unsupported by current physical realizations (such as split strided-column `dw`/`db` reductions)
- **THEN** no composed-reduction candidate is offered and the rejection names the unsupported layout rather than imposing a backend-chosen layout

#### Scenario: Unsupported control flow or effects

- **WHEN** a reduction kernel contains a masked region (such as a ragged split Welford stage), indirect index, RNG, or buffer mutation
- **THEN** no composed-reduction candidate is offered and the rejection names the unsupported construct or effect

### Requirement: Runtime bridge and Triton floor compliance

Composed-reduction launches SHALL satisfy the runtime-bridge contracts for PyTorch-owned memory,
streams, caching allocator, CUDA graph capture, free-threaded concurrency, and numerics provenance.
Qualified candidates SHALL be measured against Inductor+Triton on RTX 3080 and confirmed on RTX 3090
for kernel-only time (`ncu`), complete-device execution, warm host time, and cold first-call cost,
with any gap fixed in ecosystem sources or tracked on a bead.

#### Scenario: Kernel and complete-device performance qualification

- **WHEN** qualified composed-reduction candidates run single-, multi-, and Welford-reduction qualification workloads (including `native_layer_norm` at `D >= 1280`, unsplit `var_mean`, mixed `welford_reduce + sum`, split `GroupNorm` and `var_mean` stages both independently and end-to-end including mixed native masked-producer + ecosystem `welford_combine` execution, and Milestone 1/2A reference workloads) against Inductor+Triton at fixed clocks
- **THEN** kernel-only and complete-device times match or beat Triton beyond noise, or any demonstrated gap and its root cause are recorded on a bead without backend admission workarounds

#### Scenario: CUDA graph capture and concurrent streams

- **WHEN** a single-, multi-, or Welford composed kernel is captured into a PyTorch CUDA graph or invoked concurrently from multiple free-threaded Python threads on separate streams
- **THEN** graph replay produces identical outputs against captured storage and concurrent launches complete without stream or context corruption

### Requirement: Direct non-indirect integer storage buffers in composed reductions

Composed and fused ecosystem reductions whose reduction operands have floating-point semantic dtypes (accumulated in `float32`) SHALL admit direct `int8`, `int16`, `int32`, `uint8`, and `int64` buffer storage dtypes across applicable fused/composed candidates (preserving per-candidate applicability rules, mixed-width alignment, strided storage, and alias/store-footprint guarantees; plain single-tensor `cubek_reduce` stays float-storage only). Non-reduced integer outputs SHALL match eager CUDA bit for bit. Indirect reductions (`4z8.25`) and integer combiners (`4x9.18`) SHALL stay refused.

#### Scenario: Dequantized integer input reduced through the ecosystem path

- **WHEN** `(x_int8.float() * scale).sum(-1)` or a composed row normalization reading an `int8`, `uint8`, `int16`, `int32`, or `int64` input buffer cast to `float32` is compiled on a supported contiguous layout
- **THEN** an applicable ecosystem fused or composed reduction candidate executes directly through the bridge, satisfying the float32 reduction accuracy band against eager/higher-precision reference across realizations (with Triton compared where contracts agree)

#### Scenario: Non-reduced integer outputs with mixed widths, strided storage, and alias guards

- **WHEN** a composed reduction writes a non-reduced per-element or outer-scope integer output (`int8`, `int16`, `int32`, `uint8`, or `int64`) alongside floating-point buffers — including mixed element widths, strided output views, interleaved shared-storage views with overlapping bounding boxes and provably disjoint byte footprints, and overlapping or unconfined alias negative controls
- **THEN** the integer output matches eager CUDA bit for bit (without floating-point tolerances), mixed-width buffer vectorization and alignment checks honor each buffer's element size, provably disjoint strided views succeed while preserving padding canaries, and overlapping or unconfined output aliases are refused under the existing store-footprint and aliasing contract
