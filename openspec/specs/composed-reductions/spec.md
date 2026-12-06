# composed-reductions Specification

## Purpose

Defines how reduction kernels that combine reductions with per-element consumer passes (and optional
per-outer stores) are lowered generically from Inductor's recorded body into CubeK's ecosystem
composed-reduction realizations under PyTorch's runtime contracts and Triton's accuracy and speed floor.

## Requirements

### Requirement: Generic composed reduction offered to the ecosystem

For a schema-3 reduction kernel with one or more `float32`-accumulated scalar reductions (`sum`,
`max`, `min`, or `prod`) arranged across one or more independent or dependent barrier layers, with
per-element producer/consumer operations and any combination of reduction-scope and outer-scope
stores (including outer-only outputs), the backend SHALL offer ecosystem composed-reduction
candidates derived directly from the recorded body without workload-specific templates or pattern
matching.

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

### Requirement: Semantic equivalence across producer and consumer regions

A composed reduction SHALL preserve the exact semantics of all recorded loads, intermediates,
casts, broadcasts, explicit rounding ops (`div_rn`, `mul_rn`, `fma`), nonfinite propagation, and
index expressions across all barrier stages and stores under the backend's numerics policy,
regardless of register retention, dead-slot reuse, reload, or recomputation. Numerical acceptance
SHALL come from Triton's band against a high-precision reference.

#### Scenario: Exact evaluation of shared intermediates and broadcasts

- **WHEN** a composed reduction with shared intermediates, outer-broadcast loads, reduction-broadcast loads, and both reduction-scope and outer-scope stores runs on inputs whose sums are exact in every summation order
- **THEN** every output element matches the float64 reference exactly and no element outside the declared outputs is modified

#### Scenario: Mixed-precision casts across reduction boundary

- **WHEN** a float16 or bfloat16 composed reduction casts inputs to float32 before reducing and casts consumer outputs back to low precision on store
- **THEN** accumulation uses the recorded float32 accumulator dtype and all outputs preserve the recorded cast and storage dtypes

#### Scenario: Explicit rounded division and NaN-preserving extrema across barriers

- **WHEN** a two-pass variance kernel uses `div_rn` for its mean between `sum` barriers or a `max`/`min` composed reduction runs on inputs containing `NaN`, `+inf`, `-inf`, and signed zeros
- **THEN** `div_rn` preserves IEEE nearest-even division (keeping zero variance on constant rows), `max`/`min` propagate `NaN` rather than dropping it, and per-element nonfinite classifications match Inductor+Triton

#### Scenario: Numerical acceptance against Triton band

- **WHEN** qualified composed-reduction candidates run single- and multi-reduction qualification workloads on random inputs
- **THEN** their numerical verdict is taken from the paired band test against Inductor+Triton on both GPUs rather than agreement with a native plan

### Requirement: Ecosystem-owned physical realization and selection

The backend SHALL pass barrier regions, reduction items (supporting scalar monoids and extensible
to coupled accumulators with result projections), cross-barrier liveness alternatives, and actual
memory layout to CubeK, consuming CubeK's candidate enumeration, cost estimation, and zero-tuning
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

### Requirement: Coverage refused with a specific reason

A reduction kernel outside Milestone 2A composed-reduction coverage SHALL receive no
composed-reduction candidate, and the rejection record SHALL name the unsupported reduction
operation or coupled accumulator, effect, control-flow construct, or layout conflict.

#### Scenario: Multiple reductions or non-sum reduction

- **WHEN** a kernel containing a coupled multi-value reduction not yet implemented in Milestone 2A (such as `welford_reduce` or `welford_combine`) or an unsupported non-scalar reduction operation is compiled
- **THEN** no Milestone 2A composed-reduction candidate is offered and the rejection names the unsupported reduction type

#### Scenario: Disagreeing full-domain load layouts

- **WHEN** full-domain loads across producer, intermediate, consumer, or outer-only regions disagree on memory layout
- **THEN** no composed-reduction candidate is offered and the rejection names the layout disagreement rather than imposing a backend-chosen layout

#### Scenario: Unsupported non-contiguous reduction layout

- **WHEN** an outer-only or reduction-scope multi-reduction has a non-contiguous reduction stride unsupported by current physical realizations (such as split strided-column `dw`/`db` reductions)
- **THEN** no composed-reduction candidate is offered and the rejection names the unsupported layout rather than imposing a backend-chosen layout

#### Scenario: Unsupported control flow or effects

- **WHEN** a reduction kernel contains a masked region, indirect index, RNG, or buffer mutation
- **THEN** no composed-reduction candidate is offered and the rejection names the unsupported construct or effect

### Requirement: Runtime bridge and Triton floor compliance

Composed-reduction launches SHALL satisfy the runtime-bridge contracts for PyTorch-owned memory,
streams, caching allocator, CUDA graph capture, free-threaded concurrency, and numerics provenance.
Qualified candidates SHALL be measured against Inductor+Triton on RTX 3080 and confirmed on RTX 3090
for kernel-only time (`ncu`), complete-device execution, warm host time, and cold first-call cost,
with any gap fixed in ecosystem sources or tracked on a bead.

#### Scenario: Kernel and complete-device performance qualification

- **WHEN** qualified composed-reduction candidates run single- and multi-reduction qualification workloads (including Softmax forward, LogSoftmax, LogSumExp, persistent LayerNorm forward, LayerNorm backward `dx`, `var_mean`, `cosine_similarity`, `minmax_norm`, and Milestone 1 reference workloads) against Inductor+Triton at fixed clocks
- **THEN** kernel-only and complete-device times match or beat Triton beyond noise, or any demonstrated gap and its root cause are recorded on a bead without backend admission workarounds

#### Scenario: CUDA graph capture and concurrent streams

- **WHEN** a single- or multi-reduction composed kernel is captured into a PyTorch CUDA graph or invoked concurrently from multiple free-threaded Python threads on separate streams
- **THEN** graph replay produces identical outputs against captured storage and concurrent launches complete without stream or context corruption
