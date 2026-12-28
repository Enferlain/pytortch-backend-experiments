# Spec Delta

## MODIFIED Requirements

### Requirement: Fused body offered to the ecosystem reduce

For a single-reduction unmasked kernel whose reduction type is in `FUSED_REDUCTION_TYPES` (`sum`,
`prod`, `max`, `min`, `fmax`, `any`, `xor_sum`, `argmax`, `argmin`) and whose body feeds that
reduction followed by per-output ops and stores under per-operation applicability rules, the
backend SHALL offer an ecosystem reduce candidate running in one kernel launch without
intermediate memory. (`CUBEK_REDUCE` remains float-storage `sum`-only.)

#### Scenario: Split weight gradient

- **WHEN** RMSNorm's backward is compiled for an 8192×1280 float32 or bfloat16 input and Inductor emits the weight gradient's split first stage
- **THEN** the candidate set for that kernel includes the fused ecosystem reduce

#### Scenario: Unsplit column reduction

- **WHEN** RMSNorm's backward is compiled for a 64×1024 input and Inductor emits the weight gradient as one column reduction of `g·x·rstd`
- **THEN** the candidate set for that kernel includes the fused ecosystem reduce

#### Scenario: Non-sum, integer, and indexed strided column reductions

- **WHEN** a single-reduction unmasked strided column kernel (`dim=0`) computes `sum`, `prod`, `max`, `min`, `fmax`, `any`, `xor_sum`, `argmax`, or `argmin` over admitted float, integer, or `bool` dtypes
- **THEN** the candidate set includes the fused ecosystem reduce subject to per-operation and planner applicability rules (including `Decline::Unserved` for invalid operation/accumulator combinations such as floating-point `xor_sum` or integer `fmax`)

### Requirement: Coverage refused with a reason

A kernel the fused ecosystem reduce cannot run exactly SHALL get no such candidate, and the
rejection SHALL name the part of the body or index that is not covered. Examples are per-element
stores in the reduction scope, several reductions, reduction types outside `FUSED_REDUCTION_TYPES`
(such as `welford_*`, `online_softmax_reduce`, `argmax_value`, `argmin_value`,
`argmax_with_value`, `argmin_with_value`, or unsupported operations), masked regions, and indices
that cannot be decoded.

#### Scenario: Per-element pass over the row

- **WHEN** RMSNorm's forward kernel (a per-row `rstd` store and a per-element normalized store) is compiled
- **THEN** no single-pass fused reduce candidate is offered and its rejection names the reduction-scope store, leaving candidate selection to composed reductions or other eligible plans
