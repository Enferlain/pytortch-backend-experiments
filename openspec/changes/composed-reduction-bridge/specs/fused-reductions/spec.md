# fused-reductions Specification

## MODIFIED Requirements

### Requirement: Coverage refused with a reason

A kernel the fused ecosystem reduce cannot run exactly SHALL get no such candidate, and the
rejection SHALL name the part of the body or index that is not covered. Examples are per-element
stores in the reduction scope, several reductions, non-sum reductions and indices that cannot be
decoded.

#### Scenario: Per-element pass over the row

- **WHEN** RMSNorm's forward kernel (a per-row `rstd` store and a per-element normalized store) is compiled
- **THEN** no single-pass fused reduce candidate is offered and its rejection names the reduction-scope store, leaving candidate selection to composed reductions or other eligible plans
