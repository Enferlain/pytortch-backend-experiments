# multi-output-kernels Specification Delta

## MODIFIED Requirements

### Requirement: Descriptor buffer contract

A descriptor SHALL declare at most 16 buffers in `read` → `read_write` → `write` order with at least one writable buffer. The compiler SHALL reject, with an error naming the problem and without producing an artifact, any descriptor that violates access directions, leaves a writable buffer unwritten or `"read_write"` unread, stores twice to one reduction output, breaks `"read_write"` race-freedom rules, or misuses `"partial_write"`.

#### Scenario: Store into an input

- **WHEN** a hand-authored descriptor stores to a buffer declared read-only
- **THEN** compilation fails with an error naming the buffer and its access, and nothing is written to the cache

#### Scenario: Output never written

- **WHEN** a hand-authored descriptor declares two outputs and stores only to one
- **THEN** compilation fails with an error naming the unwritten output

#### Scenario: Two stores to one output

- **WHEN** a hand-authored reduction descriptor stores twice to the same output buffer
- **THEN** compilation fails with an error naming the buffer

#### Scenario: Fill, then a predicated store

- **WHEN** a hand-authored pointwise descriptor stores a fill value to its output, then stores to it again inside a masked region
- **THEN** it compiles, and each element holds the predicated value where the mask holds and the fill elsewhere

#### Scenario: Valid read-write buffer ordering and invariants

- **WHEN** a descriptor declares buffers in `read` → `read_write` → `write` order where each `"read_write"` buffer is loaded before being stored at the exact same direct non-indirect index expression (and in schema-3 reductions, no `outer`-scope `"read_write"` buffer is read by a `reduction`-scope store closure)
- **THEN** compilation succeeds and emits one pointer parameter per buffer preserving `__restrict__` soundness

#### Scenario: Invalid read-write or partial-write buffer rejected

- **WHEN** a hand-authored descriptor places a `"read_write"` buffer out of order, omits its load or store, performs `atomic_add` on it, uses different or indirect indices between its load and store, loads from it after storing to it, reads an `outer`-scope `"read_write"` buffer in a `reduction`-scope store closure, or sets `"partial_write": true` on a non-`"write"` buffer
- **THEN** compilation fails with an error naming the violation, and nothing is written to the cache

### Requirement: Selection compares every output

First-use plan selection SHALL check every output of each candidate plan against the baseline plan's for repeatable pure kernels, each by the comparison its own value calls for, without touching user outputs until final launch. Non-repeatable kernels declaring `"read_write"`, `"partial_write"`, `atomic_add`, or indirect stores SHALL bypass speculative multi-candidate benchmarking and select a deterministic legal plan without cloning mutated buffers.

#### Scenario: Comparison per output

- **WHEN** a candidate's outputs are checked
- **THEN** non-floating outputs are compared bit for bit; directly stored exact reduction outputs (`max`, `min`, `arg*` values, Welford weight) are compared bit for bit (requiring exact encoded NaN bits on directly stored `float32`/`float64` indexed winning values, while masking NaN payloads on `max`/`min` and retaining `ddu` for `float16`/`bfloat16`); computed floating consumers of exact combiners use elementwise tolerances; directly stored floating-point `prod` outputs use product-specific relative/subnormal tolerances with exact NaN/inf/sign-bit checks; pure Welford mean/m2 outputs (not mixed with `prod`) use the Welford corruption guard; computed or mixed `prod` outputs (such as `prod(x) - 1` or `welford + prod`) use elementwise tolerances without sign-bit enforcement near zero or Welford's loose scale guard; any other reduction output uses its scoped `float64`/sum guard; and a pointwise output uses pointwise tolerances

#### Scenario: Weight beside mean and m2

- **WHEN** the split `var_mean` first stage is selected under first-use tuning
- **THEN** its weight output is compared bit for bit and its mean and m2 outputs under the Welford guard

#### Scenario: Corrupted second output

- **WHEN** a candidate plan writes a correct first output and a wrong second output in a test
- **THEN** the candidate is excluded, and the exclusion names the output that failed

#### Scenario: Deterministic selection for mutated or partial-write kernels

- **WHEN** a kernel declares a `"read_write"` or `"partial_write"` buffer (such as an in-place AdamW step or sliced mutation) under `first_use` tuning
- **THEN** selection picks a deterministic legal plan without cloning mutated buffers or benchmarking on user storage, and user tensors are written only by the final launch

### Requirement: Single-output kernels unchanged

Pure single-output kernels without in-place buffer reuse SHALL keep their generated code unchanged. Every manifest difference introduced by multi-output fusion or Checkpoint 2 `INPLACE_BUFFERS` dead-intermediate reuse SHALL be reviewed and explained before the manifest is re-recorded.

#### Scenario: Manifest after the change

- **WHEN** the manifest check runs after this change
- **THEN** Checkpoint 1 reports zero changes for pure single-output corpus regions, and every region changed by Checkpoint 2 `INPLACE_BUFFERS` dead-intermediate reuse is reviewed and explained before re-recording
