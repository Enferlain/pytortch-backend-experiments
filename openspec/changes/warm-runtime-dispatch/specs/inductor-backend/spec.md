# inductor-backend Spec Delta

## ADDED Requirements

### Requirement: Bounded thread-safe warm dispatch caching

Compiled Inductor kernels SHALL cache immutable legality, layout, selection, and preparation decisions keyed by exact pointer-alignment classes and canonical geometry/legality scalars (excluding ordinary operand scalars). Every static and dynamic cache SHALL enforce an explicit bound with lock-free read-friendly eviction, thread-safe publication, and invalidation on selection or runtime-fact changes, without skipping per-launch safety checks.

#### Scenario: Static and repeated dynamic warm dispatch

- **WHEN** a compiled static or dynamic kernel (pointwise, plain reduction, fused reduction, or composed reduction) is called repeatedly with settled selection state and matching alignment/scalar facts
- **THEN** steady-state calls resolve the selected executable kernel without re-running symbolic layout resolution, legality signature construction, or candidate re-enumeration, while still enforcing all per-launch safety guards

#### Scenario: Alignment class or dynamic shape boundary transition invalidates fast hit

- **WHEN** a warm compiled kernel is subsequently called with pointers whose alignment class (`{1, 2, 4, 8, 16}` bytes, not merely 16-byte aligned vs unaligned) changes or whose geometry/legality-dependent scalars cross a legality or CubeK realization boundary
- **THEN** the cached entry for the previous fact class is not reused, the kernel re-dispatches to the legal plan or realization for the new runtime facts, and any unqualified launch is refused

#### Scenario: Ordinary runtime computation scalar changes do not cause cache misses

- **WHEN** a warm compiled kernel is called repeatedly with identical geometry/legality scalars and pointer alignment classes while an ordinary runtime computation operand scalar (such as a learning rate or epsilon float64 value) changes on every call
- **THEN** steady-state dispatch hits the cached selection/preparation entry and binds the new canonical scalar value into each launch without re-running legality, layout resolution, or re-preparation

#### Scenario: Selection mutation invalidates cached dispatch entries

- **WHEN** a kernel's selection table is updated or cleared after warm dispatch entries were populated
- **THEN** subsequent calls observe the updated selection rather than returning a stale cached kernel

#### Scenario: Bounded dynamic cache eviction under unseen shape sweeps

- **WHEN** a dynamic-shape compiled kernel is invoked across more distinct runtime shapes than its configured cache capacity
- **THEN** memory stays bounded through deterministic eviction, every launch executes the right realization for its runtime shape, and no stale layout or candidate is reused

#### Scenario: Free-threaded concurrent warm dispatch and miss publication

- **WHEN** multiple threads concurrently invoke the same compiled Inductor kernel across both repeated and unseen dynamic shapes with the GIL disabled
- **THEN** cache reads, misses, insertions, and evictions complete without race conditions, lost updates, or corrupted outputs
