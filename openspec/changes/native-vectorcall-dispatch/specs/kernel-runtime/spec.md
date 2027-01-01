# Spec Delta

## ADDED Requirements

### Requirement: Native vectorcall warm dispatch over immutable resolved contracts

Steady-state warm launches of native runtime kernels SHALL be able to execute through a free-threaded native
vectorcall fast path backed by immutable resolved execution contracts precomputed from validated
geometries, while preserving every contract check, metadata readiness and lifetime guarantee,
stream-recording policy, and observability contract of the Python runtime.

#### Scenario: Steady-state native launch enforces complete per-invocation validation

- **WHEN** a warm native kernel executes through the fast dispatch path across static shapes, repeated dynamic geometries, or varying ordinary operand scalars
- **THEN** every invocation validates argument count, scalar types and domains, tensor device, dtype, shape and size-1-aware strides, byte-accurate storage bounds from `storage_offset`, declared and physical alignment requirements, and unified output-input / output-output aliasing before submitting GPU work, and produces outputs identical to the Python runtime path

#### Scenario: Invalid arguments or unsupported contract forms fall back pre-submission

- **WHEN** a native kernel receives an invalid tensor or scalar argument, a non-standard tensor subclass, an overlapping 1D output bounding box requiring periodic strided-view proof, an active custom external launch check, active tracing, or an active CUDA graph capture
- **THEN** the fast path performs zero GPU submission and delegates cleanly to the Python runtime path so exact contract errors, periodic aliasing proofs, tracing events, or capture-pool launches execute identically

#### Scenario: Post-submission execution errors are never retried

- **WHEN** native kernel submission returns a driver or launch execution error
- **THEN** the dispatcher raises the runtime error immediately without falling back to or retrying through the Python runtime path

#### Scenario: Metadata readiness, stream recording, and user tensor non-retention

- **WHEN** a resolved native contract is registered and invoked across non-default streams, followed by metadata cache eviction or wrapper destruction while GPU work is queued
- **THEN** the fast path activates only after the internal metadata upload readiness event has completed, records the internally owned metadata buffer on every consuming stream, retains zero references to caller-owned tensors in persistent dispatch state, and honors default vs opt-in caller `record_stream` policy

#### Scenario: Free-threaded concurrent fast dispatch and invalidation

- **WHEN** multiple Python threads with the GIL disabled concurrently invoke, populate, evict, and invalidate native fast-dispatch entries across separate CUDA streams
- **THEN** the GIL remains disabled, every valid launch produces exact outputs with no races or use-after-free, and invalidated entries are never reused
