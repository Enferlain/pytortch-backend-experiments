# kernel-runtime Spec Delta

## MODIFIED Requirements

### Requirement: Free-threaded operation

On free-threaded CPython, importing the runtime and loading and launching artifacts SHALL leave the
GIL disabled, SHALL NOT import Triton, and SHALL safely execute concurrent launches of the same
loaded kernel across multiple Python threads without shared mutable launch-argument or error
scratch state racing across threads.

#### Scenario: GIL stays disabled through first launch

- **WHEN** a 3.14t process with the GIL disabled imports the runtime, loads an artifact and launches it
- **THEN** the GIL is still disabled afterwards and no `triton` module was imported

#### Scenario: Concurrent launches on separate streams without scratch races

- **WHEN** several free-threaded Python threads concurrently launch the same loaded kernel on separate streams, including mixes of valid launches and launches that trigger runtime errors
- **THEN** every valid launch produces exact outputs, every invalid launch reports its own error without corruption, and no launch corrupts another thread's argument pointers or error buffer

### Requirement: PyTorch storage and current-stream execution

Kernels SHALL read and write PyTorch-owned storage in place on the caller's current CUDA stream. By default, caller-owned tensors SHALL follow PyTorch operator lifetime semantics (no implicit `record_stream` unless requested via the opt-in environment or per-call policy) with no reference held after return. Internally owned device buffers (such as launch metadata) SHALL preserve lifetime and cross-stream ordering guarantees regardless of the caller-tensor recording setting.

#### Scenario: Non-default stream ordering

- **WHEN** a producer on a non-default current stream writes a tensor, a kernel reads it, and a consumer then reads the kernel's output on the same stream
- **THEN** the consumer observes the kernel's result with no additional synchronization

#### Scenario: Cross-stream storage reuse under memory pressure

- **WHEN** a caller launches a kernel on a side stream, drops its reference to a caller-owned input while queued, and allocates aggressively under memory pressure (with caller-side `record_stream` under default policy, or without caller-side `record_stream` under opt-in runtime recording)
- **THEN** the kernel output is correct and no freed storage is prematurely reused

#### Scenario: Internally owned metadata lifetime across streams, destruction, and eviction

- **WHEN** a kernel is launched across non-default streams with default (non-recording) caller-tensor policy, and the `LoadedKernel` instance is subsequently destroyed or a cached metadata entry is evicted while GPU launches referencing that metadata are still queued under allocator pressure
- **THEN** internally owned metadata buffers remain valid and ordered on every consuming stream until all queued launches referencing them complete

### Requirement: Contract-driven launch validation

Before each launch, the runtime SHALL check tensor arguments and runtime scalars against declared guards using a unified contract shared with bridged launches, raising an error naming any mismatch instead of launching. Every output tensor SHALL be guarded, storage bounds SHALL be checked in bytes from `storage_offset`, and aliasing checks SHALL reject output-input storage sharing and overlapping non-empty output byte intervals while permitting disjoint output slices.

#### Scenario: Wrong device

- **WHEN** a guarded tensor argument is on a different device than declared
- **THEN** the launch is refused with an error naming the device mismatch

#### Scenario: Wrong dtype

- **WHEN** a guarded tensor argument has a different dtype than declared
- **THEN** the launch is refused with an error naming the dtype mismatch

#### Scenario: Layout differs from the guard

- **WHEN** a guarded tensor argument's strides or offset differ from the declared layout
- **THEN** the launch is refused with an error naming the layout mismatch

#### Scenario: Extent outside the guard

- **WHEN** a tensor argument's extent violates the declared extent guard
- **THEN** the launch is refused with an error naming the extent mismatch

#### Scenario: Extent of a non-final output

- **WHEN** a kernel with a per-row output and a per-element output is launched with a per-row output tensor whose element count differs from the outer extent
- **THEN** the launch is refused with an error naming the extent mismatch, although the last tensor argument is correct

#### Scenario: Overlapping output byte intervals in shared storage

- **WHEN** a multi-output kernel is launched with two non-empty output views that start at different pointers within the same underlying storage but whose accessed byte intervals overlap
- **THEN** the launch is refused with an aliasing error rather than launching

#### Scenario: Disjoint output byte intervals in shared storage

- **WHEN** a multi-output kernel is launched with two non-empty output views over disjoint byte intervals of one shared storage (such as slices of a concatenated buffer)
- **THEN** validation accepts the launch and both outputs are written accurately

### Requirement: Launch host overhead parity

The warm per-launch host time of package kernels SHALL be no worse than the Stage 5 backend's
beyond measurement noise for the same artifacts, and SHALL approach raw Triton kernel launch host
time across static shapes, repeated dynamic shapes, and previously unseen dynamic shapes without
recomputing immutable layout or metadata derivations on steady-state calls.

#### Scenario: Warm launch microbenchmark

- **WHEN** the same prepared kernels are launched repeatedly through both implementations in alternating order
- **THEN** the package's median per-launch host time does not exceed Stage 5's by more than the measured noise

#### Scenario: Static, repeated dynamic, and unseen dynamic launch overhead

- **WHEN** representative pointwise and reduction kernels are benchmarked for warm host time across static shapes, repeated dynamic shapes, and a sequence of previously unseen dynamic shapes
- **THEN** steady-state warm launches avoid redundant layout/device/metadata work and remain bounded against the recorded pre-optimization baseline and matched Triton floor
