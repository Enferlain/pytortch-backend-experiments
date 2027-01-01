# kernel-runtime Specification

## Purpose
Caches, validates and launches compiled CubeCL kernel artifacts on PyTorch-owned tensors, through
a contract that doesn't depend on which compiler produced the artifact. It serves every producer
(the descriptor compiler, later CubeK-based kernels) and every front end.

## Requirements

### Requirement: Layer independence

The runtime SHALL be importable and usable without importing the descriptor compiler, the Inductor
or custom-op front ends, Inductor, Dynamo or the PyTorch overlay.

#### Scenario: Import without upper layers

- **WHEN** a fresh process imports the runtime and launches an artifact
- **THEN** no `torch._inductor` or `torch._dynamo` module, no descriptor-compiler module, and no front-end module is loaded, and the overlay has not been installed

### Requirement: Producer-independent artifact contract

The runtime SHALL accept any kernel artifact that declares its compiled code, entry point, launch
shape, parameters and tensor guards. It SHALL NOT require a semantic descriptor or physical plan.

#### Scenario: Artifact from a non-descriptor producer

- **WHEN** an artifact built without the descriptor compiler (the Stage 0 programmatic `sin(x)+1` PTX) is described through the artifact contract and launched
- **THEN** it runs on PyTorch tensors and produces the same result as `torch.sin(x) + 1`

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

### Requirement: Integrity-checked artifact cache

Artifacts SHALL be cached under a key derived from the artifact's producer inputs and compiler
provenance. A cached artifact SHALL be reused only if its recorded integrity digests match.
Selection-policy sources SHALL NOT be part of the runtime key.

#### Scenario: Corrupted cache entry

- **WHEN** a cached artifact file has been modified after it was written
- **THEN** the runtime does not load it, and the producer recompiles or an integrity error is reported

#### Scenario: Warm reuse

- **WHEN** an artifact that is already cached and intact is requested again
- **THEN** it is loaded without invoking any compiler

#### Scenario: Policy edit does not invalidate artifacts

- **WHEN** only a selection-policy source changes
- **THEN** runtime artifact keys for unchanged producer inputs stay the same

### Requirement: Configurable cache location

Artifact cache locations SHALL be configurable by the caller or environment, and SHALL default to a
per-user cache directory rather than a path inside the source tree.

#### Scenario: Custom cache directory

- **WHEN** the caller configures a cache directory
- **THEN** all artifacts are written there and nowhere else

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

Before each launch, the runtime SHALL check tensor arguments and runtime scalars against declared guards using a unified contract shared with bridged launches, raising an error naming any mismatch instead of launching. Every output tensor SHALL be guarded, storage bounds SHALL be checked in bytes from `storage_offset`, and aliasing checks SHALL reject output-input storage sharing (regardless of slice offsets) and overlapping or unprovably disjoint non-empty output views, while permitting outputs whose accessed byte sets are provably disjoint via either flat 1D bounding-box intervals or conservative byte-level periodic strided-view separation over declared descriptor layouts whose write index expressions are proven confined to those layouts (sizes, strides, element sizes, and zero descriptor offset).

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

- **WHEN** a multi-output kernel is launched with two non-empty output views over provably disjoint byte sets of one shared storage — either disjoint 1D bounding-box intervals or interleaved strided slices with disjoint periodic byte residues (such as `cat(..., dim=-1)` or `cat(..., dim=1)` views of a concatenated buffer with zero descriptor offset)
- **THEN** validation accepts the launch and both outputs are written accurately

#### Scenario: Conservative refusal of unprovably disjoint, unconfined, or nonzero-offset strided outputs

- **WHEN** two non-empty output views share underlying storage with overlapping 1D bounding boxes and either overlap at any accessed byte, carry a non-zero descriptor offset, contain a write expression not proven confined to the declared strided footprint (such as flat linear addressing across padding gaps, shifted offsets, or indirect writes), or cannot be proven disjoint by the periodic byte-residue check
- **THEN** validation refuses the launch with an aliasing error rather than launching

### Requirement: Compiler provenance and FP state

Artifacts SHALL record their compiler provenance, including the CubeCL source pin and
floating-point patch state. The runtime SHALL refuse to load artifacts whose provenance is not the
audited state.

#### Scenario: Artifact from a non-audited state

- **WHEN** an artifact records a CubeCL pin or patch state other than the audited one
- **THEN** loading is refused with an error identifying the provenance mismatch

### Requirement: Live historical runtime contracts are preserved

The runtime-facing assertions of the frozen Stage 0–5 gates that describe live behaviour SHALL hold
for the package runtime. Each such assertion SHALL be listed as ported, or as not ported with a
recorded reason.

#### Scenario: Contract inventory

- **WHEN** the gate inventory is reviewed
- **THEN** every runtime-facing assertion (bad layout, dtype, device or extents, corrupt cache, resource mismatch, stream lifetime) is either covered by a package test or listed with a reason it is historical only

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

### Requirement: Read-write, partial-write, and indirect-store launch validation

Launch validation SHALL treat `"read_write"` buffers as writable outputs in the unified `i != j` aliasing check, SHALL enforce injective strided layouts on all non-empty writable buffers, SHALL prove inter-thread coordinate injectivity and address confinement over the active iteration domain for `"read_write"` and `"partial_write"` buffers, and SHALL enforce layout and byte-bounds guards without requiring `tensor.numel() == kernel_numel` on those targets.

#### Scenario: Read-write parameter aliasing with other inputs and distinct writable buffers

- **WHEN** a kernel with a `"read_write"` buffer is launched with an injective tensor disjoint from all other parameters `j != i`, versus sharing storage with a read-only parameter `j != i`, versus sharing storage with another distinct writable parameter `j != i` (`"write"` or `"read_write"`)
- **THEN** the disjoint launch succeeds in place, sharing storage with any read-only parameter `j != i` (regardless of slice offset) is refused with an aliasing error, and sharing storage with another distinct writable parameter `j != i` is permitted only when their accessed byte sets are provably disjoint (and refused otherwise)

#### Scenario: Strided-layout injectivity, coordinate injectivity, and address confinement

- **WHEN** a `"read_write"` or `"partial_write"` kernel is launched on a broadcast view (`stride == 0` on a dim with `size > 1`), an internally overlapping `as_strided` view, a colliding index expression (such as `constant(0)` or `linear % 2`), or a logical extent exceeding the buffer's confined footprint (such as `numel = 8` on a 4-element linear buffer)
- **THEN** launch validation refuses execution with a `LaunchContractError` before GPU submission

#### Scenario: Partial-write, read-write, and indirect-store extent guards

- **WHEN** a kernel writes a `"read_write"`, `"partial_write"`, `atomic_add`, or indirect-store buffer whose full tensor element count exceeds the kernel's logical extent
- **THEN** launch validation does not require `tensor.numel() == kernel_numel`, while still enforcing exact `(size, stride, offset)` layout guards, byte storage bounds from `storage_offset`, injective strided layout checks, and (for `"read_write"` / `"partial_write"`) coordinate injectivity and address confinement

#### Scenario: Warm dispatch re-validates storage aliasing on identical alignment

- **WHEN** a warm compiled `"read_write"` kernel hits its fast-dispatch cache on a subsequent call with identical pointer alignment classes but aliased storage between distinct parameters `i != j`
- **THEN** launch validation still executes on every call and refuses the aliased launch before GPU submission

### Requirement: Native CUDA graph capture and parameter-only metadata writes

Native `LoadedKernel` launches SHALL be capturable into a PyTorch CUDA graph and SHALL replay
accurately against captured storage without host-memory copies, cross-stream event waits, or
dependence on cached metadata entries surviving eviction or wrapper destruction.

#### Scenario: Direct native capture, record_stream audit, and interleaved replay

- **WHEN** native `LoadedKernel` instances (pointwise, reduction, RNG, or `read_write` kernels) and bridged kernels (including workspace-requiring `HypercubeLastArrival` with `>= 10` replays and `record_stream=True`) are captured into one or two separate PyTorch CUDA graphs, external inputs are overwritten in place, and graphs are replayed in interleaved order
- **THEN** capture succeeds on both `cuda:0` and `cuda:1` without cross-pool `record_stream` side effects, workspace arrival counters reset cleanly on every replay, interleaved graphs show zero cross-talk, and non-capturing launches continue using the cached metadata fast path

#### Scenario: Replay survives metadata cache eviction and LoadedKernel destruction

- **WHEN** a native `LoadedKernel` is captured into a CUDA graph, its cached metadata entries are evicted (or the `LoadedKernel` Python wrapper is garbage-collected) under allocator pressure, and the graph is replayed
- **THEN** replay succeeds and produces exact outputs because captured metadata lives in the graph's private memory pool and is populated by a parameter-only device kernel node

#### Scenario: First launch of an unseen shape inside capture

- **WHEN** a native `LoadedKernel` is first launched for a dynamic shape (or first loaded) while the current CUDA stream is capturing
- **THEN** capture succeeds cleanly without touching host memory or external CUDA events, and does not insert capture-pool buffers into the non-capturing metadata cache

#### Scenario: Prepared batch timing refused inside capture

- **WHEN** `LoadedKernel.prepared()` or `batch()` (offline timing helper) is invoked while the target device's current stream is capturing
- **THEN** the runtime refuses the call with a clear error rather than corrupting graph capture

### Requirement: Native vectorcall warm dispatch over immutable resolved contracts

Steady-state warm launches of native runtime kernels SHALL be able to execute through a free-threaded native
vectorcall fast path backed by immutable resolved execution contracts precomputed from validated
geometries, while preserving every contract check, metadata readiness and lifetime guarantee,
stream-recording policy, and observability contract of the Python runtime.

#### Scenario: Steady-state native launch enforces complete per-invocation validation

- **WHEN** a warm native kernel executes through the fast dispatch path across static shapes, repeated dynamic geometries, or varying ordinary operand scalars (including signed floating-point zeros `+0.0` vs `-0.0` keyed by canonical packed bit patterns)
- **THEN** every invocation keys resolved contracts on the full dependency set of layout, extent, storage-span, write-confinement, info-scalar, and physical-legality proofs using canonical packed scalar bits, validates argument count, scalar types and domains, tensor device, dtype, shape and size-1-aware strides, byte-accurate storage bounds from `storage_offset`, declared and physical alignment requirements, and unified output-input / output-output aliasing before submitting GPU work, and produces outputs identical to the Python runtime path

#### Scenario: Invalid arguments or unsupported contract forms fall back pre-submission

- **WHEN** a native kernel receives an invalid tensor or scalar argument, an unsupported tensor representation (such as sparse, nested, quantized, meta, or lazy view), a non-standard tensor subclass, an overlapping 1D output bounding box requiring periodic strided-view proof, an active custom external launch check, active tracing, or an active CUDA graph capture
- **THEN** the fast path performs zero GPU submission, never lets C++ ATen inspection exceptions escape into CPython, and delegates cleanly to the Python runtime path so exact contract errors, periodic aliasing proofs, tracing events, or capture-pool launches execute identically

#### Scenario: Post-submission execution errors are never retried

- **WHEN** native kernel submission returns a driver or launch execution error
- **THEN** the dispatcher raises the runtime error immediately without falling back to or retrying through the Python runtime path

#### Scenario: Metadata readiness, stream recording, prepared/batch timing, device restoration, and user tensor non-retention

- **WHEN** a resolved native contract is registered and invoked across non-default streams or from a thread whose current CUDA device differs from the kernel's device (on success, execution failure, or pre-submission fallback), or when `LoadedKernel.prepared()`/`batch()` runs, or when metadata cache eviction or wrapper destruction occurs while GPU work is queued
- **THEN** the fast path activates only after the internal metadata upload readiness event has completed, records the internally owned metadata buffer on every consuming stream, preserves `prepared()`/`batch()` capture bookkeeping, unconditionally restores the calling thread's current CUDA device on success, failure, and fallback, retains zero references to caller-owned tensors and introduces no Python reference cycles in persistent dispatch state, and honors default vs opt-in caller `record_stream` policy

#### Scenario: Free-threaded concurrent fast dispatch, generation-checked publication, and invalidation

- **WHEN** multiple Python threads with the GIL disabled concurrently invoke, populate, evict, and invalidate native fast-dispatch entries across separate CUDA streams
- **THEN** the GIL remains disabled, publication rejects any entry resolved under an older selection generation after invalidation, in-flight launches finish safely on their immutable contract without races or use-after-free, and subsequent calls never reuse invalidated entries
