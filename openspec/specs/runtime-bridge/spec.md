# runtime-bridge Specification

## Purpose

Runs CubeCL's runtime and CubeK kernels inside the PyTorch process over PyTorch-owned device
memory, streams, and caching allocator while preserving PyTorch's ordering, storage lifetime,
CUDA graph capture, free-threaded concurrency, numerics, and provenance contracts.

## Requirements

### Requirement: PyTorch owns memory and streams

Bridged kernels SHALL read and write PyTorch-owned storage in place, SHALL be enqueued on the
caller's current stream of the tensors' device, and SHALL never cause CubeCL to free, pool, move or
reuse memory PyTorch allocated. Device memory the bridge needs for itself (launch metadata,
workspaces) SHALL be allocated through PyTorch's caching allocator on the launch's stream. A bridged
call SHALL leave the calling thread's current device as it found it, as a PyTorch operator does.

#### Scenario: In-place on PyTorch storage

- **WHEN** a bridged kernel runs on tensors PyTorch allocated
- **THEN** the results appear in those tensors' storage, and no CubeCL-owned copy of them exists

#### Scenario: Bridge allocations are PyTorch's

- **WHEN** a bridged kernel needs device memory of its own for a shape not seen before
- **THEN** that memory is reported by PyTorch's allocator statistics for the device, and none is held outside them

#### Scenario: Launch on another device

- **WHEN** a bridged kernel runs on tensors of a device other than the thread's current one
- **THEN** the thread's current device is unchanged after the call

### Requirement: Launch ordering with PyTorch

A bridged launch SHALL be enqueued on its stream before the call that issues it returns, so that
work PyTorch issues on that stream before and after it is ordered around it without host
synchronization. Work on other streams SHALL follow PyTorch's cross-stream rules: the bridge adds
no ordering PyTorch would not, and drops none.

#### Scenario: Same-stream producer and consumer

- **WHEN** PyTorch writes a tensor, a bridged kernel reads it and writes another, and PyTorch reads that output, all on one current stream (default or not) with no synchronization between
- **THEN** the consumer observes the kernel's result for every iteration

#### Scenario: Cross-stream use

- **WHEN** a tensor produced on one stream is consumed by a bridged kernel on another after the caller makes the consuming stream wait on the producing one
- **THEN** the kernel reads the produced values

### Requirement: Storage lifetime

By default, a bridged launch SHALL have the storage lifetime of a PyTorch operator: it does not
record its tensors on the launch stream; cross-stream use is the caller's to record. On request, per
call or as a default set when the bridge loads, it SHALL record them there, so their storage is not
reused before that stream has passed it. It SHALL hold no reference to that storage after the
issuing call returns.

#### Scenario: Freed while queued, recorded by the caller

- **WHEN** the caller records an input on a side stream after a bridged launch there with default lifetime, drops its last reference to it, and new allocations follow under memory pressure
- **THEN** the kernel's output is correct and the input's memory is not handed out before the kernel has run

#### Scenario: Freed while queued, recorded by the bridge

- **WHEN** the caller drops its last reference to an input right after a bridged launch on a side stream that asked the bridge to record, and new allocations follow under memory pressure
- **THEN** the kernel's output is correct and the input's memory is not handed out before the kernel has run

#### Scenario: Recording default from the environment

- **WHEN** the bridge loads with its recording variable set, or without it
- **THEN** launches that do not say otherwise record their tensors, or do not

### Requirement: Graph capture

Bridged launches SHALL be capturable into a PyTorch CUDA graph and SHALL replay against the captured
storage, including launches whose shape the bridge first sees during the capture.

#### Scenario: Capture and replay

- **WHEN** bridged kernels are captured with PyTorch's graph capture, the inputs are overwritten in place, and the graph is replayed
- **THEN** the outputs match the kernels run eagerly on the new inputs

#### Scenario: Shape first seen while capturing

- **WHEN** a bridged kernel is first launched for a shape inside a capture
- **THEN** the capture succeeds, and any memory the bridge allocated for it belongs to the graph's memory pool

### Requirement: Launch host cost

The warm host time of a bridged launch from Python SHALL not exceed a raw Triton kernel launch for the same arguments beyond measurement noise, on the same machine and Python. End-to-end `torch.compile` warm dispatch for bridged and composed workloads SHALL be gated against matched Inductor+Triton baselines across static, repeated dynamic, and unseen dynamic shapes, concurrent threads, CUDA graph capture, and training scoreboards.

#### Scenario: Warm launch microbenchmark

- **WHEN** a prepared bridged kernel and a Triton kernel with the same arguments are launched repeatedly from Python
- **THEN** the bridged median host time per launch does not exceed Triton's by more than the measured noise

#### Scenario: Layered latency breakdown across shape regimes

- **WHEN** the reproducible dispatch benchmark runs against the preserved pre-optimization baseline and Inductor+Triton across raw FFI launch, kernel-wrapper launch, and full `torch.compile` end-to-end calls for static, repeated dynamic, and previously unseen dynamic shapes
- **THEN** each layer's median host latency is reported independently without masking wrapper or unseen-dynamic regressions

### Requirement: Free-threaded use

Bridged launches SHALL be correct when issued concurrently from several Python threads in a
free-threaded interpreter, each on its own current stream.

#### Scenario: Concurrent threads

- **WHEN** several threads issue bridged launches concurrently, each on a different stream, without a global interpreter lock
- **THEN** every output is correct and no launch is lost or misordered within its stream

### Requirement: Numerics and provenance

Bridged kernels SHALL be compiled with the same numerics policy as descriptor-compiled kernels (FMA
contraction and division precision), only from the audited CubeCL and CubeK source state, and every
selection record naming a bridged kernel SHALL record that source state and the policy it was
compiled under.

#### Scenario: Policy reaches the compiler

- **WHEN** a bridged kernel performs a division under the default numerics policy
- **THEN** its compiled code uses the same division precision a descriptor-compiled kernel uses under that policy

#### Scenario: Provenance recorded

- **WHEN** a selection chooses or rejects a bridged candidate
- **THEN** its record names the CubeCL and CubeK pins and the patch state the kernel was built from

### Requirement: Bridged candidates in selection

Bridged kernels SHALL enter selection only as candidates beside existing plans, through the same
legality, numerical-band and first-use timing rules, and SHALL be offered only for kernels whose
shape and data they can run exactly as the descriptor specifies. A refused bridged candidate SHALL
appear among the rejected candidates with its reason. Existing plans and their generated code SHALL
be unchanged.

#### Scenario: Plain row sum

- **WHEN** `x.sum(-1)` on a contiguous floating-point tensor is compiled under the `first_use` policy
- **THEN** the candidate set includes the bridged reduce, or records the rule that rejected it

#### Scenario: Fused body

- **WHEN** a reduction with a fused per-element body outside the `fused-reductions` capability's coverage (for example RMSNorm's forward, with a per-element pass over the row) is compiled
- **THEN** no bridged candidate is offered, the rejection reason names the fused body, and the selected plan is one the kernel could select before this change

#### Scenario: Numerical band

- **WHEN** a bridged candidate's summation is outside Triton's band for its class
- **THEN** it is rejected for that class with the band as its reason

### Requirement: Platform independence of the design

The bridge's contracts SHALL be stated in terms of a device's memory, streams and allocator, not
CUDA's, and every CubeCL change the bridge relies on SHALL have a defined counterpart for CubeCL's
HIP, Metal and wgpu servers, even where only CUDA is built and tested.

#### Scenario: Design review per platform

- **WHEN** the bridge's CubeCL changes are reviewed
- **THEN** each change records how the HIP, Metal and wgpu servers provide the same behavior, or why it does not apply to them

### Requirement: Ecosystem-native prepared launch

CubeCL and CubeK SHALL provide a prepared launch mechanism reusing prepared blueprints, tile bindings, compiled artifacts, and invariant metadata without per-launch preparation, tile derivation, kernel-id hashing, JSON serialization, or device attribute setup. Prepared launches SHALL execute through CubeCL's server and client architecture (never a parallel bridge CUDA path), preserving allocator, stream, context, numerics, observer, capture, and provenance contracts.

#### Scenario: Prepared launch preserves ecosystem contracts

- **WHEN** a bridged plain, fused, or composed reduction executes via a prepared launch handle on a PyTorch stream
- **THEN** it compiles through CubeCL's compiler and observer on first use, reads and writes PyTorch-owned buffers in place through CubeCL's server, preserves the calling thread's current device and numerics policy, and propagates any runtime or launch error cleanly

#### Scenario: Per-launch runtime binding on prepared handles

- **WHEN** a prepared launch handle is invoked across calls with different buffer pointers, different streams, dynamic runtime scalars, or freshly allocated per-launch workspaces
- **THEN** each launch binds the current call's buffer addresses, stream, runtime-dependent metadata, scalars, and workspace while reusing only invariant prepared state

#### Scenario: Unseen dynamic shapes benefit from ecosystem hot-path fixes

- **WHEN** a dynamic-shape bridged reduction is invoked on a previously unseen runtime geometry
- **THEN** compilation and execution reuse precomputed program representations, load-time function attribute setup, and cached `Info` hashes without per-launch JSON cloning or redundant driver setup

### Requirement: Prepared handle ownership, eviction, and captured-graph lifetime

Prepared launch handles SHALL have explicit ownership, bounded prepared-state caches (distinct from device-lifetime compiled-artifact retention), explicit release on teardown, and safe lifetime semantics for active launches and captured graphs. Concurrent eviction SHALL NOT invalidate an executable referenced by an active launch, stale-handle retries SHALL occur only when no reduction kernel submission was enqueued (the Rust bridge resolves handle IDs strictly before touching streams or allocators; Python may have initialized a throwaway internal workspace for workspace-requiring candidates), and eviction or release SHALL NOT affect captured graphs.

#### Scenario: Bounded handle table eviction and pre-enqueue stale-handle retry

- **WHEN** dynamic workloads register more prepared launch handles than the bridge's handle-table capacity and a caller invokes an evicted handle id
- **THEN** older unpinned handles are evicted cleanly without leaking memory, the stale handle is rejected in Rust strictly before any stream work or reduction kernel submission is enqueued, and the wrapper transparently re-prepares and retries once without duplicate reduction computation

#### Scenario: Concurrent eviction does not invalidate an active launch

- **WHEN** one thread resolves a prepared handle and begins launching while another thread evicts or releases that handle from the bridge table
- **THEN** the active launch holds shared ownership of the underlying prepared executable through completion and produces exact outputs with no race or use-after-free

#### Scenario: Handle release or eviction after CUDA graph capture

- **WHEN** a bridged kernel is captured into a PyTorch CUDA graph, the caller's prepared handle is subsequently evicted or released, and the captured graph is replayed against updated in-place input buffers
- **THEN** graph replay succeeds and produces exact outputs because compiled module/kernel retention and captured device resources outlive the prepared-state handle

#### Scenario: Concurrent prepared launches under free-threaded execution

- **WHEN** multiple free-threaded Python threads concurrently prepare, invoke, and evict prepared launch handles on separate streams
- **THEN** handle lookup, launch execution, and eviction remain thread-safe with exact per-stream outputs

### Requirement: Unified runtime validation on bridged composed launches

Bridged composed launches invoked from Inductor wrappers SHALL share one unified validation pass with `LoadedKernel` rather than validating twice, enforcing the stronger combined contract (effect refusal, buffer count, device, dtype, shape/stride, byte-accurate storage spans, output-input storage prohibition, output-output byte-interval and conservative strided-view disjointness, and logical-vs-physical layout agreement). Direct public bridge API calls SHALL enforce the same complete contract.

#### Scenario: Direct and wrapper-dispatched composed launches enforce identical rejection boundaries

- **WHEN** an invalid composed launch (wrong device, wrong dtype, bad shape/stride, out-of-bounds storage span, output aliasing an input, overlapping output byte intervals, non-contiguous reduction stride, or mismatched logical/physical extents) is invoked either through a compiled `ComposedKernel` or directly through `bridge.composed_reduce_launch`
- **THEN** both paths refuse the launch before enqueuing GPU work with an error naming the violation

### Requirement: Bridged CubeK scan and sort execution

The runtime bridge SHALL compile, cache, prepare, validate, and launch ecosystem `cubek-scan`
(single-cube cooperative and decoupled-lookback split-scan) and `cubek-sort` (persistent bitonic
key-value sort) kernels over PyTorch-owned storage, streams, and caching-allocator workspaces,
honoring CUDA graph capture, free-threaded concurrency, numerics, provenance, and unified runtime
validation.

#### Scenario: Bridged scan and sort launches honor PyTorch contracts

- **WHEN** a bridged `cubek-scan` (single-cube or workspace-backed `SplitScan`) or `cubek-sort` kernel executes from Inductor or direct bridge FFI across repeated calls, dynamic shapes, concurrent GIL-free threads, or CUDA graph capture
- **THEN** it reads and writes PyTorch storage in place on the caller's stream, allocates any split-scan status workspace from PyTorch's caching allocator on the launch stream (zero-initialized per replay during capture), enforces unified device/dtype/layout/bounds/aliasing validation before GPU enqueue, and leaves the thread's current device unchanged

### Requirement: Shared compiled preparation across canonical compose scope kernels

The runtime bridge and `cubek-compose` SHALL execute prepared reductions, matmuls, fused-epilogue
sinks, and native NHWC convolutions through one shared compiled preparation mechanism covering all
canonical scope kernels (`unit`, `plane`, `cube`, `hypercube`), using handle-only tensor descriptor
rebinding that preserves exact compiled ABI, geometry, byte-span, alignment, workspace, and bounded
cache-key contracts.

#### Scenario: Compiled prepare path serves reduce, matmul, sink, and conv without per-algorithm duplication

- **WHEN** warm prepared launches run for a reduction, a standalone matmul, a fused-epilogue matmul sink, and a native NHWC convolution
- **THEN** all four dispatch through the shared compiled `PreparedKernel` launcher, preserve span and alignment validation, and avoid redundant per-launch kernel resolution and descriptor construction

#### Scenario: Existing reduction prepared-launch contracts remain intact after migration

- **WHEN** the existing reduction, composed-reduction, mutation, concurrency, and CUDA graph test suites execute after migrating `cubek-reduce` onto the shared compiled compose launcher
- **THEN** all prepared-launch ABI, dynamic-shape, span/alignment rejection, and warm host dispatch latency guarantees remain satisfied

### Requirement: Lazy split-K workspace and self-resetting arrival counter safety

Split-K (`HypercubeLastArrival`) matmul launches SHALL allocate partials and arrival-counter
workspaces lazily only when a split-K candidate is selected, using PyTorch's caching allocator on
the launch stream. Self-resetting arrival counters SHALL be initialized once and reused without an
extra per-launch zeroing kernel, and SHALL remain race-free and bit-exact across concurrent
streams and interleaved captured CUDA graphs.

#### Scenario: Non-split-K matmul allocates zero split-K workspace

- **WHEN** a matmul selects a non-workspace candidate (such as `CubeStaged`, `PlaneShuffle`, or `UnitRegisters`)
- **THEN** zero split-K partials or arrival-counter workspace bytes are allocated

#### Scenario: Self-resetting split-K counters across concurrent streams and interleaved CUDA graphs

- **WHEN** split-K matmuls execute concurrently on multiple CUDA streams from free-threaded Python and when two distinct split-K CUDA graphs are captured and replayed interleaved with mutated inputs
- **THEN** per-stream arrival counters never alias across streams or corrupt captured graphs, and every concurrent and replayed output matches eager PyTorch bit-for-bit

### Requirement: Capture-safe aliasing and zero-extent boundary enforcement

Bridged matmul and convolution launches SHALL refuse or short-circuit zero-sized extents before
reaching CubeCL/CubeK allocation or compilation paths, and SHALL never silently allocate unmanaged
CubeCL contiguous copies (such as `make_addressable` copies for self-overlapping stride-0 views)
during CUDA graph capture.

#### Scenario: Zero-sized tensor never triggers zero-byte CubeCL allocation hang or compiler panic

- **WHEN** a bridged matmul or convolution wrapper receives a tensor with any zero-sized dimension
- **THEN** empty outputs return immediately without launching a kernel, `K == 0` routes to the operation-specific zero/bias epilogue path, and no zero-byte CubeCL slice upload or compiler panic occurs

#### Scenario: Self-overlapping stride-0 input under CUDA graph capture is handled safely

- **WHEN** a matmul input has a self-overlapping view (such as stride-0 broadcast along M or K) inside an active CUDA graph capture
- **THEN** either the view is materialized through PyTorch's capture-pool allocator before reaching CubeK or capture-unsafe hidden CubeCL allocation is refused cleanly before recording partial graph state

### Requirement: Native vectorcall prepared bridge dispatch

Warm launches of prepared bridged kernels across plain/fused/composed reductions, scan, sort,
matmul, and convolution SHALL be able to invoke the native bridge prepared-launch entry points
directly without Python `ctypes` marshaling, preserving identical validation, pre-enqueue
stale-handle recovery, workspace binding, stream ordering, and capture safety.

#### Scenario: Direct prepared launch parity across all bridged families

- **WHEN** a warm prepared plain reduction, fused reduction, composed reduction, scan, sort, standalone or fused-epilogue matmul, or standalone or fused-epilogue convolution executes through the native vectorcall fast path
- **THEN** it validates device, dtype, layout, byte bounds, alignment, alias topology, and scalar domains before submission (conservatively delegating unsupported tensor representations such as sparse, nested, quantized, or meta tensors pre-submission without escaping C++ exceptions), passes the caller's current stream directly to the native bridge entry point, leaves the calling thread's current device unchanged, and produces outputs identical to the Python bridge path

#### Scenario: Guaranteed pre-enqueue stale-handle invalidation and recovery

- **WHEN** a prepared handle referenced by a fast-dispatch entry has been evicted or released from the bridge handle table before invocation (including workspace-bearing paths where internal throwaway workspace allocation/zeroing may precede handle lookup under PyTorch caching-allocator stream lifetime)
- **THEN** the native bridge rejects the handle strictly before submitting any user-operation kernel or user-visible effects, the fast path evicts the stale entry and falls back to Python to re-prepare and launch once, and the resulting output is exact with zero duplicate user-operation execution

#### Scenario: Non-stale bridge execution errors are never retried

- **WHEN** a prepared bridge launch returns any execution error other than the guaranteed pre-enqueue stale-handle status
- **THEN** the fast path raises the corresponding bridge error immediately without falling back to or retrying through Python

#### Scenario: Capture-mode and workspace-bearing launches remain safe

- **WHEN** a bridged kernel executes during CUDA graph capture or requires a split-reduction, split-scan, or split-K workspace
- **THEN** capture-mode launches bail pre-submission to the capture-safe Python path and workspace-bearing launches bind valid per-launch or self-resetting PyTorch-allocated workspaces without leaking caller tensor references or corrupting concurrent streams or captured graphs
