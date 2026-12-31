# Spec Delta: runtime-bridge

## ADDED Requirements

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
