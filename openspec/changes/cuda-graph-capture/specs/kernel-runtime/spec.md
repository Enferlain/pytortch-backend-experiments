# Spec Delta

## ADDED Requirements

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
