# Spec Delta

## ADDED Requirements

### Requirement: Bridged CubeK scan and sort execution

The runtime bridge SHALL compile, cache, prepare, validate, and launch ecosystem `cubek-scan`
(single-cube cooperative and decoupled-lookback split-scan) and `cubek-sort` (persistent bitonic
key-value sort) kernels over PyTorch-owned storage, streams, and caching-allocator workspaces,
honoring CUDA graph capture, free-threaded concurrency, numerics, provenance, and unified runtime
validation.

#### Scenario: Bridged scan and sort launches honor PyTorch contracts

- **WHEN** a bridged `cubek-scan` (single-cube or workspace-backed `SplitScan`) or `cubek-sort` kernel executes from Inductor or direct bridge FFI across repeated calls, dynamic shapes, concurrent GIL-free threads, or CUDA graph capture
- **THEN** it reads and writes PyTorch storage in place on the caller's stream, allocates any split-scan status workspace from PyTorch's caching allocator on the launch stream (zero-initialized per replay during capture), enforces unified device/dtype/layout/bounds/aliasing validation before GPU enqueue, and leaves the thread's current device unchanged
