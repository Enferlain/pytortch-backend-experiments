# Spec Delta

## ADDED Requirements

### Requirement: Version-synchronized native fast dispatch for Inductor kernels

Compiled Inductor kernel wrappers across `AutotunedKernel`, `ScanKernel`, `SortKernel`,
`matmul_runtime`, and `conv_runtime` SHALL route steady-state warm hits (both static and repeated
dynamic geometries) through the native vectorcall fast dispatcher while keeping selection
versioning, observability, and realization policies synchronized.

#### Scenario: Versioned selection invalidation immediately disables stale fast entries

- **WHEN** an Inductor kernel's selection version advances, its policy changes, or its caches are cleared after fast-dispatch entries were registered
- **THEN** subsequent invocations do not hit stale fast-dispatch entries and re-resolve through the Python selection path before registering updated contracts

#### Scenario: Warm dispatch improvement verified across single-thread, multi-thread, and async workloads

- **WHEN** representative single-kernel static and repeated-dynamic graphs, multi-layer asynchronous graphs, 4-thread free-threaded dispatch loops, and training-step workloads execute with native vectorcall dispatch enabled
- **THEN** steady-state warm host dispatch overhead drops materially relative to the Python dispatch path with zero accuracy, contract, or CUDA graph regressions

#### Scenario: Non-CUDA-graph default matmul selection re-evaluated under reduced dispatch overhead

- **WHEN** matmul template warm dispatch is lowered onto native vectorcall
- **THEN** default non-CUDA-graph matmul realization policy (`44m`) is re-measured on asynchronous multi-layer workloads against vendor `cuBLAS` + epilogue execution so policy decisions reflect actual post-optimization dispatch cost rather than legacy Python overhead
