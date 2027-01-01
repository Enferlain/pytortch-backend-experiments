# Spec Delta

## ADDED Requirements

### Requirement: Native vectorcall prepared bridge dispatch

Warm launches of prepared bridged kernels across plain/fused/composed reductions, scan, sort,
matmul, and convolution SHALL be able to invoke the native bridge prepared-launch entry points
directly without Python `ctypes` marshaling, preserving identical validation, pre-enqueue
stale-handle recovery, workspace binding, stream ordering, and capture safety.

#### Scenario: Direct prepared launch parity across all bridged families

- **WHEN** a warm prepared plain reduction, fused reduction, composed reduction, scan, sort, standalone or fused-epilogue matmul, or standalone or fused-epilogue convolution executes through the native vectorcall fast path
- **THEN** it validates device, dtype, layout, byte bounds, alignment, alias topology, and scalar domains before submission, passes the caller's current stream directly to the native bridge entry point, leaves the calling thread's current device unchanged, and produces outputs identical to the Python bridge path

#### Scenario: Guaranteed pre-enqueue stale-handle invalidation and recovery

- **WHEN** a prepared handle referenced by a fast-dispatch entry has been evicted or released from the bridge handle table before invocation (including workspace-bearing paths where internal throwaway workspace allocation/zeroing may precede handle lookup under PyTorch caching-allocator stream lifetime)
- **THEN** the native bridge rejects the handle strictly before submitting any user-operation kernel or user-visible effects, the fast path evicts the stale entry and falls back to Python to re-prepare and launch once, and the resulting output is exact with zero duplicate user-operation execution

#### Scenario: Non-stale bridge execution errors are never retried

- **WHEN** a prepared bridge launch returns any execution error other than the guaranteed pre-enqueue stale-handle status
- **THEN** the fast path raises the corresponding bridge error immediately without falling back to or retrying through Python

#### Scenario: Capture-mode and workspace-bearing launches remain safe

- **WHEN** a bridged kernel executes during CUDA graph capture or requires a split-reduction, split-scan, or split-K workspace
- **THEN** capture-mode launches bail pre-submission to the capture-safe Python path and workspace-bearing launches bind valid per-launch or self-resetting PyTorch-allocated workspaces without leaking caller tensor references or corrupting concurrent streams or captured graphs
