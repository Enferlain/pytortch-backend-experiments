# runtime-bridge Spec Delta

## MODIFIED Requirements

### Requirement: Launch host cost

The warm host time of a bridged launch from Python SHALL not exceed a raw Triton kernel launch for the same arguments beyond measurement noise, on the same machine and Python. End-to-end `torch.compile` warm dispatch for bridged and composed workloads SHALL be gated against matched Inductor+Triton baselines across static, repeated dynamic, and unseen dynamic shapes, concurrent threads, CUDA graph capture, and training scoreboards.

#### Scenario: Warm launch microbenchmark

- **WHEN** a prepared bridged kernel and a Triton kernel with the same arguments are launched repeatedly from Python
- **THEN** the bridged median host time per launch does not exceed Triton's by more than the measured noise

#### Scenario: Layered latency breakdown across shape regimes

- **WHEN** the reproducible dispatch benchmark runs against the preserved pre-optimization baseline and Inductor+Triton across raw FFI launch, kernel-wrapper launch, and full `torch.compile` end-to-end calls for static, repeated dynamic, and previously unseen dynamic shapes
- **THEN** each layer's median host latency is reported independently without masking wrapper or unseen-dynamic regressions

## ADDED Requirements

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

Prepared launch handles SHALL have explicit ownership, bounded prepared-state caches (distinct from device-lifetime compiled-artifact retention), explicit release on teardown, and safe lifetime semantics for active launches and captured graphs. Concurrent eviction SHALL NOT invalidate an executable referenced by an active launch, stale-handle retries SHALL occur only when no GPU work was enqueued, and eviction or release SHALL NOT affect captured graphs.

#### Scenario: Bounded handle table eviction and pre-enqueue stale-handle retry

- **WHEN** dynamic workloads register more prepared launch handles than the bridge's handle-table capacity and a caller invokes an evicted handle id
- **THEN** older unpinned handles are evicted cleanly without leaking memory, the stale handle is rejected strictly before any stream work or workspace allocation is enqueued, and the wrapper transparently re-prepares and retries once without duplicate GPU work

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

Bridged composed launches invoked from Inductor wrappers SHALL share one unified validation pass with `LoadedKernel` rather than validating twice, enforcing the stronger combined contract (effect refusal, buffer count, device, dtype, shape/stride, byte-accurate storage spans, output-input and output-output byte-interval disjointness, and logical-vs-physical layout agreement). Direct public bridge API calls SHALL enforce the same complete contract.

#### Scenario: Direct and wrapper-dispatched composed launches enforce identical rejection boundaries

- **WHEN** an invalid composed launch (wrong device, wrong dtype, bad shape/stride, out-of-bounds storage span, output aliasing an input, overlapping output byte intervals, non-contiguous reduction stride, or mismatched logical/physical extents) is invoked either through a compiled `ComposedKernel` or directly through `bridge.composed_reduce_launch`
- **THEN** both paths refuse the launch before enqueuing GPU work with an error naming the violation
