# Spec Delta

## Purpose

Provides layered, observable, GIL-free and Triton-free fallback and independent CPU execution
dispatch for Inductor graphs compiled with the CubeCL backend, reusing PyTorch Inductor's native
extern/ATen fallback, CPU device dispatch, and AOTAutograd forward/backward boundaries without
building a parallel graph execution engine.

## ADDED Requirements

### Requirement: Explicit fallback policy and recognized-capability exception boundary

The backend SHALL separate `fallback="strict"` (qualification default, fail-fast) from
`fallback="graceful"`. Under `fallback="graceful"`, recovery SHALL trigger only for recognized
unsupported-capability failures (`UnsupportedCubeCL`, and `TritonMissing` only when the fallback
path is genuinely Triton-free without Triton user kernel wrappers). All other compiler, runtime,
environment, and control-flow errors SHALL propagate uncaught.

#### Scenario: Strict mode remains fail-fast for qualification

- **WHEN** a graph containing an unsupported capability is compiled with `fallback="strict"`
- **THEN** compilation raises `UnsupportedCubeCL` without falling back

#### Scenario: Compiler or launch contract bug propagates in graceful mode

- **WHEN** compilation or execution under `fallback="graceful"` encounters `CubeCLBackendUnavailable`, `MalformedDescriptor`, `LaunchContractError`, or an internal `RuntimeError`
- **THEN** the exception propagates directly and is never converted into a fallback

#### Scenario: Triton-only user kernel wrapper is never treated as Triton-free fallback

- **WHEN** a graph contains a user-defined Triton kernel wrapper (`triton_kernel_wrapper_functional` or `triton_kernel_wrapper_mutation`) and raises `TritonMissing` under `fallback="graceful"`
- **THEN** the error propagates rather than attempting an eager fallback that would require or import Triton

#### Scenario: Genuine Triton-free TritonMissing path recovers gracefully

- **WHEN** an Inductor lowering raises `TritonMissing` for an operation that has a genuinely Triton-free PyTorch ATen/math execution path (such as `flex_attention` via its math implementation or a Triton template where ATen eager suffices) under `fallback="graceful"`
- **THEN** the affected graph recovers through the Triton-free fallback path with the GIL disabled and `triton` unimported

### Requirement: Independent CPU execution policy decoupled from fallback policy

CPU and mixed CPU+CUDA tensor execution SHALL be governed by an explicit `cpu_policy` independent
of `fallback` so future CPU backends (including `cubecl-cpu`) integrate without coupling CPU
dispatch to fallback semantics. When `cpu_policy` enables CPU execution, CPU-only and mixed
CPU+CUDA graphs SHALL dispatch CPU operations and transfers through Inductor's CPU path while CUDA
operations continue through CubeCL. Under `cpu_policy="strict"`, legacy strict CPU rejection SHALL
remain intact.

#### Scenario: CPU-only bookkeeping graph runs via Inductor CPU dispatch

- **WHEN** a CPU-only graph (such as shape/index bookkeeping on `int64` CPU tensors) is compiled with `cpu_policy="aten"` (or `fallback="graceful"` default `cpu_policy="auto"`)
- **THEN** it executes through Inductor's CPU path with `sys._is_gil_enabled() is False`, records `cpu_execution` provenance (not a CUDA fallback), and matches eager outputs

#### Scenario: Mixed CPU and CUDA graph compiles CUDA ops through CubeCL

- **WHEN** a graph takes both CPU and CUDA tensor inputs (transferring CPU tensors with `.to(cuda)` and running supported CUDA ops) with CPU execution enabled
- **THEN** CPU ops and `DeviceCopy` execute via Inductor's CPU/transfer path, supported CUDA ops compile and run through CubeCL, and outputs match eager PyTorch

#### Scenario: Strict CPU policy preserves legacy strict contract

- **WHEN** a CPU-only graph is compiled with `fallback="strict"` and default `cpu_policy="strict"`
- **THEN** compilation raises `UnsupportedCubeCL` reporting `"CUDA tensor inputs required"`

### Requirement: Independent AOT forward/backward inner-graph fallback and region fallback

Under `fallback="graceful"`, the backend SHALL hook Inductor's `compile_fx(..., inner_compile=...)`
boundary so forward, inference, and backward AOT graphs can fall back independently where AOT
contracts permit, using an `OutputCode` adapter wrapping boxed eager execution of the inner FX
graph. Pre-AOTAutograd capability refusals (such as user-visible mutation/alias rejections) or
non-recoverable outer failures SHALL fall back at the Dynamo region boundary (`gm.forward`).

#### Scenario: Backward-only unsupported op preserves CubeCL forward compilation

- **WHEN** a training region has a fully supported forward graph and an unsupported backward operation (such as a multi-dimensional reduction in backward) under `fallback="graceful"`
- **THEN** the forward graph compiles and executes on CubeCL, only the backward graph falls back via `inner_graph_fallback`, and both outputs and parameter gradients match eager PyTorch

#### Scenario: Lazy backward lowering retains fallback policy and provenance

- **WHEN** a training region is compiled under `fallback="graceful"` with PyTorch's default lazy backward lowering (`force_non_lazy_backward_lowering=False`) and `.backward()` is invoked after `compile_backend` has returned
- **THEN** lazy backward compilation still applies the captured graceful fallback policy, records `inner_graph_fallback` provenance in a thread-safe manner, and produces exact eager-matching gradients

#### Scenario: AOT cache and serialization safety of fallback OutputCode

- **WHEN** an inner graph falls back to the eager `OutputCode` adapter while AOT/FX caching or serialization hooks inspect the compiled output
- **THEN** the adapter satisfies the `OutputCode` protocol (`__call__`, `post_compile`, `set_triton_bundle`), disables CUDA graphs on that graph, and bypasses serialization/caching (`BypassAOTAutogradCache`) rather than crashing or poisoning caches

#### Scenario: Saved-tensor layout compatibility across CubeCL/eager AOT boundary

- **WHEN** forward compiles through CubeCL and backward falls back to eager (or forward falls back to eager and backward compiles through CubeCL) with non-contiguous activations and view/reshape operations across saved tensors
- **THEN** saved-tensor strides remain valid for the consumer graph and outputs and gradients match eager PyTorch

#### Scenario: Pre-AOTAutograd unsupported capability falls back at region boundary

- **WHEN** a Dynamo region is rejected at backend selection for a recognized unsupported capability (such as user-visible in-place mutation) under `fallback="graceful"`
- **THEN** the region falls back cleanly to eager `gm.forward`, records `region_fallback` provenance with the rejection reason, and preserves exact mutation, aliasing, and autograd semantics

### Requirement: Semantic preservation and zero execution-time retry

All fallback decisions SHALL be made strictly at compile/lowering time. The backend SHALL NEVER
catch an execution-time failure and re-run a partially executed graph or region, ensuring that
mutations, `atomic_add` effects, and RNG state advances are never duplicated. Fallback paths SHALL
preserve autograd, dynamic shapes, symbolic guards, device placement, mutation, aliasing, and RNG
semantics identically to eager PyTorch.

#### Scenario: Side-effecting graph is never retried at execution time

- **WHEN** a compiled graph containing an observable side effect (such as `atomic_add` or RNG advancement) encounters a runtime/launch error during execution under `fallback="graceful"`
- **THEN** the error propagates immediately without re-executing earlier kernels or re-running the graph eagerly

#### Scenario: Dynamic shape guards remain sound across fallback boundaries

- **WHEN** a `dynamic=True` function containing an unsupported op is compiled with `fallback="graceful"` and invoked across multiple distinct runtime shapes
- **THEN** every shape produces outputs and gradients matching eager PyTorch without stale shape assumptions

### Requirement: Targeted pre-lowering fallback and bounded node-level recovery

Under `fallback="graceful"` (Checkpoint 2), the backend SHALL recover unsupported CUDA operations
inside an Inductor graph via Inductor's ATen `FallbackKernel` so surrounding supported ops remain
compiled by CubeCL. Recovery SHALL combine targeted pre-lowering routing with bounded origin-guided
re-lowering for layout- and lowering-dependent rejections, degrading cleanly to
`inner_graph_fallback` when recovery is not possible.

#### Scenario: Isolated unsupported op inside a large graph uses FallbackKernel

- **WHEN** a CUDA graph mixes supported pointwise/reduction operations with an isolated unsupported operation (such as a multi-dimensional reduction, reflect-padding `Abs` index, or special function) under `fallback="graceful"`
- **THEN** the unsupported operation executes as an Inductor ATen `FallbackKernel` (`node_fallback`), surrounding supported operations compile and execute as CubeCL kernels in the same graph, and outputs match eager PyTorch

#### Scenario: Lazy pointwise inlining does not unnecessarily drop unrelated supported ops

- **WHEN** an unsupported op (such as `aten.digamma`) is chained with supported pointwise ops (`abs`, `add`, `mul`) under `fallback="graceful"`
- **THEN** targeted pre-lowering routes the unsupported op to `FallbackKernel` while keeping the surrounding supported ops compiled through CubeCL

#### Scenario: Non-fallbackable prim or exhausted retry cap degrades cleanly to inner-graph fallback

- **WHEN** a rejected `SchedulerNode`'s origins cannot be lowered through `FallbackKernel` (such as an Inductor-internal decomposed primitive with no ATen kernel) or recovery exceeds the fixed retry bound
- **THEN** compilation terminates deterministically without infinite loops and degrades cleanly to `inner_graph_fallback` with accurate provenance

### Requirement: Structured 5-way fallback provenance and scoreboard observability

Every compilation and execution under `fallback="graceful"` SHALL record structured provenance
distinguishing five categories: `inductor_extern`, `cpu_execution`, `node_fallback`,
`inner_graph_fallback`, and `region_fallback`. Each fallback record SHALL capture graph/region
identity, phase, CubeCL rejection reason, fallback target, and count, and scoreboard reporting
SHALL attribute fallback counts and timings separately from CubeCL kernel coverage.

#### Scenario: Five provenance categories remain distinct in structured records

- **WHEN** a workload exercises cuBLAS/FlashAttention externs, CPU bookkeeping, a node-level `FallbackKernel`, a backward inner-graph fallback, and a mutated region fallback
- **THEN** structured provenance reports each under its distinct category (`inductor_extern`, `cpu_execution`, `node_fallback`, `inner_graph_fallback`, `region_fallback`) with rejection reasons and counts, and none of the fallback categories count as CubeCL kernel coverage

#### Scenario: Scoreboard attributes fallback execution separately from CubeCL

- **WHEN** `scoreboard/run_one.py` runs with graceful fallback enabled
- **THEN** the resulting JSON and rendered `summary.md` report per-category fallback counts, rejection reasons, and fallback timing separately from CubeCL generated kernel coverage

### Requirement: Free-threaded GIL-free execution across all fallback paths

Compiling and executing graphs through any fallback path (`cpu_execution`, `node_fallback`,
`inner_graph_fallback`, `region_fallback`) on free-threaded CPython SHALL keep the GIL disabled and
SHALL NOT import `triton`.

#### Scenario: End-to-end graceful fallback keeps GIL off and Triton absent

- **WHEN** a mixed workload triggering CPU dispatch, node-level fallback, inner-graph fallback, and region fallback executes under `guard.install()` on CPython 3.14t
- **THEN** `sys._is_gil_enabled()` remains `False` across compile, forward, lazy backward, and steady-state execution, and `triton` is never imported
