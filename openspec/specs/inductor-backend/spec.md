# inductor-backend Specification

## Purpose
Lets `torch.compile` run Inductor-generated kernels through CubeCL instead of Triton. It reuses
Inductor's graph capture, fusion and scheduling, and compiles kernels through the descriptor
compiler before running them on the runtime.

## Requirements

### Requirement: torch.compile backend entry point

The package SHALL expose `torch.compile(backend=...)` and `configure_backend(...)` supporting
physical-plan, fallback, and CPU policies, modes (`"default"`, `"reduce-overhead"`,
`"max-autotune"`, `"max-autotune-no-cudagraphs"`), CUDA graph and template autotuning options, and
a `reset()` hook. Unsupported modes or options SHALL raise an explicit error. Ordinary
vendor-library execution (`inductor_extern`) SHALL be a valid realization distinct from fallback.

#### Scenario: Compile with the default policy

- **WHEN** a supported function is compiled with the package backend and called
- **THEN** its generated kernels execute through the runtime with CUDA graphs off by default, ordinary vendor-library contractions are valid realizations (`inductor_extern`), and the results match eager PyTorch under the established numerical policy

#### Scenario: Compile with mode="reduce-overhead" or cudagraph options

- **WHEN** a supported CUDA function is compiled with `torch.compile(fn, backend=compile_backend, mode="reduce-overhead")` or `options={"triton.cudagraphs": True}`
- **THEN** Inductor's CUDA graph capture and replay are enabled for the compiled graph, and outputs match eager PyTorch

#### Scenario: Compile with max-autotune modes or template autotuning options

- **WHEN** a supported CUDA function containing matmul or convolution operations is compiled with `mode="max-autotune"`, `mode="max-autotune-no-cudagraphs"`, or `options={"max_autotune": True}` / `options={"max_autotune_gemm": True}`
- **THEN** compilation succeeds without importing Triton, runs GIL-free template selection comparing CubeK templates against vendor-library realizations, and matches eager PyTorch

#### Scenario: Unsupported mode or option rejected explicitly

- **WHEN** compilation requests an unsupported `mode` or an unsupported optimization option (such as `options={"combo_kernels": True}`), or specifies both `mode` and `options`
- **THEN** compilation raises an explicit error naming the unsupported mode or option rather than silently dropping it

#### Scenario: Compile with explicit graceful fallback

- **WHEN** a function containing both supported CUDA operations and a recognized unsupported capability is compiled with `fallback="graceful"`
- **THEN** the supported portions execute through CubeCL (including valid `inductor_extern` vendor contractions), the unsupported portion executes through a documented GIL-free, Triton-free fallback path with structured provenance, and the outputs match eager PyTorch

### Requirement: Observable rejection

When the backend runs with `fallback="strict"` and cannot compile part of a graph, it SHALL raise a
distinct unsupported-capability error with a human-readable reason, and SHALL never silently produce
a different computation. When the backend runs with `fallback="graceful"`, every fallback event
SHALL be recorded in structured provenance with its boundary, rejection reason, fallback target, and
count so a fallback can never silently count as CubeCL coverage.

#### Scenario: Unsupported operation

- **WHEN** a graph contains an operation the backend does not support and is compiled with the default `fallback="strict"`
- **THEN** compilation fails with the unsupported-capability error, and its message names the operation or construct

#### Scenario: Inventory lists every reason

- **WHEN** a graph is compiled with `fallback="strict"` and `rejections="all"` (the scoreboard's inventory mode) and has several unsupported features, in one or more nodes or in its forward and backward graphs
- **THEN** it is rejected once, and the error's `reasons` list every distinct reason found before each graph's pre-fusion boundary; with the default `rejections="first"` it is rejected at the first reason

#### Scenario: Scoreboard coverage parity

- **WHEN** the workload scoreboard runs its `cubecl` path in fail-fast (`fail`) or inventory (`record`) mode with the package backend
- **THEN** strict admission and rejection semantics are preserved unchanged, while graceful fallback mode reports every fallback separately from CubeCL coverage

### Requirement: Live historical front-end contracts are preserved

The rejection and admission assertions of the frozen Stage 0–5 gates that describe live behaviour
SHALL hold for the package backend. Each such assertion SHALL be listed as ported, or as not
ported with a recorded reason.

#### Scenario: Contract inventory

- **WHEN** the gate inventory is reviewed
- **THEN** every front-end assertion (rejection reasons, admission guards, descriptor/plan validation, stream and offset controls) is either covered by a package test or listed with a reason it is historical only

### Requirement: Free-threaded compilation path

Compiling and running graphs through the backend on free-threaded CPython SHALL leave the GIL
disabled, and SHALL NOT import Triton.

#### Scenario: Scoreboard GIL check

- **WHEN** a scoreboard workload compiles and runs on the `cubecl` path
- **THEN** the recorded GIL state is disabled at every phase

### Requirement: Overlay confinement

PyTorch overlay installation SHALL happen only when the Inductor backend is requested, SHALL refuse
a PyTorch build other than the recorded wheel commit, and SHALL NOT modify the installed PyTorch
files.

#### Scenario: Unrecorded PyTorch build

- **WHEN** the backend is requested in an environment whose PyTorch git version differs from the recorded commit
- **THEN** installation is refused with an error, before any Inductor module is imported

#### Scenario: Installed files untouched

- **WHEN** the overlay is installed and a graph is compiled
- **THEN** the digests of every file in the installed `torch/_inductor` directory are identical before and after

### Requirement: Artifact manifest reproducibility

The backend SHALL be checkable against a recorded manifest of the structural corpus records, so
that later changes can tell whether they altered generated code. The manifest SHALL be re-recorded
only after every reported difference has been reviewed and explained.

#### Scenario: Unintended codegen change

- **WHEN** a code change alters any region record for any corpus case
- **THEN** the manifest check reports which cases, regions and files changed

#### Scenario: Compiler upgrade

- **WHEN** the CubeCL pin or its patch stack changes
- **THEN** the manifest check runs before anything is re-recorded, and each reported case, region and file is reviewed and explained first

### Requirement: Bounded thread-safe warm dispatch caching

Compiled Inductor kernels SHALL cache immutable legality, layout, selection, and preparation decisions keyed by exact pointer-alignment classes and canonical geometry/legality scalars (excluding ordinary operand scalars). Every static and dynamic cache SHALL enforce an explicit bound with lock-free read-friendly eviction, thread-safe publication, and invalidation on selection or runtime-fact changes, without skipping per-launch safety checks.

#### Scenario: Static and repeated dynamic warm dispatch

- **WHEN** a compiled static or dynamic kernel (pointwise, plain reduction, fused reduction, or composed reduction) is called repeatedly with settled selection state and matching alignment/scalar facts
- **THEN** steady-state calls resolve the selected executable kernel without re-running symbolic layout resolution, legality signature construction, or candidate re-enumeration, while still enforcing all per-launch safety guards

#### Scenario: Alignment class or dynamic shape boundary transition invalidates fast hit

- **WHEN** a warm compiled kernel is subsequently called with pointers whose alignment class (`{1, 2, 4, 8, 16}` bytes, not merely 16-byte aligned vs unaligned) changes or whose geometry/legality-dependent scalars cross a legality or CubeK realization boundary
- **THEN** the cached entry for the previous fact class is not reused, the kernel re-dispatches to the legal plan or realization for the new runtime facts, and any unqualified launch is refused

#### Scenario: Ordinary runtime computation scalar changes do not cause cache misses

- **WHEN** a warm compiled kernel is called repeatedly with identical geometry/legality scalars and pointer alignment classes while an ordinary runtime computation operand scalar (such as a learning rate or epsilon float64 value) changes on every call
- **THEN** steady-state dispatch hits the cached selection/preparation entry and binds the new canonical scalar value into each launch without re-running legality, layout resolution, or re-preparation

#### Scenario: Selection mutation invalidates cached dispatch entries

- **WHEN** a kernel's selection table is updated or cleared after warm dispatch entries were populated
- **THEN** subsequent calls observe the updated selection rather than returning a stale cached kernel

#### Scenario: Bounded dynamic cache eviction under unseen shape sweeps

- **WHEN** a dynamic-shape compiled kernel is invoked across more distinct runtime shapes than its configured cache capacity
- **THEN** memory stays bounded through deterministic eviction, every launch executes the right realization for its runtime shape, and no stale layout or candidate is reused

#### Scenario: Free-threaded concurrent warm dispatch and miss publication

- **WHEN** multiple threads concurrently invoke the same compiled Inductor kernel across both repeated and unseen dynamic shapes with the GIL disabled
- **THEN** cache reads, misses, insertions, and evictions complete without race conditions, lost updates, or corrupted outputs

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
