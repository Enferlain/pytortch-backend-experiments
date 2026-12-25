# Spec Delta

## MODIFIED Requirements

### Requirement: torch.compile backend entry point

The package SHALL expose a backend callable accepted by `torch.compile(backend=...)`, with the
existing physical-plan policies (`first_use`, `baseline` and the diagnostic policies), explicit
fallback policies (`strict` and `graceful`), and an independent CPU execution policy (`cpu_policy`)
selectable as keyword parameters. The default fallback policy SHALL remain `strict` so existing
qualification and regression suites fail fast unless graceful fallback is explicitly requested.

#### Scenario: Compile with the default policy

- **WHEN** a supported function is compiled with the package backend and called
- **THEN** its generated kernels execute through the runtime, and the results match eager PyTorch under the established numerical policy

#### Scenario: Compile with explicit graceful fallback

- **WHEN** a function containing both supported CUDA operations and a recognized unsupported capability is compiled with `fallback="graceful"`
- **THEN** the supported portions execute through CubeCL, the unsupported portion executes through a documented GIL-free, Triton-free fallback path with structured provenance, and the outputs match eager PyTorch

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
