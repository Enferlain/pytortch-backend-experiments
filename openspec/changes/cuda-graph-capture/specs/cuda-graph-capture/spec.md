# Spec Delta

## Purpose

Defines end-to-end CUDA graph capture and `torch.compile(..., mode="reduce-overhead")` execution
for the CubeCL backend across native and bridged kernels, Inductor's `cudagraph_trees`, static-input
in-place mutations, RNG replay, graceful fallback interaction, and dual-GPU optimizer qualification
against Inductor with Triton.

## ADDED Requirements

### Requirement: End-to-end reduce-overhead and cudagraphs compilation

Compiling a CUDA graph with `torch.compile(..., backend=compile_backend, mode="reduce-overhead")`,
`options={"triton.cudagraphs": True}`, or an active `config.triton.cudagraphs = True` patch SHALL
capture and replay CubeCL native and bridged kernels through Inductor's `cudagraph_trees` with the
GIL disabled and Triton unimported.

#### Scenario: Pointwise, reduction, and online softmax capture and replay

- **WHEN** compiled functions containing pointwise ops, plain/fused/composed reductions (including workspace-requiring candidates and online softmax) run under `mode="reduce-overhead"` across multiple iterations with updated input values
- **THEN** Inductor captures the CUDA graph after warmup, replays it (`cudaGraphLaunch` / `cudagraph_trees` replay) on subsequent calls, produces outputs matching eager PyTorch, and leaves the GIL disabled without importing Triton

#### Scenario: Direct manual CUDA graph capture of compiled functions

- **WHEN** a function compiled with `compile_backend` (with or without prior eager warmup) is invoked inside an explicit `with torch.cuda.graph(g):` block and replayed after overwriting static input tensors in place
- **THEN** capture and replay succeed without host-synchronization errors and produce exact updated outputs on every replay

#### Scenario: Resetting Dynamo tears down captured CUDA graph trees

- **WHEN** `torch._dynamo.reset()` is called after running graphs compiled with `mode="reduce-overhead"`
- **THEN** the backend's `reset()` hook clears Inductor's CUDA graph trees cleanly without leaking stale graph pools into subsequent compilations

### Requirement: Capture-safe mutations, RNG replay, dynamic shapes, and graceful fallback

CUDA graph capture SHALL preserve exact semantics for in-place mutations on static inputs (such as
parameters and `mark_static_address` tensors), Philox RNG advancement across replays, dynamic-shape
size buckets, and graceful fallback boundaries.

#### Scenario: In-place static-input mutations (AdamW and optimizer helpers)

- **WHEN** an in-place optimizer step (such as AdamW or `sd-scripts` `newton_schulz_6` / `bias_rms`) mutating static parameter/state buffers runs under `mode="reduce-overhead"` across multiple steps
- **THEN** the CUDA graph captures and replays cleanly, and mutated parameters and outputs match eager PyTorch across every step

#### Scenario: Philox RNG advances across CUDA graph replays

- **WHEN** a compiled function using `torch.rand` or `torch.randn` (with default `rng_policy="generated"`) runs under `mode="reduce-overhead"` across repeated calls
- **THEN** capture and replay succeed and successive graph replays advance the CUDA Philox generator state rather than repeating frozen random outputs

#### Scenario: Graceful fallback interaction under reduce-overhead

- **WHEN** a graph containing an unsupported capability is compiled with `fallback="graceful"` and `mode="reduce-overhead"`
- **THEN** supported graphs capture normally, inner-graph eager fallbacks disable CUDA graphs cleanly via `BoxedBool.disable`, region fallbacks execute safely without crashing, and all outputs match eager PyTorch

### Requirement: Capture-safe selection without synchronization during capture

Kernel selection SHALL NEVER perform GPU benchmarking, host synchronization, or `.item()` reads
while the target device's current stream is capturing.

#### Scenario: Unwarmed legacy first-use kernel invoked inside capture

- **WHEN** a legacy `first_use` kernel whose selection cache is cold is invoked inside a CUDA graph capture (such as manual capture without warmup or `skip_cudagraph_warmup=True`)
- **THEN** selection bypasses GPU benchmarking, executes a legal deterministic plan for the capture without polluting persistent `_selections`, and a subsequent non-capturing call can still tune normally

### Requirement: Scoreboard optimizer and dual-GPU qualification

The workload scoreboard SHALL pass `mode="reduce-overhead"` directly to the CubeCL backend without
dropping it, and the `optimizer` workload SHALL be qualified on RTX 3080 and RTX 3090 against
Inductor with Triton.

#### Scenario: Scoreboard optimizer workload captures with zero config deviations

- **WHEN** the scoreboard `optimizer` workload (`newton_schulz_6` and `bias_rms` over SDXL weight shapes) runs on the CubeCL path on RTX 3080 and RTX 3090
- **THEN** `config_deviations` is empty, `cuda_graph_launches > 0` confirms real CUDA graph replay, outputs match eager PyTorch, and steady-state step timing is measured against Inductor+Triton with raw captures preserved under `cubecl_torch/testing/results/cuda-graph-capture/`
