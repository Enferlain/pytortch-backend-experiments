# cuda-graph-capture Specification

## Purpose

Defines end-to-end CUDA graph capture and `torch.compile(..., mode="reduce-overhead")` execution
for the CubeCL backend across native and bridged kernels, Inductor's `cudagraph_trees`, static-input
in-place mutations, RNG replay, graceful fallback interaction, and dual-GPU optimizer qualification
against Inductor with Triton.

## Requirements

### Requirement: End-to-end reduce-overhead and cudagraphs compilation

Compiling a CUDA graph with `torch.compile(..., backend=compile_backend, mode="reduce-overhead")`,
`options={"triton.cudagraphs": True}`, or an active `config.triton.cudagraphs = True` patch SHALL
capture and replay CubeCL native and bridged kernels through Inductor's `cudagraph_trees` with the
GIL disabled and Triton unimported.

#### Scenario: Pointwise, reduction, and online softmax capture and replay

- **WHEN** compiled functions containing pointwise ops, plain/fused/composed reductions (including workspace-requiring candidates and online softmax) run under `mode="reduce-overhead"` across multiple iterations with updated input values
- **THEN** Inductor captures the CUDA graph after warmup, replays it (`cudaGraphLaunch` / `cudagraph_trees` replay) on subsequent calls, produces outputs matching eager PyTorch, and leaves the GIL disabled without importing Triton

#### Scenario: Direct manual CUDA graph capture and interleaved two-graph replay

- **WHEN** already-compiled functions are invoked inside explicit `with torch.cuda.graph(g):` blocks (with caller-retained stable external inputs/outputs and stream dependencies), including two separate graphs `g1` and `g2` overwritten and replayed in interleaved order (`g1`, `g2`, `g1`, `g2`)
- **THEN** capture and replay succeed without host-synchronization errors, zero metadata/workspace/storage cross-talk occurs between graphs, and every replay produces exact updated outputs

#### Scenario: Resetting Dynamo tears down captured CUDA graph trees

- **WHEN** `torch._dynamo.reset()` is called after running graphs compiled with `compile_backend` or `configure_backend(...)` under `mode="reduce-overhead"`
- **THEN** the backend's `reset()` hook clears Inductor's CUDA graph trees cleanly without leaking stale graph pools into subsequent compilations

### Requirement: Capture-safe mutations, RNG replay, dynamic shapes, and graceful fallback

CUDA graph capture SHALL preserve exact semantics for in-place mutations on static inputs (such as
parameters and `mark_static_address` tensors), generator-boundary Philox RNG advancement (while
keeping explicit-seed kernels deterministic), dynamic-shape size buckets, and automatic graceful
fallback boundaries, while conservatively refusing eager fallback wrappers inside manual capture.

#### Scenario: In-place static-input mutations (AdamW and optimizer helpers)

- **WHEN** an in-place optimizer step (such as AdamW or `sd-scripts` `newton_schulz_6` / `bias_rms`) mutating static parameter/state buffers runs under `mode="reduce-overhead"` across multiple steps
- **THEN** the CUDA graph captures and replays cleanly, and mutated parameters and outputs match eager PyTorch across every step

#### Scenario: Generator-boundary Philox RNG advancement, reseeding, interleaved graphs, and dropout

- **WHEN** compiled graphs using `torch.rand`/`randn`/`randint64` (multiple RNG ops, interleaved graphs, and `F.dropout(..., training=True)` forward+backward) run under `mode="reduce-overhead"` with `rng_policy="generated"`, versus a raw explicit-seed kernel replayed with an unchanged seed buffer
- **THEN** generator-backed replays advance Philox state (differing across replays, reproducible upon `torch.cuda.manual_seed`, and matching uncaptured same-backend generator advancement where applicable), while raw explicit-seed kernels remain deterministic for unchanged seed buffers

#### Scenario: Automatic versus caller-owned manual capture under graceful fallback

- **WHEN** a graph containing an unsupported capability is compiled with `fallback="graceful"` under automatic `mode="reduce-overhead"` versus invoked inside an active caller-owned `with torch.cuda.graph(g):` manual capture
- **THEN** automatic `mode="reduce-overhead"` captures supported graphs and disables CUDA graphs cleanly on eager inner-graph/region fallbacks, whereas invoking an eager fallback wrapper inside an active caller-owned manual capture raises an explicit refusal rather than partially recording non-capturable eager code

### Requirement: Capture-safe cold boundaries and policy-preserving selection

First-time Dynamo/AOT/Inductor graph compilation inside an active CUDA stream capture SHALL be
refused before recording any nodes. On an already-compiled graph inside capture, cold kernel
loading and cold selection SHALL NOT perform GPU benchmarking, host synchronization, or `.item()`
reads, SHALL choose a candidate honoring existing numerical selection policy, and SHALL NOT pollute
persistent tuning caches.

#### Scenario: Cold graph compilation inside active capture refused upfront

- **WHEN** an uncompiled `torch.compile(..., backend=compile_backend)` callable is invoked for the first time inside an active `with torch.cuda.graph(g):` context
- **THEN** `compile_backend` refuses compilation upfront with a clear error before entering `compile_fx` or recording partial graph nodes

#### Scenario: Unwarmed legacy first-use kernel invoked inside capture

- **WHEN** a legacy `first_use` kernel whose selection cache is cold (including a long float32 sum where uncompensated plans are excluded by numerical policy) is invoked inside a CUDA graph capture (such as manual capture without warmup or `skip_cudagraph_warmup=True`)
- **THEN** selection bypasses GPU benchmarking, executes the numerical-policy-preserving deterministic fallback candidate without polluting persistent `_selections` or `_fast_dispatch`, and a subsequent non-capturing call tunes normally

### Requirement: Scoreboard optimizer and dual-GPU qualification

The workload scoreboard SHALL pass `mode="reduce-overhead"` directly to the CubeCL backend without
dropping it, and the `optimizer` workload plus representative workloads SHALL be qualified on RTX
3080 and RTX 3090 against Inductor with Triton across host overhead, steady-state latency, capture
cost, and graph-private peak memory.

#### Scenario: Scoreboard optimizer workload captures with zero config deviations

- **WHEN** the scoreboard `optimizer` workload (`newton_schulz_6` and `bias_rms` over SDXL weight shapes) runs on the CubeCL path on RTX 3080 and RTX 3090
- **THEN** `config_deviations` is empty, `cuda_graph_launches > 0` confirms real CUDA graph replay, outputs match eager PyTorch, and host overhead, steady-state latency, capture cost, and graph-private peak memory are measured against Inductor+Triton with raw captures preserved under `cubecl_torch/testing/results/cuda-graph-capture/`
