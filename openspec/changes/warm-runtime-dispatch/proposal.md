# Proposal

## Why

Warm per-launch host dispatch in `cubecl_torch` is currently 2.4–5.2× slower than Inductor+Triton on RTX 3080 (`177–558 µs` vs `90–111 µs` end-to-end across pointwise `add`, plain `row_sum`, `softmax`, and static/dynamic `layer_norm` Welford reductions), tracking bead `pytortch-backend-experiments-17v`. Profiling (`cProfile`, `nsys`, `perf`) shows that Dynamo + AOTAutograd + Inductor's generated `call()` wrapper accounts for `~71–85 µs` (shared with Triton), while virtually the entire excess (`+80–450 µs`) comes from `cubecl_torch`, `cubecl`, and `cubek` re-running compile/preparation-time work on every warm launch: `legality.signature()` / `resolve_layout()` (`27–164 µs`), duplicate validation plus uncached dynamic JSON (`45–155 µs`), redundant `torch.cuda.device()` / `record_stream` / ctypes marshaling (`15–32 µs`), and per-launch `R::prepare()` / `Arg::realize()` / `Info` `xxh3` hashing / `serde_json::Value::to_string()` / `cuFuncSetAttribute` (`+30–53 µs` over bare CubeCL launch).

## What Changes

This bounded change optimizes warm host dispatch across two coordinated phases with independent implementation and measurement gates, without altering GPU reduction algorithms or expanding semantic coverage:

- **Reproducible profiling baseline:** Preserve the pre-optimization profiling scripts and raw RTX 3080/RTX 3090 baseline measurements separating raw FFI launch latency, kernel-wrapper latency, and full `torch.compile` end-to-end latency across static, repeated dynamic, and previously unseen dynamic geometries.
- **Unified launch validation contract:** Consolidate `LoadedKernel._validate` and `bridge._validate_composed_runtime` around the stronger combined contract (preserving output/output byte-interval overlap checking, byte-accurate descriptor/tensor span checks, effects, and logical-vs-physical domain agreement) so composed launches validate once instead of twice without weakening any safety check.
- **Aligned caller-tensor `record_stream` policy for `LoadedKernel`:** **BREAKING** (default behavior change for `LoadedKernel` cross-stream callers relying on implicit recording): align `LoadedKernel` caller-owned tensor recording with the existing `runtime-bridge` opt-in policy (`RECORD_STREAM` env var / per-call override, matching PyTorch operators and Inductor+Triton), while strictly preserving lifetime and cross-stream ordering guarantees for internally owned metadata (`_metadata` info tensors) and workspaces.
- **Bounded, thread-safe warm dispatch caching (Python):** Cache immutable legality, layout, selection, and preparation decisions in `AutotunedKernel`, `LoadedKernel`, `BridgedKernel`, `FusedKernel`, and `ComposedKernel` with explicit cache bounds, thread-safe publication, invalidation, and eviction under free-threaded CPython 3.14t (`PYTHON_GIL=0`). Eliminate redundant `torch.cuda.device()` nesting and make reusable launch argument / error scratch buffers thread-owned (never shared mutable per-instance scratch).
- **Ecosystem-native prepared launch and hot-path fixes (CubeCL, CubeK, Rust bridge):**
  - Move `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` to module load time in `cubecl-cuda` (`CudaModules::load`) and cache `Info`'s precomputed `StableHash` in `cubecl-runtime` (`Info::new`).
  - Introduce a platform-independent prepared launch mechanism in `cubecl-runtime` / `cubecl-server` / `cubecl-cuda` (with defined counterparts for HIP, Metal, and wgpu) and reusable prepared reduce/compose launchers in `cubek-reduce`, preserving CubeCL's allocator, stream, context, numerics, compilation observer, CUDA graph capture, and provenance contracts (no parallel CUDA execution path in the bridge).
  - Precompute `ComposedBody` element-op strings once instead of cloning/serializing `serde_json::Value` per launch, and expose bounded prepared handles in `cubecl_torch/native/bridge` with explicit ownership, release, eviction, and captured-graph lifetime semantics.
- **Non-goals:** No changes to GPU reduction algorithms, codegen/PTX semantics, numerical policy, or operator/layout semantic coverage.

## Capabilities

### New Capabilities

<!-- None: all behavioral requirements extend existing runtime, bridge, and Inductor backend capabilities. -->

### Modified Capabilities

- `kernel-runtime`: Unify per-launch validation onto the stronger combined contract (including byte-interval output/output overlap and exact byte spans), align `LoadedKernel` caller-owned tensor `record_stream` with the opt-in PyTorch/bridge policy while preserving internal metadata lifetime/ordering, require free-threaded-safe launch scratch ownership, and require warm host parity across static, repeated dynamic, and unseen dynamic shapes.
- `inductor-backend`: Specify bounded, thread-safe warm dispatch caching of immutable legality, layout, selection, and preparation decisions with explicit publication, invalidation, eviction, and preserved per-launch runtime safety checks.
- `runtime-bridge`: Specify ecosystem-native prepared launch support in CubeCL/CubeK (with platform-independent counterparts for HIP/Metal/wgpu), prepared handle ownership/release/eviction/captured-graph lifetime semantics with per-launch runtime argument/metadata/workspace binding, and warm host cost gates across raw launch, wrapper, end-to-end `torch.compile`, unseen dynamic shapes, concurrent threads, graph capture, and matched training scoreboards.

## Impact

- **Python runtime & front end:** `cubecl_torch/runtime/launch.py`, `cubecl_torch/runtime/bridge.py`, `cubecl_torch/inductor/tuning.py`, `cubecl_torch/inductor/bridged.py`, `cubecl_torch/inductor/kernels.py`.
- **Rust bridge:** `cubecl_torch/native/bridge/src/lib.rs`, `cubecl_torch/native/bridge/src/composed.rs`, `cubecl_torch/native/bridge/src/fused.rs`.
- **CubeCL & CubeK ecosystem (`sources/`):** `sources/cubecl/crates/cubecl-runtime/src/{id/info.rs,server/base.rs,client.rs}`, `sources/cubecl/crates/cubecl-cuda/src/compute/{modules.rs,context.rs,server.rs}`, corresponding trait/default counterparts in `cubecl-hip`/`cubecl-metal`/`cubecl-wgpu`, and `sources/cubek/crates/cubek-reduce/src/{kernels/,compose/}`.
- **Benchmarks & tests:** New reproducible baseline/gate benchmark harness and raw baseline artifacts under `cubecl_torch/testing/`, plus expanded unit/integration tests for unified validation, cross-stream memory-pressure lifetime, free-threaded concurrency, cache eviction/invalidation, unseen dynamic shapes, CUDA graph capture, and matched training scoreboards.
