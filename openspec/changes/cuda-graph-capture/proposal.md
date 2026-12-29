# Proposal

## Why

Every compiled optimizer helper in `sd-scripts` (such as `zero_power_via_newton_schulz_6` and `bias_rms`) runs with `torch.compile(fullgraph=True, mode="reduce-overhead")`, and small-batch / low-latency GPU workloads rely on CUDA graph replay to amortize Python and driver launch overhead. Today the CubeCL backend forces `"triton.cudagraphs": False` in `cubecl_torch/inductor/backend.py`, does not accept `mode`/`options` from `torch.compile`, and refuses capture in the native `LoadedKernel` launcher (`cubecl_torch/runtime/launch.py`), leaving a standing deviation in the workload scoreboard (`4z8.10`) even though the CubeCL/CubeK runtime bridge and Inductor's `cudagraph_trees` are already capture-capable.

Enabling CUDA graph capture now — before introducing new kernel classes (`scan`/`sort`/`bucketize` in `4x9.13` and matmul/conv templates in `4x9.14`) — eliminates the optimizer scoreboard deviation and guarantees every future kernel class is capture-safe from day one.

## What Changes

- **Native runtime capture-safe metadata & launch (`cubecl_torch/native/launcher.c`, `cubecl_torch/runtime/native.py`, `cubecl_torch/runtime/launch.py`):**
  - Remove the capture refusal in `LoadedKernel.__call__` and `_info_entry`.
  - Reuse CubeCL's `WordWriter` mechanism (`sources/cubecl/crates/cubecl-cuda/src/compute/words.rs`) in the native launcher: add `stage5_write_words` to `launcher.c` using embedded minimal `sm_70` PTX loaded once per CUDA context to write metadata words via by-value kernel parameters (256-word chunks).
  - Outside capture, keep the existing cached immutable metadata fast path untouched. Inside capture (`torch._C._cuda_isCurrentStreamCapturing()`), allocate a fresh `uint64` device tensor from the active capture's private memory pool (never inserted into `_metadata`), populate it on the capture stream via `stage5_write_words` (zero host memory reads, zero `cudaMemcpy`, zero cross-stream `cudaEvent` waits, zero `record_stream`), and launch the kernel so replay is immune to metadata cache eviction and `LoadedKernel` GC.
  - Preserve capture safety for `LoadedKernel.prepared()`/`batch()` (explicitly disallowing offline timing batch helpers inside capture).
- **Capture-safe `TunedKernel` dispatch (`cubecl_torch/inductor/tuning.py`):**
  - Keep Inductor's standard eager-warmup-then-record flow fast on `_fast_dispatch` and deterministic `tuning_bypass` paths (CubeK `CUBEK_RULE`, RNG/`read_write` `vector_pointwise`, indirect/`read_write` scalar reduction).
  - If a legacy `first_use` kernel misses `_fast_dispatch` while the target device's current stream is capturing (e.g., manual `with torch.cuda.graph(g): compiled(x)` without prior warmup, `skip_cudagraph_warmup=True`, or unseen dynamic shape inside capture), never invoke GPU benchmarking/synchronization/`compare().item()` inside capture; execute the deterministic fallback/baseline plan cleanly for that capture without polluting persistent `_selections` or `_fast_dispatch`.
- **Inductor `mode` / `options` / `reset` wiring (`cubecl_torch/inductor/backend.py`):**
  - Accept `mode=None` and `options=None` in `compile_backend` (forwarded by PyTorch's `_TorchCompileWrapper`), supporting `mode="default"`, `mode="reduce-overhead"`, and `options={"triton.cudagraphs": bool, ...}` (validating option names/types and refusing unsupported modes such as `"max-autotune"` / `"max-autotune-no-cudagraphs"` with clear `UnsupportedPolicyContract` or `ValueError` errors rather than silently dropping them).
  - Stop forcing `"triton.cudagraphs": False` in `_compile`; default `triton.cudagraphs` to the active Inductor config unless overridden by `mode` or `options`.
  - Expose `compile_backend.reset()` (invoked by `torch._dynamo.reset()` through `_TorchCompileWrapper.reset()`) to reset Inductor CUDA graph trees cleanly, matching `backend="inductor"`.
  - Preserve existing graceful-fallback safety (`EagerFallbackOutputCode.post_compile` disables CUDA graphs on eager inner-graph fallbacks; `fallback="graceful"` with `mode="reduce-overhead"` keeps supported graphs captured and non-capturable graphs safe).
- **Scoreboard, contracts, coverage inventory & dual-GPU qualification:**
  - Remove the `mode="reduce-overhead"` drop/deviation in `scoreboard/run_one.py` and verify the `optimizer` workload (`newton_schulz_6` + `bias_rms`) captures and replays (`cuda_graph_launches > 0`, `0` config deviations) on RTX 3080 and RTX 3090 against Inductor+Triton.
  - Replace the historical capture-refusal contract (`test_contracts_runtime.py::test_capture_refused`, `contract_inventory.py` `H-CAPTURE`) with comprehensive native, bridged, mixed, and end-to-end `mode="reduce-overhead"` capture/replay tests (including metadata eviction/GC, static-input in-place mutations, Philox RNG advancement, dynamic shape capture, graceful fallback, and free-threaded `GIL=off` / `triton`-absent verification).
  - Update `cubecl_torch/testing/coverage_inventory.{py,md}` (`CUDA graph capture (reduce-overhead)` -> `implemented`), `docs/architecture.md`, and `cubecl_torch/README.md`.

## Capabilities

### New Capabilities

- `cuda-graph-capture`: End-to-end CUDA graph capture and `mode="reduce-overhead"` execution across `torch.compile`, Inductor `cudagraph_trees`, native and bridged CubeCL kernels, capture-safe selection, in-place static-input mutations, RNG replay, graceful fallback interaction, and dual-GPU optimizer qualification.

### Modified Capabilities

- `kernel-runtime`: Native `LoadedKernel` supports CUDA graph capture and replay using parameter-only device metadata writes into the capture pool instead of refusing capture.
- `inductor-backend`: `compile_backend` accepts `mode` and `options` (`"default"`, `"reduce-overhead"`, `triton.cudagraphs`), honors active `triton.cudagraphs` config instead of forcing it off, and exposes `reset()` to clean up CUDA graph trees.

## Impact

- **Native launcher:** `cubecl_torch/native/launcher.c` (rebuilt via `cubecl_torch/native/build.sh`; zero changes to `sources/cubecl` or `sources/cubek`).
- **Python runtime & Inductor frontend:** `cubecl_torch/runtime/{native,launch}.py`, `cubecl_torch/inductor/{backend,tuning}.py`.
- **Scoreboard & tests:** `scoreboard/run_one.py`, `scoreboard/README.md`, `cubecl_torch/testing/{test_contracts_runtime,contract_inventory,coverage_inventory}.py`, new `cubecl_torch/testing/test_cuda_graph_capture.py`, and dual-GPU qualification artifacts under `cubecl_torch/testing/results/cuda-graph-capture/`.
- **Docs & specs:** `docs/architecture.md`, `cubecl_torch/README.md`, `openspec/specs/{cuda-graph-capture,kernel-runtime,inductor-backend}/spec.md`.
- **Compatibility:** Existing default `torch.compile(fn, backend=compile_backend)` keeps `triton.cudagraphs = False` by default (zero behavioral change to existing tests or the 336-case corpus manifest); callers who pass `mode="reduce-overhead"`, `options={"triton.cudagraphs": True}`, or `config.patch({"triton.cudagraphs": True})` get real CUDA graph capture and replay.
