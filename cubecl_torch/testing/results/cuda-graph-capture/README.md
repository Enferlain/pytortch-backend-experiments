# CUDA Graph Capture (`mode="reduce-overhead"`) Dual-GPU Qualification

Qualification evidence for OpenSpec change `cuda-graph-capture` (Bead `pytortch-backend-experiments-4z8.10`).

## Environment & Methodology

- **CubeCL path:** `.venv/bin/python` (isolated free-threaded CPython 3.14t, `gil_enabled == False`, `triton_imported == False`).
- **Triton reference path:** `/home/imi/Projects/sd-scripts/.venv-wsl/bin/python` (`gil_enabled == True`, `triton_imported == True`).
- **Hardware:** NVIDIA GeForce RTX 3080 (`cuda:1`, headless) and NVIDIA GeForce RTX 3090 (`cuda:0`, display).
- **Clock discipline:** Each worker runs a 250 ms FP16 matmul warm-up before starting and a 50 ms clock warm-up before each case's steady-state measurement window. Raw `nvidia-smi` readings before and after each run are preserved in [`rtx3080.json`](rtx3080.json) and [`rtx3090.json`](rtx3090.json).
- **Four axes measured separately per workload & mode (`default` vs `reduce-overhead`):**
  1. **Host dispatch overhead (`host_enqueue_us`):** Pure CPU wall time per back-to-back async enqueue without synchronizing inside the loop.
  2. **Steady-state latency (`steady_gpu_us`, `steady_wall_us`, `gpu_kernel_us`):** Sync-to-sync CUDA-event median per-step latency (`steady_gpu_us`, which includes the host dispatch gap on microsecond graphs because `torch.cuda.synchronize()` precedes `start.record()`), synchronized wall median (`steady_wall_us`), and CUPTI-profiled intrinsic CUDA kernel sum during a single steady-state step (`gpu_kernel_us`, immune to host launch gaps, with `cuda_graph_launches` count).
  3. **Capture cost (`call1_compile_warmup_ms`, `call2_capture_or_warm_ms`):** Separate wall time of call 1 (compile + `CUDAWarmupNode` warmup) and call 2 (graph recording under `reduce-overhead`, vs warm execution under `default`). Note that within each backend worker, `mode="default"` runs before `mode="reduce-overhead"` sharing the worker's temp compiler cache, so `default` absorbs cold first-use tuning on `optimizer_workload` while `reduce-overhead` reflects cache-warm capture.
  4. **Incremental peak memory (`peak_alloc_mib`, `peak_reserved_mib`):** Total incremental peak allocated/reserved memory delta above pre-case baseline (includes warmup/compile and live tensors in addition to graph-private pool memory; future captures should isolate graph-private pool memory separately).
- **Numerical error column scope:** `error_rel_l2` in `rtx3080.json` / `rtx3090.json` is recorded from call 1 (post-compile warmup output `out1`) against the eager reference; dedicated captured-replay correctness across updated inputs is verified by [`test_cuda_graph_capture.py`](../../test_cuda_graph_capture.py) and [`test_contracts_runtime.py`](../../test_contracts_runtime.py). Future benchmark captures should additionally compare steady-state replay outputs against step-matched references.

## Reproduction

```bash
.venv/bin/python cubecl_torch/testing/results/cuda-graph-capture/qualify.py \
    --gpu 3080 --out cubecl_torch/testing/results/cuda-graph-capture/rtx3080.json
.venv/bin/python cubecl_torch/testing/results/cuda-graph-capture/qualify.py \
    --gpu 3090 --out cubecl_torch/testing/results/cuda-graph-capture/rtx3090.json
```

## Results — NVIDIA GeForce RTX 3080 (`rtx3080.json`)

| Workload | `cudaGraphLaunch` (C / T) | Call 1 (Warmup) Rel L2 Err (C / T) | Host Enqueue `def -> ro` (µs, C) | Host Enqueue `ro` C/T | Steady GPU `ro` (µs, C / T) | Steady GPU C/T | Steady Wall `ro` (µs, C / T) | Capture Call 2 `ro` (ms, C / T) | Incr. Peak Alloc `ro` (MiB, C / T) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `small_pointwise_chain` | 1 / 1 | 7.05e-8 / 6.43e-8 | 884.0 -> 234.7 (3.77×) | **0.794×** | 380.3 / 429.9 | **0.885×** | 437.9 / 643.6 (**0.680×**) | 44.81 / 43.13 (1.04×) | 8.06 / 8.06 (+0.00) |
| `small_reduction_layernorm` | 1 / 1 | 6.00e-8 / 6.77e-8 | 201.8 -> 215.9 (0.93×) | 1.050× | 251.2 / 266.5 | **0.942×** | 308.2 / 341.3 (**0.903×**) | 4.80 / 5.06 (**0.95×**) | 8.07 / 8.07 (+0.00) |
| `adamw_static_step` | 1 / 1 | 1.88e-9 / 9.87e-10 | 173.1 -> 147.2 (1.18×) | 1.042× | 187.7 / 203.0 | **0.925×** | 242.7 / 267.7 (**0.906×**) | 6.03 / 5.39 (1.12×) | 10.25 / 10.25 (+0.00) |
| `softmax_streaming` | 1 / 1 | 5.77e-8 / 6.96e-8 | 173.3 -> 181.8 (0.95×) | **0.966×** | 246.8 / 227.3 | 1.086× | 302.3 / 288.7 (1.047×) | 4.79 / 4.80 (1.00×) | 9.50 / 9.50 (+0.00) |
| `optimizer_workload` | 14 / 14 | 3.84e-3 / 3.84e-3 | 57719 -> 43354 (1.33×) | 1.005× | 71611 / 71014 | 1.008× | 71835 / 71307 (1.007×) | 151.6 / 265.0 (**0.57×**) | 356.35 / 356.35 (+0.00) |

- **Non-capturing CubeCL warm dispatch (`pointwise 4096`, 500 iters):** direct `LoadedKernel` `33.6 µs`/launch (in line with the pre-change warm-dispatch baseline in `cubecl_torch/testing/results/host-overhead.json`), full `torch.compile` wrapper `145.3 µs`/call.

## Results — NVIDIA GeForce RTX 3090 (`rtx3090.json`)

| Workload | `cudaGraphLaunch` (C / T) | Call 1 (Warmup) Rel L2 Err (C / T) | Host Enqueue `def -> ro` (µs, C) | Host Enqueue `ro` C/T | Steady GPU `ro` (µs, C / T) | Steady GPU C/T | Steady Wall `ro` (µs, C / T) | Capture Call 2 `ro` (ms, C / T) | Incr. Peak Alloc `ro` (MiB, C / T) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `small_pointwise_chain` | 1 / 1 | 5.91e-8 / 7.81e-8 | 548.7 -> 233.4 (2.35×) | **0.817×** | 322.1 / 426.7 | **0.755×** | 431.2 / 623.4 (**0.692×**) | 47.24 / 57.01 (**0.83×**) | 8.06 / 8.06 (+0.00) |
| `small_reduction_layernorm` | 1 / 1 | 5.97e-8 / 8.49e-8 | 201.4 -> 193.9 (1.04×) | **0.864×** | 252.0 / 325.8 | **0.774×** | 335.4 / 474.5 (**0.707×**) | 4.79 / 5.08 (**0.94×**) | 8.07 / 8.07 (+0.00) |
| `adamw_static_step` | 1 / 1 | 6.11e-10 / 5.05e-10 | 196.6 -> 202.4 (0.97×) | 1.232× | 256.7 / 215.0 | 1.194× | 369.5 / 368.4 (1.003×) | 7.83 / 6.48 (1.21×) | 10.25 / 10.25 (+0.00) |
| `softmax_streaming` | 1 / 1 | 7.61e-8 / 5.87e-8 | 183.4 -> 205.5 (0.89×) | 1.134× | 225.2 / 237.7 | **0.947×** | 302.2 / 309.4 (**0.977×**) | 6.99 / 5.50 (1.27×) | 9.50 / 9.50 (+0.00) |
| `optimizer_workload` | 14 / 14 | 4.39e-3 / 4.39e-3 | 61165 -> 50761 (1.20×) | 1.054× | 80191 / 97322 | **0.824×** | 80482 / 97940 (**0.822×**) | 244.4 / 142.4 (1.72×) | 356.35 / 356.35 (+0.00) |

- **Non-capturing CubeCL warm dispatch (`pointwise 4096`, 500 iters):** direct `LoadedKernel` `60.5 µs`/launch (display GPU), full `torch.compile` wrapper `192.7 µs`/call.

## Key Observations

- **Exact incremental peak allocated memory parity:** `peak_alloc_mib` (total incremental peak allocation above pre-case baseline) matches Inductor+Triton to **+0.00 MiB** across all 5 workloads on both RTX 3080 and RTX 3090. Per-device `_metadata_pool` isolation prevents any `LoadedKernel` metadata tensor from entering `cudagraph_trees`'s private memory pool during `CUDAWarmupNode` warmup (adding a single 2 MiB caching-allocator segment in `peak_reserved_mib` on `adamw_static_step`: `6.0` vs `4.0 MiB` on both GPUs). Because `default` runs cold before warm `reduce-overhead` in the same worker, `optimizer_workload`'s `delta_alloc_vs_default_mib` (`-301.57 MiB` in JSON) reflects cold first-use tuning scratch buffers during `default` call 1 rather than a graph reduction.
- **Host overhead collapse on multi-kernel graphs:** Collapsing 16 kernels in `small_pointwise_chain` into 1 `cudaGraphLaunch` reduces CubeCL host enqueue time by **3.77×** on RTX 3080 (`884.0 -> 234.7 µs`, `0.794×` Triton) and **2.35×** on RTX 3090 (`548.7 -> 233.4 µs`, `0.817×` Triton). On single-kernel graphs, `cudagraph_trees`'s ~180–210 µs Python tree-manager wrapper dominates host time identically for both backends (and accounts for the ~190–250 µs sync-to-sync `steady_gpu_us` on microsecond kernels).
- **Scoreboard `optimizer` workload:** Runs with `config_deviations == []`, `14 / 14` `cudaGraphLaunch` calls, identical eager-matching numerical error (`3.84e-3` on 3080, `4.39e-3` on 3090; exact match reflects step-over-step stateful optimizer comparison), `1.005×`–`1.008×` Triton on RTX 3080 and `0.824×` Triton on RTX 3090, and `gil_enabled == False` throughout.
- **Intrinsic GPU kernel duration note (`gpu_kernel_us`):** Captured native `LoadedKernel` launches record one tiny `stage5_write_words` parameter-write node (~1.5 µs GPU time) before each native kernel to populate capture-pool metadata without `cuMemcpyHtoDAsync`. This adds ~2 µs on 1-kernel `adamw_static_step` (`5.3` vs `3.0 µs` on 3080, `5.3` vs `3.5 µs` on 3090) and ~25 µs across the 16 native kernels in `small_pointwise_chain` (`50.4` vs `24.8 µs` on 3080, `19.5` vs `16.8 µs` on 3090), while end-to-end `steady_gpu_us` and `steady_wall_us` remain faster than Triton (`0.885×`/`0.680×` on 3080, `0.755×`/`0.692×` on 3090). Bridged CubeK kernels (`softmax_streaming`) pass metadata directly without `stage5_write_words`, matching Triton's intrinsic GPU kernel duration (`15.9` vs `15.5 µs` on 3080, `17.2` vs `17.2 µs` on 3090).
