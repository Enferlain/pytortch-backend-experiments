# Dual-GPU Qualification: `scan-sort-bucketize` (4x9.13)

Reproducible dual-GPU qualification comparing `cubecl_torch.inductor` (`.venv/bin/python`,
free-threaded CPython 3.14t, GIL off, Triton absent) against Inductor+Triton
(`/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`, PyTorch 2.14.1+cu130, Triton 3.8.0) on
**NVIDIA GeForce RTX 3080 (`cuda:1`)** and **NVIDIA GeForce RTX 3090 (`cuda:0`)**.

- **Harness:** [`qualify.py`](qualify.py)
- **Raw captures:**
  - [`rtx3080_cubecl.json`](rtx3080_cubecl.json) vs [`rtx3080_triton.json`](rtx3080_triton.json)
  - [`rtx3090_cubecl.json`](rtx3090_cubecl.json) vs [`rtx3090_triton.json`](rtx3090_triton.json)
- **Methodology:** Sequential one-GPU-job-at-a-time execution with per-case ~50 ms FP32 GEMM
  clock warm-up, steady-state CUPTI GPU kernel time (`gpu_us`), warm CUDA-event latency (`evt_us`),
  incremental peak allocation (`peak_delta_mib`), and steady-state output/gradient error asserted
  against eager PyTorch (`max_abs_err <= 1e-3`, `grad_max_abs_err <= 1e-3`). All 20 forward and
  backward CubeCL cases executed with **0 fallbacks**. All figures below come verbatim from the
  four committed JSON captures.

## Forward Results (CUPTI `gpu_us`, Peak VRAM, Accuracy)

| Workload | RTX 3080 CubeCL | RTX 3080 Triton | 3080 Ratio | RTX 3090 CubeCL | RTX 3090 Triton | 3090 Ratio | Peak VRAM (CubeCL / Triton) | Max Abs Err (CubeCL) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bucketize_262k_4096` | 14.36 µs | 15.51 µs | **0.93×** | 14.69 µs | 12.52 µs | 1.17× | 2.00 / 2.00 MiB | 0.0 (exact) |
| `searchsorted_sorter_262k` | 25.22 µs | 26.58 µs | **0.95×** | 25.37 µs | 23.30 µs | 1.09× | 2.00 / 2.00 MiB | 0.0 (exact) |
| `cumsum_2d_1024x512_f32` | 4.61 µs | 4.23 µs | 1.09× | 5.31 µs | 4.15 µs | 1.28× | 2.00 / 2.00 MiB | 3.05e-5 (matches Triton) |
| `cumsum_1d_1M_i32_split` | 24.03 µs | 24.49 µs | **0.98×** | 20.54 µs | 24.08 µs | **0.85×** | 4.00 / 4.03 MiB | 0.0 (exact) |
| `cumsum_1d_1M_i64_split` | 36.78 µs | 48.85 µs | **0.75×** | 33.55 µs | 43.59 µs | **0.77×** | 8.01 / 8.09 MiB | 0.0 (exact) |
| `cumprod_2d_512x256_f32` | 2.68 µs | 2.19 µs | 1.22× | 2.67 µs | 2.22 µs | 1.20× | 0.50 / 0.50 MiB | 2.15e-6 (matches Triton) |
| `logcumsumexp_2d_1024x512_f32` | 10.59 µs | 13.11 µs | **0.81×** | 11.07 µs | 14.63 µs | **0.76×** | 2.00 / 2.00 MiB | 3.34e-6 |
| `cummax_2d_1024x512_f32` | 14.90 µs | 13.87 µs | 1.07× | 13.10 µs | 12.72 µs | 1.03× | 6.00 / 6.00 MiB | 0.0 (exact) |
| `cummin_2d_1024x512_f32` | 14.50 µs | 13.88 µs | 1.04× | 12.80 µs | 12.73 µs | 1.01× | 6.00 / 6.00 MiB | 0.0 (exact) |
| **`masked_scatter_1M_f32`** | **43.07 µs** | 42.92 µs | **1.00×** | **38.41 µs** | 41.30 µs | **0.93×** | **4.01 / 4.09 MiB** | **0.0 (exact)** |
| `sort_4096x32_f32_stable` | 16.37 µs | 7.23 µs | 2.27× | 16.30 µs | 6.13 µs | 2.66× | 1.50 / 1.50 MiB | 0.0 (exact) |
| `sort_2048x128_f32_stable` | 35.45 µs | 20.82 µs | 1.70× | 40.36 µs | 19.35 µs | 2.09× | 3.00 / 3.00 MiB | 0.0 (exact) |
| `sort_1024x512_f32_unstable` | 85.70 µs | 116.65 µs | **0.73×** | 80.01 µs | 121.18 µs | **0.66×** | 6.00 / 6.00 MiB | 0.0 (exact) |
| `sort_1024x512_f32_stable` | 104.98 µs | 164.71 µs | **0.64×** | 91.80 µs | 170.48 µs | **0.54×** | 6.00 / 6.00 MiB | 0.0 (exact) |
| `sort_1024x512_i64_stable` | 135.11 µs | 381.45 µs | **0.35×** | 109.79 µs | 365.13 µs | **0.30×** | 8.00 / 8.00 MiB | 0.0 (exact) |
| `topk_1024x512_k16_decomp` | 137.17 µs | 161.28 µs | **0.85×** | 110.78 µs | 171.53 µs | **0.65×** | 6.06 / 6.00 MiB | 0.0 (exact) |

## Representative Backward Results (CUPTI `gpu_us`, Gradient Accuracy)

| Workload | RTX 3080 CubeCL | RTX 3080 Triton | 3080 Ratio | RTX 3090 CubeCL | RTX 3090 Triton | 3090 Ratio | Grad Max Abs Err (CubeCL / Triton) | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cumsum_bwd_256x256` | 21.31 µs | 11.43 µs | 1.86× | 19.88 µs | 12.19 µs | 1.63× | 0.0 / 0.0 | 0 |
| `logcumsumexp_bwd_256x256` | 43.27 µs | 15.89 µs | 2.72× | 37.89 µs | 16.76 µs | 2.26× | 1.91e-5 / 3.05e-5 | 0 |
| `sort_bwd_256x128` | 64.78 µs | 13.06 µs | 4.96× | 56.66 µs | 28.72 µs | 1.97× | 0.0 / 0.0 | 0 |
| `topk_bwd_256x128` | 73.58 µs | 11.58 µs | 6.35× | 63.73 µs | 12.18 µs | 5.23× | 0.0 / 0.0 | 0 |

## Key Closures & Tracked Follow-Ups

1. **`masked_scatter` peak VRAM and latency closure (vs `4x9.12`):** Fusing `SplitScan` with
   `_unsafe_masked_index` and `where` into one `cubek-scan` kernel eliminated the intermediate
   `int64` cumsum buffer, cutting 1M-element peak allocation from **16.02 MiB → 4.012 MiB**
   (beating Triton's `4.094 MiB`) and closing GPU execution latency from **1.5–1.9× Triton →
   1.00× on RTX 3080 (`43.07` vs `42.92 µs`) and 0.93× on RTX 3090 (`38.41` vs `41.30 µs`)**.
2. **`P = 512` `sort` & `topk` advantage:** CubeCL's rolled-loop `cubek-sort` is **1.18×–3.33×
   faster than Triton** across all four `P = 512` forward workloads (`sort_1024x512_f32_unstable`:
   1.36×–1.51×; `sort_1024x512_f32_stable`: 1.57×–1.86×; `sort_1024x512_i64_stable`: 2.82×–3.33×;
   `topk_1024x512_k16_decomp`: 1.18×–1.55×) while compiling in ~15 seconds total vs several
   minutes for Triton's unrolled bitonic sort.
3. **Tracked follow-up — short-row `sort` (`P <= 128`) & tiny backward microbenchmarks:**
   - `cubek-sort` currently assigns 1 warp per cube (`cube_dim = 32`) for `P <= 128`
     (`sort_4096x32_f32_stable`: 2.27×–2.66× Triton; `sort_2048x128_f32_stable`: 1.70×–2.09×
     Triton; also the dominant kernel in `sort_bwd_256x128` and `topk_bwd_256x128`), capping
     Ampere occupancy at 16 warps/SM vs Triton's multi-row blocks (`XBLOCK = 2..4`).
   - Additionally, on the 4 tiny backward graphs (`256×128` / `256×256`), per-step autograd host
     gaps between ~1–15 µs kernels let WSL GPU clocks step down during back-to-back CUPTI sessions
     after 16 preceding forward profiles (every kernel including PyTorch's `Memcpy DtoD` and
     `FillFunctor` scales down together; e.g., `sort_bwd_256x128` measures ~23.8 µs at steady P0
     clocks when profiled standalone vs 64.78 µs at the end of the 20-case run). Multi-row
     packing (`rows_per_cube`) in `cubek-sort` is tracked in follow-up bead
     `pytortch-backend-experiments-5kr`.
