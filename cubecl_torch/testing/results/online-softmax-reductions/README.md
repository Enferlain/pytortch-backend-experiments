# Online Softmax Reductions Qualification (`4x9.10`)

Dual-GPU accuracy and intrinsic CUPTI GPU kernel timing qualification of `online-softmax-reductions` (`fmaximum`, `fmax`, and 1-/2-operand coupled `online_softmax_reduce` across CubeCL `cubecl-tile`, CubeK `cubek-reduce`, native cooperative emitter, and Inductor `post_grad` `prepare_softmax_online` overlay) against Inductor+Triton and independent `float64` / 50-digit `decimal.Decimal` references.

## Methodology

- **Harness:** [`qualify.py`](qualify.py)
- **CubeCL runtime:** `.venv/bin/python` (free-threaded Python 3.14t, GIL disabled, Triton absent, CUDA 13.0 NVRTC).
- **Triton reference:** `/home/imi/Projects/sd-scripts/.venv-wsl/bin/python` (pinned PyTorch 2.14.1 + Triton 3.8.0).
- **Timing:** Single-window intrinsic GPU kernel duration (`torch.profiler.ProfilerActivity.CUDA`, mean over one 30-iteration timed window per workload/backend after 10 warmup iterations and a 150 ms matmul boost-clock warm-up immediately before each timed region to prevent P8 idle-clock drops). Single-window measurements can show occasional boost/clock variance on the display-attached RTX 3090 (noted below for `softmax_2048x8192_f32` fwd).
- **Dtype scope:** The 24 dual-GPU timing workloads cover `float32`, `bfloat16`, and `float64` (forward and backward). `float16` end-to-end correctness (persistent, streaming, split, strided, causal `-inf`, nonfinite, and probability-mass checks) is covered separately in [`test_online_softmax.py`](../../test_online_softmax.py); `float16` timing will be included in the next relevant timing campaign rather than rerunning this sweep.
- **Raw captures:** [`rtx3080.json`](rtx3080.json), [`rtx3090.json`](rtx3090.json).

## Summary Results (CubeCL / Triton; `<1.00×` = CubeCL faster)

| Workload | RTX 3080 fwd (µs) | 3080 fwd ratio | 3080 fwd+bwd ratio | RTX 3090 fwd (µs) | 3090 fwd ratio | 3090 fwd+bwd ratio | CubeCL vs FP64 fwd err | Triton vs FP64 fwd err (3080) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `softmax_64x128_f32` | 1.7 vs 1.5 | 1.15× | 1.11× | 1.9 vs 1.6 | 1.13× | 1.09× | `6.3e-8` | `9.9e-8` |
| `softmax_64x128_bf16` | 1.8 vs 1.5 | 1.17× | 1.16× | 1.9 vs 1.8 | 1.10× | 1.10× | `1.9e-3` | `1.9e-3` |
| `log_softmax_64x128_f32` | 1.8 vs 1.6 | 1.15× | 1.14× | 2.1 vs 1.8 | 1.17× | 1.16× | `1.6e-6` | `1.9e-6` |
| `softmax_64x512_f32` | 1.9 vs 1.7 | 1.11× | 1.09× | 2.1 vs 1.9 | 1.07× | 1.11× | `1.4e-7` | `1.1e-7` |
| `softmax_64x512_bf16` | 1.8 vs 1.6 | 1.11× | 1.12× | 2.1 vs 1.9 | 1.12× | 1.12× | `1.7e-3` | `1.7e-3` |
| `log_softmax_64x512_f32` | 1.9 vs 1.7 | 1.14× | 1.19× | 2.2 vs 2.0 | 1.13× | 1.05× | `1.9e-6` | `1.9e-6` |
| `softmax_300x4096_f32` | 15.2 vs 16.1 | **0.95×** | **0.81×** | 11.9 vs 13.9 | **0.85×** | **0.87×** | `1.9e-7` | `1.9e-7` |
| `softmax_300x4096_bf16` | 7.8 vs 8.6 | **0.90×** | **0.95×** | 7.0 vs 8.4 | **0.83×** | **0.92×** | `1.9e-3` | `1.9e-3` |
| `log_softmax_300x4096_f32` | 14.9 vs 15.9 | **0.94×** | **0.88×** | 11.7 vs 12.5 | **0.94×** | **0.85×** | `2.0e-6` | `2.0e-6` |
| `softmax_2048x8192_f32` | 198.1 vs 206.6 | **0.96×** | **0.82×** | 181.5 vs 173.5 | 1.05× | **0.82×** | `1.7e-7` | `1.8e-7` |
| `softmax_2048x8192_bf16` | 101.8 vs 104.8 | **0.97×** | **0.95×** | 86.4 vs 87.3 | **0.99×** | **0.97×** | `1.9e-3` | `1.9e-3` |
| `log_softmax_2048x8192_f32` | 197.4 vs 206.1 | **0.96×** | **0.96×** | 164.8 vs 173.5 | **0.95×** | **0.96×** | `2.1e-6` | `2.1e-6` |
| `softmax_8x131072_f32` | 22.5 vs 21.1 | 1.07× | 1.12× | 18.9 vs 15.8 | 1.20× | 1.10× | `3.7e-9` | `8.8e-9` |
| `softmax_8x131072_bf16` | 11.7 vs 9.7 | 1.20× | 1.09× | 12.6 vs 11.3 | 1.11× | 1.09× | `1.1e-4` | `1.1e-4` |
| `log_softmax_8x131072_f32` | 22.4 vs 20.9 | 1.07× | 1.05× | 19.0 vs 15.9 | 1.20× | 1.08× | `2.2e-6` | `1.7e-6` |
| `softmax_8x65539_f32` | 12.3 vs 10.9 | 1.13× | 1.04× | 12.8 vs 10.1 | 1.27× | 1.16× | `4.8e-9` | `3.1e-9` |
| `softmax_8x65539_bf16` | 12.8 vs 11.3 | 1.13× | 1.15× | 12.6 vs 9.3 | 1.35× | 1.22× | `8.1e-4` | `8.1e-4` |
| `log_softmax_8x65539_f32` | 12.8 vs 11.2 | 1.15× | 1.08× | 13.3 vs 9.9 | 1.34× | 1.18× | `1.7e-6` | `1.7e-6` |
| `softmax_col_1024x128_f32` | 6.9 vs 6.5 | 1.06× | 1.12× | 8.0 vs 7.5 | 1.06× | 1.16× | `1.7e-7` | `1.7e-7` |
| `log_softmax_col_1024x128_f32` | 6.6 vs 6.2 | 1.06× | 1.13× | 7.5 vs 7.1 | 1.05× | 1.07× | `2.0e-6` | `2.0e-6` |
| `softmax_1024x4096_f64` | 1099.1 vs 1458.2 | **0.75×** | **0.76×** | 987.0 vs 1284.2 | **0.77×** | **0.79×** | `3.3e-16` | `4.4e-16` |
| `log_softmax_1024x4096_f64` | 676.9 vs 1092.6 | **0.62×** | **0.70×** | 619.0 vs 978.0 | **0.63×** | **0.74×** | `3.6e-15` | `3.6e-15` |
| `softmax_wide_16x4096_f32` | 3.2 vs 3.2 | 1.02× | 1.03× | 3.8 vs 3.5 | 1.08× | 1.07× | `9.1e-10` | `4.4e-10` |
| `softmax_wide_16x4096_f64` | 73.3 vs 103.7 | **0.71×** | **0.72×** | 86.7 vs 115.0 | **0.75×** | **0.72×** | `5.2e-18` | `3.5e-18` |

## Key Findings

1. **Accuracy:** All 24/24 forward + backward workloads match Inductor+Triton within dtype rounding noise against `float64` and 50-digit `decimal.Decimal` references (CubeCL `fwd_err` is identical across RTX 3080 and RTX 3090 on all 24 workloads; Triton differs only on `softmax_2048x8192_f32`: `1.81e-7` on 3080 vs `1.22e-7` on 3090):
   - `float32` probability-mass error `|sum(p) - 1| <= 2.15e-7` (actual max `2.1445e-7`), `float64 <= 6.7e-16` (`6.66e-16`), `bfloat16 <= 2.1e-3` (`2.05e-3`).
   - Wide-logit small probabilities (`[0, -20]` in `f32`, `[0, -70]` in `f64`) remain strictly positive (`min_prob = 1.004e-11` `f32`, `6.738e-33` `f64`) and match 50-digit `decimal.Decimal` within `2.31e-7` (`f32`, Triton `1.49e-7`) and `3.84e-16` (`f64`, Triton `2.53e-16`) max relative error.
2. **Kernel Count & Bandwidth:**
   - Streaming rows (`300×4096`, `2048×8192`, `1024×4096`) fuse into **1 kernel** via `OnlineSoftmaxPair` vector-max accumulation (`N + 1` exponentials per vector, 2 scalar state registers per chain), eliminating the 3rd DRAM read pass and beating Triton on RTX 3080 (`0.62×–0.97×` fwd, `0.70×–0.96×` fwd+bwd) and RTX 3090 (`0.63×–0.99×` fwd across 7/8 streaming cases, `0.72×–0.97×` fwd+bwd across all 8; the lone `1.05×` single-window spike on RTX 3090 `softmax_2048x8192_f32` fwd, `181.5 vs 173.5 µs`, runs the same forward kernel in `164.6 µs` = `0.95×` vs `173.0 µs` inside `fwd+bwd`).
   - Split rows (`8×131072`, `8×65539`) drop from 5 kernels to **3 kernels** (matching Triton's 3-kernel split schedule).
   - `float64` streaming rows beat Triton by **21–38%** (`0.62×–0.79×`) across both GPUs thanks to vector-max `exp` amortization.
3. **Remaining Microsecond Deltas (Tracked Separately):**
   - Split and strided-column 3-kernel schedules show small microsecond deltas vs Triton: even split `8×131072` (`1.07×–1.20×` fwd, `1.05×–1.12×` fwd+bwd), strided column `1024×128 dim=0` (`1.05×–1.06×` fwd, `1.07×–1.16×` fwd+bwd), and ragged split `8×65539` (`+1.4–1.6 µs` total 3-kernel fwd delta on 3080, `+2.7–3.4 µs` on 3090, split across Stage-0 native masked producer `cubecl5_*` per `4z8.25`, Stage-1 CubeK `n_1` scalar combine tracked by `zah.16`, and Stage-2 native pointwise `cubecl5_*`).
   - Short persistent rows (`64×128`, `64×512`) sit at `1.7–2.2 µs` vs Triton `1.5–2.0 µs` (`+0.2–0.31 µs` fwd launch-floor delta; `log_softmax_64x512_f32` fwd+bwd `+0.6 µs` on 3080). Medium-row multi-row block sizing is separately tracked on `4z8.40`.
