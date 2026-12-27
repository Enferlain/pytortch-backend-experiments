# Multi-Dimensional Reductions Qualification (`multi-dim-reductions`, bead `4z8.7`)

Dual-GPU accuracy and warm-clock CUPTI kernel timing qualification comparing strict CubeCL (`COMPOSED_REDUCE` multi-segment physical layouts + host-proven `OpVecPlan` segmented vectorization) under isolated CPython 3.14t (`GIL=off`, `triton` absent) against pinned Inductor+Triton (`/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`, `GIL=on` after Triton import).

## Numerical Parity Against Pinned Inductor+Triton

Verified via automated differential test [`test_stage3_triton_differential_parity`](../test_multi_dim_reductions.py) (`1 passed`, GIL disabled, `triton` not loaded):

- **SDXL Downsample2D Conv2d bias gradients (`sum(dim=(0, 2, 3))`):** `(2, 320, 64, 64)`, `(2, 640, 32, 32)`, `(2, 1280, 16, 16)` in `float32` (`atol=1e-4, rtol=1e-4`) and `bfloat16` (`atol=1.0, rtol=2e-2` over `512..8192`-element sums) — **6/6 PASS**.
- **Dynamic `F.group_norm` forward + backward (`N > 1`, non-square `(H, W)`):** `(2, 32, 13, 9)` and `(3, 64, 7, 11)` outputs and `(x, weight, bias)` gradients within `1e-4` — **PASS** (`0` fallbacks in graceful mode, full strict fwd+bwd).
- **`F.batch_norm(..., training=True)` forward + backward:** `(2, 64, 16, 12)` outputs and `(x, weight, bias)` gradients within `1e-4` — **PASS**.
- **Contiguous multi-axis `F.layer_norm(x, (H, W))` forward + backward:** `(2, 32, 16, 12)` outputs and `x.grad` within `1e-4` — **PASS**.
- **Held-out odd/ragged non-contiguous `sum(dim=(0, 2, 3))`** on `(3, 17, 7, 11)` within `1e-4` — **PASS**.
- **Transposed multi-dim `argmax` / `argmin` with ties** (`transpose(0, 2)` on `(3, 5, 7)` where logical and physical orders disagree) — **0-diff exact `int64` match** (`torch.equal`).

## Dual-GPU Warm-Clock CUPTI Timing (3 Alternating Rounds)

Each case compiles first, runs a GPU clock warm-up immediately prior to profiling, warms up 8–15 iterations, and averages CUPTI CUDA kernel duration over 30–60 iterations across 3 alternating rounds (`cubecl`/`triton` order flipped each round). Table reports the 3-round median (µs) and `CubeCL / Triton` ratio (`< 1.0` = CubeCL faster).

| Workload | Shape / Dtype | RTX 3080 CubeCL (µs) | RTX 3080 Triton (µs) | 3080 Ratio | RTX 3090 CubeCL (µs) | RTX 3090 Triton (µs) | 3090 Ratio | CubeCL Realization |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `sdxl_bias_320x64_f32` | `(2, 320, 64, 64)` `f32` | 16.54 | 16.32 | **1.013×** | 14.59 | 14.33 | **1.018×** | `cube_compose_held` (`N=4`) |
| `sdxl_bias_320x64_bf16` | `(2, 320, 64, 64)` `bf16` | 9.54 | 9.34 | **1.022×** | 8.49 | 8.35 | **1.018×** | `cube_compose_held` (`N=8`) |
| `sdxl_bias_640x32_f32` | `(2, 640, 32, 32)` `f32` | 9.55 | 9.56 | **0.999×** | 8.40 | 8.55 | **0.982×** | `cube_compose_held` (`N=4`) |
| `sdxl_bias_640x32_bf16` | `(2, 640, 32, 32)` `bf16` | 5.13 | 5.77 | **0.890×** | 4.33 | 5.08 | **0.851×** | `cube_compose_held` (`N=8`) |
| `sdxl_bias_1280x16_f32` | `(2, 1280, 16, 16)` `f32` | 5.31 | 5.25 | **1.012×** | 4.70 | 4.45 | **1.057×** | `cube_compose_held` (`N=4`) |
| `sdxl_bias_1280x16_bf16` | `(2, 1280, 16, 16)` `bf16` | 2.78 | 2.82 | **0.985×** | 2.84 | 2.89 | **0.983×** | `plane_compose_held` (`N=8`) |
| `group_norm_dyn_fwdbwd` | `(2, 320, 32, 24)` `f32` | 57.15 | 87.29 | **0.655×** | 51.49 | 68.35 | **0.753×** | `cube_compose_held` (`N=4`) + pointwise |
| `batch_norm_train_fwdbwd` | `(2, 320, 32, 32)` `f32` | 24.62 | 22.03 | **1.118×** | 20.83 | 18.18 | **1.146×** | `cube_compose_held` (`N=4`) |
| `layer_norm_hw_fwdbwd` | `(2, 64, 32, 32)` `f32` | 6.09 | 5.20 | **1.172×** | 6.54 | 5.76 | **1.135×** | `cube_compose_held` (`N=4`) |
| `odd_ragged_023_f32` | `(3, 64, 17, 19)` `f32` | 2.04 | 1.92 | **1.065×** | 2.20 | 1.95 | **1.132×** | `cube_compose_held` (`N=1`) |

### Per-Kernel Attribution Notes

- **SDXL Downsample2D bias gradients (all 6 shapes/dtypes):** CubeCL's multi-segment `COMPOSED_REDUCE` achieves full 128-bit vector loads (`N=4` for `f32`, `N=8` for `bf16`) with `0.890×–1.022×` Triton on RTX 3080 and `0.851×–1.057×` Triton on RTX 3090.
- **Dynamic `F.group_norm` fwd+bwd:** CubeCL beats Triton on both GPUs (`0.655×` on 3080, `0.753×` on 3090), with both the multi-dim forward and backward reduction kernels matching or beating Triton (`6.22 + 5.80 = 12.02 µs` vs `8.64 + 6.13 = 14.77 µs` on RTX 3080).
- **`F.batch_norm` train fwd+bwd:** The backward multi-segment reduction matches Triton bit-for-bit in speed (`13.61 vs 13.46 µs` on 3080, `11.07 vs 11.06 µs` on 3090, `planes=8`). The `+2.5 µs` delta (`11.09 vs 8.51 µs` on 3080; `9.80 vs 7.36 µs` on 3090) comes solely from the forward Welford kernel selecting `planes=16` (`512` threads, `1` line/unit) under `welford-compose-carrier`'s existing `lines >= lanes * 16` pairwise accuracy rule (`sources/cubek/crates/cubek-reduce/src/compose/select.rs`), tracked on follow-up bead **`tdt`** (`pytortch-backend-experiments-tdt`).
- **`F.layer_norm(x, (H, W))` & `odd_ragged_023_f32`:** `F.layer_norm(x, (32, 32))` collapses cleanly to contiguous 1D `[128, 1024]` (`cube-held planes=4, lane=4` for both fwd and bwd, `+0.78–0.89 µs` total across 2 kernels from 128 single-row cubes vs Triton's multi-row persistent blocks — already tracked on bead **`4z8.40`**). `odd_ragged_023_f32` is a `2 µs` kernel (`+0.12 µs` on 3080, `+0.25 µs` on 3090) running scalar `N=1` as required by its odd inner segment `17*19 = 323`.
