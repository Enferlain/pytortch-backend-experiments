# Conv Qualification — NVIDIA RTX PRO 6000 Blackwell Server Edition

| Case | CubeCL Def (us) | CubeCL AT (us) | Triton Def (us) | Triton AT (us) | AT Ratio (C/T) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sdxl_stem_c4_bf16` | 14.37 | 12.49 | 35.11 | 13.66 | 0.915x |
| `sdxl_l0_res_bf16` | 29.67 | 29.71 | 27.22 | 27.60 | 1.076x |
| `sdxl_l1_res_bf16` | 31.72 | 31.71 | 30.06 | 30.11 | 1.053x |
| `sdxl_l2_res_bf16` | 47.03 | 46.45 | 43.49 | 43.69 | 1.063x |
| `sdxl_down_s2_fp16` | 23.90 | 23.71 | 22.27 | 22.62 | 1.049x |
| `sdxl_l1_tf32` | 34.94 | 34.99 | 33.55 | 33.62 | 1.041x |
| `sdxl_l1_ieee` | 196.07 | 196.96 | 194.58 | 195.37 | 1.008x |
| `sdxl_l0_dx_s1_bf16` | 25.75 | 27.24 | 25.59 | 25.67 | 1.061x |
| `sdxl_l0_dw_s1_bf16` | 35.86 | 36.93 | 35.14 | 35.10 | 1.052x |
| `sdxl_down_dx_s2_bf16` | 27.01 | 28.46 | 26.87 | 26.93 | 1.057x |
| `sdxl_l0_nchw_bf16` | 69.40 | 69.35 | 30.54 | 35.17 | 1.972x |
