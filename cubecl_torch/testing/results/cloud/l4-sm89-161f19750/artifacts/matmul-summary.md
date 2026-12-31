# Matmul Qualification — NVIDIA L4

| Case | CubeCL Def (us) | CubeCL AT (us) | Triton Def (us) | Triton AT (us) | AT Ratio (C/T) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `moss_mod_tiny_m_bf16` | 22.61 | 27.29 | 24.62 | 25.37 | 1.076x |
| `moss_mod_standalone_m4_bf16` | 25.50 | 18.65 | 27.45 | 25.87 | 0.721x |
| `sdxl_attn_out_bf16` | 84.56 | 21.34 | 26.47 | 25.20 | 0.847x |
| `anima_proj_fp16` | 54.56 | 17.89 | 19.51 | 22.00 | 0.813x |
| `krea2_fp32_res_bf16` | 88.39 | 37.51 | 38.16 | 42.30 | 0.887x |
| `sdxl_dx_nt_bf16` | 122.40 | 39.55 | 44.97 | 45.48 | 0.870x |
| `qwen_dw_skinny_tn_bf16` | 51.76 | 9.72 | 9.50 | 10.15 | 0.957x |
| `moss_large_ffn_bf16` | 289.15 | 290.85 | 293.89 | 290.76 | 1.000x |
| `medium_fp32_tf32` | 75.05 | 35.19 | 33.31 | 36.27 | 0.970x |
| `medium_fp32_ieee` | 72.69 | 64.94 | 74.68 | 72.75 | 0.893x |
| `bmm_heads_fp16` | 11.83 | 8.88 | 7.84 | 9.55 | 0.930x |
