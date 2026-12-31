# Matmul Qualification — NVIDIA RTX PRO 6000 Blackwell Server Edition

| Case | CubeCL Def (us) | CubeCL AT (us) | Triton Def (us) | Triton AT (us) | AT Ratio (C/T) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `moss_mod_tiny_m_bf16` | 14.59 | 9.32 | 11.25 | 7.74 | 1.203x |
| `moss_mod_standalone_m4_bf16` | 10.02 | 7.58 | 9.73 | 5.74 | 1.321x |
| `sdxl_attn_out_bf16` | 24.65 | 9.90 | 8.71 | 8.11 | 1.221x |
| `anima_proj_fp16` | 16.13 | 8.62 | 7.27 | 6.15 | 1.402x |
| `krea2_fp32_res_bf16` | 19.92 | 9.90 | 8.42 | 10.55 | 0.938x |
| `sdxl_dx_nt_bf16` | 23.66 | 13.96 | 11.90 | 16.15 | 0.864x |
| `qwen_dw_skinny_tn_bf16` | 26.73 | 7.54 | 5.96 | 5.37 | 1.404x |
| `moss_large_ffn_bf16` | 58.88 | 58.88 | 58.62 | 55.69 | 1.057x |
| `medium_fp32_tf32` | 25.64 | 12.17 | 11.38 | 9.76 | 1.247x |
| `medium_fp32_ieee` | 19.60 | 19.59 | 18.78 | 20.54 | 0.954x |
| `bmm_heads_fp16` | 5.66 | 4.97 | 3.50 | 2.87 | 1.734x |
