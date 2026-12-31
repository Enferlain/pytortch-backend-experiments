# Checkpoint 3 Dual-GPU Conv2d Qualification Summary

Compares CubeCL native NHWC Conv2d templates (`default` deferred selection and `max-autotune-no-cudagraphs`) against:
1. **cuDNN + compiled CubeCL epilogue** (`inductor_extern` cuDNN + CubeCL pointwise epilogue), and
2. **Inductor+Triton** (`default` and `max-autotune-no-cudagraphs`) at matched BF16, FP16, FP32 TF32, and FP32 IEEE policies.

## NVIDIA GeForce RTX 3080 (`rtx3080`)

**Task 3.1 `sdxl_l0_res` vectorized bias check:** no-bias `281.4 µs` (`out_width=8`) vs with-bias `324.5 µs` (`out_width=8`), overhead ratio `1.15x` (prior scalar-store regression was ~2.5x).

Intrinsic GPU kernel latency (µs, 10-op CUDA Graph replay at locked P0 clocks; end-to-end Python call times preserved in JSON):

| Case | Role | Dtype / Policy | cuDNN+CubeCL Epi (µs) | CubeCL Default (µs) | CubeCL Max-Autotune (µs) | Triton Default (µs) | Triton Max-Autotune (µs) | CubeCL-AT vs cuDNN+Epi | CubeCL-AT vs Triton-AT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sdxl_stem_c4_bf16` | fwd_nhwc_stem | bfloat16 | 97.6 | 48.6 (T) | 43.7 (T) | 92.4 | 126.7 | 2.23x | 2.90x |
| `sdxl_l0_res_bf16` | fwd_nhwc_fused | bfloat16 | 112.8 | 118.9 (E) | 115.6 (E) | 169.8 | 105.9 | 0.98x | 0.92x |
| `sdxl_l1_res_bf16` | fwd_nhwc_fused | bfloat16 | 136.0 | 131.7 (E) | 135.0 (E) | 186.8 | 118.9 | 1.01x | 0.88x |
| `sdxl_l2_res_bf16` | fwd_nhwc_fused | bfloat16 | 117.5 | 123.2 (E) | 126.2 (E) | 120.0 | 122.3 | 0.93x | 0.97x |
| `sdxl_down_s2_fp16` | fwd_nhwc_s2 | float16 | 93.2 | 86.9 (E) | 87.3 (E) | 77.3 | 129.8 | 1.07x | 1.49x |
| `sdxl_l1_tf32` | fwd_nhwc_tf32 | float32 (TF32) | 132.4 | 128.1 (E) | 127.1 (E) | 247.1 | 1124.1 | 1.04x | 8.85x |
| `sdxl_l1_ieee` | fwd_nhwc_ieee | float32 (IEEE) | 161.8 | 165.1 (E) | 151.6 (E) | 152.6 | 154.2 | 1.07x | 1.02x |
| `sdxl_l0_dx_s1_bf16` | bwd_dx_nhwc | bfloat16 | 117.2 | 117.7 (E) | 123.8 (E) | 109.1 | 108.5 | 0.95x | 0.88x |
| `sdxl_l0_dw_s1_bf16` | bwd_dw_nhwc | bfloat16 | 196.6 | 192.3 (E) | 198.2 (E) | 194.9 | 198.7 | 0.99x | 1.00x |
| `sdxl_down_dx_s2_bf16` | bwd_dx_phased | bfloat16 | 76.2 | 73.0 (E) | 73.1 (E) | 68.7 | 68.8 | 1.04x | 0.94x |
| `sdxl_l0_nchw_bf16` | fwd_nchw_fused | bfloat16 | 187.5 | 193.9 (E) | 192.3 (E) | 281.5 | 992.6 | 0.97x | 5.16x |

*(T) = CubeK Conv2d template selected; (E) = cuDNN `inductor_extern` selected.*

## NVIDIA GeForce RTX 3090 (`rtx3090`)

**Task 3.1 `sdxl_l0_res` vectorized bias check:** no-bias `182.8 µs` (`out_width=8`) vs with-bias `238.2 µs` (`out_width=8`), overhead ratio `1.30x` (prior scalar-store regression was ~2.5x).

Intrinsic GPU kernel latency (µs, 10-op CUDA Graph replay at locked P0 clocks; end-to-end Python call times preserved in JSON):

| Case | Role | Dtype / Policy | cuDNN+CubeCL Epi (µs) | CubeCL Default (µs) | CubeCL Max-Autotune (µs) | Triton Default (µs) | Triton Max-Autotune (µs) | CubeCL-AT vs cuDNN+Epi | CubeCL-AT vs Triton-AT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sdxl_stem_c4_bf16` | fwd_nhwc_stem | bfloat16 | 83.3 | 41.5 (T) | 47.8 (T) | 79.5 | 64.4 | 1.74x | 1.35x |
| `sdxl_l0_res_bf16` | fwd_nhwc_fused | bfloat16 | 86.2 | 79.9 (E) | 82.8 (E) | 121.4 | 223.9 | 1.04x | 2.70x |
| `sdxl_l1_res_bf16` | fwd_nhwc_fused | bfloat16 | 101.8 | 101.0 (E) | 101.7 (E) | 276.6 | 126.2 | 1.00x | 1.24x |
| `sdxl_l2_res_bf16` | fwd_nhwc_fused | bfloat16 | 109.5 | 106.2 (E) | 110.8 (E) | 180.9 | 418.2 | 0.99x | 3.77x |
| `sdxl_down_s2_fp16` | fwd_nhwc_s2 | float16 | 66.8 | 61.7 (E) | 66.7 (E) | 134.1 | 64.3 | 1.00x | 0.96x |
| `sdxl_l1_tf32` | fwd_nhwc_tf32 | float32 (TF32) | 89.1 | 84.8 (E) | 83.8 (E) | 129.8 | 1903.3 | 1.06x | 22.72x |
| `sdxl_l1_ieee` | fwd_nhwc_ieee | float32 (IEEE) | 101.4 | 97.8 (E) | 96.1 (E) | 102.0 | 333.7 | 1.06x | 3.47x |
| `sdxl_l0_dx_s1_bf16` | bwd_dx_nhwc | bfloat16 | 85.0 | 83.1 (E) | 82.3 (E) | 81.5 | 82.1 | 1.03x | 1.00x |
| `sdxl_l0_dw_s1_bf16` | bwd_dw_nhwc | bfloat16 | 106.5 | 109.1 (E) | 119.2 (E) | 111.0 | 111.4 | 0.89x | 0.93x |
| `sdxl_down_dx_s2_bf16` | bwd_dx_phased | bfloat16 | 71.1 | 66.2 (E) | 69.6 (E) | 65.8 | 66.6 | 1.02x | 0.96x |
| `sdxl_l0_nchw_bf16` | fwd_nchw_fused | bfloat16 | 156.4 | 156.0 (E) | 154.7 (E) | 156.5 | 582.0 | 1.01x | 3.76x |

*(T) = CubeK Conv2d template selected; (E) = cuDNN `inductor_extern` selected.*

### Qualification Scope Note

- **Native bridge capability qualification vs. competitive selection:** Native NHWC Conv2d forward (with/without bias and generic `RecordedWriteDestination` epilogues, including grouped `groups > 1`), backward `dX` (stride 1 and stride-2 phased), and backward `dW` (including fused epilogues) are directly qualified on live CUDA in `cubecl_torch/testing/test_bridge_conv.py` and `cubecl_torch/testing/test_conv_templates.py` (with `force_cubecl_conv_template(True)`). The table above reflects **competitive Inductor realization selection**, where default mode and `max-autotune` select `(T)` CubeK Conv2d where it beats cuDNN (`sdxl_stem_c4_bf16`, `2.01×`/`2.01×` default and `2.23×`/`1.74×` max-autotune on RTX 3080/3090) and conservatively preserve `(E)` `inductor_extern` cuDNN + compiled CubeCL epilogue everywhere cuDNN's Winograd/`mma.sync` kernels remain faster.

