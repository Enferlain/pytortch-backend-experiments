# Checkpoint 2 Dual-GPU Matmul Qualification Summary

Compares CubeCL matmul templates (`default` deferred selection and `max-autotune-no-cudagraphs`) against:
1. **cuBLAS + compiled CubeCL epilogue** (`ExternKernelOut` + CubeCL pointwise epilogue), and
2. **Inductor+Triton** (`default` and `max_autotune` with `ATEN,TRITON`) at matched FP16, BF16, FP32 TF32, and FP32 IEEE precision policies.

## NVIDIA GeForce RTX 3080 (`rtx3080`)

Intrinsic GPU kernel latency (µs, 20-op CUDA Graph replay at locked P0 clocks; end-to-end Python call times preserved in JSON):

| Case | Role | Dtype / Policy | cuBLAS+CubeCL Epi (µs) | CubeCL Default (µs) | CubeCL Max-Autotune (µs) | Triton Default (µs) | Triton Max-Autotune (µs) | CubeCL-AT vs cuBLAS+Epi | CubeCL-AT vs Triton-AT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `moss_mod_tiny_m_bf16` | fwd_modulation | bfloat16 | 19.9 | 39.2 (T) | 20.0 (E) | 18.9 | 17.7 | 1.00x | 0.89x |
| `moss_mod_standalone_m4_bf16` | fwd_modulation_standalone | bfloat16 | 16.6 | 16.7 (E) | 16.6 (E) | 17.0 | 15.3 | 1.00x | 0.92x |
| `sdxl_attn_out_bf16` | fwd_fused_epilogue | bfloat16 | 19.7 | 75.9 (T) | 20.0 (E) | 18.6 | 18.4 | 0.98x | 0.92x |
| `anima_proj_fp16` | fwd_fused_epilogue | float16 | 15.9 | 23.7 (T) | 16.1 (E) | 14.6 | 15.4 | 0.98x | 0.95x |
| `krea2_fp32_res_bf16` | fwd_fp32_residual | bfloat16 | 25.1 | 72.2 (T) | 25.1 (E) | 23.3 | 23.1 | 1.00x | 0.92x |
| `sdxl_dx_nt_bf16` | bwd_dx_nt | bfloat16 | 43.5 | 110.6 (T) | 74.4 (E) | 42.4 | 31.8 | 0.58x | 0.43x |
| `qwen_dw_skinny_tn_bf16` | bwd_dw_splitk_tn | bfloat16 | 8.7 | 41.4 (T) | 9.0 (E) | 7.4 | 19.7 | 0.97x | 2.19x |
| `moss_large_ffn_bf16` | fwd_large_standalone | bfloat16 | 173.9 | 168.1 (E) | 180.4 (E) | 173.5 | 175.1 | 0.96x | 0.97x |
| `medium_fp32_tf32` | fwd_fp32_tf32 | float32 (TF32) | 24.7 | 53.1 (T) | 25.7 (E) | 24.2 | 25.0 | 0.96x | 0.97x |
| `medium_fp32_ieee` | fwd_fp32_ieee | float32 (IEEE) | 42.7 | 43.9 (E) | 44.2 (E) | 41.6 | 52.0 | 0.97x | 1.17x |
| `bmm_heads_fp16` | fwd_bmm_epilogue | float16 | 7.1 | 7.9 (T) | 7.4 (E) | 6.1 | 3.5 | 0.96x | 0.48x |

*(T) = CubeK matmul template selected; (E) = cuBLAS `ExternKernelOut` (`inductor_extern`) selected.*

## NVIDIA GeForce RTX 3090 (`rtx3090`)

Intrinsic GPU kernel latency (µs, 20-op CUDA Graph replay at locked P0 clocks; end-to-end Python call times preserved in JSON):

| Case | Role | Dtype / Policy | cuBLAS+CubeCL Epi (µs) | CubeCL Default (µs) | CubeCL Max-Autotune (µs) | Triton Default (µs) | Triton Max-Autotune (µs) | CubeCL-AT vs cuBLAS+Epi | CubeCL-AT vs Triton-AT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `moss_mod_tiny_m_bf16` | fwd_modulation | bfloat16 | 18.3 | 44.0 (T) | 18.7 (E) | 17.3 | 15.2 | 0.98x | 0.81x |
| `moss_mod_standalone_m4_bf16` | fwd_modulation_standalone | bfloat16 | 15.3 | 15.0 (E) | 14.8 (E) | 17.3 | 13.5 | 1.03x | 0.91x |
| `sdxl_attn_out_bf16` | fwd_fused_epilogue | bfloat16 | 20.9 | 39.4 (T) | 20.0 (E) | 21.0 | 19.0 | 1.05x | 0.95x |
| `anima_proj_fp16` | fwd_fused_epilogue | float16 | 14.2 | 26.1 (T) | 13.9 (E) | 12.9 | 13.6 | 1.02x | 0.98x |
| `krea2_fp32_res_bf16` | fwd_fp32_residual | bfloat16 | 22.2 | 76.2 (T) | 22.4 (E) | 22.9 | 21.2 | 0.99x | 0.94x |
| `sdxl_dx_nt_bf16` | bwd_dx_nt | bfloat16 | 37.5 | 85.3 (T) | 49.9 (T) | 34.0 | 26.6 | 0.75x | 0.53x |
| `qwen_dw_skinny_tn_bf16` | bwd_dw_splitk_tn | bfloat16 | 9.1 | 44.0 (T) | 9.1 (E) | 7.9 | 24.5 | 1.00x | 2.69x |
| `moss_large_ffn_bf16` | fwd_large_standalone | bfloat16 | 200.8 | 204.6 (E) | 200.7 (E) | 199.4 | 190.0 | 1.00x | 0.95x |
| `medium_fp32_tf32` | fwd_fp32_tf32 | float32 (TF32) | 22.6 | 67.9 (T) | 25.0 (E) | 23.4 | 23.0 | 0.91x | 0.92x |
| `medium_fp32_ieee` | fwd_fp32_ieee | float32 (IEEE) | 44.9 | 42.9 (E) | 44.6 (E) | 44.0 | 54.8 | 1.01x | 1.23x |
| `bmm_heads_fp16` | fwd_bmm_epilogue | float16 | 8.0 | 8.3 (T) | 7.9 (E) | 6.8 | 4.8 | 1.02x | 0.61x |

*(T) = CubeK matmul template selected; (E) = cuBLAS `ExternKernelOut` (`inductor_extern`) selected.*

### Performance Interpretation & Isolated RTX 3090 `sdxl_dx_nt_bf16` Follow-up

- **End-to-end vs. intrinsic GPU latency:** Across default-mode fused workloads (where CubeK templates are selected for fused epilogues), end-to-end Python-call geomean speedups vs. cuBLAS + compiled CubeCL epilogue are **`1.182×` (RTX 3080)** and **`1.189×` (RTX 3090)** because fusing eliminates a full intermediate write/read plus a second host dispatch, even when the fused CubeK kernel's intrinsic CUDA-graph GPU duration is slower than cuBLAS + separate pointwise kernel. Under CUDA graph capture (`mode="reduce-overhead"`), host dispatch is amortized and default mode stays conservative (retaining cuBLAS unless `max_autotune` proves an intrinsic GPU win).
- **Isolated RTX 3090 `sdxl_dx_nt_bf16` `max-autotune` selection mismatch:** In the captured table above, `sdxl_dx_nt_bf16` selected `(T)` (`49.9 µs`) over `cuBLAS+epi` (`37.5 µs`) on RTX 3090 (and RTX 3080 `cubecl_max_autotune` rounds ramped monotonically `93.1 -> 94.7 -> 74.4 -> 73.7 -> 62.1 µs`). Root cause: `autotune_matmul_candidates` Phase 2 warmed clocks for only `25 ms` on uninitialized `1024×1024` buffers after ~16 s of CPU-bound NVRTC compilation, which was too brief for NVIDIA P-state hysteresis so `baseline_fn` (timed first) ran at lower clocks than the subsequent CubeK candidates. Extending Phase 2 warmup to `250 ms` on initialized `2048×2048` buffers resolved the mismatch on RTX 3090 (`autotune_matmul_candidates` now measures `baseline = 41.2 µs` vs `best_cubecl = 49.8 µs` and cleanly selects `(E)`).

