# Scoreboard — cp2-graceful-fallback-2026-12-25

Step time is the CUDA-event interval around one training/optimizer step (includes GPU idle gaps, so host-bound steps show up). Kernel columns sum CUPTI kernel durations from one profiled step. *Generated* = Inductor kernels (Triton or CubeCL); *ATen/other* mixes eager code outside compiled regions, extern ATen calls and fallbacks (in `--on-reject fallback` runs, fallback GPU kernels are separated into the `fallback` class).

## Coverage

| Workload | Path | Status | GIL at end | Dynamo regions | Graph breaks | CubeCL regions | Most frequent rejection / failure |
|---|---|---|---|---|---|---|---|
| anima | cubecl | ok | off | 1 | 0 | restarted 1, inner_graph_fallback 1 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, ((s89**2)//s89)) (Max) |
| kohaku_moss_ops | cubecl | ok | off | 11 | 0 | cubecl 4, node_fallback 3, restarted 1, inner_graph_fallback 4 | CubeCL unsupported before fusion: indirect reduction/lazy subblock scheduling unsupported |
| krea2 | cubecl | ok | off | 7 | 2 | cubecl 7 | – |
| minimax_h3 | cubecl | ok | off | 4 | 3 | region_fallback 2, cubecl 2 | unsupported user-visible mutation/alias pattern; functional atomic destinations only |
| moss_image | cubecl | ok | off | 1 | 0 | cubecl 1 | – |
| optimizer | cubecl | ok | off | 4 | 0 | cubecl 3, region_fallback 1 | unsupported user-visible mutation/alias pattern; functional atomic destinations only |
| qwen_image21 | cubecl | ok | off | 1 | 0 | cubecl 1 | – |
| sdxl | cubecl | ok | off | 18 | 0 | restarted 3, inner_graph_fallback 3, node_fallback 15 | 4z8.7: multi-dimensional reduction (aten::sum.dim_IntList) |

## Fallback provenance

| Workload | `inductor_extern` | `cpu_execution` | `node_fallback` | `inner_graph_fallback` | `region_fallback` | Fallback GPU ms | Fallback host ms/step | Recovery attempts |
|---|---|---|---|---|---|---|---|---|
| anima | 18 | 0 | 13 | 1 | 0 | 617.5 | 636.95 | 4 |
| kohaku_moss_ops | 7 | 1 | 53 | 4 | 0 | 134.6 | 13.83 | 17 |
| krea2 | 26 | 0 | 0 | 0 | 0 | 0.0 | 0.00 | 0 |
| minimax_h3 | 12 | 0 | 0 | 0 | 2 | 65.9 | 5.46 | 0 |
| moss_image | 14 | 0 | 0 | 0 | 0 | 0.0 | 0.00 | 0 |
| optimizer | 57 | 0 | 0 | 0 | 1 | 0.1 | 1.92 | 0 |
| qwen_image21 | 37 | 0 | 0 | 0 | 0 | 0.0 | 0.00 | 0 |
| sdxl | 489 | 0 | 106 | 3 | 0 | 6.3 | 7.76 | 4 |

## Families needed

| Family | Beads | Workloads (rejected regions with a reason in it) |
|---|---|---|
| `index` | 4z8.18, 4z8.22, 4z8.7 | anima 1, kohaku_moss_ops 4, sdxl 18 |
| `effects` | 4z8.9 | minimax_h3 2, optimizer 1 |
| `core` | 4z8.25 | kohaku_moss_ops 3 |

## Rejection reasons

Inventory (`--on-reject record`) runs scan each region past its first unsupported feature, forward and backward; fail-fast runs and older results list only the first.

| Workload | Family | Beads | Reason | Regions | Found |
|---|---|---|---|---|---|
| anima | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, ((sN**2)//sN)) (Max) | 1 | 14 |
| kohaku_moss_ops | `core` | 4z8.25 | CubeCL unsupported before fusion: indirect reduction/lazy subblock scheduling unsupported | 3 | 3 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, sN - (((sN + 1)//2))) (Max) | 2 | 20 |
| kohaku_moss_ops | `index` | 4z8.22 | index divisor must be provably positive: (xindex//(sN - (((sN + 1)//2)))) | 2 | 2 |
| kohaku_moss_ops | `index` | 4z8.22 | CubeCL unsupported before fusion: index divisor must be provably positive: (sN//sN) | 1 | 30 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, (sN//sN)) (Max) | 1 | 1 |
| kohaku_moss_ops | `index` | 4z8.22 | index modulus must be provably positive: ModularIndexing(xindex, 1, 2*sN - 2*(((sN + 1)//2))) | 1 | 1 |
| minimax_h3 | `effects` | 4z8.9 | unsupported user-visible mutation/alias pattern; functional atomic destinations only | 2 | 2 |
| optimizer | `effects` | 4z8.9 | unsupported user-visible mutation/alias pattern; functional atomic destinations only | 1 | 1 |
| sdxl | `index` | 4z8.7 | 4z8.7: multi-dimensional reduction (aten::sum.dim_IntList) | 16 | 49 |
| sdxl | `index` | 4z8.7 | 4z8.7: multi-dimensional reduction (aten::var_mean.correction) | 13 | 24 |
| sdxl | `index` | 4z8.22 | index divisor must be provably positive: (xindex//((((sN - 1)//2))*(((sN - 1)//2)) + (((sN - 1)//2)) + (((sN - 1)//2)) + 1)) | 2 | 2 |
| sdxl | `index` | 4z8.22 | CubeCL unsupported before fusion: index divisor must be provably positive: (p1//(((sN**2)//sN))) | 1 | 10 |
| sdxl | `index` | 4z8.22 | CubeCL unsupported before fusion: index divisor must be provably positive: (p2//(((sN**2)//sN))) | 1 | 4 |
| sdxl | `index` | 4z8.18 | CubeCL unsupported before fusion: layout/index expression unsupported: unsupported direct index expression: Max(1, sN*(((sN**2)//sN))) (Max) | 1 | 1 |
| sdxl | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, ((sN**2)//sN)) (Max) | 1 | 18 |
| sdxl | `index` | 4z8.22 | index divisor must be provably positive: (xindex//(10*sN*(((sN**2)//sN)))) | 1 | 1 |

## Cost

| Workload | Path | Step GPU-elapsed ms (median) | Kernel sum ms | Generated ms | Vendor-library ms | Attention ms | Fallback ms | ATen/other ms | vs eager | vs Triton | First step s | Peak GiB | Output rel err | Grad-norm rel err (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anima | cubecl | 925.5 | 848.0 | 8.9 | 167.8 | 32.0 | 617.5 | 21.9 | – | – | 30.9 | 17.2 | 0.0124 | 0.0019 |
| kohaku_moss_ops | cubecl | 191.8 | 185.8 | 7.3 | 28.2 | 0.0 | 134.6 | 15.7 | – | – | 104.7 | 6.8 | 2.29e-05 | – |
| krea2 | cubecl | 614.8 | 599.6 | 50.5 | 465.7 | 65.9 | 0.0 | 17.4 | – | – | 242.6 | 9.8 | 0.00369 | 0.00303 |
| minimax_h3 | cubecl | 450.6 | 433.1 | 6.9 | 303.9 | 36.7 | 65.9 | 19.7 | – | – | 48.2 | 10.1 | 0.000749 | 0.00118 |
| moss_image | cubecl | 162.3 | 156.6 | 10.7 | 110.8 | 31.5 | 0.0 | 3.5 | – | – | 86.5 | 4.1 | 0.00438 | 0.00102 |
| optimizer | cubecl | 71.6 | 66.2 | 4.4 | 61.1 | 0.0 | 0.1 | 0.7 | – | – | 84.6 | 0.7 | 3.05e-06 | – |
| qwen_image21 | cubecl | 379.1 | 367.6 | 14.6 | 200.3 | 146.3 | 0.0 | 6.4 | – | – | 81.1 | 4.8 | 0.00154 | 0.00109 |
| sdxl | cubecl | 670.4 | 625.4 | 151.1 | 388.7 | 71.3 | 6.3 | 8.0 | – | – | 394.7 | 15.3 | 0.00848 | 0.0134 |

## Kernel classes

| Workload | Path | Kernel class | Calls | GPU ms | Share of kernel time |
|---|---|---|---|---|---|
| anima | cubecl | fallback | 7252 | 617.5 | 73% |
| anima | cubecl | vendor_library | 640 | 167.8 | 20% |
| anima | cubecl | attention | 92 | 32.0 | 4% |
| anima | cubecl | aten_other | 2027 | 21.9 | 3% |
| anima | cubecl | cubecl | 308 | 8.9 | 1% |
| kohaku_moss_ops | cubecl | fallback | 196 | 134.6 | 72% |
| kohaku_moss_ops | cubecl | vendor_library | 6 | 28.2 | 15% |
| kohaku_moss_ops | cubecl | aten_other | 51 | 15.7 | 8% |
| kohaku_moss_ops | cubecl | cubecl | 27 | 7.3 | 4% |
| krea2 | cubecl | vendor_library | 168 | 465.7 | 78% |
| krea2 | cubecl | attention | 24 | 65.9 | 11% |
| krea2 | cubecl | cubecl | 76 | 50.5 | 8% |
| krea2 | cubecl | aten_other | 418 | 17.4 | 3% |
| minimax_h3 | cubecl | vendor_library | 1079 | 303.9 | 70% |
| minimax_h3 | cubecl | fallback | 84 | 65.9 | 15% |
| minimax_h3 | cubecl | attention | 16 | 36.7 | 8% |
| minimax_h3 | cubecl | aten_other | 446 | 19.7 | 5% |
| minimax_h3 | cubecl | cubecl | 39 | 6.9 | 2% |
| moss_image | cubecl | vendor_library | 73 | 110.8 | 71% |
| moss_image | cubecl | attention | 16 | 31.5 | 20% |
| moss_image | cubecl | cubecl | 58 | 10.7 | 7% |
| moss_image | cubecl | aten_other | 281 | 3.5 | 2% |
| optimizer | cubecl | vendor_library | 140 | 61.1 | 92% |
| optimizer | cubecl | cubecl | 107 | 4.4 | 7% |
| optimizer | cubecl | aten_other | 9 | 0.7 | 1% |
| optimizer | cubecl | fallback | 35 | 0.1 | 0% |
| qwen_image21 | cubecl | vendor_library | 58 | 200.3 | 54% |
| qwen_image21 | cubecl | attention | 8 | 146.3 | 40% |
| qwen_image21 | cubecl | cubecl | 72 | 14.6 | 4% |
| qwen_image21 | cubecl | aten_other | 165 | 6.4 | 2% |
| sdxl | cubecl | vendor_library | 2746 | 388.7 | 62% |
| sdxl | cubecl | cubecl | 2064 | 151.1 | 24% |
| sdxl | cubecl | attention | 560 | 71.3 | 11% |
| sdxl | cubecl | aten_other | 257 | 8.0 | 1% |
| sdxl | cubecl | fallback | 109 | 6.3 | 1% |

## Notes

- anima/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- anima/cubecl attention kernels: fmha_cutlassB_bf16_aligned_64x64_k64_seqaligned_sm80; fmha_cutlassF_bf16_aligned_64x64_rf_sm80; pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- kohaku_moss_ops/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- krea2/cubecl attention kernels: pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- minimax_h3/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- minimax_h3/cubecl attention kernels: pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- moss_image/cubecl attention kernels: pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- optimizer/cubecl: mode='reduce-overhead' dropped: the CubeCL backend does not support it (the backend forces triton.cudagraphs=False; CUDA graph capture unsupported)
- optimizer/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- qwen_image21/cubecl attention kernels: fmha_cutlassB_bf16_aligned_64x64_k128_seqaligned_sm80; fmha_cutlassF_bf16_aligned_64x128_rf_sm80
- sdxl/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- sdxl/cubecl attention kernels: pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- Devices: NVIDIA GeForce RTX 3080
- Clocks are not fixed yet (sil.1); before/after nvidia-smi readings are in each JSON. Example: (['NVIDIA GeForce RTX 3090, 630 MHz, 810 MHz, P5, 35.60, 38.09 W', 'NVIDIA GeForce RTX 3080, 1905 MHz, 9251 MHz, P2, 70.70, 169.79 W'], ['NVIDIA GeForce RTX 3090, 210 MHz, 405 MHz, P8, 35.30, 31.33 W', 'NVIDIA GeForce RTX 3080, 1905 MHz, 9251 MHz, P2, 67.70, 124.27 W'])
