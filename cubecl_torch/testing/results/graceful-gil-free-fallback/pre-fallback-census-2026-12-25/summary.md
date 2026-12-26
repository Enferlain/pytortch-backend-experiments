# Scoreboard — pre-fallback-census-2026-12-25

Step time is the CUDA-event interval around one training/optimizer step (includes GPU idle gaps, so host-bound steps show up). Kernel columns sum CUPTI kernel durations from one profiled step. *Generated* = Inductor kernels (Triton or CubeCL); *ATen/other* mixes eager code outside compiled regions, extern ATen calls and fallbacks.

## Coverage

| Workload | Path | Status | GIL at end | Dynamo regions | Graph breaks | CubeCL regions | Most frequent rejection / failure |
|---|---|---|---|---|---|---|---|
| anima | cubecl | ok | off | 1 | 0 | restarted 1, rejected 1 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, ((s89**2)//s89)) (Max) |
| cosyvoice3 | cubecl | ok | off | 11 | 3 | cubecl 2, rejected 9 | CubeCL unsupported before fusion: one logical reduction dimension required |
| kohaku_moss_ops | cubecl | ok | off | 11 | 0 | cubecl 4, rejected 7, restarted 1 | CubeCL unsupported before fusion: indirect reduction/lazy subblock scheduling unsupported |
| krea2 | cubecl | ok | off | 7 | 2 | cubecl 7 | – |
| minimax_h3 | cubecl | ok | off | 4 | 3 | rejected 2, cubecl 2 | unsupported user-visible mutation/alias pattern; functional atomic destinations only |
| moss_image | cubecl | ok | off | 1 | 0 | cubecl 1 | – |
| optimizer | cubecl | ok | off | 5 | 0 | cubecl 3, rejected 2 | unsupported user-visible mutation/alias pattern; functional atomic destinations only |
| qwen_image21 | cubecl | ok | off | 1 | 0 | cubecl 1 | – |
| sdxl | cubecl | failed | off | 18 | 0 | restarted 3, rejected 17, cubecl 1 | CubeCL unsupported before fusion: one logical reduction dimension required |

## Families needed

| Family | Beads | Workloads (rejected regions with a reason in it) |
|---|---|---|
| `index` | 4z8.18, 4z8.22, 4z8.26, 4z8.7 | anima 1, cosyvoice3 4, kohaku_moss_ops 4, sdxl 17 |
| `effects` | 4x9.12, 4z8.9, fm5 | cosyvoice3 3, minimax_h3 2, optimizer 2 |
| `core` | 4z8.25 | kohaku_moss_ops 3 |
| `runtime` | 4z8.3 | cosyvoice3 3 |

## Rejection reasons

Inventory (`--on-reject record`) runs scan each region past its first unsupported feature, forward and backward; fail-fast runs and older results list only the first.

| Workload | Family | Beads | Reason | Regions | Found |
|---|---|---|---|---|---|
| anima | `index` | 4z8.22 | CubeCL unsupported before fusion: index modulus must be provably positive: ModularIndexing(p0*(((sN*(((sN**2)//sN)) + 17)//18)) + p2, 1, ((sN**2)//sN)) | 1 | 3 |
| anima | `index` | 4z8.22 | CubeCL unsupported before fusion: index modulus must be provably positive: ModularIndexing(p0*(((sN*(((sN**2)//sN)) + 17)//18)) + p2, 1, sN*(((sN**2)//sN))) | 1 | 5 |
| anima | `index` | 4z8.22 | CubeCL unsupported before fusion: index modulus must be provably positive: ModularIndexing(p0, 1, sN*(((sN**2)//sN))) | 1 | 2 |
| anima | `index` | 4z8.18 | CubeCL unsupported before fusion: layout/index expression unsupported: unsupported direct index expression: Max(1, ((sN**2)//sN)) (Max) | 1 | 23 |
| anima | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, ((sN**2)//sN)) (Max) | 1 | 15 |
| cosyvoice3 | `effects` | 4z8.9 | unsupported user-visible mutation/alias pattern; functional atomic destinations only | 2 | 2 |
| cosyvoice3 | `effects` | 4z8.9, fm5, 4x9.12 | CubeCL unsupported before fusion: atomic/mutation store mode unsupported | 1 | 3 |
| cosyvoice3 | `index` | 4z8.7 | CubeCL unsupported before fusion: one logical reduction dimension required | 4 | 189 |
| cosyvoice3 | `index` | 4z8.26 | CubeCL unsupported before fusion: unsupported direct index expression: Abs(11*p1 + p2 - 24959) (Abs) | 2 | 4 |
| cosyvoice3 | `index` | 4z8.26 | CubeCL unsupported before fusion: unsupported direct index expression: Abs(7*p1 + p2 - 24959) (Abs) | 2 | 4 |
| cosyvoice3 | `index` | 4z8.26 | CubeCL unsupported before fusion: unsupported direct index expression: Abs(Abs(120*p1 + p2 - 512) - 24959) (Abs) | 2 | 4 |
| cosyvoice3 | `index` | 4z8.26 | CubeCL unsupported before fusion: unsupported direct index expression: Abs(Abs(240*p1 + p2 - 1024) - 24959) (Abs) | 2 | 4 |
| cosyvoice3 | `index` | 4z8.26 | CubeCL unsupported before fusion: unsupported direct index expression: Abs(Abs(50*p1 + p2 - 256) - 24959) (Abs) | 2 | 4 |
| cosyvoice3 | `runtime` | 4z8.3 | CubeCL unsupported input contract: CUDA tensor inputs required | 3 | 3 |
| kohaku_moss_ops | `core` | 4z8.25 | CubeCL unsupported before fusion: indirect reduction/lazy subblock scheduling unsupported | 3 | 5 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: layout/index expression unsupported: unsupported direct index expression: Max(1, 2*sN - 2*(((sN + 1)//2))) (Max) | 2 | 3 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: layout/index expression unsupported: unsupported direct index expression: Max(1, sN - (((sN + 1)//2))) (Max) | 2 | 6 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, 2*sN - 2*(((sN + 1)//2))) (Max) | 2 | 3 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, sN - (((sN + 1)//2))) (Max) | 2 | 6 |
| kohaku_moss_ops | `index` | 4z8.22 | CubeCL unsupported before fusion: index divisor must be provably positive: (sN//sN) | 1 | 89 |
| kohaku_moss_ops | `index` | 4z8.22 | CubeCL unsupported before fusion: layout/index expression unsupported: index divisor must be provably positive: (sN//sN) | 1 | 33 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: layout/index expression unsupported: unsupported direct index expression: Max(1, sN) (Max) | 1 | 8 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, (sN//sN)) (Max) | 1 | 10 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, sN) (Max) | 1 | 8 |
| minimax_h3 | `effects` | 4z8.9 | unsupported user-visible mutation/alias pattern; functional atomic destinations only | 2 | 2 |
| optimizer | `effects` | 4z8.9 | unsupported user-visible mutation/alias pattern; functional atomic destinations only | 2 | 2 |
| sdxl | `index` | 4z8.7 | CubeCL unsupported before fusion: one logical reduction dimension required | 16 | 49 |
| sdxl | `index` | 4z8.22 | CubeCL unsupported before fusion: index divisor must be provably positive: (p1//(((sN**2)//sN))) | 2 | 5 |
| sdxl | `index` | 4z8.18 | CubeCL unsupported before fusion: layout/index expression unsupported: unsupported direct index expression: Max(1, ((sN**2)//sN)) (Max) | 2 | 21 |
| sdxl | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, ((sN**2)//sN)) (Max) | 2 | 15 |
| sdxl | `index` | 4z8.22 | CubeCL unsupported before fusion: index divisor must be provably positive: ((p1*(((10*sN*(((sN**2)//sN)) + 7)//8)) + p2*((((((10*sN*(((sN**2)//sN)) + 7)//8)) + 159)//160)) + p3)//(sN*(((sN**2)//sN)))) | 1 | 3 |
| sdxl | `index` | 4z8.22 | CubeCL unsupported before fusion: index divisor must be provably positive: (p2//(((sN**2)//sN))) | 1 | 2 |
| sdxl | `index` | 4z8.22 | CubeCL unsupported before fusion: index modulus must be provably positive: ModularIndexing(p1, 1, sN*(((sN**2)//sN))) | 1 | 2 |
| sdxl | `index` | 4z8.22 | CubeCL unsupported before fusion: index modulus must be provably positive: ModularIndexing(p2, 1, sN*(((sN**2)//sN))) | 1 | 1 |
| sdxl | `index` | 4z8.18 | CubeCL unsupported before fusion: layout/index expression unsupported: unsupported direct index expression: Max(1, sN*(((sN**2)//sN))) (Max) | 1 | 103 |

## Cost

| Workload | Path | Step GPU-elapsed ms (median) | Kernel sum ms | Generated ms | Vendor-library ms | Attention ms | ATen/other ms | vs eager | vs Triton | First step s | Peak GiB | Output rel err | Grad-norm rel err (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anima | cubecl | 837.6 | 857.6 | 0.0 | 496.7 | 123.9 | 237.1 | – | – | 14.5 | 17.2 | 0 | 0.00287 |
| cosyvoice3 | cubecl | 590.7 | 154.1 | 2.0 | 98.0 | 1.1 | 53.0 | – | – | 199.4 | 5.3 | 0.000492 | 0.173 |
| kohaku_moss_ops | cubecl | 182.8 | 179.3 | 3.8 | 63.9 | 0.0 | 111.6 | – | – | 38.3 | 6.9 | 1.39e-05 | – |
| krea2 | cubecl | 643.7 | 636.3 | 55.9 | 491.1 | 67.7 | 21.5 | – | – | 266.2 | 9.8 | 0.00365 | 0.00134 |
| minimax_h3 | cubecl | 456.2 | 429.2 | 6.8 | 360.2 | 36.2 | 25.9 | – | – | 62.7 | 10.1 | 0.000735 | 0.00133 |
| moss_image | cubecl | 163.3 | 153.1 | 12.8 | 104.3 | 32.5 | 3.5 | – | – | 96.5 | 4.1 | 0.00566 | 0.000939 |
| optimizer | cubecl | 76.5 | 71.2 | 4.2 | 66.3 | 0.0 | 0.7 | – | – | 102.1 | 0.7 | 3.1e-06 | – |
| qwen_image21 | cubecl | 403.5 | 402.3 | 12.8 | 204.4 | 179.2 | 5.8 | – | – | 90.6 | 4.8 | 0.002 | 0.00168 |
| sdxl | cubecl | – | – | – | – | – | – | – | – | – | – | – | – |

## Kernel classes

| Workload | Path | Kernel class | Calls | GPU ms | Share of kernel time |
|---|---|---|---|---|---|
| anima | cubecl | vendor_library | 1621 | 496.7 | 58% |
| anima | cubecl | aten_other | 7375 | 237.1 | 28% |
| anima | cubecl | attention | 260 | 123.9 | 14% |
| cosyvoice3 | cubecl | vendor_library | 3789 | 98.0 | 64% |
| cosyvoice3 | cubecl | aten_other | 8510 | 53.0 | 34% |
| cosyvoice3 | cubecl | cubecl | 237 | 2.0 | 1% |
| cosyvoice3 | cubecl | attention | 8 | 1.1 | 1% |
| kohaku_moss_ops | cubecl | aten_other | 297 | 111.6 | 62% |
| kohaku_moss_ops | cubecl | vendor_library | 12 | 63.9 | 36% |
| kohaku_moss_ops | cubecl | cubecl | 15 | 3.8 | 2% |
| krea2 | cubecl | vendor_library | 188 | 491.1 | 77% |
| krea2 | cubecl | attention | 26 | 67.7 | 11% |
| krea2 | cubecl | cubecl | 76 | 55.9 | 9% |
| krea2 | cubecl | aten_other | 418 | 21.5 | 3% |
| minimax_h3 | cubecl | vendor_library | 1085 | 360.2 | 84% |
| minimax_h3 | cubecl | attention | 16 | 36.2 | 8% |
| minimax_h3 | cubecl | aten_other | 522 | 25.9 | 6% |
| minimax_h3 | cubecl | cubecl | 40 | 6.8 | 2% |
| moss_image | cubecl | vendor_library | 73 | 104.3 | 68% |
| moss_image | cubecl | attention | 16 | 32.5 | 21% |
| moss_image | cubecl | cubecl | 58 | 12.8 | 8% |
| moss_image | cubecl | aten_other | 281 | 3.5 | 2% |
| optimizer | cubecl | vendor_library | 140 | 66.3 | 93% |
| optimizer | cubecl | cubecl | 107 | 4.2 | 6% |
| optimizer | cubecl | aten_other | 44 | 0.7 | 1% |
| qwen_image21 | cubecl | vendor_library | 58 | 204.4 | 51% |
| qwen_image21 | cubecl | attention | 8 | 179.2 | 45% |
| qwen_image21 | cubecl | cubecl | 72 | 12.8 | 3% |
| qwen_image21 | cubecl | aten_other | 165 | 5.8 | 1% |

## Notes

- anima/cubecl: inventory run: rejected regions executed eagerly; timings are not a CubeCL result
- anima/cubecl attention kernels: fmha_cutlassB_bf16_aligned_64x64_k64_seqaligned_sm80; fmha_cutlassF_bf16_aligned_64x64_rf_sm80; pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- cosyvoice3/cubecl: inventory run: rejected regions executed eagerly; timings are not a CubeCL result
- cosyvoice3/cubecl attention kernels: fmha_cutlassB_bf16_aligned_64x64_k64_sm80; fmha_cutlassF_bf16_aligned_64x64_rf_sm80
- kohaku_moss_ops/cubecl: inventory run: rejected regions executed eagerly; timings are not a CubeCL result
- krea2/cubecl attention kernels: pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel; pytorch_flash::flash_fwd_splitkv_combine_kernel; pytorch_flash::flash_fwd_splitkv_kernel
- minimax_h3/cubecl: inventory run: rejected regions executed eagerly; timings are not a CubeCL result
- minimax_h3/cubecl attention kernels: pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- moss_image/cubecl attention kernels: pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- optimizer/cubecl: mode='reduce-overhead' dropped: the CubeCL backend does not support it (the backend forces triton.cudagraphs=False; CUDA graph capture unsupported)
- optimizer/cubecl: inventory run: rejected regions executed eagerly; timings are not a CubeCL result
- qwen_image21/cubecl attention kernels: fmha_cutlassB_bf16_aligned_64x64_k128_seqaligned_sm80; fmha_cutlassF_bf16_aligned_64x128_rf_sm80
- sdxl/cubecl: inventory run: rejected regions executed eagerly; timings are not a CubeCL result
- Devices: NVIDIA GeForce RTX 3090
- Clocks are not fixed yet (sil.1); before/after nvidia-smi readings are in each JSON. Example: (['NVIDIA GeForce RTX 3090, 1920 MHz, 9501 MHz, P2, 41.00, 165.54 W', 'NVIDIA GeForce RTX 3080, 210 MHz, 405 MHz, P8, 36.20, 10.25 W'], ['NVIDIA GeForce RTX 3090, 1905 MHz, 9501 MHz, P2, 40.00, 121.24 W', 'NVIDIA GeForce RTX 3080, 210 MHz, 405 MHz, P8, 36.20, 8.21 W'])

