# Scoreboard — dynamic-symbolic-indexing-2026-12-26

Step time is the CUDA-event interval around one training/optimizer step (includes GPU idle gaps, so host-bound steps show up). Kernel columns sum CUPTI kernel durations from one profiled step. *Generated* = Inductor kernels (Triton or CubeCL); *ATen/other* mixes eager code outside compiled regions, extern ATen calls and fallbacks (in `--on-reject fallback` runs, fallback GPU kernels are separated into the `fallback` class).

## Coverage

| Workload | Path | Status | GIL at end | Dynamo regions | Graph breaks | CubeCL regions | Most frequent rejection / failure |
|---|---|---|---|---|---|---|---|
| anima | cubecl | ok | off | 1 | 0 | restarted 1, cubecl 1 | – |
| kohaku_moss_ops | cubecl | ok | off | 11 | 0 | cubecl 8, node_fallback 3, restarted 1 | CubeCL unsupported before fusion: indirect reduction/lazy subblock scheduling unsupported |
| sdxl | cubecl | ok | off | 18 | 0 | restarted 3, node_fallback 16, cubecl 2 | CubeCL unsupported before fusion: one logical reduction dimension required |

## Fallback provenance

| Workload | `inductor_extern` | `cpu_execution` | `node_fallback` | `inner_graph_fallback` | `region_fallback` | Fallback GPU ms | Fallback host ms/step | Recovery attempts |
|---|---|---|---|---|---|---|---|---|
| anima | 46 | 0 | 0 | 0 | 0 | 0.0 | 0.00 | 0 |
| kohaku_moss_ops | 13 | 0 | 3 | 0 | 0 | 0.0 | 0.00 | 3 |
| sdxl | 494 | 0 | 49 | 0 | 0 | 0.0 | 0.00 | 16 |

## Families needed

| Family | Beads | Workloads (rejected regions with a reason in it) |
|---|---|---|
| `core` | 4z8.25 | kohaku_moss_ops 3 |
| `index` | 4z8.7 | sdxl 16 |

## Rejection reasons

Inventory (`--on-reject record`) runs scan each region past its first unsupported feature, forward and backward; fail-fast runs and older results list only the first.

| Workload | Family | Beads | Reason | Regions | Found |
|---|---|---|---|---|---|
| kohaku_moss_ops | `core` | 4z8.25 | CubeCL unsupported before fusion: indirect reduction/lazy subblock scheduling unsupported | 3 | 3 |
| sdxl | `index` | 4z8.7 | CubeCL unsupported before fusion: one logical reduction dimension required | 16 | 49 |

## Cost

| Workload | Path | Step GPU-elapsed ms (median) | Kernel sum ms | Generated ms | Vendor-library ms | Attention ms | Fallback ms | ATen/other ms | vs eager | vs Triton | First step s | Peak GiB | Output rel err | Grad-norm rel err (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anima | cubecl | 689.4 | 625.8 | 68.2 | 441.7 | 107.8 | 0.0 | 8.1 | – | – | 97.1 | 17.2 | 0.0125 | 0.00281 |
| kohaku_moss_ops | cubecl | 98.6 | 92.8 | 21.1 | 70.5 | 0.0 | 0.0 | 1.1 | – | – | 214.4 | 5.4 | 0.0025 | – |
| sdxl | cubecl | 685.7 | 621.6 | 155.6 | 392.4 | 71.4 | 0.0 | 2.2 | – | – | 483.9 | 15.3 | 0.00896 | 0.00955 |

## Kernel classes

| Workload | Path | Kernel class | Calls | GPU ms | Share of kernel time |
|---|---|---|---|---|---|
| anima | cubecl | vendor_library | 1368 | 441.7 | 71% |
| anima | cubecl | attention | 260 | 107.8 | 17% |
| anima | cubecl | cubecl | 1568 | 68.2 | 11% |
| anima | cubecl | aten_other | 1663 | 8.1 | 1% |
| kohaku_moss_ops | cubecl | vendor_library | 12 | 70.5 | 76% |
| kohaku_moss_ops | cubecl | cubecl | 56 | 21.1 | 23% |
| kohaku_moss_ops | cubecl | aten_other | 17 | 1.1 | 1% |
| sdxl | cubecl | vendor_library | 2772 | 392.4 | 63% |
| sdxl | cubecl | cubecl | 2121 | 155.6 | 25% |
| sdxl | cubecl | attention | 560 | 71.4 | 11% |
| sdxl | cubecl | aten_other | 150 | 2.2 | 0% |

## Notes

- anima/cubecl attention kernels: fmha_cutlassB_bf16_aligned_64x64_k64_seqaligned_sm80; fmha_cutlassF_bf16_aligned_64x64_rf_sm80; pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- kohaku_moss_ops/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- sdxl/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- sdxl/cubecl attention kernels: pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- Devices: NVIDIA GeForce RTX 3080
- Clocks are not fixed yet (sil.1); before/after nvidia-smi readings are in each JSON. Example: (['NVIDIA GeForce RTX 3090, 1140 MHz, 5001 MHz, P3, 36.80, 68.34 W', 'NVIDIA GeForce RTX 3080, 1905 MHz, 9251 MHz, P2, 43.60, 146.44 W'], ['NVIDIA GeForce RTX 3090, 1200 MHz, 5001 MHz, P3, 37.10, 69.98 W', 'NVIDIA GeForce RTX 3080, 1905 MHz, 9251 MHz, P2, 63.50, 198.24 W'])

