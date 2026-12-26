# Scoreboard — cp1-fallback-smoke-2026-12-25

Step time is the CUDA-event interval around one training/optimizer step (includes GPU idle gaps, so host-bound steps show up). Kernel columns sum CUPTI kernel durations from one profiled step. *Generated* = Inductor kernels (Triton or CubeCL); *ATen/other* mixes eager code outside compiled regions, extern ATen calls and fallbacks (in `--on-reject fallback` runs, fallback GPU kernels are separated into the `fallback` class).

## Coverage

| Workload | Path | Status | GIL at end | Dynamo regions | Graph breaks | CubeCL regions | Most frequent rejection / failure |
|---|---|---|---|---|---|---|---|
| kohaku_moss_ops | cubecl | ok | off | 11 | 0 | cubecl 4, inner_graph_fallback 7, restarted 1 | CubeCL unsupported before fusion: indirect reduction/lazy subblock scheduling unsupported |
| minimax_h3 | cubecl | ok | off | 4 | 3 | region_fallback 2, cubecl 2 | unsupported user-visible mutation/alias pattern; functional atomic destinations only |
| optimizer | cubecl | ok | off | 4 | 0 | cubecl 3, region_fallback 1 | unsupported user-visible mutation/alias pattern; functional atomic destinations only |

## Fallback provenance

| Workload | `inductor_extern` | `cpu_execution` | `node_fallback` | `inner_graph_fallback` | `region_fallback` | Fallback GPU ms | Fallback host ms/step | Recovery attempts |
|---|---|---|---|---|---|---|---|---|
| kohaku_moss_ops | 3 | 0 | 0 | 10 | 0 | 186.9 | 23.18 | 0 |
| minimax_h3 | 20 | 0 | 0 | 0 | 2 | 53.7 | 7.60 | 0 |
| optimizer | 57 | 0 | 0 | 0 | 1 | 0.1 | 2.80 | 0 |

## Families needed

| Family | Beads | Workloads (rejected regions with a reason in it) |
|---|---|---|
| `effects` | 4z8.9 | minimax_h3 2, optimizer 1 |
| `core` | 4z8.25 | kohaku_moss_ops 3 |
| `index` | 4z8.18, 4z8.22 | kohaku_moss_ops 4 |

## Rejection reasons

Inventory (`--on-reject record`) runs scan each region past its first unsupported feature, forward and backward; fail-fast runs and older results list only the first.

| Workload | Family | Beads | Reason | Regions | Found |
|---|---|---|---|---|---|
| kohaku_moss_ops | `core` | 4z8.25 | CubeCL unsupported before fusion: indirect reduction/lazy subblock scheduling unsupported | 3 | 3 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, sN - (((sN + 1)//2))) (Max) | 2 | 4 |
| kohaku_moss_ops | `index` | 4z8.22 | CubeCL unsupported before fusion: index divisor must be provably positive: (sN//sN) | 1 | 2 |
| kohaku_moss_ops | `index` | 4z8.18 | CubeCL unsupported before fusion: unsupported direct index expression: Max(1, 2*sN - 2*(((sN + 1)//2))) (Max) | 1 | 1 |
| minimax_h3 | `effects` | 4z8.9 | unsupported user-visible mutation/alias pattern; functional atomic destinations only | 2 | 2 |
| optimizer | `effects` | 4z8.9 | unsupported user-visible mutation/alias pattern; functional atomic destinations only | 1 | 1 |

## Cost

| Workload | Path | Step GPU-elapsed ms (median) | Kernel sum ms | Generated ms | Vendor-library ms | Attention ms | Fallback ms | ATen/other ms | vs eager | vs Triton | First step s | Peak GiB | Output rel err | Grad-norm rel err (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kohaku_moss_ops | cubecl | 202.9 | 195.6 | 2.8 | 5.6 | 0.0 | 186.9 | 0.3 | – | – | 56.5 | 5.4 | 0.0025 | – |
| minimax_h3 | cubecl | 447.5 | 428.8 | 7.0 | 312.0 | 36.4 | 53.7 | 19.7 | – | – | 48.9 | 10.1 | 0.000749 | 0.000646 |
| optimizer | cubecl | 71.2 | 65.2 | 4.4 | 60.0 | 0.0 | 0.1 | 0.7 | – | – | 88.8 | 0.7 | 3.05e-06 | – |

## Kernel classes

| Workload | Path | Kernel class | Calls | GPU ms | Share of kernel time |
|---|---|---|---|---|---|
| kohaku_moss_ops | cubecl | fallback | 335 | 186.9 | 96% |
| kohaku_moss_ops | cubecl | vendor_library | 2 | 5.6 | 3% |
| kohaku_moss_ops | cubecl | cubecl | 15 | 2.8 | 1% |
| kohaku_moss_ops | cubecl | aten_other | 3 | 0.3 | 0% |
| minimax_h3 | cubecl | vendor_library | 1080 | 312.0 | 73% |
| minimax_h3 | cubecl | fallback | 82 | 53.7 | 13% |
| minimax_h3 | cubecl | attention | 16 | 36.4 | 8% |
| minimax_h3 | cubecl | aten_other | 446 | 19.7 | 5% |
| minimax_h3 | cubecl | cubecl | 40 | 7.0 | 2% |
| optimizer | cubecl | vendor_library | 140 | 60.0 | 92% |
| optimizer | cubecl | cubecl | 107 | 4.4 | 7% |
| optimizer | cubecl | aten_other | 9 | 0.7 | 1% |
| optimizer | cubecl | fallback | 35 | 0.1 | 0% |

## Notes

- kohaku_moss_ops/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- minimax_h3/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- minimax_h3/cubecl attention kernels: pytorch_flash::flash_bwd_convert_dq_kernel; pytorch_flash::flash_bwd_dot_do_o_kernel; pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel; pytorch_flash::flash_fwd_kernel
- optimizer/cubecl: mode='reduce-overhead' dropped: the CubeCL backend does not support it (the backend forces triton.cudagraphs=False; CUDA graph capture unsupported)
- optimizer/cubecl: graceful fallback run: fallback executions are reported separately from CubeCL coverage
- Devices: NVIDIA GeForce RTX 3080
- Clocks are not fixed yet (sil.1); before/after nvidia-smi readings are in each JSON. Example: (['NVIDIA GeForce RTX 3090, 1710 MHz, 9751 MHz, P0, 36.90, 82.30 W', 'NVIDIA GeForce RTX 3080, 1710 MHz, 9501 MHz, P2, 54.30, 44.32 W'], ['NVIDIA GeForce RTX 3090, 1710 MHz, 9751 MHz, P0, 37.10, 110.76 W', 'NVIDIA GeForce RTX 3080, 1875 MHz, 9251 MHz, P2, 67.00, 243.23 W'])
