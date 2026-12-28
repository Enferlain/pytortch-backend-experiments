# Indirect Reductions Qualification (`4z8.25`)

Executable harness: [`benchmark_indirect_reductions.py`](benchmark_indirect_reductions.py)  
Raw capture: [`indirect_reductions_results.json`](indirect_reductions_results.json)

## Method

- Matched static workloads comparing `cubecl_torch.inductor` (`.venv/bin/python`, free-threaded 3.14t, `fallback="strict"`, `tuning="first_use"`, `GIL=False`, `"triton" not in sys.modules`) against stock Inductor+Triton (`/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`).
- Dedicated **RTX 3080 (`cuda:1`)** and display **RTX 3090 (`cuda:0`)**, pinned by device name.
- 5 rounds × 20 iterations per case with per-round warm-clock spin (`spin_a` hoisted outside the loop, `torch.cuda.empty_cache()` between cases), summing all `DeviceType.CUDA` GPU kernel events per iteration via CUPTI (`torch.profiler`), reporting the median across rounds.

## Dual-GPU Results

| Workload | RTX 3080 CubeCL (µs) | RTX 3080 Triton (µs) | 3080 Ratio | RTX 3090 CubeCL (µs) | RTX 3090 Triton (µs) | 3090 Ratio | 3080 CubeCL Max Abs Err vs Eager | 3080 Triton Max Abs Err vs Eager |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `table_sum_f32_2048x128` | 2.70 | 2.78 | **0.971×** | 2.61 | 2.41 | **1.082×** | 3.81e-06 | 3.81e-06 |
| `table_sum_f32_2048x512` | 4.93 | 4.40 | **1.121×** | 4.77 | 4.02 | **1.187×** | 7.63e-06 | 7.63e-06 |
| `table_sum_f32_1024x4096` | 16.04 | 12.88 | 1.245× | 14.26 | 11.03 | 1.292× | 3.05e-05 | 3.05e-05 |
| `table_sum_bf16_1024x4096` | 14.34 | 9.48 | 1.513× | 12.93 | 8.32 | 1.554× | 0.00e+00 | 0.00e+00 |
| `gather_sum_f32_1024x512` | 11.35 | 8.75 | 1.297× | 9.91 | 7.52 | 1.317× | 1.53e-05 | 1.53e-05 |
| `cross_entropy_fwd_bwd_512x4096` | 48.56 | 45.80 | **1.060×** | 42.67 | 39.78 | **1.073×** | 0.00e+00 | 0.00e+00 |
| `rms_norm_mod_bf16_1024x1024` | 152.36 | 125.08 | 1.218× | 266.57* | 122.77 | 2.171×* | 6.25e-02 | 1.25e-01 |
| `token_mse_f32_1024x1024` | 52.01 | 37.86 | 1.374× | 43.72 | 31.81 | 1.374× | 0.00e+00 | 0.00e+00 |
| `split_table_sum_f32_16x65539` | 10.50 | 9.87 | **1.064×** | 17.37* | 8.91 | 1.949×* | 6.10e-05 | 6.10e-05 |

*\*On display RTX 3090 (`cuda:0`), `rms_norm_mod_bf16_1024x1024` and `split_table_sum_f32_16x65539` experienced display-GPU clock scaling during the CubeCL run (identical ATen `indexing_backward` ran 88.02 µs vs 46.52 µs on 3090, while matching 46.54 µs vs 46.78 µs on the dedicated RTX 3080).*

## Runtime & Follow-up Notes

- **GIL-free & Triton-free:** `gil_enabled: false`, `triton_loaded: false` verified post-execution on both GPUs.
- **Deterministic zero-tuning selection:** Extending `independent_planes (32, 4, 1)` to medium rows (`extent <= 1024 and outer >= 256`) cut `table_sum_f32_2048x512` from 9.05 µs (`2.06×`) to 4.93 µs (`1.12×` Triton) on RTX 3080.
- **Tracked performance follow-ups (`pytortch-backend-experiments-1gx`):**
  1. Vectorizing loads along a unit-stride reduction axis when the indirect index is reduction-invariant (`table_sum_bf16_1024x4096` `1.51×`/`1.55×`, `table_sum_f32_1024x4096` `1.25×`/`1.29×`).
  2. Safe fusion of pure pointwise producers/consumers with non-atomic indirect nodes and contiguous indirect pointwise vectorization (`token_mse_f32_1024x1024` `1.37×`, `rms_norm_mod` generated kernels).
