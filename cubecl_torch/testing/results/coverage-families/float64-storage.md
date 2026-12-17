# Float64 Storage, Pointwise & Reduction Timing Evidence (`float64-storage`, bead `4x9.11.3`)

- **Raw measurements & full provenance:** [`float64-storage.json`](float64-storage.json)
- **Structured qualification record:** [`float64-storage-qualification.json`](float64-storage-qualification.json)
- **Benchmark harness:** [`cubecl_torch/testing/float64_timing.py`](../../float64_timing.py) (`N = 2,097,152` pointwise elements / `16 MiB` per `float64` tensor; `(2048, 1024)` reduction shape; `CALLS = 100` per capture; 3 alternating CubeCL / Inductor+Triton warm-clock rounds per GPU)
- **Clean-worktree capture provenance:**
  - Git commit: `01bb038d7f3d83912f523f392cc20a1ad50fde34` (`dirty: false` on every capture across both GPUs)
  - `benchmark_script_sha256`: `e302bb99dca4c0019803199f7a37d4d0c3031c3b9ef7131873ba4c9fd2e9060d`
- **Classification & bandwidth methodology:**
  - **Effective algorithmic bandwidth** (`algorithmic_bytes_total / median_device_us`) reflects logical algorithmic traffic, not measured DRAM hardware counters.
  - **Honest classification:** Every case where the paired overlap rule sets `slower=true` is explicitly reported as `slower` (including sub-1% pointwise differences where round spread is tight), and cases where `slower=false` due to round spread despite `min(cubecl) > max(triton)` are explicitly reported as `inconclusive_consistent_disadvantage`.
  - **Launch counter note:** In the raw JSON, `cubecl_native_launches_per_call` reads `fixtures.native_launches()` (which sums stage0 + bridge launches), so bridged reduction cases report `cubecl_native_launches_per_call: 1` and `cubecl_bridge_launches_per_call: 1` for a single CUDA kernel launch (`kernels_per_call: 1.0` via CUPTI).
  - **Follow-up tracking:** Material `float64` CubeK reduction gaps are tracked under open bead **`pytortch-backend-experiments-4wn`** rather than accepted as passes.

## Environment Provenance

| Property | CubeCL (`cubecl`) | Inductor+Triton (`triton`) |
| --- | --- | --- |
| Python | `3.14.5` (`.venv/bin/python`, `GIL=off` before & after compile) | `3.14.5` (`/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`, `GIL=off` startup → `GIL=on` after Triton import) |
| PyTorch / CUDA / Triton | `2.14.1+cu130` / CUDA `13.0` / no Triton | `2.14.1+cu130` / CUDA `13.0` / Triton `3.8.0` |
| Driver | `621.14` | `621.14` |
| Primary GPU | NVIDIA GeForce RTX 3080 (`sm_86`, `cuda:1`, headless) | NVIDIA GeForce RTX 3080 (`sm_86`, `cuda:1`, headless) |
| Confirmation GPU | NVIDIA GeForce RTX 3090 (`sm_86`, `cuda:0`, display active) | NVIDIA GeForce RTX 3090 (`sm_86`, `cuda:0`, display active) |
| Untimed accuracy checks | **13/13 PASS** (exact-bit for `where`/`to_f32`/`f32_to_f64`/`bitcast`/`amax`; `<= 1e-14` arithmetic; `<= 1e-13` transcendentals; `<= 1e-10` reductions) | **13/13 PASS** |

## 1. Pointwise Float64 Kernels (`N = 2,097,152` elements)

### RTX 3080 (Primary, headless)

| Case | CubeCL median (µs) [min–max] | Triton median (µs) [min–max] | Ratio (C/T) | Classification | CubeCL eff. alg. BW (GB/s) | Selected CubeCL plan | Inductor/Triton kernel |
| --- | ---: | ---: | ---: | :---: | ---: | --- | --- |
| `f64_add` | 74.74 [74.57–74.84] | 74.38 [74.30–74.40] | 1.005× | `slower` | 673.4 | `vector_pointwise(w=2, wg=128, epu=1)` | `triton_poi_fused_add_0` |
| `f64_mul_add` | 96.74 [96.59–96.83] | 96.57 [96.46–96.60] | 1.002× | `within_band` | 693.7 | `vector_pointwise(w=2, wg=128, epu=1)` | `triton_poi_fused_add_mul_0` |
| `f64_exp` | 175.48 [173.93–178.50] | 178.13 [177.90–178.14] | 0.985× | `within_band` | 191.2 | `vector_pointwise(w=2, wg=64, epu=1)` | `triton_poi_fused_exp_0` |
| `f64_sin` | 202.91 [202.35–204.21] | 202.62 [200.14–204.98] | 1.001× | `within_band` | 165.4 | `vector_pointwise(w=2, wg=256, epu=1)` | `triton_poi_fused_sin_0` |
| `f64_where` | 78.19 [78.07–78.19] | 78.01 [77.55–78.01] | 1.002× | `inconclusive_consistent_disadvantage` | 670.5 | `scalar_pointwise(w=1, wg=128, epu=4)` | `triton_poi_fused_where_0` |
| `f64_to_f32` | 38.63 [38.55–38.65] | 38.43 [38.36–38.50] | 1.005× | `slower` | 651.5 | `scalar_pointwise(w=1, wg=128, epu=4)` | `triton_poi_fused__to_copy_0` |
| `f32_to_f64` | 38.65 [38.63–38.73] | 38.36 [38.35–38.41] | 1.008× | `slower` | 651.1 | `vector_pointwise(w=2, wg=128, epu=1)` | `triton_poi_fused__to_copy_0` |
| `f64_bitcast_i64` | 50.91 [50.89–50.91] | 50.73 [50.67–50.76] | 1.004× | `slower` | 659.1 | `vector_pointwise(w=2, wg=128, epu=1)` | `triton_poi_fused_clone_view_0` |

### RTX 3090 (Confirmation, display active)

| Case | CubeCL median (µs) [min–max] | Triton median (µs) [min–max] | Ratio (C/T) | Classification | CubeCL eff. alg. BW (GB/s) | Selected CubeCL plan | Inductor/Triton kernel |
| --- | ---: | ---: | ---: | :---: | ---: | --- | --- |
| `f64_add` | 62.42 [62.00–71.88] | 61.67 [61.52–68.11] | 1.012× | `within_band` | 806.3 | `vector_pointwise(w=2, wg=64, epu=1)` | `triton_poi_fused_add_0` |
| `f64_mul_add` | 80.35 [80.19–88.33] | 80.87 [80.21–92.59] | 0.994× | `within_band` | 835.2 | `vector_pointwise(w=2, wg=128, epu=1)` | `triton_poi_fused_add_mul_0` |
| `f64_exp` | 178.57 [154.46–385.63] | 248.92 [202.86–358.92] | 0.717× | `within_band` | 187.9 | `vector_pointwise(w=2, wg=64, epu=1)` | `triton_poi_fused_exp_0` |
| `f64_sin` | 221.34 [179.30–427.18] | 169.70 [168.34–214.97] | 1.304× | `within_band` | 151.6 | `vector_pointwise(w=2, wg=256, epu=1)` | `triton_poi_fused_sin_0` |
| `f64_where` | 65.26 [65.04–108.87] | 78.31 [64.69–89.28] | 0.833× | `within_band` | 803.4 | `scalar_pointwise(w=1, wg=128, epu=4)` | `triton_poi_fused_where_0` |
| `f64_to_f32` | 32.04 [31.92–58.77] | 31.65 [31.43–42.89] | 1.012× | `within_band` | 785.5 | `scalar_pointwise(w=1, wg=128, epu=4)` | `triton_poi_fused__to_copy_0` |
| `f32_to_f64` | 32.57 [32.52–32.64] | 31.40 [31.13–31.73] | 1.037× | `slower` | 772.7 | `scalar_pointwise(w=1, wg=64, epu=1)` | `triton_poi_fused__to_copy_0` |
| `f64_bitcast_i64` | 42.88 [42.06–50.29] | 47.66 [42.04–54.56] | 0.900× | `within_band` | 782.5 | `vector_pointwise(w=2, wg=128, epu=1)` | `triton_poi_fused_clone_view_0` |

## 2. Reduction Float64 Kernels (`(2048, 1024)` = 2,097,152 elements)

### RTX 3080 (Primary, headless)

| Case | CubeCL median (µs) [min–max] | Triton median (µs) [min–max] | Ratio (C/T) | Classification | CubeCL eff. alg. BW (GB/s) | Selected CubeCL/CubeK plan | Inductor/Triton kernel |
| --- | ---: | ---: | ---: | :---: | ---: | --- | --- |
| `f64_sum` | 37.88 [34.99–40.54] | 27.97 [27.86–28.07] | 1.354× | `slower` | 443.3 | `cubek_reduce(cube-staged-reduce planes=8)` | `triton_per_fused_sum_0` |
| `f64_amax` | 85.56 [81.47–86.09] | 46.38 [45.11–46.84] | 1.845× | `slower` | 196.3 | `cubek_composed_reduce(cube-held planes=8)` | `triton_per_fused_amax_0` |
| `f64_var_mean` | 71.53 [69.26–71.96] | 58.35 [56.89–58.48] | 1.226× | `slower` | 235.0 | `cubek_composed_reduce(cube-held planes=8)` | `triton_per_fused_var_mean_0` |
| `f64_layer_norm` | 97.79 [97.36–99.43] | 88.31 [79.72–89.11] | 1.107× | `slower` | 343.3 | `cubek_composed_reduce(cube-held planes=8)` | `triton_per_fused_native_layer_norm_0` |
| `f64_softmax` | 373.95 [368.26–380.67] | 322.55 [314.61–331.48] | 1.159× | `slower` | 89.7 | `cubek_composed_reduce(cube-held planes=8)` | `triton_per_fused__softmax_prepare_softmax_online_0` |

### RTX 3090 (Confirmation, display active)

| Case | CubeCL median (µs) [min–max] | Triton median (µs) [min–max] | Ratio (C/T) | Classification | CubeCL eff. alg. BW (GB/s) | Selected CubeCL/CubeK plan | Inductor/Triton kernel |
| --- | ---: | ---: | ---: | :---: | ---: | --- | --- |
| `f64_sum` | 28.63 [28.54–30.15] | 23.27 [23.21–23.90] | 1.231× | `slower` | 586.6 | `cubek_reduce(cube-staged-reduce planes=8)` | `triton_per_fused_sum_0` |
| `f64_amax` | 71.13 [62.82–79.43] | 37.07 [35.87–50.02] | 1.919× | `slower` | 236.1 | `cubek_composed_reduce(cube-held planes=8)` | `triton_per_fused_amax_0` |
| `f64_var_mean` | 51.88 [50.31–54.31] | 45.88 [43.17–56.95] | 1.131× | `within_band` | 324.0 | `cubek_composed_reduce(cube-held planes=8)` | `triton_per_fused_var_mean_0` |
| `f64_layer_norm` | 79.04 [72.83–87.33] | 80.05 [79.63–102.20] | 0.988× | `within_band` | 424.7 | `cubek_composed_reduce(cube-held planes=8)` | `triton_per_fused_native_layer_norm_0` |
| `f64_softmax` | 403.47 [398.52–413.99] | 364.02 [356.23–382.06] | 1.108× | `slower` | 83.2 | `cubek_composed_reduce(cube-held planes=8)` | `triton_per_fused__softmax_prepare_softmax_online_0` |

## 3. Observations & Honest Classification of Gaps

1. **Pointwise `float64` (8/8 cases) is at Triton parity within 0.8% on RTX 3080:**
   - Every pointwise case runs in **0.985×–1.008×** of Triton on the headless RTX 3080, achieving **651–694 GB/s** effective algorithmic bandwidth on memory-bound kernels (`f64_add`, `f64_mul_add`, `f64_where`, `f64_to_f32`, `f32_to_f64`, `f64_bitcast_i64`) and matching Triton on compute-bound `sm_86` FP64 transcendentals (`f64_exp` 0.985×, `f64_sin` 1.001×).
   - Four sub-1% pointwise cases on RTX 3080 (`f64_add` 1.005×, `f64_to_f32` 1.005×, `f32_to_f64` 1.008×, `f64_bitcast_i64` 1.004×) plus `f32_to_f64` on RTX 3090 (1.037×) trip the strict overlap `slower=true` criterion due to tight sub-0.3% run-to-run spread; `f64_where` (1.002× on 3080) is classified `inconclusive_consistent_disadvantage`. On RTX 3090, 7/8 pointwise cases are `within_band` (display activity increases round variance).
2. **Material `float64` CubeK reduction gaps — tracked in bead `pytortch-backend-experiments-4wn`:**
   - All five `(2048, 1024)` `float64` reductions execute cleanly through the CubeK bridge (`cubek_reduce` / `cubek_composed_reduce`, 1 kernel per call) and pass all accuracy checks, with `f64_layer_norm` reaching **0.988×** on RTX 3090 (`1.107×` on 3080).
   - However, four reduction kernels show material, reproducible slowdowns on both GPUs:
     - `f64_amax`: **1.845×** on 3080 (`85.56 µs` vs `46.38 µs`), **1.919×** on 3090 (`71.13 µs` vs `37.07 µs`)
     - `f64_sum`: **1.354×** on 3080 (`37.88 µs` vs `27.97 µs`), **1.231×** on 3090 (`28.63 µs` vs `23.27 µs`)
     - `f64_var_mean`: **1.226×** on 3080 (`71.53 µs` vs `58.35 µs`), **1.131×** on 3090
     - `f64_softmax`: **1.159×** on 3080 (`373.95 µs` vs `322.55 µs`), **1.108×** on 3090
   - **Working hypotheses (unmeasured, awaiting PTX/SASS and `ncu` profiling in `4wn`):**
     1. `FMaxNanOp`/`FMinNanOp` on CUDA `f64` lowers through `cubecl_core::frontend::polyfills::expand_max_nan` (`binary.rs:410`), amplifying FP64 instruction count on 1/64-rate Ampere FP64 units (`f64_amax` is slower than `f64_var_mean` on the identical shape).
     2. CubeK `f64` candidate selection (`cube-staged-reduce planes=8` / `cube-held planes=8`) register footprint and vectorization width vs streaming or native `double2` plans.
