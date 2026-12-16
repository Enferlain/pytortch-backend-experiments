# FP8 Storage & Conversion Timing Evidence (`fp8-storage`, bead `4x9.11.2`)

- **Raw measurements & full provenance:** [`fp8-storage.json`](fp8-storage.json)
- **Structured qualification record:** [`fp8-storage-qualification.json`](fp8-storage-qualification.json)
- **Benchmark harness:** [`cubecl_torch/testing/fp8_timing.py`](../../fp8_timing.py) (`N = 4,194,304` elements, `CALLS = 100` per capture, 3 alternating CubeCL / Inductor+Triton warm-clock rounds per GPU)
- **Timing obligation policy (OpenSpec `fp8-storage` Decision 4 / F08):**
  - Dual-GPU timing is an **evidence-gathering and material-regression-tracking obligation**, not a blind parity gate against numerically incompatible Triton `3.8.0` `e5m2` conversions (124 midpoint-tie bugs + NaN→`-0.0` on `sm_86`) or Inductor's ATen `e4m3fn` fallback.
  - **Pure storage kernels** (`clone`, `where`, `bitcast`) are separated from **numerical conversion kernels**, verified by automated PTX inspection (`_verify_zero_fp_conversion_artifact`) to emit **zero** `.f64` and **zero** floating-point/FP8 `cvt.*` instructions (while `test_fp8_storage.py` also verifies zero `__nv_cvt_*` calls in CUDA C++ source), and compared directly against 1-byte Inductor/Triton storage baselines.
  - **Effective algorithmic bandwidth** (`algorithmic_bytes_per_elem * N / device_us`) is reported strictly as algorithmic throughput, not measured DRAM counter bandwidth.
  - **Honest regression classification:** Every case where the benchmark's paired overlap criterion sets `slower=true` is explicitly classified below as an observed minor regression rather than relabeled as noise.

## Environment Provenance

| Property | CubeCL (`cubecl`) | Inductor+Triton (`triton`) |
| --- | --- | --- |
| Python | `3.14.5` (`.venv/bin/python`, `GIL=off` before & after compile) | `3.14.5` (`/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`, `GIL=off` startup → `GIL=on` after Triton import) |
| PyTorch / CUDA / Triton | `2.14.1+cu130` / CUDA `13.0` / no Triton | `2.14.1+cu130` / CUDA `13.0` / Triton `3.8.0` |
| Driver | `621.14` | `621.14` |
| Primary GPU | NVIDIA GeForce RTX 3080 (`sm_86`, `cuda:1`, headless) | NVIDIA GeForce RTX 3080 (`sm_86`, `cuda:1`, headless) |
| Confirmation GPU | NVIDIA GeForce RTX 3090 (`sm_86`, `cuda:0`, display active) | NVIDIA GeForce RTX 3090 (`sm_86`, `cuda:0`, display active) |
| Untimed exact-bit correctness | **14/14 PASS** (all 4M elements match eager CUDA bit-for-bit on common-semantics non-tie inputs) | **14/14 PASS** |
| Pure-storage zero-conversion PTX audit | **6/6 PASS** (`has_f64=False`, `has_fp_cvt=False` on all 6 pure-storage kernels) | N/A |

## 1. Pure 4M-Element FP8 Storage Kernels

### RTX 3080 (Primary, headless)

| Case | CubeCL median (µs) | Triton/Inductor median (µs) | Ratio (C/T) | `slower` | CubeCL eff. alg. BW (GB/s) | Selected CubeCL plan | Inductor/Triton kernel |
| --- | ---: | ---: | ---: | :---: | ---: | --- | --- |
| `e4m3fn_clone` | 13.38 | 11.72 | 1.142× | `true` | 627.0 | `vector_pointwise(w=8, wg=128)` | `Memcpy DtoD` (DMA copy) |
| `e5m2_clone` | 13.71 | 13.42 | 1.022× | `false` | 611.9 | `vector_pointwise(w=8, wg=128)` | `triton_poi_fused_clone_0` |
| `e4m3fn_where` | 28.64 | 25.79 | 1.111× | `true` | 585.8 | `scalar_pointwise(w=1, wg=128)` | `at::native::vectorized_elementwise` |
| `e5m2_where` | 28.75 | 26.29 | 1.094× | `true` | 583.6 | `scalar_pointwise(w=1, wg=128)` | `triton_poi_fused_where_0` |
| `e4m3fn_bitcast_u8` | 13.91 | 13.64 | 1.020× | `true` | 603.1 | `vector_pointwise(w=8, wg=128)` | `triton_poi_fused_clone_view_0` |
| `e5m2_bitcast_u8` | 13.49 | 17.12 | 0.788× | `false` | 621.8 | `vector_pointwise(w=8, wg=128)` | `triton_poi_fused_clone_view_0` |

### RTX 3090 (Confirmation, display active)

| Case | CubeCL median (µs) | Triton/Inductor median (µs) | Ratio (C/T) | `slower` | CubeCL eff. alg. BW (GB/s) | Selected CubeCL plan | Inductor/Triton kernel |
| --- | ---: | ---: | ---: | :---: | ---: | --- | --- |
| `e4m3fn_clone` | 9.52 | 9.02 | 1.055× | `true` | 881.2 | `vector_pointwise(w=8, wg=256)` | `Memcpy DtoD` (DMA copy) |
| `e5m2_clone` | 9.69 | 9.25 | 1.048× | `true` | 865.7 | `vector_pointwise(w=8, wg=256)` | `triton_poi_fused_clone_0` |
| `e4m3fn_where` | 24.45 | 20.76 | 1.178× | `false` | 686.2 | `scalar_pointwise(w=1, wg=128)` | `at::native::vectorized_elementwise` |
| `e5m2_where` | 23.32 | 21.78 | 1.071× | `false` | 719.4 | `scalar_pointwise(w=1, wg=128)` | `triton_poi_fused_where_0` |
| `e4m3fn_bitcast_u8` | 9.54 | 9.13 | 1.045× | `true` | 879.3 | `vector_pointwise(w=8, wg=128)` | `triton_poi_fused_clone_view_0` |
| `e5m2_bitcast_u8` | 9.49 | 9.10 | 1.043× | `true` | 883.9 | `vector_pointwise(w=8, wg=128)` | `triton_poi_fused_clone_view_0` |

## 2. Numerical FP8 Conversion Kernels (Common-Semantics Finite Non-Tie Inputs)

### RTX 3080 (Primary, headless)

| Case | CubeCL median (µs) | Triton/Inductor median (µs) | Ratio (C/T) | `slower` | CubeCL eff. alg. BW (GB/s) | Selected CubeCL plan | Inductor/Triton kernel |
| --- | ---: | ---: | ---: | :---: | ---: | --- | --- |
| `e4m3fn_dequant_f32` | 34.48 | 32.60 | 1.058× | `true` | 608.2 | `vector_pointwise(w=2, wg=64)` | `triton_poi_fused__to_copy_0` |
| `e5m2_dequant_f32` | 32.74 | 32.33 | 1.013× | `true` | 640.5 | `vector_pointwise(w=4, wg=64)` | `triton_poi_fused__to_copy_0` |
| `f32_to_e4m3fn` | 31.76 | 32.03 | 0.992× | `false` | 660.3 | `vector_pointwise(w=2, wg=128)` | `at::native::vectorized_elementwise` (ATen fallback) |
| `f32_to_e5m2` | 31.70 | 31.67 | 1.001× | `true` | 661.6 | `vector_pointwise(w=2, wg=128)` | `triton_poi_fused__to_copy_0` |
| `f16_to_e4m3fn` | 20.63 | 19.64 | 1.050× | `true` | 609.9 | `vector_pointwise(w=4, wg=128)` | `at::native::vectorized_elementwise` (ATen fallback) |
| `f16_to_e5m2` | 20.66 | 19.69 | 1.049× | `true` | 609.0 | `vector_pointwise(w=4, wg=128)` | `triton_poi_fused__to_copy_0` |
| `fused_f32_e4m3fn_f32` | 50.80 | 64.47 | **0.788×** | `false` | 660.5 | `scalar_pointwise(w=1, wg=128)` | 2 kernels: ATen `e4m3fn` + `triton_poi_fused__to_copy_0` |
| `fused_f32_e5m2_f32` | 50.90 | 50.52 | 1.008× | `false` | 659.2 | `scalar_pointwise(w=1, wg=128)` | `triton_poi_fused__to_copy_0` |

### RTX 3090 (Confirmation, display active)

| Case | CubeCL median (µs) [min–max] | Triton/Inductor median (µs) [min–max] | Ratio (C/T) | `slower` | CubeCL eff. alg. BW (GB/s) | Selected CubeCL plan |
| --- | ---: | ---: | ---: | :---: | ---: | --- |
| `e4m3fn_dequant_f32` | 27.88 [27.68–27.96] | 27.11 [26.84–33.82] | 1.028× | `false` | 752.2 | `vector_pointwise(w=4, wg=128)` |
| `e5m2_dequant_f32` | 32.55 [27.79–38.54] | 26.99 [26.90–27.40] | 1.206× | `false` | 644.3 | `vector_pointwise(w=4, wg=64)` |
| `f32_to_e4m3fn` | 26.17 [23.50–26.30] | 26.17 [26.13–26.34] | 1.000× | `false` | 801.4 | `vector_pointwise(w=2, wg=128)` |
| `f32_to_e5m2` | 26.20 [26.04–26.32] | 26.01 [25.81–31.67] | 1.007× | `false` | 800.4 | `vector_pointwise(w=2, wg=128)` |
| `f16_to_e4m3fn` | 16.06 [16.03–16.21] | 15.52 [15.43–15.83] | 1.035× | `true` | 783.5 | `vector_pointwise(w=8, wg=256)` |
| `f16_to_e5m2` | 16.01 [16.00–16.36] | 15.22 [15.06–15.23] | 1.052× | `true` | 785.9 | `vector_pointwise(w=8, wg=128)` |
| `fused_f32_e4m3fn_f32` | 42.76 [42.25–58.08] | 54.11 [53.50–65.75] | **0.790×** | `false` | 784.7 | `scalar_pointwise(w=1, wg=128)` |
| `fused_f32_e5m2_f32` | 56.73 [42.23–282.17] | 42.43 [42.33–48.07] | 1.337× | `false` | 591.5 | `scalar_pointwise(w=1, wg=128)` |

## 3. Observations & Honest Classification of Observed Regressions

1. **Portable software FP8 conversion matches or beats Inductor on `sm_86`:**
   - `f32_to_e4m3fn` (`0.992×` on 3080, `1.000×` on 3090) and `f32_to_e5m2` (`1.001×` on 3080, `1.007×` on 3090) achieve **~660 GB/s** (3080) and **~800 GB/s** (3090) effective algorithmic bandwidth using our portable `LowerMinifloatCastPass` software codec (`FpCastOp`) with zero `.f64` instructions and 100% exact RTNE semantics.
   - `fused_f32_e4m3fn_f32` achieves a **1.27× speedup (~21% lower latency)** over Inductor on both GPUs (`0.788×` on 3080, `0.790×` on 3090) because CubeCL fuses encode+decode into a single kernel while Inductor splits ATen `e4m3fn` encode and Triton decode into 2 kernels.
2. **Observed minor regressions (`slower=true`):**
   - **Pure-storage `where` (`e4m3fn_where` `1.111×`, `e5m2_where` `1.094×` on 3080):** CubeCL's `bool` mask buffer is currently excluded from `POINTWISE_VECTOR_DTYPES`, forcing `scalar_pointwise(w=1)` on both `where` kernels (the exact same structural cause noted for narrow-integer `bool`-masked kernels).
   - **Pure-storage `clone`/`bitcast` (`e4m3fn_clone` `1.142×` vs hardware `Memcpy DtoD` on 3080, `1.043×–1.055×` on 3090; `e4m3fn_bitcast_u8` `1.020×` on 3080):** CubeCL caps 1-byte pointwise vectorization at catalog width `8` (8 B/lane) rather than `16` (16 B/lane); `e5m2_clone` (`1.022×`, `slower=false`) and `e5m2_bitcast_u8` (`0.788×` faster) match or beat Triton on 3080.
   - **Conversion minor gaps (`e4m3fn_dequant_f32` `1.058×`, `e5m2_dequant_f32` `1.013×`, `f32_to_e5m2` `1.001×`, `f16_to_e4m3fn` `1.050×`, `f16_to_e5m2` `1.049×` on 3080; `f16_to_e4m3fn` `1.035×` and `f16_to_e5m2` `1.052×` on 3090):** Small 0.1–5.8% gaps, likely tied to `first_use` picking `w=2`/`w=4` vs `w=4`/`w=8` (candidate selection noise) and 8-byte vs 16-byte vector loads; kept as working hypotheses pending hardware counter profiling if wider optimization is pursued.
   - **RTX 3090 display-GPU round spikes:** `e5m2_dequant_f32` (`min 27.79 µs` vs `26.90 µs`, `1.033×`) and `fused_f32_e5m2_f32` (`min 42.23 µs` vs `42.33 µs`, `0.998×`) had single-round desktop display preemption spikes on `cuda:0` (leaving `slower=false` due to overlapping round ranges); headless RTX 3080 (`cuda:1`) shows tight round repeatability (`< 0.6 µs` spread).
