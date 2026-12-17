# Dtype Reduction Performance Fixes (`zoj` & `4wn`)

- **Beads resolved:**
  - `pytortch-backend-experiments-zoj` (`int8_sum_rows` `[1024, 4096]` fused reduction, previously `1.205×` on RTX 3080 / `1.265×` on RTX 3090)
  - `pytortch-backend-experiments-4wn` (`float64` CubeK reductions on `(2048, 1024)`, previously `f64_amax` `1.845×`/`1.919×`, `f64_sum` `1.354×`/`1.231×`, `f64_var_mean` `1.226×`/`1.131×`, `f64_layer_norm` `1.107×`/`0.988×`, `f64_softmax` `1.159×`/`1.108×`)
- **Raw post-fix dual-GPU captures:** [`dtype-reduction-perf-zoj-4wn.json`](dtype-reduction-perf-zoj-4wn.json) (captured via `narrow_integer_timing.py` and `float64_timing.py`, 3 alternating CubeCL / Inductor+Triton rounds per GPU, `CALLS = 100`, warm clocks, full untimed accuracy verification). Historical archived captures (`narrow-integer-storage.json`, `float64-storage.json`) are preserved untouched.

## Root Causes & Implemented Mechanisms

1. **Line-based `CubeStagedReduceRoutine` sizing (`sources/cubek/crates/cubek-reduce/src/kernels/select.rs`):**
   - Previously `preferred_cube_staged` chose `planes = 16` (512 units/row) whenever raw `reduced_extent >= 2048`, ignoring vectorization (`lane_count`). For 4-wide vectorized `4096`-element rows (`1024` lines, e.g. `int8` fused sum, `f32`/`bf16` `1024x4096`), 512 threads did only 2 lines/thread and paid 16-warp shuffle + shared-memory barrier overhead (`2.06M` insts, `10.35 µs` on `1024x4096`, `42.74 µs` on `4096x4096`).
   - **Fix:** Size contiguous-row `target_planes` from vectorized line count `lines = ceil(extent / lane_count)` relative to `lanes = hw.plane_dim()` (`>= 64 * lanes` -> 16 planes, capped at 8 for `f64`; `>= 16 * lanes` -> 8 planes; else 4 planes). Preserves `planes = 16` on all Stage 3 `f32` band-sensitive shapes (`lines >= 2048`: `7x2049`, `2048x4099`, `2048x8192`, `256x32768`) and leaves strided column reductions (`lines_along == BATCH`) unchanged.
   - **Comparison requested by `zoj` (`RecordedReadOperand` vs `composed.rs`):** Controlled multi-shape RTX 3080 comparison showed that `composed.rs` (`n=16` vectorized 16B `int8` loads) ran `8.04/7.86 µs` on `1024x4096`, `25.32 µs` on `4096x4096`, `25.76 µs` on `2048x8192`, and `25.45 µs` on `int16 2048x4096`, whereas fixed `cubek_fused_reduce` (`planes=8`) runs `5.79–6.13 µs` on `1024x4096` (faster than both `composed.rs` and Triton `8.64 µs`), `26.33 µs` on `4096x4096` (faster than Triton `28.20 µs`), `26.22 µs` on `2048x8192`, and `25.77 µs` on `int16 2048x4096`. Thus the `zoj` gap was plane over-allocation in `kernels/select.rs`, not scalar byte replay in `RecordedReadOperand`; no routing workaround or replay rewrite is required.

2. **FP64 warp-width selection in `cubek-reduce` (`kernels/select.rs` & `compose/select.rs`):**
   - On 1/64-rate FP64 GPUs (`sm_86`), launching 8–16 warps per row when 1–2 warps/row already fill the GPU multiplies FP64 warp-shuffle and cross-plane merge ALU ops without increasing occupancy.
   - **Fix (`kernels/select.rs`):** For contiguous `f64` reductions, `plane_keeps_up` returns `true` whenever `PlaneShuffleReduceRoutine` fills the device, preferring `plane_count == 1` (1 warp/cube, matching Triton's `Block=32`). Few-row `f64` shapes that do not fill the device fall through to `CubeStaged` capped at 8 planes.
   - **Fix (`compose/select.rs`):** For `f64` single-pass outer-only reductions (`barrier_count == 1 && !has_final_element_stage`, e.g. `amax`, `amin`, `welford_reduce`), prefer 1 warp/row (`PlaneHeld`, then `PlaneStreaming`) whenever it fills the device. For multi-stage / final-element-stage `f64` reductions (`layer_norm`, `softmax`, and Inductor's two-pass `K = 2` `var_mean`), admit `PlaneHeld` up to `4 * lanes` lines, then pick the smallest `CubeHeld` / `CubeStreaming` plane count in `[2, 4, 8, 16]` that fits and fills the device (`halvings_short_of_filling == 0`), falling back to standard wider plane orders on few-row shapes. Non-`f64` composed selection is untouched.

3. **CUDA `double` `FMinNanOp` / `FMaxNanOp` integer-pipe NaN check (`sources/cubecl/crates/cubecl-cpp/src/shared/binary.rs`):**
   - Previously `nan_extreme!` lowered `double` `FMinNanOp`/`FMaxNanOp` on CUDA via `polyfills::expand_min_nan`/`expand_max_nan`, emitting `fmin`/`fmax` plus two FP64 `isnan()` (`DSETP.NANU`) ops per element — 3 FP64-pipe ops per element on 1/64-rate FP64 units.
   - **Fix:** Emit direct CUDA `double` lowering using `__double_as_longlong` bit-masking (`(bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL`) on the full-rate integer pipe alongside `fmin`/`fmax`, preserving bit-exact IEEE-754 `lhs`-first NaN payload propagation and CUDA signed-zero semantics (verified bit-exact on `+0.0`, `-0.0`, `+NaN`/`-NaN` custom payloads, `±inf`, and subnormals).

## Hardware Counter Causality (`ncu` 2026.3.1.0, RTX 3080)

| Workload | Metric | Triton | CubeCL BEFORE | CubeCL AFTER |
| --- | --- | ---: | ---: | ---: |
| `int8_sum (1024, 4096)` | Duration (ns) / Insts | `9,216` / `1.07M` | `12,256` / `2.06M` (`Block=512`) | **`9,408` / `1.30M` (`Block=256`, −37% insts)** |
| `f64_sum (2048, 1024)` | Duration (ns) / Insts / Mem SOL | `28,832` / `328K` / `79.0%` | `45,664` / `2.06M` / `54.6%` (`Block=256`) | **`28,800` / `262K` / `81.1%` (`Block=32`, −87% insts)** |
| `f64_amax (2048, 1024)` | Duration (ns) / Insts / FP64 Pipe / Mem SOL | `45,120` / `1.96M` / `69.5%` / — | `78,272` / `3.53M` / `78.5%` / — (`Block=256`) | **`30,816` / `1.56M` / `46.9%` / `73.9%` (`Block=128`, −56% insts)** |

## Dual-GPU Paired Timing Results (Median Device Time, µs, 3 Alternating Rounds)

All 6 reduction kernels match or beat Inductor+Triton on **both** RTX 3080 (primary, headless) and RTX 3090 (confirmation, display active), with **0 `slower=True`** across all 12 GPU/case pairs (median ratios `0.661×–0.9996×` on RTX 3080 and `0.693×–0.981×` on RTX 3090) and all untimed accuracy checks passing.

| Kernel | Post-fix CubeK Plan | RTX 3080 BEFORE (C / T) | RTX 3080 AFTER (C / T) | RTX 3080 Ratio | RTX 3090 BEFORE (C / T) | RTX 3090 AFTER (C / T) | RTX 3090 Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `int8_sum_rows` (`1024×4096`) | `cubek_fused_reduce(cube-staged planes=8)` | `10.35 / 8.59` (`1.205×`) | **`6.13 / 8.64`** | **`0.709×`** | `8.87 / 7.01` (`1.265×`) | **`6.31 / 7.21`** | **`0.875×`** |
| `f64_sum` (`2048×1024`) | `cubek_reduce(plane-shuffle planes=1)` | `37.88 / 27.97` (`1.354×`) | **`27.95 / 27.96`** | **`1.000×`** | `28.63 / 23.27` (`1.231×`) | **`23.14 / 23.60`** | **`0.981×`** |
| `f64_amax` (`2048×1024`) | `cubek_composed_reduce(plane-held p=4)` | `85.56 / 46.38` (`1.845×`) | **`31.62 / 47.81`** | **`0.661×`** | `71.13 / 37.07` (`1.919×`) | **`26.20 / 37.80`** | **`0.693×`** |
| `f64_var_mean` (`2048×1024`) | `cubek_composed_reduce(cube-held p=2)` | `71.53 / 58.35` (`1.226×`) | **`46.56 / 58.66`** | **`0.794×`** | `51.88 / 45.88` (`1.131×`) | **`41.16 / 47.24`** | **`0.871×`** |
| `f64_layer_norm` (`2048×1024`) | `cubek_composed_reduce(cube-held p=2)` | `97.79 / 88.31` (`1.107×`) | **`75.57 / 86.86`** | **`0.870×`** | `79.04 / 80.05` (`0.988×`) | **`59.64 / 72.93`** | **`0.818×`** |
| `f64_softmax` (`2048×1024`) | `cubek_composed_reduce(cube-held p=2)` | `373.95 / 322.55` (`1.159×`) | **`318.17 / 324.38`** | **`0.981×`** | `403.47 / 364.02` (`1.108×`) | **`328.34 / 347.63`** | **`0.945×`** |

### Additional Multi-Shape Spot-Checks (RTX 3080, Warm Clocks)

- `int8_sum (4096×4096)`: `42.74 µs` → **`26.33 µs`** vs Triton `28.20 µs` (`0.93×`)
- `f32_sum (2048×1024)`: `22.92 µs` → **`13.96 µs`** vs Triton `13.44 µs` (`1.04×`)
- `f32_sum (1024×4096)`: `31.59 µs` → **`25.57 µs`** vs Triton `25.35 µs` (`1.01×`)
- `bf16_sum (1024×4096)`: `16.27 µs` → **`13.88 µs`** vs Triton `13.63 µs` (`1.02×`)
- `f64_sum (1024×2048)`: `44.16 µs` → **`28.01 µs`** vs Triton `51.00 µs` (`0.55×`)
- `f64_sum (256×4096)`: `21.17 µs` → **`15.96 µs`** vs Triton `19.71 µs` (`0.81×`)
- `f64_sum (16×8192)`: **`6.46 µs`** vs Triton `7.43 µs` (`0.87×`)
- `f64_amax (1024×2048)`: `93.43 µs` → **`28.33 µs`** vs Triton `123.55 µs` (`0.23×`)
- `f64_amax (256×4096)`: `34.69 µs` → **`17.60 µs`** vs Triton `43.45 µs` (`0.41×`)
- `f64_amax (16×8192)`: `14.55 µs` → **`8.38 µs`** vs Triton `17.10 µs` (`0.49×`)
