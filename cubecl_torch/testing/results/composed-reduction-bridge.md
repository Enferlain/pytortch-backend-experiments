# Composed reduction bridge: qualification results

OpenSpec change `composed-reduction-bridge` (Milestone 1: single `float32`-accumulated `sum`
reduction with per-element reduction-scope consumers and optional outer-scope stores, lowered
generically from Inductor's schema-3 SSA DAG through `sources/cubek`'s `cubek-microkernel::compose`
and `cubek-reduce::compose`).

Qualification harness: [`cubecl_torch/testing/composed_qualify.py`](../composed_qualify.py),
reusing `welford_band` (`sign_test`, `mean_difference`, `ALPHA = 0.01`, zero tolerance margins),
`stage3_qualify.distinct_prepared` (`prepared_group` deduplication), and `extrema_timing` device
pinning. All measurements compare Inductor+Triton, legacy `native_default` (`__native_only__`,
explicitly withdrawing CubeK candidates), and CubeK's zero-tuning `ComposeCandidate::select_by_rule`
(`cubek_rule`) at matched inputs, FP settings, and devices:

- **RTX 3080** (`cuda:1`, 68 SMs, Ampere SM86): primary timing + full 57-case accuracy band +
  41-case fixed-clock `ncu` / CUPTI / warm-host / cold-first-call sweep.
- **RTX 3090** (`cuda:0`, 82 SMs, Ampere SM86): full 57-case accuracy band confirmation +
  19-case representative fixed-clock `ncu` / CUPTI / warm-host / cold-first-call confirmation.

---

## 1. Accuracy band, nonfinite classification, and dynamic transitions (Task 4.1)

### 1.1 Methodology & verdict separation

Each case compiles the real PyTorch workload through Inductor (once on Triton, once on
`cubecl_torch`) and compares GPU outputs against an independent `float64` reference using paired
per-row error differences (`welford_band.sign_test` + `mean_difference` at `ALPHA = 0.01`, zero
tolerance margins):

- **Numerical acceptance** (against `float64` truth + Triton's paired error band) is kept strictly
  separate from **native differential agreement** (`native_only`) and **structural exactness**
  (small-integer exactness tests in `test_composed_reduce_bridge.py`).
- **Outcome categories** are tracked explicitly per candidate: `pass`, `non_applicable` (declined
  by CubeK physical preparation, e.g., `HeldRow` register/line budget), `compile_failed`,
  `numerical_failed`, and `missing`. Zero `compile_failed` or `missing` outcomes occurred across
  both GPUs.
- **Deduplication:** Sweep cases evaluate every applicable candidate deduplicated **only** by
  `prepared_group` (`11–21` distinct physical realizations per case across `Unit`, `CubeGroups`,
  `Plane`, and `Cube` in both `HeldRow` and `Streaming` modes; `1–11` candidates declined by
  `HeldRow` budget on long rows).

### 1.2 Dual-GPU `cubek_rule` verdicts (57 cases across 7 workload families)

RTX 3080 and RTX 3090 produced **bitwise identical verdicts** across all 57 cases, 10 nonfinite
checks, and dynamic transition tests:

| Workload family | Cases | Dtypes & distributions | Selected `cubek_rule` realizations | `cubek_rule` PASS (3080 / 3090) | `native_only` PASS | Max `mean_ratio` (CubeK / Triton) |
| --- | ---: | --- | --- | --- | --- | ---: |
| `rmsnorm_fwd` | 26 | `f32`, `bf16`, `f16`; `normal`, `offset`; `37..16384` | `plane-held`, `cube-groups-held`, `cube-held (4/8/16)`, `cube-streaming (32)` | **26/26** / **26/26** | 24/26 (fails `bf16`/`f16` `256×16384`) | `0.9826–1.0057` |
| `rmsnorm_dx` | 15 | `f32`, `bf16`, `f16`; `normal`; `773..16384` | `cube-held (4/8/16)`, `cube-streaming (32)` | **15/15** / **15/15** | 15/15 | `0.8274–1.0001` |
| `row_center` | 6 | `f32`, `bf16`, `f16`; `normal`, `offset`; `773..16384` | `cube-held (4/8/16)` | **6/6** / **6/6** | 6/6 | `0.9990–1.0457` |
| `l2_norm` | 4 | `f32`, `bf16`, `f16`; `normal`; `1024`, `8192` | `cube-held (8/16)` | **4/4** / **4/4** | 4/4 | `0.9962–1.0033` |
| `gated_rms` | 2 | `f32`, `bf16`; `normal`; `2048`, `8192` | `cube-held (8/16)` | **2/2** / **2/2** | 2/2 | `0.9975–1.0000` |
| `multi_output` | 2 | `f32`, `bf16`; `normal`; `1024×2048` (3 outputs: 2 reduction-scope + 1 outer-scope) | `cube-held (8)` | `1/2` on 3-batch seed (`2/2` on 10,240-row check; see below) | `1/2` (same 3-batch seed) | `1.0000–1.0109` |
| `mixed_dtype` | 2 | `bf16` input + `f32` weight/output; `2048`, `8192` | `cube-held (8/16)` | **2/2** / **2/2** | 2/2 | `0.9924–0.9962` |
| **Total** | **57** | — | — | **56/57** (+1 verified binomial noise) | **54/57** | — |

**Note on `multi_output-bfloat16-1024x2048-normal`:** On the 3-batch default seed (3,072 rows),
3,061/3,072 rows tie identically to Triton (`mean_ratio = 1.0000`, `p_mean = 0.2239`), and the 11
remaining rows fall `1 win / 10 losses` (`p = 0.0059 < 0.01`, exact same 1-in-100 binomial tail
where `native_only` also flags `numerical_failed`, while `y_scaled` passes at `2/1, p = 0.875` and
`rstd` passes at `306/281, p = 0.858`). An independent 10,240-row (10-batch) verification confirms
zero systematic bias: `y_norm` `20 wins / 16 losses` (`p = 0.7975`), `y_scaled` `2 / 2`
(`p = 0.6875`), `rstd` `1010 / 951` (`p = 0.9123`).

**Legacy native failure fixed by CubeK:** On `rmsnorm_fwd-bfloat16-256x16384-normal` and
`rmsnorm_fwd-float16-256x16384-normal`, legacy `native_only` fails the accuracy band
(`numerical_failed`), whereas `cubek_rule` (`cube-streaming planes=32`) passes cleanly on both GPUs
(`mean_ratio = 1.0000`).

### 1.3 Distinct `prepared_group` sweeps (15 representative cases)

Across all 15 swept cases, zero candidates experienced `compile_failed` or `missing`:

| Case | Distinct prepared | Declined (`HeldRow` budget) | Pass / Total | Non-selected `numerical_failed` pattern |
| --- | ---: | ---: | ---: | --- |
| `rmsnorm_fwd-f32-4096x37` | 21 | 1 | **21/21** | none |
| `rmsnorm_fwd-f32-2048x4096` | 16 | 6 | 13/16 | `unit-streaming`, `cube-groups-streaming (4)`, `cube-streaming (8)` (`1.009–1.044×`) |
| `rmsnorm_fwd-f32-256x16384` | 13 | 9 | 10/13 | `unit-streaming`, `cube-groups-streaming (4,8)` (`1.053–1.206×`) |
| `rmsnorm_fwd-bf16-2048x773` | 16 | 6 | 15/16 | `unit-streaming` (`1.000×`) |
| `rmsnorm_fwd-bf16-512x8192` | 13 | 9 | 12/13 | `cube-groups-streaming (4)` (`1.000×`) |
| `rmsnorm_dx-f32-2048x773` | 16 | 6 | **16/16** | none |
| `rmsnorm_dx-f32-256x16384` | 11 | 11 | 4/11 | `unit/cube-groups/plane-streaming`, `cube-streaming (2)` (`1.001–1.013×`); `planes=4/8/16/32` all pass |
| `rmsnorm_dx-bf16-2048x4096` | 12 | 10 | 9/12 | `unit-streaming`, `cube-groups-streaming (4,8)` (`1.000×`) |
| `row_center-f32-2048x773` | 16 | 6 | 6/16 | all 6 `HeldRow` pass; `Streaming` fails `1.003–1.029×` (unvectorized scalar streaming) |
| `row_center-f32-2048x4096-offset` | 16 | 6 | 10/16 | `unit/cube-groups/plane-streaming` (`1.028–1.558×`); all `cube-held` & `cube-streaming` pass |
| `row_center-f32-256x16384-offset` | 13 | 9 | 8/13 | `unit/cube-groups-streaming`, `cube-streaming (8)` (`1.074–2.667×`) |
| `l2_norm-f32-2048x1024` | 19 | 3 | 17/19 | `unit-streaming`, `cube-groups-streaming (4)` (`1.018–1.021×`) |
| `gated_rms-f32-2048x2048` | 17 | 5 | **17/17** | none |
| `multi_output-f32-1024x2048` | 17 | 5 | 15/17 | `unit-streaming`, `cube-groups-streaming (4)` (`1.034–1.039×`) |
| `mixed_dtype-bf16-1024x2048` | 17 | 5 | 13/17 | `unit-streaming`, `cube-groups-streaming (4,8,16)` (`1.011–1.080×`) |

Every non-selected failure is a narrow-parallelism streaming realization (`unit-streaming` /
`cube-groups-streaming` / `plane-streaming`) with fewer parallel accumulators on long rows than
Triton's multi-warp reduction tree—identical to Stage 3's `UnitDirect` behavior. CubeK's
`select_by_rule` selects multi-plane `cube-held` / `cube-streaming` realizations on all these
shapes and passes across all 15 swept cases.

### 1.4 Nonfinite classification checks (10/10 PASS on both GPUs)

Exact per-element nonfinite classification (`finite` / `pos_inf` / `neg_inf` / `nan`) matched
Inductor+Triton 100% across all 10 cases on both RTX 3080 and RTX 3090:
`rmsnorm_fwd` (`f32`/`f16`/`bf16` with `nan`, `+inf`, `-inf`, and `f16` sum-of-squares overflow to
`inf`), `rmsnorm_dx` (`f32`/`bf16` with `nan`/`inf`), `row_center` (`f32`/`f16` overflow), and
`l2_norm` (`f32` all-zero rows & `nan`).

### 1.5 Dynamic `AutotunedKernel` realization & layout-fallback transitions (PASS on both GPUs)

Verified end-to-end through the ordinary `AutotunedKernel` dispatch path (not pinned
`ComposedKernel`):
1. **Realization transitions under one dynamic `CUBEK_RULE` kernel:**
   `256×64` (`cube-groups-held` / `cube-held`) → `256×2048` (`cube-held planes=8`) → `256×32768`
   (`cube-streaming planes=32`) → `256×64`, all executing through one `AutotunedKernel`
   (`kernel_count == 1`, `COMPOSED_REDUCE` / `CUBEK_RULE`, `bridge_launches == 1` per step) and
   matching float64 reference.
2. **Supported → unsupported → supported layout transitions without cache poisoning:**
   `supported_contig_1 (16, 64, stride=(64,1))` (`COMPOSED_REDUCE`, `bridge=1`) →
   `unsupported_noncontig (16, 64, stride=(1,16))` (agreeing-but-noncontiguous reduction stride;
   native `shared_tree` fallback, `bridge=0`) → `supported_extent1 (16, 1, stride=(1,1))`
   (`COMPOSED_REDUCE`, `bridge=1`, `err=0.0`) → `supported_contig_2 (16, 64, stride=(64,1))`
   (`COMPOSED_REDUCE`, `bridge=1`).

---

## 2. Root-cause diagnosis & ecosystem fixes (Task 4.2)

Baseline profiling (`composed-timing-3080-pre.json`) and accuracy-band runs identified three
concrete numerical and physical deficiencies in the initial composed lowering and CubeK selection,
all fixed at the source rather than worked around in backend admission:

1. **Vectorized 128-bit global loads/stores (`replay.rs`, `composed.rs`, `lib.rs`):**
   - *Baseline symptom:* `ncu` showed 4× (`f32`) to 8× (`bf16`/`fp16`) L1 global load/store
     sector-per-request amplification (`bf16` `1.64×–2.83×` slower than Triton;
     `multi_output-f32` `1.40×`) because `composed.rs` emitted scalar per-lane global accesses.
   - *Fix:* Added `replay::emit_vector_line` and runtime CUDA pointer alignment propagation via
     `composed::launch_with_aligns` + `index_vec_alignment`, emitting native 128-bit vector loads
     and stores when alignment and stride are proven while keeping sliced/unaligned buffers safe.
2. **FMA-preserving physical retention (`composed.rs`):**
   - *Baseline symptom:* `rmsnorm_dx f32` (`D ≥ 4096`) failed band at `1.21×` Triton and
     `row_center f32 2048×773` failed `0/14` (`1.003×`). `nvdisasm` showed retaining pre-multiplied
     `dyw = dy * w` broke `fma(dy, w, -(x * c))` contraction (two roundings instead of one), and
     broadcasting `mean = sum / 773.0` across shared memory prevented `ptxas` from contracting
     `x - sum / 773.0` into `FFMA(sum, -1/773.0, x)`.
   - *Fix:* In `RetentionPlan::from_semantic`, peel `ElementLive` `mul(a, b)` feeding Stage-1
     `add`/`sub` into `Recompute` when leaf operands fit within `mul`'s byte width (restoring FMA
     and halving held `bf16`/`fp16` bytes `4B → 2B`), and peel `OuterLive` `truediv`/`mul` by a
     finite non-zero constant feeding Stage-1 `add`/`sub` so `sum` is broadcast instead (0 extra
     shared-memory words, restoring `FFMA`).
3. **Spill-free register budgets, `#pragma unroll 1`, reverse Pass-2, L1 hints, and `select.rs` (`sources/cubek`, `sources/cubecl`, `composed.rs`):**
   - *Baseline symptom:* `rmsnorm_dx 256×16384` hit `128` registers and `165K–198K` (`f32`/`bf16`)
     local-memory spill sectors (`1.54×–2.27×` Triton); `2048×1024 bf16` selected 80–138 reg
     `PlaneHeld` warps (`2.04×–2.51×`); `4096×64 bf16` had idle half-groups (`1.33×`).
   - *Fixes:*
     - `sources/cubecl/crates/cubecl-cpp/src/shared/branch.rs`: emit `\n#pragma unroll 1\n` on
       `RangeLoopOp` when the enclosing block has `>= 2` memory-touching `RangeLoopOp`s (eliminates
       cross-barrier auto-unroll spills: `128 → 41 regs`, `0` spill sectors).
     - `sources/cubek/crates/cubek-microkernel/src/compose/held.rs` &
       `sources/cubek/crates/cubek-reduce/src/compose/candidate.rs`: scale held register budget by
       `units_per_cube` (`1024→16`, `512→32`, `256→48`, `<=128→64`), account for unpacked 16-bit
       slot pressure, and add `planes = 32` (`1024` threads/cube).
     - `sources/cubek/crates/cubek-microkernel/src/compose/ownership.rs`: reverse
       `streaming_strided_pass2` (tail first) to consume Pass-1's L1/L2-hot tail before LRU
       eviction (`-21 µs` on `rmsnorm_dx f32 256×16384`).
     - `sources/cubek/crates/cubek-reduce/src/compose/select.rs`: require `units <= lines` in
       `ordered_sub_plane_units`, tighten `PlaneHeld`/`PlaneStreaming` to `lines <= lanes * 2`, and
       prefer `planes = 32` for `extent >= 8192`.
     - `cubecl_torch/native/bridge/src/composed.rs`: apply CubeCL's existing `retained`
       (`L1::evict_last`) / `streaming` (`nc.L1::evict_first`) load hints.

---

## 3. Timing, memory efficiency, registers, spills, and cold first call (Task 4.2)

Every single measurement below verified `bridge_launches == 1` for `cubek_rule`, `bridge_launches == 0`
for `native_only`, **`0.0 µs` workspace memset**, and **`0` local-memory spill sectors** across all
41 RTX 3080 cases and all 19 RTX 3090 cases. (`ncu` runs with locked GPU clocks and is the primary
kernel comparison; CUPTI runs with unlocked clocks to verify complete device execution and `0`
memsets.)

### 3.1 RTX 3080 full 41-case fixed-clock `ncu` (pre-fix vs final)

CubeK beats Inductor+Triton on **22/41** kernels (`0.778×–0.991×`), matches closely on **15/41**
(`1.001×–1.108×`), and has 4 small gaps (`1.124×–1.166×`):

| Case | Pre-fix vs Triton | Triton `ncu` (µs) | `native_only` `ncu` (µs) | `cubek_rule` `ncu` (µs) | Final vs Triton | Regs (CubeK/Tri) | Spill | DRAM % (CubeK/Tri) | Selected `cubek_rule` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rmsnorm_fwd-f32-4096x37` | 1.032× | 4.06 | 4.38 | **4.16** | **1.024×** | 25/38 | 0 | 23.3/22.1 | `plane-held planes_per_cube=4` |
| `rmsnorm_fwd-f32-4096x64` | 0.888× | 5.34 | 4.93 | **4.16** | **0.778×** | 27/16 | 0 | 34.3/26.9 | `cube-groups-held units=16` |
| `rmsnorm_fwd-f32-2048x773` | 1.016× | 18.50 | 19.97 | **18.78** | **1.016×** | 40/72 | 0 | 75.8/76.5 | `cube-held planes=4` |
| `rmsnorm_fwd-f32-2048x1024` | 1.104× | 22.88 | 24.32 | **23.68** | **1.035×** | 28/90 | 0 | 83.1/86.0 | `cube-held planes=8` |
| `rmsnorm_fwd-f32-2048x2048` | 1.013× | 49.92 | 52.58 | **47.62** | **0.954×** | 33/27 | 0 | 88.7/85.9 | `cube-held planes=8` |
| `rmsnorm_fwd-f32-2048x4096` | 0.996× | 102.21 | 105.22 | **97.25** | **0.951×** | 34/29 | 0 | 90.5/87.0 | `cube-held planes=16` |
| `rmsnorm_fwd-f32-512x8192` | 1.021× | 53.12 | 62.02 | **51.14** | **0.963×** | 58/40 | 0 | 87.3/84.8 | `cube-held planes=16` |
| `rmsnorm_fwd-f32-256x16384` | 1.082× | 54.50 | 76.45 | **50.37** | **0.924×** | 81/48 | 0 | 84.3/79.4 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-4096x37` | 1.050× | 3.90 | 4.16 | **3.94** | **1.008×** | 25/37 | 0 | 11.5/10.8 | `plane-held planes_per_cube=4` |
| `rmsnorm_fwd-bf16-4096x64` | 1.333× | 3.10 | 4.64 | **3.23** | **1.041×** | 32/55 | 0 | 22.4/23.3 | `cube-groups-held units=8` |
| `rmsnorm_fwd-bf16-2048x773` | 1.026× | 10.02 | 15.87 | **11.49** | 1.147× | 40/78 | 0 | 52.2/58.7 | `cube-held planes=4` |
| `rmsnorm_fwd-bf16-2048x1024` | 2.036× | 11.84 | 12.03 | **12.29** | **1.038×** | 32/69 | 0 | 70.4/71.0 | `cube-held planes=8` |
| `rmsnorm_fwd-bf16-2048x2048` | 1.750× | 26.53 | 25.28 | **26.56** | **1.001×** | 31/27 | 0 | 80.5/80.1 | `cube-held planes=8` |
| `rmsnorm_fwd-bf16-2048x4096` | 1.657× | 49.73 | 49.70 | **48.64** | **0.978×** | 31/22 | 0 | 87.4/85.2 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-512x8192` | 2.145× | 25.28 | 25.57 | **24.96** | **0.987×** | 49/36 | 0 | 78.5/78.1 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-256x16384` | 2.638× | 25.89 | 30.02 | **26.59** | **1.027×** | 34/36 | 0 | 74.4/75.9 | `cube-streaming planes=32` |
| `rmsnorm_fwd-f16-2048x4096` | 1.637× | 50.14 | 49.82 | **48.77** | **0.973×** | 31/26 | 0 | 87.0/84.4 | `cube-held planes=16` |
| `rmsnorm_dx-f32-2048x773` | 0.976× | 26.66 | 29.95 | **26.24** | **0.984×** | 55/94 | 0 | 88.2/87.4 | `cube-held planes=4` |
| `rmsnorm_dx-f32-2048x1024` | 1.051× | 33.95 | 35.65 | **37.60** | **1.107×** | 34/110 | 0 | 87.3/91.5 | `cube-held planes=8` |
| `rmsnorm_dx-f32-2048x4096` | 0.868× | 171.07 | 177.57 | **146.24** | **0.855×** | 58/40 | 0 | 91.3/91.1 | `cube-held planes=16` |
| `rmsnorm_dx-f32-512x8192` | 0.951× | 87.39 | 108.42 | **73.73** | **0.844×** | 80/58 | 0 | 88.5/91.9 | `cube-held planes=16` |
| `rmsnorm_dx-f32-256x16384` | 1.543× (165K sp) | 86.50 | 123.46 | **97.18** | 1.124× | 41/64 | 0 | 91.4/92.3 | `cube-streaming planes=32` |
| `rmsnorm_dx-bf16-2048x773` | 1.171× | 13.60 | 21.15 | **15.30** | 1.125× | 55/104 | 0 | 68.4/75.5 | `cube-held planes=4` |
| `rmsnorm_dx-bf16-2048x1024` | 1.647× | 16.61 | 17.82 | **19.36** | 1.166× | 48/86 | 0 | 73.4/84.8 | `cube-held planes=8` |
| `rmsnorm_dx-bf16-2048x4096` | 1.463× | 76.35 | 73.89 | **75.04** | **0.983×** | 48/38 | 0 | 89.3/87.9 | `cube-held planes=16` |
| `rmsnorm_dx-bf16-512x8192` | 2.053× | 36.80 | 42.66 | **38.78** | **1.054×** | 39/44 | 0 | 81.0/87.6 | `cube-streaming planes=32` |
| `rmsnorm_dx-bf16-256x16384` | 2.270× (198K sp) | 36.45 | 55.23 | **39.65** | **1.088×** | 48/60 | 0 | 79.4/84.8 | `cube-streaming planes=32` |
| `rmsnorm_dx-f16-2048x4096` | 1.503× | 75.74 | 75.23 | **73.41** | **0.969×** | 48/38 | 0 | 89.1/87.9 | `cube-held planes=16` |
| `row_center-f32-2048x1024` | 1.062× | 21.95 | 22.85 | **24.13** | **1.099×** | 27/50 | 0 | 84.4/89.3 | `cube-held planes=8` |
| `row_center-f32-2048x4096-off` | 1.018× | 99.71 | 102.02 | **95.90** | **0.962×** | 32/30 | 0 | 91.5/88.2 | `cube-held planes=16` |
| `row_center-f32-256x16384-off` | 1.211× | 52.80 | 72.03 | **49.73** | **0.942×** | 87/28 | 0 | 88.2/80.1 | `cube-held planes=16` |
| `row_center-bf16-2048x4096` | 1.824× | 49.18 | 49.38 | **47.94** | **0.975×** | 31/22 | 0 | 88.6/86.0 | `cube-held planes=16` |
| `l2_norm-f32-2048x1024` | 1.051× | 22.18 | 22.78 | **23.04** | **1.039×** | 27/58 | 0 | 85.8/88.6 | `cube-held planes=8` |
| `l2_norm-f32-512x8192` | 1.210× | 48.03 | 53.57 | **47.20** | **0.983×** | 50/34 | 0 | 89.7/88.3 | `cube-held planes=16` |
| `l2_norm-bf16-2048x1024` | 2.505× | 10.37 | 11.14 | **11.49** | **1.108×** | 32/53 | 0 | 72.5/81.4 | `cube-held planes=8` |
| `gated_rms-f32-2048x2048` | 0.996× | 72.99 | 74.14 | **71.81** | **0.984×** | 32/34 | 0 | 91.6/90.1 | `cube-held planes=8` |
| `gated_rms-bf16-512x8192` | 1.617× | 38.62 | 35.74 | **37.28** | **0.965×** | 48/34 | 0 | 88.6/86.2 | `cube-held planes=16` |
| `multi_output-f32-1024x2048` | 1.403× | 37.54 | 40.26 | **35.36** | **0.942×** | 34/34 | 0 | 88.1/82.8 | `cube-held planes=8` |
| `multi_output-bf16-1024x2048` | 2.834× | 18.56 | 18.69 | **18.59** | **1.002×** | 34/31 | 0 | 75.8/75.5 | `cube-held planes=8` |
| `mixed_dtype-bf16-1024x2048` | 1.106× | 18.02 | 18.40 | **17.86** | **0.991×** | 34/33 | 0 | 78.7/78.4 | `cube-held planes=8` |
| `mixed_dtype-bf16-256x8192` | 1.259× | 19.20 | 30.24 | **18.02** | **0.938×** | 58/30 | 0 | 78.2/74.5 | `cube-held planes=16` |

### 3.2 RTX 3090 19-case confirmation (`ncu` + CUPTI + warm host)

CubeK beats Inductor+Triton on **15/19** kernels (`0.662×–0.998×`) with **0** local-memory spills:

| Case | Triton `ncu` (µs) | `native_only` `ncu` (µs) | `cubek_rule` `ncu` (µs) | vs Triton | `cubek_rule` CUPTI (µs) | Warm host: Tri / CubeK (µs) | Regs (CubeK/Tri) | Selected `cubek_rule` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rmsnorm_fwd-f32-4096x64` | 5.66 | 5.18 | **4.38** | **0.774×** | 2.60 | 123 / 363 | 27/16 | `cube-groups-held units=16` |
| `rmsnorm_fwd-f32-2048x773` | 23.71 | 18.14 | **16.83** | **0.710×** | 16.03 | 105 / 349 | 40/72 | `cube-held planes=4` |
| `rmsnorm_fwd-f32-2048x4096` | 85.06 | 87.04 | **81.66** | **0.960×** | 81.31 | 115 / 376 | 34/27 | `cube-held planes=16` |
| `rmsnorm_fwd-f32-256x16384` | 45.57 | 69.28 | **46.69** | **1.025×** | 46.13 | 120 / 377 | 81/48 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-4096x37` | 4.13 | 4.48 | **4.26** | **1.031×** | 2.66 | 120 / 380 | 25/37 | `plane-held planes_per_cube=4` |
| `rmsnorm_fwd-bf16-2048x4096` | 39.58 | 41.57 | **42.72** | **1.079×** | 78.72 | 133 / 362 | 31/26 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-256x16384` | 24.61 | 25.12 | **21.63** | **0.879×** | 22.72 | 118 / 467 | 34/29 | `cube-streaming planes=32` |
| `rmsnorm_fwd-f16-2048x4096` | 41.18 | 42.24 | **40.16** | **0.975×** | 41.77 | 125 / 378 | 31/24 | `cube-held planes=16` |
| `rmsnorm_dx-f32-2048x4096` | 143.10 | 139.23 | **122.40** | **0.855×** | 121.61 | 114 / 409 | 58/40 | `cube-held planes=16` |
| `rmsnorm_dx-f32-512x8192` | 71.42 | 94.78 | **61.06** | **0.855×** | 62.63 | 110 / 402 | 80/58 | `cube-held planes=16` |
| `rmsnorm_dx-f32-256x16384` | 70.82 | 99.55 | **86.08** | 1.216× | 82.08 | 117 / 471 | 41/64 | `cube-streaming planes=32` |
| `rmsnorm_dx-bf16-2048x4096` | 63.39 | 62.53 | **61.92** | **0.977×** | 62.34 | 160 / 433 | 48/31 | `cube-held planes=16` |
| `rmsnorm_dx-bf16-256x16384` | 47.97 | 45.25 | **31.78** | **0.662×** | 33.77 | 227 / 478 | 48/40 | `cube-streaming planes=32` |
| `rmsnorm_dx-f16-2048x4096` | 64.67 | 60.64 | **61.86** | **0.956×** | 62.08 | 108 / 525 | 48/38 | `cube-held planes=16` |
| `row_center-f32-2048x4096-off` | 81.22 | 86.46 | **81.06** | **0.998×** | 80.67 | 118 / 361 | 32/30 | `cube-held planes=16` |
| `l2_norm-f32-512x8192` | 39.20 | 47.58 | **38.98** | **0.994×** | 41.03 | 117 / 338 | 50/26 | `cube-held planes=16` |
| `gated_rms-bf16-512x8192` | 30.30 | 30.72 | **29.44** | **0.971×** | 31.88 | 119 / 386 | 48/24 | `cube-held planes=16` |
| `multi_output-f32-1024x2048` | 31.01 | 33.66 | **30.59** | **0.987×** | 30.85 | 131 / 440 | 34/34 | `cube-held planes=8` |
| `mixed_dtype-bf16-256x8192` | 16.38 | 29.09 | **14.66** | **0.895×** | 16.49 | 121 / 366 | 58/30 | `cube-held planes=16` |

### 3.3 Cold first-call cost (isolated fresh subprocess, empty cache, ms)

Because CubeK's zero-tuning `select_by_rule` admits `len(plans) == 1` (`tuning_bypass`), cold
first-call latency matches Inductor+Triton within `0.95×–1.18×` and beats legacy native first-use
autotuning by **`1.4×–3.9×`**:

| Case | GPU | Triton (ms) | `native_only` (ms) | `cubek_rule` (ms) | CubeK / Triton | CubeK speedup vs native |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rmsnorm_fwd-f32-2048x4096` | 3080 | 1659 | 2507 | **1793** | **1.08×** | 1.40× |
| `rmsnorm_fwd-bf16-2048x4096` | 3080 | 1501 | 5277 | **1776** | **1.18×** | 2.97× |
| `rmsnorm_dx-bf16-2048x4096` | 3080 | 1434 | 6114 | **1591** | **1.11×** | 3.84× |
| `row_center-f32-2048x4096-off` | 3080 | 1240 | 2081 | **1349** | **1.09×** | 1.54× |
| `rmsnorm_fwd-f32-2048x4096` | 3090 | 1500 | 2151 | **1547** | **1.03×** | 1.39× |
| `rmsnorm_fwd-bf16-2048x4096` | 3090 | 1522 | 5008 | **1604** | **1.05×** | 3.12× |
| `rmsnorm_dx-bf16-2048x4096` | 3090 | 1576 | 5856 | **1502** | **0.95×** | 3.90× |
| `row_center-f32-2048x4096-off` | 3090 | 1289 | 1989 | **1451** | **1.13×** | 1.37× |

### 3.4 Remaining tracked gaps

- **Hybrid per-value retention on long multi-input streaming rows (`bead pytortch-backend-experiments-zah.13`):**
  `rmsnorm_dx-f32-256x16384` ran at `1.124×` Triton on RTX 3080 (`97.2` vs `86.5 µs`; further
  improved to `94.3 µs` / `1.074×` Triton after fixing `tag_load_hints` to tag `nc.L1::evict_first`
  before `bind_reduction`) and `1.216×` on RTX 3090 (`86.1` vs `70.8 µs`), beating legacy native by
  `14–21%` with `41` registers and `0` spills. Triton holds outer-broadcast `w[r]` in registers
  across its 2-pass streaming loop, whereas our transitional `RetentionPlan` is all-`HeldRow` or
  all-`Streaming`. Moving hybrid per-value retention policy into `sources/cubek` is tracked on
  `zah.13`.
- **Warm per-launch host dispatch (`bead pytortch-backend-experiments-17v`):** Warm host overhead
  (`~340–470 µs` vs Triton `~105–140 µs`) is shared across all `AutotunedKernel` bridged paths and
  remains tracked on `17v`.

---

## 4. Verification: Compute Sanitizer, matched scoreboard, and corpus manifest (Task 4.3)

- **Compute Sanitizer `memcheck`:** **0 errors** across 26 live composed bridge launches covering
  vectorized `HeldRow` (`f32`/`bf16`), prime uneven extents (`773`), `Streaming` (`16384`
  `f32`/`bf16`), `+4`-byte misaligned contiguous slices (`data_ptr % 16 == 4`), multi-output
  kernels, and the single-kernel dynamic `AutotunedKernel` `HeldRow ↔ Streaming` + noncontiguous
  native-fallback sequence.
- **Matched RTX 3090 training scoreboard (`--on-reject record`):**
  - `anima`: `status=ok`, `GIL=off`, 1 unique graph, 0 graph breaks, 7 unchanged rejection reasons,
    `output_rel_l2_max = 0.0`, `nonfinite_grads = 0`.
  - `sdxl`: `status=ok`, `GIL=off`, 18 unique graphs, 0 graph breaks, `output_rel_l2_max = 0.0`,
    `nonfinite_grads = 0`.
  - `optimizer`: `status=ok`, `GIL=off`, 5 regions (3 CubeCL, 2 rejected on `effects`), identical
    `3.10e-06` `output_rel_l2_max`, 107 CubeCL kernel calls (`4.52 ms` total), `71.97 ms` median
    steady GPU step.
- **Structural corpus manifest review (`manifest_check check --jobs 6`, 336 cases):** **0 errors,
  0 unexpected diffs, 247/336 cases untouched.** Every one of the 89 diffs fell into three
  verified categories:
  1. `51` `first_use` non-composed reduction cases (`column_sum` 9, `mean_epilogue` 6, `row_sum` 30,
     `transpose_sum` 6): `rejected`/`selections` metadata only (`COMPOSED_REDUCE` rejected with
     `no reduction-scope stores`); chosen plans and compiled artifacts 100% unchanged.
  2. `19` `first_use` composed reduction cases (`rms_backward` 9, `rms_inference` 9,
     `training-float32-5x9` 1): cleanly promoted from legacy native plans to
     `cubek_composed_reduce` (`cubek_rule`).
  3. `19` `baseline` multi-pass reduction cases (`rms_backward` 9, `rms_inference` 9,
     `training-float32-5x9` 1): `kernel.cu`/`kernel.ptx` only on `shared_tree_reduction_baseline`
     due to `\n#pragma unroll 1\n` on multi-pass `RangeLoopOp`s in
     `sources/cubecl/crates/cubecl-cpp/src/shared/branch.rs`.
  Manifest re-recorded cleanly after diff inspection.
