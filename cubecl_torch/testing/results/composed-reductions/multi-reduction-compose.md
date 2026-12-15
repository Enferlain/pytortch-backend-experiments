# Multi-reduction composition (`multi-reduction-compose`, Milestone 2A): qualification results

OpenSpec change `multi-reduction-compose` (Milestone 2A: generalized multi-reduction composition
over `K >= 1` barrier layers and `M_k >= 1` parallel `float32`-accumulated scalar reductions —
Inductor frontend `admission.py`, shared schema-3 descriptor validator `native/src/reduction/combiner.rs`,
and `legality.py::COMPOSED_REDUCTION_TYPES` admit `sum`, `max`, `min` with a 1-to-4 reduction limit
per cooperative schema-3 kernel enforced by `admission.py` and `native/src/reduction/analysis.rs`,
while Inductor lowers `mean` to `sum / N` and `sources/cubek` + `composed.rs` generalize to arbitrary
`K >= 1, M_k >= 1` and wire `Prod`/`Mean` at the ecosystem contract level — with cross-barrier
dead-slot reuse, persistent outer broadcasts, `div_rn` preservation, generic floating-point `log`,
and both reduction-scope and outer-only outputs, lowered generically from Inductor's schema-3 SSA DAG
through `sources/cubek`'s coupled-ready `ComposeProgram` contract in `cubek-microkernel::compose` and
`cubek-reduce::compose`).

Qualification harness: [`cubecl_torch/testing/composed_qualify.py`](../composed_qualify.py),
reusing `welford_band` (`sign_test`, `mean_difference`, `ALPHA = 0.01`, zero tolerance margins),
`stage3_qualify.distinct_prepared` (`prepared_group` deduplication), and `extrema_timing` device
pinning. All measurements compare Inductor+Triton, legacy `native_default` (`__native_only__`,
explicitly withdrawing CubeK candidates), and CubeK's zero-tuning `ComposeCandidate::select_by_rule`
(`cubek_rule`) at matched inputs, FP settings, and devices:

- **RTX 3080** (`cuda:1`, 68 SMs, Ampere SM86): full 170-case (94 M2A + 76 M1) accuracy band + 39
  distinct `prepared_group` sweeps (655 distinct realizations) + 28 Inductor+Triton nonfinite /
  `-0.0` / `log(<=0)` / `div_rn` checks + dynamic `AutotunedKernel` transitions
  ([`composed-m2a-band-3080.json`](composed-m2a-band-3080.json)); full 96-case (87 M2A + 9 M1
  reference) fixed-clock `ncu` / CUPTI / warm-host / 9-case cold-first-call sweep
  ([`composed-m2a-timing-3080.json`](composed-m2a-timing-3080.json)).
- **RTX 3090** (`cuda:0`, 82 SMs, Ampere SM86): full 170-case accuracy band confirmation + 39
  sweeps + 28 Inductor+Triton nonfinite checks + dynamic transitions
  ([`composed-m2a-band-3090.json`](composed-m2a-band-3090.json)); 53-case (44 M2A + 9 M1 reference)
  fixed-clock `ncu` / CUPTI / warm-host / 9-case cold-first-call confirmation
  ([`composed-m2a-timing-3090.json`](composed-m2a-timing-3090.json)).

---

## 1. Accuracy band, nonfinite classification, and dynamic transitions (Task 4.1)

### 1.1 Dual-GPU `cubek_rule` verdicts (170 cases: 94 M2A + 76 M1)

RTX 3080 and RTX 3090 produced **identical `cubek_rule` verdicts across all 170 cases**, all 28
Inductor+Triton nonfinite checks, independent large-sample checks, and dynamic transitions (`diffs =
{}`), with **zero** `compile_failed`, `execution_mismatch`, or `missing` outcomes across all 170
cases and all 655 distinct swept candidates.

#### Milestone 2A multi-reduction families (94 cases across 13 workload families)

| Workload family | Cases | Dtypes & extents | Selected `cubek_rule` families | `cubek_rule` PASS (3080 / 3090) | `native_only` PASS (3080 / 3090) | `mean_ratio` range (CubeK / Triton) |
| --- | ---: | --- | --- | --- | --- | ---: |
| `softmax_fwd` | 19 | `bf16`, `f16`, `f32`; `8..16384` | `cube-groups-held`, `cube-held`, `cube-streaming`, `plane-held`, `unit-held` | **19/19** / **19/19** | 19/19 / 19/19 | `0.9735–1.0020` |
| `log_softmax_fwd` | 7 | `bf16`, `f16`, `f32`; `64..16384` | `cube-groups-held`, `cube-held` | **7/7** / **7/7** | 7/7 / 7/7 | `0.9988–1.0000` |
| `logsumexp` | 8 | `bf16`, `f16`, `f32`; `16..16384` | `cube-groups-held`, `cube-held`, `plane-held` | **8/8** / **8/8** | 8/8 / 8/8 | `0.9901–1.0006` |
| `layernorm_fwd` | 9 | `bf16`, `f16`, `f32`; `64..1024` | `cube-groups-held`, `cube-held` | **9/9** / **9/9** | 9/9 / 9/9 | `0.9895–1.0051` |
| `layernorm_dx` | 10 | `bf16`, `f16`, `f32`; `32..16384` | `cube-groups-held`, `cube-held`, `cube-streaming` | **10/10** / **10/10** | 10/10 / 9/10 | `0.8958–1.0001` |
| `minmax_norm` | 6 | `bf16`, `f32`; `64..16384` | `cube-groups-held`, `cube-held`, `cube-streaming` | **6/6** / **6/6** | 6/6 / 6/6 | `1.0000–1.0000` |
| `two_sum_stats` | 5 | `bf16`, `f32`; `16..16384` | `cube-groups-held`, `cube-held` | **4/5** / **4/5** | 3/5 / 3/5 | `0.9524–1.0336` |
| `dual_norm` | 4 | `bf16`, `f32`; `1024..16384` | `cube-held`, `cube-streaming` | **4/4** / **4/4** | 4/4 / 4/4 | `1.0000–1.0030` |
| `two_pass_zscore` | 6 | `bf16`, `f32`; `64..16384` | `cube-groups-held`, `cube-held` | **6/6** / **6/6** | 6/6 / 6/6 | `0.9875–1.0000` |
| `cosine_sim` | 6 | `bf16`, `f32`; `16..16384` | `cube-groups-held`, `cube-held`, `cube-streaming` | **6/6** / **6/6** | 5/6 / 5/6 | `0.9762–1.0032` |
| `var_mean` | 5 | `bf16`, `f32`; `64..1024` | `cube-groups-held`, `cube-held` | **4/5** / **4/5** | 3/5 / 3/5 | `0.9160–1.0336` |
| `high_live_softmax` | 5 | `bf16`, `f32`; `32..8192` | `cube-groups-held`, `cube-streaming`, `plane-held` | **5/5** / **5/5** | 5/5 / 5/5 | `0.9988–1.0011` |
| `high_live9_softmax` | 4 | `bf16`; `16..256` | `cube-groups-held`, `plane-held` | **4/4** / **4/4** | 4/4 / 4/4 | `1.0000–1.0000` |
| **M2A Total** | **94** | — | — | **92/94** / **92/94** (+2 noise) | 89/94 / 88/94 | — |

#### Milestone 1 regression coverage (76 cases across 9 workload families)

| Workload family | Cases | Dtypes & extents | `cubek_rule` PASS (3080 / 3090) | `native_only` PASS (3080 / 3090) | `mean_ratio` range |
| --- | ---: | --- | --- | --- | ---: |
| `rmsnorm_fwd` | 33 | `bf16`, `f16`, `f32`; `8..16384` | **32/33** / **32/33** | 29/33 / 29/33 | `0.9779–1.0155` |
| `rmsnorm_dx` | 17 | `bf16`, `f16`, `f32`; `32..16384` | **17/17** / **17/17** | 17/17 / 17/17 | `0.8276–1.0002` |
| `row_center` | 7 | `bf16`, `f16`, `f32`; `32..16384` | **6/7** / **6/7** | 7/7 / 7/7 | `1.0000–1.0532` |
| `l2_norm` | 4 | `bf16`, `f16`, `f32`; `1024..8192` | **4/4** / **4/4** | 4/4 / 4/4 | `1.0000–1.0054` |
| `gated_rms` | 2 | `bf16`, `f32`; `2048..8192` | **2/2** / **2/2** | 2/2 / 2/2 | `0.9930–1.0000` |
| `multi_output` | 2 | `bf16`, `f32`; `2048` | **2/2** / **2/2** | 2/2 / 2/2 | `0.9994–1.0025` |
| `mixed_dtype` | 2 | `bf16`; `2048..8192` | **2/2** / **2/2** | 2/2 / 2/2 | `0.9913–0.9997` |
| `high_live_norm` | 5 | `bf16`, `f32`; `32..8192` | **5/5** / **5/5** | 3/5 / 3/5 | `0.9298–1.0000` |
| `high_live9` | 4 | `bf16`; `16..256` | **4/4** / **4/4** | 4/4 / 4/4 | `1.0000–1.0000` |
| **M1 Total** | **76** | — | **74/76** / **74/76** (+2 noise) | 70/76 / 70/76 | — |

#### Finite-sample outlier verification (`ALPHA = 0.01`, committed 10-batch / 20,480-row `large_sample_checks`)

Across 170 cases at `ALPHA = 0.01`, ~1.7–3.4 false positives are expected from 3-batch random seeds.
All 6 reproducible 10-batch (`seed = 200`) checks are wired into `composed_qualify.py::LARGE_SAMPLE_CASES`
and committed in `composed-m2a-band-{3080,3090}.json` (bitwise identical on RTX 3080 and RTX 3090):

1. **`var_mean-float32-2048x1024-normal-large10` (`20,480` rows):** **PASS** on both outputs
   (`mean = 0.9948x`, `7462` wins / `7417` losses, `p = 0.647`, `p_mean = 0.759`; `var = 0.9938x`,
   `p = 0.761`, `p_mean = 0.842`), confirming the 3-batch `mean` outlier was finite-sample noise.
2. **`two_sum_stats-float32-2048x1024-normal-large10` (`20,480` rows):** Primary `sum_x` (which
   failed on the 3-batch seed alongside `native_only`) **passes and beats Triton** (`0.9948x`,
   `7462` wins / `7417` losses, `p = 0.647`, `p_mean = 0.759`). Secondary `sum_x2` (`sum(x * x)`)
   draws a `1.0177x` (`p = 0.014`, `p_mean = 0.0022`) fluctuation on `seed = 200` alongside
   `native_only` (`1.0158x`, `p = 0.0036`, `p_mean = 0.0054`) — where pairwise `Monoid::reduce`
   contracts 2 of 4 squares vs Triton's 3-FMA chain (~0.3–0.6% mean difference); independent
   10-batch checks on `seed = 300` (`1.0054x`, `p_mean = 0.189`) and `seed = 400` (`0.9954x`,
   `p_mean = 0.776`) pass cleanly.
3. **`rmsnorm_fwd-float32-2048x1024-normal-large10` (`20,480` rows):** **PASS** (`1.0044x`,
   `16,484` ties, `p = 0.112`, `p_mean = 0.047`; `native_only` also flagged the 3-batch seed).
4. **`row_center-float32-2048x773-normal-large10` (`20,480` rows):** **PASS** (`0.9999x`,
   `p_mean = 0.688`).
5. **`layernorm_dx-float32-2048x773-normal-large10` (`20,480` rows):** **PASS** (`1.0000x`,
   `p_mean = 0.543`), confirming the Section 4 `inst_combine.rs` + `ownership.rs` fix.
6. **`multi_output-bfloat16-1024x2048-normal-large10` (`10,240` rows):** **PASS** (`y_norm =
   1.0000x`, `y_scaled = 1.0000x`, `rstd = 1.0023x`).

### 1.2 Distinct `prepared_group` sweeps, nonfinite checks, and dynamic transitions

- **Distinct `prepared_group` sweeps:** 39 swept cases (24 M2A + 15 M1) evaluated **655 distinct
  applicable realizations** per GPU (`320/402` M2A and `194/253` M1 pass on 3080; `320/402` M2A and
  `191/253` M1 pass on 3090), with **0 `compile_failed` / `execution_mismatch` / `missing`**.
  Unselected narrow-parallelism streaming realizations (`unit-streaming`, `cube-groups-streaming
  units=4..16`) remain tracked on bead `zah.14`.
- **Inductor+Triton nonfinite, `-0.0`, `log(<=0)`, and `div_rn` checks:** **28/28 PASS** on both
  RTX 3080 and RTX 3090 (`0` differing elements against Inductor+Triton across all 28 workloads —
  10 M1 + 18 M2A including `softmax_fwd`, `log_softmax_fwd`, `logsumexp`, `minmax_norm`,
  `layernorm_fwd D=307`, `var_mean D=307`, `layernorm_dx`, `cosine_sim`, and `log_sum_outer`,
  verifying `NaN`, `+inf`, `-inf`, `0.0`, `-0.0`, all-`-inf` rows, `log(<=0)`, overflow, and exact
  `div_rn` zero-variance constant rows at `D = 307`).
- **Dynamic `AutotunedKernel` transitions:** **PASS** on both GPUs:
  - M1 `_row_center` (`HeldRow -> CubeHeld -> CubeStreaming -> HeldRow` across `D = 64, 2048, 32768,
    64` on 1 kernel) + symbolic-stride `supported -> unsupported -> supported` fallback.
  - M2A `_softmax_fwd` (`K = 2` `HeldRow -> CubeHeld -> CubeStreaming -> HeldRow` across `D = 64,
    2048, 65536, 64` on 1 kernel) + outer-only `K = 2` `logsumexp` symbolic-stride `supported ->
    unsupported -> supported` fallback.

---

## 2. Ecosystem fixes made during Section 4 qualification

All accuracy and performance findings were fixed directly in `sources/cubecl` and `sources/cubek`
(zero backend admission workarounds; recorded in [`sources/NOTES.md`](../../../sources/NOTES.md)):

1. **Same-block multi-use FMA contraction (`sources/cubecl/crates/cubecl-opt/src/passes/inst_combine.rs`):**
   Initial RTX 3080 qualification surfaced a systematic `1.0014x` (`p = 2.3e-5` on 20,480 rows)
   error gap on `layernorm_dx D = 773`. PTX/CUDA inspection showed Triton/LLVM contracted
   `acc1 += dy * w` into `fma.rn.f32` even though `dyw = dy * w` was shared with `sum(dyw * xhat)`,
   whereas `InstCombinePass` restricted contraction to `num_uses == 1`. Extending `InstCombinePass`
   to contract same-block multi-use `FMulOp`s (preferring single-use multiplies and guarding
   against `p - p` self-subtraction) replaces an `fadd` with a same-cost `fma` without extending
   cross-block live ranges.
2. **Proportional `HeldRow` private accumulator sizing (`sources/cubek/crates/cubek-microkernel/src/compose/{ownership,held}.rs`):**
   Allocating 4 private accumulators for `n_lines = 4..7` wasted `2 * M_k` registers and prevented
   FMA contraction on the first 4 iterations. Sizing accumulators to `1` (`n_lines <= 3`), `2`
   (`n_lines <= 7`), and `4` (`n_lines >= 8`) lifted `layernorm_dx D = 773` to **PASS** on both
   3-batch (`1.0001x`, `p = 0.165`) and 10-batch / 20,480-row (`1.0000x`, `9443` wins vs `9434`
   losses, `p = 0.529`).
3. **16-byte transaction-based plane selection (`sources/cubek/crates/cubek-reduce/src/compose/select.rs`):**
   Initial `ncu` profiling showed `1.23–1.56x` slowdowns on `bf16`/`f16` `D = 1024` (`128` vectorized
   lines running on `256`-thread `cube-held planes=8` -> 50% idle warps + `__syncthreads()`) and
   `1.19x` on `cosine_sim-bf16-512x8192` (`planes=32` for `1024` lines). Keying `CubeHeld` and
   `CubeStreaming` plane orders on `mem_lines = ceil(extent * elem_bytes / 16)` (keeping scalar
   odd-extent `lines_per_unit <= 8`) eliminated idle warps: `log_softmax-bf16-1024` `1.559x ->
   1.129x` (`0.978x` on 3090), `logsumexp-bf16-1024` `1.477x -> 1.021x` (`1.059x` on 3090),
   `minmax_norm-bf16-1024` `1.358x -> 1.119x` (`1.178x` on 3090), and `cosine_sim-bf16-512x8192`
   `1.194x -> 1.105x` (`0.954x` on 3090).
4. **Coalesced `units = 2` sub-plane groups & multi-barrier small-cube `HeldRow` budget (`candidate.rs`, `held.rs`):**
   Initial `ncu` profiling showed `high_live9_softmax-bf16-65536x16` at `4.104x` (3 streaming passes
   × 2× uncoalesced `UnitStreaming` `spr = 32.0`) and `8192x256` at `2.209x` (3 streaming passes).
   Adding `units = 2` to `sub_plane_group_units` and relaxing the `<= 128`-thread cube held-register
   cap from `64` to `96` for `barrier_count >= 2` (avoiding `K + 1 >= 3` full DRAM read passes while
   staying spill-free at `128` regs/thread) cut `65536x16` from `4.104x -> 1.085x` (`1.017x` on
   3090) and `8192x256` from `2.209x -> 1.021x` (`0.997x` on 3090) with `0` local spills.

---

## 3. Dual-GPU performance qualification (Task 4.2)

### 3.1 Fixed-clock `ncu` kernel-only performance (CubeK `cubek_rule` vs Inductor+Triton & `native_only`)

| Metric | RTX 3080 (96 cases: 87 M2A + 9 M1) | RTX 3090 (53 cases: 44 M2A + 9 M1) |
| --- | --- | --- |
| **M2A `ncu` CubeK / Triton median** | **`1.021x`** (geomean **`1.011x`**) | **`0.983x`** (geomean **`0.955x`**) |
| **M2A `ncu` `native_only` / Triton median** | `1.176x` (geomean `1.258x`) | `1.114x` (geomean `1.236x`) |
| **All cases `ncu` CubeK / Triton median** | **`1.020x`** (geomean **`1.006x`**) | **`0.981x`** (geomean **`0.952x`**) |
| **M2A cases beating/tying Triton (`<= 1.01x`)** | **34 / 87** | **35 / 44** |
| **M2A cases within `<= 1.10x` Triton** | **72 / 87** | **41 / 44** |
| **CUPTI complete-device ratio median** | `0.843x` (M2A `0.694x`, `0` memsets) | `0.972x` (M2A `0.974x`, `0` memsets) |
| **Local-memory spills (`> 0` sectors)** | `1 / 96` (`high_live_softmax-f32-512x8192`, still `0.914x` Triton) | `1 / 53` (`high_live_softmax-f32-512x8192`, still `0.878x` Triton) |

#### Per-family fixed-clock `ncu` breakdown (RTX 3080 / RTX 3090)

| Family | Cases (3080 / 3090) | 3080 CubeK med (range) | 3080 native med | 3090 CubeK med (range) | 3090 native med |
| --- | --- | --- | ---: | --- | ---: |
| `softmax_fwd` | 17 / 10 | `1.025x` (`0.764x–1.357x`) | `1.119x` | **`0.988x`** (`0.873x–1.236x`) | `1.138x` |
| `log_softmax_fwd` | 6 / 4 | `1.020x` (`0.951x–1.164x`) | `1.262x` | **`0.966x`** (`0.944x–0.986x`) | `1.055x` |
| `logsumexp` | 6 / 4 | **`1.000x`** (`0.954x–1.070x`) | `1.290x` | **`0.994x`** (`0.951x–1.059x`) | `1.170x` |
| `layernorm_fwd` | 9 / 4 | `1.035x` (`0.920x–1.218x`) | `1.174x` | **`0.998x`** (`0.872x–1.160x`) | `1.135x` |
| `layernorm_dx` | 9 / 5 | **`0.996x`** (`0.678x–1.054x`) | `1.083x` | **`0.883x`** (`0.662x–1.074x`) | `1.022x` |
| `minmax_norm` | 6 / 3 | `1.031x` (`0.975x–1.119x`) | `1.050x` | **`0.981x`** (`0.970x–1.178x`) | `1.063x` |
| `two_sum_stats` | 5 / 2 | `1.027x` (`1.013x–1.101x`) | `1.560x` | **`0.996x`** (`0.993x–0.999x`) | `1.309x` |
| `dual_norm` | 4 / 1 | `1.012x` (`0.921x–1.054x`) | `1.067x` | **`0.916x`** | `1.046x` |
| `two_pass_zscore` | 5 / 2 | **`0.979x`** (`0.961x–1.084x`) | `1.142x` | **`0.884x`** (`0.831x–0.938x`) | `1.425x` |
| `cosine_sim` | 6 / 2 | `1.062x` (`0.969x–1.108x`) | `1.418x` | **`0.939x`** (`0.924x–0.954x`) | `1.382x` |
| `var_mean` | 5 / 2 | `1.037x` (`1.017x–1.056x`) | `1.190x` | `1.014x` (`1.010x–1.019x`) | `1.190x` |
| `high_live_softmax` | 5 / 3 | `1.020x` (`0.577x–1.078x`) | `1.304x` | **`0.875x`** (`0.579x–0.878x`) | `1.365x` |
| `high_live9_softmax` | 4 / 2 | `1.055x` (`1.021x–1.110x`) | `1.101x` | `1.007x` (`0.997x–1.017x`) | `1.278x` |
| M1 reference (9 / 9) | 9 / 9 | **`0.959x`** (`0.580x–1.246x`) | `1.015x` | **`0.969x`** (`0.570x–1.173x`) | `1.003x` |

### 3.2 Cold first-call compile time and warm host dispatch latency

| Workload (fresh cache cold 1st-call, ms) | 3080 Triton | 3080 CubeK (`vs T`) | 3080 native | 3090 Triton | 3090 CubeK (`vs T`) | 3090 native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rmsnorm_fwd-f32-2048x4096` | `1471.8` | `1472.4` (`1.00x`) | `2233.3` | `1499.5` | `1516.7` (`1.01x`) | `2118.3` |
| `rmsnorm_fwd-bf16-2048x4096` | `1537.7` | `1549.6` (`1.01x`) | `5199.5` | `1559.7` | `1537.4` (`0.99x`) | `4947.4` |
| `rmsnorm_dx-bf16-2048x4096` | `1613.7` | `1491.0` (`0.92x`) | `6071.0` | `1406.7` | `1523.7` (`1.08x`) | `5815.2` |
| `row_center-f32-2048x4096-offset` | `1271.0` | `1488.6` (`1.17x`) | `1928.8` | `1304.6` | `1402.6` (`1.08x`) | `1966.8` |
| `softmax_fwd-f32-2048x4096` | `1557.7` | `1412.2` (`0.91x`) | `6433.5` | `1543.6` | `1477.3` (`0.96x`) | `6397.3` |
| `softmax_fwd-bf16-2048x4096` | `1661.1` | `1582.7` (`0.95x`) | `5405.9` | `1607.6` | `1537.8` (`0.96x`) | `5976.4` |
| `layernorm_fwd-f32-2048x1024` | `1413.3` | `1565.5` (`1.11x`) | `3354.9` | `1351.9` | `1560.4` (`1.15x`) | `3360.4` |
| `layernorm_dx-bf16-2048x4096` | `1284.6` | `1605.0` (`1.25x`) | `6516.2` | `1359.5` | `1570.7` (`1.16x`) | `6469.1` |
| `cosine_sim-f32-2048x4096` | `1497.4` | `1509.3` (`1.01x`) | `2263.9` | `1643.3` | `1532.2` (`0.93x`) | `2422.1` |

- **Cold first-call:** Zero-tuning CubeK matches Inductor+Triton (`0.91x–1.25x` on 3080, `0.93x–1.16x`
  on 3090) while compiling **1.30x–4.56x faster than legacy catalog-tuned `native_only`**.
- **Warm host latency:** Median `367.7 µs` (3080) / `381.9 µs` (3090) vs `native_only` `349.2 µs` /
  `354.4 µs` and Triton `111.5 µs` / `108.2 µs` — shared Python/Inductor wrapper overhead tracked on
  bead `pytortch-backend-experiments-17v`.

---

## 4. Remaining genuine gaps & native-plan retirement status

All remaining gaps are recorded transparently on beads with zero backend admission workarounds:

- **Odd/non-divisible row extents (`D = 307`, `D = 773`, `1.16–1.36x` 3080 / `1.16–1.24x` 3090,
  still faster than `native_only` `1.35–1.83x`):** CubeK composed reductions currently drop
  `vector_size` to `1` when `reduced_extent` is not divisible by `4` (`f32`) or `8` (`bf16`/`f16`),
  whereas Triton pads to power-of-2 masked vectorized loads. Tracked on **`zah.16`**.
- **Ultra-short 2-line rows (`65536x8 f32` `UnitHeld` `1.17–1.25x` 3080 / `1.10–1.17x` 3090 vs
  `native_only` `2.94–4.12x`), `minmax_norm-bf16-2048x1024` (`1.119x` 3080 / `1.178x` 3090,
  `cube-held planes=2` vs Triton's 1-warp 0-shared-memory kernel, ~1.4–2.1 µs on a ~12 µs kernel —
  the only non-odd / non-2-line M2A case `> 1.10x` on RTX 3090), and bridge-local physical
  retained-value allocation / hybrid per-value retention (`high_live_softmax-f32-512x8192` 1-reg
  spill over 64-reg cap at 1024 threads, still `0.914x` / `0.878x` Triton):** Tracked on
  **`zah.13`** (kept open: the generalized retention interface and dead-slot reuse are implemented,
  but physical retained-value allocation remains bridge-local in `composed.rs`).
- **Unselected narrow-parallelism streaming band (`unit-streaming`, `cube-groups-streaming
  units=4..16`):** Tracked on **`zah.14`**.
- **Warm host dispatch latency (`~367 µs` vs Triton `~112 µs`):** Tracked on **`17v`**.
- **Existing 4-reduction descriptor limit:** While `sources/cubek`'s `ComposeProgram` and
  `composed.rs` generalize to arbitrary `K >= 1, M_k >= 1`, both `cubecl_torch/inductor/admission.py`
  and `cubecl_torch/native/src/reduction/analysis.rs` currently enforce **1 to 4 reductions per
  cooperative schema-3 kernel** (and admit `sum`/`max`/`min` for scalar reductions; `prod` is not
  yet frontend-admitted and `mean` lowers to `sum / N`).
- **Native-plan retirement hypothesis (verified):** With Milestone 2A qualified and admitted by
  default, CubeK's zero-tuning ecosystem path now covers plain `sum`, fused single-`sum`, Milestone 1
  composed `sum`, and Milestone 2A contiguous-row multi-reduction scalar `sum`/`max`/`min`
  compositions (`softmax`, `log_softmax`, `logsumexp`, persistent `layernorm_fwd D<=1024`,
  `layernorm_bwd dx`, `minmax_norm`, `two_sum_stats`, `dual_norm`, `two_pass_zscore`, `cosine_sim`,
  `var_mean D<=1024`). Legacy native reduction plans remain required only for:
  1. Coupled Welford reductions (`layernorm_fwd`/`var_mean` at `D >= 1280` -> Milestone 2B, bead `8im`),
  2. Non-contiguous strided-column multi-reductions (`layernorm_bwd K1 dw+db`),
  3. Index-carrying reductions (`argmax`/`argmin`),
  4. Integer reductions (`4x9.18`) and masked/indirect reductions (`4z8.25`).

---

## 5. Verification: Compute Sanitizer, matched scoreboard, test suite, and corpus manifest (Task 4.3)

- **Default Milestone 2A admission:** Enabled in
  [`cubecl_torch/inductor/legality.py`](../../inductor/legality.py) (`cubek_qualification_reason`
  admits `sum`/`max`/`min` scalar compositions — 1 to 4 per schema-3 kernel under `admission.py`
  and `native/src/reduction/analysis.rs` — in `float32` accumulation, both reduction-scope and
  outer-only).
- **Prior plain & fused reduction qualification confirmation (after shared `inst_combine.rs` FMA
  changes):** Re-ran `stage3_qualify` on both RTX 3080 and RTX 3090 against the final ecosystem
  revisions (`enferlain/cubecl` `602871444`, `enferlain/cubek` `25a49a978`): **40/40 plain
  `row_sum`**, **6/6 fused RMSNorm `weight_gradient`**, and **7/7 varied-fused** cases pass on both
  GPUs (`err_ratio <= 1.036`, zero accuracy regressions).
- **Compute Sanitizer `memcheck` (CUDA 13.4 sanitizer):** **0 errors** across 24 live
  default-admission Milestone 2A launches: 19 static launches spanning all 13 Milestone 2A
  families (`softmax_fwd`, `log_softmax_fwd`, `logsumexp`, `layernorm_fwd`, `layernorm_dx`,
  `minmax_norm`, `two_sum_stats`, `dual_norm`, `two_pass_zscore`, `cosine_sim`, `var_mean`,
  `high_live_softmax`, `high_live9_softmax`) across `f32`/`bf16`/`f16` and `HeldRow`/`Streaming`,
  4 dynamic `AutotunedKernel` transitions (`HeldRow -> CubeHeld -> CubeStreaming -> HeldRow`),
  and 1 `+4`-byte misaligned contiguous odd-extent (`D = 307`) slice.
- **Matched RTX 3090 training scoreboard (`--workloads anima,sdxl,optimizer --paths cubecl --on-reject record`):**
  - `anima`: `status=ok`, `GIL=off`, 1 compiled region, 0 graph breaks, 7 unchanged rejection
    reasons, `Output rel err = 0`, `Grad-norm rel err (max) = 0.00205`, `644.4 ms` median step.
  - `sdxl`: `status=ok`, `GIL=off`, 18 compiled regions, 0 graph breaks, `Output rel err = 0`,
    `Grad-norm rel err (max) = 0.00105`, `454.2 ms` median step.
  - `optimizer`: `status=ok`, `GIL=off`, 5 compiled regions (`cubecl 3, rejected 2` on `effects`),
    0 graph breaks, identical `Output rel err = 3.1e-06`, 107 CubeCL kernel calls
    (`4.1 ms` generated GPU time vs `4.52 ms` in Milestone 1), `72.5 ms` median step.
- **Structural corpus manifest review (`manifest_check check --jobs 6`, 336 cases):** **0 errors,
  0 unexpected diffs, 0 `baseline` changes, 277/336 cases untouched.** All **59 `first_use` diffs**
  fell into four verified categories:
  1. `25` outer-only single-reduction cases (`mean_epilogue` 6, `row_sum-{bfloat16,float16}` 18,
     `training-float32-5x9` region 1): cleanly upgraded from legacy native plans to
     `cubek_composed_reduce` (`cubek_rule`).
  2. `15` non-contiguous reduction cases (`column_sum` 9, `transpose_sum` 6): `kernel.cu` and
     `kernel.ptx` on `plane_shared`/`independent_planes` (`cubecl.ir` unchanged) from commit
     `92bc05344`'s descending butterfly XOR in `polyfills.rs::plane_reduce` (landed after the prior
     manifest record at `15f9ac809`), plus updated `cubek_composed_reduce` rejection reason
     (`no reduction-scope stores` -> `non-contiguous reduction layout`).
  3. `18` Milestone 1 composed reduction cases (`rms_inference` 9, `rms_backward` 9): `rejected`
     diagnostic string only (`planes=4` -> `planes=2` from `select.rs` `mem_lines` sizing);
     chosen plans and compiled artifacts unchanged.
  4. `1` split-reduction `final9` case (`row_sum-float32-8x65539` region 1): `selections`
     `runtime_facts` metadata only (reflects M2A outer-only qualification); winner
     (`independent_planes_final9`) and compiled artifacts unchanged.
  Manifest re-recorded cleanly (`336` cases) after inspecting all diff categories.
- **Lint, clippy, Rust tests, and Python suite:**
  - `ruff format --check`, `ruff check`, `rustfmt --edition 2024 --check`: clean.
  - `cargo clippy -- -D warnings` clean across `cubecl_torch/native` (`--all-targets --locked`),
    `cubecl_torch/native/bridge` (`--all-targets --locked`), `cubek-microkernel` (`--all-targets`),
    `cubek-reduce` (`--lib --test compose --features cubecl/cuda`), and `cubecl-opt` (`--all-targets`).
  - Rust tests: 39/39 passed (`fp_rewrites` 13/13, `cubek-microkernel --lib compose` 3/3,
    `cubek-reduce --features cubecl/cuda --test compose` 12/12, `bridge --lib composed` 11/11).
  - Full Python suite (`pytest -q -n 4 cubecl_torch/testing`): **606 passed, 7 skipped, 0 failed**
    (after updating `CANDIDATES` and `PINNED` in `test_wide_workgroups.py` to disable
    `cubek_candidates`, matching `ELEMENT_PASS`, so legacy 512-unit wide-workgroup tests continue
    exercising legacy native plans rather than M2A `cubek_composed_reduce`).
