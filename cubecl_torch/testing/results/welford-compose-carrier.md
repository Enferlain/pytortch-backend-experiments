# Coupled Welford compose carrier (`welford-compose-carrier`, Milestone 2B): qualification results

OpenSpec change `welford-compose-carrier` (Milestone 2B, bead `pytortch-backend-experiments-8im`):
first-class coupled `Welford<E, N>` (`mean`, `m2`, `weight`) carrier in `cubecl-tile`
(`sources/cubecl/crates/cubecl-tile/src/algebra/welford.rs`), generalized across all four
cooperative row-ownership topologies (`Unit`, `CubeGroups` `Shuffles` + portable `Halving`,
`Plane`, `Cube`) in both `HeldRow` and `Streaming` modes under CubeK's existing `ComposeProgram`
and `ComposeCandidate` (`sources/cubek/crates/cubek-microkernel/src/compose/` and
`sources/cubek/crates/cubek-reduce/src/compose/`), lowered generically from Inductor's schema-3
SSA DAG in `cubecl_torch/native/bridge/src/composed.rs` (`welford_reduce`, `welford_combine`,
`reduction_component`), and admitted via `cubecl_torch/inductor/legality.py`.

Qualification harness: [`cubecl_torch/testing/composed_qualify.py`](../composed_qualify.py)
(`--suite m2b`), reusing `welford_band` (`sign_test`, `mean_difference`, `ALPHA = 0.01`, zero
tolerance margins), `stage3_qualify.distinct_prepared` (`prepared_group` deduplication), and
`extrema_timing` device pinning. All measurements compare Inductor+Triton, legacy `native_only`
(`__native_only__`, explicitly withdrawing CubeK candidates), and CubeK's zero-tuning
`ComposeCandidate::select_by_rule` (`cubek_rule`) at matched inputs, FP settings, and devices:

- **RTX 3080** (`cuda:1`, 68 SMs, Ampere SM86): 30-case M2B accuracy band + 9 distinct
  `prepared_group` sweeps (144 distinct realizations) + 5 Inductor+Triton nonfinite / constant /
  singleton checks + 4 standalone Stage-1 `welford_combine` checks + dynamic Welford transitions
  ([`composed-m2b-band-3080.json`](composed-m2b-band-3080.json)); 26-case fixed-clock `ncu` /
  CUPTI / warm-host / 6-case cold-first-call sweep
  ([`composed-m2b-timing-3080.json`](composed-m2b-timing-3080.json)).
- **RTX 3090** (`cuda:0`, 82 SMs, Ampere SM86): full 30-case M2B accuracy band confirmation + 9
  sweeps (144 distinct realizations) + 5 nonfinite checks + 4 standalone Stage-1 checks + dynamic
  transitions ([`composed-m2b-band-3090.json`](composed-m2b-band-3090.json)); 26-case fixed-clock
  `ncu` / CUPTI / warm-host / 6-case cold-first-call confirmation
  ([`composed-m2b-timing-3090.json`](composed-m2b-timing-3090.json)).

---

## 1. Accuracy band, nonfinite classification, standalone split stages, and dynamic transitions (Task 4.1)

### 1.1 Dual-GPU `cubek_rule` verdicts (30 M2B cases across 4 workload families)

Zero `compile_failed`, `execution_mismatch`, or `missing` outcomes occurred across all 30 cases
and all 144 distinct swept candidates on both RTX 3080 and RTX 3090.

| Workload family | Cases | Dtypes & extents | Selected `cubek_rule` families | `cubek_rule` PASS (3080 / 3090) | `native_only` PASS (3080 / 3090) | `mean_ratio` range (3080 / 3090) |
| --- | ---: | --- | --- | --- | --- | --- |
| `native_ln_welford` | 14 | `bf16`, `f16`, `f32`; `1280..16384` (normal & offset) | `cube-held planes={8,16}`, `cube-streaming planes=32` | **14/14** / **12/14** (+2 noise, verified below) | 14/14 / 13/14 | `0.9742–1.0488` / `0.8316–1.0850` |
| `var_mean` | 9 | `bf16`, `f32`; `300x4096`, `2048x8192`, `160x8192`, split `8x300000` & `2x1048579` | `cube-held planes={2,8,16}` | **9/9** / **9/9** | 9/9 / 9/9 | `0.8097–1.2690` / `0.9056–1.2690` |
| `welford_plus_sum` | 3 | `bf16`, `f32`; `300x4096`, `2048x4096` (offset) | `cube-held planes=16` | **3/3** / **3/3** | 3/3 / 2/3 | `0.9833–1.0377` / `1.0000–1.0086` |
| `group_norm_e2e` | 4 | `bf16`, `f32`; `320x4096` (unmasked 2-stage) & `640x1024` (mixed masked native + ecosystem `welford_combine`) | `cube-held planes={2,16}` | **4/4** / **4/4** | 4/4 / 4/4 | `0.9855–1.0000` / `0.9855–1.0000` |
| **M2B Total** | **30** | — | — | **30/30** / **28/30** (+2 noise) | 30/30 / 28/30 | — |

#### Independent 10-batch large-sample verification on RTX 3090 (`seed = 200`, `ALPHA = 0.01`)

On RTX 3090, Triton autotuned to different `R0_BLOCK` configurations than on RTX 3080 for two
3-batch cases (`native_ln_welford-float32-2048x4096-offset` and
`native_ln_welford-float16-256x16384-normal`), producing marginal 3-batch `rstd` fluctuations
(`p_mean = 0.0085` and `0.0039`). Independent 10-batch (`seed = 200`) checks on RTX 3090 confirmed
both pass cleanly under `cubek_rule`:

1. **`native_ln_welford-float32-2048x4096-offset-large10` (`20,480` rows):**
   - **`cubek_rule` (`cube-held planes=16`, pairwise `n_lines == 2`):** **PASS** across all three
     outputs (`y = 0.9997×`, `p = 0.5642`, `p_mean = 0.5346`, `7674` wins / `7655` losses;
     `mean = 0.9996×`, `p = 0.5244`, `p_mean = 0.5423`, `1203` wins / `1201` losses;
     `rstd = 1.0036×`, `p = 0.3994`, `p_mean = 0.2993`).
   - **`native_only`:** **`numerical_failed`** (`rstd = 1.0248×`, `p = 0.0016`, `p_mean = 0.0002`,
     `7370` wins / `7734` losses), demonstrating that CubeK's pairwise `n_lines == 2` Welford
     combine is strictly more accurate than the legacy native path on offset data.
2. **`native_ln_welford-float16-256x16384-normal-large10` (`2,560` rows):**
   - **`cubek_rule` (`cube-streaming planes=32`):** **PASS** across all three outputs (`y = 1.0000×`,
     `p_mean = 0.5146`; `mean = 0.8228×`, `1123` wins / `799` losses, `p_mean = 1.0000`, 18% more
     accurate than Triton; `rstd = 0.9941×`, `p = 0.5000`, `p_mean = 0.6388`).

### 1.2 Distinct `prepared_group` sweeps, nonfinite checks, standalone Stage-1, and dynamic transitions

- **Distinct `prepared_group` sweeps:** 9 swept cases evaluated **144 distinct applicable
  realizations** per GPU (`69/144` pass on 3080, `71/144` pass on 3090; **0** `compile_failed`,
  `execution_mismatch`, or `missing`). Unselected narrow-parallelism streaming realizations remain
  tracked on bead `zah.14`.
- **Inductor+Triton nonfinite & special-value checks:** **5/5 PASS** on both RTX 3080 and RTX 3090
  (`native_ln_welford-float32-16x1280`, `native_ln_welford-bfloat16-16x1280`,
  `native_ln_welford-float32-64x16384`, `var_mean-float32-16x4096`,
  `welford_plus_sum-float32-16x4096`): exact `NaN` propagation into `mean`, `rstd`, and `y` on
  singletons and mixed rows, exact `NaN` `rstd`/`y` on `all ±inf` rows (`Welford::single(x)` uses
  `m2 = x - x`), and exact zero-weight partial identity preserving `-inf` `mean` on masked tail
  lanes where Triton's unguarded `inf * 0` produces `NaN`.
- **Standalone Stage-1 `welford_combine` qualification:** **4/4 PASS** on both RTX 3080 and RTX
  3090 (`group_norm_1x320x64x64_stage1`, `group_norm_1x640x32x32_stage1`,
  `var_mean_8x300000_stage1`, `var_mean_2x1048579_stage1`), qualifying the ecosystem Stage-1
  `welford_combine` independently of the Stage-0 producer (both unmasked ecosystem producers and
  masked native producers) alongside the end-to-end mixed runs above.
- **Dynamic `AutotunedKernel` Welford transitions:** **PASS** on both RTX 3080 and RTX 3090
  (live `HeldRow -> CubeHeld -> CubeStreaming -> HeldRow` transitions across `D = 64, 2048,
  32768, 64` — `cube-held planes=2 -> cube-held planes=16 -> cube-streaming planes=32 -> cube-held
  planes=2` — plus symbolic-stride `supported -> unsupported -> supported` fallback).

---

## 2. Ecosystem fixes made during Section 4 qualification

All accuracy and performance findings were fixed directly in `sources/cubecl` and `sources/cubek`
(zero backend admission workarounds; recorded in [`sources/NOTES.md`](../../../sources/NOTES.md)):

1. **`Welford::single(x)` `m2 = x - x` (`sources/cubecl/crates/cubecl-tile/src/algebra/welford.rs`):**
   Initial nonfinite qualification showed 1-pass `all -inf` (`D = 1280`) producing finite
   `rstd = 316.2` because `Welford::single(-inf)` set `m2 = 0.0` and equal-infinity `delta = 0.0`
   left `m2 == 0.0`. Computing `m2 = x - x` (which `cubecl-ir` explicitly preserves without
   self-subtraction folding) yields exact `0.0` for all finite values and `NaN` for both `NaN` and
   `±inf` in a single instruction, matching PyTorch eager (`torch.var_mean([-inf]) == (nan, -inf)`),
   float64, and Triton `rstd`.
2. **Scalar-weight `WelfordReduce` streaming with single scalar reciprocal (`ownership.rs`, `traits.rs`):**
   Carrying `mean` and `m2` in `Sequence<RuntimeCell<Vector<Acc, N>>>` plus a single scalar
   `RuntimeCell<Acc>` `w_count` saves `N - 1` live registers (keeping `bf16 N = 8` `D = 16384`
   `planes = 32` Streaming spill-free at `45` regs, `0` spills) and replaces `N` vector FP32
   divisions (`delta / w_vec`) with one scalar reciprocal (`inv_w = 1 / next_w`) and `N` single-cycle
   FMAs (`prev_mean + delta * inv_w_vec`).
3. **Single-line immediate fold (`lines_per_unit == 1`, `ownership.rs`, `traits.rs`):**
   Folds each barrier item directly to projected scalars without holding per-item `Vector<Acc, N>` /
   `Welford<Acc, N>` accumulators simultaneously across items, and reflects the zero loop-carried
   state in `held_extra_acc_and_temp_regs`.
4. **Pairwise `lines_per_unit == 2` `Welford::combine` & occupancy-optimal `planes <= 16` selection (`ownership.rs`, `traits.rs`, `select.rs`):**
   Initial `ncu` profiling on RTX 3080 showed `planes = 32` (`block = 1024`) capped Ampere `sm_86`
   occupancy to 1 block/SM (`66.7%`, `warps_active = 52–63%`), causing `1.25–1.98×` slowdowns on
   `D = 4096` and `bf16 D = 8192`, whereas `planes = 16` (`block = 512`) reaches 3 blocks/SM
   (`100%` occupancy). Replacing online `accumulate_value` with pairwise
   `Welford::combine(cur, Welford::single(x))` at `lines_per_unit == 2` eliminates `b - mean`
   offset cancellation (flipping 3090 `2048x4096-offset` to `20,480`-row PASS beating `native_only`)
   and lets `select.rs` choose `planes = 16` (`D = 4096/8192`) and `planes = 8` (`D = 1280`):
   - `native_ln_welford-float32-2048x4096-normal`: `1.081× -> 0.945×` (3080) / `0.981×` (3090)
   - `native_ln_welford-float32-2048x4096-offset`: `1.060× -> 0.949×` (3080) / `0.815×` (3090)
   - `native_ln_welford-bfloat16-512x8192-normal`: `1.259× -> 1.050×` (3080) / `1.013×` (3090)
   - `var_mean-float32-300x4096-normal`: `1.610× -> 1.060×` (3080) / `1.087×` (3090)
   - `var_mean-float32-160x8192-normal`: `1.247× -> 1.082×` (3080) / `1.039×` (3090)
   - `welford_plus_sum-float32-2048x4096-offset`: `1.250× -> 0.993×` (3080) / `1.014×` (3090)

---

## 3. Dual-GPU performance qualification (Task 4.2)

### 3.1 Fixed-clock `ncu` kernel-only performance (CubeK `cubek_rule` vs Inductor+Triton & `native_only`)

| Metric | RTX 3080 (26 M2B cases, dedicated GPU) | RTX 3090 (26 M2B cases, display GPU) |
| --- | --- | --- |
| **All 26 M2B cases `ncu` CubeK / Triton median** | **`1.054×`** (geomean `1.106×`) | **`1.034×`** (geomean `1.141×`*) |
| **Pure ecosystem 22 cases `ncu` CubeK / Triton median** | **`1.046×`** | **`1.027×`** |
| **All 26 M2B cases `ncu` `native_only` / Triton median** | `1.063×` (geomean `1.101×`) | `1.043×` (geomean `1.077×`) |
| **CUPTI complete-device CubeK / Triton median** | **`0.929×`** (geomean **`0.871×`**, `0` memsets) | `1.096×` (geomean `1.028×`, `0` memsets) |
| **Local-memory spills (`> 0` sectors)** | **`0 / 26`** | **`0 / 26`** |

\*On RTX 3090 (`cuda:0`, display GPU), `group_norm_e2e-float32-640x1024-normal` saw a single
display-preemption spike on the non-composed `L2` pointwise epilogue (`95.90 µs` vs `10.11 µs`
under `native_only` for the identical `grid=1280 blk=128 regs=22` kernel; on dedicated RTX 3080
the same case measured `21.34 µs` / `1.266×` `ncu` and `26.98 µs` CUPTI).

#### Per-family fixed-clock `ncu` breakdown (RTX 3080 / RTX 3090)

| Family | Cases | 3080 CubeK med (range) | 3080 native med | 3090 CubeK med (range) | 3090 native med |
| --- | ---: | --- | ---: | --- | ---: |
| `native_ln_welford` | 11 | **`1.040×`** (`0.945×–1.241×`) | `1.004×` | **`1.011×`** (`0.815×–1.194×`) | `1.008×` |
| `var_mean` | 8 | **`1.023×`** (`0.973×–1.250×`) | `1.063×` | **`1.034×`** (`0.963×–1.087×`) | `1.043×` |
| `welford_plus_sum` | 3 | `1.370×` (`0.993×–1.372×`) | `1.359×` | `1.165×` (`1.014×–1.205×`) | `1.206×` |
| `group_norm_e2e` | 4 | `1.277×` (`1.124×–1.629×`) | `1.252×` | `1.507×` (`1.114×–6.215×`*) | `1.253×` |

Per-stage `group_norm_e2e` breakdown on dedicated RTX 3080 confirms our ecosystem Welford stages
match Triton while the residual overhead sits in non-composed stages tracked on existing beads:
- `group_norm_e2e-float32-320x4096`: `L0` ecosystem `welford_reduce` `11.84 µs` vs Triton `10.98 µs`
  (`1.078×`, faster than native `11.94 µs`); `L1` ecosystem `welford_combine` `3.01 µs` vs `2.21 µs`;
  `L2` non-composed pointwise epilogue `15.36 µs` vs `13.70 µs`.
- `group_norm_e2e-bfloat16-320x4096`: `L0` ecosystem `welford_reduce` `7.68 µs` vs Triton `7.33 µs`
  (`1.048×`, faster than native `7.90 µs`; `7.97 µs` vs `7.87 µs` = `1.013×` on 3090); `L1`
  ecosystem `welford_combine` `2.94 µs` vs `2.14 µs`; `L2` non-composed pointwise epilogue
  `11.68 µs` vs `7.84 µs` (`+3.84 µs`, tracked on bead `9hg`).
- `group_norm_e2e-{f32,bf16}-640x1024`: `L0` is the masked native producer (bead `4z8.25`:
  `10.24 µs` vs `8.26 µs` for `f32`, `14.30 µs` vs `8.16 µs` for `bf16`); `L1` ecosystem
  `welford_combine` is `2.94 µs` vs `2.21 µs` (`f32`) and `2.98 µs` vs `2.21 µs` (`bf16`).

### 3.2 Cold first-call compile time and warm host dispatch latency

| Workload (fresh cache cold 1st-call, ms) | 3080 Triton | 3080 CubeK (`vs T`) | 3080 native | 3090 Triton | 3090 CubeK (`vs T`) | 3090 native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_ln_welford-f32-2048x4096` | `1916.6` | **`1638.8`** (`0.86×`) | `1581.6` | `1761.3` | **`1701.6`** (`0.97×`) | `1520.1` |
| `native_ln_welford-bf16-2048x4096` | `1737.3` | **`1659.0`** (`0.95×`) | `1607.7` | `1971.8` | **`1848.8`** (`0.94×`) | `1609.3` |
| `var_mean-f32-2048x8192` | `1357.5` | `1730.4` (`1.27×`) | `1492.2` | `1300.9` | `1659.8` (`1.28×`) | `1453.4` |
| `welford_plus_sum-f32-300x4096` | `1627.2` | `1650.5` (`1.01×`) | `1556.7` | `1608.8` | `1761.5` (`1.09×`) | `1831.6` |
| `group_norm_e2e-f32-320x4096` | `2494.6` | `2685.4` (`1.08×`) | `4330.5` | `2789.1` | `2818.3` (`1.01×`) | `4631.1` |
| `group_norm_e2e-f32-640x1024` | `2452.2` | `3137.9` (`1.28×`) | `4728.5` | `2454.7` | `3230.1` (`1.32×`) | `5028.5` |

- **Cold first-call:** Zero-tuning CubeK matches or beats Inductor+Triton on single-stage LayerNorm
  (`0.86–0.97×` Triton) and compiles **1.51–1.64× faster than legacy catalog-tuned `native_only`**
  on multi-stage `group_norm_e2e`.
- **Warm host latency:** Median `436.6 µs` (3080) / `448.6 µs` (3090) vs `native_only` `430.1 µs` /
  `431.7 µs` and Triton `118.8 µs` / `132.1 µs` — shared Python/Inductor wrapper overhead tracked on
  bead `17v`.

---

## 4. Remaining genuine gaps & native-plan retirement status

All remaining gaps map to existing beads with zero backend admission workarounds:

- **Medium-row multi-row blocks (`native_ln_welford-f32-512x1280`, `1.241×` 3080 / `1.194×` 3090):**
  Triton packs 2 rows/CTA (`grid = 256, block = 512`), whereas CubeK `CubeHeld` assigns 1 row/CTA.
  Tracked on **`4z8.40`**.
- **Low-row-count `300x4096` register-boundary wave quantization (`welford_plus_sum-{f32,bf16}-300x4096`,
  `1.37×` 3080 / `1.16–1.20×` 3090; steady-state `2048x4096` beats/matches Triton at `0.993×` /
  `1.014×`):** `42–47` regs/thread rounds to `48` on Ampere (2 blocks/SM vs Triton's `37` regs ->
  3 blocks/SM), creating a tail wave at `300` rows (shared with `native_only` `1.36–1.37×`).
  Tracked on **`4z8.37`**.
- **Long `bf16` streaming register pressure (`native_ln_welford-bf16-256x16384`, `1.111×` 3080 /
  `1.145×` 3090, `45` regs vs Triton `42` regs on 3080 / `51` regs on 3090, `0` spills):** Tracked
  on **`zah.13`**.
- **Masked Stage-0 split producers (`group_norm_e2e-640x1024`, `var_mean-2x1048579`) and non-composed
  GroupNorm pointwise epilogue (`L2`):** Masked split producers remain on legacy native plans
  (**`4z8.25`**, **`4z8.34`**); `bf16` GroupNorm normalized-output kernel is tracked on **`9hg`**.
- **Unselected narrow-parallelism streaming band (`zah.14`), odd-extent masked vectorization
  (`zah.16`), and warm host dispatch (`17v`):** Existing beads.
- **Native-plan retirement status (verified):** With Milestone 2B qualified and admitted by default,
  CubeK's zero-tuning ecosystem path now covers plain `sum`, fused single-`sum`, Milestone-1 composed
  `sum`, Milestone-2A multi-reduction scalar compositions, and **Milestone-2B unmasked contiguous-row
  coupled Welford compositions (`welford_reduce`, `welford_combine`, mixed `welford_reduce + sum`,
  and split Welford Stage 1)**. Legacy native reduction plans remain required only for:
  1. Masked/indirect reductions (`4z8.25`, including masked split Welford Stage-0 producers),
  2. Non-contiguous strided-column multi-reductions (`layernorm_bwd K1 dw+db`),
  3. Index-carrying reductions (`argmax`/`argmin`),
  4. Integer reductions (`4x9.18`).

---

## 5. Verification: Compute Sanitizer, matched scoreboard, `welford_band`, corpus manifest, and full suite (Task 4.3)

- **Default Milestone 2B admission:** Enabled in
  [`cubecl_torch/inductor/legality.py`](../../inductor/legality.py)
  (`COMPOSED_QUALIFIED_REDUCTION_TYPES = COMPOSED_REDUCTION_TYPES`, admitting unmasked
  contiguous-row `float32`-accumulated `welford_reduce`, `welford_combine`, mixed barriers, and
  `reduction_component` projections directly on CubeK's zero-tuning `select_by_rule` path).
- **Compute Sanitizer `memcheck` (CUDA 13.4 sanitizer on RTX 3080):** **0 errors** across 18 live
  default-admission Welford launches: static `HeldRow` & `Streaming` `native_layer_norm`
  (`f32`/`bf16`/`f16`, `D = 1280..16384`), unsplit `var_mean` (`f32`/`bf16`), mixed
  `welford_plus_sum`, split `GroupNorm` (`320x4096` unmasked 2-stage and `640x1024` mixed masked
  native + ecosystem Stage 1), split `var_mean 8x300000`, 4 dynamic `AutotunedKernel` transitions
  (`D = 1280 -> 4096 -> 16384 -> 1280`), and a `+4`-byte misaligned contiguous odd-extent
  (`D = 1283`) slice.
- **Matched RTX 3090 training scoreboard (`--workloads anima,sdxl,optimizer --paths cubecl --on-reject record`):**
  - `anima`: `status=ok`, `GIL=off`, 1 Dynamo region (`restarted 1, rejected 1`; rejected regions ran eagerly under `--on-reject record`, 0 CubeCL generated kernels), 0 graph breaks, `Output rel err = 0`,
    `Grad-norm rel err (max) = 0.00148`, `630.5 ms` median step.
  - `sdxl`: `status=ok`, `GIL=off`, 18 Dynamo regions (`restarted 3, rejected 18`; rejected regions ran eagerly under `--on-reject record`, 0 CubeCL generated kernels), 0 graph breaks, `Output rel err = 0`,
    `Grad-norm rel err (max) = 0.000912`, `442.2 ms` median step.
  - `optimizer`: `status=ok`, `GIL=off`, 5 Dynamo regions (`cubecl 3, rejected 2` on `effects`),
    0 graph breaks, `Output rel err = 3.1e-06`, 107 CubeCL kernel calls (`3.8 ms` generated GPU
    time vs `4.1 ms` in Milestone 2A), `72.8 ms` median step.
- **`welford_band` regression confirmation (RTX 3080):** **162/162 cases inside Triton's band
  (`0` outside)**, with **114 cases** executing on default-admitted `cubek_composed_reduce`.
- **Structural corpus manifest (`manifest_check check --jobs 6`, 336 cases):** **`manifest check:
  PASS` (0 diffs across all 336 corpus cases; no re-record needed)**.
- **Lint, clippy, Rust tests, and Python suite:**
  - `ruff format --check`, `ruff check`, `cargo fmt --check`, `rustfmt --edition 2024 --check`:
    clean.
  - `cargo clippy -- -D warnings`: clean across `cubecl_torch/native`,
    `cubecl_torch/native/bridge`, `cubek-microkernel`, `cubek-reduce`, and `cubecl-tile`.
  - Rust tests: `cubecl-tile --lib algebra::welford` 4/4, `cubek-microkernel --lib compose` 4/4,
    `cubek-reduce --features "cubecl/cuda,cubecl/cuda-cpp" --test compose` 14/14,
    `cubecl-torch-bridge --lib composed` 13/13.
  - Full Python suite (`pytest -q -n 4 cubecl_torch/testing`): **623 passed, 7 skipped, 0 failed**
    (after updating `test_reduction_welford.py::test_vector_chain_plan_reproduces_triton` to
    disable `cubek_candidates` so the legacy 8-wide native vector-chain test continues exercising
    the legacy native plan; default-admitted `cubek_composed_reduce/cube-held planes=8` itself
    achieved `0/0` wins/losses exact parity with Triton on `mean` and `rstd` and beat Triton
    `61-45` on `out`).
