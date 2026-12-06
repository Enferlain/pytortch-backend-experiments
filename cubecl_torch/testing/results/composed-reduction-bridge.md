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
(`cubek_rule`) at matched inputs, FP settings, and devices (both GPUs on PCIe Gen 4 x8):

- **RTX 3080** (`cuda:1`, 68 SMs, Ampere SM86): full 76-case accuracy band + 10 Inductor+Triton
  nonfinite checks + 2 independent 10-batch large-sample checks + dynamic `AutotunedKernel`
  transitions ([`composed-band-3080.json`](composed-band-3080.json)); full 60-case (41 core + 19
  extended unseen) fixed-clock `ncu` / CUPTI / warm-host / cold-first-call sweep
  ([`composed-timing-3080.json`](composed-timing-3080.json)).
- **RTX 3090** (`cuda:0`, 82 SMs, Ampere SM86): full 76-case accuracy band confirmation + 10
  Inductor+Triton nonfinite checks + 2 large-sample checks + dynamic transitions
  ([`composed-band-3090.json`](composed-band-3090.json)); 31-case (19 core + 12 extended unseen,
  covering all 8/8 CubeK routine families) fixed-clock `ncu` / CUPTI / warm-host / cold-first-call
  confirmation ([`composed-timing-3090.json`](composed-timing-3090.json)).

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
- **8/8 Routine-family coverage live via `select_by_rule`:** The extended 76-case corpus exercises
  all 8 CubeK composed routine families through zero-tuning rule selection: `unit-held`,
  `cube-groups-held`, `plane-held`, `cube-held`, `unit-streaming`, `cube-groups-streaming`,
  `plane-streaming`, and `cube-streaming`.

### 1.2 Dual-GPU `cubek_rule` verdicts (76 cases across 9 workload families)

RTX 3080 and RTX 3090 produced **bitwise identical `cubek_rule` verdicts** across all 76 cases,
10 Inductor+Triton nonfinite checks, 2 independent 10-batch large-sample checks, and dynamic
transition tests:

| Workload family | Cases | Dtypes, distributions & extents | Selected `cubek_rule` families | `cubek_rule` PASS (3080 / 3090) | `native_only` PASS (3080 / 3090) | `mean_ratio` range (CubeK / Triton) |
| --- | ---: | --- | --- | --- | --- | ---: |
| `rmsnorm_fwd` | 33 | `bf16`, `f16`, `f32`; `normal`, `offset`; `8..16384` | `cube-groups-held`, `cube-held`, `cube-streaming`, `plane-held`, `unit-held` | **32/33** / **32/33** | 30/33 / 29/33 | `0.9806–1.0130` |
| `rmsnorm_dx` | 17 | `bf16`, `f16`, `f32`; `normal`; `32..16384` | `cube-groups-held`, `cube-held`, `cube-streaming`, `plane-held` | **17/17** / **17/17** | 17/17 / 17/17 | `0.8275–1.0000` |
| `row_center` | 7 | `bf16`, `f16`, `f32`; `normal`, `offset`; `32..16384` | `cube-groups-held`, `cube-held` | **7/7** / **7/7** | 7/7 / 7/7 | `0.9995–1.0532` |
| `l2_norm` | 4 | `bf16`, `f16`, `f32`; `normal`; `1024..8192` | `cube-held` | **4/4** / **4/4** | 4/4 / 4/4 | `1.0000–1.0080` |
| `gated_rms` | 2 | `bf16`, `f32`; `normal`; `2048..8192` | `cube-held` | **2/2** / **2/2** | 2/2 / 2/2 | `0.9930–1.0000` |
| `multi_output` | 2 | `bf16`, `f32`; `normal`; `2048` | `cube-held` | **2/2** / **2/2** | 2/2 / 2/2 | `0.9994–1.0011` |
| `mixed_dtype` | 2 | `bf16`; `normal`; `2048..8192` | `cube-held` | **2/2** / **2/2** | 2/2 / 2/2 | `0.9997–1.0170` |
| `high_live_norm` | 5 | `bf16`, `f32`; `normal`; `32..8192` | `cube-groups-held`, `cube-held`, `cube-streaming`, `plane-held` | **5/5** / **5/5** | 3/5 / 3/5 | `0.9298–1.0000` |
| `high_live9` | 4 | `bf16`; `normal`; `16..256` | `cube-groups-streaming`, `plane-streaming`, `unit-streaming` | **4/4** / **4/4** | 4/4 / 4/4 | `1.0000–1.0000` |
| **Total** | **76** | — | **8/8 families** | **75/76** / **75/76** (+1 verified noise) | 71/76 / 70/76 | — |

**Independent 10-batch large-sample checks (committed in `composed-band-{3080,3090}.json` under `large_sample_checks`):**

1. **`multi_output-bfloat16-1024x2048-normal` (earlier 3-batch outlier now bitwise exact):**
   After fixing CubeCL's butterfly warp-shuffle order to descending XOR (`polyfills.rs`,
   `carrier.rs`, matching Triton/CUB), `multi_output-bfloat16-1024x2048-normal` passes with
   **100% bitwise ties to Inductor+Triton** on both the 3-batch default seed (3,072 rows) and the
   independent 10-batch check (`10,240` rows, `seed = 200`): `y_norm` `0/0`
   (`p = 1.0`), `y_scaled` `0/0`
   (`p = 1.0`), `rstd` `0/0`
   (`p = 1.0`) on both RTX 3080 and RTX 3090.
2. **`rmsnorm_fwd-float32-2048x1024-normal` (sole 3-batch outlier at `ALPHA = 0.01`):**
   On the 3-batch default seed (6,144 rows), `cubek_rule` (`cube-held planes=8`) records
   `551` wins / `625` losses / `4968` ties
   (`mean_ratio = 1.0130`, `p = 0.0166`, `p_mean = 0.0035`),
   where `native_only` also flags `numerical_failed` on the exact same 3-batch seed (expected
   ~0.76 false positives per 76-case run at `ALPHA = 0.01`). An independent 10-batch (`20,480`-row,
   `seed = 200`) check (`rmsnorm_fwd-float32-2048x1024-normal-large10`) passes cleanly on both GPUs
   with zero bias: `1984` wins / `2017` losses (`mean_ratio = 1.0009`,
   `p = 0.3065`, `p_mean = 0.3651`).

**Legacy native failures fixed by CubeK:** On `rmsnorm_fwd-f16-256x16384`, `rmsnorm_fwd-f32-65536x8`,
`high_live_norm-f32-2048x4096`, `high_live_norm-f32-512x8192` (both GPUs), and
`rmsnorm_fwd-f16-2048x1024` (3090), legacy `native_only` fails the accuracy band
(`numerical_failed`), whereas `cubek_rule` passes cleanly on both GPUs.

### 1.3 Distinct `prepared_group` sweeps (15 representative cases)

Across all 15 swept cases, zero candidates experienced `compile_failed` or `missing`:

| Case | Distinct prepared | Declined (`HeldRow` budget) | Pass / Total | Non-selected `numerical_failed` pattern |
| --- | ---: | ---: | ---: | --- |
| `rmsnorm_fwd-f32-4096x37` | 21 | 1 | **21/21** | none |
| `rmsnorm_fwd-f32-2048x4096` | 16 | 6 | 14/16 | `cube-groups-streaming`, `unit-streaming` (`1.032–1.044×`) |
| `rmsnorm_fwd-f32-256x16384` | 13 | 9 | 10/13 | `cube-groups-streaming`, `unit-streaming` (`1.046–1.206×`) |
| `rmsnorm_fwd-bf16-2048x773` | 16 | 6 | 15/16 | `unit-streaming` (`1.000–1.000×`) |
| `rmsnorm_fwd-bf16-512x8192` | 13 | 9 | 12/13 | `cube-groups-streaming` (`1.000–1.000×`) |
| `rmsnorm_dx-f32-2048x773` | 16 | 6 | **16/16** | none |
| `rmsnorm_dx-f32-256x16384` | 11 | 11 | 4/11 | `cube-groups-streaming`, `cube-streaming`, `plane-streaming`, `unit-streaming` (`1.001–1.013×`) |
| `rmsnorm_dx-bf16-2048x4096` | 12 | 10 | 6/12 | `cube-groups-streaming`, `plane-streaming`, `unit-streaming` (`1.000–1.000×`) |
| `row_center-f32-2048x773` | 16 | 6 | 6/16 | `cube-groups-streaming`, `cube-streaming`, `plane-streaming`, `unit-streaming` (`1.003–1.029×`) |
| `row_center-f32-2048x4096-off` | 16 | 6 | 10/16 | `cube-groups-streaming`, `plane-streaming`, `unit-streaming` (`1.039–1.558×`) |
| `row_center-f32-256x16384-off` | 13 | 9 | 9/13 | `cube-groups-streaming`, `unit-streaming` (`1.148–2.667×`) |
| `l2_norm-f32-2048x1024` | 19 | 3 | 17/19 | `cube-groups-streaming`, `unit-streaming` (`1.016–1.018×`) |
| `gated_rms-f32-2048x2048` | 17 | 5 | **17/17** | none |
| `multi_output-f32-1024x2048` | 17 | 5 | 16/17 | `unit-streaming` (`1.034–1.034×`) |
| `mixed_dtype-bf16-1024x2048` | 17 | 5 | 15/17 | `cube-groups-streaming`, `unit-streaming` (`1.022–1.084×`) |

Every non-selected failure is a narrow-parallelism streaming realization (`unit-streaming` /
`cube-groups-streaming` / `plane-streaming`, plus unvectorized scalar streaming on
`row_center-f32-2048x773`) with fewer parallel accumulators on long/offset rows than Triton's
multi-warp reduction tree—tracked on **`bead pytortch-backend-experiments-zah.14`**. CubeK's
`select_by_rule` selects multi-plane `cube-held` / `cube-streaming` realizations on all 15 swept
cases and passes 15/15 on both GPUs.

### 1.4 Inductor+Triton nonfinite classification checks (10/10 PASS on both GPUs)

`_run_nonfinite_checks` executes actual **Inductor+Triton** (`torch.compile(fn, backend="inductor",
dynamic=False)` via `_triton_nonfinite_worker`) on identical SHA-256-verified inputs and compares
exact per-element IEEE-754 class tensors (`finite`, `+inf`, `-inf`, `nan`) plus pure `NaN`/`inf`
rows against `float64` truth. All 10 cases (7 `HeldRow` + 3 `Streaming`, every case `bridge_launches == 1`) achieved **0 mismatched elements** on both RTX 3080 and
RTX 3090:

| Nonfinite case | Selected `cubek_rule` | 3080 / 3090 | Bridge launches | Per-element class match (`diff/total`) |
| --- | --- | --- | ---: | --- |
| `rmsnorm_fwd-float32-16x64-nonfinite` | `cube-held planes=2` | **PASS** / **PASS** | 1 | `y`: 0/1024 diffs (fin=956, +inf=0, -inf=0, nan=68) |
| `rmsnorm_fwd-bfloat16-16x773-nonfinite` | `cube-held planes=4` | **PASS** / **PASS** | 1 | `y`: 0/12368 diffs (fin=11591, +inf=0, -inf=0, nan=777) |
| `rmsnorm_fwd-float16-16x1024-nonfinite` | `cube-held planes=8` | **PASS** / **PASS** | 1 | `y`: 0/16384 diffs (fin=15356, +inf=0, -inf=0, nan=1028) |
| `rmsnorm_fwd-bfloat16-256x16384-nonfinite` | `cube-streaming planes=32` | **PASS** / **PASS** | 1 | `y`: 0/4194304 diffs (fin=4177916, +inf=0, -inf=0, nan=16388) |
| `rmsnorm_dx-float32-16x64-nonfinite` | `cube-held planes=2` | **PASS** / **PASS** | 1 | `dx`: 0/1024 diffs (fin=575, +inf=125, -inf=131, nan=193) |
| `rmsnorm_dx-bfloat16-256x16384-nonfinite` | `cube-streaming planes=32` | **PASS** / **PASS** | 1 | `dx`: 0/4194304 diffs (fin=4079616, +inf=32969, -inf=32566, nan=49153) |
| `row_center-float32-16x64-nonfinite` | `cube-held planes=2` | **PASS** / **PASS** | 1 | `y`: 0/1024 diffs (fin=768, +inf=63, -inf=63, nan=130) |
| `row_center-float32-256x32768-nonfinite` | `cube-streaming planes=32` | **PASS** / **PASS** | 1 | `y`: 0/8388608 diffs (fin=8257536, +inf=32767, -inf=32767, nan=65538) |
| `l2_norm-float32-16x128-nonfinite` | `cube-held planes=2` | **PASS** / **PASS** | 1 | `y`: 0/2048 diffs (fin=1916, +inf=0, -inf=0, nan=132) |
| `l2_norm-float16-16x1024-nonfinite` | `cube-held planes=8` | **PASS** / **PASS** | 1 | `y`: 0/16384 diffs (fin=15356, +inf=0, -inf=0, nan=1028) |

### 1.5 Dynamic `AutotunedKernel` realization & layout-fallback transitions (PASS on both GPUs)

Verified end-to-end through the ordinary `AutotunedKernel` dispatch path (not pinned
`ComposedKernel`):

1. **Realization transitions under one dynamic `CUBEK_RULE` kernel:**
   `256×64` (`cube-held planes=2`) → `256×2048` (`cube-held planes=8`) → `256×32768`
   (`cube-streaming planes=32`) → `256×64`, all executing through one `AutotunedKernel`
   (`kernel_count == 1`, `COMPOSED_REDUCE` / `CUBEK_RULE`, `bridge_launches == 1` per step) and
   matching `float64` reference (`max_err <= 2.38e-7`).
2. **Supported → unsupported → supported layout transitions without cache poisoning:**
   `supported_contig_1 (16, 64, stride=(64,1))` (`COMPOSED_REDUCE`, `bridge=1`) →
   `unsupported_noncontig (16, 64, stride=(1,16))` (agreeing-but-noncontiguous reduction stride;
   native `shared_tree` fallback, `bridge=0`) → `supported_extent1 (16, 1, stride=(1,1))`
   (`COMPOSED_REDUCE`, `bridge=1`, `max_err = 0.0`) → `supported_contig_2 (16, 64, stride=(64,1))`
   (`COMPOSED_REDUCE`, `bridge=1`).

---

## 2. Root-cause diagnosis & ecosystem fixes (Task 4.2 & extended unseen review)

Profiling and accuracy-band runs identified five concrete numerical and physical deficiencies in
the initial composed lowering, CubeCL, and CubeK, all fixed at the source rather than worked around
in backend admission:

1. **Vectorized 128-bit global loads/stores (`replay.rs`, `composed.rs`, `lib.rs`):**
   - *Symptom:* `ncu` showed 4× (`f32`) to 8× (`bf16`/`fp16`) L1 global load/store sector-per-request
     amplification (`bf16` `1.64×–2.83×` slower than Triton) from scalar per-lane global accesses.
   - *Fix:* Added `replay::emit_vector_line` and runtime CUDA pointer alignment propagation via
     `composed::launch_with_aligns` + `index_vec_alignment`, emitting native 128-bit vector loads
     and stores when alignment and stride are proven while keeping sliced/unaligned buffers safe.
2. **FMA-preserving physical retention (`composed.rs`):**
   - *Symptom:* `rmsnorm_dx f32` (`D >= 4096`) failed band at `1.21×` Triton and `row_center f32
     2048×773` failed `0/14` (`1.003×`) because retaining pre-multiplied `dy * w` or broadcasting
     pre-divided `sum / 773.0` broke NVRTC `FFMA` contraction.
   - *Fix:* In `RetentionPlan::from_semantic`, peel `ElementLive` `mul(a, b)` feeding Stage-1
     `add`/`sub` into `Recompute` when leaf operands fit within `mul`'s byte width (restoring FMA
     and halving held 16-bit bytes `4B → 2B`), and peel `OuterLive` `truediv`/`mul` by a finite
     non-zero constant feeding Stage-1 `add`/`sub` so `sum` is broadcast instead.
3. **Spill-free register budgets, `#pragma unroll 1`, reverse Pass-2, L1 hints (`sources/cubek`, `sources/cubecl`, `composed.rs`):**
   - *Symptom:* `rmsnorm_dx 256×16384` hit `128` registers and `165K–198K` local-memory spill
     sectors (`1.54×–2.27×` Triton); `2048×1024 bf16` selected 80–138 reg `PlaneHeld` warps.
   - *Fixes:*
     - `sources/cubecl/crates/cubecl-cpp/src/shared/branch.rs`: emit `#pragma unroll 1` on
       `RangeLoopOp` when the enclosing block has `>= 2` memory-touching `RangeLoopOp`s (eliminates
       cross-barrier auto-unroll spills: `128 → 41 regs`, `0` spill sectors; explicit IR unroll
       policy follow-up tracked on **`bead pytortch-backend-experiments-zah.15`**).
     - `sources/cubek/crates/cubek-microkernel/src/compose/held.rs` &
       `sources/cubek/crates/cubek-reduce/src/compose/candidate.rs`: scale held register budget by
       `units_per_cube` (`>=1024→16`, `>=512→32`, `>=256→48`, `<=128→64`), account for unpacked
       16-bit slot pressure, and add `planes = 32` (`1024` threads/cube).
     - `sources/cubek/crates/cubek-microkernel/src/compose/ownership.rs`: reverse
       `streaming_strided_pass2` (tail first) to consume Pass-1's L1/L2-hot tail before LRU eviction.
     - `cubecl_torch/native/bridge/src/composed.rs`: apply CubeCL's existing `retained`
       (`L1::evict_last`) / `streaming` (`nc.L1::evict_first`) load hints.
4. **Coalesced short-row `CubeGroups` selection (`sources/cubek/crates/cubek-reduce/src/compose/select.rs`):**
   - *Symptom:* Extended unseen 4–8 line rows (`65536×16`, `65536×32`, `high_live9 32768×32`) routed
     to `UnitHeld`/`UnitStreaming`, producing 2× uncoalesced 32-sector/request warp accesses
     (`1.26×–3.08×` Triton).
   - *Fix:* Restrict `UnitHeld`/`UnitStreaming` on SIMT warps to ultra-short rows (`lines <
     min_sub_plane_group`, i.e., `<= 3` lines), order `ordered_sub_plane_units` descending
     (`units <= lines`, 1–2 lines/unit for 16-sector coalescing), tighten `Plane` to
     `lines <= lanes * 2`, and prefer `planes = 32` for `extent >= 8192`.
5. **Per-line scalar Pass-1 folding & descending butterfly XOR shuffles (`ownership.rs`, `polyfills.rs`, `carrier.rs`):**
   - *Symptom:* Short `CubeGroupsHeld` rows (`65536×16` `units=4`, `16384×48` `units=8`) failed the
     `float32` accuracy band (`1.0038–1.0057×`) because `Monoid::reduce` sat outside `if row_active`
     / tail guards (blocking `FFMA`) and ascending XOR shuffles (`1, 2, 4...`) built unbalanced
     `32 + 16` summation trees on partial tails.
   - *Fix:* Fold each line's `N` vector lanes via `Monoid::reduce` inside the active guard into 1/2/4
     scalar accumulators (`4 * N → 4` regs, direct init on `i < 4`), and switch `plane_reduce` and
     `across_group` to descending butterfly XOR (`half, half/2, ..., 1`, matching Triton/CUB)—fixing
     `65536×16`, `16384×48`, and flipping `multi_output-bfloat16` to 100% bitwise ties with Triton.

---

## 3. Timing, memory efficiency, registers, spills, and cold first call (Task 4.2)

Every single measurement below is computed directly from the committed raw JSON artifacts
([`composed-timing-3080.json`](composed-timing-3080.json),
[`composed-timing-3090.json`](composed-timing-3090.json)) and verified `bridge_launches == 1` for
`cubek_rule`, `bridge_launches == 0` for `native_only`, **`0` missing measurements**, **`0.0 µs`
workspace memset**, and **`0` local-memory spill sectors** across all **60** RTX 3080 cases and all
**31** RTX 3090 cases (covering all **8/8** CubeK routine families live). (`ncu` runs with locked
GPU clocks and is the primary kernel comparison; CUPTI runs with unlocked clocks to verify complete
device execution and `0` memsets.)

### 3.1 Summary counts (reconciled directly from raw JSONs)

| GPU | Split | Cases | Beats/ties Triton (`<= 1.000×`) | Within `<= 1.100×` | Above `> 1.100×` | Min / Median / Max vs Triton | Spills / Memsets / Missing |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3080 | Core corpus | 41 | **23/41** | **36/41** | 5/41 | `0.853×` / **`0.995×`** / `1.186×` | `0 / 0 / 0` |
| RTX 3080 | Extended unseen | 19 | 4/19 | 9/19 | 10/19 | `0.575×` / `1.140×` / `2.889×` | `0 / 0 / 0` |
| **RTX 3080** | **All (8/8 families)** | **60** | **27/60** | **45/60** | **15/60** | `0.575×` / **`1.020×`** / `2.889×` | `0 / 0 / 0` |
| RTX 3090 | Core corpus | 19 | **12/19** | **19/19** | **0/19** | `0.871×` / **`0.993×`** / `1.083×` | `0 / 0 / 0` |
| RTX 3090 | Extended unseen | 12 | 3/12 | 9/12 | 3/12 | `0.720×` / `1.077×` / `2.565×` | `0 / 0 / 0` |
| **RTX 3090** | **All (8/8 families)** | **31** | **15/31** | **28/31** | **3/31** | `0.720×` / **`1.003×`** / `2.565×` | `0 / 0 / 0` |

### 3.2 RTX 3080 full 60-case fixed-clock `ncu` (`composed-timing-3080.json`)

| Case | Split | Triton `ncu` (µs) | `native_only` `ncu` (µs) | `cubek_rule` `ncu` (µs) | vs Triton | Regs (CubeK/Tri) | Spill | DRAM % (CubeK/Tri) | Selected `cubek_rule` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rmsnorm_fwd-f32-4096x37` | core | 4.61 | 4.38 | **4.26** | **0.924×** | 25/72 | 0 | 22.1/19.3 | `plane-held planes_per_cube=4` |
| `rmsnorm_fwd-f32-4096x64` | core | 4.16 | 4.86 | **4.16** | **1.000×** | 27/59 | 0 | 34.6/34.6 | `cube-groups-held units=16` |
| `rmsnorm_fwd-f32-2048x773` | core | 18.24 | 20.22 | **18.50** | **1.014×** | 40/72 | 0 | 76.9/76.8 | `cube-held planes=4` |
| `rmsnorm_fwd-f32-2048x1024` | core | 22.40 | 24.10 | **25.34** | 1.131× | 28/90 | 0 | 84.3/88.0 | `cube-held planes=8` |
| `rmsnorm_fwd-f32-2048x2048` | core | 49.95 | 53.82 | **48.26** | **0.966×** | 33/27 | 0 | 87.9/85.2 | `cube-held planes=8` |
| `rmsnorm_fwd-f32-2048x4096` | core | 102.14 | 105.73 | **97.38** | **0.953×** | 34/29 | 0 | 90.3/86.7 | `cube-held planes=16` |
| `rmsnorm_fwd-f32-512x8192` | core | 52.26 | 61.95 | **50.43** | **0.965×** | 58/40 | 0 | 87.3/85.1 | `cube-held planes=16` |
| `rmsnorm_fwd-f32-256x16384` | core | 53.82 | 76.35 | **51.01** | **0.948×** | 81/48 | 0 | 83.7/79.9 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-4096x37` | core | 3.84 | 4.16 | **4.00** | **1.042×** | 25/37 | 0 | 10.5/11.0 | `plane-held planes_per_cube=4` |
| `rmsnorm_fwd-bf16-4096x64` | core | 2.94 | 4.74 | **3.20** | **1.087×** | 32/26 | 0 | 22.9/24.5 | `cube-groups-held units=8` |
| `rmsnorm_fwd-bf16-2048x773` | core | 9.63 | 15.23 | **11.42** | 1.186× | 40/78 | 0 | 51.4/60.3 | `cube-held planes=4` |
| `rmsnorm_fwd-bf16-2048x1024` | core | 11.78 | 12.00 | **12.22** | **1.038×** | 32/69 | 0 | 68.2/70.3 | `cube-held planes=8` |
| `rmsnorm_fwd-bf16-2048x2048` | core | 26.69 | 25.95 | **26.14** | **0.980×** | 32/27 | 0 | 81.7/79.5 | `cube-held planes=8` |
| `rmsnorm_fwd-bf16-2048x4096` | core | 49.34 | 49.95 | **49.12** | **0.995×** | 32/22 | 0 | 86.5/85.6 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-512x8192` | core | 24.54 | 25.12 | **24.70** | **1.007×** | 50/36 | 0 | 80.5/80.5 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-256x16384` | core | 25.60 | 30.02 | **27.46** | **1.073×** | 34/36 | 0 | 77.9/76.5 | `cube-streaming planes=32` |
| `rmsnorm_fwd-f16-2048x4096` | core | 49.09 | 49.60 | **48.45** | **0.987×** | 32/24 | 0 | 87.6/86.4 | `cube-held planes=16` |
| `rmsnorm_dx-f32-2048x773` | core | 26.66 | 29.95 | **26.56** | **0.996×** | 55/94 | 0 | 86.4/87.1 | `cube-held planes=4` |
| `rmsnorm_dx-f32-2048x1024` | core | 34.37 | 35.65 | **37.22** | **1.083×** | 34/110 | 0 | 88.2/90.1 | `cube-held planes=8` |
| `rmsnorm_dx-f32-2048x4096` | core | 168.29 | 176.70 | **145.54** | **0.865×** | 58/40 | 0 | 91.6/92.1 | `cube-held planes=16` |
| `rmsnorm_dx-f32-512x8192` | core | 87.42 | 108.58 | **74.56** | **0.853×** | 80/58 | 0 | 87.6/92.1 | `cube-held planes=16` |
| `rmsnorm_dx-f32-256x16384` | core | 87.46 | 121.95 | **95.55** | **1.093×** | 41/64 | 0 | 91.5/91.2 | `cube-streaming planes=32` |
| `rmsnorm_dx-bf16-2048x773` | core | 13.47 | 21.44 | **15.84** | 1.176× | 55/104 | 0 | 64.2/76.1 | `cube-held planes=4` |
| `rmsnorm_dx-bf16-2048x1024` | core | 16.45 | 18.18 | **18.94** | 1.152× | 48/86 | 0 | 75.3/85.3 | `cube-held planes=8` |
| `rmsnorm_dx-bf16-2048x4096` | core | 76.32 | 74.50 | **75.14** | **0.984×** | 48/38 | 0 | 89.2/88.0 | `cube-held planes=16` |
| `rmsnorm_dx-bf16-512x8192` | core | 40.64 | 41.89 | **38.91** | **0.957×** | 40/40 | 0 | 80.9/88.7 | `cube-streaming planes=32` |
| `rmsnorm_dx-bf16-256x16384` | core | 36.16 | 54.53 | **39.33** | **1.088×** | 48/47 | 0 | 79.7/85.5 | `cube-streaming planes=32` |
| `rmsnorm_dx-f16-2048x4096` | core | 75.49 | 73.95 | **74.78** | **0.991×** | 48/38 | 0 | 89.8/87.6 | `cube-held planes=16` |
| `row_center-f32-2048x1024` | core | 22.24 | 22.98 | **22.94** | **1.032×** | 27/50 | 0 | 86.4/88.7 | `cube-held planes=8` |
| `row_center-f32-2048x4096-off` | core | 100.26 | 100.26 | **96.22** | **0.960×** | 32/30 | 0 | 91.2/87.4 | `cube-held planes=16` |
| `row_center-f32-256x16384-off` | core | 52.16 | 71.14 | **51.39** | **0.985×** | 81/28 | 0 | 85.8/81.1 | `cube-held planes=16` |
| `row_center-bf16-2048x4096` | core | 49.06 | 49.38 | **48.03** | **0.979×** | 31/22 | 0 | 88.3/86.2 | `cube-held planes=16` |
| `l2_norm-f32-2048x1024` | core | 22.27 | 22.91 | **23.42** | **1.052×** | 27/58 | 0 | 85.8/88.2 | `cube-held planes=8` |
| `l2_norm-f32-512x8192` | core | 48.32 | 54.02 | **49.60** | **1.026×** | 50/34 | 0 | 88.8/87.6 | `cube-held planes=16` |
| `l2_norm-bf16-2048x1024` | core | 10.08 | 18.66 | **11.49** | 1.140× | 32/53 | 0 | 72.1/83.2 | `cube-held planes=8` |
| `gated_rms-f32-2048x2048` | core | 73.47 | 73.98 | **71.36** | **0.971×** | 32/34 | 0 | 91.5/89.0 | `cube-held planes=8` |
| `gated_rms-bf16-512x8192` | core | 37.73 | 35.87 | **37.18** | **0.986×** | 48/34 | 0 | 88.8/87.2 | `cube-held planes=16` |
| `multi_output-f32-1024x2048` | core | 37.95 | 39.81 | **35.71** | **0.941×** | 39/34 | 0 | 86.7/82.4 | `cube-held planes=8` |
| `multi_output-bf16-1024x2048` | core | 18.59 | 18.75 | **18.18** | **0.978×** | 34/31 | 0 | 77.1/76.2 | `cube-held planes=8` |
| `mixed_dtype-bf16-1024x2048` | core | 18.05 | 18.53 | **19.71** | **1.092×** | 34/33 | 0 | 79.1/78.0 | `cube-held planes=8` |
| `mixed_dtype-bf16-256x8192` | core | 18.94 | 30.62 | **18.05** | **0.953×** | 58/30 | 0 | 77.9/75.0 | `cube-held planes=16` |
| `rmsnorm_fwd-f32-65536x8` | ext | 5.47 | 18.34 | **6.24** | 1.140× | 28/36 | 0 | 60.2/55.6 | `unit-held units_per_cube=128` |
| `rmsnorm_fwd-f32-65536x16` | ext | 9.86 | 19.30 | **12.77** | 1.295× | 26/26 | 0 | 79.1/84.3 | `cube-groups-held units=4` |
| `rmsnorm_fwd-f32-32768x32` | ext | 10.02 | 12.86 | **11.65** | 1.163× | 27/20 | 0 | 75.8/83.5 | `cube-groups-held units=8` |
| `rmsnorm_fwd-bf16-65536x32` | ext | 9.89 | 19.55 | **11.36** | 1.149× | 30/32 | 0 | 75.5/83.3 | `cube-groups-held units=4` |
| `rmsnorm_fwd-bf16-32768x64` | ext | 9.44 | 17.86 | **13.38** | 1.417× | 32/55 | 0 | 75.0/84.5 | `cube-groups-held units=8` |
| `row_center-f32-65536x32-off` | ext | 21.73 | 24.10 | **22.75** | **1.047×** | 27/72 | 0 | 86.7/90.7 | `cube-groups-held units=8` |
| `rmsnorm_dx-f32-65536x32` | ext | 35.97 | 36.61 | **35.71** | **0.993×** | 32/28 | 0 | 88.7/88.4 | `cube-groups-held units=8` |
| `rmsnorm_fwd-f32-16384x48` | ext | 8.48 | 10.88 | **10.37** | 1.223× | 32/28 | 0 | 72.4/82.7 | `cube-groups-held units=8` |
| `rmsnorm_fwd-bf16-16384x128` | ext | 9.82 | 17.31 | **11.62** | 1.182× | 32/34 | 0 | 72.2/84.0 | `cube-groups-held units=16` |
| `rmsnorm_dx-f32-8192x128` | ext | 16.16 | 18.82 | **16.99** | **1.051×** | 31/60 | 0 | 84.5/87.0 | `plane-held planes_per_cube=4` |
| `high_live_norm-f32-32768x32` | ext | 27.36 | 30.94 | **31.52** | 1.152× | 47/140 | 0 | 87.6/91.8 | `cube-groups-held units=8` |
| `high_live_norm-f32-16384x128` | ext | 58.62 | 61.28 | **59.23** | **1.010×** | 47/80 | 0 | 91.5/92.0 | `plane-held planes_per_cube=4` |
| `high_live_norm-f32-2048x4096` | ext | 417.63 | 381.02 | **239.97** | **0.575×** | 80/42 | 0 | 93.5/95.2 | `cube-held planes=16` |
| `high_live_norm-f32-512x8192` | ext | 198.91 | 205.47 | **147.14** | **0.740×** | 42/42 | 0 | 93.1/94.5 | `cube-streaming planes=32` |
| `high_live_norm-bf16-512x8192` | ext | 89.73 | 89.98 | **62.24** | **0.694×** | 54/40 | 0 | 87.9/92.7 | `cube-streaming planes=32` |
| `high_live9-bf16-65536x16` | ext | 28.83 | 35.23 | **83.30** | 2.889× | 58/78 | 0 | 92.7/89.3 | `unit-streaming units_per_cube=128` |
| `high_live9-bf16-32768x32` | ext | 32.42 | 31.84 | **33.82** | **1.043×** | 90/25 | 0 | 88.1/79.8 | `cube-groups-streaming units=4` |
| `high_live9-bf16-16384x128` | ext | 59.33 | 61.66 | **64.22** | **1.083×** | 90/71 | 0 | 91.1/92.1 | `cube-groups-streaming units=16` |
| `high_live9-bf16-8192x256` | ext | 59.65 | 61.89 | **88.54** | 1.484× | 52/128 | 0 | 91.7/91.3 | `plane-streaming planes_per_cube=4` |

### 3.3 RTX 3090 31-case confirmation (`composed-timing-3090.json`, all 8/8 families)

| Case | Split | Triton `ncu` (µs) | `native_only` `ncu` (µs) | `cubek_rule` `ncu` (µs) | vs Triton | `cubek_rule` CUPTI (µs) | Warm host: Tri / CubeK (µs) | Regs (CubeK/Tri) | Selected `cubek_rule` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rmsnorm_fwd-f32-4096x37` | core | 4.29 | 4.86 | **4.58** | **1.067×** | 3.49 | 102 / 351 | 25/38 | `plane-held planes_per_cube=4` |
| `rmsnorm_fwd-f32-2048x773` | core | 18.62 | 19.14 | **17.02** | **0.914×** | 15.85 | 102 / 728 | 40/72 | `cube-held planes=4` |
| `rmsnorm_fwd-f32-2048x4096` | core | 82.72 | 89.92 | **81.76** | **0.988×** | 81.91 | 102 / 389 | 34/29 | `cube-held planes=16` |
| `rmsnorm_fwd-f32-512x8192` | core | 46.37 | 58.08 | **42.75** | **0.922×** | 42.10 | 102 / 370 | 58/40 | `cube-held planes=16` |
| `rmsnorm_fwd-f32-256x16384` | core | 44.74 | 70.43 | **44.67** | **0.999×** | 43.28 | 115 / 382 | 81/48 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-4096x64` | core | 3.49 | 5.18 | **3.78** | **1.083×** | 2.31 | 102 / 399 | 32/26 | `cube-groups-held units=8` |
| `rmsnorm_fwd-bf16-2048x1024` | core | 12.67 | 12.42 | **12.61** | **0.995×** | 10.84 | 104 / 362 | 32/69 | `cube-held planes=8` |
| `rmsnorm_fwd-bf16-2048x4096` | core | 43.84 | 43.68 | **42.69** | **0.974×** | 42.57 | 119 / 410 | 32/22 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-512x8192` | core | 22.62 | 23.71 | **22.82** | **1.008×** | 22.33 | 126 / 373 | 50/36 | `cube-held planes=16` |
| `rmsnorm_fwd-bf16-256x16384` | core | 23.81 | 26.53 | **23.65** | **0.993×** | 23.35 | 122 / 404 | 34/36 | `cube-streaming planes=32` |
| `rmsnorm_dx-f32-2048x4096` | core | 142.59 | 137.31 | **124.19** | **0.871×** | 122.28 | 104 / 425 | 58/40 | `cube-held planes=16` |
| `rmsnorm_dx-f32-256x16384` | core | 74.40 | 103.46 | **80.61** | **1.083×** | 79.50 | 133 / 511 | 41/64 | `cube-streaming planes=32` |
| `rmsnorm_dx-bf16-2048x4096` | core | 63.14 | 65.76 | **64.29** | **1.018×** | 62.46 | 102 / 444 | 48/38 | `cube-held planes=16` |
| `rmsnorm_dx-bf16-512x8192` | core | 34.40 | 38.91 | **33.22** | **0.966×** | 33.67 | 116 / 496 | 40/44 | `cube-streaming planes=32` |
| `rmsnorm_dx-bf16-256x16384` | core | 32.26 | 47.90 | **34.34** | **1.064×** | 33.32 | 113 / 451 | 48/60 | `cube-streaming planes=32` |
| `row_center-f32-2048x4096-off` | core | 84.42 | 85.25 | **80.86** | **0.958×** | 81.38 | 100 / 363 | 32/30 | `cube-held planes=16` |
| `l2_norm-f32-512x8192` | core | 42.14 | 48.93 | **42.56** | **1.010×** | 41.22 | 97 / 322 | 50/34 | `cube-held planes=16` |
| `multi_output-bf16-1024x2048` | core | 18.05 | 18.02 | **17.47** | **0.968×** | 16.04 | 121 / 438 | 34/31 | `cube-held planes=8` |
| `mixed_dtype-bf16-256x8192` | core | 19.84 | 31.42 | **17.66** | **0.890×** | 16.51 | 110 / 351 | 58/40 | `cube-held planes=16` |
| `rmsnorm_fwd-f32-65536x8` | ext | 6.40 | 17.44 | **7.49** | 1.170× | 4.94 | 113 / 397 | 28/36 | `unit-held units_per_cube=128` |
| `rmsnorm_fwd-f32-65536x16` | ext | 11.04 | 18.11 | **12.03** | **1.090×** | 9.45 | 102 / 379 | 26/60 | `cube-groups-held units=4` |
| `rmsnorm_fwd-bf16-65536x32` | ext | 11.94 | 17.95 | **12.51** | **1.048×** | 9.56 | 107 / 392 | 30/78 | `cube-groups-held units=4` |
| `row_center-f32-65536x32-off` | ext | 21.57 | 22.18 | **21.63** | **1.003×** | 21.26 | 102 / 337 | 27/16 | `cube-groups-held units=8` |
| `rmsnorm_dx-f32-65536x32` | ext | 32.51 | 33.28 | **32.19** | **0.990×** | 31.78 | 113 / 413 | 32/158 | `cube-groups-held units=8` |
| `rmsnorm_fwd-f32-16384x48` | ext | 9.50 | 11.62 | **10.24** | **1.077×** | 6.97 | 120 / 384 | 32/28 | `cube-groups-held units=8` |
| `high_live_norm-f32-16384x128` | ext | 51.68 | 52.45 | **51.36** | **0.994×** | 50.46 | 119 / 565 | 47/23 | `plane-held planes_per_cube=4` |
| `high_live_norm-f32-512x8192` | ext | 169.31 | 191.10 | **121.92** | **0.720×** | 119.99 | 138 / 517 | 42/42 | `cube-streaming planes=32` |
| `high_live9-bf16-65536x16` | ext | 27.97 | 31.97 | **71.74** | 2.565× | 70.76 | 129 / 959 | 58/63 | `unit-streaming units_per_cube=128` |
| `high_live9-bf16-32768x32` | ext | 27.39 | 29.31 | **30.02** | **1.096×** | 28.09 | 133 / 862 | 90/72 | `cube-groups-streaming units=4` |
| `high_live9-bf16-16384x128` | ext | 51.87 | 54.37 | **55.81** | **1.076×** | 54.02 | 132 / 840 | 90/71 | `cube-groups-streaming units=16` |
| `high_live9-bf16-8192x256` | ext | 52.83 | 54.24 | **75.01** | 1.420× | 72.95 | 136 / 1017 | 52/128 | `plane-streaming planes_per_cube=4` |

### 3.4 Cold first-call cost (isolated fresh subprocess, empty cache, ms)

Because CubeK's zero-tuning `select_by_rule` admits `len(plans) == 1` (`tuning_bypass`), cold
first-call latency matches Inductor+Triton within **`1.03×–1.26×`**
and beats legacy native first-use autotuning by **`1.09×–3.90×`**:

| Case | GPU | Triton (ms) | `native_only` (ms) | `cubek_rule` (ms) | CubeK / Triton | CubeK speedup vs native |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rmsnorm_fwd-f32-2048x4096` | 3080 | 1634 | 2240 | **2053** | **1.26×** | 1.09× |
| `rmsnorm_fwd-bf16-2048x4096` | 3080 | 1676 | 5452 | **1723** | **1.03×** | 3.16× |
| `rmsnorm_dx-bf16-2048x4096` | 3080 | 1531 | 6252 | **1646** | **1.08×** | 3.80× |
| `row_center-f32-2048x4096-off` | 3080 | 1352 | 2367 | **1518** | **1.12×** | 1.56× |
| `rmsnorm_fwd-f32-2048x4096` | 3090 | 1511 | 2630 | **1752** | **1.16×** | 1.50× |
| `rmsnorm_fwd-bf16-2048x4096` | 3090 | 1551 | 5604 | **1733** | **1.12×** | 3.23× |
| `rmsnorm_dx-bf16-2048x4096` | 3090 | 1612 | 6688 | **1717** | **1.06×** | 3.90× |
| `row_center-f32-2048x4096-off` | 3090 | 1315 | 2048 | **1460** | **1.11×** | 1.40× |

### 3.5 Remaining tracked gaps

- **Hybrid per-value retention & high-live streaming / 2-line `Unit` coalescing (`bead pytortch-backend-experiments-zah.13`):**
  - `rmsnorm_dx-f32-256x16384` improved to **`1.093×`** on RTX 3080
    (`95.55` vs `87.46 µs`,
    beating legacy native by `21.6%`) and **`1.083×`** on RTX 3090
    (`80.61` vs `74.40 µs`,
    beating legacy native by `22.1%`) with `41` regs and `0` spills; Triton still
    holds outer-broadcast `w[r]` in registers across its 2-pass streaming loop, whereas our
    transitional `RetentionPlan` in `composed.rs` is all-`HeldRow` or all-`Streaming`.
  - Under extreme 9-live-tensor stress (`high_live9-bf16`), `high_live9-bf16-8192x256`
    (`1.484×`
    on 3080 / `1.420×`
    on 3090, `plane-streaming`, `52` regs vs Triton's `128`-reg single-pass held kernel) streams all
    9 inputs twice because `72 regs/line` exceeds CubeK's conservative `64`-reg held ceiling; and
    `high_live9-bf16-65536x16` (`2.889×`
    on 3080 / `2.565×`
    on 3090, `unit-streaming`, `2` lines/row) combines 2-pass streaming with 2× uncoalesced
    32-sector/request `Unit` stride (since `CubeGroups` currently starts at `units = 4` rather than
    `units = 2`).
- **Non-selected narrow-parallelism streaming numerical band (`bead pytortch-backend-experiments-zah.14`):**
  Non-selected narrow-parallelism streaming candidates (`unit-streaming`, `cube-groups-streaming`,
  `plane-streaming`, and unvectorized scalar streaming on `row_center-f32-2048x773`) fall outside
  Triton's `float32` band on long/offset rows (up to `1.21×` normal / `2.67×` offset).
- **Explicit CubeCL IR loop-unrolling policy (`bead pytortch-backend-experiments-zah.15`):**
  Carry an explicit loop-unroll policy/attribute on CubeCL IR `RangeLoopOp` so backends honor
  explicit IR intent rather than `cubecl-cpp`'s `is_multipass_streaming_loop` emission heuristic.
- **Warm per-launch host dispatch (`bead pytortch-backend-experiments-17v`):** Warm host overhead
  (RTX 3080: `318–883 µs`, med `389 µs` vs Triton `95–220 µs`; RTX 3090: `322–1017 µs`, med `404 µs` vs Triton `97–138 µs`) is shared across all `AutotunedKernel` bridged paths and
  remains tracked on `17v`.

---

## 4. Verification: Compute Sanitizer, matched scoreboard, test suite, and corpus manifest (Task 4.3)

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
- **Historical `stage5` test failures resolved (`cubecl_torch/testing/test_compiler_binding.py`):**
  Retired the dead `stage5_artifact` import (Stage 5 equivalence retired 2026-10-25) and replaced it
  with `test_binding_compiles_and_launches_plans` exercising live `compile_descriptor` +
  `LoadedKernel._validate` + CUDA launch + finiteness + bitwise determinism across all 7 cases
  (`8 passed`), bringing the full `pytest -n 4 cubecl_torch/testing` suite to **0 failures**.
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
     due to `#pragma unroll 1` on multi-pass `RangeLoopOp`s in
     `sources/cubecl/crates/cubecl-cpp/src/shared/branch.rs`.
  Manifest re-recorded cleanly after diff inspection.
