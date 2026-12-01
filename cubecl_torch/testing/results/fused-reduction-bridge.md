# Fused reduction bridge: results

OpenSpec change `fused-reduction-bridge` (bead zah.11, step 3). The reference computation is
RMSNorm's weight gradient, `grad_w[c] = Σ_r g[r,c]·x[r,c]·rstd[r]`.

## 1. Burn's fused reduce end to end (tasks 1.1 and 1.2)

**Setup.**
- Burn `.stage0-sources/burn` at 35589bf (2026-11-02), CubeCL fdba0a8, CubeK 06e1c8e; CUDA with
  fusion.
- The program is `fused-reduction-burn/` (`main.rs`). It computes the weight gradient in float32
  (bfloat16 storage is cast up) and checks it exactly against a float64 sum on small-integer inputs.
- At this pin Burn compiles through LLVM/NVPTX, not NVRTC. `exp` and its random generator need
  libdevice (`CUDA_PATH`), so timing inputs are generated on the host.

### Burn does not select its fused reduce

**Every graph tried runs unfused.** Results are exact, but each runs as an elementwise kernel and
then a plain `reduce_kernel<TensorArgs>`, with the product going through memory. Graphs tried:
`g·x·rstd`, `g·x` and `g·g` with row and column sums, and `exp(x).sum(1)`. CubeCL's autotune log
shows only the plain reduce being tuned; `fused_reduce_autotune` never runs.

**The cause is in Burn's planner.** It was traced with logging added to a scratch copy:
- `ReduceFuser` does build the fused reduce: the shapes match and it reports ready.
- Its score comes from its inner elementwise trace, which never registers the reduce op
  (`on_reduce` bypasses `Scoring::register`). So the fused reduce gets no credit for the
  intermediate it stops writing and reading.
- For the weight gradient it scores 210, equal to the plain elementwise fuser.
  `burn-fusion/src/search/block.rs` takes a strictly higher score, so the first fuser in registry
  order wins, and that is elementwise.
- For `exp(x).sum` both score 0. A score of 0 is never taken.
- No upstream issue was found. Our checkout is newer than every commit touching these files.

**With the reduce credited (scratch probe only, `PROBE_CREDIT=1`):**
- Float32 runs as one `reduce_kernel_fused` per call, exact at both shapes.
- Bfloat16 still runs unfused: the casts end the block.

So CubeK's `ReduceArgs` hooks do carry this computation in one kernel. Burn's planner just doesn't
choose it. We don't use Burn's planner; the bridge uses `ReduceArgs` and `reduce_kernel_virtual`
directly.

### Device time (RTX 3080, ncu fixed clocks, µs per call)

`fused-reduction-timing-3080.json`, from `fused_reduction_timing.py`.

| Case | Triton | Burn unfused | Burn fused (probe) |
| --- | --- | --- | --- |
| float32 64×1024 | 3.6 | 11.5 | 29.8 |
| float32 8192×1280 | 120.9 (118.3 + 2.6) | 798.0 | 3426.3 |
| bfloat16 64×1024 | 3.1 | 17.9 | (unfused) |
| bfloat16 8192×1280 | 64.4 (61.7 + 2.7) | 986.2 | (unfused) |

Triton at 8192×1280 is Inductor's split reduction: a looped first stage, then a persistent second
stage over the partials.

**Why Burn is slow: no split along a strided reduction axis.** ncu launch shapes for float32,
from `ncu --metrics gpu__time_duration.sum,launch__grid_size,launch__block_size,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active`
on the program's `time` mode (last launch of each kernel):

| Kernel | Grid × block | Time (µs) | DRAM % | Warps active % |
| --- | --- | --- | --- | --- |
| reduce, 8192×1280 | 2 × 256 | 617 | 9 | 13 |
| fused reduce, 8192×1280 | 2 × 256 | 3424 | 3 | 11 |
| elementwise, 8192×1280 | 10240 × 256 | 181 | 92 | 84 |
| reduce, 64×1024 | 1 × 256 | 7.9 | 5 | 16 |
| fused reduce, 64×1024 | 1 × 256 | 29.6 | 2 | 17 |

- **The reduce launches far too few units.** With the reduction axis strided, CubeK's inferred
  blueprint gives each unit a vector of 4 columns over the whole reduction: 320 units for 1280
  columns, two cubes on a 68-SM GPU. Nothing splits the reduction axis.
- **Burn's fused read costs about 5.5× its plain read on top** (3424 against 617 µs). That is its general
  `fuse_on_read`, which goes through a reference layout per element.

### What this means for the bridge

- **The mechanism works, unchanged.** Burn's planner scoring is not our concern.
- **Inductor's split is required for column reductions.** We receive the two split kernels (the
  first stage has 40960 outputs on the 3080) and lower each through CubeK. Without the split,
  CubeK's inferred blueprint has nothing to spread across the GPU here. The split is in the "grey
  zone" the architecture consumes by default.
- **Whether CubeK should split such reductions itself** is a CubeK question, recorded for zah.10's
  work (CubeK offers in-band structures). This change doesn't add one.
- **Our replay's per-element cost is a risk.** Group 5 measures it against Triton per kernel.

## 2. Accuracy band (task 5.1)

**Setup.**
- The cases are `fused_reduction_reference.py`: the timing harness's `weight_gradient` at 64×1024
  and 8192×1280, in float32, float16 and bfloat16, normal inputs.
- Triton's references are recorded per GPU (`data/fused_reduction_triton-<gpu>.pt`). Inductor
  splits the 8192×1280 column sum 32 ways on the 3080 (stage 1 has 40960 outputs over 256 rows)
  and 64 ways on the 3090 (81920 outputs over 128 rows), so the comparison is made on the GPU the
  reference came from.
- Each run pins one fused routine on every kernel the coverage admits:
  `cubek_band ROUTINE --fused --gpu GPU`. Every case got its verdict from the pinned plan.
- Results: `fused-band-<routine>-<gpu>.json`. The verdicts are the same on both GPUs.

**Verdicts.** Every float16 and bfloat16 case is in band for every routine. Float32 mean error,
relative to Triton's:

| Routine | 64×1024 | 8192×1280 (3080 / 3090) |
| --- | --- | --- |
| `plane` | 0.994, in band | 0.81 / 0.90, in band |
| `cube_unit` | 1.033, **outside** | 0.78 / 0.91, in band |
| `unit` | 1.833, **outside** | 2.28 / 2.24, **outside** |

**Causes.** These were found from CubeK's inferred plans (`CUBECL_TORCH_FUSED_TRACE=1` prints
each launch's blueprint, cube count and vector sizes), Triton's TTGIR and PTX, and a CPU
emulation of both summation orders on the band's own inputs. The emulation reproduces each
measured mean error to three digits.

- **Triton, 64×1024:**
  - a `[32 × 64]` tile with layout `sizePerThread [4,1]`, `threadsPerWarp [8,4]`,
    `warpsPerCTA [1,8]`;
  - each thread holds 4 columns and rows `r` and `r+32`, and adds them in-thread with the
    second product contracted (`fma`, one rounding fewer);
  - a tree over 4 lanes and 8 warps finishes the sum.
- **`plane` (fixed).** The order is the same as Triton's: each lane holds rows `l` and `l+32`,
  then a plane tree. But CubeK guarded every read with a branch (`BoundChecks::Branch`) even
  though 64 rows divide evenly by 32 lanes. The branch's select sat between the read's last
  multiply and the accumulation, so NVRTC could not contract them. That cost 5% more error
  (emulated 4.82e-7 against 4.59e-7, measured 4.82e-7).
  - CubeK drops checks a shape doesn't need only at `AutotuneLevel::Full`, which its docs give
    for callers outside autotune. That fits the bridge: each launch is planned from its own static
    shape, and the blueprint is part of the kernel's identity.
  - The fused launch now passes `Full`, and `plane` runs `fma` like Triton.
- **`cube_unit`, 64×1024 (open).** The inferred blueprint gives each unit one element
  (`unit_elements: 1`, 256 shared accumulators for 64 rows), then a shared-memory tree. With no
  in-unit pair there is nothing to contract, so every add rounds the product separately.
- **`unit` (open).** Each unit sums its 4 columns over the whole reduction one row after another
  (64 rows, or 256 per split stage-1 output). Emulated 8.47e-7, measured 8.47e-7. Triton never
  sums more than 2 (64×1024) or 32 (stage 1, `R0_BLOCK` 8 over 256 rows) elements in sequence
  before a tree.

Both open cases are CubeK's summation order for these blueprints. Under the spec they are not
closed with a forced blueprint or an admission rule. They are recorded on bead zah.11.1.

## 3. Stage 3 qualification on CubeCL `51e73bf4` + CubeK `dcda23c6` tile-stack (2026-12-01)

Migrated `cubecl_torch` from pre-tile `ReduceArgs` / `reduce_kernel_virtual` to CubeK's tile-stack
`cubek-reduce` over `TileOperand` + `DestinationLaunch`, consuming `ReduceCandidate::list` and
`select.rs` generically with zero project-local routine catalogs (`migrate/cubecl-cubek-tile-reduce`).
Qualification harness: `cubecl_torch/testing/stage3_qualify.py`.

### 3.1 Unmodified tile-stack baseline vs post-fix accuracy bands (RTX 3080 & RTX 3090)

Every distinct prepared non-atomic configuration (`14` unmodified → `18` after adding `planes=16`;
6 `hypercube-atomic-reduce` held out by policy) was qualified independently per stage for fused
`weight_gradient` (6 cases: `{f32, f16, bf16} × {64×1024, 8192×1280}`) and across 20 plain
`row_sum` cases (`64×31`, `7×2049`, `300×4096`, `2048×4099`, `2048×8192`, `256×32768`, normal &
offset, `{f32, f16, bf16}`).

- **Unmodified tile-stack findings (RTX 3080, `stage3-band-{fused,plain}-3080.json`):**
  - All 16-bit (`f16`/`bf16`) plain and fused cases passed `14/14` candidates (`ratio = 1.0`).
  - `wgrad-f32-64x1024`: `cube-staged planes=4` (`cubek_selected`) passed (`0.9874`); `planes=8`
    failed (`1.0519`) due to sequential `for plane in 0..8` in `merged_partials`.
  - `wgrad-f32-8192x1280` Stage 0 (`40960×256`): `cube-staged` (`0.820–0.874`) and `hypercube`
    (`0.793–0.831`) passed, but `select.rs` (`unit_keeps_up` unconditionally `true` for `BATCH`)
    picked `unit-direct-reduce` (`2.1899` FAIL, `9.8%` warp occupancy, `2.42×` slower on bf16).
  - Plain `f32` long & offset rows: `0/14` passed `offset` (`300×4096` 1.20×, `2048×4099` 1.37×,
    `2048×8192` 1.19–1.29×, `256×32768` 1.11–1.57×) and `0/14` passed `2048×4099-normal` /
    `2048×8192-normal`.
- **Post-fix verdicts under CubeK's zero-tuning `select.rs` rule (`stage3-band-{fused,plain}-{3080,3090}-post.json`):**
  - After applying the upstream fixes recorded in `sources/NOTES.md` (pairwise `Monoid::reduce`,
    lanes-first `across_row`, balanced plane-0 shuffle/pairwise trees, `planes=16`, 4-acc
    unvectorized `UnitStrided`, cooperative plane-0 hypercube merge, and `select.rs` fixes):
  - **RTX 3080:** **6/6 fused cases PASS end-to-end** (`wgrad-f32-64x1024` `0.994`,
    `wgrad-f32-8192x1280` `0.8086`, all 16-bit `1.000`) and **20/20 plain cases PASS**
    (`64×31` `0.998`/`0.977`, `7×2049` `0.900`/`0.973`, `300×4096` `0.987`/`1.006`,
    `2048×4099` `0.986`/`1.026`, `2048×8192` `0.982`/`0.986`, `256×32768` `1.056`/`1.013`,
    all 16-bit `1.000`).
  - **RTX 3090 confirmation:** **6/6 fused cases PASS end-to-end** (`wgrad-f32-64x1024` `0.994`,
    `wgrad-f32-8192x1280` `0.8986` on 64-split, all 16-bit `1.000`) and **10/10 confirmed plain
    cases PASS** (identical ratios).

### 3.2 Timing: kernel-only (`ncu`), complete device (CUPTI), warm host, and cold first call

Measurements from `stage3-timing-{fused,plain}-{3080,3090}-post.json` comparing Inductor+Triton,
legacy `native_default` (first-use autotuning), and CubeK's zero-tuning `select.rs` rule (`cubek_rule`).
All `cubek_rule` runs below require `0.0 µs` workspace memset.

#### Fused RMSNorm `weight_gradient`

| Case | GPU | Triton `ncu` / comp (µs) | `native_default` `ncu` (µs) | `cubek_rule` `ncu` (µs) | vs Triton | `cubek_rule` comp (µs) | Warm host: Triton / CubeK (µs) | Cold 1st call: Triton / native / CubeK (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f32 64×1024` | 3080 | 3.78 / 2.12 | 4.32 | **4.06** | **1.08×** | 2.32 | 102 / 315 | 627 / 2726 / **1512** |
| `f32 8192×1280` | 3080 | 121.63 / 119.62 | 234.02 | **125.15** | **1.03×** | 123.15 | 213 / 479 | 590 / 7796 / **1522** |
| `bf16 64×1024` | 3080 | 3.52 / 2.18 | 4.03 | **3.62** | **1.03×** | 2.23 | 158 / 298 | 591 / 2924 / **1459** |
| `bf16 8192×1280` | 3080 | 63.81 / 62.20 | 237.47 | **67.01** | **1.05×** | 65.02 | 121 / 524 | 592 / 7693 / **1608** |
| `f32 64×1024` | 3090 | 3.74 / 2.11 | 4.19 | **4.03** | **1.08×** | 2.31 | 105 / 303 | 610 / 2439 / **1369** |
| `f32 8192×1280` | 3090 | 100.03 / 98.32 | 195.97 | **103.94** | **1.04×** | 102.15 | 158 / 524 | 597 / 6905 / **1610** |
| `bf16 64×1024` | 3090 | 3.58 / 2.20 | 4.16 | **3.74** | **1.04×** | 2.25 | 166 / 306 | 589 / 3073 / **1452** |
| `bf16 8192×1280` | 3090 | 53.98 / 51.63 | 200.64 | **56.42** | **1.05×** | 54.72 | 119 / 481 | 597 / 7177 / **1649** |

**Per-lane vs vector-typed replay decision (design 6):** Hoisting outer-axis coordinate decoding once
per vector line using `u32` unsigned `UDivOp`/`URemOp` in `fusion.rs` (`CoordMapping::decode_line_lanes`)
keeps per-lane replay emission while achieving `93.5%` DRAM throughput on `f32 8192×1280` (`1.03×`
Triton) and `89.5%` on `bf16 8192×1280` (`1.05×` Triton, Stage 1 regs `40` vs `62` before). Full
vector-typed IR replay is not needed for Triton parity. Caching parsed `FusedBody` in Rust
(`FUSED_CACHE`) and pre-encoded JSON in `FusedKernel` halved warm fused host dispatch (`573–1113 µs`
→ `298–524 µs`). Remaining host overhead vs Triton (`~180–260 µs` shared with `AutotunedKernel`)
is tracked on bead `17v`.

#### Plain `row_sum`

| Case | GPU | Triton `ncu` / comp (µs) | `native_default` `ncu` (µs) | `cubek_rule` `ncu` (µs) | vs Triton | `cubek_rule` comp (µs) | Cold 1st call: Triton / native / CubeK (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `f32 64×31` | 3080 | 2.62 / 1.39 | 2.59 | **2.82** | **1.07×** | 1.62 | 608 / 2187 / **1486** |
| `f32 7×2049` | 3080 | 2.91 / 1.71 | 3.81 | **3.10** | **1.07×** | 1.94 | 575 / 1606 / **1507** |
| `f32 300×4096` | 3080 | 9.60 / 5.62 | 10.66 | **10.11** | **1.05×** | 4.85 | 573 / 1612 / **1492** |
| `f32 2048×4099` | 3080 | 49.47 / 48.47 | 50.91 | **50.46** | **1.02×** | 48.88 | 584 / 1751 / **1500** |
| `f32 2048×8192` | 3080 | 95.23 / 94.07 | 97.12 | **96.26** | **1.01×** | 94.92 | 605 / 1910 / **1490** |
| `f32 256×32768` | 3080 | 49.25 / 48.36 | 50.88 | **51.58** | **1.05×** | 49.67 | 572 / 1719 / **1481** |
| `bf16 300×4096` | 3080 | 6.37 / 3.37 | 6.62 | **6.50** | **1.02×** | 3.84 | 595 / 3226 / **1520** |
| `bf16 2048×8192` | 3080 | 49.09 / 48.14 | 50.21 | **50.02** | **1.02×** | 48.77 | 586 / 4246 / **1582** |
| `f32 2048×4099` | 3090 | 40.74 / 39.70 | 42.37 | **41.44** | **1.02×** | 40.11 | 573 / 1652 / **1326** |
| `f32 2048×8192` | 3090 | 77.92 / 76.74 | 79.81 | **78.78** | **1.01×** | 77.50 | 590 / 1823 / **1334** |
| `f32 256×32768` | 3090 | 41.09 / 39.82 | 42.62 | **41.82** | **1.02×** | 41.78 | 566 / 1704 / **1353** |
| `bf16 300×4096` | 3090 | 5.70 / 4.28 | 6.18 | **5.86** | **1.03×** | 3.59 | 598 / 3069 / **1334** |
| `bf16 2048×8192` | 3090 | 40.51 / 39.41 | 41.34 | **41.34** | **1.02×** | 40.06 | 570 / 3849 / **1398** |

### 3.3 Dynamic-shape legality & selection cache, matched scoreboard, and test accounting

- **Dynamic-shape cache resolution:** Static plain/fused reductions admit the concrete opaque
  `cubek_selected` name (`len(plans) == 1` → zero-tuning `tuning_bypass`). Dynamic-shape plain
  `CUBEK_REDUCE` admits the `CUBEK_RULE` sentinel so `AutotunedKernel._legality` never aliases a
  shape-specific routine across dynamic shapes; `BridgedKernel._launch` resolves `select.rs` per
  runtime `(rows, cols)` (LRU-cached) and allocates workspace dynamically when hypercube is picked.
  Verified by `test_dynamic_shape_cubek_rule_resolves_per_shape_without_cache_aliasing`.
- **Matched scoreboard coverage (RTX 3090, `--on-reject record` vs `multi-output-inventory`):**
  - `anima`: 1 region, 0 graph breaks, identical 7 rejection reasons (`status=ok`, `GIL=off`).
  - `sdxl`: 18 regions, 0 graph breaks, identical 13 rejection reasons (`status=ok`, `GIL=off`).
  - `optimizer`: 5 regions (3 CubeCL, 2 rejected on `effects`), identical `3.1e-06` output relative
    error, 7 reduction kernels executed through CubeK, cold first-step dropped **99.5 s → 81.9 s**.
- **Test delta accounting (Stage 0 `635 passed` → Stage 3):**
  - Retired `test_tile_legality.py` and `test_tile_route.py` (~60 legacy `tile_row_sum` tests).
  - Consolidated old hardcoded per-blueprint parametrized tests in `test_bridge.py` /
    `test_cubek_legality.py` into generic candidate-enumeration loops covering all distinct prepared
    non-atomic candidates.
  - Added 5 `ReduceWorkspace` lifecycle contract tests (self-reset, async back-to-back, concurrent
    streams, PyTorch allocator accounting, repeated CUDA graph replay), `test_cubek_legality`
    generic layer & static/dynamic tests, `test_fused_reduce_selection` zero-tuning tests, and
    `test_dynamic_shape_cubek_rule_resolves_per_shape_without_cache_aliasing`.

### 3.4 Pre-merge breadth, reproducibility, non-RMSNorm fusion, and ecosystem validation (2026-12-01)

- **Full plain `row_sum` reference corpus (`stage3-band-plain-full40-3080.json`):** **40/40 PASS**
  across the complete `welford_reference` `row_sum` corpus (`float32`, `float16`, `bfloat16`; normal
  and offset data; `64×31` selects `planes=4`, all `≥ 2048` select `planes=16`, all `bridge_launches > 0`).
  Verified the 5 FP16 `offset` cases that report `mean_ratio: NaN` (`2048×8192`, `4096×2048`,
  `2048×4099`, `300×4096`, `7×2049`): true fp64 row sums (`2.05×10⁶–8.19×10⁶`) overflow IEEE-754
  float16 max (`65504`), and live GPU output inspection confirms **100% exact nonfinite
  classification match** between Triton and CubeK (`pos_inf` on every row: `4096/4096`, `8192/8192`,
  `4096/4096`, `2400/2400`, `56/56`; `0` `neg_inf`, `0` `nan`, `0` `finite`; while `64×31` stays
  finite at `31016.5` and matches `512/512`). Follow-up filed on bead `86c` for shared
  qualification infrastructure (`welford_band` / `stage3_qualify`) to verify exact nonfinite
  sign/kind instead of conflating both-nonfinite errors as ties and to emit strict JSON without
  `NaN`/`Infinity`.
- **All four routine families & selection boundaries (`stage3-band-families-3080.json`,
  `stage3-timing-families-3080-post.json`, `stage3-timing-hypercube-3080.json`):**
  - Initial 4-family sweep exposed two real CubeK deficiencies: (1) `UnitDirectReduceMicrokernel`
    (`unit/base.rs`) failed float32 band (`131072×32` `1.11×`, `8192×64` `1.28×`) due to serial
    per-line accumulation; adding pairwise oct-tree accumulation for single-slot non-indexed
    `Values` carriers flipped all 4 float32 cases to **PASS** (`1.0037` / `1.0007` / `0.9975` /
    `1.0086`) with no speed regression (`1.05–1.08×` Triton). (2) `MIN_HYPERCUBE_EXTENT = 8192`
    double-split Inductor's 8192-wide split stages and paid `~2.05 µs` workspace zeroing; raising
    `MIN_HYPERCUBE_EXTENT` to the measured crossover `32_768` dropped split long shapes
    (`4×16384`, `1×65536`, `4×32768`, `16×16384`, `bf16 4×32768`, `bf16 1×131072`) by ~30% to
    **`1.00–1.03×` Triton**.
  - Final 4-family accuracy band (`stage3-band-families-3080.json`, spying actual executed
    `executed_candidates`): **44/44 PASS** across every live executed routine family —
    `unit-direct-reduce` (**6/6**), `plane-shuffle-reduce` (**8/8**), single-stage
    `cube-staged-reduce` `planes=4/8/16` boundaries (**10/10**), Inductor 2-stage
    `split:cube-staged-reduce+cube-staged-reduce` (**8/8**), and live `hypercube-last-arrival-reduce`
    under `split_reductions=False` (**12/12**, e.g. `1×131072-nosplit-normal` `0.7971×` Triton error).
  - Final 4-family timing (RTX 3080, verified execution, zero `execution_mismatch`):
    - `stage3-timing-families-3080-post.json` (13 default `split_reductions=True` shapes):
      `UnitDirect` `1.05–1.08×` (`8192×64` `0.97×` complete-device), `PlaneShuffle` (`4096×256`)
      `1.02×`, Inductor split long shapes `1.00–1.03×`, single-block `1×8192` `1.21×` (`3.94` vs
      `3.26 µs`, beating `native_default` `4.61 µs`).
    - `stage3-timing-hypercube-3080.json` (6 live `HypercubeLastArrival` `-nosplit` shapes,
      including `~2.05 µs` workspace zeroing): `f32 1×32768` `1.16×` (`1.12×` comp), `f32 1×65536`
      **`0.84×` (`0.72×` comp)**, `f32 4×65536` **`0.97×` (`0.78×` comp)**, `f32 1×131072`
      **`0.56×` (`0.43×` comp)**, `bf16 1×65536` `1.13×` (`1.09×` comp), `bf16 4×65536` `1.20×`
      (`1.15×` comp).
- **Dynamic-shape 4-family transitions:** `test_dynamic_shape_cubek_rule_resolves_per_shape_without_cache_aliasing`
  exercises ONE dynamic `AutotunedKernel` transitioning live across `CubeStaged (planes=4)` →
  `CubeStaged (planes=8)` → `CubeStaged (planes=16)` → `PlaneShuffle` → `UnitDirect` →
  `HypercubeLastArrival` → `CubeStaged (planes=4)` plus unaligned native fallback.
- **Varied non-RMSNorm fused prologues & epilogues (`stage3-varied-fused-3080.json` +
  `test_varied_non_rmsnorm_fused_prologues_and_epilogues`):** **9/9** varied non-RMSNorm fused
  patterns permanently covered in pytest (3-input affine, MSE col-split, SiLU prologue, row+col
  broadcast prologue + scale/bias/bf16 cast epilogue, `rsqrt` epilogue, 3D middle-axis, 3D
  multi-axis split, mixed bf16+f32, odd-shape `67×1027`). The 7 workloads benchmarked against live
  Triton on RTX 3080 (`stage3-varied-fused-3080.json`) achieved **`0.59–1.15×` Triton**
  (`silu_mul_row_f32` `0.59×`, `affine_3in_row_f32` `1.03×`, `mse_col_split_f32` `1.04×`,
  `3d_mid_axis_f32` `1.05×`, `3d_multi_axis_f32` `1.07×`, `rsqrt_epilogue_f32` `1.14×`,
  `bcast_pro_epi_cast_bf16` `1.15×`; `err_ratio` `0.57–1.04`).
- **Reproducible timing harness (`stage3_qualify.py`):** `native_default` explicitly withdraws
  `legality.cubek_candidates` (`__native_only__`); `ncu` workers verify `bridge_launches`,
  `chosen_stages`, and non-empty `launches` (failing with `execution_mismatch` if `__EXEC_META__`
  is missing or misrouted), while CUPTI workers verify `bridge_launches`, `chosen_stages`, and
  observed `cuda_kernel_names`.
- **Ecosystem non-Sum CUDA tests (`cuda-cpp`):** `cubek-microkernel` reduce **680/680 PASS**,
  `cubek-reduce` integration **835/835 PASS** (`Sum`, `Mean`, `IntMean`, `Prod`, `Max`/`Min`/`NaN`,
  `MaxAbs`, `Any`/`All`, `ArgMax`/`ArgMin`, `TopK`/`ArgTopK`, strided/matrix/empty outputs);
  `cubecl-tile` **68/69 PASS** (1 pre-existing upstream `cuda-cpp` partial-warp 17-thread polyfill
  issue in `a_plane_keeps_nan_whole_or_partly_launched`).
- **Explicitly open follow-on beads:**
  - Candidate-level gaps (outside selected `cubek_rule`): `zah.7` (non-selected float32 accuracy on
    long rows; atomic fp32 held out), `zah.9` (`N=1` odd-extent scalar loads, `1×8192` single-block,
    `HypercubeLastArrival` ~2 µs workspace zeroing), `zah.11.1` (non-selected fused `BATCH` accuracy).
  - Compilation & host overhead vs Triton: `zah.11` (cold first-call `1.2–1.9 s` vs Triton `0.58–0.74 s`,
    plus non-sum/pointwise/broadcasted-row kernels) and `17v` (warm host dispatch `260–585 µs` vs
    Triton `93–186 µs`).
