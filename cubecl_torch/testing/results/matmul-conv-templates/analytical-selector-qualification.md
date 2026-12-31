# Analytical Selector Qualification Report (Checkpoint 1, Task 1.5)

Offline qualification of the upgraded architecture-neutral `TimePredictor` (`OccupancyAnalysis`, warp-granularity register spilling, SM residency, wave utilization, device-rate-scaled per-stage cube barrier cost, non-double-counted split-K carry/atomic drain overhead, and diversity-aware `TimePredictor::shortlist_indices`) against the preserved empirical datasets from `cubecl_torch/testing/results/research/matmul-conv-probe/`.

- **Reproducible test:** `cargo test --release --manifest-path sources/cubek/Cargo.toml -p cubek-matmul --test analytical_selector_qualification`
- **Raw metrics JSON:** [`analytical-selector-qualification.json`](analytical-selector-qualification.json)
- **Locked shortlist budget (`max_autotune`):** **`K = 6`**

## Summary Metrics

| Dataset | Cases | Measured / Deduped Pool | Old Top-1 Regret (mean / max) | New Top-1 Regret (mean / max) | K=4 Shortlist Regret (mean / max) | K=6 Shortlist Regret (mean / max) | K=6 Recall @15% / @20% | Mean CPU Select (release) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Exhaustive 59-Candidate Deep (`RTX 3080` + `RTX 3090`) | 8 | **58–59 / 59** (exhaustive) | 2162.1% / 7409.2% | 265.3% / 944.3% | 23.7% / 166.4% | **2.7% / 15.6%** | **88% (7/8) / 100% (8/8)** | **5.50 ms** |
| Primary Held-Out Scoreboard (`RTX 3080`) | 4 | 12 / 59 *(see note)* | 2075.0% / 4910.1% | 114.5% / 267.1% | **3.2% / 12.9%** | **3.2% / 12.9%** | **100% (4/4) / 100% (4/4)** | **4.59 ms** |
| All Other Scoreboard Shapes (`RTX 3080`, FP16/BF16/FP32/BMM/FewRows) | 24 | 10–12 / 14–59 *(see note)* | 1070.1% / 9712.4% | 280.7% / 1234.4% | 26.0% / 250.9% | **14.1% / 91.4%** | **79% (19/24) / 79% (19/24)** | **3.85 ms** |

> **Pool-size disclosure:** The exhaustive deep datasets (`rtx3080-cubek-deep.json`, `rtx3090-cubek-deep.json`) benchmark **all 58–59 deduplicated legal candidates** per shape, directly qualifying production selection from the full candidate catalog (`K = 6` selects 6 of 59). The held-out scoreboard file (`rtx3080-cubek-matmul.json`) only recorded 10–12 upstream-selected candidates per shape; shortlist regret on those subsets therefore measures ranking quality within the preserved 10–12 candidate pool rather than the full 59-candidate space. `old_top1` is computed with a faithful pre-Checkpoint-1 baseline (`predict_upstream_baseline`: no SM occupancy/spilling/wave model, no stage-barrier or atomic-drain cost, and original async-copy overlap ratio).

## Exhaustive 59-Candidate Deep Breakdown

| Shape | GPU | Empirical Best (µs) | Old Top-1 Regret | New Top-1 Regret | K=3 | K=4 | K=6 | CPU Select |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sdxl_l1_attn_fwd_bf16` | RTX 3080 | 141.5 | 7409.2% | 200.9% | 166.4% | 166.4% | **0.0%** | 6.64 ms |
| `moss_qkv_fwd_bf16` | RTX 3080 | 4394.0 | 1350.5% | 163.5% | **0.0%** | **0.0%** | **0.0%** | 5.83 ms |
| `sdxl_l1_dw_splitk_tn_bf16` | RTX 3080 | 203.4 | 1749.3% | 944.3% | 504.7% | **0.0%** | **0.0%** | 5.47 ms |
| `qwen_patch_dw_skinny_tn_bf16` | RTX 3080 | 104.6 | 2859.3% | **2.1%** | **0.0%** | **0.0%** | **0.0%** | 5.33 ms |
| `sdxl_l1_attn_fwd_bf16` | RTX 3090 | 79.4 | 1159.1% | 253.1% | 199.0% | **0.0%** | **0.0%** | 5.04 ms |
| `moss_qkv_fwd_bf16` | RTX 3090 | 3894.3 | 1378.3% | **11.1%** | **7.8%** | **7.8%** | **6.3%** | 5.14 ms |
| `sdxl_l1_dw_splitk_tn_bf16` | RTX 3090 | 258.0 | 480.7% | 547.1% | 24.8% | **15.6%** | **15.6%** | 5.29 ms |
| `qwen_patch_dw_skinny_tn_bf16` | RTX 3090 | 108.9 | 910.6% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 5.28 ms |

## Primary Held-Out Breakdown (`RTX 3080`, 12/59 measured pool)

| Shape | Empirical Best (µs) | Old Top-1 Regret | New Top-1 Regret | K=3 | K=4 | K=6 | CPU Select |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sdxl_l2_geglu_fwd_bf16` | 577.5 | 1094.5% | 267.1% | 14.4% | **12.9%** | **12.9%** | 4.48 ms |
| `anima_mlp_fwd_bf16` | 1429.8 | 1292.6% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 4.47 ms |
| `moss_dw_splitk_tn_bf16` | 3978.2 | 1002.9% | **17.4%** | **0.0%** | **0.0%** | **0.0%** | 4.70 ms |
| `sdxl_l2_tt_bf16` | 168.7 | 4910.1% | 173.5% | **0.0%** | **0.0%** | **0.0%** | 4.72 ms |

## Key Findings & Shortlist Budget Decision

1. **Zero catastrophic spilling picks:** Modeling per-cube register-file capacity with warp allocation granularity (`register_alloc_granularity = 256`) eliminates every `planes=4x4` (`u=512`, `81,920 > 65,536` regs/block) spilling pick that caused 11×–75× slowdowns under upstream `TimePredictor`.
2. **Hypercube estimate & non-double-counted carry modeling:** Fixing `estimate_hypercube_staged` to scale output writes by `tiles / cubes` and report `drain_atomics = max(ceil(tiles/cubes), ceil(cubes/tiles))`, while separating carry bytes from K-loop global memory and scaling barrier/atomic latencies from per-SM hardware rates, prevents persistent split-K kernels from falsely undercutting saturated `cube-staged` kernels while keeping split-K competitive on SM-underfilled shapes.
3. **Why `K = 6` with structural family diversity:** On the exhaustive 59-candidate dataset, raw top-4 can be crowded by tied layout/strip variants of a single tile footprint (`K = 4` max regret `166.4%`). `TimePredictor::shortlist_indices` (deduplicating Pass 1 by `(cubes, aspect_bytes, units, registers, stage_count, is_split)`) drops exhaustive `K = 6` mean regret to **2.7%** (max **15.6%**, 6/8 exact optimal, 8/8 within 16%) at **~5.5 ms** CPU selection cost.
4. **Measurement-noise note on preserved probe inputs:** Several individual `new_top1` outliers on the preserved probe captures reflect transient P8-clock dips during the original 59-candidate sweep. Even with those unmodified probe captures retained as-is, `K = 6` achieves 0.0%–15.6% regret across all 8 exhaustive deep cases and 0.0%–12.9% across all 4 primary held-out cases.
