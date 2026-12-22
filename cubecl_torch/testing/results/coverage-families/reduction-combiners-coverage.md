# Reduction Combiners Coverage Qualification (`4x9.18`, `4x9.9`, `4x9.8`)

- **OpenSpec change:** `reduction-combiners-coverage` (archived at `openspec/changes/archive/2026-12-22-reduction-combiners-coverage`)
- **Beads resolved:**
  - `pytortch-backend-experiments-4x9.18` — Integer and bool `sum`/`max`/`min` reductions (CosyVoice3 label counts/lengths, narrow-int wrapping, `bool` `sum`/`max`/`min`)
  - `pytortch-backend-experiments-4x9.9` — `any`, `prod`, and `xor_sum` reductions (`GradScaler`/`isfinite`, `torch.all` via `~any(~x)`, independent floating-point `prod` qualification domain)
  - `pytortch-backend-experiments-4x9.8` — `argmax`, `argmin`, `argmax_value`, `argmin_value`, `argmax_with_value`, `argmin_with_value` (heterogeneous value+index accumulators, single-pass `max(dim)`/`min(dim)`)
- **Structured qualification record:** [`reduction-combiners-coverage.json`](reduction-combiners-coverage.json)
  - Contains exact environment/revisions, gate records, known exceptions (`ddu`, `gii`, `psp`), **raw 5-round paired CUPTI captures** for the post-review sub-16B strided column selector audit, and **summary-only medians** for the historical CP2/CP3 26-case campaign (the original scratch scripts wrote per-case medians without individual round arrays or variability spreads).
- **Subtree & fork revisions (pinned on CubeCL `77de845e0` / CubeK `c11c732d5`):**
  - Fork `main` at CP4: `Enferlain/cubecl` @ `db71236ee1557ad267a43c8d074d903ae8a0d257`, `Enferlain/cubek` @ `b19cb33bf812fb4919f0b6fc64f3779f3070efd9`
  - Post-review 1/5 subtree trees (`b4351fdae`, pending final post-review fork push): `sources/cubecl` tree `ac9ff306bdb0c26ac2f16edb8fd910b1e82a5e93`, `sources/cubek` tree `1efcb9d497c30b23d75cfababf6228458b0247c8`

## Architectural & Semantic Contracts Verified

1. **UB-free two's-complement modular integer arithmetic (F01):**
   - Signed integer `sum`/`prod` reinterpret through same-width unsigned integers (`ReinterpretCastOp`) in both `cubecl-tile::algebra::Carrier` (`wrapping_add`/`wrapping_mul` + butterfly XOR `across_plane_butterfly`) and `cubecl_torch/native/src/reduction/combiner.rs` (`semantic::wrapping` + butterfly XOR).
   - Verified across private accumulation, vector folding, plane shuffles (including `promotes_int!` for `i8`/`i16`/`u8` in `cubecl-cpp`), shared-memory trees, `COMPOSED_REDUCE`, `FUSED_REDUCE`, and split reductions, including non-absorbing odd-only overflowing modular `Prod` fixtures across all 5 integer widths and full `{Unit, CubeGroups, Plane, Cube} × {HeldRow, Streaming}` topology coverage.
2. **Validity-aware `arg*` padding, ties, signed zeros, and NaNs (F02 & F05):**
   - Both `cubecl-tile::Indexed` (`u32::MAX` sentinel) and native `arg_combine` (`i64::MAX` sentinel) check lane validity ahead of value comparisons alongside full `(val_identity, sentinel)` initialization, and use descending butterfly XOR + leader broadcast.
   - Verified across ragged extents `1..4096`, negative-only `argmax`, positive-only `argmin`, type-bound `iN::MIN`/`iN::MAX`/`±inf`, lowest-index ties, `[-0.0, +0.0]` vs `[+0.0, -0.0]` exact value sign bits, and first-`NaN` indices across all 10 dtypes — including exact encoded NaN sign + payload bits on `f32`/`f64` across composed, fused, and forced native plans (`tuning.compare` enforces exact encoded bits for directly stored FP32/FP64 indexed winning values; `f16`/`bf16` NaN canonicalization remains tracked under open bead `ddu`).
   - Native schema-3 validation enforces exact lossless source-to-value-accumulator mapping (`f16|bf16|f32 -> f32`, `f64 -> f64`, exact integer/bool widths) and requires component-0 `semantic_dtype` to match `source_dtype`.
3. **Physical padding vs semantic masks vs empty reductions (F03):**
   - `ReduceOperation::edge_monoid()` pads `All` (`bool` `prod`/`min`) with `1` and `Any` (`bool` `any`/`sum`/`max`) with `0`.
   - `ReducePlanner::check_operation_accumulator` declines floating-point `BitXor` accumulators in both standalone `plan_admission` and composed preparation.
   - `compiler/binding.py` enforces `min=1` on `reduction_extent` (`LaunchContractError`) for `max`/`min`/`welford_*`/all 6 `arg*` types while preserving `min=0` identity outputs for `sum`/`prod`/`any`/`xor_sum`.
4. **Independent floating-point `prod` qualification domain & output-specific guards (F04):**
   - Direct floating-point `prod` outputs (`legality.direct_fp_prod_output`) are excluded from FP32 `sum`'s relaxed `reduction_policy.py::qualified_for_runtime` guard and use `FP_PROD_GUARD_VERSION` (`fp-prod-elementwise-v1`) with product-specific `prod_tolerances(dtype)` (`atol = max(4 * smallest_subnormal, tiny * rtol)`, rejecting `1e-8 -> +0.0` while preserving subnormal/underflow rounding), exact NaN/inf classes, and exact non-NaN sign bits.
   - Computed consumers (`prod(x) - 1`, `exp(amax(x))`) and mixed reduction domains (`welford + prod`, `sum + prod`) are distinguished from direct reduction outputs via `FP_PROD_CONSUMER_GUARD_VERSION` and `EXACT_CONSUMER_GUARD_VERSION`, avoiding both false signbit rejections after subtraction and leakage into Welford's `0.01 * scale` or `qualified_for_runtime`'s `2.0` guard.
   - Qualified against an **independent 80-digit `decimal.Decimal` reference** for bounded well-conditioned finite products, explicit exceptional classifications (`0*inf`, `NaN`, `-0.0`, overflow/underflow), and reassociation-sensitive `2^100, 2^100, 2^-100, 2^-100` rows (exact `1.0` in `float64`, valid positive/NaN reassociation outcomes in `float32`), asserting actual selected physical realizations (`cubek_composed_reduce`, `cubek_fused_reduce`, native, and 2-stage split).
5. **Single-pass `max(dim)`/`min(dim)` lowering & resource accounting:**
   - Scoped `_install_arg_with_value` ContextVar hook in `backend.py` mirrors `_install_two_step_variance` so non-`bool` `max(dim)`/`min(dim)` emit a single deduplicated `argmax_with_value`/`argmin_with_value` reduction op (`bool` stays on `(amax/amin, argmax/argmin)`).
   - `launcher.c` shared-memory guard updated to `56 * units` (cap `49152` B), matching the exact worst-case 4-reduction mix (`welford(f64)` 24 B + `argmax(i64)` 16 B + `welford(f32)` 12 B + `sum(i32)` 4 B = `56 B/unit`). Verified on GPU via `shared_tree_reduction_baseline` at 256 units (`256 × 56 = 14,336 B = 14 KiB`, exceeding the old `36 B/unit` = `9,216 B` guard) and `plane_shared` at 512 units (`16` planes × `56 B = 896 B` per-plane scratch).
   - 2-tuple `(value, logical_index)` `arg*` (`4z8.7`) and unsplit `arg*` extents `> 1_048_576` remain cleanly refused with named errors.

## Performance Fixes Discovered & Resolved Inside Scope

1. **Vectorized `bool` loads/stores (`cubecl_torch/native/src/replay.rs`):** Reinterpreting `bool*` through `uint8` vector pointers + `!= 0u8` cut `bool_any_rows` (`7.73 -> 4.78 µs`, `0.761×` Triton) and `bool_all_rows` (`7.74 -> 4.78 µs`, `0.652×` Triton) on RTX 3080.
2. **Strided column routing via CubeK `FUSED_REDUCE` (`bridge/src/fused.rs`, `inductor/legality.py`):** Routing strided column reductions across `sum`/`prod`/`max`/`min`/`any`/`xor_sum`/`argmax`/`argmin` to `cubek-reduce` cut `int64_sum_cols` from `54.29 -> 28.26 µs` (`1.047×` Triton).
3. **Sub-16B strided column `preferred_cube_staged` sizing (`sources/cubek/crates/cubek-reduce/src/kernels/select.rs`):** `ncu` on `f32_argmax_cols (1024×2048)` showed `planes=8` with `lane_count=2` (capped by `i64` index output, `8 B/thread`) starved DRAM at `48.2%` SOL (`28.13 µs`), whereas `planes=16` reached `66.8%` DRAM SOL (`17.92 µs`). Selecting `planes=16` for `lines_along == BATCH` when `extent >= 256 && lane_count * input.size() < 16` cut `f32_argmax_cols` from `25.49 -> 16.78 µs` (`0.926×` Triton) on RTX 3080 and `26.03 -> 16.40 µs` (`0.929×` Triton) on RTX 3090.

### Post-Review Non-Indexed Audit of the Sub-16B Strided Column Rule (Raw 5-Round Paired CUPTI)

- **Unchanged domains (`planes=8` preserved):** All 16B-aligned same-width column reductions (`f32`, `bf16`, `f16`, `f64`, `i64`, `i8` wrap at `1024×2048`), plus promoting `FUSED_REDUCE` integer reductions (`i32->i64`, `i8->i64` at `1024×2048`, where `DestinationLaunch` promotes in the prologue so input width is 16 B and `planes=8` remains faster: `16.17 vs 17.24 µs` and `7.73 vs 8.64 µs`).
- **Changed non-indexed domains (`planes=8 -> planes=16`, 10/10 faster with zero regressions and passing correctness checks; full per-round arrays in JSON):**

| Non-Indexed Case (`dim=0`) | RTX 3080 `p8` → `p16` (µs) | 3080 `p16/p8` | RTX 3090 `p8` → `p16` (µs) | 3090 `p16/p8` |
| --- | ---: | ---: | ---: | ---: |
| `f32_odd` (`1024×2049`, `4 B/lane`) | `43.88 → 24.22` | **`0.552×`** | `46.31 → 24.93` | **`0.538×`** |
| `f32_even2` (`1024×2050`, `8 B/lane`) | `25.17 → 16.53` | **`0.657×`** | — | — |
| `f32_narrow` (`1024×255`, `4 B/lane`) | `23.46 → 12.69` | **`0.541×`** | — | — |
| `bf16_odd` (`1024×2049`, `2 B/lane`) | `25.94 → 14.88` | **`0.574×`** | — | — |
| `bf16_even2` (`1024×2050`, `4 B/lane`) | `24.17 → 13.31` | **`0.550×`** | — | — |
| `f16_to_f32` (`1024×2048`, `8 B/lane`) | `13.19 → 7.82` | **`0.593×`** | — | — |
| `f64_odd` (`1024×1025`, `8 B/lane`) | `26.85 → 17.29` | **`0.644×`** | `25.79 → 15.82` | **`0.614×`** |
| `f32_edge` (`256×2049`, `4 B/lane`) | `7.51 → 4.73` | **`0.630×`** | — | — |
| `f32_edge` (`256×255`, `4 B/lane`) | `7.36 → 4.57` | **`0.621×`** | `7.52 → 4.67` | **`0.621×`** |
| `f64_edge` (`256×1025`, `8 B/lane`) | `4.87 → 3.81` | **`0.782×`** | — | — |

## Historical CP2/CP3 Dual-GPU Timing Summaries (Summary-Only Medians, 3 Alternating Rounds)

> **Evidence provenance note:** The tables below are **summary-only medians** recorded during CP2/CP3 from 3 alternating CubeCL vs Inductor+Triton CUPTI rounds (`40` measured iterations after `10` warmup iterations + `4096×4096` GEMM clock warmup). Individual round arrays and variability spreads were not persisted by the original scratch scripts; median ratios span `0.612×–1.047×` on RTX 3080 and `0.636×–1.075×` on RTX 3090.

### Checkpoint 2: Integer/Bool `sum`/`max`/`min`, `any`, `prod`, `xor_sum` (`4x9.18`, `4x9.9`)

| Case | CubeK Plan | RTX 3080 (C / T µs) | 3080 Ratio | RTX 3090 (C / T µs) | 3090 Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| `int64_sum_rows` (`2048×1024`) | `composed:cube-held p=8` | `25.07 / 24.90` | `1.007×` | `21.26 / 20.88` | `1.018×` |
| `int32_sum_rows` (`2048×2048`) | `composed:cube-held p=8` | `25.09 / 25.79` | `0.973×` | `21.66 / 21.91` | `0.988×` |
| `int8_sum_wrap_rows` (`1024×4096`) | `composed:cube-held p=4` | `4.19 / 5.64` | **`0.742×`** | `6.89 / 6.68` | `1.031×` |
| `int64_amax_rows` (`2048×1024`) | `composed:cube-held p=8` | `24.42 / 24.96` | `0.978×` | `21.51 / 21.06` | `1.021×` |
| `bool_sum_cosy` (`1024×2048`) | `composed:cube-held p=2` | `3.34 / 5.45` | **`0.612×`** | `3.43 / 5.40` | **`0.636×`** |
| `bool_any_rows` (`2048×2048`) | `composed:cube-held p=2` | `4.78 / 6.28` | **`0.761×`** | `6.88 / 7.05` | `0.976×` |
| `bool_all_rows` (`2048×2048`) | `composed:cube-held p=2` | `4.78 / 7.34` | **`0.652×`** | `6.57 / 7.62` | **`0.863×`** |
| `gradscaler_isfinite` (`1024×4096`) | `composed:cube-held p=16` | `24.96 / 24.94` | `1.001×` | `21.67 / 21.12` | `1.026×` |
| `f32_prod_rows` (`2048×1024`) | `composed:cube-held p=4` | `13.44 / 13.28` | `1.012×` | `11.62 / 11.69` | `0.994×` |
| `f64_prod_rows` (`2048×1024`) | `composed:plane-held p=4` | `28.69 / 27.44` | `1.046×` | `24.43 / 23.84` | `1.025×` |
| `int32_prod_rows` (`2048×1024`) | `composed:cube-held p=4` | `13.39 / 13.29` | `1.007×` | `11.83 / 11.71` | `1.010×` |
| `int32_xor_sum_rows` (`2048×1024`) | `composed:cube-held p=4` | `13.43 / 13.18` | `1.019×` | `11.67 / 11.43` | `1.021×` |
| `int64_sum_cols` (`1024×2048`, `dim=0`) | `fused:cube-staged p=4` | `28.26 / 26.99` | `1.047×` | `24.68 / 22.95` | `1.075×` |

### Checkpoint 3: `argmax`/`argmin` Family (`4x9.8`)

| Case | CubeK Plan | RTX 3080 (C / T µs) | 3080 Ratio | RTX 3090 (C / T µs) | 3090 Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| `f32_argmax_rows` (`2048×1024`) | `composed:cube-held p=4` | `13.97 / 14.00` | `0.998×` | `12.34 / 11.89` | `1.038×` |
| `f32_argmin_rows` (`2048×1024`) | `composed:cube-held p=4` | `14.02 / 14.07` | `0.997×` | `12.18 / 12.30` | `0.990×` |
| `f32_max_dim_rows` (`2048×1024`, 1-pass) | `composed:cube-held p=4` | `14.01 / 14.01` | `1.000×` | `12.22 / 12.16` | `1.005×` |
| `f32_min_dim_rows` (`2048×1024`, 1-pass) | `composed:cube-held p=4` | `13.29 / 14.01` | `0.949×` | `12.44 / 12.12` | `1.027×` |
| `f32_max_val_only` (`2048×1024`) | `composed:cube-held p=4` | `13.22 / 13.95` | `0.948×` | `12.19 / 11.98` | `1.018×` |
| `bf16_argmax_rows` (`2048×2048`) | `composed:cube-held p=4` | `15.79 / 17.89` | **`0.883×`** | `13.90 / 15.39` | **`0.903×`** |
| `bf16_max_dim_rows` (`2048×2048`, 1-pass) | `composed:cube-held p=4` | `15.89 / 18.15` | **`0.875×`** | `13.76 / 15.60` | **`0.882×`** |
| `f64_argmax_rows` (`2048×1024`) | `composed:plane-held p=4` | `44.54 / 71.16` | **`0.626×`** | `57.38 / 75.31` | **`0.762×`** |
| `i64_argmax_rows` (`2048×1024`) | `composed:cube-held p=8` | `25.62 / 25.60` | `1.001×` | `22.13 / 21.51` | `1.029×` |
| `i32_argmax_rows` (`2048×2048`) | `composed:cube-held p=8` | `25.68 / 25.16` | `1.020×` | `21.63 / 21.89` | `0.988×` |
| `f32_sum_argmax_fused` (`2048×1024`) | `composed:cube-held p=4` | `14.29 / 14.14` | `1.011×` | `12.96 / 12.21` | `1.061×` |
| `f32_argmax_cols` (`1024×2048`, `dim=0`) | `fused:cube-staged p=16` | `16.78 / 18.12` | **`0.926×`** | `16.40 / 17.65` | **`0.929×`** |
| `i64_argmax_cols` (`1024×2048`, `dim=0`) | `fused:cube-staged p=8` | `27.17 / 26.11` | `1.041×` | `23.61 / 22.88` | `1.032×` |
