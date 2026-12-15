# Warm Runtime Dispatch — Final Dual-GPU Qualification Report (`warm-runtime-dispatch`, bead `17v`)

- **Authoritative raw data:** [`warm-dispatch-results.json`](warm-dispatch-results.json) (baseline: [`warm-dispatch-baseline.json`](warm-dispatch-baseline.json), intermediate gates: `warm-dispatch-gate{1a,1b,2a,2b}.json`)
- **Commit:** `90a532f63` (+ Group 6 test-harness/doc updates) on `scoreboard-and-consolidation-plan`
- **Scope:** Host warm-launch dispatch optimization only (no GPU reduction algorithm, codegen/PTX, or semantic coverage changes).

## 1. Dual-GPU Raw FFI Launch Latency (median µs, lower is better)

| Workload | RTX 3080 Base → Final | RTX 3080 Triton | RTX 3090 Base → Final | RTX 3090 Triton |
| --- | --- | --- | --- | --- |
| `stage5_launch_add` (pointwise) | 13.48 → **8.90** (1.51×) | `compiled_add`: **10.21** / `jit`: 20.51 | 10.79 → **9.35** (1.15×) | `compiled_add`: **9.83** / `jit`: 21.23 |
| `bridge_reduce_launch_dynamic` (unprepared) | 42.33 → 44.12 | — | 47.26 → 43.03 | — |
| `bridge_reduce_launch_dynamic_prepared` | 42.33 → **18.80** (2.25×) | `compiled_row_sum`: **10.05** / `jit`: 19.43 | 47.26 → **29.98** (1.58×) | `compiled_row_sum`: **9.53** / `jit`: 19.17 |
| `bridge_composed_reduce_launch_static_prepared` | 69.91 → **18.52** (3.77×) | — | 60.31 → **20.52** (2.94×) | — |
| `bridge_composed_reduce_launch_dynamic` (unprepared) | 70.49 → 29.87 (2.36×) | — | 61.23 → 41.55 (1.47×) | — |
| `bridge_composed_reduce_launch_dynamic_prepared` | 70.49 → **18.69** (3.77×) | `compiled_ln`: **11.18** / `jit`: 23.44 | 61.23 → **26.96** (2.27×) | `compiled_ln`: **10.58** / `jit`: 22.45 |

`nsys cuda_api_sum` confirmed **0** `cuFuncSetAttribute` and **0** per-launch `cudaMemcpy` calls (`cuLaunchKernel` median 12.8 µs, `cuCtxSetCurrent` median 0.96 µs on WSL2/RTX 3080).

## 2. Dual-GPU Wrapper & End-to-End `torch.compile` Latency (median µs)

| Workload | 3080 Wrapper Base → Final (AK / inner) | 3080 E2E Base → Final (Triton) | 3090 Wrapper Base → Final (AK / inner) | 3090 E2E Base → Final (Triton) |
| --- | --- | --- | --- | --- |
| `row_sum_f32_static` | 180.7 → **63.7** / 57.6 (2.84×) | 268.1 → **167.6** (90.3) | 181.2 → **68.8** / 60.6 (2.63×) | 295.1 → **171.7** (91.3) |
| `softmax_f32_static` | 199.1 → **60.8** / 53.5 (3.27×) | 337.4 → **160.9** (82.5) | 213.3 → **65.1** / 59.6 (3.28×) | 330.1 → **164.5** (74.1) |
| `ln_welford_f32_static` | 245.1 → **66.1** / 49.1 (3.71×) | 411.1 → **171.3** (99.6) | 264.5 → **70.4** / 53.1 (3.76×) | 365.9 → **190.5** (92.2) |
| `ln_welford_f32_dynamic_repeated` | 335.0 → **61.3** / 53.8 (5.47×) | 550.7 → **181.6** (111.0) | 388.1 → **72.7** / 57.5 (5.34×) | 466.8 → **199.3** (91.0) |
| `ln_welford_f32_dynamic_unseen` | 1009.6 → **323.8** / 228.3 (3.12×) | 1797.6 → **466.7** (80.7) | 1040.3 → **326.9** / 237.9 (3.18×) | 1291.5 → **498.8** (80.9) |

### Unseen Dynamic Profile (`--profile-unseen`, 64 distinct `M` values, median µs)

| Stage | Gate 2A (3080) | Final 3080 | Final 3090 |
| --- | ---: | ---: | ---: |
| Candidate select + prepare FFI | 559.6 (`candidates`) | **62.8** (33.2 + 29.6) | **62.9** (34.6 + 28.4) |
| Inner `ComposedKernel` total (`ck_total`) | 864.8 | **239.9** (3.60×) | **247.8** |
| `AutotunedKernel` + `ComposedKernel` (`ak_plus_ck_total`) | 973.0 | **324.2** (3.00×) | **351.1** |
| Direct Rust unseen launch (`rust_direct_unseen_cubek_rule_no_enum`) | 387.0 | **79.5** (4.87×) | **94.7** |

## 3. Controlled E2E Diagnosis (`PYTHON_GIL=0` vs `PYTHON_GIL=1` and `cProfile`)

Controlled measurements on the same `stage0/.venv/bin/python` interpreter (RTX 3080) show:

- **Free-threading (`PYTHON_GIL=0` vs `PYTHON_GIL=1`):** accounts for only ~0–13% of E2E (`add` 167.5 vs 155.4 µs = 1.08×, `row_sum` 179.1 vs 185.5 µs = 0.97×, `ln_welford_static` 189.1 vs 174.7 µs = 1.08×, `ln_welford_dynamic_repeated` 193.8 vs 191.7 µs = 1.01×).
- **Matched `cProfile` (`ln_welford`, 500 calls):** PyTorch Dynamo + AOTAutograd + `output_code` + Inductor `call()` *outside* the kernel launch is identical in both backends (`0.074 s` / 500 calls). The remaining ~70–85 µs E2E gap vs Inductor+Triton is the kernel-call boundary itself: Triton invokes a compiled C `launcher` directly (~15–20 µs, zero Python runtime validation because Inductor already emitted `assert_size_stride_grouped`/`copy_if_misaligned`), whereas CubeCL's `AutotunedKernel` + unified `_validate_core` contract checks + ctypes + prepared Rust FFI executes ~100 extra Python calls per launch (~55–70 µs). Tracked separately as follow-up bead **`pytortch-backend-experiments-eza`** (out of scope for this change).

## 4. `CompiledKernel` Host Overhead (`host_overhead.kernels()`, `cuda:0`)

Stage 5 equivalence was retired after CubeCL moved past `6bba5fdf`; all 7 `host_overhead.kernels()` were timed on the live `CompiledKernel` (15 rounds × 400 launches) against the committed pre-optimization and historical Stage 5 medians in `host-overhead.json`:

| Kernel | Stage 5 (hist.) | Pre-opt Package | Current Package | Speedup vs Pre-opt |
| --- | ---: | ---: | ---: | ---: |
| `add-float32 scalar` | 67.21 µs | 56.25 µs | **30.65 µs** | 1.84× |
| `add-float16 vector8` | 73.48 µs | 67.11 µs | **44.14 µs** | 1.52× |
| `sin-float32 scalar` | 68.82 µs | 62.59 µs | **36.99 µs** | 1.69× |
| `row_sum-float32 tree` | 53.48 µs | 47.66 µs | **38.58 µs** | 1.24× |
| `row_sum-bfloat16 compensated` | 53.96 µs | 47.80 µs | **35.26 µs** | 1.36× |
| `column bias` | 85.98 µs | 62.53 µs | **42.71 µs** | 1.46× |
| `strided pointwise` | 52.01 µs | 46.55 µs | **32.44 µs** | 1.43× |

## 5. Matched Training Scoreboards (RTX 3090, `--on-reject record`)

> **Column distinction (`Compiled regions` vs `CubeCL regions`):** In `scoreboard/report.py`, *Compiled regions* (`dynamo.unique_graphs`) is the number of TorchDynamo regions submitted to the backend (`anima = 1`, `sdxl = 18`, `optimizer = 5`), whereas *CubeCL regions* (`coverage.by_status`) records how many regions CubeCL accepted vs rejected. Under `--on-reject record`, rejected regions execute eagerly (yielding `Output rel L2 = 0`). Neither `anima` nor `sdxl` has ever had a CubeCL-accepted region on any run in this repository — both were `restarted 1, rejected 1` (`anima`) and `restarted 3, rejected 18` (`sdxl`) across all prior inventory runs (including `multi-output-inventory` and `welford-compose-carrier`, whose prose summary cited the `Compiled regions` column without echoing `by_status`). Every workload's `by_status` and `rejection_reasons` in `warm-dispatch-post` match `multi-output-inventory` **bit-for-bit**.

| Workload | Path | GIL end | Dynamo regions | CubeCL regions (`by_status`) | Step GPU ms (median) | Kernel sum ms | Generated ms (calls) | Output rel L2 | Grad-norm rel max (nonfinite) |
| --- | --- | --- | ---: | --- | ---: | ---: | --- | --- | --- |
| `optimizer` | `eager` | off | 0 | — | 68.19 | 61.36 | 0.00 (0) | — | — |
| `optimizer` | `triton` | **on** | 4 | — (14 CUDA graphs) | 66.51 | 57.14 | 3.74 (114) | 4.39e-3 | — |
| `optimizer` | `cubecl` | **off** | 5 | `cubecl 3, rejected 2` | **65.54** (**0.99× Triton**) | 71.30 | 3.92 (107) | **3.10e-6** | — |
| `anima` | `eager` | off | 0 | — | 590.44 | 502.21 | 0.00 (0) | — | — |
| `anima` | `triton` | **on** | 1 | — | 433.26 | 377.77 | 54.60 (1568) | 1.09e-2 | 2.34e-3 (0) |
| `anima` | `cubecl` | **off** | 1 | `restarted 1, rejected 1` | 578.31 | 503.18 | 0.00 (0) | 0.0 | 2.01e-3 (0) |
| `sdxl` | `eager` | off | 0 | — | 437.58 | 316.41 | 0.00 (0) | — | — |
| `sdxl` | `triton` | **on** | 18 | — | 346.60 | 275.87 | 36.73 (2105) | 1.03e-2 | 1.26e-2 (0) |
| `sdxl` | `cubecl` | **off** | 18 | `restarted 3, rejected 18` | 521.27 | 302.54 | 0.00 (0) | 0.0 | 1.23e-3 (0) |

### Region-Level CubeCL Rejection Inventory (bit-for-bit identical to `multi-output-inventory`)

- **`optimizer` (`cubecl 3, rejected 2`):** `unsupported user-visible mutation/alias pattern; functional atomic destinations only` (2 regions; bead `4z8.9`).
- **`anima` (`restarted 1, rejected 1`):** `Max(...)` in index/layout expressions (1 region; bead `4z8.18`), provably positive dynamic `ModularIndexing` modulus (1 region; bead `4z8.22`), and `erf` / `sigmoid` (1 region; bead `4x9.3`).
- **`sdxl` (`restarted 3, rejected 18`):** `torch.float64` constant / `to_dtype` / `index_expr` (16 / 14 / 2 regions; bead `4x9.11`), multi-dimensional reductions (`one logical reduction dimension required`, 16 regions; bead `4z8.7`), `sigmoid` / `erf` / `pow` (12 / 2 / 2 regions; bead `4x9.3`), `Max(...)` in index/layout expressions (2 regions; bead `4z8.18`), and provably positive dynamic divisor/modulus (2 regions; bead `4z8.22`).
- Complete per-reason dictionaries are stored under `scoreboard_rtx_3090.<workload>.cubecl.rejection_reasons` in [`warm-dispatch-results.json`](warm-dispatch-results.json).

## 6. Qualification & Quality Gates

- **336-case `manifest_check check --jobs 6`:** `PASS` (0 unintended codegen/PTX diffs).
- **Full `pytest -q -n 4 cubecl_torch/testing`:** `662 passed, 7 skipped, 0 failed` (including `PYTHON_GIL=0` stress tests).
- **Python style/lint:** `ruff format --check cubecl_torch` (158 files) + `ruff check cubecl_torch` clean.
- **Rust style/clippy (`-D warnings`):** clean across `cubecl-torch-bridge`, `cubecl-stage0`, `cubek-reduce`, `cubecl-ir`, `cubecl-runtime`, `cubecl-core`, and `cubecl-cuda`.
- **Fresh full-diff Hydrogen high code review (`bac4a6c6c..HEAD` + Group 6 fixes):** **0 blocking issues**.
