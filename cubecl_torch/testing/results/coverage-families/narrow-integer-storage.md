# Narrow Integer Storage Dual-GPU Timing & Verification Qualification (`4x9.11.1`)

- **Change:** `narrow-integer-storage` (OpenSpec, bead `4x9.11.1`)
- **Methodology:** [`cubecl_torch/testing/narrow_integer_timing.py`](../../narrow_integer_timing.py) (following `integer_timing.py` / `extrema_timing.py`): separate processes per backend, pinned by device name, 3.0 s initial + 0.5 s per-case GPU clock warm-up, 3 alternating rounds (`cubecl`/`triton` order swapped per round), PyTorch CUDA profiler summed device kernel duration per call over `CALLS = 100` back-to-back calls at `N = 4,194,304` (4M) elements. Each capture runs an untimed correctness check against eager CUDA before timing and asserts backend realization (`cubecl_launches_per_call >= 1` before timing on CubeCL, `kernels_per_call >= 1.0` from the timed profiler capture on both backends; all recorded runs executed with `1.0` / `1`).
- **Raw timing data:** [`narrow-integer-storage.json`](narrow-integer-storage.json)
- **Structured qualification record:** [`narrow-integer-storage-qualification.json`](narrow-integer-storage-qualification.json)
- **Spread criterion (`slower`):** `median(cubecl) > median(triton) * (1 + max_rel_spread(cubecl, triton))`, computed verbatim from `extrema_timing.summarize()`. We do **not** relabel `slower = true` cases as noise; small sub-microsecond regressions (`+0.4%` to `+1.8%`) are explicitly classified as **minor observed regressions**, separated from **within spread / faster (`slower = false`)** and from the **material regression / accepted performance exception (`int8_sum_rows`, bead `zoj`)**.

## Provenance

| Field | CubeCL Environment | Inductor+Triton Environment |
| --- | --- | --- |
| **Repo HEAD (at timing capture)** | `79b08b4187515fed0806e5139216a1a8ccd21e62` (dirty: timing harness/inventory updates) | same |
| **CubeCL upstream / tree** | `831ada82` / `c27971b7` (clean) | N/A |
| **CubeK upstream / tree** | `c43230fd` / `aa5bc646` (clean) | N/A |
| **Python / GIL** | `3.14.5` free-threaded (`gil_enabled=False` → `gil_enabled_after_compile=False`) | `3.14.5` free-threaded (`gil_enabled=False` → `gil_enabled_after_compile=True`; `triton._C.libtriton` re-enables GIL) |
| **PyTorch / CUDA** | `2.14.1+cu130` / CUDA `13.0` | `2.14.1+cu130` / CUDA `13.0` |
| **Triton** | not installed | `3.8.0` |
| **Inductor config** | `max_autotune=False`, `coordinate_descent_tuning=False` | `max_autotune=False`, `coordinate_descent_tuning=False` |
| **Driver** | `621.14` | `621.14` |
| **Primary GPU** | NVIDIA GeForce RTX 3080 (`cuda:1`, `GPU-510ddc27-95ac-c62f-d49b-242cc5183c72`, `sm_86`, `display_active=Disabled`) | same |
| **Confirmation GPU** | NVIDIA GeForce RTX 3090 (`cuda:0`, `GPU-4cec666b-991c-fe31-e63f-6455bc828119`, `sm_86`, `display_active=Enabled`) | same |

## Summary Results (Median Kernel Device Time, µs)

All 9 cases executed as 1 generated kernel per call on both backends (`kernels_per_call = 1.0 / 1.0`, `cubecl_launches_per_call = 1` on CubeCL) and passed untimed correctness checks (`matches_eager_exact = True / True` on all 8 common-semantics cases; `True / False` on `f32_to_int8_exceptional`, where CubeCL matches eager CUDA wrapping while Triton saturates `NaN`/`±inf`/`1e6` and matches eager on every finite in-range element).

### RTX 3080 (`cuda:1`, Primary Timing GPU)

| Case | Semantics | Winning CubeCL Plan (3/3 rounds) | CubeCL (µs) | Triton (µs) | Ratio | Delta (µs) | `slower` | Assessment |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| `int32_add_mul` | exact | `vector_pointwise` (wg=128, w=4) | 74.66 | 74.39 | 1.004x | +0.27 | `true` | Minor observed regression (+0.4%) |
| `int16_add_mul` | exact | `vector_pointwise` (wg=256, w=8) | 38.47 | 38.15 | 1.008x | +0.32 | `true` | Minor observed regression (+0.8%) |
| `int8_add_mul` | exact | `vector_pointwise` (wg=64, w=4) | 20.16 | 19.80 | 1.018x | +0.36 | `true` | Minor observed regression (+1.8%; slower in 3/3 paired rounds) |
| `uint8_add` | exact | `vector_pointwise` (wg=128, w=8) | 20.11 | 19.80 | 1.016x | +0.31 | `true` | Minor observed regression (+1.6%) |
| `uint8_dequant_f16` | float_close | `vector_pointwise` (wg=128, w=8) | 20.22 | 19.90 | 1.016x | +0.32 | `true` | Minor observed regression (+1.6%) |
| `f32_to_int8_in_range` | exact (common) | `vector_pointwise` (wg=128, w=2) | 31.69 | 31.53 | 1.005x | +0.16 | `false` | Within spread (+0.5%) |
| `f32_to_int8_exceptional` | compat policy | `vector_pointwise` (wg=128, w=2) | 31.76 | 31.54 | 1.007x | +0.22 | `true` | Minor observed regression (+0.7%) |
| `frexp_f32_direct` | exact | `vector_pointwise` (wg=256, w=4) | 75.47 | 75.76 | 0.996x | -0.29 | `false` | Faster than Triton (-0.4%) |
| `int8_sum_rows` (`1024x4096`) | float_close | `cubek_fused_reduce` (`cube-staged-reduce planes=16`) | 10.35 | 8.59 | 1.205x | +1.76 | `true` | **Material regression (accepted exception → bead `zoj`)** |

### RTX 3090 (`cuda:0`, Confirmation GPU — Display Active)

| Case | Semantics | Winning CubeCL Plan (3/3 rounds) | CubeCL (µs) | Triton (µs) | Ratio | Delta (µs) | `slower` | Assessment |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| `int32_add_mul` | exact | `vector_pointwise` (wg=128, w=4) | 62.89 | 66.24 | 0.949x | -3.35 | `false` | Faster than Triton (-5.1%, display-GPU spread) |
| `int16_add_mul` | exact | `vector_pointwise` (wg=64, w=2) | 32.40 | 32.54 | 0.996x | -0.14 | `false` | Faster than Triton (-0.4%, display-GPU spread) |
| `int8_add_mul` | exact | `vector_pointwise` (wg=128, w=4) | 15.68 | 15.32 | 1.023x | +0.36 | `false` | Within spread (+2.3%; slower in 3/3 paired rounds, display-GPU spread) |
| `uint8_add` | exact | `vector_pointwise` (wg=256, w=8) | 15.86 | 22.77 | 0.697x | -6.91 | `false` | Faster than Triton (-30.3%, Triton display-GPU spike) |
| `uint8_dequant_f16` | float_close | `vector_pointwise` (wg=128, w=8) | 16.62 | 17.97 | 0.925x | -1.35 | `false` | Faster than Triton (-7.5%) |
| `f32_to_int8_in_range` | exact (common) | `vector_pointwise` (wg=128, w=2) | 26.28 | 26.04 | 1.009x | +0.24 | `false` | Within spread (+0.9%, display-GPU spread) |
| `f32_to_int8_exceptional` | compat policy | `vector_pointwise` (wg=128, w=2) | 26.19 | 26.08 | 1.004x | +0.11 | `false` | Within spread (+0.4%) |
| `frexp_f32_direct` | exact | `vector_pointwise` (wg=256, w=4) | 62.84 | 63.15 | 0.995x | -0.31 | `false` | Faster than Triton (-0.5%) |
| `int8_sum_rows` (`1024x4096`) | float_close | `cubek_fused_reduce` (`cube-staged-reduce planes=16`) | 8.87 | 7.01 | 1.265x | +1.86 | `true` | **Material regression (accepted exception → bead `zoj`)** |

## Findings & Methodological Notes

1. **Pointwise narrow-integer performance (`width <= 8`) vs. Inductor+Triton:**
   - Across the 8 pointwise cases on RTX 3080 (non-display primary GPU), 6 show **minor observed regressions** (`slower = true`, `+0.4%` to `+1.8%`, `+0.22` to `+0.36 µs`), 1 (`f32_to_int8_in_range`, `+0.5%`) is within spread, and 1 (`frexp_f32_direct`, `-0.4%`) beats Triton. On RTX 3090 (display-active confirmation GPU), 5 pointwise cases beat Triton and 3 are within spread (with `int8_add_mul` consistently slower in all 6 paired rounds across both GPUs at `+1.8%` / `+2.3%`).
   - Note on bandwidth framing: `12 MiB (12.58 MB) / 20.16 µs ≈ 624 GB/s` (RTX 3080) and `12 MiB (12.58 MB) / 15.68 µs ≈ 802 GB/s` (RTX 3090) represent **effective algorithmic bandwidth** (`logical_bytes / kernel_time`), **not** hardware-measured DRAM bandwidth. Current timing evidence alone does not establish DRAM saturation or prove that wider 1-byte vector widths (`width = 16`) are unnecessary; determining whether the consistent ~2% `int8_add_mul` delta comes from transaction width, instruction count, or clock variation requires PTX/SASS inspection and Nsight Compute (`ncu`) memory counters.
   - Common semantics vs. compatibility policy: `f32_to_int8_in_range` (clamped to `[-127, 127]`, where eager CUDA, CubeCL, and Triton match bit-for-bit) and `f32_to_int8_exceptional` (`randn * 50` plus `NaN`/`±inf`/`1e6`, where CubeCL matches eager wrapping and Triton saturates) run at virtually identical device time (`31.69` vs `31.76 µs` on 3080; `26.28` vs `26.19 µs` on 3090).

2. **Clock-stability caveat:**
   - The `clocks_before` / `clocks_after` `nvidia-smi` snapshots in `narrow-integer-storage.json` are taken outside each subprocess and do not establish fixed SM/memory clocks during individual microsecond profiler windows (clearly visible on display-active RTX 3090, where isolated rounds spiked on both CubeCL and Triton). Routine qualification keeps this inexpensive alternating-round protocol; any future investigation of sub-3% pointwise gaps should lock clocks (`nvidia-smi -lgc`) or sample clocks concurrently.

3. **Material regression / accepted performance exception — `int8_sum_rows` (`pytortch-backend-experiments-zoj`):**
   - On `[1024, 4096] int8` `x.float().sum(-1)`, CubeCL is materially slower than Inductor+Triton: **+20.5%** on RTX 3080 (`10.35` vs `8.59 µs`) and **+26.5%** on RTX 3090 (`8.87` vs `7.01 µs`).
   - **Working hypothesis (source-confirmed, pending PTX/SASS + `ncu` confirmation):** Inspecting the generated CUDA source of `cube_staged_reduce_kernel_in_f32_acc_f32_out_f32_idx_f32_n_4_k_1_out_v_1_ed5bf1d4` confirms two mechanisms in `cubek_fused_reduce`:
     1. `native/bridge/src/fusion.rs::RecordedReadOperand` emits 4 separate 1-byte scalar loads per 4-lane vector (`int8_t const v101 = *v100; ...`) instead of vectorized `int8_4`/`int8_8` loads.
     2. `cubek_fused_reduce` sizes its vector ceiling (`n = 4`) from the post-cast `float32` `ReduceElements.input` instead of the 1-byte storage element.
   - Tracked under open bead `pytortch-backend-experiments-zoj` to confirm the bottleneck with PTX/SASS + `ncu` and compare vectorized `RecordedReadOperand` replay against routing single-sum fused reductions through `composed.rs` (preserving the FP32 arithmetic contract independently of underlying INT8 storage).

## Full Verification Gate Evidence

Recorded on branch `scoreboard-and-consolidation-plan` (`HEAD` `79b08b418` + review follow-up edits addressing F01–F07 on `842af874f`; clean Rust build from `05b0dfba0`):

| Gate | Command | Result |
| --- | --- | --- |
| Rust unit & FP rewrite tests | `cargo test --manifest-path cubecl_torch/native/Cargo.toml` | **PASS** — 20/20 unit tests + 13/13 `fp_rewrites` passed, 0 failed |
| Rust formatting | `cargo fmt --manifest-path cubecl_torch/native/Cargo.toml --check` & `.../bridge/Cargo.toml --check` | **PASS** — clean |
| Rust clippy | `cargo clippy --manifest-path cubecl_torch/native/Cargo.toml --all-targets -- -D warnings` & `.../bridge/Cargo.toml ...` | **PASS** — 0 warnings |
| Python lint & format | `ruff format --check cubecl_torch/` & `ruff check cubecl_torch/` | **PASS** — 169 files formatted, 0 errors |
| OpenSpec spec validation | `openspec validate --specs` | **PASS** — 19/19 passed, 0 failed |
| Full pytest suite | `.venv/bin/python -m pytest -q -n 4 -rs cubecl_torch/testing` | **PASS** — **768 passed, 16 skipped, 0 failed** (19m 16s) |
| Narrow-int GPU trap suite (opt-in) | `CUBECL_TORCH_GPU_TRAPS=1 .venv/bin/python -m pytest -q -n 4 cubecl_torch/testing/test_narrow_integer_storage.py` | **PASS** — **25/25 passed** (includes all 9 opt-in OOB trap tests; verified in `79b08b418`) |
| Structural corpus manifest | `.venv/bin/python -m cubecl_torch.testing.manifest_check check --jobs 6` | **PASS** — 0 IR, CUDA, PTX, or descriptor diffs across all 336 corpus cases |

### Skipped-Test Classification (16 skipped in default pytest run)

1. **Structural hardware/ABI N/A (1 test):**
   - `cubecl_torch/testing/test_contracts_runtime.py:206` — `float32 vector8 exceeds the 16-byte transaction`
2. **Opt-in destructive GPU trap tests — `CUBECL_TORCH_GPU_TRAPS=1` (14 tests):**
   - `cubecl_torch/testing/test_contracts_effects.py:441` (5 tests) — intentionally faults GPU (`RequireOp` trap; triggers WSL display stall/watchdog)
   - `cubecl_torch/testing/test_narrow_integer_storage.py:1456` (3 tests) — internal narrow-int OOB traps (separately verified passing under `CUBECL_TORCH_GPU_TRAPS=1`)
   - `cubecl_torch/testing/test_narrow_integer_storage.py:1508` (6 tests) — public `int32` indexing OOB traps (separately verified passing under `CUBECL_TORCH_GPU_TRAPS=1`)
3. **Opt-in slow LLVM build test — `CUBECL_TORCH_SLOW=1` (1 test):**
   - `cubecl_torch/testing/test_contracts_fp.py:310` (1 test) — builds `cubecl-llvm`

### Performance Qualification Verdict

- **Pointwise narrow-integer kernels:** **Qualified with minor observed regressions** (RTX 3080: `+0.4%` to `+1.8%` on 6 `slower=true` cases, 1 within spread, 1 faster; RTX 3090: 5 faster, 3 within spread; `int8_add_mul` slower across all 6 paired rounds at `+1.8%` / `+2.3%`).
- **Fused-reduction narrow-integer input (`int8_sum_rows`):** **Accepted performance exception** (`+20.5%` on RTX 3080, `+26.5%` on RTX 3090), explicitly tracked under bead `pytortch-backend-experiments-zoj`.
