# Narrow Integer Storage Dual-GPU Timing Qualification (`4x9.11.1`)

- **Change:** `narrow-integer-storage` (OpenSpec, bead `4x9.11.1`)
- **Methodology:** `cubecl_torch/testing/narrow_integer_timing.py` (following `integer_timing.py` / `extrema_timing.py`): separate processes per backend (`.venv/bin/python` for CubeCL, `/home/imi/Projects/sd-scripts/.venv-wsl/bin/python` for Inductor+Triton), pinned by device name, 3.0 s + 0.5 s GPU clock warm-up, 3 alternating rounds, PyTorch CUDA profiler summed device kernel duration per call over `CALLS` back-to-back calls at `N = 4,194,304` (4M) elements.
- **Raw data:** [`narrow-integer-storage.json`](narrow-integer-storage.json)

## Summary Results (Median Kernel Device Time, µs)

### RTX 3080 (`cuda:1`, Primary Timing GPU)

| Case | Winning CubeCL Plan | CubeCL (µs) | Triton (µs) | Ratio (CubeCL/Triton) | Delta (µs) | Assessment |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `int32_add_mul` | `vector_pointwise` (128, w=4) | 74.44 | 74.22 | 1.003x | +0.22 | At floor (noise) |
| `int16_add_mul` | `vector_pointwise` (64, w=2) | 38.28 | 38.12 | 1.004x | +0.16 | At floor (noise) |
| `int8_add_mul` | `vector_pointwise` (256, w=8) | 20.34 | 19.79 | 1.028x | +0.55 | At floor (~618 vs 635 GB/s) |
| `uint8_add` | `vector_pointwise` (128, w=4) | 20.12 | 19.85 | 1.014x | +0.27 | At floor (noise) |
| `uint8_dequant_f16` | `vector_pointwise` (64, w=4) | 20.24 | 19.91 | 1.017x | +0.33 | At floor (noise) |
| `f32_to_int8` | `vector_pointwise` (128, w=2) | 31.70 | 31.62 | 1.003x | +0.08 | At floor (noise) |
| `frexp_f32_direct` | `vector_pointwise` (256, w=4) | 75.42 | 75.74 | 0.996x | -0.32 | Faster than Triton |
| `int8_sum_rows` (`1024x4096`) | `cubek_fused_reduce` (`cube-staged-reduce planes=16`) | 10.59 | 8.60 | 1.231x | +1.99 | **Tracked gap → bead `zoj`** |

### RTX 3090 (`cuda:0`, Confirmation GPU)

| Case | CubeCL (µs) | Triton (µs) | Ratio (CubeCL/Triton) | Delta (µs) | Assessment |
| --- | ---: | ---: | ---: | ---: | --- |
| `int32_add_mul` | 62.01 | 61.95 | 1.001x | +0.06 | At floor (noise) |
| `int16_add_mul` | 32.45 | 32.81 | 0.989x | -0.36 | Faster than Triton |
| `int8_add_mul` | 15.77 | 15.33 | 1.029x | +0.44 | At floor (~798 vs 821 GB/s) |
| `uint8_add` | 15.65 | 17.81 | 0.879x | -2.16 | Faster than Triton (-12.1%) |
| `uint8_dequant_f16` | 17.54 | 18.34 | 0.956x | -0.80 | Faster than Triton (-4.4%) |
| `f32_to_int8` | 26.30 | 25.97 | 1.013x | +0.33 | At floor (noise) |
| `frexp_f32_direct` | 63.31 | 63.22 | 1.001x | +0.09 | At floor (noise) |
| `int8_sum_rows` (`1024x4096`) | 9.96 | 7.87 | 1.266x | +2.09 | **Tracked gap → bead `zoj`** |

## Findings

1. **Pointwise 1-byte (`int8`/`uint8`) `width <= 8` meets Triton's bandwidth floor:**
   On both RTX 3080 and RTX 3090, all 7 pointwise narrow-integer kernels (`int32`, `int16`, `int8`, `uint8`, mixed dequant/cast, and direct `frexp` multi-output `int32` storage) match Inductor+Triton within 0.1–2.9% (sub-microsecond on 4M elements) or beat Triton (up to -12.1% on RTX 3090 `uint8_add`). Existing catalog widths (`width in {2, 4, 8}`, 8-byte warp-coalesced transactions for 1-byte storage) saturate DRAM bandwidth without requiring a `width = 16` expansion of the frozen pointwise catalog.

2. **Fused-reduction bridge scalar-load gap on narrow-int inputs (bead `pytortch-backend-experiments-zoj`):**
   On `int8_sum_rows` (`[1024, 4096] int8`, `x.float().sum(-1)`), CubeCL runs +23.1% slower on RTX 3080 (10.59 µs vs 8.60 µs) and +26.6% slower on RTX 3090 (9.96 µs vs 7.87 µs). Inspecting the generated CUDA source of `cube_staged_reduce_kernel_in_f32_acc_f32_out_f32_idx_f32_n_4_k_1_out_v_1_ed5bf1d4` shows:
   - `cubek_fused_reduce` (`native/bridge/src/fusion.rs::RecordedReadOperand`) emits 4 separate 1-byte scalar loads per 4-lane vector (`int8_t const v101 = *v100; int8_t const v108 = *v107; ...`) rather than vectorized `int8_4`/`int8_8` loads.
   - `cubek_fused_reduce` sizes its vector ceiling (`n = 4`) from the post-cast `float32` `ReduceElements.input` instead of the 1-byte storage element (`n = 8`).
   - Unlike `fusion.rs`, `composed.rs` already implements per-buffer vectorized loads via `replay::emit_with_seeds_vectorized` and `storage_elem`-based ceilings. Tracked on bead `zoj` to either vectorize `fusion.rs::RecordedReadOperand` or route single-sum fused reductions through `composed.rs`.
