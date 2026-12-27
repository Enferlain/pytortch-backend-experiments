# RNG Coverage Qualification (`4x9.5`)

- **Change:** `rng-coverage` (bead `pytortch-backend-experiments-4x9.5`)
- **Executable harness:** [`benchmark_rng.py`](benchmark_rng.py)
- **Raw capture:** [`rng_benchmark_results.json`](rng_benchmark_results.json)
- **Test suite:** [`test_rng_coverage.py`](../../test_rng_coverage.py), [`test_contracts_effects.py`](../../test_contracts_effects.py), [`test_node_fallback.py`](../../test_node_fallback.py), `cubecl-stage0` Rust unit tests (`plan::tests::rng_ops_validate_vectorize_and_compile_to_32bit_umulhi_cuda`)

## Summary

Completes Inductor's `rng` `OpsHandler` coverage family (`load_seed`, `rand`, `randn`, `randint64` implemented; `rand_eager` explicitly classified `n/a` under the preserved `align_random_eager` `UnsupportedPolicyContract` refusal because pinned PyTorch 2.14.1's `align_random_eager` lowering fails to match eager `torch.rand` and silently miscompiles `torch.randn` into `ops.rand_eager`).

Key mechanisms:
1. Native 32-bit `UMulHiOp` (`__umulhi`) Random123 Philox4x32-10 in `cubecl_torch/native/src/effects.rs`.
2. Width-invariant quad-indexed `rand` (`philox4x32_10_4x_top24`) and `randn` (`philox4x32_10_4x_box_muller`, cuRAND-style open-interval `(0, 1]` Box-Muller finite across all `2^32` words) plus pair-indexed UB-free `randint64` (`philox4x32_10_2x_mod_u64` with zero-range trap guard), retaining legacy `philox4x32_10_top24` for schema-4 compatibility.
3. Amortized Philox emission inside `pointwise/physical.rs` (`width` in `{2, 4, 8}`, up to 16B, with wrapped `u32` multi-chunk counter math) and zero-tuning deterministic max-legal vector selection in `tuning.py`, plus safe same-domain unmasked pointwise RNG fusion in `admission.py`.
4. Full graceful-mode alignment (`node_fallback.py` routes only unsupported output dtypes; all supported RNG ops compile natively with zero fallbacks, `GIL=False`, and `triton` unimported).

## Dual-GPU CUPTI Kernel Duration vs Inductor+Triton (`N = 4M`, Warm Clocks)

Measured via `benchmark_rng.py` (median across `5` independent rounds × `20` launches per case inside CUPTI `torch.profiler`, per-round matmul clock spin with hoisted spin buffer and `empty_cache()` between cases, CubeCL `tuning="first_use"` with `GIL=False` / `triton_loaded=False` vs stock Inductor+Triton with `GIL=True` / `triton_loaded=True`):

| Workload (`N = 4M`) | RTX 3080 CubeCL | RTX 3080 Triton | 3080 Ratio | RTX 3090 CubeCL | RTX 3090 Triton | 3090 Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rand_f32_4M` | 24.77 µs | 24.94 µs | 0.993× | 21.26 µs | 21.43 µs | 0.992× |
| `rand_bf16_4M` | 13.37 µs | 13.93 µs | 0.960× | 11.41 µs | 12.25 µs | 0.932× |
| `rand_f64_4M` | 47.99 µs | 48.40 µs | 0.992× | 41.02 µs | 41.71 µs | 0.984× |
| `randn_f32_4M` | 26.62 µs | 25.67 µs | 1.037× | 22.53 µs | 22.41 µs | 1.006× |
| `randn_bf16_4M` | 25.09 µs | 26.39 µs | 0.951× | 20.88 µs | 22.08 µs | 0.946× |
| `randn_f64_4M` | 48.31 µs | 49.13 µs | 0.983× | 41.89 µs | 50.59 µs | 0.828× |
| `randint64_i64_4M` | 48.22 µs | 48.05 µs | 1.004× | 41.48 µs | 40.95 µs | 1.013× |
| `randint64_i32_4M` | 25.07 µs | 36.39 µs | 0.689× | 21.58 µs | 28.61 µs | 0.754× |
| `normal_f32_4M` | 50.77 µs | 61.25 µs | 0.829× | 41.87 µs | 41.41 µs | 1.011× |
| `dropout_f32_4M` | 50.71 µs | 50.82 µs | 0.998× | 41.71 µs | 41.30 µs | 1.010× |

Notes:
- Baseline before this change (`rand_f32_4M`, 64-bit scalar Philox on RTX 3080): `54.64 µs` (`2.20×` slower than Triton) → now `24.77 µs` (`0.993×` Triton, `2.21×` faster).
- `randn_f32_4M` is `+0.95 µs` (`1.037×`) on RTX 3080 and `+0.12 µs` (`1.006×`) on RTX 3090 using full-precision CUDA `logf`/`sqrtf`/`cosf`/`sinf` (whereas Triton lowers Box-Muller transcendentals via approx intrinsics); `randn_bf16_4M` (`0.951×`/`0.946×`) and `randn_f64_4M` (`0.983×`/`0.828×`) beat Triton on both GPUs.
