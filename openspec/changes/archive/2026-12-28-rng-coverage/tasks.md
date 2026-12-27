# Tasks

## 1. Native 32-bit Philox4x32-10 & Vectorized RNG Emission

- [x] 1.1 Rewrite Philox4x32-10 in `cubecl_torch/native/src/effects.rs` with native 32-bit `UMulHiOp`, implement `rand` (`philox4x32_10_4x_top24` plus legacy `philox4x32_10_top24`), `randn` (`philox4x32_10_4x_box_muller`), and `randint64` (`philox4x32_10_2x_mod_u64`, UB-free unsigned range/mod/add with zero-range guard), and update `validate_description` + bridge refusal lists (`fused.rs`, `composed/dag.rs`); verify with Rust unit tests (`cargo test --locked -p cubecl-stage0`).
- [x] 1.2 Admit pure RNG pointwise kernels on `vector_pointwise` (`width` in `{2, 4, 8}`, up to 16B) in `cubecl_torch/native/src/plan.rs` and implement amortized quad/pair Philox emission in `cubecl_torch/native/src/pointwise/physical.rs` (keeping mutation/indirect/masked refused and preserving exact scalar equivalence); verify via `./cubecl_torch/native/build.sh` and Rust unit tests covering `width=1,2,4,8` and generated CUDA C++ inspection.

## 2. Python Inductor Admission, Codegen, Zero-Tuning Vector Selection & Graceful Fallback

- [x] 2.1 Admit `randn` and `randint64` in `cubecl_torch/inductor/admission.py` (`PATHS["rng"]`, `fusion_allowed`), emit `rand` (`philox4x32_10_4x_top24`), `randn` (`philox4x32_10_4x_box_muller`), and `randint64` (`philox4x32_10_2x_mod_u64`) in `cubecl_torch/inductor/ops_codegen.py`, and update `bridge_legality.py` refusal lists; verify with unit checks.
- [x] 2.2 Admit pure RNG pointwise kernels on `vector_pointwise` in `cubecl_torch/inductor/legality.py` and add zero-tuning max-legal vector selection (with `ALIGN_CLASS` caching and `tuning="baseline"` scalar preservation) in `cubecl_torch/inductor/tuning.py`; verify scalar vs vectorized outputs are bit-identical across aligned/unaligned/dynamic shapes.
- [x] 2.3 Update `cubecl_torch/inductor/node_fallback.py` to remove obsolete `_UNSUPPORTED_RNG_BASE_NAMES` and non-float32 `rand`/`rand_like` Pass 1 overrides (retaining fallback only for unsupported storage dtypes); update `test_contracts_effects.py`, `test_node_fallback.py`, and `philox.py` and verify they pass.

## 3. Qualification, Triton Parity, Dual-GPU Timing & Documentation

- [x] 3.1 Add comprehensive GPU qualification tests in `cubecl_torch/testing/test_rng_coverage.py` covering `rand`, `randn`, `randint64`, `normal`, `cauchy`, `geometric`, `log_normal`, `uniform`, `rrelu_with_noise`, `dropout`, multi-dtype (`float32`/`float16`/`bfloat16`/`float64`/`int64`/`int32`/`int16`/`int8`/`uint8`/`bool`), extreme/wide signed bounds (`[i64::MIN, i64::MAX)`), zero-range descriptor trap safety, dynamic shapes/bounds, scalar-vs-vector bit-exact invariance, graceful zero-fallback + `GIL=False`, and `align_random_eager` `UnsupportedPolicyContract`; verify all pass.
- [x] 3.2 Write an executable Triton differential parity and dual-GPU warm-clock CUPTI benchmark harness in `cubecl_torch/testing/results/rng-coverage/` (preserving raw JSON captures and markdown report), verify accuracy/moments and GPU kernel duration match or beat Inductor+Triton on RTX 3080 and RTX 3090.
- [x] 3.3 Update `cubecl_torch/testing/coverage_inventory.py`, regenerate `coverage_inventory.md`, and update `docs/architecture.md`; verify `test_coverage_inventory.py`, `ruff`, `cargo fmt`, `cargo clippy --all-targets --locked -- -D warnings`, full `pytest -q -n 4`, and `manifest_check` all pass cleanly.

## Workflow follow-up

- Run independent native `Gemini Helium (High)` review subagent on the complete change and address any findings.
- Sync `rng-operations` delta spec to `openspec/specs/rng-operations/spec.md`, validate `--strict`, archive `rng-coverage`, close bead `pytortch-backend-experiments-4x9.5`, and commit.
