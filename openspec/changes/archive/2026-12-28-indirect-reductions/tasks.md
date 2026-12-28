# Tasks

## 1. Native Rust Indirect Validation, Closure, and Cooperative Emission

- [x] 1.1 Parameterize `effects::validate_region` (`allow_fp8`, `allow_atomic_rng`), expose `validate_reduction_op`, and wire it into `reduction::analysis::validate_description`; extend `dependencies()` and the outer-store coordinate-invariance check to walk `op["index"]` for `"value"` SSA leaves; reject `"indirect"` on `vector_width > 1` in `plan.rs`; verify with Rust unit tests (`cargo test --locked -p cubecl-stage0`).
- [x] 1.2 Add `has_indirect` and `Kernel::emit_ops` in `cubecl_torch/native/src/reduction/emit/{mod,chains,combine}.rs` routing indirect reduction bodies through `effects::emit` while keeping non-indirect reductions unchanged; verify via Rust CUDA C++ compilation unit tests (including indirect inside `masked` subblock) and `./cubecl_torch/native/build.sh`.

## 2. Python Admission, Codegen, Legality, and Zero-Tuning Scalar Selection

- [x] 2.1 Admit indirect indexing inside reduction nodes (`PATHS["indirect_reduction"]`, `storage=REDUCTION_STORAGE`, `allow_fp8=False`, `atomic=False`, `extent <= 1_048_576`) and `masked_subblock` regions in `cubecl_torch/inductor/admission.py` (keeping `atomic_add` in reductions/masked, indirect quotient/modulo, and RNG-in-reduction refused); verify admission unit checks.
- [x] 2.2 Extend `CubeCLKernel.indirect_index` for schema-3 reduction coordinates and lexically scope `self.indirect_values` in `CubeCLKernel.masked` in `cubecl_torch/inductor/codegen.py`; update `legality.py`, `bridge_legality.py`, and `tuning.py` with recursive op scanning and zero-tuning deterministic scalar reduction selection for indirect reductions; verify with targeted GPU checks.

## 3. Qualification, Triton Parity, Dual-GPU Timing & Documentation

- [x] 3.1 Add comprehensive GPU qualification tests in `cubecl_torch/testing/test_indirect_reductions.py` covering `table[idx].sum(-1)`, `x.gather(-1, gidx).sum(-1)`, `F.cross_entropy(ignore_index=-100)` fwd+bwd, `rms_norm_mod` fwd+bwd, `token_mse` fwd+bwd, split gather-then-reduce (`D = 65539`), multi-dim indirect reductions, dynamic shapes, `int32`/`int64` & negative indices, masked-out out-of-bounds canary safety, graceful-mode zero-fallback + `GIL=False`, and explicit refusals; update `test_node_fallback.py` and verify all pass.
- [x] 3.2 Write an executable Triton differential parity and dual-GPU warm-clock CUPTI benchmark harness in `cubecl_torch/testing/results/indirect-reductions/` (preserving raw JSON captures and markdown report), verify numerical parity and kernel durations on RTX 3080 and RTX 3090.
- [x] 3.3 Update `cubecl_torch/testing/coverage_inventory.py`, regenerate `coverage_inventory.md`, and update `docs/architecture.md`; verify `test_coverage_inventory.py`, `ruff`, `cargo fmt`, `cargo clippy --all-targets --locked -- -D warnings`, full `pytest -q -n 4`, and `manifest_check` (0 diffs) all pass cleanly.

## Workflow follow-up

- Run independent native `Gemini Helium (High)` review subagent on the complete change and address any findings.
- Sync `indirect-reductions` delta spec to `openspec/specs/indirect-reductions/spec.md`, validate `--strict`, archive `indirect-reductions`, close bead `pytortch-backend-experiments-4z8.25`, and commit.
