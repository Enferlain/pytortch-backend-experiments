# Proposal

## Why

Indirect (tensor-derived) indexing inside reduction kernels and masked subblocks (bead `pytortch-backend-experiments-4z8.25`) is rejected at pre-fusion (`"indirect reduction/lazy subblock scheduling unsupported"`). That blocks native compilation of LM cross-entropy loss (`F.cross_entropy` target-logit gather + valid-label count), packed/varlen per-sample modulation (`rms_norm_mod` backward, `token_mse`, `gated_residual`), and general gather-then-reduce (`table[idx].sum(-1)`, `x.gather(-1, idx).sum(-1)`, including split reductions whose Stage 0 wraps indirect loads in a masked subblock).

## What Changes

- **Admit bounds-checked indirect indexing inside reductions and masked subblocks (`4z8.25`)**:
  - Admit `indirect_vars` in reduction `SchedulerNode`s (`PATHS["indirect_reduction"]`: `indirect=True`, `atomic=False`, `storage=REDUCTION_STORAGE`, `allow_fp8=False`, extent `<= 1_048_576`) and inside `masked_subblock` regions for both pointwise and reduction nodes (preserving refusal of `atomic_add` in reductions/masked regions, indirect quotient/modulo, and RNG-in-reduction/masked).
  - Unify `CubeCLKernel.indirect_index` with schema-3 reduction coordinate encoding (`{"op": "reduction"}` alongside `{"op": "value", "id": ...}`) and lexically scope `self.indirect_values` across `masked(...)` subblocks in `cubecl_torch/inductor/codegen.py`.
- **Native Rust Schema-3 Indirect Validation & Emission**:
  - Parameterize `effects::validate_region` (`allow_fp8`, `allow_atomic_rng`) and reuse it from `reduction::analysis::validate_description` to validate `"indirect"`, checked indirect addresses (`checked_index`), and `"masked"` subblocks inside schema-3 reductions while refusing `atomic_add`, RNG, and FP8.
  - Extend `reduction::analysis::dependencies` (and the outer-store coordinate-dependency check) to walk `op["index"]` for `"value"` SSA references so closures and outer-store safety checks capture indirect index-loading prologues.
  - Route schema-3 indirect reduction bodies through `effects::emit` in `reduction/emit/` (keeping non-indirect reductions bit-for-bit unchanged via `semantic::emit`), with every indirect `RequireOp` bounds check guarded inside active `coordinate < reduction_extent` and `outer < outer_extent` (and `masked` `IfOp`) predicates so padded/masked lanes never falsely trap.
  - Reject `vector_width > 1` on indirect reductions in both Rust `plan.rs` and Python `legality.py`, and keep `bridge_legality.py` / CubeK bridged reduction paths refusing indirect ops.
- **Zero-Tuning Scalar Reduction Selection for Indirect Reductions**:
  - Admit scalar native reduction plans (`vector_width == 1`, respecting existing numerical/compensated sum rules) for schema-3 indirect reductions in `legality.py` (with recursive op scanning into `masked` bodies).
  - Select a deterministic in-band scalar reduction plan in `tuning.py` under `tuning="first_use"` (preferring `shared_tree_compensated` when numerically required, `independent_planes (32, 4, 1)` for short rows, or `plane_shared` for medium/long rows; preserving `shared_tree_reduction_baseline` under `tuning="baseline"`) without empirical multi-candidate tuning (zero tuning-time trap risk and fast warp-shuffle execution).
- **Qualification, Tests, and Documentation**:
  - Add GPU qualification tests in `cubecl_torch/testing/test_indirect_reductions.py` covering `table[idx].sum(-1)`, `x.gather(-1, gidx).sum(-1)`, `F.cross_entropy(ignore_index=-100)` fwd+bwd, `rms_norm_mod` fwd+bwd, `token_mse` fwd+bwd, split gather-then-reduce (`D = 65539`, masked Stage-0), multi-dim indirect reductions, dynamic shapes, `int32`/`int64` indices, negative indices, masked-out out-of-bounds canary safety, graceful-mode zero-fallback + `GIL=False`, and explicit refusals (`atomic_add` in reduction, `fp8` indirect reduction, indirect `FloorDiv`/`Mod`).
  - Preserve executable Triton differential parity + dual-GPU warm-clock CUPTI benchmark harness and raw JSON captures in `cubecl_torch/testing/results/indirect-reductions/`.
  - Update `test_node_fallback.py`, `coverage_inventory.{py,md}`, and `docs/architecture.md`.

## Capabilities

### New Capabilities
- `indirect-reductions`: Bounds-checked tensor-derived (`indirect`) indexing inside schema-3 reduction kernels and `masked` subblocks across Python admission/codegen/selection and Rust native cooperative reduction validation/emission.

### Modified Capabilities
<!-- No existing canonical spec requirements are weakened. -->

## Impact

- **Rust native compiler**: `cubecl_torch/native/src/effects.rs`, `cubecl_torch/native/src/reduction/analysis.rs`, `cubecl_torch/native/src/reduction/emit/{mod,chains,combine}.rs`, `cubecl_torch/native/src/plan.rs`.
- **Python Inductor backend**: `cubecl_torch/inductor/admission.py`, `cubecl_torch/inductor/codegen.py`, `cubecl_torch/inductor/legality.py`, `cubecl_torch/inductor/bridge_legality.py`, `cubecl_torch/inductor/tuning.py`.
- **Tests, inventory & docs**: `cubecl_torch/testing/test_indirect_reductions.py`, `cubecl_torch/testing/test_node_fallback.py`, `cubecl_torch/testing/coverage_inventory.{py,md}`, `cubecl_torch/testing/results/indirect-reductions/`, `docs/architecture.md`.
- **No CubeCL/CubeK source modifications required**: reuses existing `RequireOp`, `effects::emit`, and cooperative scalar reduction emitters.
