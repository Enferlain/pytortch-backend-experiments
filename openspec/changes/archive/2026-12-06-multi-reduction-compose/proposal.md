# Proposal

## Why

Milestone 1 (`composed-reduction-bridge`) proved generic Inductor-to-CubeK composed lowering for a single `float32`-accumulated `sum` reduction with reduction-scope stores, covering RMSNorm forward/backward and Softmax backward. Real transformer and diffusion workloads immediately hit the next wall: Softmax forward (`max → sum`), LogSoftmax / LogSumExp (`max → sum` + `log`), persistent LayerNorm forward (`sum → div_rn → sum`), LayerNorm backward `dx` (two independent `sum`s in one pass), `var_mean`, `cosine_similarity` (independent + dependent barriers, outer-only store), and `min`/`max` normalizations all still fall back to legacy native reduction plans because Milestone 1 is restricted to one barrier, one `sum` reduction, and at least one reduction-scope store, and `log` is missing from the shared semantic operation vocabulary.

## What Changes

This change delivers **Milestone 2A (`multi-reduction-compose`)**, the first of two bounded Milestone 2 changes (followed by Milestone 2B `welford-compose-carrier` for coupled Welford `(mean, m2, weight)` accumulators):

- **Generalized `ComposeProgram` ecosystem contract (`sources/cubek`):** Replace Milestone 1's fixed `ComposeStage0` / `ComposeOuterStage` / `ComposeStage1` hook trio with a barrier-indexed `ComposeProgram` contract (`#[unroll] for k in 0..K`, `M_k >= 1` reductions per barrier) designed from the beginning to carry both scalar monoids and coupled multi-value accumulator states with explicit result projections—implementing scalar reductions (`Sum`, `Mean`, `Prod`, `Max`, `Min`) in 2A so 2B can add `Welford` / `WelfordCombine` without another composition-interface redesign.
- **Generalized multi-reduction semantic DAG & liveness (`cubecl_torch/native/bridge`):** Extend `SemanticStageDag` and its bridge lowering to support:
  - **Independent (parallel) reductions** within a barrier (e.g., `layernorm_bwd dx`, `minmax_norm`, `two_sum_stats`, `dual_norm`),
  - **Dependent reduction barriers** across `K >= 1` stages (e.g., `softmax_fwd`, `log_softmax_fwd`, `layernorm_fwd` two-pass persistent `D <= 1024`, `two_pass_zscore`),
  - **Mixed independent + dependent compositions** (e.g., `cosine_similarity`: 2 parallel `sum`s in Barrier 0 feeding 1 dependent `sum` in Barrier 1),
  - **Outer-only and dual-scope outputs** (`PerElement(K)` optional, covering `cosine_sim`, `var_mean`, `logsumexp`, and multi-stat outer reductions).
- **Physical realization & multi-barrier retention boundary (`sources/cubek`, `cubecl_torch/native/bridge`):**
  - Treat shared traversal and shared synchronization as physical realization choices in CubeK rather than semantic requirements, preserving the extension boundary for independently scheduled and multi-launch realizations.
  - Generalize per-element and per-outer liveness across arbitrary barrier cuts `[def_stage, last_use_stage]` and expose retention, representation, dead-slot reuse (e.g., overwriting dead `x` with `e = exp(x - m)` in register-held Softmax), and recomputation alternatives to CubeK rather than expanding bridge-local heuristics. (A full hybrid per-value optimizer remains out of scope and tracked on `zah.13`.)
  - Generalize contiguous-row layout agreement to outer-only multi-reductions and preserve explicit named refusals for unsupported layouts (such as strided-column `layernorm_bwd dw+db` stage 1).
- **Explicit numerical semantics & generic `log` op:**
  - Preserve `div_rn` (used by Inductor's `welford_two_pass`), cast semantics, NaN-preserving `Max`/`Min`, nonfinite behavior, and permitted FMA contraction across all barrier stages.
  - Add natural logarithm (`log` → `cubecl_ir::dialect::math::LogOp`) through the shared semantic operation vocabulary (`admission.py`, `semantic.rs`, ordinary op-level tests), unlocking `log_softmax` and `logsumexp` generically rather than as Softmax-specific functionality.
- **Reproducible qualification & staged rollout:**
  - Preserve the existing Milestone-1 single-reduction path and coverage throughout migration, prove a minimal end-to-end multi-reduction vertical slice before expanding all ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`), preserve captured Inductor descriptors as reproducible qualification fixtures, and qualify on both RTX 3080 and RTX 3090 against Inductor+Triton before enabling default admission.
  - Record a native-plan retirement hypothesis mapping which legacy plans in `cubecl_torch/compiler/plan.py` become eligible to retire only after complete coverage and dual-GPU qualification (no deletions in 2A).

### Non-goals (Explicitly Deferred)

- Coupled `Welford` / `WelfordCombine` accumulators (`layernorm_fwd D >= 1280`, `native_group_norm`, `var_mean D >= 4096`) and retiring `welford_catalog()` — deferred to Milestone 2B (`welford-compose-carrier`, bead `8im`).
- Workload-specific Softmax, LayerNorm, or GroupNorm templates — all remain qualification workloads exercising the generic composition path.
- Hybrid per-value held+streaming optimizer (`zah.13`), non-selected narrow-parallelism streaming accuracy (`zah.14`), explicit CubeCL IR loop-unrolling attribute (`zah.15`), warm host dispatch (`17v`), plain/fused cold first-call (`zah.11`), strided-column multi-reductions (`layernorm_bwd dw+db`), masked/indirect reductions (`cross_entropy`), and multi-dim unflattened reductions (`4z8.7`, `4z8.22`).

## Capabilities

### New Capabilities

_(None — extends existing `composed-reductions` and `float-arithmetic` durable capabilities.)_

### Modified Capabilities

- `composed-reductions`: Generalize from Milestone 1 single-`sum` reduction-scope compositions to Milestone 2A multi-reduction compositions (independent reductions, dependent barriers, mixed independent/dependent compositions, `sum`/`max`/`min`/`prod` scalar monoids, outer-only and dual-scope outputs, coupled-ready `ComposeProgram` contract with result projections, multi-barrier liveness and ecosystem-owned retention/slot-reuse/recomputation boundary, generalized outer-only layout agreement, and explicit `div_rn`/NaN/cast preservation).
- `float-arithmetic`: Add generic floating-point natural logarithm (`log`) through the shared semantic operation vocabulary across all kernel classes with op-level special-value and accuracy tests against Inductor+Triton and eager.

## Impact

- **`sources/cubek`** (`crates/cubek-microkernel/src/compose/`, `crates/cubek-reduce/src/compose/`): Generalized `ComposeProgram` trait, `BarrierSpec` / `ReduceItemSpec` (scalar + extensible coupled projection contract), multi-barrier `HeldRow` slot-reuse & `Streaming` ownership microkernels, multi-reduction work-item/selection rules, and unit/GPU tests.
- **`cubecl_torch/inductor/`** (`admission.py`, `legality.py`, `bridged.py`): Add `"log"` to `OP_RULES`; generalize `COMPOSED_REDUCE` admission and outer-only layout agreement while preserving named refusals for unsupported layouts/ops and Milestone-1 behavior.
- **`cubecl_torch/native/src/semantic.rs`**: Add `"log"` → `LogOp` to the shared semantic operation vocabulary (used by both native compilation and bridge replay).
- **`cubecl_torch/native/bridge/src/composed.rs` & `lib.rs`**: Generalize `SemanticStageDag` per-barrier liveness (`0..K`), layout checking for outer-only compositions, `ComposeProgram` replay implementation over `emit_with_seeds`, and opaque candidate/selection bridge APIs.
- **`cubecl_torch/testing/`**: Op-level `log` tests, reproducible captured Inductor descriptor fixtures, multi-reduction exactness/contract/dynamic/nonfinite tests, extended dual-GPU `composed_qualify.py` qualification, and updated manifest/scoreboard verification.
