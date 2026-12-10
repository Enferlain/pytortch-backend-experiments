# Proposal

## Why

Milestone 2A (`multi-reduction-compose`) generalized the ecosystem composed-reduction path (`sources/cubek` `ComposeProgram` + `cubecl_torch/native/bridge/src/composed.rs`) to arbitrary barrier DAGs of scalar `sum`/`max`/`min` reductions, leaving coupled Welford reductions (`welford_reduce` and `welford_combine` with `(mean, m2, weight)` accumulators) as the main contiguous-row normalization family still routed to the frozen legacy native catalog (e.g., `F.layer_norm` at `D >= 1280`, unsplit `torch.var_mean` at `D >= 1280`, mixed Welford+sum kernels, and unmasked split `GroupNorm`/`var_mean` stages). Adding a first-class coupled `Welford<E, N>` carrier in `sources/cubecl/crates/cubecl-tile` (bead `pytortch-backend-experiments-8im`) and plugging `WelfordReduce` / `WelfordCombine` directly into the existing coupled-ready `ComposeProgram`, `ComposeCandidate`, and `select_by_rule` infrastructure removes the last major normalization blocker before native-plan retirement — without adding any backend-local Welford templates or per-shape admission hacks.

## What Changes

- **Coupled Welford carrier in `cubecl-tile` (`sources/cubecl/crates/cubecl-tile/src/algebra/welford.rs`, bead `8im`):**
  - Add `Welford<E, N>` (`mean`, `m2`, `weight` vector lanes) alongside `Indexed`, `TopK`, and `TopValues`, implementing identity `(0, 0, 0)`, NaN-propagating single-element lift `single(x) = (x, select(is_nan(x), x, 0), 1)`, external partial normalization `from_partial` (sanitizing zero-weight partials and propagating `NaN` from `mean` to `m2` on non-empty partials), incremental single-value update (`accumulate_value`, with first-element peel), guarded Chan parallel combine (`combine` with exact zero-weight identity semantics in both operand positions for valid and nonfinite payloads, equal-infinity `delta = 0`, and Triton's left-to-right `m2` product), balanced pairwise vector-lane reduction (`reduce_lanes`), and descending butterfly XOR cross-unit reduction (`across`) with leader broadcast so every unit in a row observes the exact same `(mean, m2, weight)`.
- **Coupled Welford items in CubeK compose (`sources/cubek/crates/cubek-microkernel/src/compose/`, `sources/cubek/crates/cubek-reduce/src/compose/`):**
  - Extend `ReduceItemKind` with `WelfordReduce` (`input_arity = 1`, `accumulator_state_arity = 3`, `result_arity = 3`) and `WelfordCombine` (`input_arity = 3`, `accumulator_state_arity = 3`, `result_arity = 3`) without changing the `ComposeProgram` trait signatures.
  - Accumulate Welford items per vector lane (`Welford<Acc, N>`, using Triton's independent accumulator count as a physical starting point while avoiding per-iteration lane-combine overhead — with actual accuracy established empirically by paired-band qualification), fold vector lanes once after the unit loop, and reuse the existing `max_result_arity`-sized shared slabs, `Unit`/`CubeGroups`/`Plane`/`Cube` topologies (`HeldRow` and `Streaming`, built via a minimal `Cube` vertical slice before expanding remaining topologies), and `ComposeCandidate::select_by_rule`.
  - Distinguish internal accumulator state arity from projected result arity and account for coupled accumulator plus temporary register pressure in both `HeldRow` and `Streaming` preparation (`ComposeHeldShape`, `prepare_setting`, `estimate_prepared`) so high-live, wide-vector, or wide-cube Welford configurations transition cleanly with zero local-memory spills.
- **Bridge, legality, fixtures, and qualification (`cubecl_torch/native/bridge/src/composed.rs`, `cubecl_torch/inductor/legality.py`, `cubecl_torch/testing/`):**
  - Lower `welford_reduce`, `welford_combine`, and `reduction_component` (`index in 0..3`) through `SemanticStageDag` and `ComposeProgram` (`eval_barrier_*` pushes 1 operand vector for `welford_reduce` and 3 operand vectors for `welford_combine`; `eval_outer` binds each `reduction_component` directly to its `reduced_results` projection and broadcasts live scalars via the existing `OuterLive` `outer_words` path).
  - Keep masked split Welford stages (e.g., ragged split stage 0 of `var_mean 8x300000` or `GroupNorm 1x640x32x32`), non-contiguous layouts, integer reductions, and `argmax`/`argmin` explicitly refused with named reasons (masked reductions stay tracked on `4z8.25`).
  - Gate Milestone 2B admission behind experimental pinning until dual-GPU qualification on RTX 3080 and RTX 3090 passes against Inductor+Triton (`mean-variance-reductions` accuracy band, exact weights, NaN/Inf/constant-row/empty-partial semantics, split stages qualified both independently and end-to-end including mixed native masked-producer + ecosystem combine execution, fixed-clock `ncu`, CUPTI, warm-host, and cold-first-call timing), then admit by default and verify with `compute-sanitizer`, matched RTX 3090 scoreboard, corpus manifest diff review, and full `pytest -n 4`.

## Capabilities

### New Capabilities

_(None — Milestone 2B extends the existing `composed-reductions` capability under the existing `mean-variance-reductions` numerical contract.)_

### Modified Capabilities

- `composed-reductions`: Extend composed-reduction admission, semantics, ecosystem physical realization, and refusal contracts to cover coupled `welford_reduce` and `welford_combine` items (with `reduction_component` projections, mixed Welford+scalar barriers, unmasked split combine stages, and exact weight/special-value/single-row-broadcast semantics) through `ComposeProgram` and `ComposeCandidate::select_by_rule`, while preserving named refusals for masked reductions and unsupported layouts.

## Impact

- **Ecosystem sources (`sources/`):**
  - `sources/cubecl/crates/cubecl-tile/src/algebra/` (new `welford.rs` + module re-export + harness unit tests)
  - `sources/cubek/crates/cubek-microkernel/src/compose/{traits,held,ownership}.rs`
  - `sources/cubek/crates/cubek-reduce/src/compose/{candidate,select}.rs` and `tests/compose.rs`
  - `sources/NOTES.md`
- **Backend & runtime (`cubecl_torch/`):**
  - `cubecl_torch/native/bridge/src/composed.rs` (Welford item parsing, `reduction_component` projection, 3-input `welford_combine` replay, GPU unit tests)
  - `cubecl_torch/inductor/legality.py` (`COMPOSED_REDUCTION_TYPES` / Welford admission & post-qualification default admission)
  - `cubecl_torch/testing/` (captured Welford fixtures in `multi_reduction_fixtures.json`, legality/contract tests, `composed_qualify.py` M2B suite + dual-GPU band/timing JSONs + `results/welford-compose-carrier.md`, corpus `manifest.json`)
  - `docs/architecture.md` and bead `pytortch-backend-experiments-8im`
- **No breaking changes** to `ComposeProgram` trait signatures, `ReduceCandidate`, `KernelArtifact` wire format, or existing Milestone 1 / Milestone 2A scalar composed-reduction paths.
