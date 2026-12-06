# Design

## Context

See `proposal.md` for motivation and scope. Milestone 2A (`multi-reduction-compose`) already finalized the barrier-indexed `ComposeProgram` trait (`sources/cubek/crates/cubek-microkernel/src/compose/traits.rs`), comptime `BarrierSpec` / `ReduceItemSpec` (`input_arity`, `result_arity`), `max_result_arity`-sized shared slabs (`ownership.rs`), all four cooperative row-ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`) in both `HeldRow` and `Streaming` modes, and zero-tuning `ComposeCandidate::select_by_rule` (`sources/cubek/crates/cubek-reduce/src/compose/select.rs`).

Direct inspection of Inductor's generated schema-3 descriptors (`trace.EVENTS`) on pinned PyTorch confirms the exact Welford kernel shapes that reach our backend:
1. **LayerNorm forward (`D >= 1280`, e.g., `64x1280`, `4096x1280`, `4096x2048`, `300x4096`, `2048x8192`, `256x16384`, `f32`/`bf16`/`f16`):** unmasked, `K = 1, M_0 = 1`, `welford_reduce` (`args` len 1) + 3 `reduction_component` ops (`0=mean, 1=m2, 2=weight`), dual-scope stores (`['outer', 'outer', 'reduction']` in training mode, `['reduction']` in inference mode).
2. **Unsplit `var_mean` / `var` / `std` (`D >= 1280` `f32`, or `1`-row / `D > 32768` `16-bit`, e.g., `300x4096`, `2048x8192`):** unmasked, `K = 1, M_0 = 1`, `welford_reduce` + `reduction_component[0..3]`, outer-only stores (`['outer', 'outer']`).
3. **Mixed Welford + scalar reduction in one barrier (`((x - mean) / (std + eps), x.sum(-1))` at `300x4096`):** unmasked, `K = 1, M_0 = 2`, parallel `sum` + `welford_reduce`, dual-scope stores (`['outer', 'reduction']`).
4. **Unmasked split Welford stages:**
   - Even split stage 0 (`native_group_norm 1x320x64x64 k0`, `outer = 160, red_ext = 8192`): unmasked `welford_reduce`, outer-only `['outer', 'outer', 'outer']`.
   - Split final combine stage (`native_group_norm 1x320x64x64 k1` `32x5`, `native_group_norm 1x640x32x32 k1` `32x3`, `var_mean 8x300000 k1` `8x37`): unmasked **`welford_combine`** (`args` len 3: `mean, m2, weight`), outer-only stores (`['outer', 'outer', 'outer']` or `['outer', 'outer']`) over three contiguous buffers with identical layout.
5. **Ragged split stage 0 (`native_group_norm 1x640x32x32 k0`, `var_mean 8x300000 k0`):** `masked = True` (`masked` op around the load + `welford_combine` over `(x, 0, 1)`). Masked regions remain out of scope for Milestone 2B (tracked on `4z8.25`) and stay on the frozen native path with their existing named refusal.

**CubeK-first & upstream audit (`sources/cubecl`, `sources/cubek`):**
- `sources/cubecl/crates/cubecl-tile/src/algebra/` already defines `Carrier` alongside multi-field carriers `Indexed<E, N>`, `TopK`, and `TopValues`, but has no Welford `(mean, m2, weight)` carrier (`bead 8im`).
- `sources/cubek/crates/cubek-microkernel/src/compose/traits.rs` explicitly designed `ReduceItemSpec { kind, input_arity, result_arity }` and `ComposeSpec::max_result_arity()` for coupled accumulators without changing `ComposeProgram`.
- `sources/cubek/crates/cubek-reduce/src/compose/` already owns `ComposeCandidate`, `ComposeSetting`, `prepare_setting`, and `select_by_rule` across all 4 topologies (`HeldRow` and `Streaming`).
- Therefore Milestone 2B builds **directly in `cubecl-tile` and `cubek-microkernel` / `cubek-reduce`**, reusing `ComposeProgram` and `ComposeCandidate` unchanged rather than introducing a parallel Welford routine or native plan.

**Direction vs target architecture (`docs/architecture.md`):** Moves squarely **toward** the target architecture — retiring the legacy native Welford plan catalog (`welford_catalog()`, `welford_plan_reason`, `private_merge = "lanes"` / `"halving"` heuristics) for all unmasked contiguous-row Welford workloads in favor of one ecosystem carrier and zero-tuning `select_by_rule`.

## Goals / Non-Goals

**Goals:**
- Implement a first-class coupled `Welford<E, N>` algebra type in `sources/cubecl/crates/cubecl-tile/src/algebra/welford.rs` matching Triton's exact incremental update, guarded Chan combine, exact-weight, NaN/Inf/constant-row, and broadcast-consistency semantics.
- Extend `ReduceItemKind` (`WelfordReduce`, `WelfordCombine`) inside `cubek-microkernel::compose` and `cubek-reduce::compose` with zero breaking changes to `ComposeProgram` or `ComposeCandidate`.
- Preserve Triton's multi-lane Welford accuracy band (`wide-reduction-workgroups` mechanism: one Welford accumulator per vector lane `Welford<Acc, N>` with first-element peel, folded once across vector lanes after the unit loop) across all four topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`) in both `HeldRow` and `Streaming` modes.
- Support `welford_reduce`, `welford_combine`, `reduction_component` projections, mixed Welford+scalar barriers, and multi-barrier Welford compositions generically in `cubecl_torch/native/bridge/src/composed.rs`.
- Qualify against Inductor+Triton on both RTX 3080 and RTX 3090 (accuracy band, exact weights, special values, fixed-clock `ncu`, CUPTI, warm host, cold first call) before enabling default admission.

**Non-Goals:**
- Masked reductions (`masked` op in ragged split stage 0 of `var_mean 8x300000` / `GroupNorm 1x640x32x32` — tracked on `4z8.25`).
- Non-contiguous strided-column multi-reductions (`layernorm_bwd K1`), `argmax`/`argmin`, or integer reductions (`4x9.18`).
- Moving physical retained-value allocation / hybrid per-value retention out of `composed.rs` (remains tracked separately on `zah.13`).
- Deleting legacy native Welford plans in this change (they remain as fallback for masked split stages and differential reference until `4z8.25` closes).

## Decisions

### 1. First-class `Welford<E, N>` carrier in `cubecl-tile::algebra::welford` (not shoehorned into `Monoid::Sum`)
- **Choice:** Add `#[derive(CubeType, CubeTypeMut, Clone, Copy)] pub struct Welford<E: Float, N: Size> { pub mean: Vector<E, N>, pub m2: Vector<E, N>, pub weight: Vector<E, N> }` in `sources/cubecl/crates/cubecl-tile/src/algebra/welford.rs` (re-exported from `cubecl_tile::algebra` and `cubecl_tile`), with explicit methods:
  - `Welford::identity() -> Self` (`(0, 0, 0)`)
  - `Welford::single(x: Vector<E, N>) -> Self` (`(x, 0, 1)`)
  - `Welford::accumulate_value(self, x: Vector<E, N>) -> Self` (exact `triton_helpers.welford_reduce` update: `delta = x - mean; weight = weight + 1; mean = mean + delta / weight; m2 = m2 + delta * (x - mean)`)
  - `Welford::combine(lhs: Self, rhs: Self) -> Self` (exact guarded Chan parallel combine matching `triton_helpers.welford_combine` + `native/src/reduction/combiner.rs:291-315`:
    - `delta = select_many(mean_a == mean_b, 0, mean_b - mean_a)` — prevents `inf - inf = NaN` on equal infinities;
    - `weight = w_a + w_b`;
    - `ratio = select_many(weight == 0, 0, select_many(w_a == 0, 1, w_b / weight))` — prevents `0/0 = NaN` AND guarantees exact `ratio = 1.0` when `w_a == 0` under approximate division so constant rows never drift by 1 ULP;
    - `mean = mean_a + delta * ratio`;
    - `spread = select_many(w_a == 0 || w_b == 0, 0, delta)` — prevents `inf * 0 = NaN` when an empty partial meets a large/overflowing `delta`;
    - `m2 = m2_a + m2_b + ((spread * spread) * w_a) * ratio` — preserves Triton's left-to-right product)
  - `Welford::reduce_lanes(self) -> Welford<E, Const<1>>` (balanced pairwise binary tree over `0..N`, mirroring `Monoid::reduce`'s `reduce_tree`)
  - `Welford::across(value: Welford<E, Const<1>>, #[comptime] share: UnitShare) -> Welford<E, Const<1>>`: descending butterfly XOR shuffles (`plane_shuffle_xor` over `mean`, `m2`, `weight` from highest bit to lowest, matching `carrier.rs::across_group`) followed by `plane_broadcast(total, 0)` for `UnitShare::Plane` (and `plane_shuffle(total, leader_lane)` for `UnitShare::Group` inside `ownership.rs`).
- **Why leader broadcast is mandatory:** Floating-point Chan `combine` is not bitwise commutative (`a * b != b * a` at 1 ULP on differing lanes), so butterfly XOR leaves lane `k != 0` with slightly different bits than lane `0`. Broadcasting lane `0` (or the group leader lane) guarantees `mean-variance-reductions`'s "One value per reduced row" invariant for fused per-element consumers (`x - mean`, `* rstd`).
- **Alternative rejected:** Implementing `Carrier` with a fake `Monoid::Sum` parameter. `Monoid` is strictly `{Sum, Prod, Max, Min}` and Welford is its own coupled monoid; dedicated methods on `Welford<E, N>` keep the algebra honest while mirroring `Indexed<E, N>`'s exact module structure and `#[cube(harness)]` unit-test coverage.

### 2. Per-vector-lane Welford accumulators (`Welford<Acc, N>`) with first-element peel
- **Choice:** For every Welford item in a barrier, each unit maintains a vector-width accumulator `Welford<Acc, N>` (1 independent `(mean, m2, weight)` lane stream per vector lane) across its strided line pass, rather than folding `N` vector lanes to 1 scalar on every line:
  - For `WelfordReduce`: the first active line initializes the accumulator via `Welford::single(x)` (`is_first` peel — compile-time `i == 0` when `exact_multiple` in `HeldRow`, or a runtime `has_value: bool` guard when non-exact/streaming); subsequent active lines update via `Welford::accumulate_value(acc, x)`.
  - For `WelfordCombine`: each active line reads 3 operand vectors `(mean, m2, weight)` from `reduced_inputs[in_offset..in_offset+3]` and updates via `Welford::combine` (initializing directly on the first active line).
  - For scalar `N == 1` (`vector_width == 1`) with `n_lines >= 4` (odd extents like `D = 129`, `773`, `2049`), keep 2 or 4 independent scalar `Welford<Acc, Const<1>>` accumulators (matching Milestone 2A's `1/2/4` proportional accumulator rule and `welford_plan_reason`'s 4-accumulator scalar structure) and pairwise-combine them once after the loop.
  - Once the unit's line pass finishes, call `Welford::reduce_lanes(acc)` **once** to obtain the unit's scalar `Welford<Acc, Const<1>>` before cross-unit reduction.
- **Why (taking Triton's mechanism):** Proven in `wide-reduction-workgroups` (`legality.py:1053-1075`): on long `float32` rows (`D > 2048`), Triton runs `R0_BLOCK = 2048` independent Welford lane streams across the row and combines them only at the end. With `planes = 16` (`512` threads) and `N = 4`, `Welford<f32, 4>` yields `2048` independent lane streams — matching Triton's tree depth and rounding order while also **avoiding** `N - 1` expensive `welford_combine` divisions per loop iteration.
- **Alternative rejected:** Folding `N` lanes into 1 scalar Welford per iteration (previously failed `float32` Welford band on `2048x8192` and `300x4096` and cost extra divisions per line).

### 3. Reusing `ComposeProgram`, `BarrierSpec`, `ReduceItemSpec`, and shared slabs unchanged
- **Choice:** Extend `ReduceItemKind` in `cubek-microkernel::compose::traits.rs`:
  ```rust
  pub enum ReduceItemKind {
      Scalar(ReduceOperation),
      WelfordReduce,   // input_arity = 1, result_arity = 3 ([mean, m2, weight])
      WelfordCombine,  // input_arity = 3 ([mean, m2, weight]), result_arity = 3 ([mean, m2, weight])
  }
  ```
  No method signature on `ComposeProgram` changes:
  - `eval_barrier_held` / `eval_barrier_streaming` push `barrier_spec.total_input_arity()` vectors into `reduced_inputs: &mut Sequence<Vector<Acc, N>>` (1 for `Scalar`/`WelfordReduce`, 3 consecutive `[mean, m2, weight]` for `WelfordCombine`).
  - `ownership.rs` tracks comptime `in_offset` and `res_offset` while unrolling `m in 0..m_items`, storing scalar items (`1` `Acc`) and Welford items (`3` `Acc`s) into the **same** flat `Sequence<Acc>` and **same** `max_result_arity`-sized `Shared<[Acc]>` slab (`Unit`, `CubeGroups` Shuffles & Halving, `Plane`, `Cube` — sharing one `sync_cube()` across all items in the barrier, including mixed `[Scalar(Sum), WelfordReduce]`!).
  - `eval_outer` receives `reduced_results: &Sequence<Acc>` of length `total_result_arity`, reading `reduced_results[res_offset + component_index]` (`0=mean, 1=m2, 2=weight`) for every `reduction_component` op.
- **Register & shared-memory budgeting (`held.rs`, `candidate.rs`, `select.rs`):**
  - Extend `ComposeHeldShape::fit_for_barriers` (and `estimate_prepared`) to take a barrier accumulator-register count computed from `ComposeSpec` + `vector_width` + `lines_per_unit`: each `Scalar` item uses `accs_per_item` regs (`1/2/4`), while each Welford item uses `3 * vector_width` regs (when `vector_width > 1`) or `3 * accs_per_item` regs (when `vector_width == 1`).
  - Verify `Shared<[Acc]>` allocation in `Cube` (`planes * max_result_arity * sizeof(Acc)`) and `CubeGroups` `Halving` (`units * max_result_arity * sizeof(Acc)`) handles `max_result_arity >= 3` cleanly across all 4 topologies.
  - Keep `select_by_rule` generic and geometry/cost-driven: verify during Task 4.1–4.2 whether `mem_lines` plane selection needs any adjustment for Welford (e.g., ensuring `planes = 16` is chosen where `D >= 2048` `f32` needs 2048 lane streams to stay in Triton's band, or where `HeldRow` saves a full DRAM pass on `LayerNorm` `D = 1280..8192`).

### 4. Bridge lowering of `welford_reduce`, `welford_combine`, and `reduction_component` (`composed.rs`)
- **Choice:**
  - `parse_reduce_item`: map `"welford_reduce"` → `ReduceItemSpec::welford_reduce()` (`args.len() == 1`) and `"welford_combine"` → `ReduceItemSpec::welford_combine()` (`args.len() == 3`).
  - `SemanticStageDag`: treat `op["op"] == "reduction_component"` as a projection node attached to its parent `reduction`'s barrier depth `k` (never incrementing barrier depth or reduction count). Any consumer op in `PerOuter(k)` or `PerElement(> k)` referencing a `reduction_component` id naturally sees an outer-scope value produced at barrier `k` — so `mean` used in `x - mean` (`PerElement(1)`) or `m2` used in `rsqrt(m2 / D + eps)` (`PerOuter(0)`) flows through the **exact existing** `OuterLive` / `outer_words` broadcast mechanism!
  - If an op references a Welford `reduction`'s own `id` directly (rather than via `reduction_component`), bind it to component `0` (`mean`), matching `native/src/reduction/combiner.rs::output`.
  - In `eval_barrier_held` / `eval_barrier_streaming`, push all `red.operand_ids` (1 for `welford_reduce`, 3 for `welford_combine`) as `Vector<f32, N>` into `reduced_inputs`.
- **Layout agreement for `welford_combine`:** All 3 partial buffers (`mean`, `m2`, `weight`) in split GroupNorm / split `var_mean` final stages share identical contiguous `[outer, splits]` shapes/strides, so `operand_layout.py::composed_operand_layout` agrees on them unchanged.

### 5. Staged gating and qualification-gated default admission (`legality.py`)
- **Choice:** Keep `welford_reduce` / `welford_combine` gated behind experimental pinning during implementation (Sections 1–3) so Milestone 1 / 2A default behavior is untouched while Welford is built and tested; enable default admission in `legality.py::cubek_qualification_reason` only in Section 4 after dual-GPU qualification on RTX 3080 and RTX 3090 passes against Inductor+Triton.

## Risks / Trade-offs

- **[Risk] Register pressure on `16-bit` (`N = 8`) or high-live `HeldRow` Welford kernels:** `Welford<f32, 8>` occupies `24` accumulator registers per Welford item (plus held `x` registers). → **Mitigation:** Model exact `3 * N` Welford accumulator registers in `ComposeHeldShape` and `estimate_prepared`, so `HeldRow` declines cleanly to `Streaming` before local-memory spilling, and verify `0` spills via `ncu` on both GPUs.
- **[Risk] Long `float32` Welford accuracy on `D = 2048..8192` if `select.rs` picks too few planes (`planes = 8` → 1024 lanes vs Triton's `R0_BLOCK = 2048`):** → **Mitigation:** Sweep all distinct `prepared_group` candidates and verify `select_by_rule` against Triton's band on `welford_reference` (`4096x1280`, `4096x2048`, `300x4096`, `2048x8192`, `256x16384`, normal & offset); if `planes = 16` is needed for Welford at `D >= 2048`, fix the plane heuristic directly in `sources/cubek/crates/cubek-reduce/src/compose/select.rs`.
- **[Risk] Approximate division (`div.full`) drift on constant rows or empty-partial `welford_combine`:** Under default `div.full`, `w_b / w_b` can round to `1 - ulp`, drifting constant-row means and giving nonzero `m2`. → **Mitigation:** Enforce exact `select(w_a == 0, 1.0, w_b / weight)` and `select(mean_a == mean_b, 0.0, mean_b - mean_a)` and `select(w_a == 0 || w_b == 0, 0.0, delta)` in `Welford::combine` plus `is_first` peel in `accumulate_value`, verified on constant rows, `NaN`, `±inf`, and short/ragged rows with empty lanes.
- **[Risk] Masked split Welford stages (`gn_f32_1x640x32x32 k0`, `vm_f32_8x300000 k0`):** Composed reductions still refuse `masked` ops until `4z8.25`. → **Mitigation:** Preserve explicit named refusal `"composed reduce: masked is not covered"` so masked split stage 0 stays cleanly on the legacy native path while unmasked split stage 1 (`welford_combine`) and unmasked stage 0 (`gn_f32_1x320x64x64 k0`) run on CubeK without graph breaks or accuracy loss.

## Migration Plan

1. **Section 1:** Capture reproducible schema-3 Welford descriptor fixtures (LayerNorm `D >= 1280` `f32`/`bf16`, unsplit `var_mean`, mixed `welford_reduce + sum`, unmasked split GroupNorm `k0` + `k1`, split `var_mean k1` `welford_combine`, plus negative masked split `k0`) and implement + unit-test `Welford<E, N>` in `sources/cubecl/crates/cubecl-tile/src/algebra/welford.rs`.
2. **Section 2:** Extend `ReduceItemKind` (`WelfordReduce`, `WelfordCombine`), `ownership.rs`, `held.rs`, `candidate.rs`, and `select.rs` in `sources/cubek`, and wire Welford + `reduction_component` lowering in `cubecl_torch/native/bridge/src/composed.rs`; verify all 4 topologies (`HeldRow` + `Streaming`), mixed Welford+scalar barriers, and GPU unit tests.
3. **Section 3:** Wire Python legality (`legality.py`, gated behind experimental pinning), dynamic-shape/CUDA-graph/free-threaded/special-value/exact-weight Python integration tests (`test_welford_compose.py`), and verify zero regressions on Milestone 1/2A.
4. **Section 4:** Extend `composed_qualify.py` with the Milestone 2B Welford suite (covering `welford_reference` normal/offset/special-value shapes, LayerNorm `D = 1280..16384`, `var_mean`, mixed Welford+sum, and unmasked GroupNorm/split combine stages), run dual-GPU band + fixed-clock `ncu`/CUPTI/cold-first-call timing on RTX 3080 and RTX 3090, fix any ecosystem deficiencies in `sources/`, enable default Milestone 2B admission, and verify with `compute-sanitizer`, matched RTX 3090 scoreboard, corpus `manifest_check`, lint/clippy/fmt, full `pytest -n 4`, and fresh read-only diff review.
5. **Rollback:** Default admission is controlled cleanly in `legality.py::cubek_qualification_reason`; reverting that single gate restores legacy native Welford routing with zero schema or runtime breakage.
