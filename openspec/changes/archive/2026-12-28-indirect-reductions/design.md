# Design

## Context

See [proposal.md](proposal.md) for motivation. Currently (`HEAD = bb5f070bc`):
- Pointwise indirect indexing (`ops.indirect_indexing` → `"indirect"` SSA op with `RequireOp` device bounds check) is implemented in `effects.rs` and `codegen.py` for schema-4 pointwise kernels without subblocks.
- `admission.py::indirect_reasons` rejects any node with `node.is_reduction() or node._body.subblocks` (`"indirect reduction/lazy subblock scheduling unsupported"`).
- `codegen.py::indirect_index` only handles pointwise `range_trees[0]` (not schema-3 `range_trees[1]` reduction coordinate), and `codegen.py::masked` does not scope `self.indirect_values`.
- `reduction/analysis.rs` validates via `semantic::validate_ops` (which has no `"indirect"` or `checked_index`), and `dependencies()` only walks `op["args"]` (missing `{"op": "value", "id": ...}` inside `op["index"]`).
- `reduction/emit/` already guards every active reduction/store body inside `coordinate < reduction_extent` and `outer < outer_extent`, so padded lanes never execute `body`.

**Architecture alignment:** Moves toward `docs/architecture.md` by closing the remaining real missing capability in the `core` family (`4z8.25`) using our existing `effects::validate_region`/`effects::emit` and cooperative scalar reduction emitters without inventing a new physical strategy. CubeK (`sources/cubek`) `cubek-reduce` does not currently support data-dependent indirect/masked `RequireOp` reads, so indirect reductions stay on the native scalar cooperative path (`bridge_legality.py` and Rust bridge continue refusing them cleanly), leaving CubeK generalization as a clean future migration path once native correctness and semantics are established.

## Goals / Non-Goals

**Goals:**
- Admit bounds-checked indirect indexing inside schema-3 reduction kernels (including split reductions with `masked` Stage-0) and inside `masked` pointwise/reduction subblocks.
- Keep non-indirect reductions 100% bit-identical (`semantic::emit`, zero manifest diffs).
- Guarantee padded/masked lanes never execute `RequireOp` traps.
- Select in-band scalar reduction plans deterministically without empirical multi-candidate tuning (preserving zero tuning-time trap risk and fast warp-shuffle execution).

**Non-Goals:**
- Vectorizing indirect loads (`vector_width > 1` remains refused on indirect kernels).
- Admitting `atomic_add`, RNG, or FP8 inside reduction kernels, or indirect `FloorDiv`/`Mod` addressing.
- Fusing indirect nodes across separate `SchedulerNode`s (`fusion_allowed` keeps `indirect_vars` refused).
- Extending CubeK `FUSED_REDUCE`/`COMPOSED_REDUCE` to indirect/masked gathers.

## Decisions

### Decision 1: Unify `effects::validate_region` Across Schema 4 and Schema 3
Add `allow_fp8: bool` and `allow_atomic_rng: bool` parameters to `effects::validate_region` and expose `pub(crate) fn validate_reduction_op(...)` (`allow_fp8 = false, allow_atomic_rng = false`).
- `reduction/analysis.rs::validate_description` maintains `let mut checked = HashSet::new()` alongside `types` and calls `effects::validate_reduction_op` for each bound op, validating `"indirect"`, `checked_index` on `"load"`/`"store"`, and nested `"masked"` bodies with scoped `inner_checked` while rejecting `atomic_add`, RNG, and FP8.
- **Alternative considered:** Duplicating `indirect`/`checked_index` validation inside `reduction/analysis.rs`. Rejected to preserve a single validation source of truth.

### Decision 2: Indirect Dependency Closure & Outer-Store Guard in `reduction/analysis.rs`
Add `index_value_ids(v: &Value) -> Vec<&str>` to extract every `{"op": "value", "id": id}` leaf from `op["index"]` (recursing through `args` of `add`/`mul`/`max`/`min`/`abs`/`where`/predicates).
- `dependencies()` walks `op["index"]` in both top-level ops and inside `masked` `region()` helpers.
- The outer-store reduction-coordinate check walks `store["index"]` as well as `store["args"][0]`, rejecting any outer-scope store whose address or value transitively depends on a reduction-varying indirect index.

### Decision 3: Scoped `indirect_values` & Reduction-Aware `indirect_index` in `codegen.py`
- In `codegen.py::indirect_index`: when `self.reduction_kernel`, substitute `reduction.index_sym()` with a sentinel `marker` mapped to slot `-1`, map `indirect_values` to slots `-2 - idx`, and rewrite `-1` → `{"op": "reduction"}` and `slot < -1` → `{"op": "value", "id": ssa}` (preserving exact `-1 - idx` mapping for pointwise kernels).
- In `codegen.py::masked`: save and restore `self.indirect_values` (`dict(outer_indirect)`) alongside `operations`, `semantic_cache`, and `cse`, preventing masked-body indirect SSA IDs from leaking outside the branch.

### Decision 4: Guarded `effects::emit` Dispatch in `reduction/emit/`
Record `has_indirect: bool` on `Kernel` (recursively checking `"indirect"` in `ops` and nested `"body"`).
- Add `Kernel::emit_ops`: calls `effects::emit` when `self.has_indirect`, else `semantic::emit` (zero IR change for all existing non-indirect reductions).
- Every scalar emission path in `chains.rs` (`private_chains`, `strided_chains`) and `combine.rs` (`stores` outer and reduction loops) already runs inside `coordinate < reduction_extent` and `outer < outer_extent` guards, ensuring padded/inactive lanes never execute `RequireOp`.

### Decision 5: Zero-Tuning Deterministic Scalar Plan Selection for Indirect Reductions
- In `legality.py`: use recursive `_ops_contain(ops, ("indirect",))`; keep pointwise indirect frozen to `scalar_pointwise_baseline`, while admitting scalar (`vector_width == 1`) native reduction plans (excluding `FINAL9` and bridged CubeK strategies) for schema-3 indirect reductions, subject to all existing numerical/compensated sum rules.
- In `tuning.py`: keep `effect_bypass` for pointwise indirect/mutation/non-explicit RNG; for schema-3 indirect reductions under `tuning != "baseline"`, pick deterministically from legal scalar plans (`plans`) without empirical timing:
  1. If `shared_tree_compensated` is in `plans` (required by long-row FP32 sum numerical policy), pick the widest `shared_tree_compensated` (`512` if admitted, else `256`).
  2. Else if `(extent <= 128 and outer >= 4) or (extent <= 1024 and outer >= 256)` and `independent_planes (32, 4, 1)` is in `plans`, pick `independent_planes (32, 4, 1)` (4 rows/workgroup, 0 barriers).
  3. Else prefer `plane_shared (512, 1, 1)` if admitted, else `plane_shared (256, 1, 1)` if admitted, else Welford `plane_shared (private_accumulators=4)` if Welford, else `shared_tree_reduction_baseline`.
- Under `tuning="baseline"`, indirect reductions stay on `shared_tree_reduction_baseline`.

## Risks / Trade-offs

- **[Risk] `effects::emit` loads on indirect reductions could lose L1 cache hints or test bounds validation.** → Mitigation: Forward `retained`/`streaming` cache hints and `validate` (`semantic::validate_access`) on `LoadOp`/`StoreOp` inside `effects::emit` so reread indirect-reduction buffers preserve L1 retention/streaming hints identically to `semantic::emit`.
- **[Risk] Indirect `set_indirect` inside a `masked_subblock` whose subblock also tries `atomic_add`.** → Mitigation: Explicitly verify in `admission.py::indirect_reasons` that all subblocks are `masked_subblock*` and that `atomic_add` is never present inside subblocks or reductions.
- **[Risk] Long indirect reductions on `float32` sums (`extent >= 2048`) need compensated accumulation to stay in Triton's accuracy band.** → Mitigation: `legality.py::numerical_reason` automatically enforces `shared_tree_compensated` for `float32` sums with `extent >= 2048`, and our deterministic selector picks it directly.
