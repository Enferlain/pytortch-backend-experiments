# Proposal

## Why

The Checkpoint 2 graceful-fallback scoreboard shows that dynamic symbolic indexing — `Max()` in sliced-view layouts (`4z8.18`) and dynamic non-trivial positive divisors/moduli (`4z8.22`, such as GroupNorm `s_C // 32`, `(s**2) // s`, `s - (s + 1) // 2`, and conv/pool spatial divisors) — accounts for every remaining `inner_graph_fallback` on `anima` (`617.5 ms`, 73% of GPU time), all 3 remaining `inner_graph_fallback` regions on `sdxl`, and all 4 index-blocked `inner_graph_fallback` regions on `kohaku_moss_ops`. Supporting `max`/`min` as first-class signed-`int64` index/rule operations and lifting proven/guarded positive launch-invariant divisors into CubeCL's existing positive `int64` scalar ABI resolves both classes generally with zero unsound positivity assumptions and zero changes to the runtime bridge ABI.

## What Changes

- **First-class `max` and `min` in the signed-`int64` index and rule language (`4z8.18`):**
  - Extend descriptor index/rule ASTs with n-ary `max` and `min` (`arity >= 2`) across Python (`cubecl_torch/compiler/indexing.py`, `descriptor.py`, `runtime/rules.py`, `runtime/validation.py`) and Rust (`native/src/semantic/validate.rs`, `native/src/semantic/emit.rs` using `SMaxOp`/`SMinOp`, `native/src/effects.rs`, and `native/bridge/src/composed/semantic.rs`).
  - Extend structural positivity (`is_positive_domain` / `positive_index`): `max(a, ...)` is structurally positive if any operand is structurally positive (e.g., `Max(1, s - 1)`), and `min(a, ...)` is structurally positive if all operands are structurally positive.
  - Extend conservative integer interval bounds (`_index_range` in `runtime/validation.py`) with exact tight `max`/`min` bounds.
- **General launch-invariant positive-divisor proving and host-scalar lifting (`4z8.22`):**
  - Extend `indexing.encode` with an optional `lift_positive_divisor` hook (preserving strict structural-only validation when omitted, e.g., standalone descriptor compiler and all 336 strict corpus cases).
  - In Inductor (`admission.py`, `codegen.py`, `operand_layout.py`), when a `FloorDiv`, `Mod`, or `ModularIndexing` divisor/modulus is not structurally positive in the descriptor AST:
    - Require the divisor expression to be launch-invariant (no loop iteration coordinates, reduction coordinates, or indirect tensor SSA values) and recursively encodable (so any inner divisor is also proven/guarded positive).
    - Resolve `V.graph.sizevars.remove_precomputed_replacements(div)` so `ShapeEnv` evaluates real shape symbols.
    - Prove positivity via `V.graph.sizevars.statically_known_gt(raw, 0)` (zero new guards; works for backed and constrained unbacked symbols) or, for backed symbols only, guard `raw > 0` via `V.graph.sizevars.evaluate_expr(raw > 0)` during codegen (with side-effect-free `shape_env.guarding_hint_or_throw(raw) > 0` check during `pre_fusion` admission so `rejections="all"` and Pass 2 probes never leak guards). Never assume positivity on unprovable unbacked symbols.
    - Lift each proven/guarded launch-invariant divisor into a deduplicated `ScalarParam(dtype="int64", positive=True)` slot (reusing an existing bare symbol's slot when lifting a non-`is_positive` `Symbol` like `s26`), passing the host-evaluated expression via `V.graph.wrapper_code.codegen_sizevar(raw)` (with `ensure_size_computed` for any precomputed size symbols) and enforcing the 32-scalar ABI limit cleanly via `UnsupportedCubeCL`.
    - Both compile-time Dynamo guards and runtime `pack_scalars` (`positive=True` > 0 check) enforce soundness on every launch.
- **Non-goals:**
  - Not implementing `Abs()` reflect-pad indexing (`4z8.26`), float64 index constants (`4z8.8`), multi-dimensional logical reductions (`4z8.7`), user-visible mutation/aliasing (`4z8.9`), or arbitrary loop-dependent (non-launch-invariant) divisors.
  - Not changing the schema-5 descriptor/bridge binary ABI or altering any of the 336 existing strict corpus manifest records.

## Capabilities

### New Capabilities

- `symbolic-indexing`: Target-neutral signed-`int64` symbolic index and rule expression language covering `max`/`min` operations, structural positivity rules, interval bounds, and Inductor launch-invariant positive-divisor proving, guarding, and host-scalar lifting.

### Modified Capabilities

*(None — existing specs are preserved without breaking changes; `symbolic-indexing` defines the index/rule contract across compiler, runtime, bridge, and Inductor front end.)*

## Impact

- **Python compiler & runtime:** `cubecl_torch/compiler/indexing.py`, `cubecl_torch/compiler/descriptor.py`, `cubecl_torch/runtime/rules.py`, `cubecl_torch/runtime/validation.py`.
- **Python Inductor front end:** `cubecl_torch/inductor/admission.py`, `cubecl_torch/inductor/codegen.py`, `cubecl_torch/inductor/operand_layout.py`.
- **Rust compiler & bridge:** `cubecl_torch/native/src/semantic/validate.rs`, `cubecl_torch/native/src/semantic/emit.rs`, `cubecl_torch/native/src/effects.rs`, `cubecl_torch/native/bridge/src/composed/semantic.rs` (requires native release rebuild).
- **Tests & docs:** New unit/GPU tests for `Max`/`Min`, dynamic GroupNorm (`4z8.22`), sliced dynamic views (`4z8.18`), unbacked symbol soundness, guard invalidation/recompilation on `C < groups` and empty slices, updated Pass 2 triggers in `test_node_fallback.py`, live docs (`docs/architecture.md`, `cubecl_torch/testing/coverage_inventory.{py,md}`), and scoreboard re-qualification on `anima`, `sdxl`, and `kohaku_moss_ops`.
