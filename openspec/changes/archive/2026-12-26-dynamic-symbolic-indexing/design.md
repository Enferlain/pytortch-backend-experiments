# Design

## Context

See `proposal.md` for motivation and scoreboard evidence.

Today, CubeCL's signed-`int64` index/rule expression language supports `constant`, `linear` (kernel indices only), `scalar`, `add`, `mul`, `floor_div`, and `mod` (plus `table` in Python `runtime/rules.py`). Both Python (`cubecl_torch/compiler/indexing.py:is_positive_domain`) and Rust (`cubecl_torch/native/src/semantic/validate.rs:positive_index`) enforce that every `floor_div` and `mod` divisor is structurally positive from positive constants, positive `int64` scalar slots, and sums/products thereof.

This rejects two broad, recurring Inductor dynamic-shape patterns:
1. **`Max()` / `Min()` in symbolic layouts and index trees (`4z8.18`):** Sliced dynamic views produce `Max(1, s - 1)`, `Max(1, (s + 1)//2)`, `Max(1, (s**2)//s)`, etc.
2. **Launch-invariant derived positive divisors (`4z8.22`):** Dynamic GroupNorm (`s_C // 32`), dynamic slices (`s - (s + 1)//2`, `2*s - 2*((s + 1)//2)`), dynamic quotient sizes (`s94 // s26`), and conv/pool spatial sizes (`((s0 - 1)//2)*((s1 - 1)//2) + ... + 1`) are positive at launch time, depend only on runtime shape symbols, and are already proven or guardable by PyTorch Inductor's `SizeVarAllocator` / `ShapeEnv`.

## Goals / Non-Goals

**Goals:**
- Support signed-`int64` `max` and `min` end-to-end across compiler, runtime, composed bridge, and Rust IR emission (`SMaxOp`/`SMinOp`).
- Support all launch-invariant positive divisors/moduli in Inductor graphs via Inductor's native `SizeVarAllocator` (`statically_known_gt` + backed `evaluate_expr` guards) lifted into CubeCL's existing `ScalarParam(dtype="int64", positive=True)` ABI.
- Keep `pre_fusion` admission strictly side-effect-free with respect to `ShapeEnv` guards (compatible with `rejections="all"` and Pass 2 recovery rollback).
- Preserve layer boundaries (`compiler/` and `runtime/` never import Inductor/Dynamo) and preserve all 336 strict corpus manifest records with 0 diffs.

**Non-Goals:**
- Do not embed an ad-hoc SMT/algebraic prover in Rust `validate.rs`.
- Do not relax `positive_index` in Rust or weaken runtime `pack_scalars` `> 0` enforcement.
- Do not support `Abs()` (`4z8.26`), float64 index constants (`4z8.8`), or loop-dependent divisors.
- Do not use CubeK for this change (CubeK does not own PyTorch SymPy/Inductor descriptor index trees; CubeCL IR already exposes `SMaxOp`/`SMinOp` across all targets, which we reuse directly).

## Decisions

### Decision 1: First-class `max` and `min` ops in the index/rule AST (vs. guarding `Max` away in `ShapeEnv`)

**Choice:** Add n-ary `"max"` and `"min"` (`arity >= 2`) to the signed-`int64` index/rule AST across Python and Rust (`SMaxOp`/`SMinOp`).

**Rationale:** Guarding `Max(1, s - 1)` away via `s >= 2` would break dynamic generality when `s == 1` (forcing unnecessary Dynamo recompilations and failing on genuine empty slices where `Max(1, 0) == 1`). First-class `max`/`min` matches Triton's `max(1, ...)` lowering directly, requires zero extra guards, and naturally proves `Max(1, ...)` positive via structural `positive_index` (`any` branch positive for `max`, `all` branches positive for `min`).

**Files touched:**
- `cubecl_torch/compiler/indexing.py`: encode `sympy.Max`/`sympy.Min`, evaluate `max`/`min`, extend `is_positive_domain`.
- `cubecl_torch/compiler/descriptor.py`: extend `RULE_OPS` with `"max"`, `"min"`.
- `cubecl_torch/runtime/rules.py`: evaluate `"max"`, `"min"`.
- `cubecl_torch/runtime/validation.py`: extend `_is_pure_scalar` and `_index_range` (`[max(los), max(his)]` / `[min(los), min(his)]`).
- `cubecl_torch/native/src/semantic/validate.rs`: accept `"max" | "min"` in `check_index` (`arity >= 2`) and `positive_index`.
- `cubecl_torch/native/src/semantic/emit.rs`: emit `SMaxOp` / `SMinOp` in `index()`.
- `cubecl_torch/native/src/effects.rs`: accept `"max" | "min"` in `checked_index` and `address()`.
- `cubecl_torch/native/bridge/src/composed/semantic.rs`: evaluate `"max" | "min"` in `eval_index_expr`.

### Decision 2: Lift non-structurally-positive launch-invariant divisors into `ScalarParam(dtype="int64", positive=True)` (vs. relaxing Rust `validate.rs`)

**Choice:** Keep Rust `validate.rs:positive_index` strictly structural and lift any non-structurally-positive, launch-invariant Inductor divisor `div` into a deduplicated `int64` runtime scalar slot marked `"positive": True`, evaluated once on the host via `V.graph.wrapper_code.codegen_sizevar(raw)`.

**Rationale:**
1. **Zero ABI breakage & double soundness:** Reuses `ScalarParam(positive=True)` untouched across `descriptor.py`, `validate.rs`, `launch.py`, `tuning.py`, and the Rust bridge. Every launch enforces `div > 0` BOTH at the Dynamo guard level AND in `validation.pack_scalars`.
2. **Better device code:** Mirrors Inductor/Triton's host sizevar hoisting (`ks0`): computing `((s20 - 1)//2)*((s33 - 1)//2) + ... + 1` or `s_C // 32` once on the host avoids 64-bit integer divisions per GPU thread.
3. **Handles all algebraic shapes uniformly:** Works identically for `s_C // 32`, `(s**2) // s`, `s - (s + 1)//2`, `2*s - 2*((s + 1)//2)`, `s94 // s26`, and bare non-`is_positive` symbols (`s26`, reusing its existing slot while flipping `"positive": True`).
4. **Zero impact on existing structural expressions:** `encode()` checks `is_positive_domain(div, linear)` first; `lift_positive_divisor` only runs when structural positivity returns `False`. All 336 strict corpus manifest cases remain byte-identical.

**Alternatives considered:**
- *Expanding Rust `positive_index` to recognize `floor_div` or subtraction patterns:* Fragile, incomplete (cannot know `s_C >= 32` for `s_C // 32` or `s >= 2` for `s - (s+1)//2`), and duplicates `ShapeEnv` reasoning in Rust.
- *Unchecked runtime divisors with device-side guards:* Adds per-thread branches/UB risks and violates the descriptor ABI invariant that `SModFloorOp` / `floor_div` divisors are strictly positive.

### Decision 3: Side-effect-free `pre_fusion` admission vs. guarding during `CubeCLKernel` codegen

**Choice:** Split the positivity check cleanly between `admission.py` (pre-fusion) and `codegen.py` (kernel emission):
- Both resolve `raw = V.graph.sizevars.remove_precomputed_replacements(div)`, verify `raw` contains no forbidden symbols (iteration variables, reduction coordinates, or indirect tensor variables), and recursively encode `raw` (so inner divisors like `s26` in `s94 // s26` are also validated/lifted).
- **Static proof first (both layers):** `V.graph.sizevars.statically_known_gt(raw, 0)` — zero new guards, sound for both backed and constrained unbacked symbols (`torch._check(u0 >= 32)`).
- **Backed dynamic proof:** If not statically known `> 0`:
  - Refuse immediately if `has_free_unbacked_symbols(raw)` (never trigger `GuardOnDataDependentSymNode` or assume unbacked positivity).
  - In `admission.py` (`pre_fusion`): check side-effect-free `V.graph.sizevars.shape_env.guarding_hint_or_throw(raw) > 0` (never mutates `ShapeEnv.guards` during inventory scans or Pass 2 probes).
  - In `codegen.py` (`CubeCLKernel`): call `V.graph.sizevars.evaluate_expr(raw > 0)` to verify and install the exact Dynamo guard `raw > 0`.
- **`KernelArgs` and wrapper binding in `CubeCLKernel`:**
  - `self.runtime_symbols` may hold `str` (float64 unspec buffer), `sympy.Symbol`, or derived `sympy.Expr` (canonicalized with `remove_precomputed_replacements`).
  - `self.positive_runtime_symbols: set[sympy.Expr]` tracks runtime symbols proven/guarded `> 0` so bare `Symbol`s like `s26` keep one slot with `"positive": True` rather than duplicating.
  - Because PyTorch `KernelArgs.size(sym)` asserts `isinstance(sym, sympy.Symbol)`, register every free `Symbol` of a lifted expression via `self.args.size(sym)`.
  - In `call_kernel`, call `V.graph.wrapper_code.ensure_size_computed(sym)` for every free `Symbol` of every non-string entry in `self.runtime_symbols`, then emit `V.graph.wrapper_code.codegen_sizevar(s)`.
  - Enforce `len(self.runtime_symbols) <= 32` cleanly by raising `UnsupportedCubeCL` if exceeded.
- **Symbolic load layouts (`operand_layout.py` / `codegen.py:781`):**
  - Pass a read-only `lift_positive_divisor` into `symbolic_load_layout` that looks up already-registered lifted divisors in `final_slots` (using `remove_precomputed_replacements`) without mutating `self.runtime_symbols`, so dynamic composed/fused reductions (like dynamic GroupNorm) keep full block-layout resolution.

### Decision 4: `sympy.simplify` and `precomputed_replacements` consistency

In `CubeCLKernel.check_index`, `self.simplify_indexing(index)` may introduce `PRECOMPUTED_SIZE` symbols (`ps0`) before `sympy.simplify(expanded)`. Resolving `remove_precomputed_replacements` before checking `ShapeEnv` positivity and before canonicalizing a lifted divisor guarantees that:
1. `ShapeEnv` always evaluates real symbols (`sC`, `s53`) rather than opaque `ps0`.
2. Identical derived divisors referenced both through `ps0` and directly deduplicate to the same scalar slot.
3. Wrapper codegen (`codegen_sizevar`) always emits valid Python over bound input sizevars (and `ensure_size_computed` covers any `ps*` remaining in bare symbol slots).

## Risks / Trade-offs

- **[Risk] Derived scalar slot count exceeding 32 on complex dynamic graphs** → Mitigation: Deduplicate by canonical SymPy expr (`remove_precomputed_replacements`), lift only when `is_positive_domain` is `False`, and raise `UnsupportedCubeCL` cleanly before descriptor emission if `len(runtime_symbols) > 32` (so graceful mode falls back cleanly instead of throwing `MalformedDescriptor`).
- **[Risk] Existing Pass 2 fallback tests in `test_node_fallback.py` used `x[1:, 1:]` (`Max(1, s-1)`) as a rejection trigger** → Mitigation: Update Pass 2 recovery tests to use a genuinely unsupported Pass 2 trigger (e.g., `4z8.25` gather-then-reduce or an unsupported dynamic op/index) while adding dedicated native-CubeCL strict tests for `x[1:, 1:]` and dynamic `GroupNorm`.
- **[Risk] Native Rust rebuild required** → Mitigation: Rebuild release binaries (`cubecl_torch/build.sh` / cargo release) before running GPU tests, with no GPU jobs running in parallel, and verify `cargo fmt`, `cargo clippy -D warnings`, and Rust unit tests (`cargo test`).
- **[Risk] Subtle `sympy.Max`/`sympy.Min` signed `int64` overflow or `pexpr` edge cases** → Mitigation: Test boundary `int64` values (`-LIMIT`, `0`, `LIMIT`, negative inputs, overflow rejection) in Python rule tests, Rust semantic/bridge tests, and GPU kernel tests.
