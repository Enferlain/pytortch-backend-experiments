# Design

## Context

See `proposal.md` for motivation and scope. Two independent symbolic-expression surfaces remain missing in the `index` family:

1. **Direct integer address/rule AST (`4z8.26`):** `compiler/indexing.py`, `compiler/descriptor.py`, `runtime/rules.py`, `runtime/validation.py`, `native/src/semantic/{validate,emit}.rs`, `native/src/effects.rs`, and `native/bridge/src/composed/semantic.rs` currently support signed-`int64` `linear`, `reduction`, `constant`, `scalar`, `value`, `add`, `mul`, `floor_div`, `mod`, `max`, and `min`. Static reflect padding emits nested `Abs(...)`, while dynamic reflect padding and STFT emit `Where(cond < 0, then_expr, else_expr)` wrapping `Abs(...)` directly inside `LoopBody.indexing_exprs` load addresses.
2. **Scalar value expressions (`4z8.8`):** `LoopBody` stores expressions for both memory accesses (`load`, `store`, `store_reduction`, `check_bounds`) and scalar value materialization (`ops.index_expr`, `ops.value_expr`) in one `body.indexing_exprs` dict. Today `admission.py:body_reasons` forces every entry in `body.indexing_exprs` through integer-only `compiler.indexing.encode`, and `CubeCLOps.index_expr` / `value_expr` forces every expression through a single integer `"index"` op. As a result, dynamic `F.interpolate(..., size=...)` fails whenever `ops.index_expr` carries `IntTrueDiv(s, K)`.

This design extends the target-neutral descriptor AST strictly for integer `abs`/`where` (staying aligned with `docs/architecture.md` — no new physical plans, no Inductor/Dynamo leakage into `compiler/` or `runtime/`), reuses existing semantic SSA ops for floating/rounding value expressions (following Inductor's `TritonPrinter` semantics), and updates `node_fallback.py` so graceful mode stops intercepting reflect padding.

## Goals / Non-Goals

**Goals:**
- Support unary `abs` and ternary `where` over typed boolean predicates in the signed-`int64` index/rule AST across Python, Rust native compiler, and Rust composed bridge.
- Enforce consistent bounded signed-`int64` overflow safety (`[-LIMIT, LIMIT]`, `LIMIT = (1 << 63) - 1`), eager-both-branch validation, structural positivity, and tight/conservative interval bounds.
- Explicitly distinguish address consumers from value consumers in `LoopBody` admission and lower floating/rounding `index_expr`/`value_expr` trees onto existing semantic SSA ops with exact Inductor per-operation typing and rounding.
- Preserve byte-identical descriptors across all 336 strict corpus manifest cases and compile reflect padding and dynamic interpolation natively under both `fallback="strict"` and `fallback="graceful"`.

**Non-Goals:**
- Multi-dimensional reductions (`4z8.7` — separate follow-up change).
- Allowing floating-point operations in memory `load`/`store` addresses or buffer layout rules.
- Fixing upstream PyTorch 2.14.1's AOTAutograd `gen_alias_from_base` bug on `cosyvoice3` HiFi-GAN `_stft` complex views (already proven to reproduce identically on stock Inductor+Triton in `cosyvoice3-stock-inductor-repro-2026-12-25.json`).

## Decisions

### 1. Typed integer vs. boolean AST nodes for `abs` and `where` (`4z8.26`)

Extend the signed-`int64` index/rule AST with two integer ops and a closed, strictly typed set of boolean predicate ops:

- **Integer ops (valid wherever an integer index/rule node is expected):**
  - `{"op": "abs", "args": [x]}` — exact arity `1`; operand is an integer index node.
  - `{"op": "where", "args": [cond, then_expr, else_expr]}` — exact arity `3`; `args[0]` MUST be a boolean predicate node; `args[1]` and `args[2]` MUST be integer index nodes.
- **Boolean predicate ops (valid ONLY in `where.args[0]`, `not.args[0]`, `and.args[*]`, `or.args[*]`):**
  - `{"op": "bool_constant", "value": bool}` — dedicated op rather than overloading `constant`, eliminating Python's `isinstance(True, int)` ambiguity and keeping `constant` strictly signed `int64`.
  - Comparisons (arity `2`, both integer index nodes): `"lt"`, `"le"`, `"gt"`, `"ge"`, `"eq"`, `"ne"`.
  - Logical connectives (boolean operands): `"and"` (`arity >= 2`), `"or"` (`arity >= 2`), `"not"` (`arity == 1`).

**Alternatives considered:**
- *Encoding predicates as 0/1 integers:* rejected because it weakens validation and risks implicit bool-to-int conversions in Rust/Python. Explicit predicate validation guarantees integer and boolean positions can never be confused.
- *Using CubeCL `SAbsOp` (C++ `abs(i64)`):* rejected because C++ `abs` on signed `int64` is UB at `i64::MIN` and allows NVRTC to assume no signed overflow. Instead, both `semantic/emit.rs` and `effects.rs` emit the same UB-free pattern already proven in `semantic/emit.rs:421`: `x < 0 ? wrapping_sub(0, x) : x` via `SLessThanOp`, `u64` wrapping `ISubOp`, and `SelectOp`.

**Branch, positivity, overflow, and bounds contract:**
- **Eager both-branch validation:** GPU `SelectOp` evaluates both `then_expr` and `else_expr` before selecting. Therefore Python encoding, Rust validation (`check_index`), and runtime overflow checks (`_index_range`, `rules.evaluate`, `indexing.evaluate`) validate **both** branches unconditionally — an unguarded non-positive divisor or overflow in either branch is always rejected, even if the predicate statically favors the other branch.
- **Bounded integer domain:** All Python evaluators and interval checks enforce `abs(v) <= LIMIT` (`LIMIT = (1 << 63) - 1`, excluding `i64::MIN`), so `abs(x)` over validated inputs cannot overflow. Rust `composed/semantic.rs:eval_index_expr` uses `checked_abs()` and rejects `i64::MIN` explicitly.
- **Structural positivity (`is_positive_domain` / `positive_index`):**
  - `abs(x)` -> `False` (may be `0`; Inductor may still prove/guard and lift launch-invariant `Abs(...)` via `prove_positive_divisor`).
  - `where(cond, a, b)` -> `True` iff BOTH `a` and `b` are structurally positive.
- **Conservative interval bounds (`runtime/validation.py:_index_range`):**
  - `_is_pure_scalar` recurses through `abs`, `where`, and predicate ops (`bool_constant` is pure scalar; comparisons/logical ops are pure scalar iff all children are).
  - `abs([lo, hi])`: `(lo, hi)` if `lo >= 0`, `(-hi, -lo)` if `hi <= 0`, else `(0, max(-lo, hi))`, checked against `LIMIT`.
  - `where(cond, then_expr, else_expr)`: compute both `(t_lo, t_hi)` and `(e_lo, e_hi)` first (validating overflow on both), then evaluate `_predicate_bounds_truth(cond, ...)` (`True` if intervals prove the comparison/logic always true, `False` if always false, `None` otherwise) and return the selected branch or `(min(t_lo, e_lo), max(t_hi, e_hi))`.
- **SymPy classes matched in `compiler/indexing.py`:** `sympy.Abs`, `torch.utils._sympy.functions.Where`, `sympy.StrictLessThan`, `sympy.LessThan`, `sympy.StrictGreaterThan`, `sympy.GreaterThan`, `sympy.Equality`, `sympy.Unequality`, `sympy.And`, `sympy.Or`, `sympy.Not`, `sympy.logic.boolalg.BooleanTrue`, `sympy.logic.boolalg.BooleanFalse`.

### 2. Consumer-based classification of `LoopBody.indexing_exprs` (`4z8.8`)

In PyTorch Inductor's `LoopBody`, `CaptureIndexing` emits `call_module("get_index", (index_name,))` nodes whose FX users across `body.root_block.graph` and every `subblock.graph` identify every consumer of `index_name`:

- **Value-only consumers:** `call_method` nodes whose target is `"index_expr"` or `"value_expr"`.
- **Address/bounds consumers:** everything else (`load`, `store`, `store_reduction`, `check_bounds`, `bucketize`, etc.).

In `admission.py:body_reasons`:
1. Walk `body.root_block` and `body.subblocks.values()` to collect `value_only_names`: the set of `index_name` keys that are referenced by at least one `index_expr`/`value_expr` node AND zero non-value consumers.
2. Every `index_name` NOT in `value_only_names` (including shared keys used by both a `load` and an `index_expr`, plus `*ranges`, `*reductions`, `sympy.prod(ranges)`) is validated strictly with integer-only `compiler.indexing.encode(..., lift_positive_divisor=body_lifter)`.
3. Every `index_name` in `value_only_names` is validated with a dedicated value-expression validator (`validate_value_expr`) that accepts either pure integer expressions OR typed mixed `int64`/`float64`/`bool` SymPy trees, using the same `forbidden` set and `body_lifter` for any integer `FloorDiv`/`ModularIndexing` subtrees and rejecting unsupported SymPy functions (e.g., unknown opaque functions) cleanly with `UnsupportedCubeCL`.

**Alternatives considered:**
- *Putting `IntTrueDiv` / `Float` into the Rust descriptor index AST:* rejected because memory addresses and buffer layout rules are fundamentally integer (`int64`), and floating-point arithmetic/rounding already exists in the semantic SSA layer. Keeping address ASTs strictly integer preserves layer boundaries and avoids duplicating floating-point semantics across two IRs.

### 3. Typed semantic SSA lowering for `ops.index_expr` / `ops.value_expr` (`4z8.8`)

In `CubeCLOps.index_expr(expr, dtype)` / `value_expr(expr, dtype)` (helper in `cubecl_torch/inductor/ops_codegen.py` + `codegen.py`):

1. **Fast path (100% descriptor identity):** First expand `range_tree_nodes` (exactly as `check_index` does). If the expanded SymPy tree contains **no** floating/rounding SymPy nodes (`IntTrueDiv`, `FloatTrueDiv`, `sympy.Float`, `sympy.Rational` with non-unit denominator, `ToFloat`, `FloorToInt`, `CeilToInt`, `TruncToInt`, `RoundToInt`, `TruncToFloat`, `sympy.floor`, `sympy.ceiling`, `FloatPow`, `PowByNatural`), execute the exact existing single-op path (`emit("index", dtype=int64, index=check_index(expr))` + `convert(..., get_computation_dtype(dtype), semantic=dtype)`). Zero existing descriptors change.
2. **Typed mixed SSA path (preserving integer subtrees):** Recursively lower the expanded SymPy tree into a `CubeCLValue` with exact type tracking (`torch.int64`, `torch.float64`, or `torch.bool`):
   - **Maximal pure-integer subtrees:** Any integer-typed subtree free of float/rounding nodes lowers in one shot via `emit("index", dtype=torch.int64, index=check_index(subexpr))` — keeping all affine/modular/symbol arithmetic in exact `int64` rather than promoting to `float64` (preserving precision above `2^53` and minimizing SSA op count).
   - **Per-operation typing & rounding contract (matching `TritonPrinter` and eager PyTorch):**

| SymPy node | Input typing | Lowered semantic SSA op | Output dtype |
| --- | --- | --- | --- |
| `sympy.Float` | scalar float | `constant(float(expr), float64)` (always `float64`, avoiding `Float(0.0).is_integer == True` ambiguity) | `float64` |
| `sympy.Rational(p, q)` (`q != 1`) | rational | `constant(float(expr), float64)` (exact IEEE binary64 rounding) | `float64` |
| `IntTrueDiv(a, b)`, `FloatTrueDiv(a, b)` | promote both to `float64` | `ops.truediv(a_f64, b_f64)` (`FDivOp` in IEEE binary64; CUDA `div.rn.f64`; intentionally more accurate than Triton's `tl.float32` integer `/` above `2^24`, matching eager Python/ATen `double` division) | `float64` |
| `ToFloat(x)` | any numeric | `convert(x, float64)` | `float64` |
| `FloorToInt(x)` / `sympy.floor(x)` | `int64` -> identity; else `float64` | `ops.floor(x_f64)` -> `convert(..., int64)` | `int64` |
| `CeilToInt(x)` / `sympy.ceiling(x)` | `int64` -> identity; else `float64` | `ops.ceil(x_f64)` -> `convert(..., int64)` | `int64` |
| `TruncToInt(x)` | `int64` -> identity; else `float64` | `ops.trunc(x_f64)` -> `convert(..., int64)` | `int64` |
| `RoundToInt(x)` | `int64` -> identity; else `float64` | `ops.round(x_f64)` (IEEE half-to-even `rint`, matching `llrint`) -> `convert(..., int64)` | `int64` |
| `TruncToFloat(x)` | promote to `float64` | `ops.add(ops.trunc(x_f64), constant(0.0, float64))` (`-0.0 -> +0.0`, matching `TritonPrinter._print_TruncToFloat`) | `float64` |
| `FloatPow(a, b)`, `PowByNatural(a, b)` | promote both to `float64` | `ops.pow(a_f64, b_f64)` (CUDA `pow` in double) | `float64` |
| `Add`, `Mul`, `Pow` (non-neg int exp) | all `int64` -> `int64` subtree; if any `float64` -> promote mixed operands to `float64` | `ops.add` / `ops.mul` / `ops.pow` | `int64` or `float64` |
| `Abs(x)` | preserve `int64` or `float64` | `ops.abs(x)` | same as `x` |
| `Max`, `Min` | common type (`int64` if all `int64`, else `float64`) | fold `ops.maximum` / `ops.minimum` | common type |
| `lt`/`le`/`gt`/`ge`/`eq`/`ne` | common type (`int64` or `float64`) | `ops.{lt,le,gt,ge,eq,ne}` | `bool` |
| `And`, `Or`, `Not`, `BooleanTrue`/`False` | `bool` | `ops.logical_and` / `logical_or` / `logical_not` / `constant(bool)` | `bool` |
| `Where(c, a, b)` | `c: bool`; common type for `(a, b)` | `ops.where(c, a_common, b_common)` | common type |
| `FloorDiv`, `Mod`, `ModularIndexing`, `Identity` | integer operands -> `int64` subtree; float `FloorDiv`/`Mod`/`ModularIndexing` refused | `FloorDiv` -> `floordiv` (`div_floor`); `Mod` -> C `mod` (`SRemOp`); `ModularIndexing(a, b, c)` -> `truncdiv` (when `b != 1`) then C `mod` (`SRemOp`), matching `TritonPrinter` | `int64` |

3. **Target conversion:** Convert the resulting SSA value to `get_computation_dtype(dtype)` with `semantic=dtype` (using `CubeCLOps.to_dtype` / `V.kernel.convert`, honoring `float16`/`bfloat16`/`float32`/`float64`/integer target widths identically to the rest of `CubeCLOps`). Note: for `value_expr(expr, dtype)` where `dtype` is an explicit narrow integer (`int8`/`int16`/`int32`/`uint8`), `CubeCLOps.to_dtype` handles float-to-integer wrapping semantics consistently with eager PyTorch.
4. **Reduction-kernel safety:** Because floating value expressions reuse `CubeCLOps` (`float64` constants/ops), check admission under `PATHS["reduction"]` too: `float64` scalar values are already admitted in reductions (uniform `float64` or mixed-dtype pointwise prologues/epilogues), and `admission.py` already gates reduction-body ops on the same `allowed` op set.

### 4. Graceful-fallback updates (`node_fallback.py`)

- Remove `_REFLECT_PAD_OP_NAMES` from Pass 1 pre-lowering marking and from `graceful_decompositions()` in `cubecl_torch/inductor/node_fallback.py`.
- Keep `_REFLECT_PAD_OP_NAMES` in `_LAYOUT_CREATING_BASE_NAMES` only if Pass 2 origin attribution still needs to recognize layout-creating ops, or verify `_has_unencodable_layout` uses the updated `compiler.indexing.encode` (so valid `Abs`/`Where` layouts are never misblamed).
- Update `test_node_fallback.py`: verify `F.pad(..., mode="reflect")` now compiles with **0 fallbacks** under graceful mode, while retaining Pass 1 decomposition-stripping test coverage on an actually unsupported op (e.g., `4x9.5` RNG or `4x9.4` special op).

## Risks / Trade-offs

- **[Risk] `sympy.Float` zero/integer-valued literals (e.g. `0.0`, `2.0`, `-0.5`) in mixed expressions** -> **Mitigation:** Always lower `sympy.Float` as `constant(float(expr), float64)` (avoiding SymPy's `Float(0.0).is_integer == True` vs `Float(2.0).is_integer is None` ambiguity), while keeping all `sympy.Integer` / `sympy.Symbol` pure-integer subtrees in exact `int64`. Cover `0.0`, `2.0`, `0.5`, `-0.5`, and non-integer `Rational`s in unit tests.
- **[Risk] Rounding-sensitive pixel boundaries in `F.interpolate` (`nearest-exact`, `bilinear`, `bicubic`, `align_corners=True/False`)** -> **Mitigation:** Compute scale ratios in IEEE `float64` (`FDivOp` -> CUDA `div.rn.f64`, matching `TritonPrinter`'s `tl.float64` scalar shape math, never downgrading to `float32`) and qualify across odd/non-divisible sizes (e.g., `16->25`, `13->29`, `7->19`, `31->11`, `1->5`) comparing against both eager PyTorch and Triton.
- **[Risk] Eager evaluation of both `where` branches on GPU dividing by zero or overflowing** -> **Mitigation:** Validate both branches unconditionally in Python (`indexing.py`, `descriptor.py`, `rules.py`, `validation.py`) and Rust (`validate.rs`, `effects.rs`, `composed/semantic.rs`) and add negative unit tests verifying an invalid inactive branch is always rejected.
- **[Risk] Confusing `cosyvoice3` upstream PyTorch bug with missing `4z8.26` support** -> **Mitigation:** Qualify `torch.stft(..., center=True, pad_mode="reflect", return_complex=False)` and real-valued reflect-padded STFT/mel pipelines directly (matching eager and Triton), and document/reference the pre-existing upstream PyTorch 2.14.1 `gen_alias_from_base` bug on complex-returning `_stft` (`cosyvoice3-stock-inductor-repro-2026-12-25.json`) separately.
- **[Risk] Rust `eval_index_expr` and `validate.rs` asymmetry on `i64::MIN`** -> **Mitigation:** Use `checked_abs()` in `composed/semantic.rs` and reject `i64::MIN` constants/results consistently in `abs` tests across Python and Rust.
