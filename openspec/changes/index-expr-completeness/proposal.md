# Proposal

## Why

Two remaining symbolic-expression gaps in the `index` family block feature completeness for reflect-padded convolutions/audio (`4z8.26`) and dynamic-size interpolation/resampling (`4z8.8`):

1. **`4z8.26` (`Abs` and `Where` in signed-`int64` direct index expressions):** Static `F.pad(..., mode="reflect")` and `torch.stft(..., pad_mode="reflect")` emit nested `Abs(...)` in `indexing_exprs`, while dynamic reflect padding and STFT emit `Where(cond < 0, then_expr, else_expr)` wrapping `Abs(...)`. Both are currently rejected by `compiler/indexing.py` (and routed to ATen fallback in `node_fallback.py` Pass 1 under graceful mode).
2. **`4z8.8` (Floating-point and rounding SymPy scalar expressions in `ops.index_expr` / `ops.value_expr`):** Static `F.interpolate` and dynamic `scale_factor` interpolation already pass via `float64`, but dynamic `size=...` interpolation across `nearest-exact`, `linear`, `bilinear`, `trilinear`, and `bicubic` (forward and backward) emits `IntTrueDiv(s, K)` inside `ops.index_expr`. Today `admission.py` and `CubeCLOps.index_expr` route every `body.indexing_exprs` entry through integer-only `compiler.indexing.encode`, rejecting floating/rounding SymPy scalar expressions even though memory/layout addresses remain purely integer.

Closing both gaps together completes symbolic expression handling across the `index` family, leaving only multi-dimensional reductions (`4z8.7`, planned as a separate follow-up change).

## What Changes

- **Explicit address vs. value expression separation in Inductor admission and lowering:**
  - Classify `LoopBody.indexing_exprs` entries by their consumers across `root_block` and `subblocks`: entries feeding memory/layout/bounds consumers (`load`, `store`, `store_reduction`, `check_bounds`, etc.) remain strictly signed-`int64` address expressions; entries feeding only `ops.index_expr` / `ops.value_expr` may also use typed floating/rounding SymPy value expressions.
  - Preserve byte-identical integer-only lowering and descriptors for all existing integer `index_expr`/`value_expr` expressions (0 diffs across the 336-case corpus manifest).
- **Typed SSA lowering for floating/rounding `index_expr` / `value_expr` (`4z8.8`):**
  - Lower floating/rounding SymPy value expressions (`IntTrueDiv`, `FloatTrueDiv`, `sympy.Float`, `sympy.Rational`, `ToFloat`, `FloorToInt`/`floor`, `CeilToInt`/`ceiling`, `TruncToInt`, `RoundToInt`, `TruncToFloat`, `FloatPow`, `PowByNatural`, plus mixed integer/float arithmetic, `Abs`, `Max`, `Min`, `Where`, and comparisons) directly into existing semantic SSA ops without introducing new descriptor ops or indiscriminately upcasting pure-integer subexpressions to `float64`.
  - Match Inductor/`TritonPrinter` and eager PyTorch per-operation typing, rounding, `-0.0` canonicalization, and target-dtype conversion semantics.
- **First-class `abs` and typed boolean predicates / `where` in the signed-`int64` index/rule AST (`4z8.26`):**
  - Extend the target-neutral signed-`int64` index and rule AST across Python (`compiler/indexing.py`, `compiler/descriptor.py`, `runtime/rules.py`, `runtime/validation.py`) and Rust (`native/src/semantic/validate.rs`, `native/src/semantic/emit.rs`, `native/src/effects.rs`, `native/bridge/src/composed/semantic.rs`) with:
    - Unary `abs` (`args: [x]`), preserving the bounded signed-`int64` domain (`[-LIMIT, LIMIT]`, `LIMIT = (1 << 63) - 1`), emitting UB-free `x < 0 ? 0 - x : x` on device, and computing exact interval bounds.
    - Ternary `where` (`args: [cond, then_expr, else_expr]`) over typed boolean predicate nodes (`lt`, `le`, `gt`, `ge`, `eq`, `ne`, `and`, `or`, `not`, boolean constants), with consistent branch evaluation, structural positivity (positive iff both branches are structurally positive), bounded overflow checks, and conservative interval bounds.
  - Preserve strict layer independence (`compiler/` and `runtime/` remain free of Inductor/Dynamo imports).
- **Graceful-fallback rule updates:**
  - Remove Pass 1 reflect-pad ATen fallback routing (`_REFLECT_PAD_OP_NAMES`) and reflect-pad decomposition stripping from `cubecl_torch/inductor/node_fallback.py`, and ensure `_has_unencodable_layout` reflects the extended index AST so newly supported `Abs`/`Where` and float/rounding value expressions compile natively under both `fallback="strict"` and `fallback="graceful"`.
- **Qualification and coverage updates:**
  - Qualify dynamic and static `F.interpolate` (`nearest`, `nearest-exact`, `linear`, `bilinear`, `trilinear`, `bicubic`, `area`, forward and backward, including rounding-sensitive pixel boundaries) and static/dynamic `F.pad(..., mode="reflect")` (1D/2D/3D, forward and backward) plus `torch.stft(..., center=True, pad_mode="reflect")` indexing, distinguishing the pre-existing upstream PyTorch 2.14.1 `cosyvoice3` HiFi-GAN `_stft` AOTAutograd `gen_alias_from_base` failure (`cosyvoice3-stock-inductor-repro-2026-12-25.json`) from CubeCL symbolic-indexing capability.
  - Update `docs/architecture.md` and `cubecl_torch/testing/coverage_inventory.{py,md}` to mark `4z8.26` and `4z8.8` implemented.

### Non-Goals

- Multi-dimensional reductions (`4z8.7` — tracked as the next separate OpenSpec change).
- User-visible mutation/aliasing (`4z8.9`), indirect reductions (`4z8.25`), or upstream PyTorch AOTAutograd complex-view bugs (`cosyvoice3` HiFi-GAN `_stft`).
- Floating-point expressions inside direct memory addresses or buffer layout rules (memory addresses remain strictly signed `int64`).

## Capabilities

### New Capabilities
- *(none — extends the existing `symbolic-indexing` capability)*

### Modified Capabilities
- `symbolic-indexing`: Extend the canonical symbolic indexing and value-expression contract with unary `abs` and typed boolean predicates/`where` in signed-`int64` index/rule ASTs, explicit consumer-based separation between address expressions and typed floating/rounding value expressions lowered to semantic SSA, and native compilation under both strict and graceful modes.

## Impact

- **Python compiler & runtime:** `cubecl_torch/compiler/indexing.py`, `cubecl_torch/compiler/descriptor.py`, `cubecl_torch/runtime/rules.py`, `cubecl_torch/runtime/validation.py`
- **Rust native compiler & bridge:** `cubecl_torch/native/src/semantic/validate.rs`, `cubecl_torch/native/src/semantic/emit.rs`, `cubecl_torch/native/src/effects.rs`, `cubecl_torch/native/src/semantic/tests.rs`, `cubecl_torch/native/bridge/src/composed/semantic.rs` (requires native release rebuild via `cubecl_torch/native/build.sh`)
- **Inductor front end:** `cubecl_torch/inductor/admission.py`, `cubecl_torch/inductor/ops_codegen.py`, `cubecl_torch/inductor/codegen.py`, `cubecl_torch/inductor/node_fallback.py`
- **Tests & docs:** new `cubecl_torch/testing/test_index_expr_completeness.py`, updates to `test_contracts_compiler.py`, `test_contracts_descriptors.py`, `test_node_fallback.py`, `docs/architecture.md`, and `cubecl_torch/testing/coverage_inventory.{py,md}`
