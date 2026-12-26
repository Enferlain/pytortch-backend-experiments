# Spec Delta

## ADDED Requirements

### Requirement: Signed int64 abs and typed boolean predicates with where in index and rule expressions

The signed-`int64` index and rule expression language SHALL support unary `abs` and ternary `where`
over typed boolean predicate nodes (`lt`, `le`, `gt`, `ge`, `eq`, `ne`, `and`, `or`, `not`, and
`bool_constant`) across encoding, descriptor validation, runtime rule evaluation, composed-bridge
extent evaluation, direct and indirect address emission, and conservative range analysis, while
preserving the bounded signed-`int64` domain (`[-((1 << 63) - 1), (1 << 63) - 1]`).

#### Scenario: Static and dynamic reflect padding compile natively in strict and graceful modes

- **WHEN** `F.pad(..., mode="reflect")` (1D, 2D, and 3D, forward and backward) or `torch.stft(..., center=True, pad_mode="reflect")` indexing is compiled across static and dynamic shapes under either `fallback="strict"` or `fallback="graceful"`
- **THEN** the emitted `Abs` and `Where` direct address expressions compile and execute natively through CubeCL with zero fallbacks and match eager PyTorch across shapes

#### Scenario: Both branches of where are validated unconditionally for eager device evaluation

- **WHEN** a descriptor or index expression contains a `where(cond, then_expr, else_expr)` node
- **THEN** validation enforces operand types, arity, signed-`int64` bounds, and divisor positivity on both `then_expr` and `else_expr` unconditionally, and rejects boolean nodes in integer positions or integer nodes in predicate positions

#### Scenario: Signed int64 abs and where semantics agree across Python, Rust, and CUDA

- **WHEN** `abs` or `where` evaluates over negative, zero, and positive signed-`int64` operands
- **THEN** Python rule evaluation, Rust composed-bridge evaluation, and UB-free CUDA address emission produce identical results and reject `i64::MIN` overflow outside the bounded signed-`int64` domain

### Requirement: Structural positivity and conservative interval bounds for abs and where

Structural positivity validation in Python and Rust SHALL accept `where(cond, then_expr, else_expr)`
as positive only when both branches are structurally positive, and SHALL treat `abs(x)` as not
structurally positive. Conservative range analysis SHALL compute exact interval bounds for `abs`
and sound conservative bounds for `where` while validating both branches against signed-`int64`
overflow.

#### Scenario: Where with two positive branches serves as a structural divisor

- **WHEN** a `FloorDiv`, `Mod`, or `ModularIndexing` expression uses `Where(cond, pos_a, pos_b)` where both branches are structurally positive
- **THEN** structural positivity accepts it without an extra scalar slot, while `Where(cond, pos_a, nonpos_b)` or `Abs(x)` is refused structurally unless proven or guarded positive at the Inductor boundary

#### Scenario: Interval bounds remain sound and overflow-checked for abs and where

- **WHEN** runtime layout validation bounds an address or layout expression containing `abs` or `where`
- **THEN** `abs` produces tight nonnegative interval bounds (`[0, max(-lo, hi)]` across zero) and `where` produces the statically selected branch bound or the conservative union of both branches, rejecting signed-`int64` overflow in either branch

### Requirement: Consumer-based separation between address expressions and typed value expressions

Inductor admission and lowering SHALL classify `LoopBody.indexing_exprs` entries by their consumers
across `root_block` and `subblocks`. Entries feeding memory, layout, or bounds consumers SHALL
remain strictly signed-`int64` integer expressions, while entries feeding only `ops.index_expr` or
`ops.value_expr` MAY use typed floating-point and rounding SymPy expressions lowered directly to
existing semantic SSA operations without indiscriminately promoting integer subexpressions to
`float64`.

#### Scenario: Pure integer index_expr and value_expr retain identical descriptor encoding

- **WHEN** `ops.index_expr` or `ops.value_expr` receives a purely integer SymPy expression
- **THEN** it lowers through the existing single signed-`int64` `index` descriptor operation followed by target dtype conversion, preserving byte-identical descriptors across all recorded strict corpus cases

#### Scenario: Dynamic interpolate forward and backward compile natively across rounding-sensitive boundaries

- **WHEN** `F.interpolate` with dynamic input shapes and explicit target `size` (modes `nearest`, `nearest-exact`, `linear`, `bilinear`, `trilinear`, `bicubic`, and `area`, forward and backward, including odd/non-divisible sizes and rounding-sensitive pixel boundaries) is compiled under `fallback="strict"` or `fallback="graceful"`
- **THEN** floating/rounding SymPy value expressions (`IntTrueDiv`, `FloatTrueDiv`, `Float`, `Rational`, `ToFloat`, `FloorToInt`/`floor`, `CeilToInt`/`ceiling`, `TruncToInt`, `RoundToInt`, `TruncToFloat`, `FloatPow`, `PowByNatural`) lower onto existing semantic SSA operations with Inductor-matching typing and rounding, compile with zero fallbacks, and match eager PyTorch and Triton

#### Scenario: Floating SymPy operations in memory addresses are rejected

- **WHEN** a memory `load`, `store`, `store_reduction`, or buffer layout expression contains a floating-point SymPy node such as `IntTrueDiv` or `sympy.Float`
- **THEN** pre-fusion admission rejects it with `UnsupportedCubeCL` rather than admitting floating arithmetic into integer address trees

### Requirement: Native compilation of newly supported index expressions under graceful fallback

Under `fallback="graceful"`, targeted pre-lowering rules SHALL NOT force ATen fallback for reflect
padding (`aten::reflection_pad{1,2,3}d` and their backward ops) or newly supported value
expressions, so they compile natively through CubeCL in both strict and graceful modes.

#### Scenario: Reflect padding compiles with zero node_fallback in graceful mode

- **WHEN** `F.pad(..., mode="reflect")` (1D, 2D, and 3D, forward and backward) runs under `fallback="graceful"`
- **THEN** CubeCL compiles and executes the reflect-padding kernels natively with zero `node_fallback` or `inner_graph_fallback` events while preserving existing pre-lowering rules for genuinely unsupported capabilities
