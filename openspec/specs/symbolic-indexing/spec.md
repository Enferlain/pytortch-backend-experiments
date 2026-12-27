# symbolic-indexing Specification

## Purpose

Defines the target-neutral signed-`int64` symbolic index and rule expression contract across the
descriptor compiler, runtime, composed bridge, and Inductor front end, including `max`/`min`
operations, structural divisor positivity, interval range bounds, and sound Inductor lifting of
launch-invariant positive divisors.

## Requirements

### Requirement: First-class signed int64 max and min in index and rule expressions

The index and rule expression language SHALL support n-ary signed-`int64` `max` and `min`
operations (arity >= 2) across encoding, descriptor validation, runtime rule evaluation,
composed-bridge extent evaluation, direct and indirect address emission, and conservative range
analysis.

#### Scenario: Sliced dynamic view with Max layout compiles natively

- **WHEN** a dynamic-shape tensor view sliced along one or more dimensions (producing `Max(1, s - 1)` or `Max(1, (s + 1)//2)` in layout sizes, strides, or index expressions) is compiled with `fallback="strict"`
- **THEN** the kernel compiles and executes natively through CubeCL across multiple distinct runtime shapes and matches eager PyTorch

#### Scenario: Signed int64 max and min semantics match Python across negative and boundary values

- **WHEN** a descriptor or runtime rule evaluates `max` or `min` over negative, zero, and positive signed-`int64` operands
- **THEN** Python rule evaluation, Rust composed-bridge extent evaluation, and CUDA kernel execution produce identical signed-`int64` results and reject overflow outside signed `int64`

#### Scenario: Malformed max or min arity is rejected

- **WHEN** a descriptor or index expression contains a `max` or `min` node with fewer than two operands
- **THEN** validation rejects it with a descriptor error without emitting a kernel

### Requirement: Structural divisor positivity for max and min

Structural positivity validation in both the Python encoder and Rust descriptor validator SHALL
accept `max` as positive when at least one operand is structurally positive and `min` as positive
when every operand is structurally positive.

#### Scenario: Max with positive lower bound serves as a valid divisor or modulus

- **WHEN** a `FloorDiv`, `Mod`, or `ModularIndexing` expression uses `Max(1, expr)` as its divisor or modulus
- **THEN** both Python encoding and Rust validation accept the expression as structurally positive without requiring an extra scalar slot or guard

#### Scenario: Min with non-positive branch is refused as a divisor

- **WHEN** a `FloorDiv` or `Mod` expression uses `Min(s_pos, s_nonpos)` where any branch is not structurally positive
- **THEN** structural positivity rejects it unless proven or guarded positive at the Inductor boundary

### Requirement: Conservative interval bounds for max and min in layout validation

Conservative signed-`int64` range analysis for aliasing and write-confinement checks SHALL compute
exact tight interval bounds `[max(lo_i), max(hi_i)]` for `max` and `[min(lo_i), min(hi_i)]` for
`min`, while continuing to enforce signed-`int64` overflow safety on every operand.

#### Scenario: Pure scalar max and min expressions evaluate during launch validation

- **WHEN** a multi-output or strided kernel carries `max` or `min` expressions in buffer sizes, strides, offsets, or write indices
- **THEN** runtime layout validation and strided aliasing checks evaluate exact integer bounds without rejecting valid disjoint views or admitting overlapping views

### Requirement: Sound Inductor proving and host-scalar lifting of launch-invariant positive divisors

When an Inductor `FloorDiv`, `Mod`, or `ModularIndexing` divisor or modulus is launch-invariant
(independent of loop iteration coordinates, reduction coordinates, and indirect tensor values) and
not structurally positive in the descriptor AST, the Inductor front end SHALL prove or guard
positivity via Inductor's symbolic shape environment and lift the expression into a deduplicated
positive `int64` runtime scalar slot checked on every launch.

#### Scenario: Dynamic GroupNorm channels-per-group divisor compiles and guards C < groups

- **WHEN** `torch.nn.functional.group_norm` / `torch.nn.GroupNorm` is compiled with `dynamic=True` across valid channel counts and spatial sizes
- **THEN** single-reduction-dimension forward (`N = 1`, square spatial dimensions) compiles and executes strictly (`fallback="strict"`) through CubeCL, matches eager outputs across shapes, and triggers guard failure / recompilation rather than running an invalid kernel if called with `C < groups`; multi-dimensional forward/backward paths remain gated only by multi-dimensional reduction support (`4z8.7`), emitting zero symbolic-indexing rejections under graceful fallback

#### Scenario: Derived positive dynamic divisors in training workloads compile natively

- **WHEN** dynamic-shape graphs emit launch-invariant positive divisors such as `(s**2) // s`, `s - (s + 1) // 2`, `s_a // s_b`, or positive quadratic conv/pool spatial extents
- **THEN** pre-fusion admission accepts them without mutating shape guards, codegen proves or guards positivity and lifts them into positive `int64` scalar slots, and compiled kernels match eager PyTorch across shapes

#### Scenario: Empty or zero-divisor dynamic shape triggers recompilation rather than division by zero

- **WHEN** a dynamic-shape function with a guarded derived divisor (such as `s - (s + 1) // 2`) is compiled on a non-empty shape and later invoked with a shape where the divisor evaluates to zero
- **THEN** the installed Dynamo guard forces recompilation and never executes the compiled kernel with a non-positive divisor

#### Scenario: Unprovable unbacked or loop-dependent divisor is refused cleanly

- **WHEN** a divisor depends on a loop iteration coordinate, a reduction coordinate, an indirect tensor value, or an unbacked symbolic dimension not statically known to be positive
- **THEN** compilation refuses it with `UnsupportedCubeCL` without installing an unsound assumption or triggering a data-dependent guard error

#### Scenario: Exceeding the descriptor scalar slot limit refuses cleanly

- **WHEN** lifting derived positive divisors would exceed the descriptor's 32-scalar ABI limit
- **THEN** compilation raises `UnsupportedCubeCL` rather than a malformed-descriptor or physical-compiler failure

### Requirement: Backward compatibility of strict corpus descriptors and layer boundaries

Existing structurally positive index expressions SHALL continue to encode identically with zero
extra scalar slots or guards, and the descriptor compiler and runtime layers SHALL retain their
strict layer independence from Inductor and Dynamo.

#### Scenario: Corpus manifest produces zero regressions

- **WHEN** the strict corpus manifest check runs after enabling `max`/`min` and positive-divisor lifting
- **THEN** all recorded corpus cases pass with zero descriptor or generated-code diffs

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
- **THEN** floating/rounding SymPy value expressions (`IntTrueDiv`, `FloatTrueDiv`, `Float`, `Rational`, `ToFloat`, `FloorToInt`/`floor`, `CeilToInt`/`ceiling`, `TruncToInt`, `RoundToInt`, `TruncToFloat`, `FloatPow`, `PowByNatural`, plus C-quotient/remainder `ModularIndexing` and `Mod`) lower onto existing semantic SSA operations (computing `IntTrueDiv` intentionally in IEEE `float64` to match eager Python/ATen `double` division and avoid Triton's `tl.float32` truncation above `2^24`), compile with zero fallbacks, and match eager PyTorch and Triton within matched float precision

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
