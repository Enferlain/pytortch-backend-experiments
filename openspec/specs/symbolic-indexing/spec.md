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
