# Spec Delta

## MODIFIED Requirements

### Requirement: Sound Inductor proving and host-scalar lifting of launch-invariant positive divisors

When an Inductor `FloorDiv`, `Mod`, or `ModularIndexing` divisor or modulus is launch-invariant
(independent of loop iteration coordinates, reduction coordinates, and indirect tensor values) and
not structurally positive in the descriptor AST, the Inductor front end SHALL prove or guard
positivity via Inductor's symbolic shape environment and lift the expression into a deduplicated
positive `int64` runtime scalar slot checked on every launch.

#### Scenario: Dynamic GroupNorm channels-per-group divisor compiles and guards C < groups

- **WHEN** `torch.nn.functional.group_norm` / `torch.nn.GroupNorm` is compiled with `dynamic=True` across valid batch sizes (`N >= 1`), channel counts, and square or non-square spatial sizes
- **THEN** both forward and backward compile and execute strictly (`fallback="strict"`) through CubeCL with zero fallbacks, match eager outputs and gradients across shapes, and trigger guard failure / recompilation rather than running an invalid kernel if called with `C < groups`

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
