# Spec Delta

## ADDED Requirements

### Requirement: Pointwise fmaximum op

Float `ops.fmaximum(a, b)` SHALL be supported on `float32`, `float64`, `float16`, and `bfloat16`
compute values as a non-NaN-propagating maximum matching CUDA `fmaxf`/`fmax` and Inductor+Triton's
`tl.maximum(a, b)`: when one operand is `NaN` and the other is finite or infinite, it returns the
non-`NaN` operand; when both are `NaN`, it returns `NaN`; and for `(-0.0, +0.0)` in either order,
it returns `+0.0`. Non-floating-point operands SHALL be refused.

#### Scenario: fmaximum with one NaN, both NaN, and signed zeros

- **WHEN** a kernel evaluating `ops.fmaximum(a, b)` runs on `float32`, `float64`, `float16`, and `bfloat16` inputs covering `(finite, NaN)`, `(NaN, finite)`, `(±inf, NaN)`, `(NaN, NaN)`, `(-0.0, +0.0)`, and `(+0.0, -0.0)`
- **THEN** every single-NaN pair returns the non-NaN operand, `(NaN, NaN)` returns `NaN`, and both signed-zero pairs return `+0.0`, matching CUDA `fmaxf`/`fmax` and Inductor+Triton
