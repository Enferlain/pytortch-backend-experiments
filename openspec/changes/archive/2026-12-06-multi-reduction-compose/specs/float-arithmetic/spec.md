# float-arithmetic Specification

## ADDED Requirements

### Requirement: Natural logarithm

Float `log(x)` SHALL return the natural logarithm of `x` in `float32` (with `float16` and
`bfloat16` operands computing in `float32` and rounding at their store, matching Inductor+Triton).
Special-value behavior SHALL match IEEE-754 and Inductor+Triton (`log(1.0) = +0.0`,
`log(+0.0) = log(-0.0) = -inf`, `log(+inf) = +inf`, `log(x < 0) = NaN`, `log(NaN) = NaN`), and
finite accuracy SHALL match or beat Inductor+Triton against `float64` truth.

#### Scenario: Special values and finite accuracy across float dtypes

- **WHEN** `torch.log(x)` is compiled for `float32`, `float16`, and `bfloat16` tensors containing `1.0`, `+0.0`, `-0.0`, negative values, `+inf`, `-inf`, `NaN`, subnormals, and ordinary positive values
- **THEN** special-value classes match Inductor+Triton and eager element for element, and finite errors are within Inductor+Triton's accuracy band against `float64`

#### Scenario: Natural logarithm in pointwise and reduction kernels

- **WHEN** `torch.log` appears in pointwise kernels, fused reductions, or multi-reduction compositions (such as `torch.logsumexp` and `F.log_softmax`)
- **THEN** `log` is admitted through the shared semantic operation vocabulary without workload-specific special casing and rejects non-float operands with a reason naming `log` and the operand dtype
