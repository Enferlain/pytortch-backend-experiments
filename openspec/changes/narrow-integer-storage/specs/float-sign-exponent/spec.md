# Spec Delta

## MODIFIED Requirements

### Requirement: Mantissa and exponent

`frexp(x)` SHALL return a mantissa in `x`'s dtype, with magnitude in [0.5, 1) and `x`'s sign, and
an `int32` exponent with `x = mantissa · 2^exponent`, directly storable into `int32` output buffers
in a single multi-output kernel without requiring a cast to `int64`. Subnormals are included. ±0.0
gives (±0.0, 0), and ±inf and NaN give (x, 0), as eager. Triton differs on subnormals and −0.0;
there this backend SHALL equal eager.

#### Scenario: Agreement with eager

- **WHEN** `torch.frexp(x)` is compiled directly (returning `(mantissa, exponent)` with `exponent.dtype == torch.int32`) for `float32`, `float16`, and `bfloat16` `x` holding ±0.0, ±inf, NaN, subnormals, powers of two, and ordinary values, and both outputs are used
- **THEN** it compiles to one multi-output kernel, every mantissa equals eager bit for bit (NaN as NaN), and every `int32` exponent equals eager bit for bit

#### Scenario: One output used

- **WHEN** only the mantissa, or only the `int32` exponent, of `torch.frexp(x)` is used in a compiled graph
- **THEN** the kernel compiles and the used output equals eager
