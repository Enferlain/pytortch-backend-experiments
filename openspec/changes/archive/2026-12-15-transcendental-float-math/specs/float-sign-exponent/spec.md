# Spec Delta

## MODIFIED Requirements

### Requirement: Scaling by a power of two

`ldexp(x, n)` for a float `x` and an integer `n` SHALL return `x · 2^n` rounded once to `x`'s
dtype. `n` is first converted to int32 by wrapping, as eager and Triton do. Results that overflow
are ±inf, results in the subnormal range are rounded once, `x = ±0.0` and `±inf` are returned
unchanged and NaN stays NaN. Subnormal `x` SHALL be scaled exactly, as eager, where Triton
is wrong.

#### Scenario: Agreement with eager

- **WHEN** `torch.ldexp(x, n)` is compiled for float32, float16 and bfloat16 `x` holding ±0.0, ±inf, NaN, subnormals and ordinary values, with int32 and int64 `n` from −300 to 300 and beyond the int32 range
- **THEN** every non-NaN result equals eager bit for bit, and every NaN result is NaN

#### Scenario: Non-integer exponent

- **WHEN** `torch.ldexp(x, n)` is compiled with a float `n`
- **THEN** Inductor's fallback `x * pow(2, n)` (or `x * exp2(n)`) compiles through CubeCL's transcendental support and matches eager CUDA and Inductor+Triton within the transcendental accuracy contract
