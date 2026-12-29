# Spec Delta

## MODIFIED Requirements

### Requirement: Admitted reduction types

The backend SHALL compile 1- to `MAX_RANK`-dim reductions in the admitted set: `sum`, `max`, `min`,
`prod` (floats/ints/`bool`); `fmax` (floats); `any` (`bool`); `xor_sum` (ints/`bool`);
single-operand `arg*` (floats/ints); `welford_*` and 1-/2-operand `online_softmax_reduce`
(`float32`/`float64`). Empty `max`/`min`/`fmax`/`arg*`/`welford_*`/`online_softmax_reduce`,
2-tuple `arg*`, and other reductions SHALL be rejected.

#### Scenario: Admitted max reduction

- **WHEN** `torch.compile` compiles `x.amax(-1)` for a float32, float64, float16, bfloat16, int8, int16, int32, int64, uint8 or bool CUDA tensor
- **THEN** the reduction runs as a CubeCL kernel and no unsupported-capability error is raised

#### Scenario: Admitted Welford reduction

- **WHEN** `torch.compile` compiles `torch.var_mean(x, -1)`, `F.group_norm` or `F.layer_norm` for a float32, float64, float16 or bfloat16 CUDA tensor
- **THEN** the Welford reductions run as CubeCL kernels and no unsupported-capability error is raised

#### Scenario: Admitted online softmax and fmax reductions

- **WHEN** `torch.compile` compiles `F.softmax(x, dim=-1)`, `F.log_softmax(x, dim=-1)`, or `inductor_prims.prepare_softmax_online(x, -1)` for a float32, float64, float16, or bfloat16 CUDA tensor across persistent, streaming, and split shapes
- **THEN** the resulting `fmax` or `online_softmax_reduce` reductions run as CubeCL kernels and no unsupported-capability error is raised

#### Scenario: Reduction type not yet admitted

- **WHEN** a graph needs a `dot` reduction, a floating-point `xor_sum`, an integer or boolean `fmax` or `online_softmax_reduce`, or an FP8 reduction
- **THEN** compilation fails with the unsupported-capability error, and its message names that reduction type or dtype

#### Scenario: Integer max

- **WHEN** a graph needs a `max` or `min` reduction over an `int8`, `int16`, `int32`, `int64`, `uint8`, or `bool` tensor
- **THEN** the reduction runs as a CubeCL kernel matching eager CUDA bit for bit

#### Scenario: Admitted integer, boolean, product, bitwise, and arg reductions

- **WHEN** `torch.compile` compiles `x.sum(-1)` (default `int64` or explicit integer/bool `dtype`), `x.any(-1)`, `x.all(-1)`, `x.prod(-1)`, `torch._prims.xor_sum(x, [1])`, `x.argmax(-1)`, `x.argmin(-1)`, `x.max(-1)`, or `x.min(-1)` over admitted CUDA dtypes with one or more reduction dimensions
- **THEN** each reduction runs as a CubeCL kernel and no unsupported-capability error is raised

#### Scenario: Unsupported logical-index tuple arg reduction

- **WHEN** a graph requests an `arg*` reduction carrying a 2-tuple `(value, logical_index)` operand
- **THEN** compilation fails before fusion with an unsupported-capability error naming the unsupported construct

#### Scenario: Empty reduction boundary enforced at static and dynamic runtime

- **WHEN** a dynamic or hand-authored reduction with `reduction_extent == 0` is launched for `max`, `min`, `fmax`, `argmax*`, `argmin*`, `welford_*`, or `online_softmax_reduce`
- **THEN** launch validation refuses the empty reduction with a range error rather than silently writing identity values or sentinel indices, whereas empty `sum`/`prod`/`any`/`xor_sum` produce their exact monoid identities (`0`/`1`/`False`/`0`)

### Requirement: Plan coverage for every admitted type

Each admitted reduction type SHALL be compilable under every plan Inductor can request of it:
an unfused reduction, a reduction fused with pointwise prologue and epilogue work in the same
kernel, and (for splittable reduction types) a split reduction whose partial results are combined
by a second kernel. Static and dynamic shapes are both covered.

#### Scenario: Split max with a ragged extent

- **WHEN** `x.amax(-1)` is compiled for an 8×65539 float32 tensor, with static and with dynamic shapes
- **THEN** both compile as two-stage split reductions and the result equals eager's

#### Scenario: Fused max epilogue

- **WHEN** `(x * 2).amax(-1) + 1` is compiled
- **THEN** the multiplication, reduction and addition run without an unsupported-capability error and the result equals eager's

#### Scenario: Split Welford with a masked split

- **WHEN** `torch.var_mean(x, -1)` is compiled for an 8×300000 float32 tensor (Inductor splits it with a mask, so the first stage is `welford_combine` over constant m2 and weight inputs), with static and with dynamic shapes
- **THEN** both stages compile, the second stage combines the partials with `welford_combine`, and the result meets the mean-variance accuracy contract

#### Scenario: Split Welford without a mask

- **WHEN** GroupNorm statistics are compiled for a 1×320×64×64 input (Inductor splits each 40960-element group into equal parts, so the first stage is `welford_reduce`)
- **THEN** both stages compile and the result meets the mean-variance accuracy contract

#### Scenario: Split integer, boolean, product, and bitwise reductions

- **WHEN** `x.sum(-1)` (`int64`), `x.any(-1)` (`float32`/`bool`), `x.prod(-1)` (`float32`/`int64`), and `torch._prims.xor_sum(x, [1])` (`int32`) are compiled at long ragged split extents (such as `1×200000` and `8×65539`), with static and dynamic shapes
- **THEN** both split stages compile and produce results matching eager CUDA (or Inductor+Triton for `xor_sum`)

#### Scenario: Fused and strided column integer and arg reductions

- **WHEN** integer `sum`/`max`/`min`, `any`, `prod`, `xor_sum`, `argmax`/`argmin`, and `max(dim)`/`min(dim)` are compiled with pointwise prologues/epilogues, multi-output consumers, and both contiguous row (`dim=-1`) and strided column (`dim=0`) layouts under static and dynamic shapes
- **THEN** every configuration compiles and produces results matching its semantic contract

#### Scenario: Unfused, fused, strided, and split online softmax and fmax reductions

- **WHEN** `fmax` and `online_softmax_reduce` are compiled across unfused (`prepare_softmax_online`), fused prologue/epilogue (`F.softmax`, `F.log_softmax`), strided column (`dim=0`), and even/ragged split extents (`8×131072`, `8×65539`), statically and dynamically
- **THEN** every configuration compiles cleanly and produces results matching eager PyTorch and Inductor+Triton

### Requirement: Malformed reduction descriptors rejected

The descriptor compiler SHALL reject a reduction descriptor whose reduction type is unknown,
whose accumulator dtype is incompatible with its reduction type or source dtype, whose physical
plan is ineligible for its type, whose operand count does not match its type, or that selects a
component index or component dtype its type does not have, with an error naming the problem and
without producing an artifact.

#### Scenario: Hand-authored descriptor with an ineligible plan

- **WHEN** a max, fmax, prod, any, xor_sum, argmax, online_softmax_reduce, or integer sum descriptor is compiled with the compensated strategy
- **THEN** compilation fails with an error naming the strategy and reduction type, and nothing is written to the cache

#### Scenario: Welford operand and component mismatch

- **WHEN** a hand-authored descriptor gives `welford_combine` one operand, gives `welford_reduce` three, or selects component 3 of a Welford reduction or any component of a single-output reduction (`sum`, `max`, `min`, `fmax`, `prod`, `any`, `xor_sum`, `argmax`, `argmin`, `argmax_value`, `argmin_value`)
- **THEN** compilation fails with an error naming the reduction type and the mismatch, and nothing is written to the cache

#### Scenario: Online softmax operand, accumulator, and component mismatch

- **WHEN** a hand-authored descriptor gives `online_softmax_reduce` zero or three operands, selects component 2, requests a component dtype that differs from the reduction's `accumulator_dtype`, or specifies a non-float32/float64 accumulator (such as `int32` or `bfloat16`)
- **THEN** compilation fails with an error naming the reduction type and mismatch, and nothing is written to the cache

#### Scenario: Arg-with-value operand, accumulator mapping, and component mismatch

- **WHEN** a hand-authored descriptor gives `argmax_with_value` or `argmin_with_value` two operands, selects component 2, requests a non-`int64` dtype for component 1, uses a lossy or mismatched source-to-value-accumulator mapping (such as `float64` source with `float32` accumulator or `int64` source with `int32` accumulator), or gives component 0 a `semantic_dtype` that differs from the source reduction's `source_dtype`
- **THEN** compilation fails with an error naming the reduction type or mismatch, and nothing is written to the cache

#### Scenario: Incompatible reduction type and accumulator dtype

- **WHEN** a hand-authored descriptor specifies `xor_sum` with `float32` accumulator, `any` with `float32` or `int32` accumulator, `fmax` with `int32` or `bool` accumulator, `online_softmax_reduce` with `int32` accumulator, or `welford_reduce` with `int32` accumulator
- **THEN** compilation fails with an error naming the reduction type and accumulator dtype, and nothing is written to the cache
