# reduction-kernels Spec Delta

## MODIFIED Requirements

### Requirement: Admitted reduction types

The backend SHALL compile single-dimension reductions in the admitted set: `sum`, `max`, `min`,
and `prod` over floats, integers, and `bool`; `any` over `bool`; `xor_sum` over integers and
`bool`; single-operand `argmax`, `argmin`, `argmax_value`, `argmin_value`, `argmax_with_value`,
and `argmin_with_value` over floats and integers; and `welford_reduce`/`welford_combine` over
`float32`/`float64`. Empty `max`/`min`/`arg*`/`welford_*` and other reductions SHALL be rejected.

#### Scenario: Admitted max reduction

- **WHEN** `torch.compile` compiles `x.amax(-1)` for a float32, float64, float16, bfloat16, int8, int16, int32, int64, uint8 or bool CUDA tensor
- **THEN** the reduction runs as a CubeCL kernel and no unsupported-capability error is raised

#### Scenario: Admitted Welford reduction

- **WHEN** `torch.compile` compiles `torch.var_mean(x, -1)`, `F.group_norm` or `F.layer_norm` for a float32, float64, float16 or bfloat16 CUDA tensor
- **THEN** the Welford reductions run as CubeCL kernels and no unsupported-capability error is raised

#### Scenario: Reduction type not yet admitted

- **WHEN** a graph needs a `fmax`, `online_softmax_reduce`, or `dot` reduction, a floating-point `xor_sum`, or an FP8 reduction
- **THEN** compilation fails with the unsupported-capability error, and its message names that reduction type or dtype

#### Scenario: Integer max

- **WHEN** a graph needs a `max` or `min` reduction over an `int8`, `int16`, `int32`, `int64`, `uint8`, or `bool` tensor
- **THEN** the reduction runs as a CubeCL kernel matching eager CUDA bit for bit

#### Scenario: Admitted integer, boolean, product, bitwise, and arg reductions

- **WHEN** `torch.compile` compiles `x.sum(-1)` (default `int64` or explicit integer/bool `dtype`), `x.any(-1)`, `x.all(-1)`, `x.prod(-1)`, `torch._prims.xor_sum(x, [1])`, `x.argmax(-1)`, `x.argmin(-1)`, `x.max(-1)`, or `x.min(-1)` over admitted CUDA dtypes with one reduction dimension
- **THEN** each reduction runs as a CubeCL kernel and no unsupported-capability error is raised

#### Scenario: Unsupported logical-index tuple arg reduction

- **WHEN** a graph requests an `arg*` reduction carrying a 2-tuple `(value, logical_index)` operand or more than one reduction dimension
- **THEN** compilation fails before fusion with an unsupported-capability error naming the unsupported construct

#### Scenario: Empty reduction boundary enforced at static and dynamic runtime

- **WHEN** a dynamic or hand-authored reduction with `reduction_extent == 0` is launched for `max`, `min`, `argmax*`, `argmin*`, or `welford_*`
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

### Requirement: Strategy eligibility per reduction type

A physical plan strategy SHALL be eligible only when it supports the reduction type, accumulator
dtype, and typed scratch-memory budget. Float-sum-only strategies (`shared_tree_compensated`,
`plane_shared_reference512`, `independent_planes_final9`, `CUBEK_REDUCE`, `FUSED_REDUCE`) SHALL
be ineligible for integer/boolean sums and all other types. Exact combiner classification SHALL
stay distinct from per-output exactness, and floating-point `prod` SHALL NOT inherit relaxed FP32
sum runtime guards.

#### Scenario: Max under first-use tuning

- **WHEN** a max reduction is compiled under the `first_use` policy
- **THEN** the recorded candidate set contains no compensated or sum-only qualified strategy, and the selected strategy is one of the eligible candidates

#### Scenario: Integer sum and prod under first-use tuning

- **WHEN** an integer `sum`, `prod`, `any`, `xor_sum`, or `argmax` reduction is compiled under the `first_use` policy
- **THEN** the recorded candidate set excludes float-sum-only strategies (`shared_tree_compensated`, `plane_shared_reference512`, `independent_planes_final9`, `CUBEK_REDUCE`, `FUSED_REDUCE`) and selects only an eligible candidate

#### Scenario: Per-output exactness in mixed or fused kernels

- **WHEN** a multi-output kernel combines an exact combiner (such as `argmax` or `int64` `sum`) with a non-exact floating-point reduction (such as `float32` `sum`) or a fused floating-point epilogue
- **THEN** integer and boolean outputs are verified bit-for-bit independently of co-resident non-exact floating-point outputs, and floating-point `prod` is never routed through FP32 `sum`'s relaxed runtime guard

#### Scenario: Baseline policy

- **WHEN** any admitted reduction type is compiled under the `baseline` policy
- **THEN** it compiles with the baseline reduction strategy

### Requirement: Malformed reduction descriptors rejected

The descriptor compiler SHALL reject a reduction descriptor whose reduction type is unknown,
whose accumulator dtype is incompatible with its reduction type or source dtype, whose physical
plan is ineligible for its type, whose operand count does not match its type, or that selects a
component index or component dtype its type does not have, with an error naming the problem and
without producing an artifact.

#### Scenario: Hand-authored descriptor with an ineligible plan

- **WHEN** a max, prod, any, xor_sum, argmax, or integer sum descriptor is compiled with the compensated strategy
- **THEN** compilation fails with an error naming the strategy and reduction type, and nothing is written to the cache

#### Scenario: Welford operand and component mismatch

- **WHEN** a hand-authored descriptor gives `welford_combine` one operand, gives `welford_reduce` three, or selects component 3 of a Welford reduction or any component of a single-output reduction (`sum`, `max`, `min`, `prod`, `any`, `xor_sum`, `argmax`, `argmin`, `argmax_value`, `argmin_value`)
- **THEN** compilation fails with an error naming the reduction type and the mismatch, and nothing is written to the cache

#### Scenario: Arg-with-value operand and component mismatch

- **WHEN** a hand-authored descriptor gives `argmax_with_value` or `argmin_with_value` two operands, selects component 2, or requests a non-`int64` dtype for component 1
- **THEN** compilation fails with an error naming the reduction type and the mismatch, and nothing is written to the cache

#### Scenario: Incompatible reduction type and accumulator dtype

- **WHEN** a hand-authored descriptor specifies `xor_sum` with `float32` accumulator, `any` with `float32` or `int32` accumulator, or `welford_reduce` with `int32` accumulator
- **THEN** compilation fails with an error naming the reduction type and accumulator dtype, and nothing is written to the cache

### Requirement: Performance floor for new reduction types

On representative shapes, every admitted reduction type compiled by the backend SHALL NOT be
measurably slower than the same graph compiled by Inductor with Triton, apart from recorded
short-kernel exceptions. "Measurably" means outside the run-to-run spread of the two
measurements under the project's GPU timing method. Welford reductions are judged on the
multi-output kernels that compute each statistic once (`multi-output-kernels`), at the plan
selection that meets the accuracy floor.

#### Scenario: Row max timing

- **WHEN** `x.amax(-1)` and `x.amin(-1)` are timed for float32 and bfloat16 inputs at short, medium and long rows (including a split shape) under both backends
- **THEN** each CubeCL time is within the run-to-run spread of the Triton time or faster, or the case is recorded as a short-kernel exception, and the measurements are recorded

#### Scenario: Short-kernel exception

- **WHEN** a case's median is slower than Triton's beyond both backends' relative spread, by at most 1.5 us, and the per-kernel breakdown places the gap in kernels whose Triton time is at most 2.5 us (a split's final stage, a short row)
- **THEN** the case, its per-kernel breakdown and its cause (first-use tuning kept the baseline plan, or the selected plan is marginally slower) are recorded on the bead that changes the selection rule for all reduction types (`6cl`); any larger gap is a failure

#### Scenario: Welford single-kernel timing recorded

- **WHEN** `torch.var_mean(x, -1)` is timed for float32 and bfloat16 inputs at short, medium and split shapes under both backends, comparing one CubeCL Welford kernel against Triton's kernel for the same statistic
- **THEN** the times are recorded with the multi-output bead, and any per-kernel gap beyond the short-kernel exception is investigated with SASS and recorded there, without blocking this change

#### Scenario: Welford timing

- **WHEN** `torch.var_mean(x, -1)` is timed for float32 and bfloat16 inputs at short, medium and split shapes, and LayerNorm and GroupNorm forward at the shapes of `multi-output-kernels`, under both backends
- **THEN** each CubeCL time is within the run-to-run spread of the Triton time or faster, or a short-kernel exception, or a gap fixed in the change or recorded on a bead with its per-kernel breakdown and SASS investigation if fixing it takes much more effort

#### Scenario: Integer, boolean, product, bitwise, and arg reduction dual-GPU timing

- **WHEN** representative shapes (short, medium, long, and split where applicable) of integer `sum`/`max`/`min` (including `int8`/`int32`/`int64`/`uint8`), `any`/`all`, `prod` (`float32`/`bfloat16`/`int64`), `xor_sum` (`int32`), `argmax`/`argmin`, and `max(dim)`/`min(dim)` (`argmax_with_value`/`argmin_with_value`) are timed against Inductor+Triton on RTX 3080 and confirmed on RTX 3090
- **THEN** each CubeCL time is within the run-to-run spread of Triton or faster, or a short-kernel exception, or any real gap is fixed in the change (or investigated with `ncu`/SASS and recorded on a bead if fixing it requires out-of-scope redesign), and all measurements are recorded

## ADDED Requirements

### Requirement: Integer, boolean, and bitwise reduction semantics

Integer, boolean, and bitwise reductions (`sum`, `max`, `min`, `any`, `xor_sum`) SHALL match
eager CUDA (and Inductor+Triton for `xor_sum`) bit for bit across `int8`, `int16`, `int32`,
`int64`, `uint8`, and `bool`. Signed integer `sum` SHALL use explicit modular arithmetic without
C++ signed-overflow UB across every reduction stage, and physical padding SHALL use each
operation's exact edge identity (`All` pads with `1`, `Any` with `0`, `BitXor` with `0`).

#### Scenario: Narrow-integer wrapping without signed UB and default int64 promotion

- **WHEN** `x.sum(-1)` (default `int64`) and `x.sum(-1, dtype=T)` for `T in {int8, int16, int32, int64, uint8}` run on inputs whose private, vector, plane, shared-tree, or split sub-sums overflow signed `T` (including `iN::MAX + 1` and `iN::MIN + iN::MIN`)
- **THEN** default `sum` matches eager `int64` bit for bit and explicit narrow `dtype=T` wraps modulo `2^width` identically to eager CUDA without undefined signed C++ overflow

#### Scenario: Signed vs unsigned integer extrema at type bounds

- **WHEN** `x.amax(-1)` and `x.amin(-1)` run on `int8`/`int16`/`int32`/`int64` rows containing `iN::MIN` and `iN::MAX` and `uint8` rows containing `0`, `127`, `128`, and `255`
- **THEN** signed and unsigned comparisons and identities produce results bit-identical to eager CUDA across all row lengths including ragged tails and split reductions

#### Scenario: Boolean any, all, sum, prod, max, min, and xor_sum

- **WHEN** `x.any(-1)` (including `isfinite` / `GradScaler` predicates over floats and integers), `x.all(-1)`, `b.amax(-1)`, `b.amin(-1)`, `b.max(-1)`, `b.min(-1)`, `x.sum(-1, dtype=torch.bool)` (including rows with 256+ `True` elements), `x.prod(-1, dtype=torch.bool)` (including ragged tails where padding must be `1` rather than `0`), and `torch._prims.xor_sum(x, [1])` (`bool` and integers) run on all-zero, all-one, single-bit, and mixed rows
- **THEN** every output matches eager CUDA bit for bit (and Inductor+Triton / exact bitwise XOR for `xor_sum`)

### Requirement: Product reduction semantics

Product reductions (`prod`) SHALL use explicit UB-free modular integer multiplication on integers
(preserving default `int64` promotion) and logical AND on `bool`. Floating-point `prod` SHALL
accumulate `float16`/`bfloat16` in `float32`, `float32` in `float32`, and `float64` in `float64`
under an independent numerical qualification domain (without scaled/log products and separate
from FP32 `sum`'s relaxed guard) across native, composed, and split plans.

#### Scenario: Floating-point prod bounded finite relative error and exceptional classifications

- **WHEN** `x.prod(-1)` runs on `float32`, `float64`, `float16`, and `bfloat16` tensors across native, composed, and split plans for (a) bounded well-conditioned finite inputs checked by relative error against an independent high-precision reference and Inductor+Triton and (b) explicit exceptional inputs (`0.0 * inf = NaN`, `NaN` propagation, signed zero `-0.0`, genuine overflow to `±inf`, genuine underflow to `±0.0`, and documented reassociation-sensitive near-overflow/underflow cases)
- **THEN** bounded finite rows meet the relative-error and Triton-parity contract, `emulate_precision_casts` rounding holds on 16-bit formats, and exceptional classifications match IEEE/eager semantics

#### Scenario: Integer prod wrapping without signed UB and zero absorption

- **WHEN** `x.prod(-1)` (default `int64`) and `x.prod(-1, dtype=T)` for `T in {int8, int16, int32, int64, uint8}` run on rows with signed wrapping overflow across private, vector, plane, shared, and split stages and rows containing `0`
- **THEN** every output matches eager CUDA bit for bit across unfused, fused, and split plans

### Requirement: Argmax and argmin reduction semantics

All six `arg*` reduction types (`argmax`, `argmin`, `argmax_value`, `argmin_value`,
`argmax_with_value`, `argmin_with_value`) SHALL match eager CUDA and `triton_helpers` for
single-dimension non-empty reductions up to `1_048_576` elements: `NaN` ranks first, ties
(including `-0.0 == +0.0` and `NaN`) pick the lowest `int64` index, padding/inactive lanes NEVER
win regardless of payload, and non-`bool` `max(dim)`/`min(dim)` lower to single-pass `arg*`.

#### Scenario: NaN-first, lowest-index tie-breaking, signed zeros, and half-NaN reconciliation

- **WHEN** `argmax`, `argmin`, `max(dim=-1)`, and `min(dim=-1)` run on `float32`, `float64`, `float16`, and `bfloat16` rows containing multiple `NaN`s, equal finite values, `[-0.0, +0.0]`, `[+0.0, -0.0]`, and `±inf` across short, medium, long, ragged-tail, and strided-column shapes
- **THEN** indices match eager CUDA exactly (first `NaN` or lowest tied index wins), finite/infinite values and signed zeros (`-0.0` vs `+0.0`) match bit for bit on all dtypes, `float32`/`float64` NaN bits are preserved, and `float16`/`bfloat16` NaN sign/payload canonicalization through half↔float conversion is recorded under existing open bead `ddu`

#### Scenario: Validity-aware padding on ragged negative-only, positive-only, and type-bound rows

- **WHEN** `argmax`, `argmin`, `max(dim=-1)`, and `min(dim=-1)` run on ragged non-multiple shapes (including `lines_per_unit == 1`, `== 2`, `> 2`, and inactive plane/cube lanes) with all-negative rows (`argmax`), all-positive rows (`argmin`), all-`iN::MIN` rows (`argmax`), all-`iN::MAX` rows (`argmin`), and all-`±inf` rows
- **THEN** padding/inactive lanes never win regardless of unused value payload, and both returned values and `int64` indices match eager CUDA bit for bit

#### Scenario: Integer argmax and argmin across signed and unsigned bounds

- **WHEN** `argmax`, `argmin`, `max(dim=-1)`, and `min(dim=-1)` run on `int8`, `int16`, `int32`, `int64`, and `uint8` rows containing ties at `min_value`, `max_value`, `0`, and `127`/`128`
- **THEN** both values and `int64` indices match eager CUDA bit for bit

#### Scenario: Single-pass max(dim) and min(dim) fusion and deduplication

- **WHEN** `v, idx = x.max(dim=-1)` and `v, idx = x.min(dim=-1)` are compiled for a non-`bool` CUDA tensor
- **THEN** Inductor lowers them to one fused `argmax_with_value` / `argmin_with_value` reduction kernel computing both outputs in a single pass, matching eager CUDA bit for bit
