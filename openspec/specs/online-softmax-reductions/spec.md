# online-softmax-reductions Specification

## Purpose

Defines the end-to-end contract for Inductor's online softmax reduction lowering (`reduce-softmax`: `online_softmax_reduce`, `fmax`, and `fmaximum`), covering Inductor post-grad enablement, persistent two-pass versus single-pass coupled `(max, sum)` streaming and split execution, floating-point special-value semantics, and dual-GPU accuracy and performance qualification against Inductor with Triton.

## Requirements

### Requirement: Inductor online softmax lowering enabled for CubeCL

When `torch._inductor.config.online_softmax` is enabled (the default), compiling a softmax or log-softmax pattern (`amax -> sub -> exp -> sum`) for a CUDA tensor under the CubeCL backend SHALL rewrite it to `inductor_prims.prepare_softmax_online`, matching Inductor with Triton. Setting `config.online_softmax = False` SHALL bypass the rewrite and preserve the separate `amax` and `sum` lowering.

#### Scenario: Softmax and log-softmax rewrite enabled by default

- **WHEN** `F.softmax(x, dim=-1)` or `F.log_softmax(x, dim=-1)` is compiled for a CUDA float32, float64, float16, or bfloat16 tensor with default Inductor config (`config.online_softmax = True`)
- **THEN** Inductor's post-grad pass rewrites the graph through `prepare_softmax_online` and the resulting kernels compile and run natively through the CubeCL backend without Triton or GIL re-enablement

#### Scenario: Disabling online softmax preserves explicit two-reduction lowering

- **WHEN** `F.softmax(x, dim=-1)` is compiled with `config.online_softmax = False`
- **THEN** Inductor does not emit `prepare_softmax_online` or `online_softmax_reduce`, and the graph continues to compile and match eager PyTorch through `max` and `sum`

### Requirement: Fmax reduction algebra and NaN-identity padding

`fmax` SHALL reduce floating-point values (`float32`/`float64` accumulators over `float32`, `float64`, `float16`, `bfloat16` inputs) using non-NaN-propagating `fmaximum` (`FMaxOp`) with `NaN` as its exact two-sided algebraic identity across accumulator initialization, ragged tail padding, plane reductions, and shared-memory merges, so non-NaN values always beat `NaN` and all-`NaN` rows consistently return `NaN` regardless of row length or physical topology.

#### Scenario: Fmax over all-NaN, partial-NaN, -inf, and signed-zero rows across ragged shapes

- **WHEN** an `fmax` reduction runs on all-`NaN`, single-`NaN` plus finite, all-`-inf`, all-`-0.0`, and mixed `-0.0`/`+0.0` rows at both power-of-two (`D = 8, 128`) and ragged non-power-of-two (`D = 1, 13, 37`) lengths across `Unit`, `CubeGroups`, `Plane`, `Cube`, and native plans
- **THEN** all-`NaN` rows return `NaN` (never `-inf`), rows with any non-`NaN` element return the non-`NaN` maximum, all-`-inf` returns `-inf`, all-`-0.0` returns `-0.0`, and mixed `-0.0`/`+0.0` returns `+0.0`

### Requirement: Online softmax coupled reduction semantics and special values

`online_softmax_reduce` SHALL compute `(max, sum)` in `float32`/`float64` (for admitted float
inputs) across 1-operand unsplit and 2-operand split forms under one topology-invariant truth table:
empty partial identity `(-inf, 0.0)`, NaN-propagating max, `sum = NaN` whenever any active element
is `NaN` or `+inf` (including `D = 1` and padded warps), `(-inf, D)` for all-`-inf` rows, and
`out_max == -inf` rescaling guards matching pinned Inductor+Triton.

#### Scenario: Raw (max, sum) special-value truth table across all topologies and split stages

- **WHEN** `online_softmax_reduce` (1-operand or 2-operand) runs across scalar `D = 1`, ragged `D = 13`, streaming `D = 2048`/`2049`, and split `D = 65539` on all-finite, all-`NaN`, single-`NaN`, all-`-inf`, mixed causal `-inf` + finite, single-`+inf`, all-`+inf`, `+inf` + `-inf`, all-`-0.0`, and mixed `-0.0`/`+0.0` rows
- **THEN** scalar accumulation, vector-max accumulation, pairwise combine, two-phase lane/plane/cube merges, and split stages agree on exact maximum semantics (including signed zero) and exact exceptional classifications — `(NaN, NaN)` for any `NaN`, `(+inf, NaN)` for any `+inf`, `(-inf, D)` for all-`-inf`, `(-0.0, D)` for all-`-0.0`, and `(+0.0, D)` for mixed `-0.0`/`+0.0` — while finite/causal-`-inf` normalization sums agree within floating-point reduction tolerances

#### Scenario: Causal-mask mixed -inf and finite rows

- **WHEN** `F.softmax(x, dim=-1)` and `F.log_softmax(x, dim=-1)` run on rows mixing finite values with `-inf` (including leading, trailing, and interior `-inf` entries, as in causal attention masks) across persistent, streaming, and split shapes
- **THEN** `-inf` entries contribute zero mass to the sum and receive `0.0` (softmax) or `-inf` (log-softmax), while finite entries match eager PyTorch and Inductor+Triton within dtype accuracy tolerances

#### Scenario: Nonfinite rows (NaN, +inf, all -inf) and signed zeros in softmax consumers

- **WHEN** `F.softmax(x, dim=-1)` and `F.log_softmax(x, dim=-1)` run on rows containing `NaN` (in any position, including singleton `D = 1` rows), `+inf`, all `-inf`, and mixed `-0.0` / `+0.0` across `float32`, `float64`, `float16`, and `bfloat16` for persistent, streaming, and split shapes
- **THEN** rows with `NaN`, `+inf`, or all `-inf` produce all `NaN` outputs matching eager CUDA and Inductor+Triton, and finite signed-zero rows produce uniform `1 / D` probabilities (`-log(D)` for log-softmax) matching eager CUDA

#### Scenario: Masked ragged split Stage-0 and Stage-1 partial combine

- **WHEN** `F.softmax(x, dim=-1)` and `F.log_softmax(x, dim=-1)` are compiled at ragged split extents (such as `8×65539` or `8×131071`, static and dynamic) where Stage-0 masks out-of-bounds lanes to `(-inf, 0.0)` and Stage-1 combines partial `(max, sum)` pairs
- **THEN** both split stages and the consumer epilogue compile natively (3 kernels total instead of 5), padded lanes contribute zero mass regardless of values, and outputs match eager PyTorch and Inductor+Triton

#### Scenario: Empty-tensor softmax graph vs empty reduction descriptor refusal

- **WHEN** `F.softmax(torch.empty(4, 0, device="cuda"), dim=-1)` or `F.log_softmax(torch.empty(4, 0, device="cuda"), dim=-1)` is compiled as a PyTorch graph versus a dynamic or hand-authored schema-3 descriptor launching `fmax` or `online_softmax_reduce` with `reduction_extent == 0`
- **THEN** the graph-level empty-tensor softmax/log-softmax succeeds and returns an empty `(4, 0)` tensor matching eager PyTorch, whereas launching a raw `fmax` or `online_softmax_reduce` reduction descriptor with `reduction_extent == 0` is refused at runtime with a range error

### Requirement: Persistent two-pass softmax fallback via fmax and sum

For a 1-operand `online_softmax_reduce` on a persistent-size row where Inductor's persistent heuristic applies, the backend SHALL lower it to two register-reusable reductions — `fmax` followed by `sum(exp(x - vmax))` — matching Inductor with Triton so short register-held rows avoid per-element online exponential rescaling.

#### Scenario: Short persistent row lowers via fmax and sum

- **WHEN** `F.softmax(x, dim=-1)` or `F.log_softmax(x, dim=-1)` is compiled for a short persistent row (such as `64×128` or `64×512` `float32` / `bfloat16`)
- **THEN** the generated kernel uses `fmax` and `sum` in a single composed kernel launch (1 input read pass in register-held mode), matches eager PyTorch and Inductor+Triton including `NaN` rows, and incurs no extra `online_softmax_reduce` rescaling

### Requirement: Single-pass streaming and split online softmax execution

For non-persistent streaming rows and all 2-operand split `online_softmax_reduce` kernels, the backend SHALL emit the coupled `(max, sum)` online softmax reduction directly, executing unmasked contiguous kernels through CubeK's generic composed-reduction infrastructure and masked, strided, or mixed-accumulator kernels through the native cooperative emitter.

#### Scenario: Long streaming row executes in two DRAM read passes

- **WHEN** `F.softmax(x, dim=-1)` or `F.log_softmax(x, dim=-1)` is compiled for a long unsplit row (such as `2048×8192` `float32`/`bfloat16` or `1024×4096` `float64`)
- **THEN** the kernel lowers to one coupled `online_softmax_reduce` barrier plus consumer epilogue through CubeK composed reductions (reading the input in 2 streaming passes instead of 3) and matches eager PyTorch and Inductor+Triton

#### Scenario: Dynamic shape crossing persistent and streaming regimes

- **WHEN** `F.softmax(x, dim=-1)` compiled with dynamic row length runs across short, medium, and long extents (such as `D = 128`, `2048`, `8192`)
- **THEN** every shape executes natively with zero fallbacks and matches eager PyTorch

#### Scenario: Strided column softmax and multi-dim softmax

- **WHEN** `F.softmax(x, dim=0)` (such as `1024×128` or `64×256` strided columns) and multi-axis fused softmax consumers (such as `F.softmax(x * scale + bias, dim=-1)`) are compiled
- **THEN** all kernels compile natively without unsupported-capability errors and match eager PyTorch and Inductor+Triton

### Requirement: Component-aware numerical comparison and dual-GPU qualification

Per-output comparison SHALL treat direct `fmax` and `online_softmax_reduce` component `0` (`max`)
as exact, normalization sums (both `online_softmax_reduce` component `1` and persistent
`fmax + sum(exp(x - vmax))`) as elementwise non-negative sums without inheriting FP32 `sum`'s
coarse guard, and computed softmax consumers elementwise. Forward and backward workloads SHALL be
qualified against high-precision references and Inductor+Triton on RTX 3080 and RTX 3090.

#### Scenario: Dual-GPU forward and backward accuracy, probability-mass, and timing qualification

- **WHEN** the qualification harness runs forward and backward `softmax` and `log_softmax` across `float32`, `bfloat16`, and `float64` (with `float16` correctness covered in the contract test suite and `float16` timing deferred to the next relevant timing campaign) at short (`64×128`, `64×512`), medium (`300×4096`), long streaming (`2048×8192`), split (`8×131072`, `8×65539`), strided column (`1024×128 dim=0`), and wide-logit-spread small-probability inputs on RTX 3080 and RTX 3090
- **THEN** outputs satisfy component-aware comparison against independent `float64` / `decimal.Decimal` references and Triton (including probability-mass conservation `sum(p) ≈ 1.0`, non-negativity, and accurate small nonzero probabilities), raw JSON captures and executable harness are preserved under `cubecl_torch/testing/results/online-softmax-reductions/`, and kernel durations match or beat Triton beyond noise (or any remaining gap is investigated with `ncu`/SASS and tracked on a bead)
