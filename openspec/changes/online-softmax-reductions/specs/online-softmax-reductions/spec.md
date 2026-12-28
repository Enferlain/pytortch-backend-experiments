# Spec Delta

## Purpose

Defines the end-to-end contract for Inductor's online softmax reduction lowering (`reduce-softmax`: `online_softmax_reduce`, `fmax`, and `fmaximum`), covering Inductor post-grad enablement, persistent two-pass versus single-pass coupled `(max, sum)` streaming and split execution, floating-point special-value semantics, and dual-GPU accuracy and performance qualification against Inductor with Triton.

## ADDED Requirements

### Requirement: Inductor online softmax lowering enabled for CubeCL

When `torch._inductor.config.online_softmax` is enabled (the default), compiling a softmax or log-softmax pattern (`amax -> sub -> exp -> sum`) for a CUDA tensor under the CubeCL backend SHALL rewrite it to `inductor_prims.prepare_softmax_online`, matching Inductor with Triton. Setting `config.online_softmax = False` SHALL bypass the rewrite and preserve the separate `amax` and `sum` lowering.

#### Scenario: Softmax and log-softmax rewrite enabled by default

- **WHEN** `F.softmax(x, dim=-1)` or `F.log_softmax(x, dim=-1)` is compiled for a CUDA float32, float64, float16, or bfloat16 tensor with default Inductor config (`config.online_softmax = True`)
- **THEN** Inductor's post-grad pass rewrites the graph through `prepare_softmax_online` and the resulting kernels compile and run natively through the CubeCL backend without Triton or GIL re-enablement

#### Scenario: Disabling online softmax preserves explicit two-reduction lowering

- **WHEN** `F.softmax(x, dim=-1)` is compiled with `config.online_softmax = False`
- **THEN** Inductor does not emit `prepare_softmax_online` or `online_softmax_reduce`, and the graph continues to compile and match eager PyTorch through `max` and `sum`

### Requirement: Online softmax coupled reduction semantics and special values

`online_softmax_reduce` SHALL compute `(max, sum)` in `float32`/`float64` (for admitted float
inputs) across both 1-operand unsplit and 2-operand split forms. Identity SHALL be `(-inf, 0.0)`,
max updates SHALL propagate `NaN`, `(-inf, 0.0)` partials SHALL act as exact two-sided identities,
and rescaling SHALL guard `out_max == -inf` against `-inf - (-inf)` cancellation.

#### Scenario: Causal-mask mixed -inf and finite rows

- **WHEN** `F.softmax(x, dim=-1)` and `F.log_softmax(x, dim=-1)` run on rows mixing finite values with `-inf` (including leading, trailing, and interior `-inf` entries, as in causal attention masks) across persistent, streaming, and split shapes
- **THEN** `-inf` entries contribute zero mass to the sum and receive `0.0` (softmax) or `-inf` (log-softmax), while finite entries match eager PyTorch and Inductor+Triton within dtype accuracy tolerances

#### Scenario: Nonfinite rows (NaN, +inf, all -inf) and signed zeros

- **WHEN** `F.softmax(x, dim=-1)` and `F.log_softmax(x, dim=-1)` run on rows containing `NaN` (in any position, including singleton `D = 1` rows), `+inf`, all `-inf`, and mixed `-0.0` / `+0.0` across `float32`, `float64`, `float16`, and `bfloat16` for persistent, streaming, and split shapes
- **THEN** rows with `NaN`, `+inf`, or all `-inf` produce all `NaN` outputs matching eager CUDA and Inductor+Triton, and finite signed-zero rows produce uniform `1 / D` probabilities (`-log(D)` for log-softmax) matching eager CUDA

#### Scenario: Masked ragged split Stage-0 and Stage-1 partial combine

- **WHEN** `F.softmax(x, dim=-1)` and `F.log_softmax(x, dim=-1)` are compiled at ragged split extents (such as `8×65539` or `8×131071`, static and dynamic) where Stage-0 masks out-of-bounds lanes to `(-inf, 0.0)` and Stage-1 combines partial `(max, sum)` pairs
- **THEN** both split stages and the consumer epilogue compile natively (3 kernels total instead of 5), padded lanes contribute zero mass regardless of values, and outputs match eager PyTorch and Inductor+Triton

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

### Requirement: Online softmax numerical and dual-GPU performance qualification

Online softmax reductions (`softmax`, `log_softmax`, `fmax`, `fmaximum`) SHALL be qualified against Inductor with Triton on both RTX 3080 and RTX 3090 across short, medium, long streaming, split, strided column, and `float64` shapes. Accuracy SHALL meet the project numerical policy (Triton as the floor), and GPU kernel durations SHALL match or beat Triton beyond measurement noise (or any real gap SHALL be fixed or investigated with `ncu`/SASS and tracked on a bead).

#### Scenario: Dual-GPU accuracy and timing qualification

- **WHEN** the qualification harness runs `softmax` and `log_softmax` across `float32`, `bfloat16`, `float16`, and `float64` at short (`64×128`, `64×512`), medium (`300×4096`), long streaming (`2048×8192`), split (`8×131072`, `8×65539`), and strided column (`1024×128 dim=0`) shapes on RTX 3080 and RTX 3090
- **THEN** outputs satisfy the numerical policy against float64 reference and Triton, raw JSON captures and executable harness are preserved under `cubecl_torch/testing/results/online-softmax-reductions/`, and kernel durations match or beat Triton beyond noise (or any remaining gap is investigated and tracked on a bead)
