# Spec Delta

## MODIFIED Requirements

### Requirement: Admitted reduction types

The backend SHALL compile single- and multi-dimensional reductions (up to `MAX_RANK` reduction
dims) in the admitted set: `sum`, `max`, `min`, `prod` (floats/ints/`bool`); `any` (`bool`);
`xor_sum` (ints/`bool`); single-operand `argmax*`/`argmin*` (floats/ints); and `welford_*`
(`float32`/`float64`). Empty `max`/`min`/`arg*`/`welford_*`, 2-tuple logical-index `arg*`, and
other reductions SHALL be rejected.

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

- **WHEN** `torch.compile` compiles `x.sum(-1)` (default `int64` or explicit integer/bool `dtype`), `x.any(-1)`, `x.all(-1)`, `x.prod(-1)`, `torch._prims.xor_sum(x, [1])`, `x.argmax(-1)`, `x.argmin(-1)`, `x.max(-1)`, or `x.min(-1)` over admitted CUDA dtypes with one or more reduction dimensions
- **THEN** each reduction runs as a CubeCL kernel and no unsupported-capability error is raised

#### Scenario: Unsupported logical-index tuple arg reduction

- **WHEN** a graph requests an `arg*` reduction carrying a 2-tuple `(value, logical_index)` operand
- **THEN** compilation fails before fusion with an unsupported-capability error naming the unsupported construct

#### Scenario: Empty reduction boundary enforced at static and dynamic runtime

- **WHEN** a dynamic or hand-authored reduction with `reduction_extent == 0` is launched for `max`, `min`, `argmax*`, `argmin*`, or `welford_*`
- **THEN** launch validation refuses the empty reduction with a range error rather than silently writing identity values or sentinel indices, whereas empty `sum`/`prod`/`any`/`xor_sum` produce their exact monoid identities (`0`/`1`/`False`/`0`)

### Requirement: Argmax and argmin reduction semantics

All six `arg*` reduction types SHALL match eager CUDA and `triton_helpers` for single- and
multi-dimensional non-empty reductions up to `1_048_576` elements: `NaN` ranks first, ties
(including `-0.0 == +0.0` and `NaN`) pick the lowest row-major logical `int64` index,
padding/inactive lanes never win, and non-`bool` `max(dim)`/`min(dim)` lower to single-pass
`arg*`. Split and 2-tuple logical-index `arg*` reductions remain refused.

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

#### Scenario: Multi-dimensional transposed and permuted argmax/argmin preserve logical row-major indices

- **WHEN** `x.argmax()` and `x.argmin()` run on contiguous, transposed, and permuted multi-dimensional CUDA tensors (up to `1_048_576` elements) containing ties whose logical and physical traversal orders differ and distinct `NaN`s at differing logical vs physical positions
- **THEN** Inductor reduction-loop ordering preserves exact row-major logical coordinates and returned `int64` indices match eager CUDA bit for bit

## ADDED Requirements

### Requirement: Multi-dimensional reduction correctness, logical indexing, and graceful compilation

The backend SHALL compile multi-dimensional reductions (including contiguous multi-axis,
non-contiguous multi-segment such as `dim=(0, 2, 3)`, strided column `dim=(0, 1)`, full-tensor
transposed, and split multi-dim reductions) under both `fallback="strict"` and
`fallback="graceful"` without falling back for the multi-dimensional reduction itself. Flattened
logical reduction coordinates SHALL preserve row-major logical indices for single-operand `arg*`
reductions.

#### Scenario: Conv2d bias gradients, BatchNorm stats, and LayerNorm over multiple trailing dims

- **WHEN** Conv2d bias gradient (`sum(dim=(0, 2, 3))` across held-out and SDXL Downsample2D shapes), `F.batch_norm` training forward/backward, and `F.layer_norm(x, (H, W))` are compiled statically and dynamically under `fallback="strict"` or `fallback="graceful"`
- **THEN** the multi-dimensional reduction nodes compile natively through CubeCL with zero multi-dim-reduction `node_fallback` or `inner_graph_fallback` events and satisfy each reduction type's numerical contract against eager PyTorch and Inductor+Triton

#### Scenario: Split and non-contiguous multi-dimensional reductions across types

- **WHEN** multi-dimensional `sum`, `amax`, `amin`, `prod`, `any`, `all`, and `var_mean` run over strided column (`dim=(0, 1)`), non-contiguous (`dim=(0, 2)`, `dim=(0, 2, 3)`), transposed full-tensor, and long split extents (> 65536 elements) across static and dynamic shapes
- **THEN** every configuration compiles and produces results matching eager PyTorch and Inductor+Triton within each reduction type's qualification contract

#### Scenario: Multi-dimensional reduction Triton parity and timing

- **WHEN** representative multi-dimensional reductions (including SDXL Downsample2D Conv2d bias gradients, GroupNorm forward/backward, LayerNorm over `(H, W)`, and BatchNorm statistics) are benchmarked against Inductor+Triton on RTX 3080 and confirmed on RTX 3090
- **THEN** accuracy meets each reduction type's qualification contract against Triton, and execution time matches or beats Triton beyond noise (or any demonstrated gap is investigated and recorded on a bead with per-kernel attribution)
