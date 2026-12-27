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

## ADDED Requirements

### Requirement: Multi-dimensional reduction correctness, logical indexing, and graceful compilation

The backend SHALL compile multi-dimensional reductions (including contiguous multi-axis,
non-contiguous multi-segment such as `dim=(0, 2, 3)`, strided column `dim=(0, 1)`, full-tensor
transposed, and split multi-dim reductions) under both `fallback="strict"` and
`fallback="graceful"` with zero fallbacks. Flattened logical reduction coordinates SHALL preserve
exact row-major logical indices for single-operand `arg*` reductions regardless of physical layout.

#### Scenario: Conv2d bias gradients, BatchNorm stats, and LayerNorm over multiple trailing dims

- **WHEN** Conv2d bias gradient (`sum(dim=(0, 2, 3))` across held-out and SDXL Downsample2D shapes), `F.batch_norm` training forward/backward, and `F.layer_norm(x, (H, W))` are compiled statically and dynamically under `fallback="strict"` or `fallback="graceful"`
- **THEN** they compile natively through CubeCL with zero `node_fallback` or `inner_graph_fallback` events and match eager PyTorch and Inductor+Triton

#### Scenario: Multi-dimensional argmax and argmin preserve logical row-major indices

- **WHEN** `x.argmax()` and `x.argmin()` run on multi-dimensional contiguous and non-contiguous/transposed CUDA tensors (including ties and `NaN`s)
- **THEN** returned `int64` indices match eager CUDA's flattened row-major logical coordinates bit for bit rather than physical memory offsets

#### Scenario: Split and non-contiguous multi-dimensional reductions across types

- **WHEN** multi-dimensional `sum`, `amax`, `amin`, `prod`, `any`, `all`, and `var_mean` run over strided column (`dim=(0, 1)`), non-contiguous (`dim=(0, 2)`, `dim=(0, 2, 3)`), transposed full-tensor, and long split extents (> 65536 elements) across static and dynamic shapes
- **THEN** every configuration compiles and produces results matching eager PyTorch and Inductor+Triton within each reduction type's qualification contract

#### Scenario: Multi-dimensional reduction Triton parity and timing

- **WHEN** representative multi-dimensional reductions (including SDXL Downsample2D Conv2d bias gradients, GroupNorm forward/backward, LayerNorm over `(H, W)`, and BatchNorm statistics) are benchmarked against Inductor+Triton on RTX 3080 and confirmed on RTX 3090
- **THEN** accuracy meets each reduction type's qualification contract against Triton, and execution time matches or beats Triton beyond noise (or any demonstrated gap is investigated and recorded on a bead with per-kernel attribution)
