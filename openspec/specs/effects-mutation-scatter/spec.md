# effects-mutation-scatter Specification

## Purpose

Enables sound, GIL-free compilation and execution of user-visible in-place mutations, extended PTX atomic accumulation, non-atomic indirect scatters, `masked_scatter`, and Inductor in-place buffer reuse while preserving CUDA `__restrict__` soundness, data-race freedom, address confinement, and Triton performance parity.

## Requirements

### Requirement: User-visible and functionalized in-place mutations compile on CubeCL

The backend SHALL admit FX graphs containing in-place mutations (`add_`, `mul_`, `copy_`, `zero_`, `fill_`, `out=`, and `inplace=True`) without a blanket pre-AOT rejection. Functionalized intermediate mutations SHALL lower normally, and user-visible mutations SHALL compile through unified `"read_write"` or write-only buffer slots matching eager PyTorch outputs, gradients, and caller-visible storage mutation semantics.

#### Scenario: Functionalized intermediate mutation

- **WHEN** a compiled function mutates an intermediate tensor (such as `rms_value.add_(1e-16)`) without mutating any graph input
- **THEN** AOTAutograd functionalizes the mutation, CubeCL compiles the region strictly with zero fallbacks, and results match eager PyTorch

#### Scenario: Direct, sliced, and inplace-keyword mutations

- **WHEN** compiled functions perform `x.add_(1.0)`, `x[:, 1:].add_(1.0)`, `x[:, 1:].copy_(y)`, `x[:, 1:].zero_()`, `torch.add(x, y, out=z)`, `F.relu(x, inplace=True)`, or `F.dropout(x, 0.25, True, inplace=True)`
- **THEN** each compiles strictly on CubeCL, updates the caller's underlying tensor storage in place, leaves untouched slices unchanged, and matches eager PyTorch

#### Scenario: Fused multi-tensor optimizer step

- **WHEN** an in-place AdamW or SGD parameter update step mutates parameter, momentum, and variance buffers in place (up to 16 total unique buffers, including all-`"read_write"` kernels)
- **THEN** Inductor fuses the updates into one CubeCL kernel using unified `"read_write"` buffer slots, executes with 16-byte vectorized loads/stores when aligned, and matches eager PyTorch and Inductor+Triton speed

#### Scenario: In-place reduction mutations

- **WHEN** compiled functions perform `x.add_(x.sum(-1, keepdim=True))` or `y.add_(x.sum(-1))`
- **THEN** each compiles strictly on CubeCL (including single-buffer `"read_write"` reductions), routes `"read_write"` and `"partial_write"` reductions to native reduction plans rather than CubeK bridge plans, and matches eager PyTorch

#### Scenario: Aliased input pairs and unsafe self-overlapping copies

- **WHEN** a function is called with aliased inputs `fn(t, t)` or performs `x.copy_(x.flip(0))` or `x.copy_(x.T)`
- **THEN** AOTAutograd/Inductor separates unsafe self-copies into distinct kernels or deduplicates identical inputs so every launched kernel satisfies the `"read_write"` and aliasing contracts and matches eager PyTorch

### Requirement: Race-free read-write and partial-write invariants

The compiler and runtime SHALL reject any `"read_write"` or `"partial_write"` kernel that cannot be proven free of data races, out-of-bounds writes, or `__restrict__` aliasing violations. Every `"read_write"` buffer SHALL use one pointer parameter, identical direct load/store indices, load-before-store order, no `atomic_add`, schema-3 cross-phase isolation with a pre-store barrier, and runtime layout/coordinate injectivity plus address confinement.

#### Scenario: Shifted self-overlapping copy rejected cleanly

- **WHEN** `x[1:].copy_(x[:-1])` lowers to a single node reading `x` at `linear` and writing `x` at `linear + stride`
- **THEN** strict mode refuses the kernel with `UnsupportedCubeCL` naming the mismatched `"read_write"` index expressions rather than launching a data race, and `fallback="graceful"` recovers cleanly

#### Scenario: Non-injective index or undersized target rejected before launch

- **WHEN** a `"read_write"` or `"partial_write"` kernel uses a colliding index expression (such as `constant(0)` or `linear % 2`), an expanded/overlapping view (`stride == 0` with `size > 1` or overlapping `as_strided`), or a logical `numel` exceeding the buffer's confined footprint (such as `numel = 8` on a 4-element linear target)
- **THEN** launch validation refuses execution with a `LaunchContractError` before GPU submission

#### Scenario: Store before load or unsafe schema-3 cross-phase reload rejected

- **WHEN** a descriptor stores to a `"read_write"` buffer before loading it, or a schema-3 reduction has an `outer`-scope `"read_write"` buffer that is also read inside a `reduction`-scope (`per_element`) store closure
- **THEN** validation rejects the descriptor without producing a cached artifact; valid schema-3 `"read_write"` reductions emit an explicit barrier (`sync` / `SyncOp(Plane)`) before `stores()`

#### Scenario: Non-repeatability and zero-clone selection

- **WHEN** a kernel declares any `"read_write"`, `"partial_write"`, `atomic_add`, or indirect-store buffer (including inside `masked` bodies)
- **THEN** `artifact.repeatable` is `False`, `prepared()` repeated benchmarking is refused, and first-use plan selection chooses a deterministic legal plan without cloning mutated buffers or benchmarking on user storage

### Requirement: Extended PTX atomic_add dtypes and capability gating

The backend SHALL support non-deterministic `atomic_add` for `float32`, `float64`, `float16`, `int32`, and `int64` on `sm_80+` GPUs, and for `bfloat16` when target compute capability is `sm_90+`, via native CubeCL PTX atomic lowering. Unsupported atomic dtypes (`int8`, `int16`, `uint8`, `bool`, FP8, and `bfloat16` on `cc < (9, 0)`), unsupported scatter modes (`prod`, `amax`, `amin`), direct or indirect atomics in reductions/RNG, and deterministic-mode `atomic_add` SHALL be refused.

#### Scenario: Generated and descriptor-level atomic scatter accumulation

- **WHEN** `scatter_add`, `scatter_reduce(..., reduce="sum")`, or `index_put(..., accumulate=True)` executes in non-deterministic mode on `float16`, `int32`, `float32`, or `float64` (through Inductor) or `int64` (via direct descriptor compilation or generated Inductor nodes), including colliding duplicate indices and dynamic shapes
- **THEN** CubeCL compiles and executes the atomic kernel (keeping all direct and indirect `atomic_add` nodes single-node unfused) and matches eager PyTorch under dtype-appropriate tolerances (bit-exact for integers)

#### Scenario: Bfloat16 atomic_add capability gating before cache lookup

- **WHEN** a `bfloat16` `atomic_add` descriptor (including inside a `masked` body) or generated node targets a GPU with compute capability below `sm_90` (such as `sm_86`)
- **THEN** admission and `compile_descriptor` refuse it cleanly before cache lookup or NVRTC/PTX loading rather than emitting invalid PTX; offline `sm_90` NVRTC compilation emits `red.relaxed.gpu.add.noftz.bf16`

#### Scenario: Unsupported atomic dtypes, modes, and deterministic algorithms

- **WHEN** `scatter_add` or `index_put(..., accumulate=True)` targets `int8`, `int16`, `uint8`, `bool`, or FP8, or `scatter_reduce` requests `prod`/`amax`/`amin`, or `torch.use_deterministic_algorithms(True)` is enabled
- **THEN** strict mode uses Inductor's native ATen extern path (`IndexPutFallback`/`ScatterFallback`) where Inductor emits it or rejects unsupported generated atomic nodes cleanly, and graceful mode routes only genuinely unsupported generated ops to Pass 1 ATen fallback without misattributing native Inductor externs

### Requirement: Non-atomic indirect scatter and masked_scatter support

The backend SHALL support non-atomic indirect stores (`index_put_(accumulate=False)`, `scatter_(reduce=None)`, and the zeroing pass of `scatter_reduce(..., reduce="sum", include_self=False)`) across all supported storage dtypes under PyTorch's nondeterministic duplicate-index contract in non-deterministic mode, even when destination `numel` exceeds index `numel`, and SHALL advertise `BackendFeature.MASKED_SCATTER_WITH_INDEX`.

#### Scenario: Partial-index non-atomic scatter and include_self=False

- **WHEN** `base.index_put_((idx,), vals, accumulate=False)`, `base.scatter_(dim, idx, src)`, or `base.scatter_reduce(dim, idx, src, reduce="sum", include_self=False)` runs in non-deterministic mode across static or dynamic shapes (including `base.numel() > idx.numel()`)
- **THEN** CubeCL compiles and executes without tripping `output_numel` extent mismatches, enforces storage bounds and on-device `[0, size)` indirect index bounds, and matches eager PyTorch (deterministic mode routes through deterministic ATen externs or refuses nondeterministic scatter)

#### Scenario: Masked scatter with index edge cases

- **WHEN** `dst.masked_scatter(mask, src)` or `dst.masked_scatter_(mask, src)` runs across partial masks, all-True masks, all-False masks with an empty source, and dynamic shapes
- **THEN** Inductor uses `MASKED_SCATTER_WITH_INDEX`, out-of-mask negative `cumsum - 1` indices never trap under `ops.masked`, outputs match eager PyTorch, and an insufficient source tensor with True mask positions triggers the on-device bounds check

### Requirement: Inductor in-place buffer reuse (Checkpoint 2)

When `BackendFeature.INPLACE_BUFFERS` is enabled, the backend SHALL lower Inductor's `InplacedBuffer` assignments for dead pointwise intermediates onto unified `"read_write"` buffer slots (skipping `RemovedArg`, passing `other_names[-1]`, and gating incompatible reuse). Automatic reduction in-place reuse SHALL stay gated (`self.mutations = None`) to preserve CubeK performance (tracked on bead `7gp`).

#### Scenario: Dead pointwise intermediate reused in place

- **WHEN** a multi-step pointwise chain has dead intermediates that Inductor schedules into `self.args.inplace_buffers` (including 3+ chained names, `RemovedArg` entries, reshapes, and 5% storage slack)
- **THEN** CubeCL maps each live `InplacedBuffer` onto one `"read_write"` slot using `other_names[-1]` after `ReuseLine`, matches eager PyTorch bit for bit, and reduces intermediate buffer allocations

#### Scenario: Automatic reduction reuse gated to preserve CubeK parity

- **WHEN** `INPLACE_BUFFERS` is enabled across reduction workloads (including LayerNorm, Softmax, GroupNorm, and `var_mean` after matmul)
- **THEN** reduction kernels gate `decide_inplace_update` (`self.mutations = None`) so CubeK `COMPOSED_REDUCE` plans are never displaced and multi-output reductions never collide stores, while pointwise workloads (such as AdamW and `mlp_chain`) still benefit from `"read_write"` reuse
