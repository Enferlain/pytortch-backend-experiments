# Spec Delta

## Purpose

Defines the Inductor scheduling features exposed by the CubeCL backend: horizontal `FOREACH` and
combo-kernel fusion, 2-D pointwise tiling for strided/transposed memory coalescing, and the
explicit non-applicability disposition for Halide-only store-loop ordering.

## ADDED Requirements

### Requirement: Horizontal FOREACH and combo-kernel execution

The backend SHALL advertise `BackendFeature.FOREACH` to Inductor and execute `ForeachKernelSchedulerNode`
groups — both from `torch._foreach_*` / multi-input `torch.cat` under default configuration and from
opt-in `options={"combo_kernels": True}` — by horizontally fusing eligible pointwise subkernels into
multi-subkernel CubeCL combo launches while carving out ineligible subkernels to standalone CubeCL
kernels without falling back or importing Triton.

#### Scenario: Multi-tensor foreach update fuses horizontally under default config

- **WHEN** a function applying `torch._foreach_*` updates (including mixed tensor sizes and in-place mutations such as AdamW/SGD parameter steps) is compiled with `backend=compile_backend` under default options
- **THEN** eligible subkernels execute in horizontally fused CubeCL combo kernels (materially fewer GPU launches than standalone execution), outputs match eager PyTorch and Triton under the numerical policy, GIL stays disabled, and Triton is never imported

#### Scenario: Opt-in combo_kernels fuses independent pointwise nodes

- **WHEN** a function containing independent pointwise branches is compiled with `options={"combo_kernels": True}`
- **THEN** eligible independent pointwise nodes fuse horizontally into a CubeCL combo kernel, and outputs match eager PyTorch

#### Scenario: Partitioning and carve-out preserve zero-fallback execution

- **WHEN** a `ForeachKernelSchedulerNode` exceeds the per-combo buffer or scalar budget or mixes combo-eligible pointwise subkernels with ineligible subkernels (such as reductions, scans, sorts, templates, or unsupported effects)
- **THEN** eligible subkernels are partitioned across one or more bounded combo launches and ineligible subkernels execute cleanly as standalone CubeCL kernels with zero fallbacks and exact results

#### Scenario: Dynamic shapes, CUDA graph capture, and free-threaded concurrency on combo kernels

- **WHEN** a compiled combo kernel executes with dynamic subkernel shapes (including zero-element subkernels), under `mode="reduce-overhead"` / CUDA graph capture and replay, or concurrently across multiple free-threaded Python threads on separate streams
- **THEN** outputs match eager PyTorch, captured graphs replay accurately against updated inputs without host copies or cross-stream waits, and concurrent launches complete without data races or GIL re-enablement

### Requirement: Cross-subkernel aliasing and mutation safety in combo kernels

Combo-kernel launch validation SHALL enforce every single-kernel buffer, dtype, device, layout,
extent, byte-bounds, `read_write` injectivity/confinement, and aliasing invariant both within each
subkernel and across distinct subkernels executing concurrently in the same GPU launch.

#### Scenario: Cross-subkernel storage overlap is refused before submission

- **WHEN** a compiled combo kernel is invoked with tensors where a writable buffer of one subkernel shares overlapping storage bytes with any readable or writable buffer of another subkernel (or with a non-matching buffer of the same subkernel)
- **THEN** launch validation refuses execution with a launch-contract error before GPU submission

#### Scenario: Disjoint views of shared storage across subkernels remain valid

- **WHEN** two subkernels in a combo kernel write provably disjoint byte slices of a shared output storage (such as multi-input `torch.cat` output views)
- **THEN** launch validation admits the launch and every slice is written accurately without corruption

#### Scenario: Single-kernel buffer contract remains unchanged

- **WHEN** an ordinary non-combo descriptor (schema 3 or 4) declares more than 16 buffers
- **THEN** descriptor and native compiler validation continue to refuse it under the existing 16-buffer single-kernel limit

### Requirement: 2-D pointwise tiling and coalesced transpose execution

The backend SHALL reuse Inductor's stride-1 tiling analysis for pointwise schedules to admit 2-D
`(y, x)` tilings and execute 2-D tiled pointwise kernels with warp-coalesced global memory accesses
across both axes, matching or beating Inductor+Triton on 2-D and batched 3-D transposes and fused
transpose-pointwise workloads without regressing 1-D pointwise kernels.

#### Scenario: 2-D and batched 3-D transposes execute via 2-D tiled coalesced plans

- **WHEN** a 2-D transpose (`x.transpose(0, 1).contiguous()`), a batched 3-D/4-D transpose (`x.transpose(1, 2).contiguous()`), or a fused transpose-pointwise expression (`a + b.transpose(0, 1)` with activation/cast) is compiled across `float32`, `bfloat16`, `float16`, `float64`, and non-tile-multiple shapes
- **THEN** Inductor selects a 2-D `(y, x)` tiling, the CubeCL backend compiles and runs a coalesced 2-D tiled kernel (staging `y`-unit-stride loads through padded bank-conflict-free shared memory), and results match eager PyTorch across all elements including ragged edges

#### Scenario: 2-D tiled dynamic shapes, CUDA graph capture, and read-write safety

- **WHEN** a 2-D tiled pointwise kernel executes across dynamic `(Y, X)` shapes (including zero extents and non-multiples of the tile width), inside a captured CUDA graph, or on tensors that violate layout/bounds/aliasing contracts
- **THEN** valid launches produce exact outputs and replay accurately under CUDA graphs, and invalid launches are refused before GPU submission

#### Scenario: Performance parity against Inductor+Triton

- **WHEN** representative 2-D/3-D transposes, fused transpose-pointwise kernels, and multi-tensor `torch._foreach_*` workloads are benchmarked at matched settings on RTX 3080 and RTX 3090
- **THEN** CubeCL closes the measured 1-D/non-foreach gaps and meets the project's Triton-floor accuracy and speed standard without regressing existing 1-D pointwise or corpus manifest realizations

### Requirement: Explicit non-applicability of PREFER_STORE_LOOP_ORDER

The backend SHALL NOT advertise `BackendFeature.PREFER_STORE_LOOP_ORDER`, matching pinned PyTorch
2.14.1's `TritonScheduling` (which intentionally leaves loop reordering aware of both read and write
addresses, whereas `PREFER_STORE_LOOP_ORDER` is Halide-specific), and SHALL record this disposition
in the contract coverage inventory.

#### Scenario: Coverage inventory records scheduling family completeness

- **WHEN** `coverage_inventory` is generated and inspected after this change
- **THEN** `FOREACH` and `2-D tiling` are recorded as `implemented` with their declared scope and tests, `PREFER_STORE_LOOP_ORDER` is recorded as `n/a` with the pinned PyTorch rationale, and already-completed runtime items (`9zp`, `dm4`) are synced
