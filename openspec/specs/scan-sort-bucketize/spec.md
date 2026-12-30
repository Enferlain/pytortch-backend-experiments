# scan-sort-bucketize Specification

## Purpose

Defines end-to-end compilation and execution for Inductor's `scan` coverage family across
`bucketize`, `scan` (including multi-output tuple scans and multi-block `SplitScan`), and `sort`,
preserving pinned PyTorch/Triton numerical, NaN, signed-zero, tie-breaking, padding, fusion, CUDA
graph capture, and GIL-free execution contracts.

## Requirements

### Requirement: Pointwise bucketize and searchsorted execution

The backend SHALL advertise `BackendFeature.BUCKETIZE` and lower `ops.bucketize` inside pointwise
kernels across 1-D and N-D `boundaries`, optional `sorter`, `right=False` and `right=True`,
`int32` and `int64` outputs, static and dynamic shapes, and all supported value/boundary dtypes.

#### Scenario: 1-D bucketize and N-D searchsorted with optional sorter

- **WHEN** `torch.bucketize` (1-D boundaries, `right=False`/`True`, `out_int32=False`/`True`) and `torch.searchsorted` (1-D and N-D `sorted_sequence`, optional `sorter`, scalar and tensor queries) compile on CubeCL
- **THEN** outputs match eager PyTorch bit-for-bit across float, integer, mixed-dtype (including mixed integer/`float16` and integer/`bfloat16` semantic promotion rounding in both operand orientations before widening to `float32`), empty-boundary, out-of-range, and dynamic-shape inputs

#### Scenario: NaN, signed-zero, validated storage spans, overflow-safe addressing, and output range safety

- **WHEN** `ops.bucketize` receives floating-point `NaN`, `-0.0`, `+0.0`, `±inf`, non-contiguous strided `boundaries`/`sorter` buffers (including malformed out-of-range sorter values, negative extents/strides, overflowing `(boundaries_size - 1) * stride`, extreme base offsets, or `boundaries_storage_size` / `sorter_storage_size` exceeding the validated buffer span), or `boundaries_size > 2^31 - 1` with `indexing_dtype == int32` (or `>= 2^63 - 1` with `int64`)
- **THEN** `NaN` queries map to the end (`boundaries_size`), `-0.0` and `+0.0` map identically, declared storage limits are bound to validated accessible tensor spans at compile and launch time, non-negative extent/stride and overflow-safe signed 64-bit address arithmetic prevent wrap-around OOB reads, logical `sorter` indices (`0 <= mid_idx < boundaries_size`) and storage bounds are checked before dereferencing `boundaries`, and unrepresentable output sizes are refused cleanly

### Requirement: Single-cube cooperative scan and tuple scan execution

The backend SHALL advertise `BackendFeature.SCAN` and `BackendFeature.TUPLE_REDUCTION` and execute
single-cube cooperative inclusive scans (`ops.scan`) for pure side-effect-free associative
`combine_fn` subgraphs over `K in 1..=4` heterogeneous-dtype tuple elements (refusing `K > 4`
cleanly), preserving UB-free integer modular wrapping, arbitrary row lengths (persistent and
looped multi-tile carry), and fused pointwise prologues/epilogues.

#### Scenario: Core scalar and tuple scan operations

- **WHEN** `cumsum`, `cumprod`, `logcumsumexp`, `cummax`, `cummin`, and multi-tensor `associative_scan` compile on CubeCL across short, medium, long, and dynamic shapes (including `float16`/`bfloat16` upcast to `float32`, `float32`, `float64`, signed/unsigned integers, and `bool`)
- **THEN** outputs match eager PyTorch and Inductor+Triton within each combiner's numerical band, `logcumsumexp` guards `(±inf) - (±inf)` without spurious `NaN`, and `cummax`/`cummin` break ties to the rightmost index with `NaN` beating non-`NaN`

#### Scenario: Non-commutative combine order, preceding-thread prefix, and inter-tile reuse

- **WHEN** a non-commutative associative scan or multi-tile looped scan (`num_splits == 1`, extent exceeding one tile across multiple elements per thread and multiple planes) runs across multiple warps and tiles
- **THEN** every element composes previous-tile carry, preceding-plane prefix, preceding-thread exclusive prefix, and local scanned value strictly left-to-right, barriers guard shared-memory reuse between tiles, and tile `0` never mixes uninitialized carry state into outputs

### Requirement: Multi-block split scan and fused masked_scatter

The backend SHALL execute Inductor's single-output 2-D `SplitScan` (`K == 1`, `(x, r)`) using a
forward-progress-safe multi-block scan (dynamic logical tile ID assignment with verified
device-scoped release/acquire workspace ordering on CUDA `sm_70+`, or a safe multi-pass fallback
on targets lacking those guarantees), fusing prologues and lazy epilogues (including
`masked_scatter`) into one kernel without materializing an intermediate prefix-sum tensor.

#### Scenario: Long 1-D scans and fused masked_scatter

- **WHEN** long 1-D `cumsum`, `cumprod`, `logcumsumexp`, and `masked_scatter` (`numel` up to `>= 1M`, static and dynamic, with partial, all-True, all-False empty-source, and insufficient-source trapping masks) compile on CubeCL
- **THEN** `SplitScan` executes in a single fused kernel with forward-progress-safe dynamic tile assignment and verified release/acquire workspace ordering, preserves lazy `_unsafe_masked_index` loads and write safety, matches eager PyTorch and Triton outputs, eliminates the intermediate `int64` cumsum allocation in `masked_scatter`, and meets Triton's latency and peak-memory floor on both GPUs

#### Scenario: CUDA graph capture and repeated replay of SplitScan

- **WHEN** a `SplitScan` kernel (including fused `masked_scatter`) is captured into a PyTorch CUDA graph (`mode="reduce-overhead"` or manual capture) and replayed `>= 10` times with changing inputs
- **THEN** workspace status words reset cleanly on every replay (zero stale lookback flags or deadlocks) and every replay matches eager PyTorch

### Requirement: Persistent cooperative bitonic sort

The backend SHALL advertise `BackendFeature.SORT` and execute Inductor's persistent `ops.sort`
`(value, index)` kernels across default (`max_rblock <= 512`, `int16` indices) and
`config.triton.decompose_sort_ops = True` (up to `16384`, `int32` indices, enabling `topk`,
`kthvalue`, `median`, and `mode`) regimes.

#### Scenario: Exact sort ordering, stability, NaN, signed zero, and non-power-of-two padding

- **WHEN** `torch.sort` (`stable=False`/`True`, `descending=False`/`True`) and `decompose_sort_ops` consumers (`topk`, `kthvalue`, `median`, `mode`) run on power-of-two and non-power-of-two lengths across floats (`f16`/`bf16`/`f32`/`f64`), integers, and `bool`
- **THEN** padded invalid lanes always sink to the end regardless of `descending`, `NaN` values sort as highest (last ascending, first descending), `stable=True` preserves original index order for equal keys (including multiple `NaN`s and `-0.0`/`+0.0`), and exact value bit patterns (including `-0.0` sign bits for all float dtypes and `NaN` payloads for `f32`/`f64`, plus `f16`/`bf16` on direct bridge calls without Inductor `get_computation_dtype` FP32 load/store upcasting; matching Inductor/Triton bit-for-bit through Inductor) are preserved

#### Scenario: Out-of-scope sort sizes and masked regions refused cleanly

- **WHEN** `ops.sort` or `ops.scan` is invoked inside `ops.masked`, or a dynamic sort exceeds the persistent upper bound (`16384`) or shared-memory budget
- **THEN** compilation refuses cleanly with `UnsupportedCubeCL` (allowing graceful fallback when enabled) rather than miscompiling or hanging

### Requirement: Dual-GPU qualification and coverage inventory

All seven `scan`-family items (`bucketize`, `BUCKETIZE`, `scan`, `SCAN`, `TUPLE_REDUCTION`,
`sort`, `SORT`) SHALL be qualified against Inductor+Triton on RTX 3080 and RTX 3090 with GIL
disabled and Triton unimported, with reproducible artifacts preserved and `coverage_inventory`
updated.

#### Scenario: Dual-GPU accuracy, latency, backward, and memory qualification

- **WHEN** the qualification harness runs representative forward and backward `bucketize`, `searchsorted`, `cumsum`, `cumprod`, `logcumsumexp`, `cummax`, `cummin`, fused `masked_scatter`, `sort`, and `topk` workloads on RTX 3080 and RTX 3090 under GIL-free CPython 3.14t
- **THEN** numerical accuracy (including gradients for differentiable scan/sort ops) matches the pinned Inductor+Triton floor, steady-state latency and `masked_scatter` peak memory meet Triton parity without unexplained regressions, and raw JSON + summary live under `cubecl_torch/testing/results/scan-sort-bucketize/`
