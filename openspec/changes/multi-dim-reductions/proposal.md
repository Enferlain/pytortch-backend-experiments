# Proposal

## Why

CubeCL currently rejects any Inductor `SchedulerNode` with more than one logical reduction dimension (`len(reductions) > 1`), blocking ubiquitous training and inference reductions such as Conv2d/GroupNorm/BatchNorm bias gradients (`sum(dim=(0, 2, 3))` in SDXL Downsample2D and ResNet blocks), multi-axis `F.group_norm` forward/backward (`N > 1` or non-square spatial shapes), multi-axis `F.layer_norm(x, (H, W))`, and full-tensor/transposed reductions (`4z8.7`). Now that `dynamic-symbolic-indexing` and `index-expr-completeness` have closed every other gap in the `index` coverage family, supporting multi-dimensional reductions completes the `index` family while unlocking native and vectorized CubeK execution across real training graphs.

## What Changes

- **Native multi-dimensional reduction admission & correctness (Phase 1):**
  - Lift `len(reductions) > 1` in `cubecl_torch/inductor/admission.py` (bounding reduction rank by `MAX_RANK` and validating `sympy.prod(reductions)` encoding), retaining flattened logical reduction coordinates (`r0_`, `reduction_extent = prod(reductions)`) in schema 3 so existing single-dimension corpus descriptors remain byte-identical.
  - Ensure `CubeCLKernel` range splitting (`_split_iteration_ranges`), `SIMDKernel` reduction lowering, and split-reduction staging handle static and dynamic multi-dimensional reductions across all admitted reduction types (`sum`, `max`, `min`, `prod`, `any`, `xor_sum`, `welford_*`, single-operand `arg*`), while preserving exact row-major logical index semantics for `arg*` reductions and continuing to refuse 2-tuple `(value, logical_index)` `arg*` reductions.
  - Remove Pass 1 `_is_multidim_reduction` ATen fallback routing from `cubecl_torch/inductor/node_fallback.py` so multi-dimensional reductions compile natively in both `strict` and `graceful` modes.
- **Multi-segment physical layout support & inner-segment-proven vectorization in CubeK `COMPOSED_REDUCE` (Phase 2):**
  - Extend `cubecl_torch/inductor/operand_layout.py`, `cubecl_torch/inductor/bridge_legality.py`, `cubecl_torch/runtime/validation.py`, `cubecl_torch/native/bridge/src/composed/semantic.rs`, and `sources/cubek/crates/cubek-reduce/src/compose/problem.rs` so `COMPOSED_REDUCE` accepts multi-segment physical reduction layouts (`reduction: {"dims": [R_0, ..., R_{k-1}], "strides": [S_0, ..., 1]}`) whose innermost reduction segment is contiguous (`strides[-1] == 1`) and non-overlapping.
  - Prove vector loads and stores against **inner-segment boundaries and actual segment/outer strides** (via CubeCL `ElemAlignment` over the real multi-dimensional physical geometry in CubeK and a sound segmented unit-stride index proof in `cubecl_torch/native/src/reduction/vector.rs`, `replay.rs`, and `composed/retention.rs`), never merely total reduction extent and pointer alignment. Recompute chunk base addresses per vector chunk when `per < lanes` on segmented indices so vector operations never cross segment boundaries.
  - Keep non-contiguous innermost reduction layouts (e.g., strided column `dim=(0, 1)`) safely on native plans (`coalesced_columns` / scalar reduction plans) rather than admitting unsound vectorization.
- **Qualification & Triton parity (Phase 3):**
  - Qualify static and dynamic multi-dim reductions across held-out shapes (including SDXL Downsample2D Conv2d bias gradients, GroupNorm forward/backward with `N > 1` and non-square spatial dims, BatchNorm2d stats, LayerNorm over `(H, W)`, full-tensor/transposed reductions, split long multi-dim reductions, multi-dim `arg*` logical index checks, and vector-boundary negative controls) against eager PyTorch and pinned Inductor+Triton (accuracy and dual-GPU timing on RTX 3080 and RTX 3090).

## Non-goals

- Implementing 2-tuple `(value, logical_index)` split `arg*` reductions, indirect indexing inside reductions (`4z8.25`), or cooperative reductions (`4x9.16`).
- Extending frozen native `vector_width > 1` reduction plans or legacy `FUSED_REDUCE` / `CUBEK_REDUCE` to multi-segment layouts (native scalar plans establish correctness; CubeK `COMPOSED_REDUCE` owns multi-segment vectorization).
- Introducing multi-axis `r0_`/`r1_` physical schedule splits in schema 3 descriptors (schema 3 remains a single flattened logical reduction domain `r0_`).

## Capabilities

### New Capabilities
- *(none — extends existing canonical reduction and symbolic-indexing capabilities)*

### Modified Capabilities
- `reduction-kernels`: lift the single-logical-reduction-dimension restriction to multi-dimensional reductions (bounded by `MAX_RANK`), preserving row-major logical index semantics for single-operand `arg*` reductions, native compilation under `fallback="graceful"`, and Triton accuracy/performance qualification across multi-dimensional shapes.
- `composed-reductions`: extend generic ecosystem composed reductions (`COMPOSED_REDUCE`) to multi-segment physical reduction layouts with contiguous innermost segments (`strides[-1] == 1`) and vectorization proven against inner-segment extents and real multi-dimensional strides.
- `symbolic-indexing`: broaden the dynamic GroupNorm scenario from single-reduction-dimension forward (`N = 1`, square spatial dims) to full dynamic GroupNorm forward and backward across `N >= 1` and non-square spatial sizes now that `4z8.7` is lifted.

## Impact

- **Python Inductor / Compiler / Runtime:** `cubecl_torch/inductor/admission.py`, `cubecl_torch/inductor/node_fallback.py`, `cubecl_torch/inductor/operand_layout.py`, `cubecl_torch/inductor/bridge_legality.py`, `cubecl_torch/runtime/validation.py` (plus verification of `codegen.py`, `legality.py`, `bridged.py`).
- **Rust Native Compiler, Bridge & CubeK:** `cubecl_torch/native/src/reduction/vector.rs`, `cubecl_torch/native/src/replay.rs`, `cubecl_torch/native/bridge/src/composed/{semantic.rs,retention.rs,launch.rs,program.rs}`, `cubecl_torch/native/bridge/src/composed_ffi.rs`, and `sources/cubek/crates/cubek-reduce/src/compose/problem.rs` (plus `sources/NOTES.md` update for the CubeK multi-axis `ComposeRoutineProblem` addition).
- **Tests & Live Docs:** new `cubecl_torch/testing/test_multi_dim_reductions.py`, updates to `cubecl_torch/testing/test_node_fallback.py`, `cubecl_torch/testing/test_dynamic_symbolic_indexing.py`, `cubecl_torch/testing/coverage_inventory.{py,md}`, `docs/architecture.md`, and `sources/NOTES.md`.
- **Backward Compatibility:** Existing schema-3 descriptors and all 336 recorded strict corpus cases remain byte-identical (0 diffs).
