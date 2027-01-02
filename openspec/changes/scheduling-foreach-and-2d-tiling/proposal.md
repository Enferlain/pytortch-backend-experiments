# Proposal

## Why

The `scheduling` coverage family (bead `4x9.15`) is one of the last remaining Inductor backend-feature gaps: `BackendFeature.FOREACH` is the only `BackendFeature` advertised by pinned PyTorch 2.14.1's `TritonScheduling` that `CubeCLScheduling` does not advertise, and `CubeCLScheduling.get_tiling_and_scores` currently flattens every pointwise kernel to 1-D.

Empirical baselines on RTX 3080 (`cuda:1`) confirm two concrete performance gaps directly caused by these missing mechanisms:
- **Horizontal fusion (`FOREACH` / combo kernels):** A 32-tensor AdamW-style `torch._foreach_*` update takes **559.1 us** across 32 separate CubeCL kernel launches vs **240.3 us** across 2 Triton combo kernels (**2.33x slower**).
- **2-D pointwise tiling:** 2-D and 3-D batched transposes take **98.3–330.4 us** under 1-D flattening vs **77.2–141.4 us** in Triton (**1.27x–2.88x slower**, worst on `bfloat16` `4096x4096` at **2.88x**).
- **`PREFER_STORE_LOOP_ORDER`:** In pinned PyTorch 2.14.1, only `halide.py` advertises this flag; `TritonScheduling` intentionally does not advertise it so loop reordering considers both reads and writes (`ir.py:5825`).

## What Changes

- **Advertise `BackendFeature.FOREACH` and implement `codegen_combo_kernel`:**
  - Enable `BackendFeature.FOREACH` in `CubeCLScheduling.get_backend_features` so `torch._foreach_*` (AdamW/SGD parameter updates, multi-tensor elementwise ops) and multi-input `torch.cat` fuse horizontally into CubeCL combo kernels automatically, even with default `combo_kernels=False`.
  - Admit `options={"combo_kernels": True}` in `cubecl_torch.inductor.backend` for opt-in horizontal fusion of arbitrary independent pointwise scheduler nodes.
  - Introduce a schema-6 combo-pointwise descriptor and native CubeCL emitter (`cubecl_torch/native/src/pointwise/combo.rs`) dispatching `K` partitioned subkernels in one GPU launch via sequential workgroup-ID (`CubePosX`) ranges (matching Inductor's `SequentialComboKernelGrid` mechanism), with up to 128 buffers and 128 scalars per combo launch while preserving the existing `MAX_BUFFERS = 16` single-kernel contract.
  - Partition `ForeachKernelSchedulerNode` subkernels by buffer/scalar budget and combo eligibility, carving out unsupported subkernels (templates, scans, sorts, reductions, unsupported effects) to standalone CubeCL kernels with zero fallbacks.
  - Enforce full per-subkernel and cross-subkernel aliasing, `read_write` injectivity/confinement, layout/extent/dtype/device validation, CUDA graph capture compatibility, and free-threaded safety (keeping warm dispatch safe and bounded).
- **Implement 2-D pointwise tiling (`get_tiling_and_scores` + 2-D tiled pointwise plans):**
  - Replace the 1-D-only `CubeCLScheduling.get_tiling_and_scores` stub for pointwise schedules with Inductor's `SIMDScheduling.get_tiling_and_scores` stride-1 tiling analysis (`{"y": Y, "x": X}`), preserving 1-D tiling for reductions and fallback cases.
  - Extend `CubeCLKernel` and pointwise semantic descriptors (schema 4/5) to carry optional 2-D tiling extents `(y_extent, x_extent)` and explicit `y`/`x` coordinates while remaining 100% backward-compatible with all existing 1-D descriptors.
  - Add a 2-D tiled pointwise physical plan (`tiled_2d_pointwise` in `cubecl_torch/native/src/pointwise/tiled2d.rs`) using `32x32` tiles (`[32, 8, 1]` workgroups), bank-conflict-free padded shared-memory staging (`32x33`) for `y`-unit-stride transposed loads, coalesced `x`-unit-stride loads/stores, and CubeCL-derived diagonal tile swizzling (`sources/cubecl/crates/cubecl-std/src/tensor/contiguous/perpendicular.rs`) to eliminate power-of-two DRAM partition camping.
  - Use deterministic zero-tuning selection when a 2-D tiled descriptor has a proven `y`-unit-stride load (transpose / fused transpose-pointwise), falling back cleanly to 1-D pointwise when tiling offers no coalescing advantage.
- **Record `PREFER_STORE_LOOP_ORDER` disposition and sync coverage inventory:**
  - Mark `PREFER_STORE_LOOP_ORDER` as `n/a` (Halide-only in pinned PyTorch 2.14.1, not advertised by `TritonScheduling`) in `cubecl_torch/testing/coverage_inventory.{py,md}`.
  - Update `FOREACH` and `2-D tiling` to `implemented` in `coverage_inventory.{py,md}` and sync the two already-closed runtime entries (`compilation during training` / `9zp` and `bounded metadata retention` / `dm4`).

## Capabilities

### New Capabilities
- `scheduling-features`: Inductor scheduling capabilities for the CubeCL backend — horizontal `FOREACH`/combo-kernel fusion (`BackendFeature.FOREACH`, `combo_kernels`), 2-D pointwise tiling (`get_tiling_and_scores` and shared-memory coalesced 2-D tiled execution), and the explicit `PREFER_STORE_LOOP_ORDER` non-applicability disposition.

### Modified Capabilities
- `inductor-backend`: Update `torch.compile backend entry point` to admit `options={"combo_kernels": True}` as a supported scheduling option while continuing to reject unsupported options and modes explicitly.

## Impact

- **Python frontend & compiler:** `cubecl_torch/inductor/{backend.py,codegen.py,admission.py,legality.py,tuning.py,kernels.py}`, `cubecl_torch/compiler/{descriptor.py,plan.py,binding.py,build.py}`, `cubecl_torch/runtime/{artifact.py,launch.py,launcher.py,fast_dispatch.py}`.
- **Native Rust & C:** `cubecl_torch/native/src/{lib.rs,plan.rs,main.rs,semantic/validate.rs,pointwise/{mod.rs,combo.rs,tiled2d.rs}}`, `cubecl_torch/native/launcher.c` (extended pointer/metadata cap for combo launches without altering existing single-kernel contracts).
- **Tests & Docs:** New focused tests for `FOREACH`/combo kernels (pointwise, mixed-size, in-place AdamW, `cat`, `options={"combo_kernels": True}`, carve-out, cross-subkernel aliasing refusal, dynamic shapes, CUDA graphs, free-threaded concurrency) and 2-D tiling (2-D/3-D transposes, fused `a + b.T`, tails/non-multiples, dynamic shapes, CUDA graphs, numerical & speed parity vs Triton on RTX 3080 & RTX 3090), plus updated `test_cuda_graph_capture.py`, `coverage_inventory.{py,md}`, `docs/architecture.md`, and `cubecl_torch/README.md`.
- **Non-goals:** 2-D reduction tiling (`config.triton.tile_reductions`), 3-D pointwise tiling (`z, y, x`), reduction subkernels inside combo kernels (carved out cleanly to standalone CubeCL reduction kernels; note `torch._foreach_norm` lowers to `aten._foreach_norm` in Inductor anyway), or native `ops.dot` / `REDUCE_TO_SINGLE_ELEMENT`.
