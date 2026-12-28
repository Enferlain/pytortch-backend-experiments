# Proposal

## Why

Inductor's `reduce-softmax` coverage family (`4x9.10`: `online_softmax_reduce`, `fmax`, `fmaximum`) is the last unimplemented reduction family in the backend contract ([`coverage_inventory.md`](../../../cubecl_torch/testing/coverage_inventory.md)). Because Inductor's `post_grad` `prepare_softmax_extra_check` currently restricts `prepare_softmax_online` to `cuda_backend == "triton"`, `cubecl_torch` lowers `softmax` and `log_softmax` as separate `amax` and `sum(exp(x - max))` reductions — forcing 3 DRAM read passes on streaming rows (`max`, `sum`, epilogue) instead of 2 and 5 kernels on split rows instead of 3, causing measurable slowdowns on long `float32`/`bfloat16`/`float64` softmax rows (`2048×8192` f32: 78 MB / 213 µs vs Triton 67 MB / 203 µs; `f64_softmax`: `1.11×–1.16×` Triton).

## What Changes

- **Enable Inductor online softmax lowering for CubeCL backends:** Extend the pinned Inductor overlay (`fx_passes/post_grad.py::prepare_softmax_extra_check`) so `config.online_softmax` rewrites `amax + sub + exp + sum` patterns to `inductor_prims.prepare_softmax_online` under CubeCL CUDA backends (matching Triton while honoring `config.online_softmax = False`).
- **Add `fmaximum` op and `fmax` reduction across all layers:**
  - Admit pointwise `ops.fmaximum` (`float32`/`float64`/`float16`/`bfloat16`, lowering to CubeCL `FMaxOp` — IEEE `maxNum` / CUDA `fmaxf`/`fmax`, non-NaN-propagating, matching Triton's `tl.maximum(a, b)`).
  - Add `Monoid::FMax` to `sources/cubecl` (`cubecl-tile`), `ReduceOperation::FMax` to `sources/cubek` (`cubek-reduce`, `cubek-microkernel`, `cubek-compose`), and `CombinerKind::FMax` to `cubecl_torch/native` (descriptor compiler + runtime bridge), exposing `fmax` across `COMPOSED_REDUCE`, `FUSED_REDUCE`, and native cooperative plans.
- **Add coupled `online_softmax_reduce` `(max, sum)` carrier in CubeCL/CubeK and `cubecl_torch`:**
  - Add a coupled `OnlineSoftmaxPair<E, N>` (`(max, sum)`) reduction carrier to `sources/cubecl` (`cubecl-tile/src/algebra/online_softmax.rs`) supporting 1-input accumulation, 2-input partial combine with exact `(-inf, 0)` empty-partial identity and NaN propagation, and single-`exp`-per-lane/unit two-phase `reduce_lanes` and `across` reductions (matching `triton_helpers.online_softmax_reduce`).
  - Add `ReduceItemKind::OnlineSoftmaxReduce` (1-input, 2-state, 2-result) and `ReduceItemKind::OnlineSoftmaxCombine` (2-input, 2-state, 2-result) to `sources/cubek` (`cubek-microkernel::compose` and `cubek-reduce::compose`), integrating into existing `ComposeCandidate`, `estimate_prepared`, `select_by_rule`, and prepared launches across all 4 ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`) in both `HeldRow` and `Streaming` modes.
  - Add `CombinerKind::OnlineSoftmaxReduce` (1-operand) and `CombinerKind::OnlineSoftmaxCombine` (2-operand) to `cubecl_torch/native` for masked split Stage-0, strided column reductions, indirect reductions, and mixed-accumulator fallbacks.
  - Lower persistent single-operand `online_softmax_reduce` in `cubecl_torch/inductor/codegen.py` through Inductor's two-pass register fallback (`fmax` + `sum`, matching `triton.py` and `welford_two_pass`), while routing non-persistent/streaming 1-operand and all 2-operand split `online_softmax_reduce` kernels to the coupled `(max, sum)` carrier.
- **Qualification & inventory closure:** Qualify accuracy (including `NaN`, `+inf`, all `-inf`, mixed causal `-inf`, signed zeros, `float32`/`float64`/`float16`/`bfloat16`, static/dynamic/split/column/`log_softmax`) and dual-GPU RTX 3080/3090 CUPTI timing against Inductor+Triton, keep the 336-case Stage 5 manifest unchanged (`0` diffs), sync `Enferlain/{cubecl,cubek}` forks, and close `reduce-softmax` (`4x9.10`) in `coverage_inventory.{py,md}`.

## Capabilities

### New Capabilities
- `online-softmax-reductions`: End-to-end contract for Inductor's online softmax lowering (`prepare_softmax_online`, `online_softmax_reduce`, `fmax`, `fmaximum`), covering persistent two-pass vs single-pass coupled `(max, sum)` streaming and split execution, numerical/special-value semantics, and Triton accuracy/performance parity.

### Modified Capabilities
- `reduction-kernels`: Admit `fmax` and `online_softmax_reduce` (1-operand and 2-operand split forms), enforce empty-reduction refusal and malformed descriptor rejection, and cover unfused, fused, and split plans.
- `composed-reductions`: Add `fmax` (`ReduceOperation::FMax`) and coupled `online_softmax_reduce` (`OnlineSoftmaxReduce` / `OnlineSoftmaxCombine`) items to CubeK's generic composed-reduction infrastructure and remove them from unsupported reduction refusals.
- `fused-reductions`: Add `fmax` to `FUSED_REDUCTION_TYPES` via `ReduceOperation::FMax`.
- `float-extrema`: Add pointwise `ops.fmaximum` (non-NaN-propagating float max via `FMaxOp`) alongside existing NaN-propagating `maximum`/`minimum`.

## Impact

- **`sources/cubecl`:** `cubecl-tile` (`Monoid::FMax`, `Carrier`, `OnlineSoftmaxPair<E, N>`, algebra unit & GPU tests).
- **`sources/cubek`:** `cubek-reduce`, `cubek-microkernel`, `cubek-compose` (`ReduceOperation::FMax`, `ReduceItemKind::{OnlineSoftmaxReduce, OnlineSoftmaxCombine}`, register/shared-memory accounting, ownership loops, prepared launches, compose tests).
- **`cubecl_torch/native`:** `semantic/{validate,emit}.rs`, `reduction/{combiner,analysis,emit}.rs`, `plan.rs`, `bridge/src/{fused,fusion,composed/{dag,program,plan}}.rs`.
- **`cubecl_torch` Python:** `inductor/{overlay,admission,codegen,ops_codegen,reduction_predicates,bridge_legality,legality,reduction_policy,compare,node_fallback}.py`, `compiler/{binding,descriptor}.py`, `testing/coverage_inventory.{py,md}`, and new/updated contract & dual-GPU qualification tests.
- **Compatibility:** Existing non-softmax kernels and the 336-case Stage 5 structural manifest are unaffected (`0` diffs); `config.online_softmax = False` cleanly preserves the explicit `amax` + `sum` lowering path.
