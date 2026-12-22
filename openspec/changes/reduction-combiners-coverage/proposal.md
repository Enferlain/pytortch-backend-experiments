# Proposal

## Why

The CubeCL Inductor backend now supports direct `int8`/`int16`/`int32`/`int64`/`uint8`/`bool` and `float64` storage buffers (`4x9.11`) on top of the upgraded CubeCL `77de845e0` / CubeK `c11c732d5` baseline, leaving reduction combiners as the primary remaining gap in the reduction coverage families: integer/boolean `sum`/`max`/`min` (`4x9.18`, needed by real workloads such as CosyVoice3 label counts and lengths), `any`/`prod`/`xor_sum` (`4x9.9`, covering `GradScaler`/`isfinite`, `torch.all`, and product/bitwise reductions), and `argmax`/`argmin`/`argmax_value`/`argmin_value`/`argmax_with_value`/`argmin_with_value` (`4x9.8`, covering `torch.argmax`/`argmin` and single-pass `torch.max(dim)`/`min(dim)`). Upstream `cubecl-tile` (`Monoid`, `Carrier`, `Indexed`) and `cubek-microkernel::reduce` (`ReduceOperation`, `ReduceCarrier`) already implement most of these combiners and carriers, so extending them alongside our existing `ComposeProgram` and native descriptor compiler closes all three beads cohesively without migrating to `cubek-compose`.

## What Changes

- **Ecosystem algebra & CubeCL/CubeK primitives (`sources/cubecl`, `sources/cubek`)**:
  - Promote sub-word integers (`i8`/`i16`/`u8`) across `cubecl-cpp` plane shuffle and broadcast ops (`ShuffleOp`, `ShuffleXorOp`, `ShuffleUpOp`, `ShuffleDownOp`, `BroadcastOp`) so narrow-integer plane collectives compile cleanly on CUDA and HIP.
  - Add `Monoid::BitXor` to `cubecl::tile::Monoid` / `Carrier` (aligned with `cubek_std::algebra::Algebra::Monoid`) and `ReduceOperation::BitXor` to `cubek-microkernel::reduce` / `cubek-reduce`.
  - Fix `cubecl::tile::Indexed::across_plane` to use descending butterfly XOR with `Indexed::combine` and leader `plane_broadcast` so ties between `-0.0` and `+0.0` (and NaNs) preserve the winning lowest index's exact value bits (`(-0.0, 0)`), matching PyTorch eager CUDA and `triton_helpers`.
  - Extend `cubek-microkernel::compose` (`ReduceItemKind`, `ComposeProgram`, `ownership.rs`) and `cubek-reduce::compose` (`candidate.rs`, `kernels.rs`, `select.rs`) to support integer `Acc: Numeric` accumulators (`i8`/`i16`/`i32`/`i64`/`u8`, plus `u32` backing for `bool`), `ReduceItemKind::Scalar(Prod | Any | All | BitXor)`, and coupled heterogeneous `ReduceItemKind::ArgMax` / `ReduceItemKind::ArgMin` built directly on `cubecl::tile::Indexed<Acc, N>` with a dedicated `reduced_indices: &Sequence<u32>` channel and conditional `Shared<[u32]>` slab.
- **Integer, boolean, product, and bitwise reductions (`4x9.18` & `4x9.9`)**:
  - Generalize the native descriptor compiler (`Combiner`, `AccFloat` -> `AccType`, typed shared-memory pools) and `ComposedBody` bridge to admit `sum`/`max`/`min` over `int8`/`int16`/`int32`/`int64`/`uint8`/`bool`, `any` over `bool` (which also unlocks `torch.all` and `bool` `amax`/`amin`), `prod` over `float32`/`float64`/`float16`/`bfloat16`/`int8`/`int16`/`int32`/`int64`/`uint8`/`bool`, and `xor_sum` over `int8`/`int16`/`int32`/`int64`/`uint8`/`bool`.
  - Match exact PyTorch/Inductor contracts: wrapping modulo `2^width` for integer `sum`/`prod`; `logical_or` for `bool` `any`/`sum`/`max` and `logical_and` for `bool` `prod`/`min`; signed vs unsigned integer extrema; `float16`/`bfloat16` `prod` upcast to `float32` accumulation with `emulate_precision_casts` rounding; split, fused, static, and dynamic plans.
- **Argmax / argmin reductions (`4x9.8`)**:
  - Generalize native `Combiner` to support heterogeneous component types (`[val_acc, int64]`) and extend schema-3 validation, `ComposedBody`, `admission.py`, and `codegen.py` to admit all six Inductor `ReductionType`s: `argmax`, `argmin`, `argmax_value`, `argmin_value`, `argmax_with_value`, and `argmin_with_value` across `float32`/`float64`/`float16`/`bfloat16`/`int8`/`int16`/`int32`/`int64`/`uint8` (with `bool` pre-cast by Inductor to `int32` for `argmax`/`argmin`).
  - Add `arg_component` (`getitem(..., 0|1)`) typing and `(src_dtype, reduction_type, value)` reduction deduplication in `codegen.py`, plus a scoped `lowering.reduce_max`/`reduce_min` hook in `backend.py` (mirroring `_install_two_step_variance`) so `torch.max(x, dim=d)` and `torch.min(x, dim=d)` emit single-pass `argmax_with_value`/`argmin_with_value` (or `argmax_value`/`argmin_value` when only values are used) on CubeCL just as on Triton.
- **Non-goals (explicitly out of scope)**:
  - No migration to upstream `cubek-compose` (our `cubek-reduce::compose` stays the active composition layer).
  - No `fmax` / `fmaximum` / `online_softmax_reduce` (`4x9.10`), no multi-dimension reductions or 2-tuple `(value, logical_index)` non-contiguous multi-dim argmax (`4z8.7`), no FP8 reductions (`uaj`), no lifting of the `<= 1_048_576` unsplit single-kernel reduction extent guard for `argmax`/`argmin` (tracked separately if needed), and no compilation-server (`zah.11`) or per-stream locking (`zah.3`) redesign.

## Capabilities

### New Capabilities

None. All new behaviors extend the existing reduction and composed-reduction capability contracts.

### Modified Capabilities

- `reduction-kernels`: Expand admitted reduction types and dtypes to cover integer/boolean `sum`/`max`/`min`, `any`, `prod`, `xor_sum`, and the six `arg*` reduction types (`argmax`, `argmin`, `argmax_value`, `argmin_value`, `argmax_with_value`, `argmin_with_value`), define their exact numerical/tie-breaking/overflow/plan-eligibility contracts, preserve zero-diff invariance on the 336-case manifest, and enforce the dual-GPU Inductor+Triton performance and accuracy floor.
- `composed-reductions`: Extend `COMPOSED_REDUCE` to cover uniform integer/boolean accumulators, `prod`/`any`/`xor_sum`, and coupled value+index `arg*` reductions (`Indexed<Acc, N>` with lossless `u32` index channel) while preserving existing refusal boundaries (mixed-value-accumulator kernels, masked/indirect/multi-dim/FP8 reductions) and runtime-bridge contracts.

## Impact

- **CubeCL & CubeK (`sources/`)**: `cubecl-cpp` (`shared/plane.rs`), `cubecl-tile` (`algebra/{monoid,carrier,indexed}.rs`), `cubek-microkernel` (`reduce/{operation.rs,accumulator/*.rs}`, `compose/{traits.rs,ownership.rs}`), `cubek-reduce` (`kernels/*`, `compose/{candidate.rs,kernels.rs,select.rs}`, `tests/compose.rs`), `sources/NOTES.md`, and fork pushes (`Enferlain/cubecl`, `Enferlain/cubek`).
- **Native compiler & bridge (`cubecl_torch/native/`)**: `src/reduction/{combiner.rs,analysis.rs,emit.rs}`, `src/plan.rs`, `bridge/src/composed.rs`.
- **Python Inductor frontend (`cubecl_torch/inductor/`)**: `admission.py`, `codegen.py`, `backend.py`, `legality.py`, `tuning.py`.
- **Tests, inventory & qualification (`cubecl_torch/testing/`)**: Rust unit/GPU tests, pytest correctness/edge-case/split/dynamic suites, dual-GPU (`RTX 3080` + `RTX 3090`) timing and numerical qualification reports against eager CUDA and Inductor+Triton, `coverage_inventory.py` / `coverage_inventory.md`, and the 336-case structural manifest check.
