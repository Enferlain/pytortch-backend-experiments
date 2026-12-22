# Design

## Context

See `proposal.md` for motivation and scope (`4x9.18`, `4x9.9`, `4x9.8`). This design is grounded in direct inspection of the upgraded CubeCL `77de845e0` / CubeK `c11c732d5` baseline, our live `cubecl_torch` reduction stack, and the pinned PyTorch 2.14.1 Inductor lowerings.

### Observed Upstream & Local Inventory

```
+-----------------------------------------------------------------------------+
|  Layer                         | Already Exists           | Gap to Fill     |
+--------------------------------+--------------------------+-----------------+
| cubecl-cpp                     | ISum/IProd/SMin/SMax/    | promotes_int!   |
| (shared/plane.rs, cuda/plane)  | UMin/UMax/Any/All/Shfl   | on Shuffle*/    |
|                                |                          | Broadcast ops   |
+--------------------------------+--------------------------+-----------------+
| cubecl-tile                    | Monoid::{Sum,Prod,Max,   | Monoid::BitXor; |
| (algebra/{monoid,carrier,      |   Min} generic over      | fix Indexed::   |
|  indexed,welford}.rs)          |   Numeric; Indexed<E,N>  | across_plane    |
|                                |   with NaN+tie rules     | -0.0/+0.0 bits  |
+--------------------------------+--------------------------+-----------------+
| cubek-std::algebra             | Algebra::{Monoid,And,Or, | Align BitXor via|
| (algebra.rs)                   |   ArgMax,ArgMin,...}     | Monoid::BitXor  |
+--------------------------------+--------------------------+-----------------+
| cubek-microkernel::reduce      | ReduceOperation::{Sum,   | ReduceOperation |
| (operation.rs, accumulator/*)  |   Prod,Max,Min,Any,All,  |   ::BitXor      |
|                                |   ArgMax,ArgMin,...}     |                 |
+--------------------------------+--------------------------+-----------------+
| cubek-microkernel::compose &   | ComposeProgram<Acc:Num>, | Integer Acc;    |
| cubek-reduce::compose          | ReduceItemKind::{Scalar, | ArgMax/ArgMin   |
| (traits, ownership, candidate, |   WelfordReduce/Combine} | via Indexed +   |
|  kernels, select)              | 4 topologies x 2 modes   | reduced_indices |
+--------------------------------+--------------------------+-----------------+
| cubecl_torch/native            | Combiner(AccFloat F32|   | AccType (all    |
| (combiner, analysis, emit,     |   F64), shared_f32/f64,  | ints+bool);     |
|  plan, bridge/composed.rs)     | homogeneous components   | hetero [Val,i64]|
+--------------------------------+--------------------------+-----------------+
| cubecl_torch/inductor          | sum/max/min/welford over | All 14 types,   |
| (admission, codegen, backend,  |   floats only;           | arg_component,  |
|  legality, tuning)             | _install_two_step_var    | max/min(dim)    |
+--------------------------------+--------------------------+-----------------+
```

### Observed PyTorch 2.14.1 Inductor Contracts

Captured directly from `torch._inductor.{ir,lowering,codegen.triton,runtime.triton_helpers}` and live FX `SchedulerNode` graphs:

1. **Integer & bool `sum`, `max`, `min` (`4x9.18`)**:
   - `x.sum(dim)` with `dtype=None` on `int8`/`int16`/`int32`/`int64`/`uint8`/`bool`: Inductor inserts `to_dtype(..., int64)` before `ops.reduction(int64, int64, "sum", ...)`. Explicit `dtype=T` emits `ops.reduction(T, T, "sum", ...)` with wrapping modulo `2^width`.
   - `x.sum(dim, dtype=torch.bool)` emits `ops.reduction(bool, bool, "sum", ...)`; PyTorch/Inductor semantics on `bool` addition is `logical_or` (`True + True == True`, never wrapping mod 256).
   - `x.amax(dim)`/`x.amin(dim)` on integers emit `ops.reduction(T, T, "max"|"min", ...)` at own width and signedness (`SMax`/`SMin` for `int8`/`int16`/`int32`/`int64`; `UMax`/`UMin` for `uint8`).
   - `b.amax(dim)` lowers to `ops.reduction(bool, bool, "any", b)`; `b.amin(dim)` lowers to `~any(~b)`; `b.max(dim)`/`b.min(dim)` emit `ops.reduction(bool, bool, "max"|"min", b)` (`logical_or`/`logical_and`) alongside `ops.reduction(int64, int32, "argmax"|"argmin", to_dtype(b, int32))`.
2. **`any`, `prod`, `xor_sum` (`4x9.9`)**:
   - `x.any(dim)` (all input dtypes) casts to `bool` and emits `ops.reduction(bool, bool, "any", ...)`. `x.all(dim)` lowers to `~any(~x)` — unlocked automatically by `any`.
   - `x.prod(dim)` on `f16`/`bf16` emits `ops.reduction(f16/bf16, f16/bf16, "prod", ...)` and accumulates in `f32` (matching Triton's `should_upcast` and `sum`); `f32` -> `f32`, `f64` -> `f64`; default integer/bool `prod` promotes to `int64`; explicit integer `dtype=T` wraps modulo `2^width`; `dtype=bool` is `logical_and` (`True` identity).
   - `prims.xor_sum` emits `ops.reduction(T, T, "xor_sum", ...)` for integer and `bool` dtypes (no eager PyTorch op exists: Inductor+Triton and exact bitwise XOR are the reference oracles).
   - All of `sum`, `max`, `min`, `any`, `prod`, `xor_sum` split via `ir.Reduction.create_multilayer` into two same-type reduction stages (with `f32` intermediate for 16-bit floats).
3. **`argmax`, `argmin`, `argmax_value`, `argmin_value`, `argmax_with_value`, `argmin_with_value` (`4x9.8`)**:
   - `aten.argmax`/`aten.argmin` pre-cast `bool` inputs to `int32` and emit `ops.reduction(int64, src_dtype, "argmax"|"argmin", val)`.
   - `aten.max(x, dim)`/`aten.min(x, dim)` on non-`bool` emit single-pass `argmax_with_value`/`argmin_with_value` (when both `.values` and `.indices` are used) or `argmax_value`/`argmin_value` (when only `.values` is used) when `lowering.is_triton(x)` is `True`; otherwise they emit two separate reductions (`max` + `argmax`).
   - For `argmax_with_value`/`argmin_with_value`, Inductor emits two `SchedulerNode`s that fuse: `op0` calls `ops.reduction(src_dtype, src_dtype, "argmax_with_value", val)` -> `getitem(0)`, while `op1` calls `ops.reduction(int64, src_dtype, "argmax_with_value", val)` -> `getitem(1)`. Deduplication MUST key on `(src_dtype, reduction_type, value)` (ignoring `dtype`, matching `TritonKernel.reduction`).
   - `ir.Reduction.num_splits` disables split reductions for all six `arg*` types (`split = 1`).
   - Tie-breaking on eager CUDA and `triton_helpers.{maximum,minimum}_with_index`: NaN beats every non-NaN; NaN vs NaN ties; `-0.0 == +0.0` ties; ties keep the **lowest index** AND the **winning index's exact value bits** (`max([-0.0, +0.0]) == (-0.0, 0)`, `max([+0.0, -0.0]) == (+0.0, 0)`).
   - Inductor passes a 2-tuple `(value, logical_index: int64)` ONLY when `len(reduced_sizes) > 1` (multi-dim non-contiguous reductions, already refused by `admission.py` under `4z8.7`).

## Goals / Non-Goals

**Goals:**
- Reuse `cubecl-tile` (`Monoid`, `Carrier`, `Indexed`) and `cubek-microkernel::reduce` (`ReduceOperation`) directly, fixing upstream gaps in `sources/` rather than routing around them in `cubecl_torch`.
- Share one clean algebraic and execution spine across both `COMPOSED_REDUCE` (contiguous rows, zero-tuning CubeK selection) and the native cooperative reduction compiler (strided columns, masked splits, mixed-accumulator multi-reduction kernels, baseline/fallback plans).
- Preserve 100% bit-identical IR, CUDA, and PTX across all 336 cases in the existing structural manifest.
- Meet the Inductor+Triton accuracy and dual-GPU speed floor (`RTX 3080` primary, `RTX 3090` confirmation).

**Non-Goals:**
- Migrating `cubek-reduce::compose` to upstream `cubek-compose` (audited during the `c11c732d5` upgrade: `cubek-compose` is currently a closed-vocabulary DAG router with only RMSNorm/SwiGLU/UnitZero/standalone Reduce arms and cannot express arbitrary Inductor SSA replay, multi-barrier, parallel items, coupled Welford, or compiled `PreparedKernel` caching).
- Extending `CUBEK_REDUCE` or `FUSED_REDUCE` beyond float `sum` unless dual-GPU timing uncovers an actual strided-column speed gap vs Triton that native `coalesced_columns` cannot close.
- Supporting `fmax`/`fmaximum`/`online_softmax_reduce` (`4x9.10`), multi-dim reductions (`4z8.7`), FP8 reductions (`uaj`), unsplit `arg*` extents `> 1_048_576`, or compilation-server/locking redesign (`zah.11`, `zah.3`).

## Decisions

### Decision 1: Extend `cubecl::tile::Monoid` with `Monoid::BitXor` (aligned with `cubek_std::algebra::Algebra`)

- **Choice:** Add `Monoid::BitXor` to `cubecl-tile` (identity `0`, combine via `BitwiseXorOp` intrinsic on non-float `Numeric`, plane/group collective via descending butterfly XOR) and `ReduceOperation::BitXor` to `cubek-microkernel::reduce` (`Monoid::BitXor`, `ReadMap::AsRead`, `ReduceCarrier::Values`).
- **Rationale:** `cubek_std::algebra::Algebra` wraps `cubecl::tile::Monoid` via `Algebra::Monoid(Monoid)`. Implementing `BitXor` via `comptime!(assert!(!elem.is_float()))` + `intrinsic!(BitwiseXorOp)` (the same pattern `carrier.rs` already uses for `max_keeping_nan`/`FMaxNanOp`) requires zero new trait bounds on `Numeric`/`Carrier`, automatically composes with `Monoid::reduce`, `Carrier::across`, `ValuesReduceCarrierFamily`, and `ReduceItemKind::Scalar`, and stays compatible with `cubek_std::algebra::Algebra` without depending on `cubek-compose`.
- **Alternative rejected:** Handling `xor_sum` only in `cubecl_torch/native` without CubeK support — rejected because contiguous `xor_sum` rows would lose `COMPOSED_REDUCE` vectorization and zero-tuning selection, violating "CubeK first / fix the system".

### Decision 2: Fix `cubecl::tile::Indexed::across_plane` and promote small-int plane shuffles in `cubecl-cpp`

- **Choice:**
  1. Replace `Indexed::across_plane`'s split `Vector::across(Max/Min)` + `plane_min(holder)` with descending butterfly XOR using `Indexed::combine` followed by leader `plane_broadcast` (mirroring `Welford::across_plane` and `Indexed::across_group`).
  2. Add `promotes_int!` (`IntPromotedOp`) to `ShuffleOp`, `ShuffleXorOp`, `ShuffleUpOp`, `ShuffleDownOp`, and `BroadcastOp` in `cubecl-cpp/src/shared/plane.rs` (converting `i8`/`i16` through `i32` and `u8`/`u16` through `u32` around `__shfl_*` calls).
- **Rationale:** `Indexed::across_plane` currently uses `FMaxNanOp(-0.0, +0.0) = +0.0` for the value while picking index `0`, returning `(+0.0, 0)` instead of PyTorch eager / Triton's `(-0.0, 0)`. Descending butterfly XOR with `Indexed::combine` preserves exact winning value bits (signed zero and NaN payload) in 5 warp shuffles with zero extra shared memory. Promoting sub-word integers around `__shfl_*` ensures `int8`/`int16`/`uint8` work identically on CUDA and HIP without overload/width compilation errors.
- **Alternative rejected:** Promoting `int8`/`int16`/`uint8` accumulators to `int32` in Python `codegen.py` — rejected for `sum`/`prod` because narrow-width wrapping (`int8` mod 256) and descriptor `accumulator_dtype` fidelity are cleaner and faster when the backend handles narrow integer accumulators natively.

### Decision 3: Reuse `cubecl::tile::Indexed<Acc, N>` in `ComposeProgram` via a dedicated `reduced_indices: &Sequence<u32>` channel

- **Choice:**
  - Add `ReduceItemKind::ArgMax` and `ReduceItemKind::ArgMin` (`input_arity = 1`, `accumulator_state_arity = 2` [`value: Acc` + `index: u32`], `result_arity = 1` value + `index_arity = 1` `u32` index).
  - Extend `ComposeProgram::eval_outer` with `reduced_indices: &Sequence<u32>` (empty when `!barrier_spec.has_indexed()`, so existing scalar/Welford kernels emit zero extra IR).
  - Inside `cubek-microkernel::compose::ownership.rs`, carry `Sequence<Indexed<Acc, N>>` beside `Sequence<Vector<Acc, N>>` and `Sequence<Welford<Acc, N>>` in the coupled-barrier path, computing per-lane indices `line * N + lane` (with `u32::MAX` past `reduced_extent`) inside the microkernel, and allocating a `Shared<[u32]>` slab ONLY when `barrier_spec.has_indexed()`.
  - In `ComposedBody` (`composed.rs`), map all six Inductor `arg*` types to `ArgMax`/`ArgMin`, reading `reduced_indices[idx_slot]` (cast `u32 -> i64`) for `argmax`/`argmin`, `reduced_results[res_off]` for `argmax_value`/`argmin_value`, and both for `argmax_with_value`/`argmin_with_value`.
  - Add explicit check `reduced_extent < u32::MAX as usize` in `prepare_setting` when `spec.has_indexed()` (always satisfied for `<= 1_048_576`).
- **Rationale:** Packing a `u32` index into `Sequence<Acc>` is impossible for `i8`/`i16`/`u8` (too narrow) and lossy for `f32` (`> 2^24`). A dedicated `Sequence<u32>` channel is type-safe, lossless for every `Acc: Numeric`, zero-cost when unused, allows `sum(f32)` + `argmax(f32)` to share a single `COMPOSED_REDUCE` barrier, and reuses `cubecl::tile::Indexed` directly without duplicating tie-breaking logic.
- **Alternative rejected:** Emitting a separate `IndexedComposeProgram` trait and parallel kernel set — rejected because it would duplicate all 8 kernel entry points and candidate selection machinery (`ComposeCandidate`, `select.rs`).

### Decision 4: Boolean accumulator representation in `COMPOSED_REDUCE` vs native compiler

- **Choice:**
  - In the schema-3 descriptor and native compiler (`AccType::Bool`), `bool` reductions keep `accumulator_dtype: "bool"` (`any`, `bool sum`, `bool max` use `BitwiseOrOp` + `plane::AnyOp`; `bool prod`, `bool min` use `BitwiseAndOp` + `plane::AllOp`; `bool xor_sum` uses `BitwiseXorOp` + butterfly XOR).
  - In `ComposedBody` (`composed.rs`), because `bool` does not implement CubeCL's `Numeric` trait, `bool` accumulators map cleanly to `ElemType::UInt(UIntKind::U32)` at the CubeK kernel boundary (`bool -> u32` `0/1` on input, `u32 != 0 -> bool` on output), mapping `any`/`bool sum`/`bool max` -> `ReduceOperation::Any` (`ReadMap::NonZero` + `Monoid::Max`), `bool prod`/`bool min` -> `ReduceOperation::All` (`ReadMap::NonZero` + `Monoid::Min`), and `bool xor_sum` -> `ReduceOperation::BitXor`.
- **Rationale:** Keeps the descriptor semantics faithful to PyTorch (`bool`), avoids mutating CubeCL's core `Numeric` trait hierarchy for `bool`, uses native 32-bit registers/shuffles/shared memory in CubeK, and guarantees `bool sum` (`logical_or`) never wraps modulo 256.

### Decision 5: Native descriptor compiler generalization (`AccType`, heterogeneous components, manifest invariance)

- **Choice:**
  - Replace `AccFloat` (`F32 | F64`) in `cubecl_torch/native/src/reduction/combiner.rs` with `AccType` (`F32 | F64 | I8 | I16 | I32 | I64 | U8 | Bool`) and give `Combiner` a `component_types(&self) -> Vec<AccType>` method (`[val]` for scalar, `[f, f, f]` for Welford, `[val, I64]` for all 6 `arg*` combiners).
  - Pass the current `i64` reduction coordinate into `Combiner::lift`/`accumulate` (unused by non-arg combiners, keeping existing IR identical) so native `arg*` carries full 64-bit indices (`i64::MAX` sentinel) across all native plans (strided columns, masked splits, mixed-accumulator multi-reduction kernels, dynamic shapes).
  - In `emit.rs`, keep `shared_f32` and `shared_f64` allocated first in exact existing order and allocate additional typed shared-memory pools (`shared_i64`, `shared_i32`, `shared_i16`, `shared_i8`, `shared_u8`, `shared_bool`) strictly on demand only when a reduction in the kernel needs them.
- **Rationale:** Guarantees 0 IR/CUDA/PTX diffs across all 336 corpus manifest cases while giving complete native coverage for strided column reductions, masked split stages, and mixed-accumulator multi-reduction kernels that `COMPOSED_REDUCE` declines.

### Decision 6: Scoped `reduce_max`/`reduce_min` lowering hook in `backend.py` and CSE deduplication in `codegen.py`

- **Choice:**
  - Add a scoped hook beside `_install_two_step_variance()` in `cubecl_torch/inductor/backend.py` so `lowering.reduce_max` and `lowering.reduce_min` treat CubeCL as Triton-capable (`is_triton_or_cubecl`) when `x.get_dtype() != torch.bool`, emitting single-pass `argmax_with_value`/`argmin_with_value` (or `argmax_value`/`argmin_value`).
  - In `codegen.py`, cache/deduplicate `argmax_with_value`/`argmin_with_value` reductions by `(src_dtype, reduction_type, value)` (ignoring `dtype`, matching `TritonKernel.reduction`), returning `(val_component, idx_component)` with heterogeneous component dtypes `(src_dtype, int64)` (upcast `f16`/`bf16` value component to `f32` compute like `max`/`min`, rounding at store or under `emulate_precision_casts`).
- **Rationale:** Without this hook, `torch.max(x, dim=d)` emits two separate reductions (`max` + `argmax`), doing twice the comparison/shuffle work of Triton. With the hook + deduplication, CubeCL matches Triton's single-pass kernel structure and directly exercises `argmax_with_value`, `argmin_with_value`, `argmax_value`, and `argmin_value` end to end.

### Decision 7: CubeK selection (`select.rs`) for `int64` vs `float64` and `Indexed`

- **Choice:** Keep the `4wn` `f64` warp-width throttling in `cubek-reduce/src/compose/select.rs` gated specifically on `problem.accumulator == ElemType::Float(FloatKind::F64)` (NOT all 8-byte accumulators), while accounting for `acc_regs_per_lane = accumulator.size().div_ceil(4).max(1)` (`2` for both `f64` and `i64`) and `Indexed` state/slab sizes in `HeldRow`/`Streaming` register & shared-memory budgets.
- **Rationale:** On `sm_86`, `f64` ALU is 1/64 rate whereas `i64` add/min/max/xor run on full-rate INT32 pipes (`2` ops per 64-bit word). Throttling `i64` to 1 warp/row like `f64` would underutilize long `int64` rows, while proper 2-register accounting still prevents register spills in `HeldRow`.

## Risks / Trade-offs

- **[Risk] Sub-word integer (`i8`/`i16`/`u8`) CUDA C++ / NVRTC codegen edge cases in `Shared<[E]>`, `min_value`/`max_value`, or `__shfl_xor_sync`** → Mitigation: Verify every integer width (`i8`, `i16`, `i32`, `i64`, `u8`) directly through NVRTC in Checkpoint 1 Rust GPU tests (`cubecl-tile` and `cubek-reduce --test compose`) before wiring Python admission.
- **[Risk] `f32`/`f64`/`f16`/`bf16` `prod` floating-point accuracy drift or overflow/underflow discrepancy vs Triton** → Mitigation: Use CubeK's balanced pairwise `Monoid::Prod` trees, upcast `f16`/`bf16` to `f32`, and run paired Triton band tests + IEEE special-value tests (`0*inf`, `NaN`, `-0.0`, overflow/underflow) on both GPUs in Checkpoint 2.
- **[Risk] Strided column (`dim=0`) performance gap vs Triton on integer or `arg*` reductions (where `COMPOSED_REDUCE` declines and native `coalesced_columns` runs)** → Mitigation: Benchmark strided column cases alongside contiguous row cases on RTX 3080/3090 in Checkpoints 2 and 3; if a real gap appears, fix it inside the checkpoint (e.g. tuning native `coalesced_columns` or extending `FUSED_REDUCE`/`CUBEK_REDUCE` where CubeK already has strided routines).
- **[Risk] Accidental manifest drift on existing 336 float sum cases** → Mitigation: Keep `shared_f32`/`shared_f64` allocation order and `ComposeProgram` IR unchanged for non-indexed float barriers; run `manifest_check check --jobs 6` at every checkpoint and require 0 diffs.
- **[Risk] Scoped `is_triton` patch in `backend.py` leaking into unrelated Inductor lowerings** → Mitigation: Wrap only `lowering.reduce_max` and `lowering.reduce_min` with a thread-local guard (`_in_cubecl_compile` / scoped contextvar, identical to `_install_two_step_variance`), restoring the original `is_triton` in `finally:`.
- **[Risk] Unsplit `argmax`/`argmin` on 1D tensors `> 1_048_576` elements** → Mitigation: Keep the existing `admission.py` `<= 1_048_576` guard explicit and documented in `coverage_inventory.md` (matching `welford_reduce`), and file a dedicated follow-up bead if `> 1_048_576` unsplit `arg*` (via CubeK `HypercubeLastArrival`) is needed later.

## Migration Plan

Implementation proceeds in four sequential, self-contained checkpoints (each ending with full Rust + Python quality gates, `manifest_check`, fresh `Gemini Hydrogen (Medium)` code review, and a clean commit):

1. **Checkpoint 1 — Ecosystem Algebra & CubeCL/CubeK Primitives (`sources/cubecl`, `sources/cubek`)**: `cubecl-cpp` small-int shuffle promotion, `cubecl-tile` `Monoid::BitXor` + `Indexed::across_plane` `-0.0` fix, `cubek-microkernel`/`cubek-reduce` `ReduceOperation::BitXor`, integer `Acc` + `ReduceItemKind::{ArgMax, ArgMin}` in `cubek-reduce::compose`, verified by Rust GPU tests.
2. **Checkpoint 2 — `4x9.18` (Integer & Bool `sum`/`max`/`min`) + `4x9.9` (`any`/`prod`/`xor_sum`) End-to-End**: Native `AccType` + combiners, `ComposedBody` integer/bool/`prod`/`xor_sum` wiring, Python `admission`/`codegen`/`legality`/`tuning`, correctness + split + dynamic + dual-GPU timing qualification vs eager/Triton.
3. **Checkpoint 3 — `4x9.8` (`argmax`/`argmin` family) End-to-End**: Native heterogeneous `[val, i64]` `Combiner` + `emit.rs`, `ComposedBody` `ArgMax`/`ArgMin` + `reduced_indices`, Python `arg_component` + deduplication + scoped `reduce_max`/`reduce_min` hook, correctness (NaN/`-0.0`/ties/ints/floats/dynamic/fused) + dual-GPU timing qualification vs eager/Triton.
4. **Checkpoint 4 — Coverage Inventory, Qualification Report, Fork Sync & Final Verification**: Regenerate `coverage_inventory.md`, write dual-GPU qualification report under `cubecl_torch/testing/results/coverage-families/`, update `sources/NOTES.md`, push `Enferlain/cubecl` and `Enferlain/cubek` forks, run full gates + 336-case manifest + `openspec validate`, and close `4x9.18`, `4x9.9`, `4x9.8`.
