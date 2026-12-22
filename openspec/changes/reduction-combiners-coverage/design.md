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
| cubecl-tile                    | Monoid::{Sum,Prod,Max,   | UB-free modular |
| (algebra/{monoid,carrier,      |   Min} generic over      | int add/mul;    |
|  indexed,welford}.rs)          |   Numeric; Indexed<E,N>  | Monoid::BitXor; |
|                                |   with NaN+tie rules     | validity-aware  |
|                                |                          | Indexed + -0.0  |
+--------------------------------+--------------------------+-----------------+
| cubek-std::algebra             | Algebra::{Monoid,And,Or, | Align BitXor via|
| (algebra.rs)                   |   ArgMax,ArgMin,...}     | Monoid::BitXor  |
+--------------------------------+--------------------------+-----------------+
| cubek-microkernel::reduce      | ReduceOperation::{Sum,   | ReduceOperation |
| (operation.rs, accumulator/*)  |   Prod,Max,Min,Any,All,  |   ::BitXor      |
|                                |   ArgMax,ArgMin,...},    |                 |
|                                |   edge_monoid()          |                 |
+--------------------------------+--------------------------+-----------------+
| cubek-microkernel::compose &   | ComposeProgram<Acc:Num>, | Integer Acc;    |
| cubek-reduce::compose          | ReduceItemKind::{Scalar, | ArgMax/ArgMin   |
| (traits, ownership, candidate, |   WelfordReduce/Combine} | via Indexed +   |
|  kernels, select)              | 4 topologies x 2 modes   | reduced_indices |
+--------------------------------+--------------------------+-----------------+
| cubecl_torch/native            | Combiner(AccFloat F32|   | AccType (all    |
| (combiner, analysis, emit,     |   F64), shared_f32/f64,  | ints+bool);     |
|  plan, launcher.c,             | launcher.c 36 B/unit     | hetero [Val,i64]|
|  bridge/composed.rs)           | shared guard             | shared cap audit|
+--------------------------------+--------------------------+-----------------+
| cubecl_torch/compiler &        | binding.py extent min=0; | empty-extent    |
| cubecl_torch/inductor          | qualified_for_runtime    | guard; prod     |
| (binding, admission, codegen,  | checks only acc==f32;    | domain; per-out |
|  backend, legality, tuning,    | kernel-wide exact_red    | exactness; arg  |
|  reduction_policy)             |                          | + max/min(dim)  |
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
   - Tie-breaking on eager CUDA and `triton_helpers.{maximum,minimum}_with_index`: NaN beats every non-NaN; NaN vs NaN ties; `-0.0 == +0.0` ties; ties keep the **lowest index** AND the **winning index's exact value** (`max([-0.0, +0.0]) == (-0.0, 0)`, `max([+0.0, -0.0]) == (+0.0, 0)`).
   - Inductor passes a 2-tuple `(value, logical_index: int64)` ONLY when `len(reduced_sizes) > 1` (multi-dim non-contiguous reductions, already refused by `admission.py` under `4z8.7`).

## Goals / Non-Goals

**Goals:**
- Reuse `cubecl-tile` (`Monoid`, `Carrier`, `Indexed`) and `cubek-microkernel::reduce` (`ReduceOperation`, `edge_monoid`) directly, fixing upstream gaps in `sources/` rather than routing around them in `cubecl_torch`.
- Share one clean algebraic and execution spine across both `COMPOSED_REDUCE` (contiguous rows, zero-tuning CubeK selection) and the native cooperative reduction compiler (strided columns, masked splits, mixed-accumulator multi-reduction kernels, baseline/fallback plans).
- Guarantee UB-free modular signed-integer arithmetic, validity-aware `Indexed` padding, explicit empty-reduction boundaries, an independent floating-point `prod` qualification domain, `ddu`-consistent half-NaN contracts, sound shared-memory/scratch-slot accounting, and per-output exactness separation.
- Preserve 100% bit-identical IR, CUDA, and PTX across all 336 cases in the existing structural manifest.
- Meet the Inductor+Triton accuracy and dual-GPU speed floor (`RTX 3080` primary, `RTX 3090` confirmation).

**Non-Goals:**
- Migrating `cubek-reduce::compose` to upstream `cubek-compose` (audited during the `c11c732d5` upgrade: `cubek-compose` is currently a closed-vocabulary DAG router with only RMSNorm/SwiGLU/UnitZero/standalone Reduce arms and cannot express arbitrary Inductor SSA replay, multi-barrier, parallel items, coupled Welford, or compiled `PreparedKernel` caching).
- Scaled or logarithmic floating-point product algorithms.
- Resolving open bead `ddu` (half-precision NaN sign/payload canonicalization through CUDA `__half2float`/`__float2half`).
- Extending `CUBEK_REDUCE` or `FUSED_REDUCE` beyond float `sum` unless dual-GPU timing uncovers an actual strided-column speed gap vs Triton that native `coalesced_columns` cannot close.
- Supporting `fmax`/`fmaximum`/`online_softmax_reduce` (`4x9.10`), multi-dim reductions (`4z8.7`), FP8 reductions (`uaj`), unsplit `arg*` extents `> 1_048_576`, or compilation-server/locking redesign (`zah.11`, `zah.3`).

## Decisions

### Decision 1: Explicit UB-free modular integer arithmetic across every reduction stage (F01)

- **Choice:**
  1. In `sources/cubecl/crates/cubecl-tile/src/algebra/carrier.rs`, add reusable `wrapping_add<T>` / `wrapping_mul<T>` intrinsics (reinterpreting signed `i8`/`i16`/`i32`/`i64` scalar or vector types to same-width unsigned `u8`/`u16`/`u32`/`u64` via `ReinterpretCastOp`, performing `IAddOp`/`IMulOp`, and reinterpreting back — mirroring `cubecl_torch/native/src/semantic.rs::wrapping`).
  2. Use `wrapping_add`/`wrapping_mul` in `Carrier::combine` for `Monoid::Sum`/`Monoid::Prod` on signed integers, and in `Carrier::across` route signed-integer `UnitShare::Plane` `Sum`/`Prod` through descending butterfly XOR with `monoid.combine` (avoiding `plane_sum`/`plane_prod`'s signed C++ `lhs + rhs` / `lhs * rhs` polyfill in `cubecl-core`). This makes private accumulation, `Monoid::reduce` vector folding, plane shuffles, cross-plane shared-memory merges, and split stages uniformly UB-free across `cubecl-tile`, `cubek-microkernel`, and `cubek-reduce`.
  3. In `cubecl_torch/native/src/reduction/combiner.rs`, reuse `semantic::wrapping` for signed integer `Sum` and `Prod` combines and route signed integer `Sum`/`Prod` plane collectives through explicit butterfly XOR with `self.combine` (never emitting signed C++ `+`/`*` via `ISumOp`/`IProdOp` polyfills).
- **Rationale:** `cubecl-cpp/src/shared/binary.rs` emits ordinary C++ `+` and `*` for `IAddOp`/`IMulOp`. Signed overflow in C++ / NVRTC is UB and enables miscompilations (already observed when `semantic.rs::wrapping` was introduced for pointwise ops). Keeping unsigned reinterpretation inside `cubecl-tile::Carrier` and `combiner.rs` rather than rewriting global `IAddOp`/`IMulOp` leaves every existing float kernel and index expression 100% bit-identical (0 manifest diffs) while making every reduction stage UB-free.
- **Alternative rejected:** Rewriting `IAddOp`/`IMulOp` globally in `cubecl-cpp` — rejected because it would perturb CUDA C++ for all existing index arithmetic across the 336-case manifest.

### Decision 2: Extend `cubecl::tile::Monoid` with `Monoid::BitXor` and promote small-int plane shuffles

- **Choice:**
  1. Add `Monoid::BitXor` to `cubecl-tile` (identity `0`, combine via `BitwiseXorOp` intrinsic on non-float `Numeric`, plane/group collective via descending butterfly XOR) and `ReduceOperation::BitXor` to `cubek-microkernel::reduce` (`Monoid::BitXor`, `ReadMap::AsRead`, `ReduceCarrier::Values`, `edge_monoid() => Monoid::BitXor`).
  2. Add `promotes_int!` (`IntPromotedOp`) to `ShuffleOp`, `ShuffleXorOp`, `ShuffleUpOp`, `ShuffleDownOp`, and `BroadcastOp` in `cubecl-cpp/src/shared/plane.rs` (converting `i8`/`i16` through `i32` and `u8`/`u16` through `u32` around `__shfl_*` calls).
- **Rationale:** `cubek_std::algebra::Algebra` wraps `cubecl::tile::Monoid` via `Algebra::Monoid(Monoid)`. Using `comptime!(assert!(!elem.is_float()))` + `intrinsic!(BitwiseXorOp)` requires zero new trait bounds on `Numeric`/`Carrier`, works across `Monoid::reduce`, `Carrier::across`, and `ReduceItemKind::Scalar`, and stays aligned with `cubek_std::algebra`. Promoting sub-word integers around `__shfl_*` ensures `i8`/`i16`/`u8` plane shuffles compile cleanly on both CUDA and HIP.

### Decision 3: Validity-aware `Indexed` combination, full identity padding, and `across_plane` `-0.0` fix (F02, F05)

- **Choice:**
  1. Make `cubecl::tile::Indexed::wins` (and `later_takes`) explicitly **validity-aware**: check `lhs_invalid = lhs.index.equal(&u32::MAX)` and `rhs_invalid = rhs.index.equal(&u32::MAX)`. If `rhs_invalid`, keep `lhs`; else if `lhs_invalid`, take `rhs`; else compare by `ahead` / `same_value` / `lhs.index < rhs.index`. Apply the identical validity-first rule (`i64::MAX` sentinel) in native `combiner.rs`.
  2. In addition, ensure every inactive unit, ragged tail lane (`pos >= reduced_extent`), and uninitialized accumulator starts at the complete identity pair `(Monoid::identity(monoid), u32::MAX)` (or `(val_identity, i64::MAX)` in native) — never an arbitrary value paired with `u32::MAX`.
  3. Replace `Indexed::across_plane`'s split `Vector::across(Max/Min)` + `plane_min(holder)` with descending butterfly XOR using `Indexed::combine` followed by leader `plane_broadcast` (mirroring `Welford::across_plane` and `Indexed::across_group`).
  4. **Half-NaN contract reconciliation (F05):** Guarantee exact `int64` index (including first-NaN index), exact finite/infinite values, and exact signed zeros (`-0.0` vs `+0.0`) on all dtypes, plus exact NaN bits on `float32`/`float64`. Record `float16`/`bfloat16` NaN sign/payload canonicalization through half↔float conversion under existing open bead `ddu` (matching `narrow-integer-storage` and `fp8-storage` specs) without expanding scope to solve `ddu`.
- **Rationale:** `Indexed::wins` previously compared values before indices, so any invalid lane carrying a non-identity payload (e.g. `0.0` on a negative-only row, or unused `NaN`) could beat valid lanes and emit `u32::MAX`. Making `wins` validity-first AND padding with full identity pairs guarantees padding can never win regardless of payload. Switching `across_plane` to butterfly XOR fixes `(-0.0, +0.0)` returning `(+0.0, 0)` instead of eager/Triton's `(-0.0, 0)`.

### Decision 4: Distinguish physical padding (`edge_monoid`), semantic masks, and empty reductions (F03)

- **Choice:** Enforce a strict three-way boundary across CubeK, native, and Python:

```
+--------------------+--------------------------------------------------------------+
| Mechanism          | Handling & Contract                                          |
+--------------------+--------------------------------------------------------------+
| Physical padding   | Inactive units / ragged lanes past lines_per_row or          |
| (hardware shape)   | reduced_extent neutralize via combiner identity /            |
|                    | ReduceOperation::edge_monoid() BEFORE read_map:              |
|                    |   Sum/Any -> 0 (Monoid::Sum), All/Prod -> 1 (Monoid::Prod),  |
|                    |   BitXor -> 0 (Monoid::BitXor), Max/Min -> type bounds,      |
|                    |   Indexed -> (identity, u32::MAX) + validity-aware combine.  |
+--------------------+--------------------------------------------------------------+
| Semantic masks     | Inductor ops.masked(cond, body, fill) in split/user kernels: |
| (program logic)    | evaluated explicitly on native reduction path; refused by    |
|                    | COMPOSED_REDUCE with a named reason.                         |
+--------------------+--------------------------------------------------------------+
| Empty reductions   | Static reduction_numel == 0: handled by Inductor             |
| (extent == 0)      | (Pointwise constants for sum/prod/any/xor_sum; refused for   |
|                    | max/min/arg*).                                               |
|                    | Dynamic / runtime descriptor extent == 0:                    |
|                    | - binding.py Guard("range", (extent,), ..., 1, 1048576) for  |
|                    |   max, min, argmax*, argmin*, welford_* (MUST refuse 0,      |
|                    |   never emit -inf/+inf/iN::MIN/MAX/sentinel index).          |
|                    | - binding.py min=0 preserved for sum, prod, any, xor_sum     |
|                    |   (exact monoid identities 0/1/False/0).                     |
|                    | - COMPOSED_REDUCE continues to refuse extent <= 0.           |
+--------------------+--------------------------------------------------------------+
```

- **Rationale:** `cubecl_torch/compiler/binding.py` previously used `Guard("range", (extent,), REDUCTION_EXTENT, 0, 1048576)` for ALL reductions, which would allow a dynamic `max`/`min`/`arg*` kernel launched with `extent == 0` to execute 0 loop iterations and silently write `-inf`/`+inf`/`iN::MIN`/`i64::MAX`. Setting `min = 1` for non-empty-only reductions closes that silent-corruption hole cleanly at the runtime guard boundary.

### Decision 5: Reuse `cubecl::tile::Indexed<Acc, N>` in `ComposeProgram` via `reduced_indices: &Sequence<u32>`

- **Choice:**
  - Add `ReduceItemKind::ArgMax` and `ReduceItemKind::ArgMin` (`input_arity = 1`, `accumulator_state_arity = 2` [`value: Acc` + `index: u32`], `result_arity = 1` value + `index_arity = 1` `u32` index).
  - Extend `ComposeProgram::eval_outer` with `reduced_indices: &Sequence<u32>` (empty when `!barrier_spec.has_indexed()`, so existing scalar/Welford kernels emit zero extra IR).
  - Inside `cubek-microkernel::compose::ownership.rs`, carry `Sequence<Indexed<Acc, N>>` beside `Sequence<Vector<Acc, N>>` and `Sequence<Welford<Acc, N>>` in the coupled-barrier path, computing per-lane indices `line * N + lane` (with full `Indexed::identity(monoid)` for any lane `>= reduced_extent` or inactive unit `>= lines_per_row`), and allocating a `Shared<[u32]>` slab ONLY when `barrier_spec.has_indexed()`.
  - In `ComposedBody` (`composed.rs`), map all six Inductor `arg*` types to `ArgMax`/`ArgMin`, reading `reduced_indices[idx_slot]` (cast `u32 -> i64`) for `argmax`/`argmin`, `reduced_results[res_off]` for `argmax_value`/`argmin_value`, and both for `argmax_with_value`/`argmin_with_value`.
  - Enforce `reduced_extent < u32::MAX as usize` in `prepare_setting` when `spec.has_indexed()` (always satisfied for `<= 1_048_576`).
- **Rationale:** Packing a `u32` index into `Sequence<Acc>` is impossible for `i8`/`i16`/`u8` and lossy for `f32` (`> 2^24`). A dedicated `Sequence<u32>` channel is type-safe, lossless for every `Acc: Numeric`, zero-cost when unused, allows `sum(f32)` + `argmax(f32)` in one `COMPOSED_REDUCE` barrier, and reuses `cubecl::tile::Indexed` directly.

### Decision 6: Boolean accumulator representation in `COMPOSED_REDUCE` vs native compiler

- **Choice:**
  - In schema-3 descriptors and native `combiner.rs` (`AccType::Bool`), `bool` reductions keep `accumulator_dtype: "bool"` (`any`, `bool sum`, `bool max` use `BitwiseOrOp` + `plane::AnyOp`, identity `false`; `bool prod`, `bool min` use `BitwiseAndOp` + `plane::AllOp`, identity `true`; `bool xor_sum` uses `BitwiseXorOp` + butterfly XOR, identity `false`).
  - In `ComposedBody` (`composed.rs`), because `bool` does not implement CubeCL's `Numeric`, `bool` accumulators map to `ElemType::UInt(UIntKind::U32)` at the CubeK boundary (`bool -> u32` `0/1` on input, `u32 != 0 -> bool` on output), mapping `any`/`bool sum`/`bool max` -> `ReduceOperation::Any` (`edge_monoid = Sum` → pads `0`), `bool prod`/`bool min` -> `ReduceOperation::All` (`edge_monoid = Prod` → pads `1`, with `init_barrier_accs` / inactive-lane init using `Monoid::Min` identity `1` after `NonZero` or `edge_monoid` `1` before `NonZero`!), and `bool xor_sum` -> `ReduceOperation::BitXor`.
- **Rationale:** Faithful `bool` semantics without mutating CubeCL's `Numeric` trait hierarchy; guarantees `bool sum` (`logical_or`) never wraps mod 256 and `bool prod`/`min` (`All`) pads inactive lanes with `1` (never `0`).

### Decision 7: Independent numerical qualification domain for floating-point `prod` (F04)

- **Choice:**
  1. Restrict `cubecl_torch/inductor/reduction_policy.py::qualified_for_runtime` to explicitly list qualified non-`prod` reduction types (`sum`, `max`, `min`, `welford_reduce`, `welford_combine`) so floating-point `prod` NEVER inherits FP32 `sum`'s coarse `2.0 + 0.01 * magnitude` runtime guard.
  2. Add a dedicated floating-point `prod` runtime comparison branch in `tuning.py` using relative-error + finite/sign classification checks appropriate for products (not `sum_guard` or `sanity_limit`).
  3. Qualify floating-point `prod` (`float32`, `float64`, `float16`, `bfloat16`) across native, composed, and split plans via an independent test/qualification suite covering:
     - Bounded well-conditioned finite inputs (chosen so intermediate and final products stay safely inside normal range) verified by relative error against an independent high-precision (`float64` / extended-precision) reference and compared against Inductor+Triton.
     - Explicit exceptional classifications: `0.0 * inf = NaN`, `NaN` propagation, signed zero (`-0.0 * +1.0 = -0.0`, `-0.0 * -1.0 = +0.0`), genuine overflow to `±inf`, genuine underflow to `±0.0`, plus a documented note/test acknowledging reassociation-sensitive near-overflow/underflow cases (e.g., `[2^100, 2^100, 2^-100, 2^-100]` in FP32) where reassociation legitimately changes overflow/underflow classification without adopting scaled/logarithmic products.
- **Rationale:** Product reassociation behaves fundamentally differently from summation: relative error scales with `O(N * eps)` on bounded inputs while overflow/underflow cliffs can flip between `1.0` and `+inf` under different tree orders. Isolating `prod` from FP32 `sum`'s guard prevents silent false passes or false vetoes during autotuning.

### Decision 8: Native compiler generalization, `launcher.c` shared-memory guard, and per-output exactness separation

- **Choice:**
  1. Replace `AccFloat` in `combiner.rs` with `AccType` (`F32 | F64 | I8 | I16 | I32 | I64 | U8 | Bool`) and `component_types(&self) -> Vec<AccType>` (`[val]` for scalar, `[f, f, f]` for Welford, `[val, I64]` for all 6 `arg*` combiners). Pass `i64` coordinate into `lift`/`accumulate` (unused by non-arg combiners, preserving existing IR).
  2. In `emit.rs`, allocate `shared_f32` and `shared_f64` first in exact existing order and allocate additional typed shared pools (`shared_i64`, `shared_i32`, `shared_i16`, `shared_i8`, `shared_u8`, `shared_bool`) strictly on demand only when present.
  3. **Audit & update `cubecl_torch/native/launcher.c` (`stage5_launch`):** The current guard `shared > 1024 && shared > 36 * units` was sized specifically for `f32 Welford (12 B) + f64 Welford (24 B) = 36 B/unit`. With new heterogeneous/mixed combinations (e.g. `f64 Welford` 24 B + `f32 Welford` 12 B + `i64 argmax` 8 B + `i32` 4 B = `48 B/unit`, or `4` mixed reductions up to `48 B/unit` = `24 KiB` at 512 units), update the per-unit guard in `launcher.c` to `shared > 48 * units || shared > 49152` (48 KiB default static shared-memory ceiling, verified against actual `repr.shared_memory_size` emitted by `emit.rs` for worst-case 4-reduction mixed kernels) and add a native unit/launch test verifying the exact byte accounting and ceiling enforcement.
  4. **Separate exact combiner classification from exact fused-output classification (`legality.py`, `tuning.py`):**
     - `exact_combiners(semantic)` / `combiner_is_exact(op)` classifies whether a reduction combiner is order-independent (all integer/bool combiners, float `max`/`min`, and all 6 `arg*` combiners; NOT float `sum`, float `prod`, or Welford).
     - `output_is_exact(semantic, output_buffer)` in `legality.py`/`tuning.py` classifies **each output independently**: any integer or boolean output tensor is ALWAYS checked bit-for-bit (even if the kernel also contains a non-exact `float32` `sum`!), whereas a floating-point output is checked bit-for-bit only when its dataflow closure contains no non-exact reduction (`sum`/`prod`/Welford) AND no cross-candidate non-exact FP op (or matches `exact_reduction` when pure exact-combiner with no FMA/div.full divergence).
  5. **Scoped `reduce_max`/`reduce_min` lowering hook (`backend.py`) and CSE deduplication (`codegen.py`):** Mirror `_install_two_step_variance` in `backend.py` so non-`bool` `max(dim)`/`min(dim)` emit single-pass `argmax_with_value`/`argmin_with_value` (or `argmax_value`/`argmin_value`), deduplicated in `codegen.py` by `(src_dtype, reduction_type, value)`.
  6. **CubeK `select.rs` accounting:** Keep `4wn`'s 1/64-rate FP64 warp-width throttling strictly on `ElemType::Float(FloatKind::F64)` (NOT `int64`), while accounting for 2-register `int64` lanes and `Indexed` state/slab sizes in `HeldRow`/`Streaming` budgets.

## Risks / Trade-offs

- **[Risk] Sub-word integer (`i8`/`i16`/`u8`) CUDA C++ / NVRTC codegen edge cases in `Shared<[E]>`, `min_value`/`max_value`, `ReinterpretCastOp`, or `__shfl_xor_sync`** → Mitigation: Verify every integer width (`i8`, `i16`, `i32`, `i64`, `u8`) directly through NVRTC in Checkpoint 1 Rust GPU tests (`cubecl-tile` and `cubek-reduce --test compose`) before wiring Python admission.
- **[Risk] Subtle `All` / `prod(bool)` / `min(bool)` padding bug where inactive lanes default to `0` instead of `1`** → Mitigation: Use `ReduceOperation::edge_monoid()` consistently (`All` → `Monoid::Prod` identity `1`) and test ragged non-multiple shapes on all-`True` rows across every topology in Checkpoints 1 and 2.
- **[Risk] Floating-point `prod` reassociation flipping overflow/underflow on near-boundary finite inputs** → Mitigation: Separate `prod` from FP32 `sum`'s relaxed runtime guard (`reduction_policy.py`), test bounded well-conditioned finite inputs with relative error against high-precision reference + Triton, and explicitly test exceptional cases (`0*inf`, `NaN`, `-0.0`, genuine overflow/underflow).
- **[Risk] Mixed-type 4-reduction native kernels hitting `launcher.c`'s old 36 B/unit shared-memory cap** → Mitigation: Audit actual worst-case typed scratch bytes in `emit.rs`, update `launcher.c` to `48 * units` (capped at 48 KiB), and test a worst-case mixed-accumulator multi-reduction kernel on GPU.
- **[Risk] Strided column (`dim=0`) performance gap vs Triton on integer or `arg*` reductions (where `COMPOSED_REDUCE` declines and native `coalesced_columns` runs)** → Mitigation: Benchmark strided column cases alongside contiguous row cases on RTX 3080/3090 in Checkpoints 2 and 3; fix any real gap inside the checkpoint.
- **[Risk] Accidental manifest drift on existing 336 float sum cases** → Mitigation: Keep `shared_f32`/`shared_f64` allocation order, global `IAddOp`/`IMulOp` emission, and non-indexed `ComposeProgram` IR unchanged; run `manifest_check check --jobs 6` at every checkpoint and require 0 diffs.
- **[Risk] Unsplit `argmax`/`argmin` on 1D tensors `> 1_048_576` elements** → Mitigation: Keep the existing `admission.py` `<= 1_048_576` guard explicit and documented in `coverage_inventory.md` (matching `welford_reduce`).

## Migration Plan

Implementation proceeds in four sequential, self-contained checkpoints (each ending with full Rust + Python quality gates, `manifest_check`, fresh `Gemini Hydrogen (Medium)` code review, and a clean commit):

1. **Checkpoint 1 — Ecosystem Algebra & CubeCL/CubeK Primitives (`sources/cubecl`, `sources/cubek`)**: `cubecl-cpp` small-int shuffle promotion, `cubecl-tile` UB-free modular `wrapping_add`/`wrapping_mul` + `Monoid::BitXor` + validity-aware `Indexed` & `across_plane` `-0.0` fix, `cubek-microkernel`/`cubek-reduce` `ReduceOperation::BitXor` + `edge_monoid` padding + integer `Acc` + `ReduceItemKind::{ArgMax, ArgMin}` in `cubek-reduce::compose`, verified by Rust GPU tests (including signed overflow, ragged negative-only/positive-only/type-bound `Indexed`, and `All`/`Any` ragged padding).
2. **Checkpoint 2 — `4x9.18` (Integer & Bool `sum`/`max`/`min`) + `4x9.9` (`any`/`prod`/`xor_sum`) End-to-End**: Native `AccType` + `semantic::wrapping` combiners + typed shared pools + `launcher.c` shared-memory guard audit, `ComposedBody` integer/bool/`prod`/`xor_sum` wiring, `binding.py` empty-reduction guard, `reduction_policy.py` FP32 `prod` exclusion, per-output exactness in `legality.py`/`tuning.py`, Python `admission`/`codegen`, independent FP `prod` qualification + integer/bool correctness/split/dynamic + dual-GPU timing qualification vs eager/Triton.
3. **Checkpoint 3 — `4x9.8` (`argmax`/`argmin` family) End-to-End**: Native heterogeneous `[val, i64]` validity-aware `Combiner` + `emit.rs`, `ComposedBody` `ArgMax`/`ArgMin` + `reduced_indices`, Python `arg_component` + deduplication + scoped `reduce_max`/`reduce_min` hook, correctness (ragged negative-only/positive-only/type-bound/inactive lanes, NaN/`-0.0`/`ddu` half-NaN/ties/ints/floats/empty-extent guard/dynamic/fused) + dual-GPU timing qualification vs eager/Triton.
4. **Checkpoint 4 — Coverage Inventory, Qualification Report, Fork Sync & Final Verification**: Regenerate `coverage_inventory.md`, write dual-GPU qualification report under `cubecl_torch/testing/results/coverage-families/`, update `sources/NOTES.md`, push `Enferlain/cubecl` and `Enferlain/cubek` forks, run full gates + 336-case manifest + `openspec validate`, and close `4x9.18`, `4x9.9`, `4x9.8`.
