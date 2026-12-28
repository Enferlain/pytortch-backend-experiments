# Design

## Context

See [`proposal.md`](proposal.md) for motivation and capability scope (`4x9.10`, coverage family `reduce-softmax`).

Currently in the pinned PyTorch 2.14.1 wheel:
- `torch._inductor.fx_passes.post_grad.prepare_softmax_extra_check` gates the `amax -> sub -> exp -> sum` → `inductor_prims.prepare_softmax_online` rewrite on `config.online_softmax and device_type in ["cuda", "xpu"] and getattr(config, f"{device_type}_backend") == "triton"`. Because `cubecl_torch` sets `config.cuda_backend = "cubecl_torch_<tuning>"`, the rewrite never triggers.
- `inductor_prims.prepare_softmax_online` lowers to `OnlineSoftmaxReduction` (`reduction_type = "online_softmax_reduce"`, `num_output = 2`) when `rnumel >= config.unroll_reductions_threshold`:
  - **Unsplit (`split == 1`):** 1-operand `ops.reduction(dtype, src_dtype, "online_softmax_reduce", value)`. In `codegen/triton.py`, persistent rows bypass online rescaling via `simd.py::prepare_softmax_twopass_fallback` (`ops.reduction(..., "fmax", value)` + `ops.reduction(..., "sum", exp(value - vmax))`), while non-persistent rows run `triton_helpers.online_softmax_combine` in the loop and `triton_helpers.online_softmax_reduce` across the block.
  - **Split (`split > 1`):** `OnlineSoftmaxReduction.create_multilayer` emits a **2-operand** `(max, sum)` tuple to `reduction_type = "online_softmax_reduce"` in **both** stages: Stage-0 passes `(body(), 1.0)` (or `(ops.masked(mask, body, -inf), ops.where(mask, 1.0, 0.0))` when ragged), and Stage-1 passes `(partial_max, partial_sum)`.

In `sources/cubecl` and `sources/cubek`:
- `cubecl-tile` already hosts coupled algebraic row-reduction carriers `Welford<E, N>` (`algebra/welford.rs`) and `Indexed<E, N>` (`algebra/indexed.rs`), plus `Monoid` (`Sum`, `Prod`, `Max`, `Min`, `BitXor`) where `Monoid::Max` is NaN-propagating (`FMaxNanOp` + `plane_keeping_nan`).
- `cubecl-tile` also contains `ops::softmax::OnlineSoftmax<E>`, which is a 2D FlashAttention tile-block operator bound to `Tile`/`DimensionSlices` and `E::min_value()` floors — it is **not** a 1D row-reduction `Vector<E, N>` carrier.
- `cubek-microkernel::compose` and `cubek-reduce::compose` already dispatch heterogeneous `ReduceItemKind` variants (`Scalar`, `WelfordReduce`, `WelfordCombine`, `ArgMax`, `ArgMin`) across all 4 ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`) in both `HeldRow` and `Streaming` modes, separating `input_arity`, `accumulator_state_arity`, and `result_arity`.

This change **moves toward** [`docs/architecture.md`](../../../docs/architecture.md): all physical realization (`Monoid::FMax`, `OnlineSoftmaxPair<E, N>`, `ReduceOperation::FMax`, `ReduceItemKind::{OnlineSoftmaxReduce, OnlineSoftmaxCombine}`, and register/shared-memory accounting) lives in `sources/cubecl` and `sources/cubek` without adding a backend plan catalog.

## Goals / Non-Goals

**Goals:**
- Support `ops.fmaximum`, `fmax`, and both 1-operand and 2-operand `online_softmax_reduce` end-to-end across Inductor, schema-3 descriptors, CubeK `COMPOSED_REDUCE`, CubeK `FUSED_REDUCE` (`fmax`), and the native cooperative emitter (masked split Stage-0, strided columns, indirect reductions, mixed accumulators).
- Enable Inductor's `post_grad` `prepare_softmax_online` rewrite for CubeCL CUDA backends while honoring `config.online_softmax = False`.
- Achieve Triton-floor accuracy (including `NaN`, `+inf`, all `-inf`, causal `-inf`, signed zeros, `float32`/`float64`/`float16`/`bfloat16`) and dual-GPU RTX 3080/3090 kernel timing parity or better — eliminating the 3rd DRAM read pass on streaming rows and 2 extra kernels on split rows.
- Preserve byte-identical output on the 336-case Stage 5 structural manifest (`0` diffs).

**Non-Goals:**
- Reusing `cubecl-tile::ops::softmax::OnlineSoftmax<E>` (2D FlashAttention score-block operator) for 1D Inductor reductions; documented below under Decisions.
- Supporting `fmax` or `online_softmax_reduce` on integer, `bool`, or FP8 dtypes (floating-point only; refused cleanly).
- Changing `INPLACE_BUFFERS` inside `COMPOSED_REDUCE` (tracked separately on bead `7gp`) or tuning unrelated multi-row persistent block heuristics (tracked on `4z8.40`).

## Decisions

### 1. Enable `prepare_softmax_extra_check` in the pinned Inductor overlay
- **Choice:** Patch `torch/_inductor/fx_passes/post_grad.py::prepare_softmax_extra_check` in `cubecl_torch/inductor/overlay.py` so `device_type == "cuda"` accepts `config.cuda_backend == "triton" or str(config.cuda_backend).startswith("cubecl_torch_")` (still gated by `config.online_softmax`).
- **Why:** `post_grad.py:884` registers `prepare_softmax_extra_check` by direct function reference inside `register_replacement(...)` during lazy pattern initialization. Patching `post_grad.py` in the overlay avoids fragile import-order/init-time monkeypatching and matches how `overlay.py` already handles `choices.py`, `ir.py`, and `scheduler.py`.
- **Alternative considered:** Runtime monkeypatching inside `backend.py` (like `_install_arg_with_value`). Rejected because if `post_grad_patterns` initializes before `_compile`, replacing the module attribute does not update the already-captured `extra_check` callback inside `PatternMatcherPass`.

### 2. Mechanism & ecosystem placement: `OnlineSoftmaxPair<E, N>` in `cubecl-tile::algebra`
- **Choice:** Add `OnlineSoftmaxPair<E, N>` (`{ max: Vector<E, N>, sum: Vector<E, N> }`) in `sources/cubecl/crates/cubecl-tile/src/algebra/online_softmax.rs` alongside `Welford<E, N>` and `Indexed<E, N>`, and wire it into `sources/cubek` (`ReduceItemKind::OnlineSoftmaxReduce` with `input_arity=1, state=2, result=2` and `ReduceItemKind::OnlineSoftmaxCombine` with `input_arity=2, state=2, result=2`).
- **Why (CubeK-first check):** Audited `sources/cubecl/crates/cubecl-tile/src/ops/softmax/{online,accumulator}.rs`. That op is designed for 2D attention `Tile` windows (`DimensionSlices`, `E::min_value()` floor, probability scaling, `exp2` fast paths) and cannot plug into CubeK's 1D row-reduction `ComposeProgram` without violating IEEE `-inf`/NaN contracts and `exp` accuracy. Placing `OnlineSoftmaxPair<E, N>` in `cubecl-tile::algebra` reuses the exact carrier mechanism proven by `Welford` and `Indexed` across all 4 ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`), `GroupReduce::{Shuffles, Halving}`, `HeldRow`, `Streaming`, and prepared launches.
- **Exact carrier algebra (matches `triton_helpers.online_softmax_*` + exact empty identity):**
  - `identity() = (-inf, 0.0)`, `single(x) = (x, 1.0)`, `from_partial(m, s) = (m, s)`.
  - `accumulate_value(self, x)` (1-arg): `out_max = FMaxNanOp(self.max, x)`, `lhs_scale = where(out_max == -inf, 1.0, exp(self.max - out_max))`, `rhs_scale = where(out_max == -inf, 1.0, exp(x - out_max))`, `out_sum = self.sum * lhs_scale + rhs_scale`. (Wait: verify first-element peel `single(x)` vs initializing to `(-inf, 0.0)`: peeling first active element or combining with `(-inf, 0.0)` gives exact `(x, 1.0)` for finite/`-inf`/`+inf`/`NaN` if `combine` guards empty `(-inf, 0.0)`!)
  - `combine(lhs, rhs)` (2-arg): checks `lhs_empty = (lhs.max == -inf) & (lhs.sum == 0.0)` and `rhs_empty = (rhs.max == -inf) & (rhs.sum == 0.0)` so padded/inactive `(-inf, 0.0)` lanes act as exact two-sided algebraic identities (preserving singleton `+inf` and `NaN` payloads cleanly); when both are non-empty, computes `out_max = FMaxNanOp(lhs.max, rhs.max)`, guarded `exp(m - out_max)` when `out_max != -inf` (else `1.0`), and `lhs.sum * lhs_scale + rhs.sum * rhs_scale`.
  - **Two-phase `reduce_lanes`, `across`, and `Cube` plane-0 merge:** Instead of `2 * log2(W)` exponentials in a butterfly tree, compute `m_all = max_nan(m)` across lanes/plane/planes once, rescale `scaled = s * where(m_all == -inf, 1.0, exp(m - m_all))`, and sum `s_all = sum(scaled)` — **only 1 `exp` per lane/unit/plane** (matching `triton_helpers.online_softmax_reduce`). Broadcast `(m_all, s_all)` from lane 0 so every unit in the row consumes identical bits.

### 3. `Monoid::FMax`, `ReduceOperation::FMax`, and `ops.fmaximum`
- **Choice:**
  - `ops.fmaximum(a, b)` admits `FLOATS` (`float32`/`float64`/`float16`/`bfloat16`, computed in `float32`/`float64`), lowering to CubeCL `FMaxOp` (`max(a, b)` = CUDA `fmaxf`/`fmax`, non-NaN-propagating, `-0.0 < +0.0`).
  - `Monoid::FMax` in `cubecl-tile` (float-only, identity `-inf`, `FMaxOp`, `plane_max` directly without `plane_keeping_nan`).
  - `ReduceOperation::FMax` in `cubek-reduce` / `cubek-microkernel` / `cubek-compose` (declined with `Decline::Unserved` for non-float accumulators in `ReducePlanner::check_operation_accumulator`), admitted in both `COMPOSED_REDUCE` and `FUSED_REDUCE`.
  - `CombinerKind::FMax` in `cubecl_torch/native` (`FMaxOp` + `plane::FMaxOp` + `EXACT_REDUCTION_TYPES`).
- **Why:** Matches Triton's `tl.maximum(a, b)` (`PropagateNan.NONE`) and Inductor's `prepare_softmax_twopass_fallback` (`fmax` + `sum`), avoiding redundant `isnan` checks in the max pass while still propagating any `NaN` through `x - vmax -> exp -> sum`.

### 4. Persistent two-pass lowering vs coupled online softmax in `codegen.py`
- **Choice:** Mirror `codegen.py`'s existing `welford_two_pass` and Triton's `triton.py:5598`:
  - When `reduction_type == "online_softmax_reduce"` receives a **1-operand** `value` (not a 2-tuple) AND `dtype == src_dtype in (torch.float32, torch.float64)` AND `InductorChoices.should_use_persistent_reduction(self.features, False)` is True, lower via `prepare_softmax_twopass_fallback(dtype, value)` (`vmax = fmax(value); vsum = sum(exp(value - vmax))`).
  - Otherwise (non-persistent streaming 1-operand rows, OR any 2-operand tuple `(m, s)` from split Stage-0 / Stage-1), emit a schema-3 `"online_softmax_reduce"` op with `components=2` (`(max, sum)`), `args` length 1 or 2.
- **Rule classification (`docs/architecture.md`):** `Triton-parity` heuristic mirroring `welford_two_pass`; deletion criterion is when CubeK `HeldRow` itself can lower a 1-arg online softmax item to a two-pass register schedule without extra exponentials.
- **Why:** On register-held persistent rows (`D <= 1024`), `HeldRow` already loads `x` once; running `fmax` + `sum` in registers computes **1 `exp` per element** (shared with the softmax epilogue via CSE!) instead of 2–3× `exp` calls per element in an online loop. On long streaming rows (`D >= 2048`), coupled `online_softmax_reduce` eliminates the 3rd DRAM pass (`max`, `sum`, epilogue → `online`, epilogue), matching Triton's 2-pass bandwidth.

### 5. Schema-3 descriptor representation & native cooperative emitter
- **Choice:** Keep Inductor's single reduction type name `"online_softmax_reduce"` in schema-3 descriptors (`"args": [x]` for 1-operand, `"args": [m, s]` for 2-operand; `"accumulator_dtype"` in `{"float32", "float64"}`; `"dtype"` == `"accumulator_dtype"`; `reduction_component` indices `0` = `max` and `1` = `sum` with `dtype == accumulator_dtype`).
- **Rust mapping:**
  - `native/bridge/src/composed/dag.rs`: dispatches `("online_softmax_reduce", 1)` → `ReduceItemSpec::online_softmax_reduce()` and `("online_softmax_reduce", 2)` → `ReduceItemSpec::online_softmax_combine()`.
  - `native/src/reduction/combiner.rs`: dispatches `("online_softmax_reduce", 1)` → `CombinerKind::OnlineSoftmaxReduce` and `("online_softmax_reduce", 2)` → `CombinerKind::OnlineSoftmaxCombine`, implementing `identity = (-inf, 0.0)`, `lift`, `accumulate`, `combine`, two-phase `plane` / `butterfly` reductions (1 `exp` per unit), and shared-memory combine for masked split Stage-0, strided column reductions (`dim=0`), indirect reductions (`4z8.25`), and mixed-accumulator kernels.
- **Empty reduction boundary:** Add `"fmax"` and `"online_softmax_reduce"` to the empty-reduction runtime refusal list alongside `max`/`min`/`arg*`/`welford_*`.

### 6. `COMPOSED_REDUCE` register & shared-memory accounting and `HeldRow` vs `Streaming`
- **Choice:** In `cubek-microkernel/src/compose/{traits,held,ownership}.rs` and `cubek-reduce/src/compose/{candidate,select}.rs`:
  - `OnlineSoftmaxReduce`: `input_arity = 1`, `accumulator_state_arity = 2`, `result_arity = 2`, `index_arity = 0`.
  - `OnlineSoftmaxCombine`: `input_arity = 2`, `accumulator_state_arity = 2`, `result_arity = 2`, `index_arity = 0`.
  - Register accounting follows the exact `accumulator_state_arity` + temporary-register framework established for `Welford` (2 state regs/lane + 2 temp regs/lane for `max`/`sum`/scales), and `Cube` shared-memory slabs allocate `result_arity = 2` `Acc` scalars per plane (zero extra `u32` index slabs).
  - Verify `select_by_rule` on streaming softmax (`2048×8192` f32/bf16, `1024×4096` f64) picks 16-plane (8-plane for `f64`) vectorized streaming cubes so DRAM throughput and `exp` ILP match or beat Triton.

### 7. Cross-backend portability
- `Monoid::FMax` (`FMaxOp` + `plane_max`) and `OnlineSoftmaxPair<E, N>` (`FMaxNanOp`, `ExpOp`, `SelectOp`, `Carrier::across`, `GroupReduce::Halving`) use portable CubeCL/CubeK IR with zero CUDA-only inline PTX. Non-CUDA targets (`cubecl-wgpu`, `cubecl-cpu`, `hip-probe`, `llvm`) will be compile-checked; CUDA 13.0 on RTX 3080/3090 is the hardware-qualified target.

## Risks / Trade-offs

- **[Risk] Online loop `exp` cost on streaming rows vs Triton:** In `Streaming` mode, naive scalar-step `online_softmax_combine` computes two `expf` calls per element (`exp(lhs_max - out_max)` and `exp(x - out_max)`), whereas Triton processes an `R0_BLOCK` tile in registers and computes `exp(x - block_max)` once per element plus `exp(m_old - m_new)` once per block!
  → **Mitigation:** Check SASS/`ncu` on `2048×8192` f32/bf16 and `1024×4096` f64 during Checkpoint 3 qualification! Because each unit in `Streaming` already loads a vectorized line `Vector<E, N>` (4× f32 or 8× bf16) and accumulates 2–4 vector chains, we can either fold each vector's local max first (`line_max = max_nan(x_vec)`, `new_max = max_nan(m, line_max)`, **1 scalar `exp(m - new_max)` per vector** + `N` `exp(x_i - new_max)` = `1 + 1/N` `exp` per element instead of `2`!) or verify against Triton under `ncu` and adopt block/vector-max accumulation directly in `OnlineSoftmaxPair` if `2× exp` is compute-bound.
- **[Risk] Existing tests expecting `amax` + `sum` or unadmitted `fmax`/`online_softmax_reduce`:** `test_reduction_extrema.py`, `test_composed_reduce_legality.py`, `composed/tests/mod.rs`, `test_wide_workgroups.py`, and `test_multi_reduction_compose.py` assert behavior on `torch.softmax` or list `fmax`/`online_softmax_reduce` as unadmitted.
  → **Mitigation:** Update negative-admission tests to assert still-unadmitted ops (`dot`, `mean`, invalid dtypes), verify dynamic `HeldRow <-> Streaming` softmax tests still pass under the new lowering, and verify `manifest_check` stays `336/336 PASS` (`0` diffs).
- **[Risk] `fmax` vs `max` on direct `prepare_softmax_online` with `NaN`:** Under persistent two-pass fallback, `vmax` ignores a single `NaN` while `vsum` becomes `NaN`; under streaming online softmax, both `vmax` and `vsum` become `NaN`.
  → **Mitigation:** Matches Inductor+Triton identically in both regimes; consumer `softmax` and `log_softmax` always produce all-`NaN` rows in both regimes.
- **[Risk] `float16`/`bfloat16` NaN sign/payload canonicalization:** Inherited open limitation tracked on bead `ddu`; all non-NaN and NaN-presence results match eager CUDA and Triton.
