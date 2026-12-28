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

This change **moves toward** [`docs/architecture.md`](../../../docs/architecture.md): all physical realization (`Monoid::FMax`, `OnlineSoftmaxPair<E, N>`, `ReduceOperation::FMax`, `ReduceItemKind::{OnlineSoftmaxReduce, OnlineSoftmaxCombine}`, vector-max accumulation, and register/shared-memory accounting) lives in `sources/cubecl` and `sources/cubek` without adding a backend plan catalog.

## Goals / Non-Goals

**Goals:**
- Support `ops.fmaximum`, `fmax`, and both 1-operand and 2-operand `online_softmax_reduce` end-to-end across Inductor, schema-3 descriptors, CubeK `COMPOSED_REDUCE`, CubeK `FUSED_REDUCE` (`fmax`), and the native cooperative emitter (masked split Stage-0, strided columns, indirect reductions, mixed accumulators).
- Enable Inductor's `post_grad` `prepare_softmax_online` rewrite for CubeCL CUDA backends while honoring `config.online_softmax = False`.
- Enforce exact, topology-invariant algebraic contracts for both `fmax` (NaN identity) and `online_softmax_reduce` (unified raw `(max, sum)` truth table across scalar, vector-max, pairwise, cooperative, and split merges).
- Achieve Triton-floor accuracy (component-aware comparison, forward + backward, probability-mass conservation, small nonzero probabilities, independent `float64`/`decimal.Decimal` references) and dual-GPU RTX 3080/3090 kernel timing parity or better — eliminating the 3rd DRAM read pass on streaming rows and 2 extra kernels on split rows.
- Preserve byte-identical output on the 336-case Stage 5 structural manifest (`0` diffs).

**Non-Goals:**
- Reusing `cubecl-tile::ops::softmax::OnlineSoftmax<E>` (2D FlashAttention score-block operator) for 1D Inductor reductions; documented below under Decisions.
- Supporting `fmax` or `online_softmax_reduce` on integer, `bool`, or FP8 dtypes (floating-point only; refused cleanly).
- Changing `INPLACE_BUFFERS` inside `COMPOSED_REDUCE` (tracked separately on bead `7gp`) or tuning unrelated multi-row persistent block heuristics (tracked on `4z8.40`).

## Decisions

### 1. Enable `prepare_softmax_extra_check` in the pinned Inductor overlay
- **Choice:** Patch `torch/_inductor/fx_passes/post_grad.py::prepare_softmax_extra_check` in `cubecl_torch/inductor/overlay.py` so `device_type == "cuda"` accepts `config.cuda_backend == "triton" or str(config.cuda_backend).startswith("cubecl_torch_")` (still gated by `config.online_softmax`).
- **Why:** `post_grad.py:884` registers `prepare_softmax_extra_check` by direct function reference inside `register_replacement(...)` during lazy pattern initialization. Patching `post_grad.py` in the overlay avoids fragile import-order/init-time monkeypatching and matches how `overlay.py` already handles `choices.py`, `ir.py`, and `scheduler.py`.
- **Alternative considered:** Runtime monkeypatching inside `backend.py`. Rejected because if `post_grad_patterns` initializes before `_compile`, replacing the module attribute does not update the already-captured `extra_check` callback inside `PatternMatcherPass`.

### 2. `Monoid::FMax` uses `NaN` as its exact algebraic identity (resolves F01)
- **Measured Triton behavior (pinned PyTorch 2.14.1 / Triton 3.8.0):**
  - On power-of-two persistent rows (`D = 8, 128`, no padding), Triton's `fmax` returns `NaN` for `all_nan` and `1.0` for `one_nan`.
  - On ragged persistent rows (`D = 13`), Inductor masks out-of-bounds lanes with `default_value("fmax") = -inf`; because `fmaxf(-inf, NaN) == -inf`, Triton returns `-inf` for `all_nan` (a padding artifact that happens to be hidden by `x - (-inf) = NaN` inside `softmax`).
- **Choice:** Define `Monoid::FMax` (float-only) with combine `FMaxOp` (`max(a, b)` = CUDA `fmaxf`/`fmax`, IEEE `maxNum`) and identity **`NaN`** (`E::cast_from(f32::NAN)`) across `cubecl-tile` (`Monoid::identity`, `Carrier::combine`, `Carrier::across` via `plane_max`), `cubek-reduce` (`ReduceOperation::FMax`, declining non-float accumulators with `Decline::Unserved`), and `cubecl_torch/native` (`CombinerKind::FMax`).
- **Why:** `NaN` is the unique exact two-sided algebraic identity of IEEE `maxNum` (`fmaxf(NaN, x) == x` for every finite `x`, `-inf`, `+inf`, `-0.0`, `+0.0`, and `fmaxf(NaN, NaN) == NaN`). Initializing private accumulators, ragged tail padding, inactive warp lanes, and shared-memory slots to `NaN` ensures every topology (`Unit`, `CubeGroups`, `Plane`, `Cube`, native emitter) agrees 100%, returns `NaN` for all-`NaN` rows at every length (improving cleanly over Triton's ragged `-inf` artifact), preserves `-inf` and `-0.0` exactly, and costs zero extra instructions or validity flags.
- **Alternative considered:** Identity `-inf` (contradicts `all_nan -> NaN` on ragged shapes and private-accumulator initialization) or validity-bit wrapper (unnecessary register/instruction overhead when `NaN` is already the native mathematical identity of `FMaxOp`).

### 3. `OnlineSoftmaxPair<E, N>` algebraic contract and raw `(max, sum)` truth table (resolves F02)
- **Measured Triton raw `(max, sum)` truth table** (pinned `prepare_softmax_online` at `D = 2048, 2049, 65539` — verified identical across unsplit even, unsplit ragged, and ragged split):
  | Row class (length `D >= 1`) | Raw `max` | Raw `sum` |
  | --- | --- | --- |
  | Finite (all `v`) | `v` | `D` |
  | All `NaN` or any `NaN` | `NaN` | `NaN` |
  | Any `+inf` (`[+inf]`, `[+inf, 1]`, `[+inf, -inf]`) | `+inf` | `NaN` |
  | All `-inf` | `-inf` | `D` |
  | Mixed finite + `-inf` (causal mask) | `max(finite)` | `sum(exp(finite - max))` |
  | All `-0.0` | `-0.0` | `D` |
  | Mixed `-0.0` and `+0.0` | `+0.0` | `D` |
- **Carrier invariant (`sources/cubecl/crates/cubecl-tile/src/algebra/online_softmax.rs`):**
  - Every non-empty `OnlineSoftmaxPair(m, s)` maintains: whenever `m` is `NaN` or `+inf`, `s` is already `NaN`.
  - **`identity()`:** `(-inf, 0.0)` (the unique empty partial).
  - **`single(x)`:** `(x, select(x == -inf, 1.0, 1.0 + (x - x)))` — produces `(x, 1.0)` for finite `x`, `(-inf, 1.0)` for `-inf`, `(+inf, NaN)` for `+inf`, and `(NaN, NaN)` for `NaN` (mirroring `Welford::single`'s `m2 = x - x` invariant!).
  - **`from_partial(m, s)`** (for 2-operand `OnlineSoftmaxCombine` inputs, e.g., Stage-0 `(x, 1.0)` or masked `(-inf, 0.0)` and Stage-1 `(partial_max, partial_sum)`): `(m, select(m == -inf, s, s + (m - m)))` — preserves empty `(-inf, 0.0)`, valid `(-inf, count)`, and finite `(m, s)` unchanged while immediately normalizing `(+inf, s)` → `(+inf, NaN)` and `(NaN, s)` → `(NaN, NaN)`.
  - **`combine(lhs, rhs)`:** Guards `lhs_empty = (lhs.max == -inf) & (lhs.sum == 0.0)` and `rhs_empty = (rhs.max == -inf) & (rhs.sum == 0.0)` as exact two-sided identities; when both are non-empty, computes `out_max = FMaxNanOp(lhs.max, rhs.max)`, `lhs_scale = select(out_max == -inf, 1.0, exp(lhs.max - out_max))`, `rhs_scale = select(out_max == -inf, 1.0, exp(rhs.max - out_max))`, `out_sum = lhs.sum * lhs_scale + rhs.sum * rhs_scale`.
  - **Two-phase `reduce_lanes`, `across` (`Plane`/`Group`), and `Cube` plane-0 shared merge:** Compute `m_all = max_nan(m)`, `delta = select(m_all == -inf, 0.0, m - m_all)`, `s_all = sum(s * exp(delta))`, broadcast `(m_all, s_all)` from lane 0 (**1 `exp` per lane/unit/plane** instead of `2 * log2(W)`).
  - **Agreement proof:** Because `single` and `from_partial` already establish `s == NaN` for any active `+inf` or `NaN`, combining one valid `(+inf, NaN)` or `(NaN, NaN)` partial with empty `(-inf, 0.0)` partials produces **`(+inf, NaN)`** / **`(NaN, NaN)`** identically across `single`, scalar/vector-max accumulation, pairwise `combine`, two-phase `reduce_lanes`/`across`/`Cube`, and split stages — zero discrepancy between topologies!
- **Vector-max accumulation inside CubeK (`OnlineSoftmaxPair::accumulate_vector` / `accumulate_partial_vector`):**
  - Inside CubeK's `Streaming` and `HeldRow` loops over `Vector<E, N>` (`N = 4` f32, `N = 8` bf16, `N = 2` f64), keep scalar `(acc_max, acc_sum)` per chain instead of `N`-wide vector state and fold each loaded vector in one vector-max step:
    - `line_max = Monoid::reduce(x_vec, N, Monoid::Max)` (NaN-propagating)
    - `new_max = FMaxNanOp(acc_max, line_max)`
    - `acc_scale = select(new_max == -inf, 1.0, exp(acc_max - new_max))` (**1 scalar `exp` per vector!**)
    - `line_terms = select(new_max == -inf, 1.0, exp(x_vec - new_max))` (or `s_vec * select(...)` for 2-operand `OnlineSoftmaxCombine`)
    - `acc_sum = acc_sum * acc_scale + Monoid::reduce(line_terms, N, Monoid::Sum)`, `acc_max = new_max`
  - **Why:** Amortizes `exp` calls from `2 * N` down to **`N + 1`** per vector (`1.25` per f32 element, `1.125` per bf16 element), shrinks accumulator register state from `2 * N` to **2 scalar registers per chain** (avoiding register pressure on `N = 8` bf16), keeps scheduling 100% inside CubeK (`cubek-microkernel::compose`), and obeys the exact same special-value truth table on every case (including empty `(-inf, 0.0)` lanes, `+inf`, `NaN`, and all-`-inf`)!
- **Why not `cubecl-tile::ops::softmax::OnlineSoftmax<E>` (CubeK-first check):** Audited `sources/cubecl/crates/cubecl-tile/src/ops/softmax/{online,accumulator}.rs`. That op is a 2D FlashAttention tile-block operator bound to `Tile`/`DimensionSlices`, `E::min_value()` floors, and `exp2` fast paths — incompatible with CubeK's 1D row-reduction `ComposeProgram` and IEEE `-inf`/NaN/`exp` contracts. Placing `OnlineSoftmaxPair<E, N>` in `cubecl-tile::algebra` alongside `Welford<E, N>` and `Indexed<E, N>` reuses the exact carrier mechanism across all 4 ownership topologies and prepared launches.

### 4. Persistent two-pass lowering vs coupled online softmax in `codegen.py`
- **Choice:** Mirror `codegen.py`'s existing `welford_two_pass` and Triton's `triton.py:5598`:
  - When `reduction_type == "online_softmax_reduce"` receives a **1-operand** `value` (not a 2-tuple) AND `dtype == src_dtype in (torch.float32, torch.float64)` AND `InductorChoices.should_use_persistent_reduction(self.features, False)` is True, lower via `prepare_softmax_twopass_fallback(dtype, value)` (`vmax = fmax(value); vsum = sum(exp(value - vmax))`).
  - Otherwise (non-persistent streaming 1-operand rows, OR any 2-operand tuple `(m, s)` from split Stage-0 / Stage-1), emit a schema-3 `"online_softmax_reduce"` op with `components=2` (`(max, sum)`), `args` length 1 or 2.
- **Rule classification (`docs/architecture.md`):** `Triton-parity` heuristic mirroring `welford_two_pass`; deletion criterion is when CubeK `HeldRow` itself can lower a 1-arg online softmax item to a two-pass register schedule without extra exponentials.
- **Why:** On register-held persistent rows (`D <= 1024`), `HeldRow` loads `x` once; running `fmax` + `sum` in registers computes **1 `exp` per element** (shared with the softmax epilogue via CSE) instead of online rescaling. On long streaming rows (`D >= 2048`), coupled `online_softmax_reduce` eliminates the 3rd DRAM pass (`max`, `sum`, epilogue → `online`, epilogue).

### 5. Schema-3 descriptor representation, component-aware comparison, and empty-tensor boundary
- **Schema-3 descriptor:** Keep Inductor's single reduction type name `"online_softmax_reduce"` (`"args": [x]` for 1-operand, `"args": [m, s]` for 2-operand; `"accumulator_dtype"` in `{"float32", "float64"}`; `"dtype"` == `"accumulator_dtype"`; `reduction_component` indices `0` = `max` and `1` = `sum` with `dtype == accumulator_dtype`).
- **Rust mapping:**
  - `native/bridge/src/composed/dag.rs`: `("online_softmax_reduce", 1)` → `ReduceItemSpec::online_softmax_reduce()`; `("online_softmax_reduce", 2)` → `ReduceItemSpec::online_softmax_combine()`.
  - `native/src/reduction/combiner.rs`: `("online_softmax_reduce", 1)` → `CombinerKind::OnlineSoftmaxReduce`; `("online_softmax_reduce", 2)` → `CombinerKind::OnlineSoftmaxCombine` (identical truth table, `single`/`from_partial`, exact `(-inf, 0.0)` identity, and two-phase plane/shared merge for masked split Stage-0, strided column `dim=0`, indirect reductions, and mixed accumulators).
- **Component-aware numerical comparison (`reduction_predicates.py` & `compare.py`):**
  - Direct `fmax` output and direct `online_softmax_reduce` component `0` (`max`) are classified as **exact** outputs (matching eager/Triton bit-for-bit, modulo `ddu` half-NaN canonicalization).
  - Direct `online_softmax_reduce` component `1` (`sum`) is an **approximate non-negative normalization sum** (relative/ulp tolerance against high-precision reference / Triton; explicitly excluded from FP32 `sum`'s coarse cancellation guard because all terms `exp(x - max) >= 0` are non-negative).
  - Computed consumers (`softmax`, `log_softmax`, backward gradients) use standard elementwise tolerances without leaking into FP32 `sum`'s coarse guard or Welford's loose scale guard.
- **Empty reduction vs empty graph boundary:**
  - Graph-level `F.softmax(torch.empty(4, 0, device="cuda"), dim=-1)` and `F.log_softmax(torch.empty(4, 0, device="cuda"), dim=-1)` remain valid PyTorch operations returning an empty `(4, 0)` tensor (no non-empty reduction kernel launched).
  - Dynamic or hand-authored schema-3 descriptors launching `"fmax"` or `"online_softmax_reduce"` with `reduction_extent == 0` are refused at launch validation with a range error (same as `max`/`min`/`arg*`/`welford_*`).

### 6. `COMPOSED_REDUCE` register & shared-memory accounting and portability
- `OnlineSoftmaxReduce` (`input_arity = 1`, `accumulator_state_arity = 2`, `result_arity = 2`, `index_arity = 0`) and `OnlineSoftmaxCombine` (`input_arity = 2`, `accumulator_state_arity = 2`, `result_arity = 2`, `index_arity = 0`) plug directly into `ComposeCandidate`, `estimate_prepared`, `select_by_rule`, and prepared launches across all 4 topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`), `HeldRow` + `Streaming`, and `GroupReduce::{Shuffles, Halving}`.
- With vector-max scalar accumulation, per-chain state is only `2` scalars (`max`, `sum`) rather than `2 * N` vector lanes, keeping register pressure low for 16-plane streaming cubes (`8`-plane for `f64`).
- Cross-backend portability: `Monoid::FMax` (`FMaxOp`, `plane_max`, `NaN` identity) and `OnlineSoftmaxPair<E, N>` (`FMaxNanOp`, `ExpOp`, `SelectOp`, `Carrier::across`, `GroupReduce::Halving`) use portable CubeCL/CubeK IR with zero CUDA-only PTX. Non-CUDA targets (`cubecl-wgpu`, `cubecl-cpu`, `hip-probe`, `llvm`) are compile-checked; CUDA 13.0 on RTX 3080/3090 is the hardware-qualified target.

## Risks / Trade-offs

- **[Risk] CUDA `fmaxf(NaN, -0.0f)` / `fmax(NaN, -0.0)` signed-zero preservation:** `Monoid::FMax` relies on `FMaxOp` returning `-0.0` when combining `NaN` with `-0.0`.
  → **Mitigation:** Verify bit-exact `-0.0` preservation on GPU in Checkpoint 1 `cubecl-tile` unit tests for both `f32` and `f64` (and `f16`/`bf16` widened to `f32`).
- **[Risk] `fmax` direct output differs from Triton on ragged all-`NaN` rows (`D = 13`):** With `NaN` identity, our `fmax` returns `NaN` on ragged all-`NaN` rows whereas Triton returns `-inf` (its `-inf` mask-fill artifact).
  → **Mitigation:** Strictly better than Triton per our numerical policy (no speed cost, topology-invariant); `softmax` and `log_softmax` consumers produce all `NaN` in both backends.
- **[Risk] Existing tests asserting `fmax`/`online_softmax_reduce` are unadmitted or asserting `amax`+`sum` descriptors:** `test_reduction_extrema.py`, `test_composed_reduce_legality.py`, `composed/tests/mod.rs`, `test_wide_workgroups.py`, and `test_multi_reduction_compose.py`.
  → **Mitigation:** Update negative-admission fixtures to still-unadmitted ops (`dot`, `mean`, invalid dtypes), confirm dynamic `HeldRow <-> Streaming` softmax tests pass, and verify `manifest_check` stays `336/336 PASS` (`0` diffs).
- **[Risk] `float16`/`bfloat16` NaN sign/payload canonicalization:** Inherited open limitation tracked on bead `ddu`; all non-NaN and NaN-presence results match eager CUDA and Triton.
