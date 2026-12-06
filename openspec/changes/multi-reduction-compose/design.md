# Design

## Context

See `proposal.md` for motivation and scope. Milestone 1 (`composed-reduction-bridge`, archived
`2026-12-06`) established:

- `SemanticStageDag` in `cubecl_torch/native/bridge/src/composed.rs`, which already computes
  multi-barrier depths (`barrier_count = K`, `per_element_ops[0..=K]`, `barriers[0..K]`,
  `per_outer_ops[0..K]`) but restricts lowering/liveness to `K == 1`, `barriers[0].len() == 1`,
  `Sum`, and `reduction_stores.len() >= 1`.
- Fixed 3-trait CubeK compose hooks (`ComposeStage0`, `ComposeOuterStage`, `ComposeStage1`) in
  `sources/cubek/crates/cubek-microkernel/src/compose/traits.rs` and four cooperative ownership
  microkernels (`Unit`, `CubeGroups`, `Plane`, `Cube`) in `HeldRow` and `Streaming` modes.
- CubeCL's `cubecl-tile::algebra::{Monoid, Carrier}` already providing NaN-preserving `Sum`,
  `Prod`, `Max`, `Min` with descending butterfly XOR warp shuffles (`polyfills.rs`, `carrier.rs`),
  and `cubecl_ir::dialect::math::LogOp` already lowered to CUDA/Metal/WGSL in `cubecl-cpp`.
- Inductor's `welford_two_pass` in `cubecl_torch/inductor/codegen.py` already emitting explicit
  `div_rn` (`FDivRnOp` in `semantic.rs`, already supported by `replay.rs`) for persistent
  LayerNorm and `var_mean`.

Empirical capture of real Inductor schema-3 descriptors (`cuda:1`) showed four distinct patterns
among target multi-reduction workloads:

| Pattern | Captured Inductor workloads | `K` | Items/barrier | Stores (`outer`/`red`) | Layout |
| --- | --- | ---: | --- | --- | --- |
| Dependent barriers | `softmax_fwd`, `log_softmax_fwd`, `layernorm_fwd (D <= 1024)`, `two_pass_zscore` | 2 | `[max],[sum]` or `[sum],[sum]` | `0–2` / `1` | Contiguous row |
| Dependent, outer-only | `var_mean (D <= 1024)`, `logsumexp` | 2 | `[sum],[sum]` or `[max],[sum]` | `1–2` / `0` | Contiguous row |
| Independent parallel | `layernorm_bwd K3 (dx)`, `minmax_norm`, `two_sum_stats`, `dual_norm` | 1 | `[sum,sum]` or `[min,max]` | `0` / `1` | Contiguous row |
| Mixed + outer-only | `cosine_similarity` | 2 | `B0: [sum,sum]`, `B1: [sum]` | `1` / `0` | Contiguous row |
| Strided column (refused in 2A) | `layernorm_bwd K1 (dw+db)` | 1 | `[sum,sum]` | `2` / `0` | Strided col (`stride=1024`, `floor_div`/`mod`) |
| Coupled Welford (2B) | `layernorm_fwd (D >= 1280)`, `var_mean (D >= 4096)`, `native_group_norm K0/K1` | 1 | `[welford_reduce]` / `[welford_combine]` | `0–3` / `0–1` | Contiguous row |

## Goals / Non-Goals

**Goals:**
- Define a single barrier-indexed `ComposeProgram` contract in `sources/cubek` that supports
  `K >= 1` barriers, `M_k >= 1` reduction items per barrier, scalar monoids (`Sum`, `Mean`, `Prod`,
  `Max`, `Min`) now, and coupled multi-value accumulators + result projections (Welford in 2B)
  without an interface redesign.
- Preserve Milestone 1 single-reduction coverage and performance parity throughout the migration.
- Expose cross-barrier value lifetimes and retention/slot-reuse/recomputation alternatives to CubeK
  so physical realization choices live in CubeK rather than growing bridge-local heuristics.
- Add generic `log` support through the shared semantic op vocabulary with op-level tests.
- Validate via a minimal end-to-end vertical slice first, then expand ownership families and
  qualify on both RTX 3080 and RTX 3090 against Inductor+Triton before default admission.

**Non-Goals:**
- Implementing coupled `Welford` / `WelfordCombine` arithmetic or retiring `welford_catalog()` (2B).
- Full hybrid per-value held+streaming optimizer (`zah.13`), non-selected streaming accuracy
  (`zah.14`), explicit CubeCL IR loop-unrolling attribute (`zah.15`), warm host cost (`17v`), or
  plain/fused cold first-call (`zah.11`).
- Strided-column multi-reduction execution (`layernorm_bwd K1`), masked/indirect reductions
  (`cross_entropy`), or multi-dim unflattened reductions (`4z8.7`, `4z8.22`).

## Decisions

### 1. Generalized `ComposeProgram` contract (coupled-ready from day one)

**Decision:** Replace the fixed `ComposeStage0` / `ComposeOuterStage` / `ComposeStage1` trait trio
in `cubek-microkernel::compose` with a single barrier-indexed `ComposeProgram` trait paired with
comptime `BarrierPlan` / `ReduceItemSpec` metadata:

```text
  ComposeSpec (comptime metadata passed to CubeK):
    barriers: Vec<BarrierSpec>          // length K >= 1
      items: Vec<ReduceItemSpec>        // length M_k >= 1
        kind: ReduceItemKind            // 2A: Scalar(ReduceOperation)
                                        // 2B: Coupled(WelfordReduce | WelfordCombine)
        input_arity: usize              // 1 for Scalar / WelfordReduce; 3 for WelfordCombine
        result_arity: usize             // 1 for Scalar; 3 for Welford (mean, m2, weight)
      outer_live_words: usize           // u32 broadcast words produced by PerOuter(k)
    has_final_element_stage: bool       // false for outer-only compositions
    held_slots: Vec<HeldSlotSpec>       // per-slot byte width & storage dtype (after slot reuse)
```

```text
  #[cube]
  pub trait ComposeProgram: Send + Sync + 'static {
      type Arg: LaunchArg;
      type Held: HeldLineFamily;

      fn empty_held<N: Size>(arg: &Self::Arg) -> Self::Held::Line<N>;

      /// Evaluates PerElement(barrier) at (row, line) in HeldRow mode:
      /// reads prior retained slots & outer_words, mutates held in-place
      /// (enabling dead-slot reuse across barriers), and appends M_k item
      /// operand vectors into `reduced_inputs` (flat Sequence<Vector<Acc, N>>).
      fn eval_barrier_held<Acc: Numeric, N: Size>(
          arg: &Self::Arg,
          row: usize,
          line: usize,
          held: &mut Self::Held::Line<N>,
          outer_words: &Sequence<u32>,
          reduced_inputs: &mut Sequence<Vector<Acc, N>>,
          #[comptime] barrier: usize,
      );

      /// Streaming counterpart: reloads/recomputes live values without `held`.
      fn eval_barrier_streaming<Acc: Numeric, N: Size>(
          arg: &Self::Arg,
          row: usize,
          line: usize,
          outer_words: &Sequence<u32>,
          reduced_inputs: &mut Sequence<Vector<Acc, N>>,
          #[comptime] barrier: usize,
      );

      /// Runs once on row leader after Barrier(barrier) completes.
      /// `reduced_results` is a flat Sequence<Acc> laid out by each item's
      /// `result_arity` (1 scalar per Scalar item; 3 projected components for
      /// future Welford items), so `reduction_component(item, idx)` indexes
      /// directly into `reduced_results[offset + idx]`.
      fn eval_outer<Acc: Numeric>(
          arg: &mut Self::Arg,
          row: usize,
          reduced_results: &Sequence<Acc>,
          outer_words: &mut Sequence<u32>,
          #[comptime] barrier: usize,
      );

      /// Optional final PerElement(K) consumer stage (called only if
      /// `has_final_element_stage`).
      fn eval_final_held<N: Size>(...);
      fn eval_final_streaming<N: Size>(...);
  }
```

**Rationale:**
- **Zero trait explosion:** `#[unroll] for k in 0..K` in CubeK's microkernels drives arbitrary
  `K >= 1` barriers and `M_k >= 1` items per barrier through one trait.
- **Zero redesign for Milestone 2B (Welford):** `input_arity` / `result_arity` and flat
  `Sequence<Vector<Acc, N>>` / `Sequence<Acc>` result projections already model 3-component
  `(mean, m2, weight)` states and `reduction_component` projections. Adding `Welford` in 2B only
  adds a `ReduceItemKind` variant and its accumulator combine/shuffle helper inside CubeK's
  barrier reducer—`ComposeProgram` itself does not change.
- **Clean Milestone 1 compatibility:** Milestone 1's `K = 1, M_0 = 1, Sum` kernels lower directly
  through the exact same `ComposeProgram` path (and existing `cubek-reduce` Rust unit tests can
  either adapt to `ComposeProgram` or use a thin adapter for 1-barrier callers).

**Alternatives considered:**
- *Fixed 2-barrier hook set (`ComposeStage0/1/2` + `Outer0/1`):* Rejected—breaks immediately on
  `K = 3` or parallel `M_k > 1` reductions and duplicates microkernel boilerplate.
- *Burn's `Sequence<ReduceFuseBlock>` with separate kernels per reduction:* Rejected—forces
  multiple global-memory round trips and only covers `UnitRoutine` without parallel-in-pass items.

### 2. Shared traversal & synchronization as physical realization choices

**Decision:** `SemanticStageDag` expresses pure dataflow (which reductions are independent at
barrier `k`, which depend on barrier `k - 1`, and which SSA values are live across each cut). It
does **not** prescribe that all reductions in a barrier or across barriers must execute in one
loop or one kernel.

- In Milestone 2A, CubeK's cooperative single-kernel microkernels (`Unit`, `CubeGroups`, `Plane`,
  `Cube`) realize:
  - All `M_k` independent items at Barrier `k` in **one shared per-element traversal** and **one
    shared synchronization** (single `Shared<[Acc]>` slab of `planes * sum(result_arity)` + one
    `sync_cube()` in `Cube`; warp shuffles with 0 `sync_cube()` in `Plane` and sub-plane
    `CubeGroups`).
  - Sequential barriers `0..K` inside one kernel via `#[unroll] for k in 0..K`.
- CubeK's `ComposeRoutineProblem` / `ComposeCandidate` boundary remains opaque and extensible so
  future realizations (e.g., independently scheduled parallel reductions when register pressure is
  high, or multi-launch split realizations for giant extents / strided columns) can be added as
  new `ComposeCandidate` variants without changing `SemanticStageDag` or Python admission.

### 3. Multi-barrier liveness & ecosystem-owned physical retention boundary

**Decision:** Generalize `SemanticStageDag` liveness from a single `(0 -> 1)` cut to per-barrier
cuts `element_live[k]` (`k in 0..K`) and `outer_live[k]` (`k in 0..K`), where each `LiveValue`
records its lifetime span `[def_stage, last_use_stage]`, storage dtype/width, and whether it is a
direct buffer load or cheap pure recomputation (e.g., `mul(a, b)` feeding an FMA consumer, or
`div`/`mul` by a non-zero constant—explicitly **excluding** `div_rn` from peeling so exact
nearest-even rounding is never altered).

- **Dead-slot reuse in `HeldRow`:** Pass `&mut Self::Held::Line<N>` into `eval_barrier_held`.
  Using interval-graph slot coloring over `[def_stage, last_use_stage]` (given as physical slot
  plan metadata), a value that dies at stage `k` frees its physical register slot for a value born
  at stage `k` (e.g., in Softmax `x` lives `[0, 1]` and `e = exp(x - m)` lives `[1, 2]`, so both
  occupy the **same** 1 `f32` register slot—peak `4 B/elem` instead of `8 B/elem`, avoiding
  recomputing `exp()`!).
- **Ecosystem policy boundary:** Expose a structured `RetentionSummary` (per-barrier live sets,
  slot-reused peak bytes, raw load-only reload cost, recomputable intermediate cost, outer-live
  broadcast word counts) into `ComposeWorkItem` in `sources/cubek` so CubeK decides `HeldRow` vs
  `Streaming` (and future hybrid retention in `zah.13` can choose per-value policies directly from
  the same semantic description). In 2A, CubeK's selection chooses between full `HeldRow` (with
  dead-slot reuse) and full `Streaming` (reloading inputs + recomputing intermediates per barrier),
  plus FMA-preserving peeling of cheap non-`div_rn` ops.

### 4. Generalized layout agreement for outer-only compositions

**Decision:** Generalize `composed::extract_operand_layout` and Python `legality.py` so layout
validation no longer assumes `reduction_stores` is non-empty:

- Require **all** full-domain loads (`index_uses_reduction` and `index_uses_linear`, or 1D
  reduction loads when `outer == 1`) and all reduction-scope stores (when present) to agree on
  `(outer_extent, reduction_extent, outer_stride, reduction_stride)` with contiguous reduction
  stride (`reduction_stride == 1`) and supported outer-broadcast / reduction-broadcast loads.
- Outer-only stores (`iteration_scope == "outer"`) validate outer-domain bounds and contiguity
  independently of `reduction_stores`.
- **Verified workload layout classification:**
  - *Admitted in 2A (contiguous row):* `softmax_fwd`, `log_softmax_fwd`, `logsumexp`,
    `layernorm_fwd (D <= 1024)`, `layernorm_bwd K3 (dx)`, `minmax_norm`, `two_sum_stats`,
    `dual_norm`, `two_pass_zscore`, `cosine_sim`, `var_mean (D <= 1024)`, plus all Milestone 1
    workloads (`rmsnorm_fwd`/`dx`, `softmax_bwd`, `row_center`, `l2_norm`, `gated_rms`,
    `multi_output`, `mixed_dtype`, `high_live*`).
  - *Refused with named layout reason in 2A:* `layernorm_bwd K1` (`dw+db` split stage 1:
    non-contiguous reduction stride `1024` + `floor_div`/`mod` outer index) → refuses cleanly with
    `"non-contiguous reduction layout"`, preserving native `independent_planes` fallback.

### 5. Explicit numerical semantics & generic `log` op

**Decision:**
- **`div_rn` preservation:** Never peel or fold `div_rn` across outer-live boundaries into
  multiply-by-reciprocal (`1/N`); broadcast the exact `div_rn(sum, N)` result so constant rows in
  two-pass `layer_norm` / `var_mean` keep exact zero variance (matching Triton's `welford_two_pass`
  contract in `float-arithmetic`).
- **NaN-preserving `Max`/`Min`:** Reuse `cubecl-tile`'s `Monoid::Max` / `Monoid::Min` (`FMaxNanOp`,
  `FMinNanOp`, `plane_keeping_nan`, and descending butterfly XOR `across_group`). Verify per-line
  scalar folding in `held_pass1` and `streaming_*_pass1` preserves `-inf`/`+inf` identities and
  `NaN` propagation across all `N` and `exact_multiple` settings.
- **Generic `log` op:** Add `"log"` to `cubecl_torch/inductor/admission.py` (`ARITHMETIC` unary
  float rule) and `cubecl_torch/native/src/semantic.rs` (`("log", 1, FLOAT, None)` +
  `"log" => unary!(LogOp)`). Test `log` as an ordinary float-arithmetic op (pointwise special
  values, subnormals, `f32`/`f16`/`bf16`, integer rejection, fused reduction) independently of
  Softmax/LogSumExp.

### 6. Staged vertical slice & native-plan retirement hypothesis

**Decision:**
- **Vertical slice first:** Implement `ComposeProgram` + multi-barrier `Cube` ownership (`CubeHeld`
  + `CubeStreaming`) + generalized `SemanticStageDag` first, keeping all Milestone 1 tests green
  and verifying end-to-end exactness on `softmax_fwd`, `layernorm_fwd (D <= 1024)`,
  `layernorm_bwd K3`, `minmax_norm`, `cosine_sim`, and `logsumexp` before expanding `Unit`,
  `CubeGroups`, and `Plane` ownership microkernels and zero-tuning `select.rs` rules.
- **Native-plan retirement hypothesis (no deletions in 2A):**
  - *Hypothesis after 2A:* Contiguous-row single- and multi-reduction non-Welford scalar kernels
    move from the 24 legacy reduction plans in `plan.catalog()` to CubeK.
  - *Hypothesis after 2B:* Coupled Welford kernels move from the 11 `welford_catalog()` plans to
    CubeK, making `welford_catalog()` eligible for retirement.
  - *Retained until separately covered & verified:* Legacy plans covering masked reductions,
    non-contiguous strided-column multi-reductions (`layernorm_bwd K1`), indirect reductions, and
    pointwise/column plans remain intact; no native plan is deleted until complete coverage and
    dual-GPU qualification verify zero regressions.

## Risks / Trade-offs

- **[Register pressure with `M_k > 1` parallel accumulators in Pass 1]** → Mitigation: Per-line
  scalar lane folding (already proven in Milestone 1) keeps each reduction item to `<= 4` scalar
  accumulators (or `2` when `M_k >= 2` in streaming); `ComposeHeldShape::fit_with_storage` accounts
  for both dead-slot-reused `HeldRow` slots AND `M_k` accumulator registers + `outer_live_words`
  before admitting `HeldRow`, falling back cleanly to `Streaming` with 0 spills.
- **[Shared memory size with `M_k > 1` items in `Cube` / `Halving`]** → Mitigation: Size the
  shared reduction slab dynamically by `planes * max_k(sum_items_k(result_arity))` and
  `max_k(outer_live_words_k)` so one allocation is reused across all barriers `0..K`.
- **[`#pragma unroll 1` interaction with `K >= 2` streaming loops]** → Mitigation: Check generated
  CUDA/PTX and `ncu` local-memory spill sectors on long streaming `softmax_fwd` (`256×16384`) and
  `two_pass_zscore` (`256×16384`) early; existing `is_multipass_streaming_loop` already fires for
  `>= 2` memory-touching `RangeLoopOp`s (and explicit IR unroll policy stays tracked on `zah.15`).
- **[`log` accuracy on `f32`/`f16`/`bf16` vs Triton's `tl.log`]** → Mitigation: Verify CUDA NVRTC
  `logf` vs Triton `tl.log` (standard IEEE `logf` vs `__logf` fast-math) in op-level tests before
  enabling `log_softmax` / `logsumexp` band runs.
- **[Default admission regression on Milestone 1 or legacy workloads]** → Mitigation: Keep
  Milestone 2A multi-reduction admission gated behind experimental pinning until Section 4 dual-GPU
  qualification passes on both RTX 3080 and RTX 3090, while keeping Milestone 1 default admission
  intact and continuously tested.

## Migration Plan

1. Add generic `log` op through `admission.py` + `semantic.rs` with op-level tests (`float-arithmetic`).
2. Generalize `sources/cubek` (`ComposeProgram`, `BarrierSpec`, `ReduceItemSpec`) and land the
   vertical slice (`CubeHeld` + `CubeStreaming`) preserving all Milestone 1 tests.
3. Expand `Unit`, `CubeGroups`, and `Plane` ownership microkernels + `select.rs` rules for
   multi-barrier and parallel reductions.
4. Generalize `SemanticStageDag`, multi-barrier liveness/slot-reuse, outer-only layout validation,
   Python admission/legality, and reproducible captured Inductor descriptor fixtures (keeping new
   multi-reduction patterns behind explicit pinning until qualified).
5. Run full dual-GPU qualification (accuracy band vs Inductor+Triton, nonfinite checks including
   `Max`/`Min`/`log`/`div_rn`, dynamic transitions, fixed-clock `ncu` / CUPTI / cold first-call,
   Compute Sanitizer `memcheck`), fix demonstrated ecosystem gaps in `sources/`, enable default
   admission, and verify full quality gate + scoreboard + structural corpus manifest diff review.
