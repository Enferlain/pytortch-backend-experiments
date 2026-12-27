# Design

## Context

See `proposal.md` for motivation and scope. Live inspection of Inductor's `SchedulerNode` IR on
multi-dimensional reductions shows two distinct physical patterns behind the single admission gate
`len(reductions) > 1` (`cubecl_torch/inductor/admission.py:992`):

1. **Contiguous multi-axis reductions** (e.g., `F.layer_norm(x, (H, W))` with `ranges=[N, C], reductions=[H, W]`, or `F.group_norm` forward with `ranges=[N, G], reductions=[C/G, H*W]`): once flattened into a single logical coordinate `r0_index` of extent `prod(reductions)`, adjacent stride-contiguous axes merge cleanly to a 1D contiguous physical reduction segment (`reduction = {"dims": [H*W], "strides": [1]}`).
2. **Non-contiguous multi-segment reductions** (e.g., Conv2d/GroupNorm/BatchNorm bias gradients `sum(dim=(0, 2, 3))` on `(N, C, H, W)` -> `ranges=[C], reductions=[N, H, W]`): flattening `r0_index in [0, N*H*W)` produces segmented modular indexing `H*W * linear + C*H*W * floor_div(r, H*W) + mod(r, H*W)` with physical layout `outer = {"dims": [C], "strides": [H*W]}` and `reduction = {"dims": [N, H*W], "strides": [C*H*W, 1]}`.
3. **Strided innermost reductions** (e.g., `sum(dim=(0, 1))` on `(N, C, H, W)` -> `(H, W)`): flattening produces `linear + H*W * r` (outer-coalesced column reduction with innermost reduction stride `H*W > 1`).

Currently:
- `admission.py:992` rejects all `len(reductions) > 1`, and `node_fallback.py:580,667` intercepts non-adjacent multi-dim reductions in Pass 1 (`_is_multidim_reduction`).
- `CubeCLScheduling.get_tiling_and_scores` already flattens `ranges` into `x` and `reductions` into `r0_`, and `CubeCLKernel._split_iteration_ranges` handles exact symbolic range splits.
- Native scalar reduction plans (`vector_width == 1`) already evaluate arbitrary `floor_div`/`mod` index expressions via `semantic::index`, while `reduction_coefficient` conservatively returns `None` for any `floor_div`/`mod` index (keeping native `vector_width > 1` plans safely off segmented indices).
- CubeK `COMPOSED_REDUCE` (`operand_layout.py:381`, `bridge_legality.py:349`, `runtime/validation.py:958`, `native/bridge/src/composed/semantic.rs:372`, and `sources/cubek/crates/cubek-reduce/src/compose/problem.rs`) currently assumes `len(reduction.dims) == 1` and checks only flat affine `reduction_coefficient == Some(1)` in `retention.rs:267` and `replay.rs:171`.

## Goals / Non-Goals

**Goals:**
- Retain schema-3's flattened logical reduction coordinate (`r0_`, `reduction_extent = prod(reductions)`) so all 336 recorded strict corpus descriptors remain byte-identical and single-operand `arg*` reductions preserve exact row-major logical indices automatically.
- Establish full native correctness across all admitted reduction types, dtypes, split reductions, dynamic shapes, and graceful mode **before** extending CubeK physical candidates and vectorization.
- Extend CubeK `COMPOSED_REDUCE` (CubeK `ComposeRoutineProblem`, bridge `ComposedBody`, Python `operand_layout.py` / `bridge_legality.py` / `runtime/validation.py`) to accept actual multi-dimensional physical reduction layouts whose innermost segment is contiguous (`strides[-1] == 1`).
- Prove vector load/store widths mathematically against **inner-segment extents, outer/segment strides, and pointer alignment** (both in CubeK `ElemAlignment` and in Rust `replay::emit_vector_line` / `composed/retention.rs`), never merely total reduction extent.
- Qualify multi-dim reductions against both eager PyTorch and Inductor+Triton (accuracy and dual-GPU timing on RTX 3080 and RTX 3090).

**Non-Goals:**
- Changing schema-3 descriptors to carry multiple physical reduction axes (`r0_`, `r1_`).
- Enabling `vector_width > 1` on the frozen native reduction catalog for multi-segment indices (native scalar plans provide universal correctness; CubeK `COMPOSED_REDUCE` provides vectorized execution).
- Supporting 2-tuple `(value, logical_index)` split `arg*` reductions, indirect reductions (`4z8.25`), or cooperative reductions (`4x9.16`).
- Extending legacy `CUBEK_REDUCE` or `FUSED_REDUCE` to multi-segment layouts (CubeK `COMPOSED_REDUCE` already supersedes them for generic multi-barrier/multi-dtype/fused reductions).

## Decisions

### 1. Retain Flattened Logical `r0_` in Schema 3 & Guarantee Row-Major Order for Indexed Reductions (F02)

- **Decision:** Keep `CubeCLScheduling.get_tiling_and_scores` flattening `ranges -> x` (`numel = prod(ranges)`) and `reductions -> r0_` (`reduction_extent = prod(reductions)`). Lift `len(reductions) > 1` in `admission.py` to `len(reductions) > MAX_RANK` and validate `sympy.prod(reductions)` encoding alongside `*ranges, *reductions, sympy.prod(ranges)`.
- **Explicit row-major guarantee for `arg*` reductions (F02):**
  - Live inspection of `.venv/python-deps/torch/_inductor/ir.py:5897` (`ComputedBuffer.simplify_and_reorder`) and `lowering.py:7272` proved a critical subtlety: when `is_triton(x)` is False (as on CubeCL without Triton), Inductor emits a single-operand `arg*` reduction (no 2-tuple `(value, logical_index)`), yet `ComputedBuffer.simplify_and_reorder` STILL calls `_apply_loop_reordering` on `reduce_vars`, permuting e.g. `x.transpose(0, 2)` from logical `[7, 5, 3]` to physical `[3, 5, 7]` — which would silently corrupt flattened `r0_index`!
  - Fix at the root cause in `cubecl_torch/inductor/overlay.py` (`ir.py:5897`): skip `_apply_loop_reordering` on `reduce_vars` (preserving `order = list(range(len(reduce_size)))`) whenever `self.get_reduction_type()` is in `ARG_REDUCTIONS` and `len(reduce_size) > 1`. Subsequent passes (`loop_body.py:230` `merge_loops` via `index_prevent_reordering`, `scheduler.py:7595` skipping reduction loop reordering, and `CubeCLScheduling` flattening left-to-right) strictly preserve row-major logical order, guaranteeing `r0_index == flat_row_major_logical_index` even on transposed/permuted tensors.
  - Retain existing `<= 1_048_576` extent limits, empty-reduction refusal, and refusal of 2-tuple `(value, logical_index)` / split `arg*` reductions.
- **Alternative considered:** Exposing `r0_, r1_, ...` multi-axis reduction loops in schema 3. Rejected because it would require duplicating loop-nest emission across every native and CubeK routine while giving no benefit over flattened logical `r0_` paired with real multi-dim physical layouts in `COMPOSED_REDUCE`.

### 2. Staged Delivery: Native Scalar Correctness First, Then CubeK Multi-Segment Layouts & Vectorization

- **Decision:** Implement and qualify in two distinct stages:
  1. **Stage 1 (Native scalar correctness & graceful mode):** Lift admission gate, apply the `ir.py` `arg*` row-major overlay fix, verify dynamic `_split_iteration_ranges` and split-reduction staging, remove Pass 1 `_is_multidim_reduction` from `node_fallback.py`, and explicitly force native scalar realizations (`tuning="baseline"`, `shared_tree_reduction_baseline`, `vector_width == 1`) during Stage 1 qualification across all admitted reduction types, dtypes, `arg*` logical indices with ties/distinct `NaN`s, GroupNorm fwd+bwd, and SDXL Conv2d bias gradients.
  2. **Stage 2 (CubeK `COMPOSED_REDUCE` multi-segment physical layouts & inner-segment-proven vectorization):** Extend CubeK `ComposeRoutineProblem`, bridge `ComposedBody`/`ProgramSpec`/`retention.rs`/`launch.rs`/`replay.rs`, and Python `operand_layout.py`/`bridge_legality.py`/`bridged.py`/`validation.py`.
- **Why:** Forcing native scalar realizations in Stage 1 cleanly isolates admission, range-splitting, split-reduction, and logical `arg*` index correctness from physical vectorization and CubeK layout lowering.

### 3. CubeK Multi-Axis `ComposeRoutineProblem` Contract & Consumer Audit (F03, `CubeK first`)

- **Decision:** Extend `sources/cubek/crates/cubek-reduce/src/compose/problem.rs` (`ComposeRoutineProblem`) directly with `stated_composed_axes(input, reduced_axes, ...)` (keeping `stated_composed(..., axis, ...)` as a single-axis wrapper):
  - **Constructor contract (validated explicitly):**
    - `shape.len() == strides.len()` (rank agreement).
    - `reduced_axes` is non-empty, every axis `< shape.len()`, strictly unique (no duplicates), ordered outermost-to-innermost in logical reduction order.
    - Checked `usize` products (`try_fold(1usize, usize::checked_mul)`) for both `row_count()` and `reduced_extent()` (no silent overflow).
    - Singleton axes (`shape[a] == 1`) handled explicitly: identify the innermost *non-unit* reduced axis `inner_active = reduced_axes.iter().rev().copied().find(|&a| shape[a] > 1)`.
  - **Separated contiguity properties (F03):**
    - `innermost_reduction_contiguous: bool`: `true` iff `reduced_extent == 1` OR `strides[inner_active] == 1` (admits `COMPOSED_REDUCE` and governs whether `vector_size > 1` is even possible along the innermost segment).
    - `whole_reduction_contiguous: bool`: `true` iff all non-unit reduced axes merge contiguously into a single stride-1 run (`strides[a_i] == strides[a_{i+1}] * shape[a_{i+1}]` and `strides[inner_active] == 1`, or `reduced_extent <= 1`).
    - `elem_alignment`: when `innermost_reduction_contiguous` and `inner_active` exists, place all axes except `inner_active` (both outer axes AND non-innermost reduced axes) before `inner_active` and invoke CubeCL's existing `ElemAlignment::new(&ordered_shape, &ordered_strides)`.
  - **Audited CubeK consumers:** `compose/problem.rs` (`row_count`, `reduced_extent`, `vector_size`, `demand`), `compose/candidate.rs:972` (`prepare_setting` checks `innermost_reduction_contiguous()`), and `compose/select.rs` (consumes only `row_count`, `reduced_extent`, `vector_size`, `lines_per_row`). `kernels/` and `eval/` use the separate 1D `ReduceProblem` and remain untouched.
- **Note on non-contiguous innermost reduction stride (`strides[inner_active] > 1`):** `bridge_legality.py`, `runtime/validation.py`, and `parse_layout_parts` continue requiring `innermost_reduction_contiguous` (`reduction.strides[-1] == 1` after singleton normalization or `reduced_extent <= 1`) for `COMPOSED_REDUCE`, leaving strided column reductions (`sum(dim=(0, 1))`) on native `coalesced_columns` / scalar plans.

### 4. Host-Side Segmented Vector Proof, Immutable `ProgramSpec`, and Prepared-Launch Cache Identity (F01)

- **Decision (host-side proof ownership):** `replay::emit_vector_line` runs at IR expansion time with `base_scalars: &[IrValue]` (never concrete host `i64` scalars). Therefore ALL segmented alignment proofs run **host-side** in `build_program_spec` (`composed/launch.rs` / `composed/retention.rs`), calling a shared pure proof function `segmented_unit_stride_alignment(index, bound_slot, runtime_scalars, max_width) -> Option<usize>` in `cubecl_torch/native/src/reduction/vector.rs` (re-exported via `replay.rs`), and recording immutable per-op decisions directly inside `ProgramSpec`:
  - `enum OpVecPlan { Scalar, Hoisted, AffineVector { width: usize }, SegmentedVector { width: usize } }` (`Clone, Debug, PartialEq, Eq, Hash`) stored per op in `BarrierProgramSpec` and `FinalProgramSpec`.
  - **Cache identity without raw-scalar over-specialization:** `ProgramSpec` is `#[cube(comptime)]` and keys compiled launcher reuse `(ComposeBlueprint, ProgramSpec, fp, has_outer_rows)`. Two shapes with different concrete scalar values but identical proven `OpVecPlan`s (e.g. `H*W = 4096` vs `H*W = 2048`, both `SegmentedVector { width: 4 }`) reuse the same compiled kernel without specializing on exact scalar values!
  - **Prepared-launch revalidation across equal-total-extent segment changes (F01):** In `PreparedComposedReduce::launch` (`launch.rs`), whenever `rows != self.expected_rows || index_scalars_changed` (which fires even when `reduced_extent` is unchanged, e.g., `[3, 4]` -> `[2, 6]`, both extent `12`), recompute the live `Vec<OpVecPlan>` against the live `runtime_scalars` and `buf_aligns` and reject if ANY op's live `OpVecPlan` is incompatible with its compiled `OpVecPlan` (e.g. narrower width or `SegmentedVector` downgrading to `Scalar`). In Python `bridged.py`, include the resolved layout's `(dims, strides)` alignment/segment signature in prepared-handle lookup so equal-extent shapes with different inner-segment geometries never collide.
- **Soundness rules for `segmented_unit_stride_alignment(index, bound_slot, runtime_scalars, max_width)`:**
  - Flattens additive terms of `index`:
    - **Zero `r`-dependence (`linear`, `constant`, non-`r` `scalar`, sums/products thereof):** contributes `0 mod W` iff its exact `div_pow2` (for all `linear >= 0`) is divisible by `W`.
    - **Block-constant `r`-term (`floor_div(r, M)` with positive `m`, or `mod`/`floor_div`/`mul` compositions thereof):** constant across `r_base .. r_base + W - 1` iff `W | m` (since `W | r_base` and `W | m` implies `(r_base + k) // m == r_base // m`); aligned at `r_base` iff its scaled `div_pow2` is divisible by `W`.
    - **Unit-stride inner `r`-term:** bare `r` (`D = ∞`) OR `mod(r, D)` with positive `d` requiring `W | d` (guaranteeing `mod(r_base + k, d) == mod(r_base, d) + k` and `mod(r_base, d) % W == 0`).
    - Requires **exactly one** unit-stride inner `r`-term (total coefficient `+1`); any other `r`-dependent node (`abs`, `where`, `max`, `min`, non-unit `mod` coeff, product of two `r`-terms) conservatively returns `None` (`OpVecPlan::Scalar`).
  - Returns the largest power of two `W | max_width` satisfying ALL constancy moduli AND ALL base alignments simultaneously (combined with buffer pointer alignment `ptr % min(16, W * elem_bytes) == 0`).
- **Per-chunk address recomputation in `replay::emit_vector_line`:**
  - `OpVecPlan::AffineVector { width }`: keeps existing `base_idx + chunk * width` fast path.
  - `OpVecPlan::SegmentedVector { width }`: evaluates `semantic::index(scope, &op["index"], linear, &chunk_scalars)` at `r_base + chunk * width` for every chunk `0..(lanes / width)` so `width < lanes` never crosses a segment boundary between chunks.
  - `OpVecPlan::Hoisted`: emits one scalar load hoisted before the lane loop.
  - `OpVecPlan::Scalar`: emits ordinary per-lane scalar load/store inside the lane loop.

### 5. Layout Extraction & Validation Across Python and Rust

- **`cubecl_torch/inductor/operand_layout.py`:**
  - `composed_operand_layout`: remove `len(agreed["reduction"]["dims"]) != 1`; validate `len(red_dims) >= 1`, `len(red_dims) == len(red_strides)`, non-overlapping full layout `_dimensions_overlap(agreed)` (already sorts ALL `outer + reduction` axes by stride!), and `math.prod(red_dims) == int(expected_reduction)`.
  - Keep `operand_layout` (used by legacy `FUSED_REDUCE`) unchanged at 1D reduction.
  - Verify `_tree_layout` handles 2D/3D/4D multi-segment reduction trees cleanly (returning `None` -> native scalar fallback if `BlockPatternMatcher` cannot match an unusual index tree).
- **`cubecl_torch/inductor/bridge_legality.py` & `cubecl_torch/runtime/validation.py`:**
  - Check `red_dims` non-empty, `red_strides[-1] == 1 or math.prod(red_dims) <= 1`, and `math.prod(red_dims) == expected_reduction`.
- **`cubecl_torch/native/bridge/src/composed/semantic.rs` & `composed_ffi.rs`:**
  - Update `LayoutParts` and `ComposedBody` to carry `reduction_dims: Vec<usize>` and `reduction_strides: Vec<usize>` (`reduce_axes = (outer.len()..outer.len() + reduction_dims.len()).collect()`), validate non-overlapping layout over all axes `[outer..., reduction...]`, validate `reduction_dims.iter().product::<usize>() == expected_red`, and construct `ComposeRoutineProblem::stated_composed_axes(...)`.

## Risks / Trade-offs

- **[Risk] Unsound vectorization across inner-segment boundaries or misaligned segment starts** -> **Mitigation:** Double-layered proof: CubeK `ComposeRoutineProblem` computes `ElemAlignment` over the real multi-dimensional `(shape, strides)` placing only `inner` last, AND Rust `segmented_unit_stride_alignment` independently proves constancy of every `floor_div` modulus and alignment of every term/stride at `W`, plus per-chunk index recomputation in `emit_vector_line`. Add explicit unit + GPU negative tests for `[2, 6]` / `[100, 1]`, `[2, 4]` / `[6, 1]`, odd `3x5`, and secondary buffers with `per < lanes`.
- **[Risk] Dynamic symbolic multi-dim range splitting hitting `CantSplit` or unprovable positive divisors** -> **Mitigation:** Qualify dynamic Conv2d bias grad (`sum(dim=(0, 2, 3))`), dynamic GroupNorm fwd+bwd (`N >= 1`, non-square `H, W`), and dynamic BatchNorm/LayerNorm across varying shapes, verifying `_split_iteration_ranges_exact` and `lift_positive_divisor` handle all symbolic `FloorDiv`/`ModularIndexing` divisors cleanly.
- **[Risk] Split multi-dim reductions (`> 65536` elements, e.g., SDXL `2 x 320 x 128 x 128`)** -> **Mitigation:** Test both unsplit (`2 x 320 x 64 x 64`) and Inductor-split (`2 x 320 x 128 x 128`, ragged `3 x 64 x 127 x 131`) multi-dim reductions under strict and graceful modes.
- **[Risk] Performance gap vs. Triton on multi-dim reductions (e.g., SDXL Conv2d bias grad or GroupNorm bwd)** -> **Mitigation:** Benchmark representative shapes against Inductor+Triton on RTX 3080 and RTX 3090 at fixed clocks; investigate any gap with `ncu`/SASS and either fix in CubeK/bridge or record with per-kernel breakdown on a bead without weakening admission contracts.
- **[Risk] Existing `test_node_fallback.py` tests using `sum(dim=(0, 2, 3))` as a synthetic unsupported op** -> **Mitigation:** Update `test_node_fallback.py` to assert `sum(dim=(0, 2, 3))` compiles with 0 fallbacks under graceful mode while retaining Pass 1 node-fallback test coverage on a genuinely unsupported op (e.g., `torch.special.bessel_j0`).
