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

### 1. Retain Flattened Logical `r0_` in Schema 3 (No Descriptor Schema Change)

- **Decision:** Keep `CubeCLScheduling.get_tiling_and_scores` flattening `ranges -> x` (`numel = prod(ranges)`) and `reductions -> r0_` (`reduction_extent = prod(reductions)`). Lift `len(reductions) > 1` in `admission.py` to `len(reductions) > MAX_RANK` and validate `sympy.prod(reductions)` encoding alongside `*ranges, *reductions, sympy.prod(ranges)`.
- **Why:**
  - `SIMDKernel.split_and_set_ranges` (with our `_split_iteration_ranges_exact` fallback) already splits `r0_index` into `p_j` coordinates via `FloorDiv` and `ModularIndexing` for both static and dynamic shapes.
  - Single-operand `arg*` reductions (`x.argmax()`, `x.argmin()` on contiguous or transposed multi-dim tensors) require flattened row-major logical indices `0 .. prod(reductions) - 1`, which is identically `r0_index` in both native and CubeK `ComposeProgram` emitters.
  - Existing single-dim corpus descriptors (`336/336`) stay 100% byte-identical.
- **Alternative considered:** Exposing `r0_, r1_, ...` multi-axis reduction loops in schema 3. Rejected because it would require duplicating loop-nest emission across every native and CubeK routine while giving no benefit over flattened logical `r0_` paired with real multi-dim physical layouts in `COMPOSED_REDUCE`.

### 2. Staged Delivery: Native Correctness First, Then CubeK Multi-Segment Layouts & Vectorization

- **Decision:** Implement and qualify in two distinct stages:
  1. **Stage 1 (Native correctness & graceful mode):** Lift admission gate, verify dynamic `_split_iteration_ranges` and split-reduction staging, remove Pass 1 `_is_multidim_reduction` from `node_fallback.py`, verify native scalar plans and `coalesced_columns` across all reduction types/dtypes/arg* logical indices/GroupNorm fwd+bwd/SDXL Conv2d bias gradients.
  2. **Stage 2 (CubeK `COMPOSED_REDUCE` multi-segment physical layouts & inner-segment-proven vectorization):** Extend CubeK `ComposeRoutineProblem`, bridge `ComposedBody`/`retention.rs`/`replay.rs`, and Python `operand_layout.py`/`bridge_legality.py`/`validation.py`.
- **Why:** Isolating native admission/lowering correctness from physical vectorization ensures any indexing, split-reduction, or `arg*` bug is caught cleanly on the scalar reference path before adding CubeK physical realizations.

### 3. CubeK Multi-Axis `ComposeRoutineProblem` (`CubeK first`)

- **Decision:** Extend `sources/cubek/crates/cubek-reduce/src/compose/problem.rs` (`ComposeRoutineProblem`) directly to store `reduced_axes: Vec<usize>` (retaining `stated_composed(..., axis: usize, ...)` as a thin wrapper calling `stated_composed_axes(..., &[axis], ...)`):
  - `row_count()`: product of extents of all axes NOT in `reduced_axes`.
  - `reduced_extent()`: product of extents of all axes IN `reduced_axes`.
  - `inner = *reduced_axes.last().unwrap()` (the innermost reduced axis in logical order).
  - `contiguous_reduction = strides[inner] == 1 || reduced_extent() == 1`.
  - `elem_alignment`: when `contiguous_reduction && shape[inner] > 1`, place all axes except `inner` (both outer axes AND non-innermost reduction axes `R_0 .. R_{k-2}`) before `inner`, and invoke CubeCL's existing `ElemAlignment::new(&ordered_shape, &ordered_strides)`.
- **Why (`CubeK first`):** CubeCL's `ElemAlignment::new` already computes the exact power-of-two vector width dividing both the innermost axis extent (`shape[inner]`) and every non-unit stride of every outer and intermediate segment axis. Reusing it inside `ComposeRoutineProblem` guarantees CubeK's `vector_size(hw)`, `ComposeCandidate` preparation, and `select_by_rule` automatically cap `lane_count` at the true inner-segment and segment-stride alignment — never at `prod(R_0..R_{k-1})`.
- **Note on non-contiguous innermost reduction stride (`strides[inner] > 1`):** `bridge_legality.py`, `runtime/validation.py`, and `parse_layout_parts` continue requiring `reduction.strides[-1] == 1` (or `reduced_extent <= 1`) for `COMPOSED_REDUCE`, leaving strided column reductions (`sum(dim=(0, 1))`) on native `coalesced_columns` / scalar plans.

### 4. Mathematical Proof for Segmented Unit-Stride Vector Accesses (`vector.rs`, `retention.rs`, `replay.rs`)

- **Decision:** Add a single shared proof function `segmented_unit_stride_alignment(index, bound_slot, runtime_scalars, max_width) -> Option<usize>` in `cubecl_torch/native/src/reduction/vector.rs` (re-exported via `replay.rs`) that returns `Some(W)` (the largest power of two dividing `max_width`) when EVERY `W`-element vector access starting at any `r_base` divisible by `W` is provably:
  1. **Contiguous within a single segment (no boundary crossing):** `index(linear, scalars, r_base + k) == index(linear, scalars, r_base) + k` for all `k in 0..W` and all `linear >= 0`.
  2. **Element-aligned at every segment start:** `index(linear, scalars, r_base) % W == 0` for all `linear >= 0` and all `r_base % W == 0`.
- **Soundness rules (additive decomposition of `index`):**
  - Classify every additive term of `index` (flattening nested `add` nodes):
    - **Zero `r`-dependence (`linear`, `constant`, non-`r` `scalar`, or products/sums thereof):** does not vary with `k`; contributes `0 mod W` iff its `div_pow2` (exact power-of-two factor dividing every value for all `linear >= 0`) is divisible by `W`.
    - **Block-constant `r`-term** (a `floor_div(r, M)` where `M` evaluates to positive `m`, or `mod(T_bc, K)` / `floor_div(T_bc, K)` / `mul(C, T_bc)` built from block-constant terms): because `W | r_base` and `W | m`, `(r_base + k) // m == r_base // m` for every `k in 0..W`, so the term is **constant across all `W` lanes**! Its alignment contribution is the `div_pow2` of the scaled term (e.g., `C * floor_div(r, m)` requires `W | m` for constancy AND `W | C` for base alignment).
    - **Unit-stride inner `r`-term:** either bare `r` (constancy modulus `∞`, base alignment `W`) OR `mod(r, D)` where `D` evaluates to positive `d` (requires `W | d` so `mod(r_base + k, d) == mod(r_base, d) + k` for every `k in 0..W` AND `mod(r_base, d) % W == 0`).
    - Must have **exactly one** unit-stride inner `r`-term (total coefficient `+1`); any other `r`-dependent construct (`abs`, `where`, `max`, `min`, non-unit coefficient on `mod(r, D)`, product of two `r`-terms) conservatively returns `None` (`W = 1`, scalar fallback).
  - Return the largest power of two `W | max_width` satisfying ALL constancy moduli AND ALL base alignments simultaneously!
- **Per-chunk address recomputation in `replay::emit_vector_line`:**
  - When a load or store uses vector width `per > 1` with `per < lanes` (so `lanes / per > 1` chunks) on a segmented index (where `reduction_coefficient != Some(1)`), `emit_vector_line` MUST compute each chunk's address via `semantic::index(scope, &op["index"], linear, &chunk_scalars)` at `r_base + chunk * per` rather than adding `chunk * per` to `chunk 0`'s base address! This prevents a narrower secondary buffer (`per = 2` inside a `lanes = 4` kernel) from reading across a segment boundary between chunk 0 and chunk 1.
  - On flat affine indices (`reduction_coefficient == Some(1)`), the existing `base_idx + chunk * per` fast path stays unchanged.
- **Buffer width calculation (`composed/retention.rs:compute_stage_vec_widths`):**
  - Replace the `reduction_coefficient == Some(1)` guard with `segmented_unit_stride_alignment(&op["index"], reduction_slot, runtime_scalars, lane_count)`:
    - If `Some(idx_align)`: narrow `widths[b] = largest_pow2_dividing(gcd(widths[b], idx_align), widths[b])`.
    - If `None` and `index_uses_reduction`: force `widths[b] = 1` (scalar loads/stores for that non-unit-stride buffer in that stage!).
    - Note: per-op vectorization in `emit_vector_line` ALSO checks `segmented_unit_stride_alignment(&op["index"], ...)` >= `per` so a buffer with one aligned access and one unaligned access in the same stage can never be over-vectorized!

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
