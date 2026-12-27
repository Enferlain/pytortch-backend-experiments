//! Problem description for generalized composed-reduction routines.

use cubecl::ir::ElemType;
use cubecl::tile::Geometry;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_microkernel::compose::{ComposeSpec, ComposeWorkItem, RetentionSummary};
use cubek_microkernel::reduce::ReduceOperation;
use cubek_std::Hardware;
use cubek_std::routine::EstimatedProblem;

/// A composed reduction over a tensor of arbitrary rank along one or more `reduced_axes`:
/// `PerElement(0) -> Barrier(0) -> PerOuter(0) -> ... -> Barrier(K-1) -> PerOuter(K-1) -> [PerElement(K)]`.
///
/// The problem carries the actual physical memory layout (`shape`, `strides`, `reduced_axes`), the
/// barrier/item specification ([`ComposeSpec`]), primary storage and accumulator dtypes, and the
/// cross-barrier liveness/retention summary ([`RetentionSummary`]) so CubeK owns vectorization,
/// ownership topology, and `HeldRow` vs `Streaming` physical realization.
///
/// Whole-domain physical contiguity (`whole_reduction_contiguous`) and innermost-segment
/// contiguity (`innermost_reduction_contiguous`) are tracked separately because multi-segment
/// reductions (e.g. `sum(dim=(0, 2, 3))` on `(N, C, H, W)`) are contiguous along their innermost
/// segment (`H * W`, stride `1`) without being contiguous across outer reduced segments (`N`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposeRoutineProblem {
    /// Physical extents of the agreed full-domain layout.
    pub shape: Vec<usize>,
    /// Physical strides of the agreed full-domain layout.
    pub strides: Vec<usize>,
    /// Positions of the reduced axes within `shape`, ordered outermost-to-innermost.
    /// Guaranteed non-empty, unique, and in-range (`< shape.len()`).
    pub reduced_axes: Vec<usize>,
    /// Barrier/item/broadcast specification (`K >= 1`, `M_k >= 1`, optional final element stage).
    pub spec: ComposeSpec,
    /// Cross-barrier liveness, dead-slot-reused held footprint, and reload/recompute alternatives.
    pub retention: RetentionSummary,
    /// Primary full-domain storage element type (governs vectorization ceiling and demand bytes).
    pub storage_elem: ElemType,
    /// Reduction accumulator element type (`f32` for Milestone 2A float reductions).
    pub accumulator: ElemType,
    /// Whether the innermost non-unit reduced axis steps by 1 in memory (or all reduced axes have
    /// extent 1). Required for CubeK composed-reduction admission and vectorization.
    pub innermost_reduction_contiguous: bool,
    /// Whether all non-unit reduced axes coalesce into a single contiguous stride-1 run in memory
    /// (or all reduced axes have extent 1).
    pub whole_reduction_contiguous: bool,
    /// Element alignment along the innermost contiguous reduction segment; `ElemAlignment::ONE`
    /// when `innermost_reduction_contiguous` is false or `reduced_extent <= 1`.
    pub elem_alignment: ElemAlignment,
    /// Validated product of all non-reduced extents.
    row_count: usize,
    /// Validated product of all reduced extents.
    reduced_extent: usize,
}

impl ComposeRoutineProblem {
    /// States a generalized multi-barrier, multi-axis composed-reduction problem from an agreed
    /// full-domain [`Geometry`], `reduced_axes` in logical reduction order (outermost-to-innermost;
    /// axes need not be numerically sorted when reducing transposed views, and
    /// `innermost_reduction_contiguous` inspects the last non-unit axis in `reduced_axes`),
    /// [`ComposeSpec`], and [`RetentionSummary`].
    ///
    /// # Panics
    ///
    /// Panics if:
    /// - `input.shape().len() != input.strides().len()`,
    /// - `reduced_axes` is empty, contains duplicates, or contains any axis `>= input.rank()`, or
    /// - the checked `usize` product of outer or reduced extents overflows.
    pub fn stated_composed_axes(
        input: &Geometry,
        reduced_axes: &[usize],
        spec: ComposeSpec,
        storage_elem: ElemType,
        accumulator: ElemType,
        retention: RetentionSummary,
    ) -> Self {
        let shape = input.shape().to_vec();
        let strides = input.strides().to_vec();
        assert_eq!(
            shape.len(),
            strides.len(),
            "shape rank {} does not match strides rank {}",
            shape.len(),
            strides.len()
        );
        assert!(
            !reduced_axes.is_empty(),
            "ComposeRoutineProblem requires at least one reduced axis"
        );
        let mut is_reduced = vec![false; shape.len()];
        for &axis in reduced_axes {
            assert!(
                axis < shape.len(),
                "reduced axis {axis} out of range for rank {}",
                shape.len()
            );
            assert!(
                !is_reduced[axis],
                "duplicate reduced axis {axis} in {reduced_axes:?}"
            );
            is_reduced[axis] = true;
        }
        let row_count = shape
            .iter()
            .enumerate()
            .filter(|(i, _)| !is_reduced[*i])
            .try_fold(1usize, |acc, (_, &e)| acc.checked_mul(e))
            .expect("ComposeRoutineProblem row_count product overflow");
        let reduced_extent = reduced_axes
            .iter()
            .try_fold(1usize, |acc, &a| acc.checked_mul(shape[a]))
            .expect("ComposeRoutineProblem reduced_extent product overflow");

        let active_reduced: Vec<usize> = reduced_axes
            .iter()
            .copied()
            .filter(|&a| shape[a] != 1)
            .collect();

        let (innermost_reduction_contiguous, whole_reduction_contiguous, elem_alignment) =
            if reduced_extent == 0 {
                let innermost = active_reduced.last().is_none_or(|&a| strides[a] == 1);
                (innermost, false, ElemAlignment::ONE)
            } else if active_reduced.is_empty() {
                // All reduced axes are singletons (`reduced_extent == 1`).
                (true, true, ElemAlignment::ONE)
            } else {
                let inner_active = *active_reduced.last().expect("non-empty active_reduced");
                let innermost = strides[inner_active] == 1;

                // Coalesce adjacent stride-contiguous active reduced axes (innermost to outermost)
                // so a physically contiguous multi-axis reduction like `[H, W]` with strides
                // `[W, 1]` forms a single `(H * W, 1)` segment, whereas non-adjacent segments like
                // `[N, H * W]` with strides `[C * H * W, 1]` keep separate segments and check
                // alignment against every segment stride and the innermost segment extent.
                let mut coalesced_reduced: Vec<(usize, usize)> =
                    Vec::with_capacity(active_reduced.len());
                for &axis in active_reduced.iter().rev() {
                    let ext = shape[axis];
                    let strd = strides[axis];
                    if let Some(prev) = coalesced_reduced.last_mut()
                        && prev.1.checked_mul(prev.0) == Some(strd)
                    {
                        prev.0 = prev
                            .0
                            .checked_mul(ext)
                            .expect("ComposeRoutineProblem coalesced extent overflow");
                    } else {
                        coalesced_reduced.push((ext, strd));
                    }
                }
                coalesced_reduced.reverse();

                let whole = innermost && coalesced_reduced.len() == 1;
                let alignment = if innermost {
                    let mut ordered_shape: Vec<usize> = shape
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &e)| (!is_reduced[i]).then_some(e))
                        .collect();
                    let mut ordered_strides: Vec<usize> = strides
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &s)| (!is_reduced[i]).then_some(s))
                        .collect();
                    for &(ext, strd) in &coalesced_reduced {
                        ordered_shape.push(ext);
                        ordered_strides.push(strd);
                    }
                    ElemAlignment::new(&ordered_shape, &ordered_strides)
                } else {
                    ElemAlignment::ONE
                };
                (innermost, whole, alignment)
            };

        Self {
            shape,
            strides,
            reduced_axes: reduced_axes.to_vec(),
            spec,
            retention,
            storage_elem,
            accumulator,
            innermost_reduction_contiguous,
            whole_reduction_contiguous,
            elem_alignment,
            row_count,
            reduced_extent,
        }
    }

    /// States a generalized multi-barrier composed-reduction problem along a single `axis` from an
    /// agreed full-domain [`Geometry`], [`ComposeSpec`], and [`RetentionSummary`].
    ///
    /// # Panics
    ///
    /// Panics if `axis >= input.rank()`.
    pub fn stated_composed(
        input: &Geometry,
        axis: usize,
        spec: ComposeSpec,
        storage_elem: ElemType,
        accumulator: ElemType,
        retention: RetentionSummary,
    ) -> Self {
        Self::stated_composed_axes(input, &[axis], spec, storage_elem, accumulator, retention)
    }

    /// Convenience constructor for a dense row-major multi-barrier composed reduction.
    pub fn dense_composed(
        shape: &[usize],
        axis: usize,
        spec: ComposeSpec,
        storage_elem: ElemType,
        accumulator: ElemType,
        retention: RetentionSummary,
    ) -> Self {
        let input = Geometry::row_major(shape);
        Self::stated_composed(&input, axis, spec, storage_elem, accumulator, retention)
    }

    /// Convenience constructor for a Milestone-1 single-barrier, single-scalar composed reduction
    /// with a final element consumer stage.
    ///
    /// # Panics
    ///
    /// Panics if `axis >= input.rank()`.
    pub fn stated(
        input: &Geometry,
        axis: usize,
        operation: ReduceOperation,
        storage_elem: ElemType,
        accumulator: ElemType,
        live_bytes_per_elem: usize,
        outer_live_words: usize,
    ) -> Self {
        let storage_bytes = storage_elem.size();
        Self::stated_composed(
            input,
            axis,
            ComposeSpec::single_scalar(operation, outer_live_words, true),
            storage_elem,
            accumulator,
            RetentionSummary::simple(
                storage_elem,
                live_bytes_per_elem,
                storage_bytes,
                storage_bytes,
            ),
        )
    }

    /// Convenience constructor for a dense row-major single-barrier composed reduction.
    pub fn dense(
        shape: &[usize],
        axis: usize,
        operation: ReduceOperation,
        storage_elem: ElemType,
        accumulator: ElemType,
        live_bytes_per_elem: usize,
        outer_live_words: usize,
    ) -> Self {
        let input = Geometry::row_major(shape);
        Self::stated(
            &input,
            axis,
            operation,
            storage_elem,
            accumulator,
            live_bytes_per_elem,
            outer_live_words,
        )
    }

    /// Overrides full-domain read/write bytes per element for cost estimation (e.g., multi-input
    /// bodies like `rmsnorm_dx`).
    pub fn with_io_bytes(
        mut self,
        read_bytes_per_elem: usize,
        write_bytes_per_elem: usize,
    ) -> Self {
        self.retention.held_read_bytes_per_elem = read_bytes_per_elem;
        self.retention.streaming_read_bytes_per_elem =
            read_bytes_per_elem + self.retention.peak_held_bytes_per_elem;
        self.retention.write_bytes_per_elem = write_bytes_per_elem;
        self
    }

    /// Number of logical rows (checked product of all axes not in `reduced_axes`).
    pub fn row_count(&self) -> usize {
        self.row_count
    }

    /// Number of elements per row across all `reduced_axes` (checked product).
    pub fn reduced_extent(&self) -> usize {
        self.reduced_extent
    }

    /// Positions of the reduced axes within `shape`, ordered outermost-to-innermost.
    pub fn reduced_axes(&self) -> &[usize] {
        &self.reduced_axes
    }

    /// Whether the innermost non-unit reduced axis is contiguous in memory (`stride == 1`, or all
    /// reduced axes are singletons).
    pub fn is_innermost_reduction_contiguous(&self) -> bool {
        self.innermost_reduction_contiguous
    }

    /// Whether all non-unit reduced axes coalesce into one contiguous stride-1 run in memory (or
    /// all reduced axes are singletons).
    pub fn is_whole_reduction_contiguous(&self) -> bool {
        self.whole_reduction_contiguous
    }

    /// Peak per-element held bytes across all barriers (after dead-slot reuse).
    pub fn live_bytes_per_elem(&self) -> usize {
        self.retention.peak_held_bytes_per_elem
    }

    /// Persistent `outer_words` count across all barriers.
    pub fn outer_live_words(&self) -> usize {
        self.spec.total_outer_live_words
    }

    /// Largest power-of-two vector width admitted by `hw` and this problem's layout alignment.
    pub fn vector_size(&self, hw: &Hardware) -> usize {
        if !self.innermost_reduction_contiguous || self.reduced_extent <= 1 {
            return 1;
        }
        let ceiling = hw.vector_ceiling(self.storage_elem).max(1);
        let mut width = 1usize << ceiling.ilog2();
        while width > 1 {
            if self.elem_alignment.admits(width) {
                return width;
            }
            width /= 2;
        }
        1
    }

    /// Number of vector lines per row at `lane_count`.
    pub fn lines_per_row(&self, lane_count: usize) -> usize {
        self.reduced_extent().div_ceil(lane_count.max(1))
    }

    /// Microkernel work item view of this problem.
    pub fn work_item(&self) -> ComposeWorkItem {
        ComposeWorkItem {
            spec: self.spec.clone(),
            retention: self.retention.clone(),
            accumulator: self.accumulator,
            storage: self.storage_elem,
        }
    }
}

impl EstimatedProblem for ComposeRoutineProblem {
    fn demand(&self) -> Work {
        let elements = self.row_count.saturating_mul(self.reduced_extent);
        let stages = self.spec.barrier_count() + usize::from(self.spec.has_final_element_stage);
        Work {
            compute_ops: elements.saturating_mul(stages.max(1)),
            bytes: elements.saturating_mul(
                self.retention
                    .held_read_bytes_per_elem
                    .saturating_add(self.retention.write_bytes_per_elem),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;
    use cubek_std::devices;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);

    fn simple_spec() -> ComposeSpec {
        ComposeSpec::single_scalar(ReduceOperation::Sum, 1, false)
    }

    fn simple_retention(storage: ElemType) -> RetentionSummary {
        RetentionSummary::simple(storage, storage.size(), storage.size(), storage.size())
    }

    #[test]
    fn multi_axis_vector_size_respects_inner_segment_and_segment_strides() {
        let mut hw = devices::h100();
        // Real CUDA reports 128-bit IO with max_vector_size >= 8 (f32 -> 4, bf16 -> 8).
        devices::topology(&mut hw).max_vector_size = 8;

        // [2, 6] / [100, 1] -> total reduced extent 12 (divisible by 4), but inner segment 6 and
        // outer segment stride 100 have gcd(6, 6, 100) = 2 -> capped at width 2!
        let geom_2_6 = Geometry::new(&[(320, 6), (2, 100), (6, 1)]);
        let p_2_6 = ComposeRoutineProblem::stated_composed_axes(
            &geom_2_6,
            &[1, 2],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
        assert_eq!(p_2_6.row_count(), 320);
        assert_eq!(p_2_6.reduced_extent(), 12);
        assert!(p_2_6.is_innermost_reduction_contiguous());
        assert!(!p_2_6.is_whole_reduction_contiguous());
        assert_eq!(p_2_6.vector_size(&hw), 2);

        // [2, 4] / [6, 1] -> inner segment 4 is divisible by 4, but segment stride 6 is only
        // divisible by 2 -> gcd(4, 12, 6) = 2 -> capped at width 2!
        let geom_2_4 = Geometry::new(&[(10, 12), (2, 6), (4, 1)]);
        let p_2_4 = ComposeRoutineProblem::stated_composed_axes(
            &geom_2_4,
            &[1, 2],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
        assert_eq!(p_2_4.row_count(), 10);
        assert_eq!(p_2_4.reduced_extent(), 8);
        assert!(p_2_4.is_innermost_reduction_contiguous());
        assert!(!p_2_4.is_whole_reduction_contiguous());
        assert_eq!(p_2_4.vector_size(&hw), 2);

        // SDXL Downsample2D bias grad: (C=320, N=2, H*W=4096) with strides (4096, 1310720, 1).
        let geom_sdxl = Geometry::new(&[(320, 4096), (2, 1_310_720), (4096, 1)]);
        let p_sdxl_f32 = ComposeRoutineProblem::stated_composed_axes(
            &geom_sdxl,
            &[1, 2],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
        assert_eq!(p_sdxl_f32.row_count(), 320);
        assert_eq!(p_sdxl_f32.reduced_extent(), 8192);
        assert!(p_sdxl_f32.is_innermost_reduction_contiguous());
        assert!(!p_sdxl_f32.is_whole_reduction_contiguous());
        assert_eq!(p_sdxl_f32.vector_size(&hw), 4);

        let p_sdxl_bf16 = ComposeRoutineProblem::stated_composed_axes(
            &geom_sdxl,
            &[1, 2],
            simple_spec(),
            BF16,
            F32,
            simple_retention(BF16),
        );
        assert_eq!(p_sdxl_bf16.vector_size(&hw), 8);
    }

    #[test]
    fn multi_axis_contiguity_separation_and_coalescing() {
        let hw = devices::h100();

        // Contiguous multi-axis reduction: [2, 8, 3] with strides [24, 3, 1], axes [1, 2].
        // Coalesces [8, 3] into contiguous run of 24 -> whole_reduction_contiguous = true, width 4!
        let geom_contig = Geometry::new(&[(2, 24), (8, 3), (3, 1)]);
        let p_contig = ComposeRoutineProblem::stated_composed_axes(
            &geom_contig,
            &[1, 2],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
        assert_eq!(p_contig.row_count(), 2);
        assert_eq!(p_contig.reduced_extent(), 24);
        assert!(p_contig.is_innermost_reduction_contiguous());
        assert!(p_contig.is_whole_reduction_contiguous());
        assert_eq!(p_contig.vector_size(&hw), 4);

        // Strided innermost reduction: col sum dim=(0, 1) on (3, 16, 7, 9).
        let geom_col = Geometry::new(&[(3, 1008), (16, 63), (7, 9), (9, 1)]);
        let p_col = ComposeRoutineProblem::stated_composed_axes(
            &geom_col,
            &[0, 1],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
        assert_eq!(p_col.row_count(), 63);
        assert_eq!(p_col.reduced_extent(), 48);
        assert!(!p_col.is_innermost_reduction_contiguous());
        assert!(!p_col.is_whole_reduction_contiguous());
        assert_eq!(p_col.vector_size(&hw), 1);

        // Trailing singleton axis does not hide innermost active stride-1 segment.
        let geom_trail_one = Geometry::new(&[(320, 4096), (2, 1_310_720), (4096, 1), (1, 1)]);
        let p_trail_one = ComposeRoutineProblem::stated_composed_axes(
            &geom_trail_one,
            &[1, 2, 3],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
        assert!(p_trail_one.is_innermost_reduction_contiguous());
        assert!(!p_trail_one.is_whole_reduction_contiguous());
        assert_eq!(p_trail_one.vector_size(&hw), 4);

        // All-singleton reduced axes -> contiguous (extent 1), width 1.
        let geom_all_one = Geometry::new(&[(32, 1), (1, 99), (1, 7)]);
        let p_all_one = ComposeRoutineProblem::stated_composed_axes(
            &geom_all_one,
            &[1, 2],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
        assert_eq!(p_all_one.row_count(), 32);
        assert_eq!(p_all_one.reduced_extent(), 1);
        assert!(p_all_one.is_innermost_reduction_contiguous());
        assert!(p_all_one.is_whole_reduction_contiguous());
        assert_eq!(p_all_one.vector_size(&hw), 1);
    }

    #[test]
    #[should_panic(expected = "at least one reduced axis")]
    fn empty_reduced_axes_panics() {
        let geom = Geometry::row_major(&[4, 8]);
        let _ = ComposeRoutineProblem::stated_composed_axes(
            &geom,
            &[],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
    }

    #[test]
    #[should_panic(expected = "duplicate reduced axis")]
    fn duplicate_reduced_axes_panics() {
        let geom = Geometry::row_major(&[4, 8, 16]);
        let _ = ComposeRoutineProblem::stated_composed_axes(
            &geom,
            &[1, 1],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn out_of_range_reduced_axis_panics() {
        let geom = Geometry::row_major(&[4, 8]);
        let _ = ComposeRoutineProblem::stated_composed_axes(
            &geom,
            &[2],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
    }

    #[test]
    #[should_panic(expected = "reduced_extent product overflow")]
    fn reduced_extent_overflow_panics() {
        let geom = Geometry::new(&[(2, 1), (usize::MAX, 1), (2, 1)]);
        let _ = ComposeRoutineProblem::stated_composed_axes(
            &geom,
            &[1, 2],
            simple_spec(),
            F32,
            F32,
            simple_retention(F32),
        );
    }
}
