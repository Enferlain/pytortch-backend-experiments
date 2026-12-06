//! Problem description for generalized composed-reduction routines.

use cubecl::ir::ElemType;
use cubecl::tile::Geometry;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_microkernel::compose::{ComposeSpec, ComposeWorkItem, RetentionSummary};
use cubek_microkernel::reduce::ReduceOperation;
use cubek_std::Hardware;
use cubek_std::routine::EstimatedProblem;

/// A composed reduction over a tensor of arbitrary rank along `axis`:
/// `PerElement(0) -> Barrier(0) -> PerOuter(0) -> ... -> Barrier(K-1) -> PerOuter(K-1) -> [PerElement(K)]`.
///
/// The problem carries the actual physical memory layout (`shape`, `strides`, `axis`), the
/// barrier/item specification ([`ComposeSpec`]), primary storage and accumulator dtypes, and the
/// cross-barrier liveness/retention summary ([`RetentionSummary`]) so CubeK owns vectorization,
/// ownership topology, and `HeldRow` vs `Streaming` physical realization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposeRoutineProblem {
    /// Physical extents of the agreed full-domain layout.
    pub shape: Vec<usize>,
    /// Physical strides of the agreed full-domain layout.
    pub strides: Vec<usize>,
    /// Position of the reduced axis within `shape`.
    pub axis: usize,
    /// Barrier/item/broadcast specification (`K >= 1`, `M_k >= 1`, optional final element stage).
    pub spec: ComposeSpec,
    /// Cross-barrier liveness, dead-slot-reused held footprint, and reload/recompute alternatives.
    pub retention: RetentionSummary,
    /// Primary full-domain storage element type (governs vectorization ceiling and demand bytes).
    pub storage_elem: ElemType,
    /// Reduction accumulator element type (`f32` for Milestone 2A float reductions).
    pub accumulator: ElemType,
    /// Whether the reduced axis steps by 1 in memory (or has extent 1).
    pub contiguous_reduction: bool,
    /// Element alignment along the reduced axis when contiguous; `ElemAlignment::ONE` otherwise.
    pub elem_alignment: ElemAlignment,
}

impl ComposeRoutineProblem {
    /// States a generalized multi-barrier composed-reduction problem from an agreed full-domain
    /// [`Geometry`], [`ComposeSpec`], and [`RetentionSummary`].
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
        let shape = input.shape().to_vec();
        let strides = input.strides().to_vec();
        assert!(
            axis < shape.len(),
            "axis {axis} out of range for rank {}",
            shape.len()
        );
        let contiguous_reduction = strides[axis] == 1 || shape[axis] == 1;
        let elem_alignment = if contiguous_reduction && shape[axis] > 1 {
            // Reorder so `axis` is innermost when computing alignment along the reduced dim.
            let mut ordered_shape: Vec<usize> = shape
                .iter()
                .enumerate()
                .filter_map(|(i, &e)| (i != axis).then_some(e))
                .collect();
            let mut ordered_strides: Vec<usize> = strides
                .iter()
                .enumerate()
                .filter_map(|(i, &s)| (i != axis).then_some(s))
                .collect();
            ordered_shape.push(shape[axis]);
            ordered_strides.push(strides[axis]);
            ElemAlignment::new(&ordered_shape, &ordered_strides)
        } else {
            ElemAlignment::ONE
        };
        Self {
            shape,
            strides,
            axis,
            spec,
            retention,
            storage_elem,
            accumulator,
            contiguous_reduction,
            elem_alignment,
        }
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

    /// Number of logical rows (product of all axes other than `axis`).
    pub fn row_count(&self) -> usize {
        self.shape
            .iter()
            .enumerate()
            .filter_map(|(i, &e)| (i != self.axis).then_some(e))
            .product()
    }

    /// Number of elements per row along the reduced axis.
    pub fn reduced_extent(&self) -> usize {
        self.shape[self.axis]
    }

    /// Whether the reduced axis is contiguous in memory (`stride == 1` or extent `1`).
    pub fn is_contiguous_reduction(&self) -> bool {
        self.contiguous_reduction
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
        if !self.contiguous_reduction || self.reduced_extent() <= 1 {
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
        let elements: usize = self.shape.iter().product();
        let stages = self.spec.barrier_count() + usize::from(self.spec.has_final_element_stage);
        Work {
            compute_ops: elements * stages.max(1),
            bytes: elements
                * (self.retention.held_read_bytes_per_elem + self.retention.write_bytes_per_elem),
        }
    }
}
