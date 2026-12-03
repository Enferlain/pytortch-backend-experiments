//! Problem description for composed-reduction routines.

use cubecl::ir::ElemType;
use cubecl::tile::Geometry;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_microkernel::compose::ComposeWorkItem;
use cubek_microkernel::reduce::ReduceOperation;
use cubek_std::Hardware;
use cubek_std::routine::EstimatedProblem;

/// A composed reduction over a tensor of arbitrary rank along `axis`:
/// `PerElement(0) -> Reduction(axis) -> PerOuter(0) -> PerElement(1)`.
///
/// The problem carries the actual physical memory layout (`shape`, `strides`, `axis`), the
/// reduction operation and dtypes, and the cross-stage live-value footprints (`live_bytes_per_elem`
/// and `outer_live_words`) so CubeK can decide vectorization, ownership topology, and `HeldRow` vs
/// `Streaming` physical realization without backend-hardcoded policies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposeRoutineProblem {
    /// Physical extents of the agreed full-domain layout.
    pub shape: Vec<usize>,
    /// Physical strides of the agreed full-domain layout.
    pub strides: Vec<usize>,
    /// Position of the reduced axis within `shape`.
    pub axis: usize,
    /// Reduction operation at the barrier (`Sum`, `Mean`, `Prod`, `Max`, `Min`, `MaxAbs`, ...).
    pub operation: ReduceOperation,
    /// Primary full-domain storage element type (governs vectorization ceiling and demand bytes).
    pub storage_elem: ElemType,
    /// Reduction accumulator element type (`f32` for Milestone 1 float sums).
    pub accumulator: ElemType,
    /// Sum of byte sizes per element across all `ElementLive` slots retained by `HeldRow`.
    pub live_bytes_per_elem: usize,
    /// Number of 32-bit words broadcast from `PerOuter` to `PerElement(1)` per row.
    pub outer_live_words: usize,
    /// Total full-domain bytes read per element in Pass 1 + Pass 2 (for `KernelEstimate`).
    pub read_bytes_per_elem: usize,
    /// Total full-domain bytes written per element in Pass 2 (for `KernelEstimate`).
    pub write_bytes_per_elem: usize,
    /// Whether the reduced axis steps by 1 in memory (or has extent 1).
    pub contiguous_reduction: bool,
    /// Element alignment along the reduced axis when contiguous; `ElemAlignment::ONE` otherwise.
    pub elem_alignment: ElemAlignment,
}

impl ComposeRoutineProblem {
    /// States a composed-reduction problem from an agreed full-domain [`Geometry`].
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
        let storage_bytes = storage_elem.size();
        Self {
            shape,
            strides,
            axis,
            operation,
            storage_elem,
            accumulator,
            live_bytes_per_elem,
            outer_live_words,
            read_bytes_per_elem: storage_bytes,
            write_bytes_per_elem: storage_bytes,
            contiguous_reduction,
            elem_alignment,
        }
    }

    /// Convenience constructor for a dense row-major `shape` reduced along `axis`.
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

    /// Sets total full-domain read/write bytes per element for cost estimation (e.g., multi-input
    /// bodies like `rmsnorm_dx`).
    pub fn with_io_bytes(
        mut self,
        read_bytes_per_elem: usize,
        write_bytes_per_elem: usize,
    ) -> Self {
        self.read_bytes_per_elem = read_bytes_per_elem;
        self.write_bytes_per_elem = write_bytes_per_elem;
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
            operation: self.operation,
            accumulator: self.accumulator,
            storage: self.storage_elem,
            live_bytes_per_elem: self.live_bytes_per_elem,
            outer_live_words: self.outer_live_words,
        }
    }
}

impl EstimatedProblem for ComposeRoutineProblem {
    fn demand(&self) -> Work {
        let elements: usize = self.shape.iter().product();
        Work {
            compute_ops: elements * 2,
            bytes: elements * (self.read_bytes_per_elem + self.write_bytes_per_elem),
        }
    }
}
