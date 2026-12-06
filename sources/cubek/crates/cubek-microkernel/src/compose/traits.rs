//! Coupled-ready `ComposeProgram` contract, comptime barrier/item specs, and held-slot type
//! families for generalized multi-reduction compositions.

use crate::reduce::ReduceOperation;
use core::marker::PhantomData;
use cubecl::ir::ElemType;
use cubecl::{self as cubecl, CubeType, CubeTypeMut, cube, prelude::*};

/// Family of per-line register-held live values parameterized by vector line width `N`.
///
/// Mirrors [`ReduceCarrierFamily`](crate::reduce::ReduceCarrierFamily): callers specify the
/// family type once at kernel launch without fixing `N: Size` in Rust's type system.
///
/// Built-in families cover single-vector ([`VectorHeldFamily`]), dual-vector
/// ([`VectorPairHeldFamily`]), and empty ([`NoHeldFamily`]) live sets; dynamic IR bridges
/// (such as `cubecl_torch`) can provide a custom `CubeType` whose expand type holds an
/// arbitrary heterogeneous list of SSA values.
pub trait HeldLineFamily: Send + core::marker::Sync + 'static {
    /// Per-line held value carried in registers across barrier stages.
    type Line<N: Size>: CubeType<ExpandType: Assign>;
}

/// Single-vector held slot (`Vector<E, N>`).
pub struct VectorHeldFamily<E: Numeric>(PhantomData<E>);

impl<E: Numeric> HeldLineFamily for VectorHeldFamily<E> {
    type Line<N: Size> = Vector<E, N>;
}

/// Two heterogeneous vector slots held together per line (`(Vector<E0, N>, Vector<E1, N>)`).
#[derive(CubeType, CubeTypeMut, Clone, Copy)]
pub struct HeldPair<E0: Numeric, E1: Numeric, N: Size> {
    pub first: Vector<E0, N>,
    pub second: Vector<E1, N>,
}

#[cube]
impl<E0: Numeric, E1: Numeric, N: Size> HeldPair<E0, E1, N> {
    pub fn new(first: Vector<E0, N>, second: Vector<E1, N>) -> Self {
        HeldPair::<E0, E1, N> { first, second }
    }
}

/// Dual-vector held slot family ([`HeldPair<E0, E1, N>`]).
pub struct VectorPairHeldFamily<E0: Numeric, E1: Numeric>(PhantomData<(E0, E1)>);

impl<E0: Numeric, E1: Numeric> HeldLineFamily for VectorPairHeldFamily<E0, E1> {
    type Line<N: Size> = HeldPair<E0, E1, N>;
}

/// Empty held slot family for bodies with no cross-stage per-element live values (or pure
/// streaming callers).
pub struct NoHeldFamily;

impl HeldLineFamily for NoHeldFamily {
    type Line<N: Size> = u32;
}

/// Reduction item algebra at one barrier.
///
/// Milestone 2A covers scalar monoid reductions (`Sum`, `Mean`, `Prod`, `Max`, `Min`, etc.).
/// Coupled multi-value accumulators (such as Welford `(mean, m2, weight)`) extend this enum
/// without changing [`ComposeProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceItemKind {
    /// Single-scalar reduction (`input_arity = 1`, `result_arity = 1`).
    Scalar(ReduceOperation),
}

/// Comptime specification of one reduction item inside a [`BarrierSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReduceItemSpec {
    pub kind: ReduceItemKind,
    /// Number of `Vector<Acc, N>` operand inputs pushed by `eval_barrier_*` for this item.
    pub input_arity: usize,
    /// Number of projected `Acc` scalar results delivered to `eval_outer` for this item.
    pub result_arity: usize,
}

impl ReduceItemSpec {
    /// Constructs a scalar reduction item (`input_arity = 1`, `result_arity = 1`).
    pub const fn scalar(operation: ReduceOperation) -> Self {
        Self {
            kind: ReduceItemKind::Scalar(operation),
            input_arity: 1,
            result_arity: 1,
        }
    }

    /// Returns the scalar [`ReduceOperation`] if this item is [`ReduceItemKind::Scalar`].
    pub const fn scalar_operation(&self) -> Option<ReduceOperation> {
        match self.kind {
            ReduceItemKind::Scalar(op) => Some(op),
        }
    }
}

/// Comptime specification of one cooperative reduction barrier layer `k in 0..K`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BarrierSpec {
    /// One or more independent reductions evaluated in Barrier `k` (`M_k >= 1`).
    pub items: Vec<ReduceItemSpec>,
    /// Starting offset inside the persistent `outer_words: Sequence<u32>` written and broadcast
    /// by `PerOuter(k)`.
    pub outer_word_offset: usize,
    /// Number of 32-bit words written by `PerOuter(k)` and broadcast to subsequent stages.
    pub outer_live_words: usize,
}

impl BarrierSpec {
    /// Constructs a barrier with `items` broadcasting `outer_live_words` starting at offset `0`.
    pub fn new(items: Vec<ReduceItemSpec>, outer_live_words: usize) -> Self {
        Self {
            items,
            outer_word_offset: 0,
            outer_live_words,
        }
    }

    /// Constructs a barrier with explicit persistent `outer_word_offset` and `outer_live_words`.
    pub fn with_outer_slice(
        items: Vec<ReduceItemSpec>,
        outer_word_offset: usize,
        outer_live_words: usize,
    ) -> Self {
        Self {
            items,
            outer_word_offset,
            outer_live_words,
        }
    }

    /// Sum of `input_arity` across all items in this barrier.
    pub fn total_input_arity(&self) -> usize {
        self.items.iter().map(|it| it.input_arity).sum()
    }

    /// Sum of `result_arity` across all items in this barrier.
    pub fn total_result_arity(&self) -> usize {
        self.items.iter().map(|it| it.result_arity).sum()
    }
}

/// Physical per-element held slot specification (after cross-barrier dead-slot reuse).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HeldSlotSpec {
    pub elem: ElemType,
}

/// Cross-barrier liveness and retention alternatives exposed to CubeK so physical realization
/// and selection decisions live in the ecosystem.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RetentionSummary {
    /// Physical held slots allocated in `HeldRow` (after dead-slot reuse).
    pub held_slots: Vec<HeldSlotSpec>,
    /// Peak per-element held bytes across all barriers (sum of `held_slots` element widths).
    pub peak_held_bytes_per_elem: usize,
    /// Total full-domain bytes read per element in `HeldRow` mode across all stages.
    pub held_read_bytes_per_elem: usize,
    /// Total full-domain bytes read per element in `Streaming` mode across all stages
    /// (including reloads of cross-barrier live values).
    pub streaming_read_bytes_per_elem: usize,
    /// Total full-domain bytes written per element across all stages (0 for outer-only).
    pub write_bytes_per_elem: usize,
    /// Approximate count of non-trivial recomputed ops per element when `Streaming` is chosen
    /// (e.g. `exp()` in Softmax when `e = exp(x - m)` is not retained).
    pub streaming_recompute_ops_per_elem: usize,
}

impl RetentionSummary {
    /// Convenience summary for simple `K = 1` bodies with a single `live_bytes_per_elem` value.
    pub fn simple(
        storage_elem: ElemType,
        live_bytes_per_elem: usize,
        read_bytes_per_elem: usize,
        write_bytes_per_elem: usize,
    ) -> Self {
        let slot_size = storage_elem.size().max(1);
        let slot_count = live_bytes_per_elem.div_ceil(slot_size);
        let held_slots = vec![HeldSlotSpec { elem: storage_elem }; slot_count];
        Self {
            held_slots,
            peak_held_bytes_per_elem: live_bytes_per_elem,
            held_read_bytes_per_elem: read_bytes_per_elem,
            streaming_read_bytes_per_elem: read_bytes_per_elem + live_bytes_per_elem,
            write_bytes_per_elem,
            streaming_recompute_ops_per_elem: 0,
        }
    }

    /// Per-element 32-bit register slots occupied by `held_slots` (each sub-word or 32-bit slot
    /// occupies 1 register per element; 64-bit slots occupy 2). Falls back to
    /// `peak_held_bytes_per_elem.div_ceil(storage_bytes.clamp(1, 4))` when `held_slots` is empty.
    pub fn held_regs_per_elem(&self, storage_bytes: usize) -> usize {
        if !self.held_slots.is_empty() {
            self.held_slots
                .iter()
                .map(|s| s.elem.size().div_ceil(4).max(1))
                .sum()
        } else {
            self.peak_held_bytes_per_elem
                .div_ceil(storage_bytes.clamp(1, 4))
        }
    }
}

/// Complete comptime barrier and broadcast specification for a [`ComposeProgram`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ComposeSpec {
    /// Sequential reduction barrier layers `0..K` (`K >= 1`).
    pub barriers: Vec<BarrierSpec>,
    /// Persistent `outer_words: Sequence<u32>` length carried across barriers.
    pub total_outer_live_words: usize,
    /// Whether `PerElement(K)` exists (false for outer-only compositions such as `logsumexp`,
    /// `var_mean`, `cosine_similarity`, or `two_sum_stats`).
    pub has_final_element_stage: bool,
}

impl ComposeSpec {
    /// Convenience constructor for a single-barrier, single-scalar reduction (`K = 1, M_0 = 1`).
    pub fn single_scalar(
        operation: ReduceOperation,
        outer_live_words: usize,
        has_final_element_stage: bool,
    ) -> Self {
        Self {
            barriers: vec![BarrierSpec::new(
                vec![ReduceItemSpec::scalar(operation)],
                outer_live_words,
            )],
            total_outer_live_words: outer_live_words,
            has_final_element_stage,
        }
    }

    /// Number of sequential barriers (`K`).
    pub fn barrier_count(&self) -> usize {
        self.barriers.len()
    }

    /// Maximum reduction items in any single barrier (`max_k M_k`).
    pub fn max_items_per_barrier(&self) -> usize {
        self.barriers
            .iter()
            .map(|b| b.items.len())
            .max()
            .unwrap_or(0)
    }

    /// Maximum total projected result scalars in any single barrier (`max_k sum_m result_arity`).
    pub fn max_result_arity(&self) -> usize {
        self.barriers
            .iter()
            .map(BarrierSpec::total_result_arity)
            .max()
            .unwrap_or(0)
    }

    /// Maximum broadcast words across any single barrier (`max_k outer_live_words_k`).
    pub fn max_broadcast_words(&self) -> usize {
        self.barriers
            .iter()
            .map(|b| b.outer_live_words)
            .max()
            .unwrap_or(0)
    }

    /// Whether this spec matches Milestone 1's single-barrier, single-item, final-stage shape.
    pub fn is_single_scalar_with_final(&self) -> bool {
        self.barriers.len() == 1
            && self.barriers[0].items.len() == 1
            && self.barriers[0].items[0].scalar_operation().is_some()
            && self.has_final_element_stage
    }
}

/// Barrier-indexed composed-reduction program contract (`K >= 1` barriers, `M_k >= 1` items per
/// barrier, optional final `PerElement(K)` stage, coupled-accumulator-ready result projections).
///
/// CubeK microkernels drive `#[unroll] for barrier in 0..K` over this single trait:
/// 1. `eval_barrier_held` / `eval_barrier_streaming` evaluates `PerElement(barrier)` at `(row, line)`
///    and pushes `sum_m(input_arity_m)` operand vectors into `reduced_inputs`. In `HeldRow` mode,
///    `held` is passed `&mut` so values that die at `barrier` can be overwritten in-place by newly
///    born values (dead-slot reuse).
/// 2. CubeK cooperatively reduces all `M_k` items across the row's owning units and constructs the
///    flat `reduced_results: Sequence<Acc>` of length `sum_m(result_arity_m)`.
/// 3. `eval_outer` runs once on the row leader, writing any outer-scope stores and populating
///    `outer_words[offset .. offset + words]` for broadcast to subsequent stages.
/// 4. If `spec.has_final_element_stage` is true, `eval_final_held` / `eval_final_streaming`
///    executes `PerElement(K)` after the final barrier.
#[cube]
pub trait ComposeProgram: Send + core::marker::Sync + 'static {
    type Arg: LaunchArg;
    type Held: HeldLineFamily;

    /// Neutral held value used to initialize [`HeldRow`](crate::compose::HeldRow) slots before
    /// barrier 0 (including out-of-bounds tail slots when `lines_per_row` is not an exact multiple
    /// of the row's owning units).
    fn empty_held<N: Size>(arg: &Self::Arg) -> <Self::Held as HeldLineFamily>::Line<N>;

    /// Evaluates `PerElement(barrier)` at `(row, line)` in `HeldRow` mode: reads prior retained
    /// slots and `outer_words`, updates `held` in-place (enabling dead-slot reuse across barriers),
    /// and pushes the barrier's operand vectors into `reduced_inputs`.
    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut <Self::Held as HeldLineFamily>::Line<N>,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    );

    /// Evaluates `PerElement(barrier)` at `(row, line)` in `Streaming` mode: reloads/recomputes
    /// live values without `held` and pushes the barrier's operand vectors into `reduced_inputs`.
    fn eval_barrier_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    );

    /// Runs once on the row leader after `Barrier(barrier)` completes.
    ///
    /// `reduced_results` is a flat `Sequence<Acc>` ordered by each item's `result_arity`
    /// (`1` scalar per scalar item; `3` projected components for future coupled Welford items).
    /// `outer_words` has length `spec.total_outer_live_words` and persists across barriers.
    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        outer_words: &mut Sequence<u32>,
        #[comptime] barrier: usize,
    );

    /// Optional final `PerElement(K)` consumer stage in `HeldRow` mode (invoked only when
    /// `spec.has_final_element_stage` is true).
    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &<Self::Held as HeldLineFamily>::Line<N>,
        outer_words: &Sequence<u32>,
    );

    /// Optional final `PerElement(K)` consumer stage in `Streaming` mode (invoked only when
    /// `spec.has_final_element_stage` is true).
    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    );
}
