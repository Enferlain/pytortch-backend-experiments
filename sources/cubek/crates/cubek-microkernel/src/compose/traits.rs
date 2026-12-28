//! Coupled-ready `ComposeProgram` contract, comptime barrier/item specs, and held-slot type
//! families for generalized multi-reduction compositions.

use crate::reduce::ReduceOperation;
use core::marker::PhantomData;
use cubecl::ir::ElemType;
use cubecl::tile::Monoid;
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
/// Covers scalar monoid reductions (`Sum`, `Mean`, `Prod`, `Max`, `Min`, etc.) and coupled
/// Welford online mean/variance reductions (`WelfordReduce`, `WelfordCombine`) without changing
/// [`ComposeProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceItemKind {
    /// Single-scalar reduction (`input_arity = 1`, `accumulator_state_arity = 1`, `result_arity = 1`).
    Scalar(ReduceOperation),
    /// Coupled Welford reduction over scalar values (`input_arity = 1`,
    /// `accumulator_state_arity = 3`, `result_arity = 3`: `[mean, m2, weight]`).
    WelfordReduce,
    /// Coupled Welford combine over `(mean, m2, weight)` partials (`input_arity = 3`,
    /// `accumulator_state_arity = 3`, `result_arity = 3`: `[mean, m2, weight]`).
    WelfordCombine,
    /// Coupled argmax over scalar values (`input_arity = 1`,
    /// `accumulator_state_arity = 2` `[value: Acc, index: u32]`, `result_arity = 1`,
    /// `index_arity = 1`).
    ArgMax,
    /// Coupled argmin over scalar values (`input_arity = 1`,
    /// `accumulator_state_arity = 2` `[value: Acc, index: u32]`, `result_arity = 1`,
    /// `index_arity = 1`).
    ArgMin,
    /// Coupled online softmax over scalar values (`input_arity = 1`,
    /// `accumulator_state_arity = 2` `[max, sum]`, `result_arity = 2`).
    OnlineSoftmaxReduce,
    /// Coupled online softmax combine over `(max, sum)` partials (`input_arity = 2`,
    /// `accumulator_state_arity = 2` `[max, sum]`, `result_arity = 2`).
    OnlineSoftmaxCombine,
}

/// Comptime specification of one reduction item inside a [`BarrierSpec`].
///
/// Explicitly separates:
/// - `input_arity`: number of `Vector<Acc, N>` operand inputs pushed by `eval_barrier_*`.
/// - `accumulator_state_arity`: number of `Acc` state fields kept live per accumulator stream
///   inside the unit accumulation loop (governs per-unit register accounting).
/// - `result_arity`: number of projected `Acc` scalar results delivered to `eval_outer` and staged
///   in shared slabs (governs shared-memory slab sizing and `reduced_results` layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReduceItemSpec {
    pub kind: ReduceItemKind,
    /// Number of `Vector<Acc, N>` operand inputs pushed by `eval_barrier_*` for this item.
    pub input_arity: usize,
    /// Number of `Acc` state fields kept live per accumulator stream inside the unit loop.
    pub accumulator_state_arity: usize,
    /// Number of projected `Acc` scalar results delivered to `eval_outer` for this item.
    pub result_arity: usize,
}

impl ReduceItemSpec {
    /// Constructs a scalar reduction item (`input_arity = 1`, `accumulator_state_arity = 1`,
    /// `result_arity = 1`).
    pub const fn scalar(operation: ReduceOperation) -> Self {
        Self {
            kind: ReduceItemKind::Scalar(operation),
            input_arity: 1,
            accumulator_state_arity: 1,
            result_arity: 1,
        }
    }

    /// Constructs a coupled Welford single-value reduction item (`input_arity = 1`,
    /// `accumulator_state_arity = 3`, `result_arity = 3`: `[mean, m2, weight]`).
    pub const fn welford_reduce() -> Self {
        Self {
            kind: ReduceItemKind::WelfordReduce,
            input_arity: 1,
            accumulator_state_arity: 3,
            result_arity: 3,
        }
    }

    /// Constructs a coupled Welford partial-combine reduction item (`input_arity = 3`,
    /// `accumulator_state_arity = 3`, `result_arity = 3`: `[mean, m2, weight]`).
    pub const fn welford_combine() -> Self {
        Self {
            kind: ReduceItemKind::WelfordCombine,
            input_arity: 3,
            accumulator_state_arity: 3,
            result_arity: 3,
        }
    }

    /// Constructs a coupled `ArgMax` item (`input_arity = 1`, `accumulator_state_arity = 2`,
    /// `result_arity = 1` value + `1` `u32` index).
    pub const fn arg_max() -> Self {
        Self {
            kind: ReduceItemKind::ArgMax,
            input_arity: 1,
            accumulator_state_arity: 2,
            result_arity: 1,
        }
    }

    /// Constructs a coupled `ArgMin` item (`input_arity = 1`, `accumulator_state_arity = 2`,
    /// `result_arity = 1` value + `1` `u32` index).
    pub const fn arg_min() -> Self {
        Self {
            kind: ReduceItemKind::ArgMin,
            input_arity: 1,
            accumulator_state_arity: 2,
            result_arity: 1,
        }
    }

    /// Constructs a coupled online softmax single-value reduction item (`input_arity = 1`,
    /// `accumulator_state_arity = 2`, `result_arity = 2`: `[max, sum]`).
    pub const fn online_softmax_reduce() -> Self {
        Self {
            kind: ReduceItemKind::OnlineSoftmaxReduce,
            input_arity: 1,
            accumulator_state_arity: 2,
            result_arity: 2,
        }
    }

    /// Constructs a coupled online softmax partial-combine item (`input_arity = 2`,
    /// `accumulator_state_arity = 2`, `result_arity = 2`: `[max, sum]`).
    pub const fn online_softmax_combine() -> Self {
        Self {
            kind: ReduceItemKind::OnlineSoftmaxCombine,
            input_arity: 2,
            accumulator_state_arity: 2,
            result_arity: 2,
        }
    }

    /// Returns the scalar [`ReduceOperation`] if this item is [`ReduceItemKind::Scalar`].
    pub const fn scalar_operation(&self) -> Option<ReduceOperation> {
        match self.kind {
            ReduceItemKind::Scalar(op) => Some(op),
            ReduceItemKind::WelfordReduce
            | ReduceItemKind::WelfordCombine
            | ReduceItemKind::ArgMax
            | ReduceItemKind::ArgMin
            | ReduceItemKind::OnlineSoftmaxReduce
            | ReduceItemKind::OnlineSoftmaxCombine => None,
        }
    }

    /// Whether this item uses the coupled Welford `(mean, m2, weight)` accumulator.
    pub const fn is_welford(&self) -> bool {
        matches!(
            self.kind,
            ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine
        )
    }

    /// Whether this item uses the coupled [`Indexed`](cubecl::tile::Indexed) `(value, index)`
    /// accumulator (`ArgMax` or `ArgMin`).
    pub const fn is_indexed(&self) -> bool {
        matches!(self.kind, ReduceItemKind::ArgMax | ReduceItemKind::ArgMin)
    }

    /// Whether this item uses the coupled [`OnlineSoftmaxPair`](cubecl::tile::OnlineSoftmaxPair)
    /// `(max, sum)` accumulator (`OnlineSoftmaxReduce` or `OnlineSoftmaxCombine`).
    pub const fn is_online_softmax(&self) -> bool {
        matches!(
            self.kind,
            ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine
        )
    }

    /// Number of `u32` winning indices delivered to `eval_outer` for this item (`1` for
    /// `ArgMax`/`ArgMin`, `0` otherwise).
    pub const fn index_arity(&self) -> usize {
        if self.is_indexed() { 1 } else { 0 }
    }

    /// Combining [`Monoid`] for an indexed item (`Monoid::Max` for `ArgMax`, `Monoid::Min` for
    /// `ArgMin`).
    pub const fn indexed_monoid(&self) -> Option<Monoid> {
        match self.kind {
            ReduceItemKind::ArgMax => Some(Monoid::Max),
            ReduceItemKind::ArgMin => Some(Monoid::Min),
            _ => None,
        }
    }

    /// Per-unit 32-bit accumulator-state registers kept live across the unit loop in `Streaming`
    /// mode for `vector_width` lanes, `barrier_item_count` items in the barrier, and
    /// `acc_regs_per_lane` 32-bit registers per accumulator scalar (`1` for `<= 32`-bit types,
    /// `2` for `64`-bit types).
    pub const fn streaming_accumulator_regs(
        &self,
        vector_width: usize,
        barrier_item_count: usize,
        acc_regs_per_lane: u32,
    ) -> u32 {
        let arity = if self.accumulator_state_arity > u32::MAX as usize {
            u32::MAX
        } else {
            self.accumulator_state_arity as u32
        };
        let vw = if vector_width > u32::MAX as usize {
            u32::MAX
        } else {
            vector_width as u32
        };
        match self.kind {
            ReduceItemKind::Scalar(_) => {
                let lanes = if barrier_item_count == 1 && vw > 1 {
                    vw.saturating_mul(2)
                } else {
                    4
                };
                arity
                    .saturating_mul(lanes)
                    .saturating_mul(acc_regs_per_lane)
            }
            ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                let lanes = if vw > 1 { vw } else { 4 };
                arity
                    .saturating_mul(lanes)
                    .saturating_mul(acc_regs_per_lane)
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let lanes = if vw > 1 { vw } else { 4 };
                // Each lane keeps `Acc` (`acc_regs_per_lane`) + `u32` index (`1` reg).
                lanes.saturating_mul(acc_regs_per_lane.saturating_add(1))
            }
            ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                // Vector-max accumulation carries scalar `(max, sum)` per chain (`1` chain when
                // `vw > 1`, `4` scalar chains when `vw == 1`).
                let chains = if vw > 1 { 1 } else { 4 };
                arity
                    .saturating_mul(chains)
                    .saturating_mul(acc_regs_per_lane)
            }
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

    /// Whether every item in this barrier is a scalar monoid reduction.
    pub fn is_all_scalar(&self) -> bool {
        self.items.iter().all(|it| it.scalar_operation().is_some())
    }

    /// Whether this barrier contains any coupled Welford item.
    pub fn has_welford(&self) -> bool {
        self.items.iter().any(ReduceItemSpec::is_welford)
    }

    /// Whether this barrier contains any coupled `ArgMax`/`ArgMin` item.
    pub fn has_indexed(&self) -> bool {
        self.items.iter().any(ReduceItemSpec::is_indexed)
    }

    /// Whether this barrier contains any coupled online softmax item.
    pub fn has_online_softmax(&self) -> bool {
        self.items.iter().any(ReduceItemSpec::is_online_softmax)
    }

    /// Sum of `index_arity` across all items in this barrier.
    pub fn total_index_arity(&self) -> usize {
        self.items.iter().map(ReduceItemSpec::index_arity).sum()
    }

    /// Whether every coupled Welford item in this barrier is `WelfordReduce` (uniform per-lane
    /// weight carried in a single scalar register instead of `N` vector lanes).
    pub fn all_welford_are_reduce(&self) -> bool {
        self.items
            .iter()
            .all(|it| !it.is_welford() || matches!(it.kind, ReduceItemKind::WelfordReduce))
    }

    /// Whether this barrier has Welford items that are all `WelfordReduce` and no indexed or online
    /// softmax items (eligible for the scalar-weight `WelfordReduce` streaming fast path).
    pub fn has_welford_reduce_only(&self) -> bool {
        self.has_welford()
            && self.all_welford_are_reduce()
            && !self.has_indexed()
            && !self.has_online_softmax()
    }

    /// Starting offset into `reduced_inputs` for item `item_idx`.
    pub fn input_offset(&self, item_idx: usize) -> usize {
        self.items
            .iter()
            .take(item_idx)
            .map(|it| it.input_arity)
            .sum()
    }

    /// Starting offset into `reduced_results` / `lane_partials` for item `item_idx`.
    pub fn result_offset(&self, item_idx: usize) -> usize {
        self.items
            .iter()
            .take(item_idx)
            .map(|it| it.result_arity)
            .sum()
    }

    /// Index among scalar items in `0..item_idx`.
    pub fn scalar_slot(&self, item_idx: usize) -> usize {
        self.items
            .iter()
            .take(item_idx)
            .filter(|it| it.scalar_operation().is_some())
            .count()
    }

    /// Index among coupled Welford items in `0..item_idx`.
    pub fn welford_slot(&self, item_idx: usize) -> usize {
        self.items
            .iter()
            .take(item_idx)
            .filter(|it| it.is_welford())
            .count()
    }

    /// Index among coupled `ArgMax`/`ArgMin` items in `0..item_idx` (also the offset into
    /// `reduced_indices` / `lane_indices`).
    pub fn indexed_slot(&self, item_idx: usize) -> usize {
        self.items
            .iter()
            .take(item_idx)
            .filter(|it| it.is_indexed())
            .count()
    }

    /// Index among coupled online softmax items in `0..item_idx`.
    pub fn online_softmax_slot(&self, item_idx: usize) -> usize {
        self.items
            .iter()
            .take(item_idx)
            .filter(|it| it.is_online_softmax())
            .count()
    }

    /// Per-unit working temporary registers live simultaneously with accumulators inside a
    /// coupled barrier's evaluation step (`total_input_arity` operand vectors + 1 scratch vector
    /// for `delta`/`ratio`, scaled by `acc_regs_per_lane`). Scalar-only barriers return `0`
    /// (already absorbed in base headroom).
    pub fn coupled_working_temp_regs(&self, vector_width: usize, acc_regs_per_lane: u32) -> u32 {
        if self.is_all_scalar() {
            0
        } else {
            let total = self
                .total_input_arity()
                .saturating_add(1)
                .saturating_mul(vector_width.max(1))
                .saturating_mul(acc_regs_per_lane.max(1) as usize);
            u32::try_from(total).unwrap_or(u32::MAX)
        }
    }

    /// Extra per-unit accumulator + working-temporary registers above a single scalar item in
    /// `HeldRow` mode. Preserves the exact Milestone 2A formula for scalar-only barriers.
    ///
    /// When `lines_per_unit == 1`, a coupled barrier performs only a single peeled load and folds
    /// `reduce_lanes()` immediately with zero loop-carried vector state (only the projected scalar
    /// results/indices plus any extra `WelfordCombine` inputs beyond the held slot).
    pub fn held_extra_acc_and_temp_regs(
        &self,
        vector_width: usize,
        scalar_chains: u32,
        acc_regs_per_lane: u32,
        lines_per_unit: usize,
    ) -> u32 {
        let acc_scale = acc_regs_per_lane.max(1);
        if self.is_all_scalar() {
            u32::try_from(self.items.len().saturating_sub(1))
                .unwrap_or(u32::MAX)
                .saturating_mul(scalar_chains)
        } else if lines_per_unit <= 1 {
            // Single-line peel: folds `reduce_lanes()` immediately without carrying vector state.
            let extra_results = u32::try_from(self.total_result_arity().saturating_sub(1))
                .unwrap_or(u32::MAX)
                .saturating_mul(acc_scale)
                .saturating_add(u32::try_from(self.total_index_arity()).unwrap_or(u32::MAX));
            let combine_extra_inputs = if self.items.iter().all(|it| it.input_arity == 1) {
                0u32
            } else {
                u32::try_from(
                    self.total_input_arity()
                        .saturating_sub(1)
                        .saturating_mul(vector_width.max(1)),
                )
                .unwrap_or(u32::MAX)
                .saturating_mul(acc_scale)
            };
            extra_results.saturating_add(combine_extra_inputs)
        } else if lines_per_unit == 2 && self.has_welford_reduce_only() {
            // Two-line pairwise `Welford::combine(single(v0), single(v1))`: line 0 and line 1 are
            // already in `held`, weights are compile-time constants (`1`/`2`), and `reduce_lanes()`
            // runs immediately after the single combine with no loop-carried state or reload temp.
            let lanes = if vector_width > 1 {
                u32::try_from(vector_width).unwrap_or(u32::MAX)
            } else {
                scalar_chains
            };
            let acc_regs: u32 = self
                .items
                .iter()
                .map(|it| {
                    let item_regs = if it.is_welford() {
                        lanes.saturating_mul(2)
                    } else {
                        lanes
                    };
                    item_regs.saturating_mul(acc_scale)
                })
                .fold(0u32, u32::saturating_add);
            acc_regs.saturating_sub(scalar_chains)
        } else {
            let lanes = if vector_width > 1 {
                u32::try_from(vector_width).unwrap_or(u32::MAX)
            } else {
                scalar_chains
            };
            let acc_regs: u32 = self
                .items
                .iter()
                .map(|it| {
                    if it.is_indexed() {
                        lanes.saturating_mul(acc_scale.saturating_add(1))
                    } else if it.is_online_softmax() {
                        // Vector-max accumulation carries scalar `(max, sum)` per chain (`1` chain
                        // when `vector_width > 1`, `scalar_chains` when `vector_width == 1`).
                        let chains = if vector_width > 1 { 1 } else { scalar_chains };
                        u32::try_from(it.accumulator_state_arity)
                            .unwrap_or(u32::MAX)
                            .saturating_mul(chains)
                            .saturating_mul(acc_scale)
                    } else {
                        let item_regs = if vector_width > 1
                            && matches!(it.kind, ReduceItemKind::WelfordReduce)
                        {
                            // Uniform-weight `WelfordReduce` folds/CSEs per-lane weights across
                            // vector lanes (`mean` + `m2` vectors + 1 shared weight scalar).
                            lanes.saturating_mul(2).saturating_add(1)
                        } else {
                            u32::try_from(it.accumulator_state_arity)
                                .unwrap_or(u32::MAX)
                                .saturating_mul(lanes)
                        };
                        item_regs.saturating_mul(acc_scale)
                    }
                })
                .fold(0u32, u32::saturating_add);
            let temp_regs = self.coupled_working_temp_regs(vector_width, acc_scale);
            acc_regs
                .saturating_sub(scalar_chains)
                .saturating_add(temp_regs)
        }
    }

    /// Total per-unit accumulator + working-temporary registers live inside `Streaming` mode.
    pub fn streaming_acc_and_temp_regs(&self, vector_width: usize, acc_regs_per_lane: u32) -> u32 {
        let acc_scale = acc_regs_per_lane.max(1);
        if self.is_all_scalar() {
            let m = self.items.len();
            self.items
                .iter()
                .map(|it| it.streaming_accumulator_regs(vector_width, m, acc_scale))
                .fold(0u32, u32::saturating_add)
        } else {
            let lanes = if vector_width > 1 {
                u32::try_from(vector_width).unwrap_or(u32::MAX)
            } else {
                4
            };
            let welford_reduce_only = self.has_welford_reduce_only();
            let acc_regs: u32 = self
                .items
                .iter()
                .map(|it| {
                    if it.is_indexed() {
                        lanes.saturating_mul(acc_scale.saturating_add(1))
                    } else if it.is_online_softmax() {
                        let chains = if vector_width > 1 { 1 } else { 4 };
                        u32::try_from(it.accumulator_state_arity)
                            .unwrap_or(u32::MAX)
                            .saturating_mul(chains)
                            .saturating_mul(acc_scale)
                    } else {
                        let item_regs = if vector_width > 1
                            && welford_reduce_only
                            && matches!(it.kind, ReduceItemKind::WelfordReduce)
                        {
                            // Scalar-weight WelfordReduce streaming path (matches `ownership.rs`:
                            // only used when `has_welford_reduce_only()`).
                            lanes.saturating_mul(2).saturating_add(1)
                        } else {
                            u32::try_from(it.accumulator_state_arity)
                                .unwrap_or(u32::MAX)
                                .saturating_mul(lanes)
                        };
                        item_regs.saturating_mul(acc_scale)
                    }
                })
                .fold(0u32, u32::saturating_add);
            acc_regs.saturating_add(self.coupled_working_temp_regs(vector_width, acc_scale))
        }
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

    /// Whether any barrier in this spec contains a coupled Welford reduction item.
    pub fn has_welford(&self) -> bool {
        self.barriers.iter().any(BarrierSpec::has_welford)
    }

    /// Whether any barrier in this spec contains a coupled `ArgMax`/`ArgMin` item.
    pub fn has_indexed(&self) -> bool {
        self.barriers.iter().any(BarrierSpec::has_indexed)
    }

    /// Whether any barrier in this spec contains a coupled online softmax item.
    pub fn has_online_softmax(&self) -> bool {
        self.barriers.iter().any(BarrierSpec::has_online_softmax)
    }

    /// Maximum total projected `u32` winning indices in any single barrier.
    pub fn max_index_arity(&self) -> usize {
        self.barriers
            .iter()
            .map(BarrierSpec::total_index_arity)
            .max()
            .unwrap_or(0)
    }

    /// Peak extra accumulator + temporary registers above a single scalar item across all barriers
    /// in `HeldRow` mode.
    pub fn max_held_extra_acc_and_temp_regs(
        &self,
        vector_width: usize,
        scalar_chains: u32,
        acc_regs_per_lane: u32,
        lines_per_unit: usize,
    ) -> u32 {
        self.barriers
            .iter()
            .map(|b| {
                b.held_extra_acc_and_temp_regs(
                    vector_width,
                    scalar_chains,
                    acc_regs_per_lane,
                    lines_per_unit,
                )
            })
            .max()
            .unwrap_or(0)
    }

    /// Peak total accumulator + temporary registers across all barriers in `Streaming` mode.
    pub fn max_streaming_acc_and_temp_regs(
        &self,
        vector_width: usize,
        acc_regs_per_lane: u32,
    ) -> u32 {
        self.barriers
            .iter()
            .map(|b| b.streaming_acc_and_temp_regs(vector_width, acc_regs_per_lane))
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
    /// (`1` scalar per scalar/indexed item; `3` projected components per coupled Welford item).
    /// `reduced_indices` is a flat `Sequence<u32>` ordered by indexed items (`1` `u32` index per
    /// `ArgMax`/`ArgMin` item; empty when the barrier has no indexed items).
    /// `outer_words` has length `spec.total_outer_live_words` and persists across barriers.
    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        reduced_indices: &Sequence<u32>,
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
