//! Balanced cooperative row-ownership microkernels for composed reductions.
//!
//! Covers all four ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`) in both
//! register-held (`HeldRow`, with in-place cross-barrier dead-slot reuse) and re-read
//! (`Streaming`) execution modes over the barrier-indexed [`ComposeProgram`] contract.
//!
//! - In-unit accumulation uses balanced multi-accumulator / pairwise trees (4-way in `HeldRow`
//!   and `N == 1` or `M_k >= 2` streaming, pairwise oct-tree in `UnitStreaming`, 2-way vector in
//!   `M_k == 1, N > 1` streaming).
//! - Cross-unit reduction folds vector lanes via pairwise [`Monoid::reduce`] and reduces across
//!   units with scalar warp-shuffle trees (`Carrier::across` over `UnitShare::Plane` /
//!   `UnitShare::Group`) and balanced plane-0 warp-shuffle trees (sharing one `Shared<[Acc]>`
//!   slab and one `sync_cube()` across all `M_k` parallel items in a barrier).
//! - `eval_outer` runs once on the row leader per barrier and broadcasts `outer_live_words`
//!   32-bit words into the persistent `outer_words: Sequence<u32>`.

use crate::compose::{
    BarrierSpec, ComposeHeldShape, ComposeProgram, ComposeSpec, HeldLineFamily, HeldRow,
    ReduceItemKind, RetentionSummary,
};
use crate::reduce::{ReduceOperation, read_mapped};
use cubecl::ir::ElemType;
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Carrier, Indexed, Monoid, OnlineSoftmaxPair, Welford};
use cubecl::{self as cubecl, CubeType, cube, prelude::*};
use cubek_std::Hardware;

/// Work item shared by composed-reduction microkernels and routines.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ComposeWorkItem {
    /// Complete barrier/item/broadcast specification (`K >= 1`, `M_k >= 1`).
    pub spec: ComposeSpec,
    /// Cross-barrier liveness and retention/reload summary.
    pub retention: RetentionSummary,
    /// Accumulator element type (`f32` for Milestone 2A float reductions).
    pub accumulator: ElemType,
    /// Primary full-domain storage element type (governs vector width ceiling and demand bytes).
    pub storage: ElemType,
}

/// How a [`CubeGroups`](crate::compose::CubeGroupsComposeConfig) row-group reduces its partials
/// and broadcasts `outer_live` words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GroupReduce {
    /// Group fits inside a single plane (`units <= plane_dim`, power of two): warp XOR shuffles
    /// via `UnitShare::Group` and leader broadcast via `plane_shuffle`, with zero shared memory
    /// and zero `sync_cube`.
    Shuffles,
    /// No committed plane width: shared-memory balanced halving tree and shared `outer_live`
    /// broadcast, portable across every backend.
    Halving,
}

impl GroupReduce {
    /// Selects the cooperative reduction mechanism for a power-of-two group of `units` on `hw`.
    pub fn of(hw: &Hardware, units: usize) -> Self {
        match hw.plane_dim() {
            Ok(lanes) if units <= lanes as usize => Self::Shuffles,
            _ => Self::Halving,
        }
    }

    /// Bytes of shared memory per group required for reduction partials and `outer_live` broadcast
    /// (single-item convenience form).
    pub fn shared_bytes_per_group(
        &self,
        units: usize,
        acc_bytes: usize,
        outer_live_words: usize,
    ) -> usize {
        self.shared_bytes_per_group_for_items(units, 1, acc_bytes, outer_live_words)
    }

    /// Bytes of shared memory per group for `max_result_arity` parallel result scalars and
    /// `max_broadcast_words` outer broadcast words.
    pub fn shared_bytes_per_group_for_items(
        &self,
        units: usize,
        max_result_arity: usize,
        acc_bytes: usize,
        max_broadcast_words: usize,
    ) -> usize {
        self.shared_bytes_per_group_for_spec(
            units,
            max_result_arity,
            acc_bytes,
            0,
            max_broadcast_words,
        )
    }

    /// Bytes of shared memory per group for `max_result_arity` parallel result scalars,
    /// `max_index_arity` parallel `u32` indexed slots, and `max_broadcast_words` outer broadcast
    /// words.
    pub fn shared_bytes_per_group_for_spec(
        &self,
        units: usize,
        max_result_arity: usize,
        acc_bytes: usize,
        max_index_arity: usize,
        max_broadcast_words: usize,
    ) -> usize {
        match self {
            Self::Shuffles => 0,
            Self::Halving => {
                units * max_result_arity.max(1) * acc_bytes
                    + units * max_index_arity * size_of::<u32>()
                    + max_broadcast_words.max(1) * size_of::<u32>()
            }
        }
    }
}

/// Finalizes a reduced scalar according to `operation` (dividing by `reduced_extent` for `Mean`;
/// identity for `Sum`, `Prod`, `Max`, `Min`, etc.).
#[cube]
fn finalize_reduced<Acc: Numeric>(
    total: Acc,
    reduced_extent: usize,
    #[comptime] operation: ReduceOperation,
) -> Acc {
    match comptime!(operation) {
        ReduceOperation::Mean => total / Acc::cast_from(reduced_extent),
        _ => total,
    }
}

/// Allocates a compile-time [`Sequence<u32>`] of `total_outer_live_words` zero-initialized words.
#[cube]
fn init_outer_words(#[comptime] total_outer_live_words: usize) -> Sequence<u32> {
    let mut words = Sequence::<u32>::new();
    #[unroll]
    for _ in 0usize..comptime!(total_outer_live_words) {
        words.push(0u32);
    }
    words
}

/// Projected scalar partials returned by a single-barrier unit pass: flat value results
/// (`total_result_arity`) plus flat `u32` indices (`total_index_arity`, empty when the barrier
/// contains no indexed items).
#[derive(CubeType)]
struct BarrierPartials<Acc: Numeric> {
    values: Sequence<Acc>,
    indices: Sequence<u32>,
}

/// Allocates a compile-time [`Sequence<Acc>`] initialized to each item's exact edge identity
/// across all projected results in `barrier_spec` (`1` entry per scalar/indexed item, `3` entries
/// `(0, 0, 0)` per coupled Welford item).
#[cube]
fn init_barrier_accs<Acc: Numeric>(#[comptime] barrier_spec: BarrierSpec) -> Sequence<Acc> {
    let mut accs = Sequence::<Acc>::new();
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                accs.push(Monoid::identity::<Acc>(comptime!(op.edge_monoid())));
            }
            ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                let zero = Acc::from_int(0);
                accs.push(zero);
                accs.push(zero);
                accs.push(zero);
            }
            ReduceItemKind::ArgMax => {
                accs.push(Monoid::identity::<Acc>(Monoid::Max));
            }
            ReduceItemKind::ArgMin => {
                accs.push(Monoid::identity::<Acc>(Monoid::Min));
            }
            ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                accs.push(Acc::cast_from(f32::NEG_INFINITY));
                accs.push(Acc::from_int(0));
            }
        }
    }
    accs
}

/// Allocates a compile-time [`Sequence<u32>`] initialized to `u32::MAX` for each indexed item in
/// `barrier_spec` (empty when `!barrier_spec.has_indexed()`).
#[cube]
fn init_barrier_indices(#[comptime] barrier_spec: BarrierSpec) -> Sequence<u32> {
    let mut idxs = Sequence::<u32>::new();
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        if comptime!(barrier_spec.items[m].is_indexed()) {
            idxs.push(u32::MAX);
        }
    }
    idxs
}

/// Allocates vector-width scalar accumulators for scalar items co-resident in a coupled barrier,
/// using each operation's `edge_monoid` identity.
#[cube]
fn init_coupled_scalar_vecs<Acc: Numeric, N: Size>(
    #[comptime] barrier_spec: BarrierSpec,
) -> Sequence<Vector<Acc, N>> {
    let mut accs = Sequence::<Vector<Acc, N>>::new();
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        if let ReduceItemKind::Scalar(op) = comptime!(barrier_spec.items[m].kind) {
            accs.push(Vector::<Acc, N>::new(Monoid::identity::<Acc>(comptime!(
                op.edge_monoid()
            ))));
        }
    }
    accs
}

/// Allocates vector-width [`Welford<Acc, N>`] accumulators for Welford items in a coupled barrier.
#[cube]
fn init_coupled_welford_vecs<Acc: Numeric, N: Size>(
    #[comptime] barrier_spec: BarrierSpec,
) -> Sequence<Welford<Acc, N>> {
    let mut accs = Sequence::<Welford<Acc, N>>::new();
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        if comptime!(barrier_spec.items[m].is_welford()) {
            accs.push(Welford::<Acc, N>::identity());
        }
    }
    accs
}

/// Allocates vector-width [`Indexed<Acc, N>`] accumulators initialized to complete identity pairs
/// `(Monoid::identity, u32::MAX)` for `ArgMax`/`ArgMin` items in a coupled barrier.
#[cube]
fn init_coupled_indexed_vecs<Acc: Numeric, N: Size>(
    #[comptime] barrier_spec: BarrierSpec,
) -> Sequence<Indexed<Acc, N>> {
    let mut accs = Sequence::<Indexed<Acc, N>>::new();
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        if let Some(monoid) = comptime!(barrier_spec.items[m].indexed_monoid()) {
            accs.push(Indexed::<Acc, N>::identity(monoid));
        }
    }
    accs
}

/// Allocates scalar [`OnlineSoftmaxPair<Acc, Const<1>>`] accumulators initialized to `(-inf, 0.0)`
/// for online softmax items in a coupled barrier (vector-max accumulation folds each `N`-element
/// vector into 2 scalar registers).
#[cube]
fn init_coupled_online_softmax_accs<Acc: Numeric>(
    #[comptime] barrier_spec: BarrierSpec,
) -> Sequence<OnlineSoftmaxPair<Acc, Const<1>>> {
    let mut accs = Sequence::<OnlineSoftmaxPair<Acc, Const<1>>>::new();
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        if comptime!(barrier_spec.items[m].is_online_softmax()) {
            accs.push(OnlineSoftmaxPair::<Acc, Const<1>>::identity());
        }
    }
    accs
}

/// Builds a validity-aware [`Indexed<Acc, N>`] line from `vals` at `line`, pairing each lane
/// `pos = line * N + lane < reduced_extent` with `(vals[lane], pos as u32)` and any out-of-bounds
/// lane with the complete identity pair `(Monoid::identity(monoid), u32::MAX)`.
#[cube]
fn make_indexed_line<Acc: Numeric, N: Size>(
    vals: Vector<Acc, N>,
    line: usize,
    reduced_extent: usize,
    #[comptime] monoid: Monoid,
) -> Indexed<Acc, N> {
    let base = line * N::value();
    let id_val = Monoid::identity::<Acc>(monoid);
    let mut out_val = Vector::<Acc, N>::new(id_val);
    let mut out_idx = Vector::<u32, N>::new(u32::MAX);
    #[unroll]
    for lane in 0usize..N::value() {
        let pos = base + lane;
        let valid = pos < reduced_extent;
        out_val.insert(lane, select(valid, vals.extract(lane), id_val));
        out_idx.insert(lane, select(valid, pos as u32, u32::MAX));
    }
    Indexed::<Acc, N>::new(out_val, out_idx)
}

/// Initializes coupled barrier accumulators from the first active line's inputs (`Welford::single`
/// peel for `WelfordReduce`, `Welford::from_partial` for `WelfordCombine`, validity-aware
/// [`make_indexed_line`] for `ArgMax`/`ArgMin`, direct mapped vector for co-resident `Scalar`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn accum_coupled_first<Acc: Numeric, N: Size>(
    inputs: &Sequence<Vector<Acc, N>>,
    scalar_accs: &mut Sequence<Vector<Acc, N>>,
    welford_accs: &mut Sequence<Welford<Acc, N>>,
    indexed_accs: &mut Sequence<Indexed<Acc, N>>,
    online_softmax_accs: &mut Sequence<OnlineSoftmaxPair<Acc, Const<1>>>,
    line: usize,
    reduced_extent: usize,
    #[comptime] barrier_spec: BarrierSpec,
) {
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        let in_off = comptime!(barrier_spec.input_offset(m));
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let s_slot = comptime!(barrier_spec.scalar_slot(m));
                let mapped = read_mapped::<Acc, N>(*inputs.index(in_off), comptime!(op.read_map()));
                *scalar_accs.index_mut(s_slot) = mapped;
            }
            ReduceItemKind::WelfordReduce => {
                let w_slot = comptime!(barrier_spec.welford_slot(m));
                let x = *inputs.index(in_off);
                *welford_accs.index_mut(w_slot) = Welford::<Acc, N>::single(x);
            }
            ReduceItemKind::WelfordCombine => {
                let w_slot = comptime!(barrier_spec.welford_slot(m));
                let p = Welford::<Acc, N>::from_partial(
                    *inputs.index(in_off),
                    *inputs.index(comptime!(in_off + 1)),
                    *inputs.index(comptime!(in_off + 2)),
                );
                *welford_accs.index_mut(w_slot) = p;
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let i_slot = comptime!(barrier_spec.indexed_slot(m));
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let x = *inputs.index(in_off);
                *indexed_accs.index_mut(i_slot) =
                    make_indexed_line::<Acc, N>(x, line, reduced_extent, monoid);
            }
            ReduceItemKind::OnlineSoftmaxReduce => {
                let o_slot = comptime!(barrier_spec.online_softmax_slot(m));
                let x = *inputs.index(in_off);
                *online_softmax_accs.index_mut(o_slot) =
                    OnlineSoftmaxPair::<Acc, Const<1>>::identity().accumulate_vector::<N>(x);
            }
            ReduceItemKind::OnlineSoftmaxCombine => {
                let o_slot = comptime!(barrier_spec.online_softmax_slot(m));
                let m_vec = *inputs.index(in_off);
                let s_vec = *inputs.index(comptime!(in_off + 1));
                *online_softmax_accs.index_mut(o_slot) =
                    OnlineSoftmaxPair::<Acc, Const<1>>::identity()
                        .accumulate_partial_vector::<N>(m_vec, s_vec);
            }
        }
    }
}

/// Updates coupled barrier accumulators with a subsequent active line's inputs.
#[cube]
#[allow(clippy::too_many_arguments)]
fn accum_coupled_next<Acc: Numeric, N: Size>(
    inputs: &Sequence<Vector<Acc, N>>,
    scalar_accs: &mut Sequence<Vector<Acc, N>>,
    welford_accs: &mut Sequence<Welford<Acc, N>>,
    indexed_accs: &mut Sequence<Indexed<Acc, N>>,
    online_softmax_accs: &mut Sequence<OnlineSoftmaxPair<Acc, Const<1>>>,
    line: usize,
    reduced_extent: usize,
    #[comptime] barrier_spec: BarrierSpec,
) {
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        let in_off = comptime!(barrier_spec.input_offset(m));
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let s_slot = comptime!(barrier_spec.scalar_slot(m));
                let monoid = comptime!(op.monoid());
                let mapped = read_mapped::<Acc, N>(*inputs.index(in_off), comptime!(op.read_map()));
                let cur = *scalar_accs.index(s_slot);
                *scalar_accs.index_mut(s_slot) = monoid.combine::<Vector<Acc, N>>(cur, mapped);
            }
            ReduceItemKind::WelfordReduce => {
                let w_slot = comptime!(barrier_spec.welford_slot(m));
                let x = *inputs.index(in_off);
                let cur = *welford_accs.index(w_slot);
                *welford_accs.index_mut(w_slot) = cur.accumulate_value(x);
            }
            ReduceItemKind::WelfordCombine => {
                let w_slot = comptime!(barrier_spec.welford_slot(m));
                let p = Welford::<Acc, N>::from_partial(
                    *inputs.index(in_off),
                    *inputs.index(comptime!(in_off + 1)),
                    *inputs.index(comptime!(in_off + 2)),
                );
                let cur = *welford_accs.index(w_slot);
                *welford_accs.index_mut(w_slot) = Welford::<Acc, N>::combine(cur, p);
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let i_slot = comptime!(barrier_spec.indexed_slot(m));
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let x = *inputs.index(in_off);
                let cur = *indexed_accs.index(i_slot);
                let next = make_indexed_line::<Acc, N>(x, line, reduced_extent, monoid);
                *indexed_accs.index_mut(i_slot) =
                    Indexed::<Acc, N>::combine_later(cur, next, monoid);
            }
            ReduceItemKind::OnlineSoftmaxReduce => {
                let o_slot = comptime!(barrier_spec.online_softmax_slot(m));
                let x = *inputs.index(in_off);
                let cur = *online_softmax_accs.index(o_slot);
                *online_softmax_accs.index_mut(o_slot) = cur.accumulate_vector::<N>(x);
            }
            ReduceItemKind::OnlineSoftmaxCombine => {
                let o_slot = comptime!(barrier_spec.online_softmax_slot(m));
                let m_vec = *inputs.index(in_off);
                let s_vec = *inputs.index(comptime!(in_off + 1));
                let cur = *online_softmax_accs.index(o_slot);
                *online_softmax_accs.index_mut(o_slot) =
                    cur.accumulate_partial_vector::<N>(m_vec, s_vec);
            }
        }
    }
}

/// Combines a second active line pairwise into coupled barrier accumulators
/// (`Welford::combine(cur, Welford::single(x))` for `WelfordReduce`, avoiding online
/// `b - mean` offset cancellation when `lines_per_unit == 2`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn accum_coupled_combine_line<Acc: Numeric, N: Size>(
    inputs: &Sequence<Vector<Acc, N>>,
    scalar_accs: &mut Sequence<Vector<Acc, N>>,
    welford_accs: &mut Sequence<Welford<Acc, N>>,
    indexed_accs: &mut Sequence<Indexed<Acc, N>>,
    online_softmax_accs: &mut Sequence<OnlineSoftmaxPair<Acc, Const<1>>>,
    line: usize,
    reduced_extent: usize,
    #[comptime] barrier_spec: BarrierSpec,
) {
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        let in_off = comptime!(barrier_spec.input_offset(m));
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let s_slot = comptime!(barrier_spec.scalar_slot(m));
                let monoid = comptime!(op.monoid());
                let mapped = read_mapped::<Acc, N>(*inputs.index(in_off), comptime!(op.read_map()));
                let cur = *scalar_accs.index(s_slot);
                *scalar_accs.index_mut(s_slot) = monoid.combine::<Vector<Acc, N>>(cur, mapped);
            }
            ReduceItemKind::WelfordReduce => {
                let w_slot = comptime!(barrier_spec.welford_slot(m));
                let x = *inputs.index(in_off);
                let cur = *welford_accs.index(w_slot);
                *welford_accs.index_mut(w_slot) =
                    Welford::<Acc, N>::combine(cur, Welford::<Acc, N>::single(x));
            }
            ReduceItemKind::WelfordCombine => {
                let w_slot = comptime!(barrier_spec.welford_slot(m));
                let p = Welford::<Acc, N>::from_partial(
                    *inputs.index(in_off),
                    *inputs.index(comptime!(in_off + 1)),
                    *inputs.index(comptime!(in_off + 2)),
                );
                let cur = *welford_accs.index(w_slot);
                *welford_accs.index_mut(w_slot) = Welford::<Acc, N>::combine(cur, p);
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let i_slot = comptime!(barrier_spec.indexed_slot(m));
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let x = *inputs.index(in_off);
                let cur = *indexed_accs.index(i_slot);
                let next = make_indexed_line::<Acc, N>(x, line, reduced_extent, monoid);
                *indexed_accs.index_mut(i_slot) =
                    Indexed::<Acc, N>::combine_later(cur, next, monoid);
            }
            ReduceItemKind::OnlineSoftmaxReduce => {
                let o_slot = comptime!(barrier_spec.online_softmax_slot(m));
                let x = *inputs.index(in_off);
                let cur = *online_softmax_accs.index(o_slot);
                *online_softmax_accs.index_mut(o_slot) = cur.accumulate_vector::<N>(x);
            }
            ReduceItemKind::OnlineSoftmaxCombine => {
                let o_slot = comptime!(barrier_spec.online_softmax_slot(m));
                let m_vec = *inputs.index(in_off);
                let s_vec = *inputs.index(comptime!(in_off + 1));
                let cur = *online_softmax_accs.index(o_slot);
                *online_softmax_accs.index_mut(o_slot) =
                    cur.accumulate_partial_vector::<N>(m_vec, s_vec);
            }
        }
    }
}

/// Immediately folds a single active line's barrier inputs into projected scalar partials without
/// keeping per-item vector accumulators live across items (used when `lines_per_unit == 1`).
#[cube]
fn pack_coupled_single_line<Acc: Numeric, N: Size>(
    inputs: &Sequence<Vector<Acc, N>>,
    line: usize,
    reduced_extent: usize,
    #[comptime] barrier_spec: BarrierSpec,
) -> BarrierPartials<Acc> {
    let m_items = comptime!(barrier_spec.items.len());
    let mut values = Sequence::<Acc>::new();
    let mut indices = Sequence::<u32>::new();
    #[unroll]
    for m in 0usize..m_items {
        let in_off = comptime!(barrier_spec.input_offset(m));
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let mapped = read_mapped::<Acc, N>(*inputs.index(in_off), comptime!(op.read_map()));
                values.push(Monoid::reduce::<Acc, N>(
                    mapped,
                    N::value(),
                    comptime!(op.monoid()),
                ));
            }
            ReduceItemKind::WelfordReduce => {
                let x = *inputs.index(in_off);
                let folded = Welford::<Acc, N>::single(x).reduce_lanes();
                values.push(folded.scalar_mean());
                values.push(folded.scalar_m2());
                values.push(folded.scalar_weight());
            }
            ReduceItemKind::WelfordCombine => {
                let p = Welford::<Acc, N>::from_partial(
                    *inputs.index(in_off),
                    *inputs.index(comptime!(in_off + 1)),
                    *inputs.index(comptime!(in_off + 2)),
                );
                let folded = p.reduce_lanes();
                values.push(folded.scalar_mean());
                values.push(folded.scalar_m2());
                values.push(folded.scalar_weight());
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let x = *inputs.index(in_off);
                let folded = make_indexed_line::<Acc, N>(x, line, reduced_extent, monoid)
                    .reduce_lanes(monoid);
                values.push(folded.scalar_value());
                indices.push(folded.scalar_index());
            }
            ReduceItemKind::OnlineSoftmaxReduce => {
                let x = *inputs.index(in_off);
                let folded =
                    OnlineSoftmaxPair::<Acc, Const<1>>::identity().accumulate_vector::<N>(x);
                values.push(folded.scalar_max());
                values.push(folded.scalar_sum());
            }
            ReduceItemKind::OnlineSoftmaxCombine => {
                let m_vec = *inputs.index(in_off);
                let s_vec = *inputs.index(comptime!(in_off + 1));
                let folded = OnlineSoftmaxPair::<Acc, Const<1>>::identity()
                    .accumulate_partial_vector::<N>(m_vec, s_vec);
                values.push(folded.scalar_max());
                values.push(folded.scalar_sum());
            }
        }
    }
    BarrierPartials::<Acc> { values, indices }
}

/// Allocates mutable scalar result cells initialized to each item's edge identity across all
/// projected results in `barrier_spec`.
#[cube]
fn init_barrier_acc_cells<Acc: Numeric>(
    #[comptime] barrier_spec: BarrierSpec,
) -> Sequence<RuntimeCell<Acc>> {
    let mut cells = Sequence::<RuntimeCell<Acc>>::new();
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                cells.push(RuntimeCell::new(Monoid::identity::<Acc>(comptime!(
                    op.edge_monoid()
                ))));
            }
            ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                cells.push(RuntimeCell::new(Acc::from_int(0)));
                cells.push(RuntimeCell::new(Acc::from_int(0)));
                cells.push(RuntimeCell::new(Acc::from_int(0)));
            }
            ReduceItemKind::ArgMax => {
                cells.push(RuntimeCell::new(Monoid::identity::<Acc>(Monoid::Max)));
            }
            ReduceItemKind::ArgMin => {
                cells.push(RuntimeCell::new(Monoid::identity::<Acc>(Monoid::Min)));
            }
            ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                cells.push(RuntimeCell::new(Acc::cast_from(f32::NEG_INFINITY)));
                cells.push(RuntimeCell::new(Acc::from_int(0)));
            }
        }
    }
    cells
}

/// Allocates mutable `u32` index cells initialized to `u32::MAX` for indexed items in
/// `barrier_spec`.
#[cube]
fn init_barrier_index_cells(#[comptime] barrier_spec: BarrierSpec) -> Sequence<RuntimeCell<u32>> {
    let mut cells = Sequence::<RuntimeCell<u32>>::new();
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        if comptime!(barrier_spec.items[m].is_indexed()) {
            cells.push(RuntimeCell::new(u32::MAX));
        }
    }
    cells
}

/// Folds a single active line's barrier inputs directly into mutable scalar result and index
/// cells.
#[cube]
fn fold_coupled_single_line_into_cells<Acc: Numeric, N: Size>(
    inputs: &Sequence<Vector<Acc, N>>,
    out: &Sequence<RuntimeCell<Acc>>,
    out_indices: &Sequence<RuntimeCell<u32>>,
    line: usize,
    reduced_extent: usize,
    #[comptime] barrier_spec: BarrierSpec,
) {
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        let in_off = comptime!(barrier_spec.input_offset(m));
        let res_off = comptime!(barrier_spec.result_offset(m));
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let mapped = read_mapped::<Acc, N>(*inputs.index(in_off), comptime!(op.read_map()));
                out.index(res_off).store(Monoid::reduce::<Acc, N>(
                    mapped,
                    N::value(),
                    comptime!(op.monoid()),
                ));
            }
            ReduceItemKind::WelfordReduce => {
                let x = *inputs.index(in_off);
                let folded = Welford::<Acc, N>::single(x).reduce_lanes();
                out.index(res_off).store(folded.scalar_mean());
                out.index(comptime!(res_off + 1)).store(folded.scalar_m2());
                out.index(comptime!(res_off + 2))
                    .store(folded.scalar_weight());
            }
            ReduceItemKind::WelfordCombine => {
                let p = Welford::<Acc, N>::from_partial(
                    *inputs.index(in_off),
                    *inputs.index(comptime!(in_off + 1)),
                    *inputs.index(comptime!(in_off + 2)),
                );
                let folded = p.reduce_lanes();
                out.index(res_off).store(folded.scalar_mean());
                out.index(comptime!(res_off + 1)).store(folded.scalar_m2());
                out.index(comptime!(res_off + 2))
                    .store(folded.scalar_weight());
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let idx_slot = comptime!(barrier_spec.indexed_slot(m));
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let x = *inputs.index(in_off);
                let folded = make_indexed_line::<Acc, N>(x, line, reduced_extent, monoid)
                    .reduce_lanes(monoid);
                out.index(res_off).store(folded.scalar_value());
                out_indices.index(idx_slot).store(folded.scalar_index());
            }
            ReduceItemKind::OnlineSoftmaxReduce => {
                let x = *inputs.index(in_off);
                let folded =
                    OnlineSoftmaxPair::<Acc, Const<1>>::identity().accumulate_vector::<N>(x);
                out.index(res_off).store(folded.scalar_max());
                out.index(comptime!(res_off + 1)).store(folded.scalar_sum());
            }
            ReduceItemKind::OnlineSoftmaxCombine => {
                let m_vec = *inputs.index(in_off);
                let s_vec = *inputs.index(comptime!(in_off + 1));
                let folded = OnlineSoftmaxPair::<Acc, Const<1>>::identity()
                    .accumulate_partial_vector::<N>(m_vec, s_vec);
                out.index(res_off).store(folded.scalar_max());
                out.index(comptime!(res_off + 1)).store(folded.scalar_sum());
            }
        }
    }
}

/// Reads mutable scalar result and index cells into [`BarrierPartials<Acc>`].
#[cube]
fn read_barrier_cells<Acc: Numeric>(
    cells: &Sequence<RuntimeCell<Acc>>,
    idx_cells: &Sequence<RuntimeCell<u32>>,
    #[comptime] barrier_spec: BarrierSpec,
) -> BarrierPartials<Acc> {
    let total = comptime!(barrier_spec.total_result_arity());
    let total_idx = comptime!(barrier_spec.total_index_arity());
    let mut values = Sequence::<Acc>::new();
    #[unroll]
    for idx in 0usize..total {
        values.push(cells.index(idx).read());
    }
    let mut indices = Sequence::<u32>::new();
    #[unroll]
    for idx in 0usize..total_idx {
        indices.push(idx_cells.index(idx).read());
    }
    BarrierPartials::<Acc> { values, indices }
}

/// Combines two independent coupled accumulator chains (`dst = combine(dst, src)`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn merge_coupled_chains<Acc: Numeric, N: Size>(
    dst_scalar: &mut Sequence<Vector<Acc, N>>,
    dst_welford: &mut Sequence<Welford<Acc, N>>,
    dst_indexed: &mut Sequence<Indexed<Acc, N>>,
    dst_online_softmax: &mut Sequence<OnlineSoftmaxPair<Acc, Const<1>>>,
    src_scalar: &Sequence<Vector<Acc, N>>,
    src_welford: &Sequence<Welford<Acc, N>>,
    src_indexed: &Sequence<Indexed<Acc, N>>,
    src_online_softmax: &Sequence<OnlineSoftmaxPair<Acc, Const<1>>>,
    #[comptime] barrier_spec: BarrierSpec,
) {
    let m_items = comptime!(barrier_spec.items.len());
    #[unroll]
    for m in 0usize..m_items {
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let s_slot = comptime!(barrier_spec.scalar_slot(m));
                let monoid = comptime!(op.monoid());
                let a = *dst_scalar.index(s_slot);
                let b = *src_scalar.index(s_slot);
                *dst_scalar.index_mut(s_slot) = monoid.combine::<Vector<Acc, N>>(a, b);
            }
            ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                let w_slot = comptime!(barrier_spec.welford_slot(m));
                let a = *dst_welford.index(w_slot);
                let b = *src_welford.index(w_slot);
                *dst_welford.index_mut(w_slot) = Welford::<Acc, N>::combine(a, b);
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let i_slot = comptime!(barrier_spec.indexed_slot(m));
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let a = *dst_indexed.index(i_slot);
                let b = *src_indexed.index(i_slot);
                *dst_indexed.index_mut(i_slot) = Indexed::<Acc, N>::combine(a, b, monoid);
            }
            ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                let o_slot = comptime!(barrier_spec.online_softmax_slot(m));
                let a = *dst_online_softmax.index(o_slot);
                let b = *src_online_softmax.index(o_slot);
                *dst_online_softmax.index_mut(o_slot) =
                    OnlineSoftmaxPair::<Acc, Const<1>>::combine(a, b);
            }
        }
    }
}

/// Folds each unit's vector-lane accumulators once after the line loop and packs projected scalar
/// partials into [`BarrierPartials<Acc>`].
#[cube]
fn pack_coupled_partials<Acc: Numeric, N: Size>(
    scalar_accs: &Sequence<Vector<Acc, N>>,
    welford_accs: &Sequence<Welford<Acc, N>>,
    indexed_accs: &Sequence<Indexed<Acc, N>>,
    online_softmax_accs: &Sequence<OnlineSoftmaxPair<Acc, Const<1>>>,
    #[comptime] barrier_spec: BarrierSpec,
) -> BarrierPartials<Acc> {
    let m_items = comptime!(barrier_spec.items.len());
    let mut values = Sequence::<Acc>::new();
    let mut indices = Sequence::<u32>::new();
    #[unroll]
    for m in 0usize..m_items {
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let s_slot = comptime!(barrier_spec.scalar_slot(m));
                values.push(Monoid::reduce::<Acc, N>(
                    *scalar_accs.index(s_slot),
                    N::value(),
                    comptime!(op.monoid()),
                ));
            }
            ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                let w_slot = comptime!(barrier_spec.welford_slot(m));
                let folded = welford_accs.index(w_slot).reduce_lanes();
                values.push(folded.scalar_mean());
                values.push(folded.scalar_m2());
                values.push(folded.scalar_weight());
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let i_slot = comptime!(barrier_spec.indexed_slot(m));
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let folded = indexed_accs.index(i_slot).reduce_lanes(monoid);
                values.push(folded.scalar_value());
                indices.push(folded.scalar_index());
            }
            ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                let o_slot = comptime!(barrier_spec.online_softmax_slot(m));
                let folded = *online_softmax_accs.index(o_slot);
                values.push(folded.scalar_max());
                values.push(folded.scalar_sum());
            }
        }
    }
    BarrierPartials::<Acc> { values, indices }
}

/// Coupled-barrier `HeldRow` pass (active row, compile-time first-element peel):
/// keeps coupled accumulators (`Welford<Acc, N>` / `Indexed<Acc, N>`) per vector lane when
/// `N > 1`, or `1`/`2`/`4` independent scalar chains when `N == 1`, folding vector lanes once
/// after the loop.
#[cube]
#[allow(clippy::if_same_then_else)]
#[allow(clippy::too_many_arguments)]
fn held_pass_barrier_coupled_active<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    unit: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    held: &mut HeldRow<<P::Held as HeldLineFamily>::Line<N>>,
    outer_words: &Sequence<u32>,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) -> BarrierPartials<Acc> {
    let n_lines = comptime!(shape.lines_per_unit);
    let units = comptime!(shape.units);
    let width = N::value();

    if comptime!(n_lines == 1) {
        if comptime!(shape.exact_multiple) {
            let mut inputs = Sequence::<Vector<Acc, N>>::new();
            P::eval_barrier_held::<Acc, N>(
                arg,
                row,
                unit,
                held.get_mut(0usize),
                outer_words,
                &mut inputs,
                barrier,
            );
            pack_coupled_single_line::<Acc, N>(&inputs, unit, reduced_extent, barrier_spec)
        } else {
            let out = init_barrier_acc_cells::<Acc>(comptime!(barrier_spec.clone()));
            let out_indices = init_barrier_index_cells(comptime!(barrier_spec.clone()));
            if unit < lines_per_row {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    unit,
                    held.get_mut(0usize),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                fold_coupled_single_line_into_cells::<Acc, N>(
                    &inputs,
                    &out,
                    &out_indices,
                    unit,
                    reduced_extent,
                    comptime!(barrier_spec.clone()),
                );
            }
            read_barrier_cells::<Acc>(&out, &out_indices, barrier_spec)
        }
    } else if comptime!(width > 1 || n_lines <= 3) {
        let mut s0 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w0 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i0 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o0 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            if comptime!(shape.exact_multiple) {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    line,
                    held.get_mut(i),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                if comptime!(i == 0) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(n_lines == 2) {
                    accum_coupled_combine_line::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                }
            } else if line < lines_per_row {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    line,
                    held.get_mut(i),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                if comptime!(i == 0) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(n_lines == 2) {
                    accum_coupled_combine_line::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                }
            }
        }
        pack_coupled_partials::<Acc, N>(&s0, &w0, &i0, &o0, barrier_spec)
    } else if comptime!(n_lines <= 7) {
        let mut s0 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w0 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i0 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o0 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s1 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w1 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i1 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o1 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            if comptime!(shape.exact_multiple) {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    line,
                    held.get_mut(i),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                if comptime!(i == 0) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 1) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 2 == 0) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                }
            } else if line < lines_per_row {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    line,
                    held.get_mut(i),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                if comptime!(i == 0) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 1) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 2 == 0) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                }
            }
        }
        merge_coupled_chains::<Acc, N>(
            &mut s0,
            &mut w0,
            &mut i0,
            &mut o0,
            &s1,
            &w1,
            &i1,
            &o1,
            comptime!(barrier_spec.clone()),
        );
        pack_coupled_partials::<Acc, N>(&s0, &w0, &i0, &o0, barrier_spec)
    } else {
        let mut s0 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w0 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i0 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o0 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s1 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w1 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i1 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o1 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s2 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w2 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i2 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o2 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s3 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w3 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i3 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o3 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            if comptime!(shape.exact_multiple) {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    line,
                    held.get_mut(i),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                if comptime!(i == 0) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 1) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 2) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s2,
                        &mut w2,
                        &mut i2,
                        &mut o2,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 3) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s3,
                        &mut w3,
                        &mut i3,
                        &mut o3,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 4 == 0) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 4 == 1) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 4 == 2) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s2,
                        &mut w2,
                        &mut i2,
                        &mut o2,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s3,
                        &mut w3,
                        &mut i3,
                        &mut o3,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                }
            } else if line < lines_per_row {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    line,
                    held.get_mut(i),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                if comptime!(i == 0) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 1) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 2) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s2,
                        &mut w2,
                        &mut i2,
                        &mut o2,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 3) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s3,
                        &mut w3,
                        &mut i3,
                        &mut o3,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 4 == 0) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 4 == 1) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 4 == 2) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s2,
                        &mut w2,
                        &mut i2,
                        &mut o2,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s3,
                        &mut w3,
                        &mut i3,
                        &mut o3,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                }
            }
        }
        merge_coupled_chains::<Acc, N>(
            &mut s0,
            &mut w0,
            &mut i0,
            &mut o0,
            &s1,
            &w1,
            &i1,
            &o1,
            comptime!(barrier_spec.clone()),
        );
        merge_coupled_chains::<Acc, N>(
            &mut s2,
            &mut w2,
            &mut i2,
            &mut o2,
            &s3,
            &w3,
            &i3,
            &o3,
            comptime!(barrier_spec.clone()),
        );
        merge_coupled_chains::<Acc, N>(
            &mut s0,
            &mut w0,
            &mut i0,
            &mut o0,
            &s2,
            &w2,
            &i2,
            &o2,
            comptime!(barrier_spec.clone()),
        );
        pack_coupled_partials::<Acc, N>(&s0, &w0, &i0, &o0, barrier_spec)
    }
}

/// Coupled-barrier strided `Streaming` pass with branchless peeled first element:
/// keeps coupled accumulators (`Welford<Acc, N>` / `Indexed<Acc, N>`) per vector lane when
/// `N > 1`, or 4 independent scalar chains when `N == 1`, folding vector lanes once after the
/// loop.
#[cube]
#[allow(clippy::too_many_arguments)]
fn streaming_strided_pass_coupled<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    first: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    outer_words: &Sequence<u32>,
    #[comptime] stride: usize,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) -> BarrierPartials<Acc> {
    let width = N::value();
    if comptime!(width > 1 && barrier_spec.has_welford_reduce_only()) {
        // Uniform-weight `WelfordReduce` path: every lane in a vector advances by `+1` together,
        // so carry `mean` and `m2` vectors plus ONE shared scalar `w_count` instead of `N`
        // duplicate `weight` lanes (saving `N - 1` live registers and `N - 1` adds per step).
        let mut s0 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w_mean = Sequence::<RuntimeCell<Vector<Acc, N>>>::new();
        let mut w_m2 = Sequence::<RuntimeCell<Vector<Acc, N>>>::new();
        let zero_vec = Vector::<Acc, N>::new(Acc::from_int(0));
        #[unroll]
        for item_idx in 0..comptime!(barrier_spec.items.len()) {
            let item = comptime!(barrier_spec.items[item_idx]);
            if comptime!(item.is_welford()) {
                w_mean.push(RuntimeCell::new(zero_vec));
                w_m2.push(RuntimeCell::new(zero_vec));
            }
        }
        let w_count = RuntimeCell::<Acc>::new(Acc::from_int(0));
        if first < lines_per_row {
            let mut inputs = Sequence::<Vector<Acc, N>>::new();
            P::eval_barrier_streaming::<Acc, N>(arg, row, first, outer_words, &mut inputs, barrier);
            w_count.store(Acc::from_int(1));
            #[unroll]
            for item_idx in 0..comptime!(barrier_spec.items.len()) {
                let item = comptime!(barrier_spec.items[item_idx]);
                let in_off = comptime!(barrier_spec.input_offset(item_idx));
                if let Some(op) = comptime!(item.scalar_operation()) {
                    let slot = comptime!(barrier_spec.scalar_slot(item_idx));
                    let mapped =
                        read_mapped::<Acc, N>(*inputs.index(in_off), comptime!(op.read_map()));
                    *s0.index_mut(slot) = mapped;
                } else {
                    let slot = comptime!(barrier_spec.welford_slot(item_idx));
                    let x = *inputs.index(in_off);
                    let init = Welford::<Acc, N>::single(x);
                    w_mean.index(slot).store(init.mean);
                    w_m2.index(slot).store(init.m2);
                }
            }
            // Use a `RangeLoopOp` (`for`) rather than `while` so `cubecl-cpp`'s multi-pass
            // streaming `#pragma unroll 1` spill-prevention pass sees both passes.
            let extra_steps = (lines_per_row - 1usize - first) / stride;
            for step in 0usize..extra_steps {
                let line = first + (step + 1usize) * stride;
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_streaming::<Acc, N>(
                    arg,
                    row,
                    line,
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                let next_w = w_count.read() + Acc::from_int(1);
                w_count.store(next_w);
                let inv_w = Acc::from_int(1) / next_w;
                let inv_w_vec = Vector::<Acc, N>::new(inv_w);
                #[unroll]
                for item_idx in 0..comptime!(barrier_spec.items.len()) {
                    let item = comptime!(barrier_spec.items[item_idx]);
                    let in_off = comptime!(barrier_spec.input_offset(item_idx));
                    if let Some(op) = comptime!(item.scalar_operation()) {
                        let slot = comptime!(barrier_spec.scalar_slot(item_idx));
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(in_off), comptime!(op.read_map()));
                        *s0.index_mut(slot) =
                            monoid.combine::<Vector<Acc, N>>(*s0.index(slot), mapped);
                    } else {
                        let slot = comptime!(barrier_spec.welford_slot(item_idx));
                        let x = *inputs.index(in_off);
                        let prev_mean = w_mean.index(slot).read();
                        let prev_m2 = w_m2.index(slot).read();
                        let delta = x - prev_mean;
                        let next_mean = prev_mean + delta * inv_w_vec;
                        let next_m2 = prev_m2 + delta * (x - next_mean);
                        w_mean.index(slot).store(next_mean);
                        w_m2.index(slot).store(next_m2);
                    }
                }
            }
        }
        let mut w0 = Sequence::<Welford<Acc, N>>::new();
        let w_vec = Vector::<Acc, N>::new(w_count.read());
        #[unroll]
        for item_idx in 0..comptime!(barrier_spec.items.len()) {
            let item = comptime!(barrier_spec.items[item_idx]);
            if comptime!(item.is_welford()) {
                let slot = comptime!(barrier_spec.welford_slot(item_idx));
                w0.push(Welford::<Acc, N>::new(
                    w_mean.index(slot).read(),
                    w_m2.index(slot).read(),
                    w_vec,
                ));
            }
        }
        let i0 = Sequence::<Indexed<Acc, N>>::new();
        let o0 = Sequence::<OnlineSoftmaxPair<Acc, Const<1>>>::new();
        pack_coupled_partials::<Acc, N>(&s0, &w0, &i0, &o0, barrier_spec)
    } else if comptime!(width > 1) {
        let mut s0 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w0 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i0 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o0 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        if first < lines_per_row {
            let mut inputs = Sequence::<Vector<Acc, N>>::new();
            P::eval_barrier_streaming::<Acc, N>(arg, row, first, outer_words, &mut inputs, barrier);
            accum_coupled_first::<Acc, N>(
                &inputs,
                &mut s0,
                &mut w0,
                &mut i0,
                &mut o0,
                first,
                reduced_extent,
                comptime!(barrier_spec.clone()),
            );
            // Use a `RangeLoopOp` (`for`) rather than `while` so `cubecl-cpp`'s multi-pass
            // streaming `#pragma unroll 1` spill-prevention pass sees both passes.
            let extra_steps = (lines_per_row - 1usize - first) / stride;
            for step in 0usize..extra_steps {
                let line = first + (step + 1usize) * stride;
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_streaming::<Acc, N>(
                    arg,
                    row,
                    line,
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                accum_coupled_next::<Acc, N>(
                    &inputs,
                    &mut s0,
                    &mut w0,
                    &mut i0,
                    &mut o0,
                    line,
                    reduced_extent,
                    comptime!(barrier_spec.clone()),
                );
            }
        }
        pack_coupled_partials::<Acc, N>(&s0, &w0, &i0, &o0, barrier_spec)
    } else {
        let mut s0 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w0 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i0 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o0 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s1 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w1 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i1 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o1 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s2 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w2 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i2 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o2 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s3 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w3 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i3 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o3 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let quad_stride = comptime!(stride * 4);

        if first < lines_per_row {
            let mut inputs = Sequence::<Vector<Acc, N>>::new();
            P::eval_barrier_streaming::<Acc, N>(arg, row, first, outer_words, &mut inputs, barrier);
            accum_coupled_first::<Acc, N>(
                &inputs,
                &mut s0,
                &mut w0,
                &mut i0,
                &mut o0,
                first,
                reduced_extent,
                comptime!(barrier_spec.clone()),
            );
            let l1 = first + stride;
            if l1 < lines_per_row {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_streaming::<Acc, N>(
                    arg,
                    row,
                    l1,
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                accum_coupled_first::<Acc, N>(
                    &inputs,
                    &mut s1,
                    &mut w1,
                    &mut i1,
                    &mut o1,
                    l1,
                    reduced_extent,
                    comptime!(barrier_spec.clone()),
                );
                let l2 = first + stride * 2;
                if l2 < lines_per_row {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_streaming::<Acc, N>(
                        arg,
                        row,
                        l2,
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s2,
                        &mut w2,
                        &mut i2,
                        &mut o2,
                        l2,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                    let l3 = first + stride * 3;
                    if l3 < lines_per_row {
                        let mut inputs = Sequence::<Vector<Acc, N>>::new();
                        P::eval_barrier_streaming::<Acc, N>(
                            arg,
                            row,
                            l3,
                            outer_words,
                            &mut inputs,
                            barrier,
                        );
                        accum_coupled_first::<Acc, N>(
                            &inputs,
                            &mut s3,
                            &mut w3,
                            &mut i3,
                            &mut o3,
                            l3,
                            reduced_extent,
                            comptime!(barrier_spec.clone()),
                        );

                        let extra_quads = (lines_per_row - 1usize - l3) / quad_stride;
                        for q in 0usize..extra_quads {
                            let base = first + (q + 1usize) * quad_stride;
                            let mut in0 = Sequence::<Vector<Acc, N>>::new();
                            P::eval_barrier_streaming::<Acc, N>(
                                arg,
                                row,
                                base,
                                outer_words,
                                &mut in0,
                                barrier,
                            );
                            accum_coupled_next::<Acc, N>(
                                &in0,
                                &mut s0,
                                &mut w0,
                                &mut i0,
                                &mut o0,
                                base,
                                reduced_extent,
                                comptime!(barrier_spec.clone()),
                            );

                            let mut in1 = Sequence::<Vector<Acc, N>>::new();
                            P::eval_barrier_streaming::<Acc, N>(
                                arg,
                                row,
                                base + stride,
                                outer_words,
                                &mut in1,
                                barrier,
                            );
                            accum_coupled_next::<Acc, N>(
                                &in1,
                                &mut s1,
                                &mut w1,
                                &mut i1,
                                &mut o1,
                                base + stride,
                                reduced_extent,
                                comptime!(barrier_spec.clone()),
                            );

                            let mut in2 = Sequence::<Vector<Acc, N>>::new();
                            P::eval_barrier_streaming::<Acc, N>(
                                arg,
                                row,
                                base + stride * 2,
                                outer_words,
                                &mut in2,
                                barrier,
                            );
                            accum_coupled_next::<Acc, N>(
                                &in2,
                                &mut s2,
                                &mut w2,
                                &mut i2,
                                &mut o2,
                                base + stride * 2,
                                reduced_extent,
                                comptime!(barrier_spec.clone()),
                            );

                            let mut in3 = Sequence::<Vector<Acc, N>>::new();
                            P::eval_barrier_streaming::<Acc, N>(
                                arg,
                                row,
                                base + stride * 3,
                                outer_words,
                                &mut in3,
                                barrier,
                            );
                            accum_coupled_next::<Acc, N>(
                                &in3,
                                &mut s3,
                                &mut w3,
                                &mut i3,
                                &mut o3,
                                base + stride * 3,
                                reduced_extent,
                                comptime!(barrier_spec.clone()),
                            );
                        }
                        let base = first + (extra_quads + 1usize) * quad_stride;
                        if base < lines_per_row {
                            let mut in0 = Sequence::<Vector<Acc, N>>::new();
                            P::eval_barrier_streaming::<Acc, N>(
                                arg,
                                row,
                                base,
                                outer_words,
                                &mut in0,
                                barrier,
                            );
                            accum_coupled_next::<Acc, N>(
                                &in0,
                                &mut s0,
                                &mut w0,
                                &mut i0,
                                &mut o0,
                                base,
                                reduced_extent,
                                comptime!(barrier_spec.clone()),
                            );
                            let r1 = base + stride;
                            if r1 < lines_per_row {
                                let mut in1 = Sequence::<Vector<Acc, N>>::new();
                                P::eval_barrier_streaming::<Acc, N>(
                                    arg,
                                    row,
                                    r1,
                                    outer_words,
                                    &mut in1,
                                    barrier,
                                );
                                accum_coupled_next::<Acc, N>(
                                    &in1,
                                    &mut s1,
                                    &mut w1,
                                    &mut i1,
                                    &mut o1,
                                    r1,
                                    reduced_extent,
                                    comptime!(barrier_spec.clone()),
                                );
                                let r2 = base + stride * 2;
                                if r2 < lines_per_row {
                                    let mut in2 = Sequence::<Vector<Acc, N>>::new();
                                    P::eval_barrier_streaming::<Acc, N>(
                                        arg,
                                        row,
                                        r2,
                                        outer_words,
                                        &mut in2,
                                        barrier,
                                    );
                                    accum_coupled_next::<Acc, N>(
                                        &in2,
                                        &mut s2,
                                        &mut w2,
                                        &mut i2,
                                        &mut o2,
                                        r2,
                                        reduced_extent,
                                        comptime!(barrier_spec.clone()),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        merge_coupled_chains::<Acc, N>(
            &mut s0,
            &mut w0,
            &mut i0,
            &mut o0,
            &s1,
            &w1,
            &i1,
            &o1,
            comptime!(barrier_spec.clone()),
        );
        merge_coupled_chains::<Acc, N>(
            &mut s2,
            &mut w2,
            &mut i2,
            &mut o2,
            &s3,
            &w3,
            &i3,
            &o3,
            comptime!(barrier_spec.clone()),
        );
        merge_coupled_chains::<Acc, N>(
            &mut s0,
            &mut w0,
            &mut i0,
            &mut o0,
            &s2,
            &w2,
            &i2,
            &o2,
            comptime!(barrier_spec.clone()),
        );
        pack_coupled_partials::<Acc, N>(&s0, &w0, &i0, &o0, barrier_spec)
    }
}

/// Allocates a [`HeldRow`] pre-populated with `lines_per_unit` neutral slots so `let mut held = ...`
/// materializes mutable register places for every line before Barrier 0.
#[cube]
fn init_held_row<N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    #[comptime] lines_per_unit: usize,
) -> HeldRow<<P::Held as HeldLineFamily>::Line<N>> {
    let mut held = HeldRow::<<P::Held as HeldLineFamily>::Line<N>>::new();
    #[unroll]
    for _ in 0usize..lines_per_unit {
        held.push(P::empty_held::<N>(arg));
    }
    held
}

/// Coupled-barrier `HeldRow` pass with runtime `row_active` guard (`PlaneHeld`, `CubeGroupsHeld`),
/// compile-time first-element peel (line indices `unit + i * units` are strictly increasing with `i`
/// and `row_active` is constant across `i`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn held_pass_barrier_coupled<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    unit: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    row_active: bool,
    held: &mut HeldRow<<P::Held as HeldLineFamily>::Line<N>>,
    outer_words: &Sequence<u32>,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) -> BarrierPartials<Acc> {
    let n_lines = comptime!(shape.lines_per_unit);
    let units = comptime!(shape.units);
    let width = N::value();

    if comptime!(n_lines == 1) {
        let out = init_barrier_acc_cells::<Acc>(comptime!(barrier_spec.clone()));
        let out_indices = init_barrier_index_cells(comptime!(barrier_spec.clone()));
        let run = if comptime!(shape.exact_multiple) {
            row_active
        } else {
            row_active && unit < lines_per_row
        };
        if run {
            let mut inputs = Sequence::<Vector<Acc, N>>::new();
            P::eval_barrier_held::<Acc, N>(
                arg,
                row,
                unit,
                held.get_mut(0usize),
                outer_words,
                &mut inputs,
                barrier,
            );
            fold_coupled_single_line_into_cells::<Acc, N>(
                &inputs,
                &out,
                &out_indices,
                unit,
                reduced_extent,
                comptime!(barrier_spec.clone()),
            );
        }
        read_barrier_cells::<Acc>(&out, &out_indices, barrier_spec)
    } else if comptime!(width > 1 || n_lines <= 3) {
        let mut s0 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w0 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i0 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o0 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            let run = if comptime!(shape.exact_multiple) {
                row_active
            } else {
                row_active && line < lines_per_row
            };
            if run {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    line,
                    held.get_mut(i),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                if comptime!(i == 0) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(n_lines == 2) {
                    accum_coupled_combine_line::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                }
            }
        }
        pack_coupled_partials::<Acc, N>(&s0, &w0, &i0, &o0, barrier_spec)
    } else if comptime!(n_lines <= 7) {
        let mut s0 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w0 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i0 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o0 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s1 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w1 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i1 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o1 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            let run = if comptime!(shape.exact_multiple) {
                row_active
            } else {
                row_active && line < lines_per_row
            };
            if run {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    line,
                    held.get_mut(i),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                if comptime!(i == 0) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 1) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 2 == 0) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                }
            }
        }
        merge_coupled_chains::<Acc, N>(
            &mut s0,
            &mut w0,
            &mut i0,
            &mut o0,
            &s1,
            &w1,
            &i1,
            &o1,
            comptime!(barrier_spec.clone()),
        );
        pack_coupled_partials::<Acc, N>(&s0, &w0, &i0, &o0, barrier_spec)
    } else {
        let mut s0 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w0 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i0 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o0 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s1 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w1 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i1 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o1 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s2 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w2 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i2 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o2 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut s3 = init_coupled_scalar_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut w3 = init_coupled_welford_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut i3 = init_coupled_indexed_vecs::<Acc, N>(comptime!(barrier_spec.clone()));
        let mut o3 = init_coupled_online_softmax_accs::<Acc>(comptime!(barrier_spec.clone()));
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            let run = if comptime!(shape.exact_multiple) {
                row_active
            } else {
                row_active && line < lines_per_row
            };
            if run {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    line,
                    held.get_mut(i),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                if comptime!(i == 0) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 1) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 2) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s2,
                        &mut w2,
                        &mut i2,
                        &mut o2,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i == 3) {
                    accum_coupled_first::<Acc, N>(
                        &inputs,
                        &mut s3,
                        &mut w3,
                        &mut i3,
                        &mut o3,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 4 == 0) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s0,
                        &mut w0,
                        &mut i0,
                        &mut o0,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 4 == 1) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s1,
                        &mut w1,
                        &mut i1,
                        &mut o1,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else if comptime!(i % 4 == 2) {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s2,
                        &mut w2,
                        &mut i2,
                        &mut o2,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                } else {
                    accum_coupled_next::<Acc, N>(
                        &inputs,
                        &mut s3,
                        &mut w3,
                        &mut i3,
                        &mut o3,
                        line,
                        reduced_extent,
                        comptime!(barrier_spec.clone()),
                    );
                }
            }
        }
        merge_coupled_chains::<Acc, N>(
            &mut s0,
            &mut w0,
            &mut i0,
            &mut o0,
            &s1,
            &w1,
            &i1,
            &o1,
            comptime!(barrier_spec.clone()),
        );
        merge_coupled_chains::<Acc, N>(
            &mut s2,
            &mut w2,
            &mut i2,
            &mut o2,
            &s3,
            &w3,
            &i3,
            &o3,
            comptime!(barrier_spec.clone()),
        );
        merge_coupled_chains::<Acc, N>(
            &mut s0,
            &mut w0,
            &mut i0,
            &mut o0,
            &s2,
            &w2,
            &i2,
            &o2,
            comptime!(barrier_spec.clone()),
        );
        pack_coupled_partials::<Acc, N>(&s0, &w0, &i0, &o0, barrier_spec)
    }
}

/// Balanced Pass-1 accumulation + in-place `HeldRow` capture/update for Barrier `barrier` over
/// `shape.lines_per_unit` strided lines (`row_active` runtime guard).
#[cube]
#[allow(clippy::too_many_arguments)]
fn held_pass_barrier<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    unit: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    row_active: bool,
    held: &mut HeldRow<<P::Held as HeldLineFamily>::Line<N>>,
    outer_words: &Sequence<u32>,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) -> BarrierPartials<Acc> {
    if comptime!(!barrier_spec.is_all_scalar()) {
        held_pass_barrier_coupled::<Acc, N, P>(
            arg,
            row,
            unit,
            lines_per_row,
            reduced_extent,
            row_active,
            held,
            outer_words,
            shape,
            barrier_spec,
            barrier,
        )
    } else {
        let n_lines = comptime!(shape.lines_per_unit);
        let units = comptime!(shape.units);
        let m_items = comptime!(barrier_spec.items.len());

        let values = if comptime!(n_lines <= 1) {
            let mut acc0 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let run = if comptime!(shape.exact_multiple) {
                row_active
            } else {
                row_active && unit < lines_per_row
            };
            if run {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    unit,
                    held.get_mut(0usize),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                #[unroll]
                for m in 0..m_items {
                    let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                    let mapped = read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                    *acc0.index_mut(m) =
                        Monoid::reduce::<Acc, N>(mapped, N::value(), comptime!(op.monoid()));
                }
            }
            acc0
        } else if comptime!(n_lines <= 3) {
            let mut acc0 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            #[unroll]
            for i in 0..n_lines {
                let line = unit + i * units;
                let run = if comptime!(shape.exact_multiple) {
                    row_active
                } else {
                    row_active && line < lines_per_row
                };
                if run {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_held::<Acc, N>(
                        arg,
                        row,
                        line,
                        held.get_mut(i),
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    #[unroll]
                    for m in 0..m_items {
                        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                        if comptime!(i == 0) {
                            *acc0.index_mut(m) = v;
                        } else {
                            let cur = *acc0.index(m);
                            *acc0.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        }
                    }
                }
            }
            acc0
        } else if comptime!(n_lines <= 7) {
            let mut acc0 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc1 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            #[unroll]
            for i in 0..n_lines {
                let line = unit + i * units;
                let run = if comptime!(shape.exact_multiple) {
                    row_active
                } else {
                    row_active && line < lines_per_row
                };
                if run {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_held::<Acc, N>(
                        arg,
                        row,
                        line,
                        held.get_mut(i),
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    #[unroll]
                    for m in 0..m_items {
                        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                        if comptime!(i == 0) {
                            *acc0.index_mut(m) = v;
                        } else if comptime!(i == 1) {
                            *acc1.index_mut(m) = v;
                        } else if comptime!(i % 2 == 0) {
                            let cur = *acc0.index(m);
                            *acc0.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else {
                            let cur = *acc1.index(m);
                            *acc1.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        }
                    }
                }
            }
            #[unroll]
            for m in 0..m_items {
                let monoid = comptime!(barrier_spec.items[m].scalar_operation().unwrap().monoid());
                let a = *acc0.index(m);
                let b = *acc1.index(m);
                *acc0.index_mut(m) = monoid.combine::<Acc>(a, b);
            }
            acc0
        } else {
            let mut acc0 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc1 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc2 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc3 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            #[unroll]
            for i in 0..n_lines {
                let line = unit + i * units;
                let run = if comptime!(shape.exact_multiple) {
                    row_active
                } else {
                    row_active && line < lines_per_row
                };
                if run {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_held::<Acc, N>(
                        arg,
                        row,
                        line,
                        held.get_mut(i),
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    #[unroll]
                    for m in 0..m_items {
                        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                        if comptime!(i == 0) {
                            *acc0.index_mut(m) = v;
                        } else if comptime!(i == 1) {
                            *acc1.index_mut(m) = v;
                        } else if comptime!(i == 2) {
                            *acc2.index_mut(m) = v;
                        } else if comptime!(i == 3) {
                            *acc3.index_mut(m) = v;
                        } else if comptime!(i % 4 == 0) {
                            let cur = *acc0.index(m);
                            *acc0.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else if comptime!(i % 4 == 1) {
                            let cur = *acc1.index(m);
                            *acc1.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else if comptime!(i % 4 == 2) {
                            let cur = *acc2.index(m);
                            *acc2.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else {
                            let cur = *acc3.index(m);
                            *acc3.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        }
                    }
                }
            }
            #[unroll]
            for m in 0..m_items {
                let monoid = comptime!(barrier_spec.items[m].scalar_operation().unwrap().monoid());
                let p0 = monoid.combine::<Acc>(*acc0.index(m), *acc1.index(m));
                let p1 = monoid.combine::<Acc>(*acc2.index(m), *acc3.index(m));
                *acc0.index_mut(m) = monoid.combine::<Acc>(p0, p1);
            }
            acc0
        };
        BarrierPartials::<Acc> {
            values,
            indices: Sequence::new(),
        }
    }
}

/// Branchless variant of [`held_pass_barrier`] for single-row-per-cube kernels (`CubeHeld`,
/// `UnitHeld`) where `row_active` is statically guaranteed true.
#[cube]
#[allow(clippy::if_same_then_else)]
#[allow(clippy::too_many_arguments)]
fn held_pass_barrier_active<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    unit: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    held: &mut HeldRow<<P::Held as HeldLineFamily>::Line<N>>,
    outer_words: &Sequence<u32>,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) -> BarrierPartials<Acc> {
    if comptime!(!barrier_spec.is_all_scalar()) {
        held_pass_barrier_coupled_active::<Acc, N, P>(
            arg,
            row,
            unit,
            lines_per_row,
            reduced_extent,
            held,
            outer_words,
            shape,
            barrier_spec,
            barrier,
        )
    } else {
        let n_lines = comptime!(shape.lines_per_unit);
        let units = comptime!(shape.units);
        let m_items = comptime!(barrier_spec.items.len());

        let values = if comptime!(n_lines <= 1) {
            let mut acc0 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            if comptime!(shape.exact_multiple) {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    unit,
                    held.get_mut(0usize),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                #[unroll]
                for m in 0..m_items {
                    let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                    let mapped = read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                    *acc0.index_mut(m) =
                        Monoid::reduce::<Acc, N>(mapped, N::value(), comptime!(op.monoid()));
                }
            } else if unit < lines_per_row {
                let mut inputs = Sequence::<Vector<Acc, N>>::new();
                P::eval_barrier_held::<Acc, N>(
                    arg,
                    row,
                    unit,
                    held.get_mut(0usize),
                    outer_words,
                    &mut inputs,
                    barrier,
                );
                #[unroll]
                for m in 0..m_items {
                    let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                    let mapped = read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                    *acc0.index_mut(m) =
                        Monoid::reduce::<Acc, N>(mapped, N::value(), comptime!(op.monoid()));
                }
            }
            acc0
        } else if comptime!(n_lines <= 3) {
            let mut acc0 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            #[unroll]
            for i in 0..n_lines {
                let line = unit + i * units;
                if comptime!(shape.exact_multiple) {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_held::<Acc, N>(
                        arg,
                        row,
                        line,
                        held.get_mut(i),
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    #[unroll]
                    for m in 0..m_items {
                        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                        if comptime!(i == 0) {
                            *acc0.index_mut(m) = v;
                        } else {
                            let cur = *acc0.index(m);
                            *acc0.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        }
                    }
                } else if line < lines_per_row {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_held::<Acc, N>(
                        arg,
                        row,
                        line,
                        held.get_mut(i),
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    #[unroll]
                    for m in 0..m_items {
                        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                        if comptime!(i == 0) {
                            *acc0.index_mut(m) = v;
                        } else {
                            let cur = *acc0.index(m);
                            *acc0.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        }
                    }
                }
            }
            acc0
        } else if comptime!(n_lines <= 7) {
            let mut acc0 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc1 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            #[unroll]
            for i in 0..n_lines {
                let line = unit + i * units;
                if comptime!(shape.exact_multiple) {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_held::<Acc, N>(
                        arg,
                        row,
                        line,
                        held.get_mut(i),
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    #[unroll]
                    for m in 0..m_items {
                        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                        if comptime!(i == 0) {
                            *acc0.index_mut(m) = v;
                        } else if comptime!(i == 1) {
                            *acc1.index_mut(m) = v;
                        } else if comptime!(i % 2 == 0) {
                            let cur = *acc0.index(m);
                            *acc0.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else {
                            let cur = *acc1.index(m);
                            *acc1.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        }
                    }
                } else if line < lines_per_row {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_held::<Acc, N>(
                        arg,
                        row,
                        line,
                        held.get_mut(i),
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    #[unroll]
                    for m in 0..m_items {
                        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                        if comptime!(i == 0) {
                            *acc0.index_mut(m) = v;
                        } else if comptime!(i == 1) {
                            *acc1.index_mut(m) = v;
                        } else if comptime!(i % 2 == 0) {
                            let cur = *acc0.index(m);
                            *acc0.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else {
                            let cur = *acc1.index(m);
                            *acc1.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        }
                    }
                }
            }
            #[unroll]
            for m in 0..m_items {
                let monoid = comptime!(barrier_spec.items[m].scalar_operation().unwrap().monoid());
                let a = *acc0.index(m);
                let b = *acc1.index(m);
                *acc0.index_mut(m) = monoid.combine::<Acc>(a, b);
            }
            acc0
        } else {
            let mut acc0 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc1 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc2 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc3 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            #[unroll]
            for i in 0..n_lines {
                let line = unit + i * units;
                if comptime!(shape.exact_multiple) {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_held::<Acc, N>(
                        arg,
                        row,
                        line,
                        held.get_mut(i),
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    #[unroll]
                    for m in 0..m_items {
                        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                        if comptime!(i == 0) {
                            *acc0.index_mut(m) = v;
                        } else if comptime!(i == 1) {
                            *acc1.index_mut(m) = v;
                        } else if comptime!(i == 2) {
                            *acc2.index_mut(m) = v;
                        } else if comptime!(i == 3) {
                            *acc3.index_mut(m) = v;
                        } else if comptime!(i % 4 == 0) {
                            let cur = *acc0.index(m);
                            *acc0.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else if comptime!(i % 4 == 1) {
                            let cur = *acc1.index(m);
                            *acc1.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else if comptime!(i % 4 == 2) {
                            let cur = *acc2.index(m);
                            *acc2.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else {
                            let cur = *acc3.index(m);
                            *acc3.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        }
                    }
                } else if line < lines_per_row {
                    let mut inputs = Sequence::<Vector<Acc, N>>::new();
                    P::eval_barrier_held::<Acc, N>(
                        arg,
                        row,
                        line,
                        held.get_mut(i),
                        outer_words,
                        &mut inputs,
                        barrier,
                    );
                    #[unroll]
                    for m in 0..m_items {
                        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
                        let monoid = comptime!(op.monoid());
                        let mapped =
                            read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
                        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                        if comptime!(i == 0) {
                            *acc0.index_mut(m) = v;
                        } else if comptime!(i == 1) {
                            *acc1.index_mut(m) = v;
                        } else if comptime!(i == 2) {
                            *acc2.index_mut(m) = v;
                        } else if comptime!(i == 3) {
                            *acc3.index_mut(m) = v;
                        } else if comptime!(i % 4 == 0) {
                            let cur = *acc0.index(m);
                            *acc0.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else if comptime!(i % 4 == 1) {
                            let cur = *acc1.index(m);
                            *acc1.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else if comptime!(i % 4 == 2) {
                            let cur = *acc2.index(m);
                            *acc2.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        } else {
                            let cur = *acc3.index(m);
                            *acc3.index_mut(m) = monoid.combine::<Acc>(cur, v);
                        }
                    }
                }
            }
            #[unroll]
            for m in 0..m_items {
                let monoid = comptime!(barrier_spec.items[m].scalar_operation().unwrap().monoid());
                let p0 = monoid.combine::<Acc>(*acc0.index(m), *acc1.index(m));
                let p1 = monoid.combine::<Acc>(*acc2.index(m), *acc3.index(m));
                *acc0.index_mut(m) = monoid.combine::<Acc>(p0, p1);
            }
            acc0
        };
        BarrierPartials::<Acc> {
            values,
            indices: Sequence::new(),
        }
    }
}

/// Final consumer walk reading retained slots from `held` and writing reduction-scope stores.
#[cube]
fn held_pass_final<N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    unit: usize,
    lines_per_row: usize,
    held: &HeldRow<<P::Held as HeldLineFamily>::Line<N>>,
    outer_words: &Sequence<u32>,
    #[comptime] shape: ComposeHeldShape,
) {
    let n_lines = comptime!(shape.lines_per_unit);
    let units = comptime!(shape.units);
    #[unroll]
    for i in 0..n_lines {
        let line = unit + i * units;
        #[allow(clippy::if_same_then_else)]
        if comptime!(shape.exact_multiple) {
            P::eval_final_held::<N>(arg, row, line, held.get(i), outer_words);
        } else if line < lines_per_row {
            P::eval_final_held::<N>(arg, row, line, held.get(i), outer_words);
        }
    }
}

/// Evaluates `P::eval_barrier_streaming` for a single-item barrier (`M == 1`).
#[cube]
fn eval_single_streaming<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    line: usize,
    outer_words: &Sequence<u32>,
    #[comptime] barrier: usize,
) -> Vector<Acc, N> {
    let mut inputs = Sequence::<Vector<Acc, N>>::new();
    P::eval_barrier_streaming::<Acc, N>(arg, row, line, outer_words, &mut inputs, barrier);
    *inputs.index(0usize)
}

/// Pairwise oct-tree streaming Pass 1 for a single unit owning one whole row (`M == 1` in 2.1).
#[cube]
fn streaming_unit_pass_single<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    lines_per_row: usize,
    outer_words: &Sequence<u32>,
    #[comptime] operation: ReduceOperation,
    #[comptime] barrier: usize,
) -> Vector<Acc, N> {
    let monoid = comptime!(operation.monoid());
    let read_map = comptime!(operation.read_map());
    let id_vec = Vector::<Acc, N>::new(Monoid::identity::<Acc>(comptime!(operation.edge_monoid())));
    let mut acc0 = id_vec;
    let mut acc1 = id_vec;
    let octs = lines_per_row / 8;
    for oct in 0..octs {
        let base = oct * 8;
        let v0 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, base, outer_words, barrier),
            read_map,
        );
        let v1 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, base + 1, outer_words, barrier),
            read_map,
        );
        let v2 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, base + 2, outer_words, barrier),
            read_map,
        );
        let v3 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, base + 3, outer_words, barrier),
            read_map,
        );
        let q0 = monoid.combine::<Vector<Acc, N>>(
            monoid.combine::<Vector<Acc, N>>(v0, v1),
            monoid.combine::<Vector<Acc, N>>(v2, v3),
        );
        let v4 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, base + 4, outer_words, barrier),
            read_map,
        );
        let v5 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, base + 5, outer_words, barrier),
            read_map,
        );
        let v6 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, base + 6, outer_words, barrier),
            read_map,
        );
        let v7 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, base + 7, outer_words, barrier),
            read_map,
        );
        let q1 = monoid.combine::<Vector<Acc, N>>(
            monoid.combine::<Vector<Acc, N>>(v4, v5),
            monoid.combine::<Vector<Acc, N>>(v6, v7),
        );
        let o = monoid.combine::<Vector<Acc, N>>(q0, q1);
        if oct % 2 == 0 {
            acc0 = monoid.combine::<Vector<Acc, N>>(acc0, o);
        } else {
            acc1 = monoid.combine::<Vector<Acc, N>>(acc1, o);
        }
    }
    let mut rem = octs * 8;
    if rem + 4 <= lines_per_row {
        let v0 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, rem, outer_words, barrier),
            read_map,
        );
        let v1 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, rem + 1, outer_words, barrier),
            read_map,
        );
        let v2 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, rem + 2, outer_words, barrier),
            read_map,
        );
        let v3 = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, rem + 3, outer_words, barrier),
            read_map,
        );
        let q = monoid.combine::<Vector<Acc, N>>(
            monoid.combine::<Vector<Acc, N>>(v0, v1),
            monoid.combine::<Vector<Acc, N>>(v2, v3),
        );
        acc0 = monoid.combine::<Vector<Acc, N>>(acc0, q);
        rem += 4;
    }
    for line in rem..lines_per_row {
        let v = read_mapped::<Acc, N>(
            eval_single_streaming::<Acc, N, P>(arg, row, line, outer_words, barrier),
            read_map,
        );
        acc1 = monoid.combine::<Vector<Acc, N>>(acc1, v);
    }
    monoid.combine::<Vector<Acc, N>>(acc0, acc1)
}

/// Balanced streaming pass for a single unit owning one whole row (`M >= 1`).
///
/// For `M == 1`, delegates to [`streaming_unit_pass_single`] (pairwise oct-tree) to preserve
/// Milestone 1's exact vector accumulation order; for `M >= 2`, delegates to
/// [`streaming_strided_pass_barrier`] with `stride = 1`.
#[cube]
fn streaming_unit_pass_barrier<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    outer_words: &Sequence<u32>,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) -> BarrierPartials<Acc> {
    let m_items = comptime!(barrier_spec.items.len());
    if comptime!(barrier_spec.is_all_scalar() && m_items == 1usize) {
        let op = comptime!(barrier_spec.items[0].scalar_operation().unwrap());
        let acc = streaming_unit_pass_single::<Acc, N, P>(
            arg,
            row,
            lines_per_row,
            outer_words,
            op,
            barrier,
        );
        let mut values = Sequence::<Acc>::new();
        values.push(Monoid::reduce::<Acc, N>(
            acc,
            N::value(),
            comptime!(op.monoid()),
        ));
        BarrierPartials::<Acc> {
            values,
            indices: Sequence::new(),
        }
    } else {
        streaming_strided_pass_barrier::<Acc, N, P>(
            arg,
            row,
            0usize,
            lines_per_row,
            reduced_extent,
            outer_words,
            1usize,
            barrier_spec,
            barrier,
        )
    }
}

/// Balanced strided streaming pass for a single-item barrier (`M == 1`), returning the unreduced
/// `Vector<Acc, N>` so callers keep Milestone 1's exact vector accumulation order.
#[cube]
fn streaming_strided_pass_single<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    first: usize,
    lines_per_row: usize,
    outer_words: &Sequence<u32>,
    #[comptime] stride: usize,
    #[comptime] operation: ReduceOperation,
    #[comptime] barrier: usize,
) -> Vector<Acc, N> {
    let monoid = comptime!(operation.monoid());
    let read_map = comptime!(operation.read_map());
    let id_vec = Vector::<Acc, N>::new(Monoid::identity::<Acc>(comptime!(operation.edge_monoid())));
    let width = N::value();
    if comptime!(width == 1) {
        let mut acc0 = id_vec;
        let mut acc1 = id_vec;
        let mut acc2 = id_vec;
        let mut acc3 = id_vec;
        let quad_stride = comptime!(stride * 4);
        let full_quads = lines_per_row / quad_stride;
        for quad in 0..full_quads {
            let base = first + quad * quad_stride;
            let v0 = read_mapped::<Acc, N>(
                eval_single_streaming::<Acc, N, P>(arg, row, base, outer_words, barrier),
                read_map,
            );
            let v1 = read_mapped::<Acc, N>(
                eval_single_streaming::<Acc, N, P>(arg, row, base + stride, outer_words, barrier),
                read_map,
            );
            let v2 = read_mapped::<Acc, N>(
                eval_single_streaming::<Acc, N, P>(
                    arg,
                    row,
                    base + stride * 2,
                    outer_words,
                    barrier,
                ),
                read_map,
            );
            let v3 = read_mapped::<Acc, N>(
                eval_single_streaming::<Acc, N, P>(
                    arg,
                    row,
                    base + stride * 3,
                    outer_words,
                    barrier,
                ),
                read_map,
            );
            acc0 = monoid.combine::<Vector<Acc, N>>(acc0, v0);
            acc1 = monoid.combine::<Vector<Acc, N>>(acc1, v1);
            acc2 = monoid.combine::<Vector<Acc, N>>(acc2, v2);
            acc3 = monoid.combine::<Vector<Acc, N>>(acc3, v3);
        }
        let rem_base = first + full_quads * quad_stride;
        if rem_base < lines_per_row {
            let v0 = read_mapped::<Acc, N>(
                eval_single_streaming::<Acc, N, P>(arg, row, rem_base, outer_words, barrier),
                read_map,
            );
            acc0 = monoid.combine::<Vector<Acc, N>>(acc0, v0);
            let l1 = rem_base + stride;
            if l1 < lines_per_row {
                let v1 = read_mapped::<Acc, N>(
                    eval_single_streaming::<Acc, N, P>(arg, row, l1, outer_words, barrier),
                    read_map,
                );
                acc1 = monoid.combine::<Vector<Acc, N>>(acc1, v1);
                let l2 = rem_base + stride * 2;
                if l2 < lines_per_row {
                    let v2 = read_mapped::<Acc, N>(
                        eval_single_streaming::<Acc, N, P>(arg, row, l2, outer_words, barrier),
                        read_map,
                    );
                    acc2 = monoid.combine::<Vector<Acc, N>>(acc2, v2);
                    let l3 = rem_base + stride * 3;
                    if l3 < lines_per_row {
                        let v3 = read_mapped::<Acc, N>(
                            eval_single_streaming::<Acc, N, P>(arg, row, l3, outer_words, barrier),
                            read_map,
                        );
                        acc3 = monoid.combine::<Vector<Acc, N>>(acc3, v3);
                    }
                }
            }
        }
        let p0 = monoid.combine::<Vector<Acc, N>>(acc0, acc1);
        let p1 = monoid.combine::<Vector<Acc, N>>(acc2, acc3);
        monoid.combine::<Vector<Acc, N>>(p0, p1)
    } else {
        let mut acc0 = id_vec;
        let mut acc1 = id_vec;
        let pair_stride = comptime!(stride * 2);
        let full_pairs = lines_per_row / pair_stride;
        for pair in 0..full_pairs {
            let base = first + pair * pair_stride;
            let v0 = read_mapped::<Acc, N>(
                eval_single_streaming::<Acc, N, P>(arg, row, base, outer_words, barrier),
                read_map,
            );
            let v1 = read_mapped::<Acc, N>(
                eval_single_streaming::<Acc, N, P>(arg, row, base + stride, outer_words, barrier),
                read_map,
            );
            acc0 = monoid.combine::<Vector<Acc, N>>(acc0, v0);
            acc1 = monoid.combine::<Vector<Acc, N>>(acc1, v1);
        }
        let rem_base = first + full_pairs * pair_stride;
        if rem_base < lines_per_row {
            let v0 = read_mapped::<Acc, N>(
                eval_single_streaming::<Acc, N, P>(arg, row, rem_base, outer_words, barrier),
                read_map,
            );
            acc0 = monoid.combine::<Vector<Acc, N>>(acc0, v0);
            let l1 = rem_base + stride;
            if l1 < lines_per_row {
                let v1 = read_mapped::<Acc, N>(
                    eval_single_streaming::<Acc, N, P>(arg, row, l1, outer_words, barrier),
                    read_map,
                );
                acc1 = monoid.combine::<Vector<Acc, N>>(acc1, v1);
            }
        }
        monoid.combine::<Vector<Acc, N>>(acc0, acc1)
    }
}

/// Helper: folds one line's `M` streaming items into `accs: &mut Sequence<Acc>`.
#[cube]
fn accum_streaming_line<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    line: usize,
    outer_words: &Sequence<u32>,
    accs: &mut Sequence<Acc>,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) {
    let m_items = comptime!(barrier_spec.items.len());
    let mut inputs = Sequence::<Vector<Acc, N>>::new();
    P::eval_barrier_streaming::<Acc, N>(arg, row, line, outer_words, &mut inputs, barrier);
    #[unroll]
    for m in 0..m_items {
        let op = comptime!(barrier_spec.items[m].scalar_operation().unwrap());
        let monoid = comptime!(op.monoid());
        let mapped = read_mapped::<Acc, N>(*inputs.index(m), comptime!(op.read_map()));
        let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
        let cur = *accs.index(m);
        *accs.index_mut(m) = monoid.combine::<Acc>(cur, v);
    }
}

/// Balanced strided streaming pass for Barrier `barrier` with `M >= 1` items, returning
/// [`BarrierPartials<Acc>`] (one reduced scalar partial per item per unit, plus `u32` indices for
/// indexed items).
///
/// For `M == 1`, delegates to [`streaming_strided_pass_single`] + `Monoid::reduce` to preserve
/// Milestone 1's exact vector accumulation order. For `M >= 2`, folds each line's vector lanes
/// into 4 interleaved scalar accumulators per item (keeping register pressure bounded at `4 * M`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn streaming_strided_pass_barrier<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &P::Arg,
    row: usize,
    first: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    outer_words: &Sequence<u32>,
    #[comptime] stride: usize,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) -> BarrierPartials<Acc> {
    if comptime!(!barrier_spec.is_all_scalar()) {
        streaming_strided_pass_coupled::<Acc, N, P>(
            arg,
            row,
            first,
            lines_per_row,
            reduced_extent,
            outer_words,
            stride,
            barrier_spec,
            barrier,
        )
    } else {
        let m_items = comptime!(barrier_spec.items.len());
        let values = if comptime!(m_items == 1usize) {
            let op = comptime!(barrier_spec.items[0].scalar_operation().unwrap());
            let acc = streaming_strided_pass_single::<Acc, N, P>(
                arg,
                row,
                first,
                lines_per_row,
                outer_words,
                stride,
                op,
                barrier,
            );
            let mut out = Sequence::<Acc>::new();
            out.push(Monoid::reduce::<Acc, N>(
                acc,
                N::value(),
                comptime!(op.monoid()),
            ));
            out
        } else {
            let mut acc0 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc1 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc2 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let mut acc3 = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
            let quad_stride = comptime!(stride * 4);
            let full_quads = lines_per_row / quad_stride;
            for quad in 0..full_quads {
                let base = first + quad * quad_stride;
                accum_streaming_line::<Acc, N, P>(
                    arg,
                    row,
                    base,
                    outer_words,
                    &mut acc0,
                    comptime!(barrier_spec.clone()),
                    barrier,
                );
                accum_streaming_line::<Acc, N, P>(
                    arg,
                    row,
                    base + stride,
                    outer_words,
                    &mut acc1,
                    comptime!(barrier_spec.clone()),
                    barrier,
                );
                accum_streaming_line::<Acc, N, P>(
                    arg,
                    row,
                    base + stride * 2,
                    outer_words,
                    &mut acc2,
                    comptime!(barrier_spec.clone()),
                    barrier,
                );
                accum_streaming_line::<Acc, N, P>(
                    arg,
                    row,
                    base + stride * 3,
                    outer_words,
                    &mut acc3,
                    comptime!(barrier_spec.clone()),
                    barrier,
                );
            }
            let rem_base = first + full_quads * quad_stride;
            if rem_base < lines_per_row {
                accum_streaming_line::<Acc, N, P>(
                    arg,
                    row,
                    rem_base,
                    outer_words,
                    &mut acc0,
                    comptime!(barrier_spec.clone()),
                    barrier,
                );
                let l1 = rem_base + stride;
                if l1 < lines_per_row {
                    accum_streaming_line::<Acc, N, P>(
                        arg,
                        row,
                        l1,
                        outer_words,
                        &mut acc1,
                        comptime!(barrier_spec.clone()),
                        barrier,
                    );
                    let l2 = rem_base + stride * 2;
                    if l2 < lines_per_row {
                        accum_streaming_line::<Acc, N, P>(
                            arg,
                            row,
                            l2,
                            outer_words,
                            &mut acc2,
                            comptime!(barrier_spec.clone()),
                            barrier,
                        );
                        let l3 = rem_base + stride * 3;
                        if l3 < lines_per_row {
                            accum_streaming_line::<Acc, N, P>(
                                arg,
                                row,
                                l3,
                                outer_words,
                                &mut acc3,
                                comptime!(barrier_spec.clone()),
                                barrier,
                            );
                        }
                    }
                }
            }
            #[unroll]
            for m in 0..m_items {
                let monoid = comptime!(barrier_spec.items[m].scalar_operation().unwrap().monoid());
                let p0 = monoid.combine::<Acc>(*acc0.index(m), *acc1.index(m));
                let p1 = monoid.combine::<Acc>(*acc2.index(m), *acc3.index(m));
                *acc0.index_mut(m) = monoid.combine::<Acc>(p0, p1);
            }
            acc0
        };
        BarrierPartials::<Acc> {
            values,
            indices: Sequence::new(),
        }
    }
}

/// Branchless-main-loop streaming final pass for cooperative row owners (`stride = units`).
///
/// Traverses lines in reverse order (tail first, then `full_steps - 1` down to `0`) so the most
/// recently loaded lines from the final barrier are consumed while still hot in L1/L2.
#[cube]
fn streaming_strided_pass_final<N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    first: usize,
    lines_per_row: usize,
    outer_words: &Sequence<u32>,
    #[comptime] stride: usize,
) {
    let full_steps = lines_per_row / stride;
    let last = first + full_steps * stride;
    if last < lines_per_row {
        P::eval_final_streaming::<N>(arg, row, last, outer_words);
    }
    for rev in 0..full_steps {
        let step = full_steps - 1usize - rev;
        let line = first + step * stride;
        P::eval_final_streaming::<N>(arg, row, line, outer_words);
    }
}

// ===========================================================================
// 1. Unit ownership (1 unit per row: full K >= 1, M_k >= 1, optional final)
// ===========================================================================

/// Single unit owns one whole row in registers (`HeldRow`).
#[cube]
pub fn unit_compose_held_microkernel<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] spec: ComposeSpec,
) {
    let mut held = init_held_row::<N, P>(&*arg, comptime!(shape.lines_per_unit));
    let mut outer_words = init_outer_words(comptime!(spec.total_outer_live_words));

    let k_barriers = comptime!(spec.barriers.len());
    #[unroll]
    for barrier in 0usize..k_barriers {
        let barrier_spec = comptime!(spec.barriers[barrier].clone());
        let m_items = comptime!(barrier_spec.items.len());
        let partials = held_pass_barrier_active::<Acc, N, P>(
            &*arg,
            row,
            0usize,
            lines_per_row,
            reduced_extent,
            &mut held,
            &outer_words,
            shape,
            comptime!(barrier_spec.clone()),
            barrier,
        );
        let mut results = Sequence::<Acc>::new();
        let mut indices = Sequence::<u32>::new();
        #[unroll]
        for m in 0usize..m_items {
            let res_off = comptime!(barrier_spec.result_offset(m));
            match comptime!(barrier_spec.items[m].kind) {
                ReduceItemKind::Scalar(op) => {
                    results.push(finalize_reduced::<Acc>(
                        *partials.values.index(res_off),
                        reduced_extent,
                        op,
                    ));
                }
                ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                    results.push(*partials.values.index(res_off));
                    results.push(*partials.values.index(comptime!(res_off + 1)));
                    results.push(*partials.values.index(comptime!(res_off + 2)));
                }
                ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                    let idx_slot = comptime!(barrier_spec.indexed_slot(m));
                    results.push(*partials.values.index(res_off));
                    indices.push(*partials.indices.index(idx_slot));
                }
                ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                    results.push(*partials.values.index(res_off));
                    results.push(*partials.values.index(comptime!(res_off + 1)));
                }
            }
        }
        P::eval_outer::<Acc>(arg, row, &results, &indices, &mut outer_words, barrier);
    }

    if comptime!(spec.has_final_element_stage) {
        held_pass_final::<N, P>(arg, row, 0usize, lines_per_row, &held, &outer_words, shape);
    }
}

/// Single unit owns one whole row in streaming mode.
#[cube]
pub fn unit_compose_streaming_microkernel<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] spec: ComposeSpec,
) {
    let mut outer_words = init_outer_words(comptime!(spec.total_outer_live_words));

    let k_barriers = comptime!(spec.barriers.len());
    #[unroll]
    for barrier in 0usize..k_barriers {
        let barrier_spec = comptime!(spec.barriers[barrier].clone());
        let m_items = comptime!(barrier_spec.items.len());
        let partials = streaming_unit_pass_barrier::<Acc, N, P>(
            &*arg,
            row,
            lines_per_row,
            reduced_extent,
            &outer_words,
            comptime!(barrier_spec.clone()),
            barrier,
        );
        let mut results = Sequence::<Acc>::new();
        let mut indices = Sequence::<u32>::new();
        #[unroll]
        for m in 0usize..m_items {
            let res_off = comptime!(barrier_spec.result_offset(m));
            match comptime!(barrier_spec.items[m].kind) {
                ReduceItemKind::Scalar(op) => {
                    results.push(finalize_reduced::<Acc>(
                        *partials.values.index(res_off),
                        reduced_extent,
                        op,
                    ));
                }
                ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                    results.push(*partials.values.index(res_off));
                    results.push(*partials.values.index(comptime!(res_off + 1)));
                    results.push(*partials.values.index(comptime!(res_off + 2)));
                }
                ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                    let idx_slot = comptime!(barrier_spec.indexed_slot(m));
                    results.push(*partials.values.index(res_off));
                    indices.push(*partials.indices.index(idx_slot));
                }
                ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                    results.push(*partials.values.index(res_off));
                    results.push(*partials.values.index(comptime!(res_off + 1)));
                }
            }
        }
        P::eval_outer::<Acc>(arg, row, &results, &indices, &mut outer_words, barrier);
    }

    if comptime!(spec.has_final_element_stage) {
        for line in 0..lines_per_row {
            P::eval_final_streaming::<N>(arg, row, line, &outer_words);
        }
    }
}

// ===========================================================================
// 2. Plane ownership (1 plane / warp per row: full K >= 1, M_k >= 1, 0 smem)
// ===========================================================================

/// Cooperative multi-item plane reduction and `eval_outer` with warp broadcast (0 shared memory,
/// 0 `sync_cube`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn plane_barrier_reduce_and_outer<Acc: Numeric, P: ComposeProgram>(
    arg: &mut P::Arg,
    lane_partials: &BarrierPartials<Acc>,
    outer_words: &mut Sequence<u32>,
    row: usize,
    active: bool,
    reduced_extent: usize,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) {
    let m_items = comptime!(barrier_spec.items.len());
    let bcast_offset = comptime!(barrier_spec.outer_word_offset);
    let bcast_words = comptime!(barrier_spec.outer_live_words);

    let mut results = Sequence::<Acc>::new();
    let mut indices = Sequence::<u32>::new();
    #[unroll]
    for m in 0usize..m_items {
        let res_off = comptime!(barrier_spec.result_offset(m));
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let monoid = comptime!(op.monoid());
                let total = Acc::across(
                    *lane_partials.values.index(res_off),
                    UnitShare::Plane,
                    monoid,
                );
                results.push(finalize_reduced::<Acc>(total, reduced_extent, op));
            }
            ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                let lane_w = Welford::<Acc, Const<1>>::from_scalars(
                    *lane_partials.values.index(res_off),
                    *lane_partials.values.index(comptime!(res_off + 1)),
                    *lane_partials.values.index(comptime!(res_off + 2)),
                );
                let total = Welford::<Acc, Const<1>>::across(lane_w, UnitShare::Plane);
                results.push(total.scalar_mean());
                results.push(total.scalar_m2());
                results.push(total.scalar_weight());
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let idx_slot = comptime!(barrier_spec.indexed_slot(m));
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let lane_idx = Indexed::<Acc, Const<1>>::from_scalars(
                    *lane_partials.values.index(res_off),
                    *lane_partials.indices.index(idx_slot),
                );
                let total = Indexed::<Acc, Const<1>>::across(lane_idx, UnitShare::Plane, monoid);
                results.push(total.scalar_value());
                indices.push(total.scalar_index());
            }
            ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                let lane_o = OnlineSoftmaxPair::<Acc, Const<1>>::from_scalars(
                    *lane_partials.values.index(res_off),
                    *lane_partials.values.index(comptime!(res_off + 1)),
                );
                let total = OnlineSoftmaxPair::<Acc, Const<1>>::across(lane_o, UnitShare::Plane);
                results.push(total.scalar_max());
                results.push(total.scalar_sum());
            }
        }
    }
    if active && UNIT_POS_PLANE == 0 {
        P::eval_outer::<Acc>(arg, row, &results, &indices, outer_words, barrier);
    }
    #[unroll]
    for w in 0usize..bcast_words {
        let val = plane_broadcast(*outer_words.index(comptime!(bcast_offset + w)), 0u32);
        *outer_words.index_mut(comptime!(bcast_offset + w)) = val;
    }
}

/// One plane owns one row in registers (`HeldRow`).
#[cube]
pub fn plane_compose_held_microkernel<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] spec: ComposeSpec,
) {
    let lane = UNIT_POS_PLANE as usize;
    let active = row < rows;
    let mut held = init_held_row::<N, P>(&*arg, comptime!(shape.lines_per_unit));
    let mut outer_words = init_outer_words(comptime!(spec.total_outer_live_words));

    let k_barriers = comptime!(spec.barriers.len());
    #[unroll]
    for barrier in 0usize..k_barriers {
        let barrier_spec = comptime!(spec.barriers[barrier].clone());
        let lane_partials = held_pass_barrier::<Acc, N, P>(
            &*arg,
            row,
            lane,
            lines_per_row,
            reduced_extent,
            active,
            &mut held,
            &outer_words,
            shape,
            comptime!(barrier_spec.clone()),
            barrier,
        );
        plane_barrier_reduce_and_outer::<Acc, P>(
            arg,
            &lane_partials,
            &mut outer_words,
            row,
            active,
            reduced_extent,
            barrier_spec,
            barrier,
        );
    }

    if comptime!(spec.has_final_element_stage) && active {
        held_pass_final::<N, P>(arg, row, lane, lines_per_row, &held, &outer_words, shape);
    }
}

/// One plane owns one row in streaming mode (0 shared memory, 0 `sync_cube`).
#[cube]
pub fn plane_compose_streaming_microkernel<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] lanes: usize,
    #[comptime] spec: ComposeSpec,
) {
    let lane = UNIT_POS_PLANE as usize;
    let active = row < rows;
    let mut outer_words = init_outer_words(comptime!(spec.total_outer_live_words));

    let k_barriers = comptime!(spec.barriers.len());
    #[unroll]
    for barrier in 0usize..k_barriers {
        let barrier_spec = comptime!(spec.barriers[barrier].clone());
        let total_results = comptime!(barrier_spec.total_result_arity());
        let total_indices = comptime!(barrier_spec.total_index_arity());
        let mut lane_values = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
        let mut lane_indices = init_barrier_indices(comptime!(barrier_spec.clone()));
        if active {
            let computed = streaming_strided_pass_barrier::<Acc, N, P>(
                &*arg,
                row,
                lane,
                lines_per_row,
                reduced_extent,
                &outer_words,
                lanes,
                comptime!(barrier_spec.clone()),
                barrier,
            );
            #[unroll]
            for r in 0usize..total_results {
                *lane_values.index_mut(r) = *computed.values.index(r);
            }
            #[unroll]
            for idx in 0usize..total_indices {
                *lane_indices.index_mut(idx) = *computed.indices.index(idx);
            }
        }
        let lane_partials = BarrierPartials::<Acc> {
            values: lane_values,
            indices: lane_indices,
        };
        plane_barrier_reduce_and_outer::<Acc, P>(
            arg,
            &lane_partials,
            &mut outer_words,
            row,
            active,
            reduced_extent,
            barrier_spec,
            barrier,
        );
    }

    if comptime!(spec.has_final_element_stage) && active {
        streaming_strided_pass_final::<N, P>(arg, row, lane, lines_per_row, &outer_words, lanes);
    }
}

// ===========================================================================
// 3. CubeGroups ownership (Shuffles & portable Halving: full K >= 1, M_k >= 1)
// ===========================================================================

/// Sub-plane shuffle barrier reduction and leader broadcast for `GroupReduce::Shuffles`
/// (0 shared memory, 0 `sync_cube`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn group_shuffles_barrier_reduce_and_outer<Acc: Numeric, P: ComposeProgram>(
    arg: &mut P::Arg,
    lane_partials: &BarrierPartials<Acc>,
    outer_words: &mut Sequence<u32>,
    row: usize,
    active: bool,
    reduced_extent: usize,
    #[comptime] units: usize,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
) {
    let m_items = comptime!(barrier_spec.items.len());
    let bcast_offset = comptime!(barrier_spec.outer_word_offset);
    let bcast_words = comptime!(barrier_spec.outer_live_words);
    let share = comptime!(UnitShare::Group {
        unit_bits: units - 1,
    });

    let mut results = Sequence::<Acc>::new();
    let mut indices = Sequence::<u32>::new();
    #[unroll]
    for m in 0usize..m_items {
        let res_off = comptime!(barrier_spec.result_offset(m));
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let monoid = comptime!(op.monoid());
                let total = Acc::across(*lane_partials.values.index(res_off), share, monoid);
                results.push(finalize_reduced::<Acc>(total, reduced_extent, op));
            }
            ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                let lane_w = Welford::<Acc, Const<1>>::from_scalars(
                    *lane_partials.values.index(res_off),
                    *lane_partials.values.index(comptime!(res_off + 1)),
                    *lane_partials.values.index(comptime!(res_off + 2)),
                );
                let total = Welford::<Acc, Const<1>>::across(lane_w, share);
                results.push(total.scalar_mean());
                results.push(total.scalar_m2());
                results.push(total.scalar_weight());
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let idx_slot = comptime!(barrier_spec.indexed_slot(m));
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let lane_idx = Indexed::<Acc, Const<1>>::from_scalars(
                    *lane_partials.values.index(res_off),
                    *lane_partials.indices.index(idx_slot),
                );
                let total = Indexed::<Acc, Const<1>>::across(lane_idx, share, monoid);
                results.push(total.scalar_value());
                indices.push(total.scalar_index());
            }
            ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                let lane_o = OnlineSoftmaxPair::<Acc, Const<1>>::from_scalars(
                    *lane_partials.values.index(res_off),
                    *lane_partials.values.index(comptime!(res_off + 1)),
                );
                let total = OnlineSoftmaxPair::<Acc, Const<1>>::across(lane_o, share);
                results.push(total.scalar_max());
                results.push(total.scalar_sum());
            }
        }
    }
    if active && UNIT_POS_X == 0 {
        P::eval_outer::<Acc>(arg, row, &results, &indices, outer_words, barrier);
    }
    let leader_lane = UNIT_POS_PLANE - UNIT_POS_X;
    #[unroll]
    for w in 0usize..bcast_words {
        let val = plane_shuffle(*outer_words.index(comptime!(bcast_offset + w)), leader_lane);
        *outer_words.index_mut(comptime!(bcast_offset + w)) = val;
    }
}

/// Portable shared-memory halving barrier reduction and broadcast for `GroupReduce::Halving`,
/// reusing one shared slab across all `K` barriers and sharing `log2(units)` barriers across
/// all `M_k` items.
#[cube]
#[allow(clippy::too_many_arguments)]
fn group_halving_barrier_reduce_and_outer<Acc: Numeric, P: ComposeProgram>(
    arg: &mut P::Arg,
    lane_partials: &BarrierPartials<Acc>,
    slots: &mut Shared<[Acc]>,
    index_slots: &mut Sequence<Shared<[u32]>>,
    shared_outer: &mut Shared<[u32]>,
    outer_words: &mut Sequence<u32>,
    row: usize,
    active: bool,
    reduced_extent: usize,
    #[comptime] units: usize,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
    #[comptime] is_last_barrier: bool,
) {
    let m_items = comptime!(barrier_spec.items.len());
    let total_results = comptime!(barrier_spec.total_result_arity());
    let total_indices = comptime!(barrier_spec.total_index_arity());
    let bcast_offset = comptime!(barrier_spec.outer_word_offset);
    let bcast_words = comptime!(barrier_spec.outer_live_words);
    let unit = UNIT_POS_X as usize;
    let group = UNIT_POS_Y as usize;

    #[unroll]
    for r in 0usize..total_results {
        let base = (group * total_results + r) * units;
        slots[base + unit] = *lane_partials.values.index(r);
    }
    #[unroll]
    for idx in 0usize..total_indices {
        let base = (group * total_indices + idx) * units;
        index_slots.index_mut(0usize)[base + unit] = *lane_partials.indices.index(idx);
    }
    sync_cube();

    #[unroll]
    for step in 1usize..comptime!(units.ilog2() as usize + 1) {
        let half = units >> step;
        if unit < half {
            #[unroll]
            for m in 0usize..m_items {
                let res_off = comptime!(barrier_spec.result_offset(m));
                match comptime!(barrier_spec.items[m].kind) {
                    ReduceItemKind::Scalar(op) => {
                        let monoid = comptime!(op.monoid());
                        let base = (group * total_results + res_off) * units;
                        let a = slots[base + unit];
                        let b = slots[base + unit + half];
                        slots[base + unit] = monoid.combine::<Acc>(a, b);
                    }
                    ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                        let base_m = (group * total_results + res_off) * units;
                        let base_q = (group * total_results + comptime!(res_off + 1)) * units;
                        let base_w = (group * total_results + comptime!(res_off + 2)) * units;
                        let a = Welford::<Acc, Const<1>>::from_scalars(
                            slots[base_m + unit],
                            slots[base_q + unit],
                            slots[base_w + unit],
                        );
                        let b = Welford::<Acc, Const<1>>::from_scalars(
                            slots[base_m + unit + half],
                            slots[base_q + unit + half],
                            slots[base_w + unit + half],
                        );
                        let c = Welford::<Acc, Const<1>>::combine(a, b);
                        slots[base_m + unit] = c.scalar_mean();
                        slots[base_q + unit] = c.scalar_m2();
                        slots[base_w + unit] = c.scalar_weight();
                    }
                    ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                        let idx_slot = comptime!(barrier_spec.indexed_slot(m));
                        let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                        let v_base = (group * total_results + res_off) * units;
                        let i_base = (group * total_indices + idx_slot) * units;
                        let a = Indexed::<Acc, Const<1>>::from_scalars(
                            slots[v_base + unit],
                            index_slots.index(0usize)[i_base + unit],
                        );
                        let b = Indexed::<Acc, Const<1>>::from_scalars(
                            slots[v_base + unit + half],
                            index_slots.index(0usize)[i_base + unit + half],
                        );
                        let c = Indexed::<Acc, Const<1>>::combine(a, b, monoid);
                        slots[v_base + unit] = c.scalar_value();
                        index_slots.index_mut(0usize)[i_base + unit] = c.scalar_index();
                    }
                    ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                        let base_m = (group * total_results + res_off) * units;
                        let base_s = (group * total_results + comptime!(res_off + 1)) * units;
                        let a = OnlineSoftmaxPair::<Acc, Const<1>>::from_scalars(
                            slots[base_m + unit],
                            slots[base_s + unit],
                        );
                        let b = OnlineSoftmaxPair::<Acc, Const<1>>::from_scalars(
                            slots[base_m + unit + half],
                            slots[base_s + unit + half],
                        );
                        let c = OnlineSoftmaxPair::<Acc, Const<1>>::combine(a, b);
                        slots[base_m + unit] = c.scalar_max();
                        slots[base_s + unit] = c.scalar_sum();
                    }
                }
            }
        }
        sync_cube();
    }

    if active && UNIT_POS_X == 0 {
        let mut results = Sequence::<Acc>::new();
        let mut indices = Sequence::<u32>::new();
        #[unroll]
        for m in 0usize..m_items {
            let res_off = comptime!(barrier_spec.result_offset(m));
            match comptime!(barrier_spec.items[m].kind) {
                ReduceItemKind::Scalar(op) => {
                    let base = (group * total_results + res_off) * units;
                    results.push(finalize_reduced::<Acc>(slots[base], reduced_extent, op));
                }
                ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                    let base_m = (group * total_results + res_off) * units;
                    let base_q = (group * total_results + comptime!(res_off + 1)) * units;
                    let base_w = (group * total_results + comptime!(res_off + 2)) * units;
                    results.push(slots[base_m]);
                    results.push(slots[base_q]);
                    results.push(slots[base_w]);
                }
                ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                    let idx_slot = comptime!(barrier_spec.indexed_slot(m));
                    let v_base = (group * total_results + res_off) * units;
                    let i_base = (group * total_indices + idx_slot) * units;
                    results.push(slots[v_base]);
                    indices.push(index_slots.index(0usize)[i_base]);
                }
                ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                    let base_m = (group * total_results + res_off) * units;
                    let base_s = (group * total_results + comptime!(res_off + 1)) * units;
                    results.push(slots[base_m]);
                    results.push(slots[base_s]);
                }
            }
        }
        P::eval_outer::<Acc>(arg, row, &results, &indices, outer_words, barrier);
        if comptime!(bcast_words > 0) {
            let out_base = group * bcast_words;
            #[unroll]
            for w in 0usize..bcast_words {
                shared_outer[out_base + w] = *outer_words.index(comptime!(bcast_offset + w));
            }
        }
    }

    if comptime!(bcast_words > 0 || !is_last_barrier) {
        sync_cube();
    }
    if comptime!(bcast_words > 0) {
        let out_base = group * bcast_words;
        #[unroll]
        for w in 0usize..bcast_words {
            *outer_words.index_mut(comptime!(bcast_offset + w)) = shared_outer[out_base + w];
        }
    }
}

/// Multi-row cube where each group of `units` units owns one row in registers (`HeldRow`).
#[cube]
pub fn cube_groups_compose_held_microkernel<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] groups: usize,
    #[comptime] group_reduce: GroupReduce,
    #[comptime] spec: ComposeSpec,
) {
    let unit = UNIT_POS_X as usize;
    let active = row < rows;
    let mut held = init_held_row::<N, P>(&*arg, comptime!(shape.lines_per_unit));
    let mut outer_words = init_outer_words(comptime!(spec.total_outer_live_words));
    let k_barriers = comptime!(spec.barriers.len());

    match comptime!(group_reduce) {
        GroupReduce::Shuffles =>
        {
            #[unroll]
            for barrier in 0usize..k_barriers {
                let barrier_spec = comptime!(spec.barriers[barrier].clone());
                let lane_partials = held_pass_barrier::<Acc, N, P>(
                    &*arg,
                    row,
                    unit,
                    lines_per_row,
                    reduced_extent,
                    active,
                    &mut held,
                    &outer_words,
                    shape,
                    comptime!(barrier_spec.clone()),
                    barrier,
                );
                group_shuffles_barrier_reduce_and_outer::<Acc, P>(
                    arg,
                    &lane_partials,
                    &mut outer_words,
                    row,
                    active,
                    reduced_extent,
                    comptime!(shape.units),
                    barrier_spec,
                    barrier,
                );
            }
        }
        GroupReduce::Halving => {
            let max_results = comptime!(spec.max_result_arity().max(1));
            let max_bcast = comptime!(spec.max_broadcast_words().max(1));
            let mut slots =
                Shared::<[Acc]>::new_slice(comptime!(groups * shape.units * max_results));
            let mut index_slots = Sequence::<Shared<[u32]>>::new();
            if comptime!(spec.has_indexed()) {
                let max_indices = comptime!(spec.max_index_arity().max(1));
                index_slots.push(Shared::<[u32]>::new_slice(comptime!(
                    groups * shape.units * max_indices
                )));
            }
            let mut shared_outer =
                Shared::<[u32]>::new_slice(comptime!((groups * max_bcast).max(1)));
            #[unroll]
            for barrier in 0usize..k_barriers {
                let barrier_spec = comptime!(spec.barriers[barrier].clone());
                let is_last = comptime!(barrier + 1 == k_barriers);
                let lane_partials = held_pass_barrier::<Acc, N, P>(
                    &*arg,
                    row,
                    unit,
                    lines_per_row,
                    reduced_extent,
                    active,
                    &mut held,
                    &outer_words,
                    shape,
                    comptime!(barrier_spec.clone()),
                    barrier,
                );
                group_halving_barrier_reduce_and_outer::<Acc, P>(
                    arg,
                    &lane_partials,
                    &mut slots,
                    &mut index_slots,
                    &mut shared_outer,
                    &mut outer_words,
                    row,
                    active,
                    reduced_extent,
                    comptime!(shape.units),
                    barrier_spec,
                    barrier,
                    is_last,
                );
            }
        }
    }

    if comptime!(spec.has_final_element_stage) && active {
        held_pass_final::<N, P>(arg, row, unit, lines_per_row, &held, &outer_words, shape);
    }
}

/// Multi-row cube where each group of `units` units owns one row in streaming mode.
#[cube]
pub fn cube_groups_compose_streaming_microkernel<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] units: usize,
    #[comptime] groups: usize,
    #[comptime] group_reduce: GroupReduce,
    #[comptime] spec: ComposeSpec,
) {
    let unit = UNIT_POS_X as usize;
    let active = row < rows;
    let mut outer_words = init_outer_words(comptime!(spec.total_outer_live_words));
    let k_barriers = comptime!(spec.barriers.len());

    match comptime!(group_reduce) {
        GroupReduce::Shuffles =>
        {
            #[unroll]
            for barrier in 0usize..k_barriers {
                let barrier_spec = comptime!(spec.barriers[barrier].clone());
                let total_results = comptime!(barrier_spec.total_result_arity());
                let total_indices = comptime!(barrier_spec.total_index_arity());
                let mut lane_values = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
                let mut lane_indices = init_barrier_indices(comptime!(barrier_spec.clone()));
                if active {
                    let computed = streaming_strided_pass_barrier::<Acc, N, P>(
                        &*arg,
                        row,
                        unit,
                        lines_per_row,
                        reduced_extent,
                        &outer_words,
                        units,
                        comptime!(barrier_spec.clone()),
                        barrier,
                    );
                    #[unroll]
                    for r in 0usize..total_results {
                        *lane_values.index_mut(r) = *computed.values.index(r);
                    }
                    #[unroll]
                    for idx in 0usize..total_indices {
                        *lane_indices.index_mut(idx) = *computed.indices.index(idx);
                    }
                }
                let lane_partials = BarrierPartials::<Acc> {
                    values: lane_values,
                    indices: lane_indices,
                };
                group_shuffles_barrier_reduce_and_outer::<Acc, P>(
                    arg,
                    &lane_partials,
                    &mut outer_words,
                    row,
                    active,
                    reduced_extent,
                    units,
                    barrier_spec,
                    barrier,
                );
            }
        }
        GroupReduce::Halving => {
            let max_results = comptime!(spec.max_result_arity().max(1));
            let max_bcast = comptime!(spec.max_broadcast_words().max(1));
            let mut slots = Shared::<[Acc]>::new_slice(comptime!(groups * units * max_results));
            let mut index_slots = Sequence::<Shared<[u32]>>::new();
            if comptime!(spec.has_indexed()) {
                let max_indices = comptime!(spec.max_index_arity().max(1));
                index_slots.push(Shared::<[u32]>::new_slice(comptime!(
                    groups * units * max_indices
                )));
            }
            let mut shared_outer =
                Shared::<[u32]>::new_slice(comptime!((groups * max_bcast).max(1)));
            #[unroll]
            for barrier in 0usize..k_barriers {
                let barrier_spec = comptime!(spec.barriers[barrier].clone());
                let total_results = comptime!(barrier_spec.total_result_arity());
                let total_indices = comptime!(barrier_spec.total_index_arity());
                let is_last = comptime!(barrier + 1 == k_barriers);
                let mut lane_values = init_barrier_accs::<Acc>(comptime!(barrier_spec.clone()));
                let mut lane_indices = init_barrier_indices(comptime!(barrier_spec.clone()));
                if active {
                    let computed = streaming_strided_pass_barrier::<Acc, N, P>(
                        &*arg,
                        row,
                        unit,
                        lines_per_row,
                        reduced_extent,
                        &outer_words,
                        units,
                        comptime!(barrier_spec.clone()),
                        barrier,
                    );
                    #[unroll]
                    for r in 0usize..total_results {
                        *lane_values.index_mut(r) = *computed.values.index(r);
                    }
                    #[unroll]
                    for idx in 0usize..total_indices {
                        *lane_indices.index_mut(idx) = *computed.indices.index(idx);
                    }
                }
                let lane_partials = BarrierPartials::<Acc> {
                    values: lane_values,
                    indices: lane_indices,
                };
                group_halving_barrier_reduce_and_outer::<Acc, P>(
                    arg,
                    &lane_partials,
                    &mut slots,
                    &mut index_slots,
                    &mut shared_outer,
                    &mut outer_words,
                    row,
                    active,
                    reduced_extent,
                    units,
                    barrier_spec,
                    barrier,
                    is_last,
                );
            }
        }
    }

    if comptime!(spec.has_final_element_stage) && active {
        streaming_strided_pass_final::<N, P>(arg, row, unit, lines_per_row, &outer_words, units);
    }
}

// ===========================================================================
// 4. Cube ownership (1 multi-plane cube per row: full K >= 1, M_k >= 1,
//    dead-slot reuse HeldRow + Streaming, optional final element stage)
// ===========================================================================

/// Cooperative multi-item barrier reduction and `eval_outer` for `Cube` ownership, reusing one
/// shared slab (`staged` of `planes * max_result_arity`, optional `staged_indices` of
/// `planes * max_index_arity`, and `shared_outer` of `max_broadcast_words`) across all `K`
/// barriers.
#[cube]
#[allow(clippy::too_many_arguments)]
fn cube_barrier_reduce_and_outer<Acc: Numeric, P: ComposeProgram>(
    arg: &mut P::Arg,
    lane_partials: &BarrierPartials<Acc>,
    staged: &mut Shared<[Acc]>,
    staged_indices: &mut Sequence<Shared<[u32]>>,
    shared_outer: &mut Shared<[u32]>,
    outer_words: &mut Sequence<u32>,
    row: usize,
    reduced_extent: usize,
    #[comptime] planes: usize,
    #[comptime] barrier_spec: BarrierSpec,
    #[comptime] barrier: usize,
    #[comptime] is_last_barrier: bool,
) {
    let m_items = comptime!(barrier_spec.items.len());
    let bcast_offset = comptime!(barrier_spec.outer_word_offset);
    let bcast_words = comptime!(barrier_spec.outer_live_words);

    #[unroll]
    for m in 0usize..m_items {
        let res_off = comptime!(barrier_spec.result_offset(m));
        match comptime!(barrier_spec.items[m].kind) {
            ReduceItemKind::Scalar(op) => {
                let monoid = comptime!(op.monoid());
                let plane_total = Acc::across(
                    *lane_partials.values.index(res_off),
                    UnitShare::Plane,
                    monoid,
                );
                if UNIT_POS_PLANE == 0 {
                    staged[res_off * planes + PLANE_POS as usize] = plane_total;
                }
            }
            ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                let lane_w = Welford::<Acc, Const<1>>::from_scalars(
                    *lane_partials.values.index(res_off),
                    *lane_partials.values.index(comptime!(res_off + 1)),
                    *lane_partials.values.index(comptime!(res_off + 2)),
                );
                let plane_w = Welford::<Acc, Const<1>>::across(lane_w, UnitShare::Plane);
                if UNIT_POS_PLANE == 0 {
                    staged[res_off * planes + PLANE_POS as usize] = plane_w.scalar_mean();
                    staged[comptime!(res_off + 1) * planes + PLANE_POS as usize] =
                        plane_w.scalar_m2();
                    staged[comptime!(res_off + 2) * planes + PLANE_POS as usize] =
                        plane_w.scalar_weight();
                }
            }
            ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                let idx_slot = comptime!(barrier_spec.indexed_slot(m));
                let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                let lane_idx = Indexed::<Acc, Const<1>>::from_scalars(
                    *lane_partials.values.index(res_off),
                    *lane_partials.indices.index(idx_slot),
                );
                let plane_idx =
                    Indexed::<Acc, Const<1>>::across(lane_idx, UnitShare::Plane, monoid);
                if UNIT_POS_PLANE == 0 {
                    staged[res_off * planes + PLANE_POS as usize] = plane_idx.scalar_value();
                    staged_indices.index_mut(0usize)[idx_slot * planes + PLANE_POS as usize] =
                        plane_idx.scalar_index();
                }
            }
            ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                let lane_o = OnlineSoftmaxPair::<Acc, Const<1>>::from_scalars(
                    *lane_partials.values.index(res_off),
                    *lane_partials.values.index(comptime!(res_off + 1)),
                );
                let plane_o = OnlineSoftmaxPair::<Acc, Const<1>>::across(lane_o, UnitShare::Plane);
                if UNIT_POS_PLANE == 0 {
                    staged[res_off * planes + PLANE_POS as usize] = plane_o.scalar_max();
                    staged[comptime!(res_off + 1) * planes + PLANE_POS as usize] =
                        plane_o.scalar_sum();
                }
            }
        }
    }
    sync_cube();

    if PLANE_POS == 0 {
        let lane = UNIT_POS_PLANE as usize;
        let share = comptime!(UnitShare::Group {
            unit_bits: planes.next_power_of_two() - 1,
        });
        let mut results = Sequence::<Acc>::new();
        let mut indices = Sequence::<u32>::new();
        #[unroll]
        for m in 0usize..m_items {
            let res_off = comptime!(barrier_spec.result_offset(m));
            match comptime!(barrier_spec.items[m].kind) {
                ReduceItemKind::Scalar(op) => {
                    let monoid = comptime!(op.monoid());
                    let val = if lane < planes {
                        staged[res_off * planes + lane]
                    } else {
                        Monoid::identity::<Acc>(comptime!(op.edge_monoid()))
                    };
                    let total = Acc::across(val, share, monoid);
                    results.push(finalize_reduced::<Acc>(total, reduced_extent, op));
                }
                ReduceItemKind::WelfordReduce | ReduceItemKind::WelfordCombine => {
                    let val = if lane < planes {
                        Welford::<Acc, Const<1>>::from_scalars(
                            staged[res_off * planes + lane],
                            staged[comptime!(res_off + 1) * planes + lane],
                            staged[comptime!(res_off + 2) * planes + lane],
                        )
                    } else {
                        Welford::<Acc, Const<1>>::identity()
                    };
                    let total = Welford::<Acc, Const<1>>::across(val, share);
                    results.push(total.scalar_mean());
                    results.push(total.scalar_m2());
                    results.push(total.scalar_weight());
                }
                ReduceItemKind::ArgMax | ReduceItemKind::ArgMin => {
                    let idx_slot = comptime!(barrier_spec.indexed_slot(m));
                    let monoid = comptime!(barrier_spec.items[m].indexed_monoid().unwrap());
                    let val = if lane < planes {
                        Indexed::<Acc, Const<1>>::from_scalars(
                            staged[res_off * planes + lane],
                            staged_indices.index(0usize)[idx_slot * planes + lane],
                        )
                    } else {
                        Indexed::<Acc, Const<1>>::identity(monoid)
                    };
                    let total = Indexed::<Acc, Const<1>>::across(val, share, monoid);
                    results.push(total.scalar_value());
                    indices.push(total.scalar_index());
                }
                ReduceItemKind::OnlineSoftmaxReduce | ReduceItemKind::OnlineSoftmaxCombine => {
                    let val = if lane < planes {
                        OnlineSoftmaxPair::<Acc, Const<1>>::from_scalars(
                            staged[res_off * planes + lane],
                            staged[comptime!(res_off + 1) * planes + lane],
                        )
                    } else {
                        OnlineSoftmaxPair::<Acc, Const<1>>::identity()
                    };
                    let total = OnlineSoftmaxPair::<Acc, Const<1>>::across(val, share);
                    results.push(total.scalar_max());
                    results.push(total.scalar_sum());
                }
            }
        }
        if lane == 0 {
            P::eval_outer::<Acc>(arg, row, &results, &indices, outer_words, barrier);
            #[unroll]
            for w in 0usize..bcast_words {
                shared_outer[w] = *outer_words.index(comptime!(bcast_offset + w));
            }
        }
    }

    // Synchronize whenever outer words must be broadcast OR another barrier will reuse `staged`.
    if comptime!(bcast_words > 0 || !is_last_barrier) {
        sync_cube();
    }
    if comptime!(bcast_words > 0) {
        #[unroll]
        for w in 0usize..bcast_words {
            *outer_words.index_mut(comptime!(bcast_offset + w)) = shared_outer[w];
        }
    }
}

/// One multi-plane cube owns one row in registers (`HeldRow`, full `K >= 1`, `M_k >= 1`,
/// dead-slot reuse across barriers, optional final element stage).
#[cube]
pub fn cube_compose_held_microkernel<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] spec: ComposeSpec,
) {
    let unit = PLANE_POS as usize * lanes + UNIT_POS_PLANE as usize;
    let max_results = comptime!(spec.max_result_arity().max(1));
    let max_bcast = comptime!(spec.max_broadcast_words().max(1));
    let mut staged = Shared::<[Acc]>::new_slice(comptime!(planes * max_results));
    let mut staged_indices = Sequence::<Shared<[u32]>>::new();
    if comptime!(spec.has_indexed()) {
        let max_indices = comptime!(spec.max_index_arity().max(1));
        staged_indices.push(Shared::<[u32]>::new_slice(comptime!(planes * max_indices)));
    }
    let mut shared_outer = Shared::<[u32]>::new_slice(max_bcast);
    let mut held = init_held_row::<N, P>(&*arg, comptime!(shape.lines_per_unit));
    let mut outer_words = init_outer_words(comptime!(spec.total_outer_live_words));

    let k_barriers = comptime!(spec.barriers.len());
    #[unroll]
    for barrier in 0usize..k_barriers {
        let barrier_spec = comptime!(spec.barriers[barrier].clone());
        let is_last = comptime!(barrier + 1 == k_barriers);
        let lane_partials = held_pass_barrier_active::<Acc, N, P>(
            &*arg,
            row,
            unit,
            lines_per_row,
            reduced_extent,
            &mut held,
            &outer_words,
            shape,
            comptime!(barrier_spec.clone()),
            barrier,
        );
        cube_barrier_reduce_and_outer::<Acc, P>(
            arg,
            &lane_partials,
            &mut staged,
            &mut staged_indices,
            &mut shared_outer,
            &mut outer_words,
            row,
            reduced_extent,
            planes,
            barrier_spec,
            barrier,
            is_last,
        );
    }

    if comptime!(spec.has_final_element_stage) {
        held_pass_final::<N, P>(arg, row, unit, lines_per_row, &held, &outer_words, shape);
    }
}

/// One multi-plane cube owns one row in streaming mode (full `K >= 1`, `M_k >= 1`, optional final
/// element stage).
#[cube]
pub fn cube_compose_streaming_microkernel<Acc: Numeric, N: Size, P: ComposeProgram>(
    arg: &mut P::Arg,
    row: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
    #[comptime] spec: ComposeSpec,
) {
    let unit = PLANE_POS as usize * lanes + UNIT_POS_PLANE as usize;
    let stride = comptime!(lanes * planes);
    let max_results = comptime!(spec.max_result_arity().max(1));
    let max_bcast = comptime!(spec.max_broadcast_words().max(1));
    let mut staged = Shared::<[Acc]>::new_slice(comptime!(planes * max_results));
    let mut staged_indices = Sequence::<Shared<[u32]>>::new();
    if comptime!(spec.has_indexed()) {
        let max_indices = comptime!(spec.max_index_arity().max(1));
        staged_indices.push(Shared::<[u32]>::new_slice(comptime!(planes * max_indices)));
    }
    let mut shared_outer = Shared::<[u32]>::new_slice(max_bcast);
    let mut outer_words = init_outer_words(comptime!(spec.total_outer_live_words));

    let k_barriers = comptime!(spec.barriers.len());
    #[unroll]
    for barrier in 0usize..k_barriers {
        let barrier_spec = comptime!(spec.barriers[barrier].clone());
        let is_last = comptime!(barrier + 1 == k_barriers);
        let lane_partials = streaming_strided_pass_barrier::<Acc, N, P>(
            &*arg,
            row,
            unit,
            lines_per_row,
            reduced_extent,
            &outer_words,
            stride,
            comptime!(barrier_spec.clone()),
            barrier,
        );
        cube_barrier_reduce_and_outer::<Acc, P>(
            arg,
            &lane_partials,
            &mut staged,
            &mut staged_indices,
            &mut shared_outer,
            &mut outer_words,
            row,
            reduced_extent,
            planes,
            barrier_spec,
            barrier,
            is_last,
        );
    }

    if comptime!(spec.has_final_element_stage) {
        streaming_strided_pass_final::<N, P>(arg, row, unit, lines_per_row, &outer_words, stride);
    }
}

/// Shared memory bytes required by [`cube_barrier_reduce_and_outer`] (single-item convenience).
pub fn cube_compose_shared_bytes(
    planes: usize,
    acc_bytes: usize,
    outer_live_words: usize,
) -> usize {
    cube_compose_shared_bytes_for_spec(planes, 1, acc_bytes, 0, outer_live_words)
}

/// Shared memory bytes required by [`cube_barrier_reduce_and_outer`] for `max_result_arity`
/// parallel result scalars and `max_broadcast_words` broadcast words.
pub fn cube_compose_shared_bytes_for_items(
    planes: usize,
    max_result_arity: usize,
    acc_bytes: usize,
    max_broadcast_words: usize,
) -> usize {
    cube_compose_shared_bytes_for_spec(planes, max_result_arity, acc_bytes, 0, max_broadcast_words)
}

/// Shared memory bytes required by [`cube_barrier_reduce_and_outer`] for `max_result_arity`
/// parallel result scalars, `max_index_arity` parallel `u32` index slots, and
/// `max_broadcast_words` broadcast words.
pub fn cube_compose_shared_bytes_for_spec(
    planes: usize,
    max_result_arity: usize,
    acc_bytes: usize,
    max_index_arity: usize,
    max_broadcast_words: usize,
) -> usize {
    planes * max_result_arity.max(1) * acc_bytes
        + planes * max_index_arity * size_of::<u32>()
        + max_broadcast_words.max(1) * size_of::<u32>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compose::{BarrierSpec, ReduceItemSpec};
    use cubek_std::devices;

    #[test]
    fn group_reduce_picks_shuffles_within_committed_plane_and_halving_without() {
        let m2 = devices::m2_pro();
        let lanes = m2.plane_dim().unwrap() as usize;
        assert_eq!(GroupReduce::of(&m2, 4), GroupReduce::Shuffles);
        assert_eq!(GroupReduce::of(&m2, lanes), GroupReduce::Shuffles);
        assert_eq!(GroupReduce::of(&m2, lanes * 2), GroupReduce::Halving);
        assert_eq!(
            GroupReduce::Shuffles.shared_bytes_per_group(8, 4, 2),
            0,
            "sub-plane shuffles allocate zero shared memory"
        );

        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            assert_eq!(GroupReduce::of(&hw, 16), GroupReduce::Halving);
            assert!(GroupReduce::Halving.shared_bytes_per_group(16, 4, 2) > 0);
        }
    }

    #[test]
    fn compose_spec_and_shared_slab_sizing_handle_parallel_and_multi_barrier() {
        let spec = ComposeSpec {
            barriers: vec![
                BarrierSpec::with_outer_slice(
                    vec![
                        ReduceItemSpec::scalar(ReduceOperation::Sum),
                        ReduceItemSpec::scalar(ReduceOperation::Sum),
                    ],
                    0,
                    2,
                ),
                BarrierSpec::with_outer_slice(
                    vec![ReduceItemSpec::scalar(ReduceOperation::Sum)],
                    2,
                    0,
                ),
            ],
            total_outer_live_words: 2,
            has_final_element_stage: false,
        };
        assert_eq!(spec.barrier_count(), 2);
        assert_eq!(spec.max_items_per_barrier(), 2);
        assert_eq!(spec.max_result_arity(), 2);
        assert_eq!(spec.max_broadcast_words(), 2);
        assert!(!spec.is_single_scalar_with_final());
        assert_eq!(
            cube_compose_shared_bytes_for_items(
                8,
                spec.max_result_arity(),
                4,
                spec.max_broadcast_words()
            ),
            8 * 2 * 4 + 2 * 4
        );
    }
}
