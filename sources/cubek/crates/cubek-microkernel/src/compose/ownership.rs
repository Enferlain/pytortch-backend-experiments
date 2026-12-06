//! Balanced cooperative row-ownership microkernels for composed reductions.
//!
//! Covers all four ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`) in both
//! register-held (`HeldRow`) and re-read (`Streaming`) execution modes:
//!
//! - In-unit accumulation uses balanced multi-accumulator / pairwise trees (4-way in `HeldRow`
//!   and `N == 1` streaming, pairwise oct-tree in `UnitStreaming`, 2-way in vectorized streaming).
//! - Cross-unit reduction folds vector lanes via pairwise [`Monoid::reduce`] and reduces across
//!   units with scalar warp-shuffle trees (`Carrier::across` over `UnitShare::Plane` /
//!   `UnitShare::Group`) and balanced plane-0 warp-shuffle trees (matching `across_planes_scalar`
//!   in `reduce/cube/strided.rs`).
//! - `OuterStage` runs once on the row leader and broadcasts `outer_live_words` 32-bit words
//!   convergently via warp shuffle (`Plane` / sub-plane `CubeGroups`) or shared memory (`Cube` /
//!   halving `CubeGroups`).

use crate::compose::{
    ComposeHeldShape, ComposeOuterStage, ComposeStage0, ComposeStage1, HeldRow, Stage0Output,
};
use crate::reduce::{Accumulable, ReduceOperation, read_mapped};
use cubecl::ir::ElemType;
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Carrier, Monoid};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::Hardware;

/// Work item shared by composed-reduction microkernels and routines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComposeWorkItem {
    /// Reduction operation performed at the barrier (`Sum`, `Mean`, `Prod`, `Max`, `Min`, ...).
    pub operation: ReduceOperation,
    /// Accumulator element type (`f32` for Milestone 1 float sums).
    pub accumulator: ElemType,
    /// Primary full-domain storage element type (governs vector width ceiling and demand bytes).
    pub storage: ElemType,
    /// Total bytes per element across all `ElementLive` slots retained by `HeldRow` (0 if none).
    pub live_bytes_per_elem: usize,
    /// Number of 32-bit words broadcast from `OuterStage` to `Stage1` per row.
    pub outer_live_words: usize,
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

    /// Bytes of shared memory per group required for reduction partials and `outer_live` broadcast.
    pub fn shared_bytes_per_group(
        &self,
        units: usize,
        acc_bytes: usize,
        outer_live_words: usize,
    ) -> usize {
        match self {
            Self::Shuffles => 0,
            Self::Halving => units * acc_bytes + outer_live_words.max(1) * size_of::<u32>(),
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

/// Allocates a compile-time [`Sequence<u32>`] of `outer_live_words` zero-initialized mutable words.
#[cube]
fn init_outer_words(#[comptime] outer_live_words: usize) -> Sequence<u32> {
    let mut words = Sequence::<u32>::new();
    #[unroll]
    for _ in 0..comptime!(outer_live_words) {
        words.push(0u32);
    }
    words
}

/// Balanced Pass-1 accumulation + `HeldRow` capture over `shape.lines_per_unit` strided lines.
///
/// Folds each line's vector lanes via [`Monoid::reduce`] inside the active guard and accumulates
/// across lines using 1, 2, or 4 interleaved scalar accumulators combined pairwise. Folding inside
/// the guard eliminates vector phis across `if row_active` / tail checks (allowing NVRTC to
/// contract `(x0*x0 + x1*x1)` into `FFMA` even on 1–3 line rows) and cuts Pass-1 accumulator
/// registers from `4 * N` to at most `4`.
#[cube]
#[allow(clippy::type_complexity)]
fn held_pass1<Acc: Numeric, N: Size, S0: ComposeStage0>(
    stage0: &S0::Arg,
    row: usize,
    unit: usize,
    lines_per_row: usize,
    row_active: bool,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] operation: ReduceOperation,
) -> (
    Acc,
    HeldRow<<S0::Held as crate::compose::HeldLineFamily>::Line<N>>,
) {
    let monoid = comptime!(operation.monoid());
    let read_map = comptime!(operation.read_map());
    let mut held = HeldRow::<<S0::Held as crate::compose::HeldLineFamily>::Line<N>>::new();
    let id = Monoid::identity::<Acc>(monoid);
    let n_lines = comptime!(shape.lines_per_unit);
    let units = comptime!(shape.units);

    if comptime!(n_lines <= 1) {
        let mut acc = id;
        let mut slot = S0::empty_held::<N>(stage0);
        let run = if comptime!(shape.exact_multiple) {
            row_active
        } else {
            row_active && unit < lines_per_row
        };
        if run {
            let out: Stage0Output<Acc, N, _> = S0::eval_held::<Acc, N>(stage0, row, unit);
            let mapped = read_mapped::<Acc, N>(out.reduced, read_map);
            acc = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
            slot = out.held;
        }
        held.push(slot);
        (acc, held)
    } else if comptime!(n_lines <= 3) {
        let mut acc0 = id;
        let mut acc1 = id;
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            let mut slot = S0::empty_held::<N>(stage0);
            let run = if comptime!(shape.exact_multiple) {
                row_active
            } else {
                row_active && line < lines_per_row
            };
            if run {
                let out: Stage0Output<Acc, N, _> = S0::eval_held::<Acc, N>(stage0, row, line);
                let mapped = read_mapped::<Acc, N>(out.reduced, read_map);
                let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                if comptime!(i == 0) {
                    acc0 = v;
                } else if comptime!(i == 1) {
                    acc1 = v;
                } else {
                    acc0 = monoid.combine::<Acc>(acc0, v);
                }
                slot = out.held;
            }
            held.push(slot);
        }
        (monoid.combine::<Acc>(acc0, acc1), held)
    } else {
        let mut acc0 = id;
        let mut acc1 = id;
        let mut acc2 = id;
        let mut acc3 = id;
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            let mut slot = S0::empty_held::<N>(stage0);
            let run = if comptime!(shape.exact_multiple) {
                row_active
            } else {
                row_active && line < lines_per_row
            };
            if run {
                let out: Stage0Output<Acc, N, _> = S0::eval_held::<Acc, N>(stage0, row, line);
                let mapped = read_mapped::<Acc, N>(out.reduced, read_map);
                let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                if comptime!(i == 0) {
                    acc0 = v;
                } else if comptime!(i == 1) {
                    acc1 = v;
                } else if comptime!(i == 2) {
                    acc2 = v;
                } else if comptime!(i == 3) {
                    acc3 = v;
                } else if comptime!(i % 4 == 0) {
                    acc0 = monoid.combine::<Acc>(acc0, v);
                } else if comptime!(i % 4 == 1) {
                    acc1 = monoid.combine::<Acc>(acc1, v);
                } else if comptime!(i % 4 == 2) {
                    acc2 = monoid.combine::<Acc>(acc2, v);
                } else {
                    acc3 = monoid.combine::<Acc>(acc3, v);
                }
                slot = out.held;
            }
            held.push(slot);
        }
        let p0 = monoid.combine::<Acc>(acc0, acc1);
        let p1 = monoid.combine::<Acc>(acc2, acc3);
        (monoid.combine::<Acc>(p0, p1), held)
    }
}

/// Branchless variant of [`held_pass1`] for single-row-per-cube kernels where `row_active` is
/// statically guaranteed true (eliminates the `if row_active` guard and dummy `empty_held` when
/// `exact_multiple` holds).
#[cube]
#[allow(clippy::type_complexity)]
fn held_pass1_active<Acc: Numeric, N: Size, S0: ComposeStage0>(
    stage0: &S0::Arg,
    row: usize,
    unit: usize,
    lines_per_row: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] operation: ReduceOperation,
) -> (
    Acc,
    HeldRow<<S0::Held as crate::compose::HeldLineFamily>::Line<N>>,
) {
    let monoid = comptime!(operation.monoid());
    let read_map = comptime!(operation.read_map());
    let mut held = HeldRow::<<S0::Held as crate::compose::HeldLineFamily>::Line<N>>::new();
    let id = Monoid::identity::<Acc>(monoid);
    let n_lines = comptime!(shape.lines_per_unit);
    let units = comptime!(shape.units);

    if comptime!(n_lines <= 1) {
        let mut acc = id;
        if comptime!(shape.exact_multiple) {
            let out: Stage0Output<Acc, N, _> = S0::eval_held::<Acc, N>(stage0, row, unit);
            let mapped = read_mapped::<Acc, N>(out.reduced, read_map);
            acc = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
            held.push(out.held);
        } else {
            let mut slot = S0::empty_held::<N>(stage0);
            if unit < lines_per_row {
                let out: Stage0Output<Acc, N, _> = S0::eval_held::<Acc, N>(stage0, row, unit);
                let mapped = read_mapped::<Acc, N>(out.reduced, read_map);
                acc = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                slot = out.held;
            }
            held.push(slot);
        }
        (acc, held)
    } else if comptime!(n_lines <= 3) {
        let mut acc0 = id;
        let mut acc1 = id;
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            if comptime!(shape.exact_multiple) {
                let out: Stage0Output<Acc, N, _> = S0::eval_held::<Acc, N>(stage0, row, line);
                let mapped = read_mapped::<Acc, N>(out.reduced, read_map);
                let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                if comptime!(i == 0) {
                    acc0 = v;
                } else if comptime!(i == 1) {
                    acc1 = v;
                } else {
                    acc0 = monoid.combine::<Acc>(acc0, v);
                }
                held.push(out.held);
            } else {
                let mut slot = S0::empty_held::<N>(stage0);
                if line < lines_per_row {
                    let out: Stage0Output<Acc, N, _> = S0::eval_held::<Acc, N>(stage0, row, line);
                    let mapped = read_mapped::<Acc, N>(out.reduced, read_map);
                    let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                    if comptime!(i == 0) {
                        acc0 = v;
                    } else if comptime!(i == 1) {
                        acc1 = v;
                    } else {
                        acc0 = monoid.combine::<Acc>(acc0, v);
                    }
                    slot = out.held;
                }
                held.push(slot);
            }
        }
        (monoid.combine::<Acc>(acc0, acc1), held)
    } else {
        let mut acc0 = id;
        let mut acc1 = id;
        let mut acc2 = id;
        let mut acc3 = id;
        #[unroll]
        for i in 0..n_lines {
            let line = unit + i * units;
            if comptime!(shape.exact_multiple) {
                let out: Stage0Output<Acc, N, _> = S0::eval_held::<Acc, N>(stage0, row, line);
                let mapped = read_mapped::<Acc, N>(out.reduced, read_map);
                let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                if comptime!(i == 0) {
                    acc0 = v;
                } else if comptime!(i == 1) {
                    acc1 = v;
                } else if comptime!(i == 2) {
                    acc2 = v;
                } else if comptime!(i == 3) {
                    acc3 = v;
                } else if comptime!(i % 4 == 0) {
                    acc0 = monoid.combine::<Acc>(acc0, v);
                } else if comptime!(i % 4 == 1) {
                    acc1 = monoid.combine::<Acc>(acc1, v);
                } else if comptime!(i % 4 == 2) {
                    acc2 = monoid.combine::<Acc>(acc2, v);
                } else {
                    acc3 = monoid.combine::<Acc>(acc3, v);
                }
                held.push(out.held);
            } else {
                let mut slot = S0::empty_held::<N>(stage0);
                if line < lines_per_row {
                    let out: Stage0Output<Acc, N, _> = S0::eval_held::<Acc, N>(stage0, row, line);
                    let mapped = read_mapped::<Acc, N>(out.reduced, read_map);
                    let v = Monoid::reduce::<Acc, N>(mapped, N::value(), monoid);
                    if comptime!(i == 0) {
                        acc0 = v;
                    } else if comptime!(i == 1) {
                        acc1 = v;
                    } else if comptime!(i == 2) {
                        acc2 = v;
                    } else if comptime!(i == 3) {
                        acc3 = v;
                    } else if comptime!(i % 4 == 0) {
                        acc0 = monoid.combine::<Acc>(acc0, v);
                    } else if comptime!(i % 4 == 1) {
                        acc1 = monoid.combine::<Acc>(acc1, v);
                    } else if comptime!(i % 4 == 2) {
                        acc2 = monoid.combine::<Acc>(acc2, v);
                    } else {
                        acc3 = monoid.combine::<Acc>(acc3, v);
                    }
                    slot = out.held;
                }
                held.push(slot);
            }
        }
        let p0 = monoid.combine::<Acc>(acc0, acc1);
        let p1 = monoid.combine::<Acc>(acc2, acc3);
        (monoid.combine::<Acc>(p0, p1), held)
    }
}

/// Pass-2 consumer walk reading retained slots from `held` and writing reduction-scope stores.
#[cube]
fn held_pass2<N: Size, S1: ComposeStage1>(
    stage1: &mut S1::Arg,
    row: usize,
    unit: usize,
    lines_per_row: usize,
    held: &HeldRow<<S1::Held as crate::compose::HeldLineFamily>::Line<N>>,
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
            S1::eval_held::<N>(stage1, row, line, held.get(i), outer_words);
        } else if line < lines_per_row {
            S1::eval_held::<N>(stage1, row, line, held.get(i), outer_words);
        }
    }
}

/// Pairwise oct-tree streaming Pass 1 for a single unit owning one whole row
/// (matching `UnitDirectReduceMicrokernel` in `cubek-microkernel::reduce::unit`).
#[cube]
fn streaming_unit_pass1<Acc: Numeric, N: Size, S0: ComposeStage0>(
    stage0: &S0::Arg,
    row: usize,
    lines_per_row: usize,
    #[comptime] operation: ReduceOperation,
) -> Vector<Acc, N> {
    let monoid = comptime!(operation.monoid());
    let read_map = comptime!(operation.read_map());
    let id_vec = Vector::<Acc, N>::new(Monoid::identity::<Acc>(monoid));
    let mut acc0 = id_vec;
    let mut acc1 = id_vec;
    let octs = lines_per_row / 8;
    for oct in 0..octs {
        let base = oct * 8;
        let v0 = read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, base), read_map);
        let v1 = read_mapped::<Acc, N>(
            S0::eval_streaming::<Acc, N>(stage0, row, base + 1),
            read_map,
        );
        let v2 = read_mapped::<Acc, N>(
            S0::eval_streaming::<Acc, N>(stage0, row, base + 2),
            read_map,
        );
        let v3 = read_mapped::<Acc, N>(
            S0::eval_streaming::<Acc, N>(stage0, row, base + 3),
            read_map,
        );
        let q0 = monoid.combine::<Vector<Acc, N>>(
            monoid.combine::<Vector<Acc, N>>(v0, v1),
            monoid.combine::<Vector<Acc, N>>(v2, v3),
        );
        let v4 = read_mapped::<Acc, N>(
            S0::eval_streaming::<Acc, N>(stage0, row, base + 4),
            read_map,
        );
        let v5 = read_mapped::<Acc, N>(
            S0::eval_streaming::<Acc, N>(stage0, row, base + 5),
            read_map,
        );
        let v6 = read_mapped::<Acc, N>(
            S0::eval_streaming::<Acc, N>(stage0, row, base + 6),
            read_map,
        );
        let v7 = read_mapped::<Acc, N>(
            S0::eval_streaming::<Acc, N>(stage0, row, base + 7),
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
        let v0 = read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, rem), read_map);
        let v1 =
            read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, rem + 1), read_map);
        let v2 =
            read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, rem + 2), read_map);
        let v3 =
            read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, rem + 3), read_map);
        let q = monoid.combine::<Vector<Acc, N>>(
            monoid.combine::<Vector<Acc, N>>(v0, v1),
            monoid.combine::<Vector<Acc, N>>(v2, v3),
        );
        acc0 = monoid.combine::<Vector<Acc, N>>(acc0, q);
        rem += 4;
    }
    for line in rem..lines_per_row {
        let v = read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, line), read_map);
        acc1 = monoid.combine::<Vector<Acc, N>>(acc1, v);
    }
    monoid.combine::<Vector<Acc, N>>(acc0, acc1)
}

/// Balanced strided streaming Pass 1 for cooperative row owners (`stride = units`):
/// - When `N == 1` (unvectorized odd-length rows), uses 4 interleaved accumulators combined
///   pairwise (matching `UnitStridedReduceMicrokernel`).
/// - When `N > 1`, uses 2 interleaved vector accumulators combined pairwise over branchless full
///   pairs plus tail.
#[cube]
fn streaming_strided_pass1<Acc: Numeric, N: Size, S0: ComposeStage0>(
    stage0: &S0::Arg,
    row: usize,
    first: usize,
    lines_per_row: usize,
    #[comptime] stride: usize,
    #[comptime] operation: ReduceOperation,
) -> Vector<Acc, N> {
    let monoid = comptime!(operation.monoid());
    let read_map = comptime!(operation.read_map());
    let id_vec = Vector::<Acc, N>::new(Monoid::identity::<Acc>(monoid));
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
            let v0 =
                read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, base), read_map);
            let v1 = read_mapped::<Acc, N>(
                S0::eval_streaming::<Acc, N>(stage0, row, base + stride),
                read_map,
            );
            let v2 = read_mapped::<Acc, N>(
                S0::eval_streaming::<Acc, N>(stage0, row, base + stride * 2),
                read_map,
            );
            let v3 = read_mapped::<Acc, N>(
                S0::eval_streaming::<Acc, N>(stage0, row, base + stride * 3),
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
                S0::eval_streaming::<Acc, N>(stage0, row, rem_base),
                read_map,
            );
            acc0 = monoid.combine::<Vector<Acc, N>>(acc0, v0);
            let l1 = rem_base + stride;
            if l1 < lines_per_row {
                let v1 =
                    read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, l1), read_map);
                acc1 = monoid.combine::<Vector<Acc, N>>(acc1, v1);
                let l2 = rem_base + stride * 2;
                if l2 < lines_per_row {
                    let v2 = read_mapped::<Acc, N>(
                        S0::eval_streaming::<Acc, N>(stage0, row, l2),
                        read_map,
                    );
                    acc2 = monoid.combine::<Vector<Acc, N>>(acc2, v2);
                    let l3 = rem_base + stride * 3;
                    if l3 < lines_per_row {
                        let v3 = read_mapped::<Acc, N>(
                            S0::eval_streaming::<Acc, N>(stage0, row, l3),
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
            let v0 =
                read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, base), read_map);
            let v1 = read_mapped::<Acc, N>(
                S0::eval_streaming::<Acc, N>(stage0, row, base + stride),
                read_map,
            );
            acc0 = monoid.combine::<Vector<Acc, N>>(acc0, v0);
            acc1 = monoid.combine::<Vector<Acc, N>>(acc1, v1);
        }
        let rem_base = first + full_pairs * pair_stride;
        if rem_base < lines_per_row {
            let v0 = read_mapped::<Acc, N>(
                S0::eval_streaming::<Acc, N>(stage0, row, rem_base),
                read_map,
            );
            acc0 = monoid.combine::<Vector<Acc, N>>(acc0, v0);
            let l1 = rem_base + stride;
            if l1 < lines_per_row {
                let v1 =
                    read_mapped::<Acc, N>(S0::eval_streaming::<Acc, N>(stage0, row, l1), read_map);
                acc1 = monoid.combine::<Vector<Acc, N>>(acc1, v1);
            }
        }
        monoid.combine::<Vector<Acc, N>>(acc0, acc1)
    }
}

/// Branchless-main-loop streaming Pass 2 for cooperative row owners (`stride = units`).
///
/// Traverses lines in reverse order (tail first, then `full_steps - 1` down to `0`) so the most
/// recently loaded lines from Pass 1 are consumed while still hot in L1/L2 before LRU eviction,
/// avoiding classic forward-sweep cache thrashing on long rows. Every line is independent in Pass 2.
#[cube]
fn streaming_strided_pass2<N: Size, S1: ComposeStage1>(
    stage1: &mut S1::Arg,
    row: usize,
    first: usize,
    lines_per_row: usize,
    outer_words: &Sequence<u32>,
    #[comptime] stride: usize,
) {
    let full_steps = lines_per_row / stride;
    let last = first + full_steps * stride;
    if last < lines_per_row {
        S1::eval_streaming::<N>(stage1, row, last, outer_words);
    }
    for rev in 0..full_steps {
        let step = full_steps - 1usize - rev;
        let line = first + step * stride;
        S1::eval_streaming::<N>(stage1, row, line, outer_words);
    }
}

// ===========================================================================
// 1. Unit ownership (1 unit per row)
// ===========================================================================

/// Single unit owns one whole row in registers (`HeldRow`).
#[cube]
pub fn unit_compose_held_microkernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1<Held = S0::Held>,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    row: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) {
    let (total, held) =
        held_pass1_active::<Acc, N, S0>(stage0, row, 0usize, lines_per_row, shape, operation);
    let reduced = finalize_reduced::<Acc>(total, reduced_extent, operation);
    let mut outer_words = init_outer_words(outer_live_words);
    O::eval_outer::<Acc>(outer, row, reduced, &mut outer_words);
    held_pass2::<N, S1>(
        stage1,
        row,
        0usize,
        lines_per_row,
        &held,
        &outer_words,
        shape,
    );
}

/// Single unit owns one whole row in streaming mode (pairwise oct-tree Pass 1 + streaming Pass 2).
#[cube]
pub fn unit_compose_streaming_microkernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    row: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) {
    let monoid = comptime!(operation.monoid());
    let acc = streaming_unit_pass1::<Acc, N, S0>(stage0, row, lines_per_row, operation);
    let total = Monoid::reduce::<Acc, N>(acc, N::value(), monoid);
    let reduced = finalize_reduced::<Acc>(total, reduced_extent, operation);
    let mut outer_words = init_outer_words(outer_live_words);
    O::eval_outer::<Acc>(outer, row, reduced, &mut outer_words);
    for line in 0..lines_per_row {
        S1::eval_streaming::<N>(stage1, row, line, &outer_words);
    }
}

// ===========================================================================
// 2. Plane ownership (1 plane / warp per row, 0 shared memory, 0 sync_cube)
// ===========================================================================

/// One plane owns one row in registers (`HeldRow`).
///
/// Folds each lane's scalar accumulator via `Acc::across(..., UnitShare::Plane, ...)` and
/// broadcasts `outer_live` from lane 0 via `plane_broadcast`. All lanes execute the warp shuffles
/// convergently; only active rows (`row < rows`) execute stage loads/stores.
#[cube]
pub fn plane_compose_held_microkernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1<Held = S0::Held>,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    row: usize,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) {
    let monoid = comptime!(operation.monoid());
    let lane = UNIT_POS_PLANE as usize;
    let active = row < rows;
    let (lane_sum, held) =
        held_pass1::<Acc, N, S0>(stage0, row, lane, lines_per_row, active, shape, operation);
    let total = Acc::across(lane_sum, UnitShare::Plane, monoid);
    let reduced = finalize_reduced::<Acc>(total, reduced_extent, operation);
    let mut outer_words = init_outer_words(outer_live_words);
    if active && UNIT_POS_PLANE == 0 {
        O::eval_outer::<Acc>(outer, row, reduced, &mut outer_words);
    }
    #[unroll]
    for k in 0..comptime!(outer_live_words) {
        let w = plane_broadcast(*outer_words.index(k), 0u32);
        *outer_words.index_mut(k) = w;
    }
    if active {
        held_pass2::<N, S1>(stage1, row, lane, lines_per_row, &held, &outer_words, shape);
    }
}

/// One plane owns one row in streaming mode (0 shared memory, 0 `sync_cube`).
#[cube]
pub fn plane_compose_streaming_microkernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    row: usize,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] lanes: usize,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) {
    let monoid = comptime!(operation.monoid());
    let lane = UNIT_POS_PLANE as usize;
    let active = row < rows;
    let mut acc = Vector::<Acc, N>::new(Monoid::identity::<Acc>(monoid));
    if active {
        acc = streaming_strided_pass1::<Acc, N, S0>(
            stage0,
            row,
            lane,
            lines_per_row,
            lanes,
            operation,
        );
    }
    let total =
        Vector::<Acc, N>::across_row(acc, UnitShare::Plane, monoid, N::value()).extract(0usize);
    let reduced = finalize_reduced::<Acc>(total, reduced_extent, operation);
    let mut outer_words = init_outer_words(outer_live_words);
    if active && UNIT_POS_PLANE == 0 {
        O::eval_outer::<Acc>(outer, row, reduced, &mut outer_words);
    }
    #[unroll]
    for k in 0..comptime!(outer_live_words) {
        let w = plane_broadcast(*outer_words.index(k), 0u32);
        *outer_words.index_mut(k) = w;
    }
    if active {
        streaming_strided_pass2::<N, S1>(stage1, row, lane, lines_per_row, &outer_words, lanes);
    }
}

// ===========================================================================
// 3. CubeGroups ownership (power-of-2 sub-plane groups or portable Halving)
// ===========================================================================

/// Reduces `acc` across a group of `units` units (`UNIT_POS_X` within group `UNIT_POS_Y`), runs
/// `OuterStage` on each active group's leader (`UNIT_POS_X == 0`), and broadcasts `outer_live`
/// words to every unit in the group.
#[cube]
fn group_reduce_and_outer<Acc: Numeric, O: ComposeOuterStage>(
    outer: &mut O::Arg,
    lane_sum: Acc,
    row: usize,
    active: bool,
    reduced_extent: usize,
    #[comptime] units: usize,
    #[comptime] groups: usize,
    #[comptime] group_reduce: GroupReduce,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) -> Sequence<u32> {
    let monoid = comptime!(operation.monoid());
    let unit = UNIT_POS_X as usize;
    let group = UNIT_POS_Y as usize;
    let mut outer_words = init_outer_words(outer_live_words);

    match comptime!(group_reduce) {
        GroupReduce::Shuffles => {
            let share = comptime!(UnitShare::Group {
                unit_bits: units - 1,
            });
            let total = Acc::across(lane_sum, share, monoid);
            let reduced = finalize_reduced::<Acc>(total, reduced_extent, operation);
            if active && UNIT_POS_X == 0 {
                O::eval_outer::<Acc>(outer, row, reduced, &mut outer_words);
            }
            let leader_lane = UNIT_POS_PLANE - UNIT_POS_X;
            #[unroll]
            for k in 0..comptime!(outer_live_words) {
                let w = plane_shuffle(*outer_words.index(k), leader_lane);
                *outer_words.index_mut(k) = w;
            }
        }
        GroupReduce::Halving => {
            let mut slots = Shared::<[Acc]>::new_slice(comptime!(groups * units));
            let mut shared_outer =
                Shared::<[u32]>::new_slice(comptime!((groups * outer_live_words).max(1)));
            let first = group * units;
            slots[first + unit] = lane_sum;
            sync_cube();
            #[unroll]
            for step in 1..comptime!(units.ilog2() as usize + 1) {
                let half = units >> step;
                if unit < half {
                    let a = slots[first + unit];
                    let b = slots[first + unit + half];
                    slots[first + unit] = monoid.combine::<Acc>(a, b);
                }
                sync_cube();
            }
            if active && UNIT_POS_X == 0 {
                let reduced = finalize_reduced::<Acc>(slots[first], reduced_extent, operation);
                O::eval_outer::<Acc>(outer, row, reduced, &mut outer_words);
                if comptime!(outer_live_words > 0) {
                    let out_base = group * outer_live_words;
                    #[unroll]
                    for k in 0..comptime!(outer_live_words) {
                        shared_outer[out_base + k] = *outer_words.index(k);
                    }
                }
            }
            if comptime!(outer_live_words > 0) {
                sync_cube();
                let out_base = group * outer_live_words;
                #[unroll]
                for k in 0..comptime!(outer_live_words) {
                    *outer_words.index_mut(k) = shared_outer[out_base + k];
                }
            }
        }
    }

    outer_words
}

/// Multi-row cube where each group of `units` units owns one row in registers (`HeldRow`).
#[cube]
pub fn cube_groups_compose_held_microkernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1<Held = S0::Held>,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    row: usize,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] groups: usize,
    #[comptime] group_reduce: GroupReduce,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) {
    let unit = UNIT_POS_X as usize;
    let active = row < rows;
    let (lane_sum, held) =
        held_pass1::<Acc, N, S0>(stage0, row, unit, lines_per_row, active, shape, operation);
    let outer_words = group_reduce_and_outer::<Acc, O>(
        outer,
        lane_sum,
        row,
        active,
        reduced_extent,
        comptime!(shape.units),
        groups,
        group_reduce,
        operation,
        outer_live_words,
    );
    if active {
        held_pass2::<N, S1>(stage1, row, unit, lines_per_row, &held, &outer_words, shape);
    }
}

/// Multi-row cube where each group of `units` units owns one row in streaming mode.
#[cube]
pub fn cube_groups_compose_streaming_microkernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    row: usize,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] units: usize,
    #[comptime] groups: usize,
    #[comptime] group_reduce: GroupReduce,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) {
    let monoid = comptime!(operation.monoid());
    let unit = UNIT_POS_X as usize;
    let active = row < rows;
    let mut acc = Vector::<Acc, N>::new(Monoid::identity::<Acc>(monoid));
    if active {
        acc = streaming_strided_pass1::<Acc, N, S0>(
            stage0,
            row,
            unit,
            lines_per_row,
            units,
            operation,
        );
    }
    let lane_sum = Monoid::reduce::<Acc, N>(acc, N::value(), monoid);
    let outer_words = group_reduce_and_outer::<Acc, O>(
        outer,
        lane_sum,
        row,
        active,
        reduced_extent,
        units,
        groups,
        group_reduce,
        operation,
        outer_live_words,
    );
    if active {
        streaming_strided_pass2::<N, S1>(stage1, row, unit, lines_per_row, &outer_words, units);
    }
}

// ===========================================================================
// 4. Cube ownership (1 multi-plane cube per row, balanced plane-0 shuffle tree)
// ===========================================================================

/// Reduces `lane_sum` across `planes` planes (`CubeDim = (lanes, planes, 1)`) using `Acc::across` +
/// a balanced plane-0 warp-shuffle tree (matching `across_planes_scalar` in
/// `cubek-microkernel::reduce::cube::strided`), executes `OuterStage` on lane 0 of plane 0, and
/// broadcasts `outer_live` words across the cube in two `sync_cube()` barriers total.
#[cube]
fn cube_reduce_and_outer<Acc: Numeric, O: ComposeOuterStage>(
    outer: &mut O::Arg,
    lane_sum: Acc,
    row: usize,
    reduced_extent: usize,
    #[comptime] planes: usize,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) -> Sequence<u32> {
    let monoid = comptime!(operation.monoid());
    let plane_total = Acc::across(lane_sum, UnitShare::Plane, monoid);

    let mut staged = Shared::<[Acc]>::new_slice(planes);
    let mut shared_outer = Shared::<[u32]>::new_slice(comptime!(outer_live_words.max(1)));
    let mut outer_words = init_outer_words(outer_live_words);

    if UNIT_POS_PLANE == 0 {
        staged[PLANE_POS as usize] = plane_total;
    }
    sync_cube();

    if PLANE_POS == 0 {
        let lane = UNIT_POS_PLANE as usize;
        let val = if lane < planes {
            staged[lane]
        } else {
            Monoid::identity::<Acc>(monoid)
        };
        let share = comptime!(UnitShare::Group {
            unit_bits: planes.next_power_of_two() - 1,
        });
        let total = Acc::across(val, share, monoid);
        if lane == 0 {
            let reduced = finalize_reduced::<Acc>(total, reduced_extent, operation);
            O::eval_outer::<Acc>(outer, row, reduced, &mut outer_words);
            #[unroll]
            for k in 0..comptime!(outer_live_words) {
                shared_outer[k] = *outer_words.index(k);
            }
        }
    }
    sync_cube();

    #[unroll]
    for k in 0..comptime!(outer_live_words) {
        *outer_words.index_mut(k) = shared_outer[k];
    }
    outer_words
}

/// One multi-plane cube owns one row in registers (`HeldRow`).
#[cube]
pub fn cube_compose_held_microkernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1<Held = S0::Held>,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    row: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) {
    let unit = PLANE_POS as usize * lanes + UNIT_POS_PLANE as usize;
    let (lane_sum, held) =
        held_pass1_active::<Acc, N, S0>(stage0, row, unit, lines_per_row, shape, operation);
    let outer_words = cube_reduce_and_outer::<Acc, O>(
        outer,
        lane_sum,
        row,
        reduced_extent,
        planes,
        operation,
        outer_live_words,
    );
    held_pass2::<N, S1>(stage1, row, unit, lines_per_row, &held, &outer_words, shape);
}

/// One multi-plane cube owns one row in streaming mode.
#[cube]
pub fn cube_compose_streaming_microkernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    row: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
) {
    let monoid = comptime!(operation.monoid());
    let unit = PLANE_POS as usize * lanes + UNIT_POS_PLANE as usize;
    let stride = comptime!(lanes * planes);
    let acc =
        streaming_strided_pass1::<Acc, N, S0>(stage0, row, unit, lines_per_row, stride, operation);
    let lane_sum = Monoid::reduce::<Acc, N>(acc, N::value(), monoid);
    let outer_words = cube_reduce_and_outer::<Acc, O>(
        outer,
        lane_sum,
        row,
        reduced_extent,
        planes,
        operation,
        outer_live_words,
    );
    streaming_strided_pass2::<N, S1>(stage1, row, unit, lines_per_row, &outer_words, stride);
}

/// Shared memory bytes required by [`cube_reduce_and_outer`].
pub fn cube_compose_shared_bytes(
    planes: usize,
    acc_bytes: usize,
    outer_live_words: usize,
) -> usize {
    planes * acc_bytes + outer_live_words.max(1) * size_of::<u32>()
}

#[cfg(test)]
mod tests {
    use super::*;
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
}
