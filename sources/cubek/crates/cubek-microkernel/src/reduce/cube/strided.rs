use crate::reduce::read::{RowsRead, UnitStridedReduceMicrokernel};
use crate::reduce::{Accumulable, ReduceWorkItem};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Carrier, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// Lines that one cube reads together, its units in turns, and meets into one carrier its
/// first unit is left with.
///
/// It is the read of [`CubeLineReduceMicrokernel`](crate::reduce::cube::CubeLineReduceMicrokernel),
/// whose rows it holds whole, and of
/// [`CubePartialReduceMicrokernel`](crate::reduce::cube::CubePartialReduceMicrokernel), whose part.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStridedReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
    #[cube(comptime)]
    lanes: usize,
    #[cube(comptime)]
    planes: usize,
}

impl CubeStridedReduceMicrokernel {
    /// The read of `item` by a cube of `planes` planes of `lanes` units.
    ///
    /// # Guarantees
    ///
    /// - Its [`reduce`](Self::reduce) runs on that cube, and its figures count it.
    pub fn new(item: ReduceWorkItem, lanes: usize, planes: usize) -> Self {
        Self {
            item,
            lanes,
            planes,
        }
    }

    /// The units of its cube.
    ///
    /// # Guarantees
    ///
    /// - Its planes times its lanes, the cube its [`reduce`](Self::reduce) runs on.
    pub fn units(&self) -> usize {
        self.lanes * self.planes
    }

    /// The lanes in each plane of its cube.
    pub const fn lanes(&self) -> usize {
        self.lanes
    }

    /// Bytes of shared memory it allocates with its lines `width` lanes wide.
    ///
    /// # Guarantees
    ///
    /// - What its [`reduce`](Self::reduce) allocates at that width: one slot of the carrier a
    ///   plane, which its planes meet through, and one line in place of the indices of a carrier
    ///   that keeps none.
    pub fn shared_memory_bytes_at_lane_count(&self, width: usize) -> usize {
        self.item.staged_bytes(self.planes, width)
    }
}

impl core::fmt::Display for CubeStridedReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{:?} {:?} lanes={} planes={}",
            self.item.operation, self.item.lines_along, self.lanes, self.planes
        )
    }
}

#[cube]
impl CubeStridedReduceMicrokernel {
    /// The lines of `input` accumulated by the cube into `C`, the line at `l` read as line
    /// `first_line + l` of its row, a row of `values` values. Its barriers span the cube, every
    /// unit of which reaches them.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - The cube that runs it holds the planes it was built with ([`new`](Self::new)), each as
    ///   wide as the lanes it was built with, the width the device commits to.
    /// - Past `values`, `input` reads the edge monoid's identity.
    /// - Its shared memory at the launch's width
    ///   ([`shared_memory_bytes_at_lane_count`](Self::shared_memory_bytes_at_lane_count)) fits the
    ///   device's budget.
    ///
    /// # Guarantees
    ///
    /// - The cube's first unit holds the total; the others hold a partial or the identity.
    pub fn reduce<In: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
        &self,
        input: &Tile,
        first_line: usize,
        values: usize,
    ) -> RowsRead<C> {
        cube_strided_reduce_microkernel::<In, Acc, N, C>(
            input,
            first_line,
            values,
            self.item,
            self.lanes,
            self.planes,
        )
    }
}

impl CubeStridedReduceMicrokernel {
    pub(crate) fn item(&self) -> ReduceWorkItem {
        self.item
    }
}

/// Consecutive units read consecutive lines, each plane's lanes meet in the plane's instructions and
/// the planes in shared memory ([`across_planes`]).
#[cube]
fn cube_strided_reduce_microkernel<In: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    input: &Tile,
    first_line: usize,
    values: usize,
    #[comptime] item: ReduceWorkItem,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
) -> RowsRead<C> {
    let monoid = item.operation.monoid();
    let unit = PLANE_POS as usize * lanes + UNIT_POS_PLANE as usize;
    let read = comptime!(UnitStridedReduceMicrokernel::new(item, lanes * planes))
        .runtime()
        .reduce::<In, Acc, N, C>(input, unit, first_line, values);

    let width = N::value();
    let row_lanes = comptime!(if item.lines_along == crate::reduce::REDUCED {
        width
    } else {
        1
    });
    let plane = C::across_row(read.carrier, UnitShare::Plane, monoid, row_lanes);
    let one_column = comptime!(1usize);
    let planes_fit_warp = comptime!(planes > 0 && planes.next_power_of_two() <= lanes);
    let scalar_plane_tree = comptime!(
        !item.operation.carrier().carries_indices()
            && item.operation.written_per_row() == 1
            && row_lanes > 1
            && planes_fit_warp
    );
    let total = if comptime!(scalar_plane_tree) {
        across_planes_scalar::<Acc, N, C>(plane, planes, item)
    } else if comptime!(planes_fit_warp && item.operation.written_per_row() == 1) {
        across_planes_shuffle::<Acc, N, C>(plane, planes, item)
    } else {
        across_planes::<Acc, N, C>(plane, 0, UNIT_POS_PLANE == 0, one_column, planes, item)
    };
    RowsRead::<C> {
        carrier: total,
        value_count: read.value_count,
    }
}

/// Scalar plane-0 warp-shuffle tree merge for `Values` carriers whose `N` lanes
/// were already folded into lane 0 by `across_row`: stages 1 scalar per plane
/// and combines `0..planes` in `log2(planes)` butterfly shuffles across plane 0
/// with O(1) register usage.
#[cube]
fn across_planes_scalar<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    acc: C,
    #[comptime] planes: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let monoid = item.operation.monoid();
    let mut staged = Shared::<[Acc]>::new_slice(planes);
    if UNIT_POS_PLANE == 0 {
        staged[PLANE_POS as usize] = C::value_line(&acc, 0usize).extract(0usize);
    }
    sync_cube();
    let mut out = C::identity(monoid);
    if PLANE_POS == 0 {
        let lane = UNIT_POS_PLANE as usize;
        let val = if lane < planes {
            staged[lane]
        } else {
            cubecl::tile::Monoid::identity::<Acc>(monoid)
        };
        let share = comptime!(UnitShare::Group {
            unit_bits: planes.next_power_of_two() - 1,
        });
        let merged = Acc::across(val, share, monoid);
        let mut vec = Vector::new(cubecl::tile::Monoid::identity::<Acc>(monoid));
        vec.insert(0usize, merged);
        C::set_line(&mut out, 0usize, vec, Vector::new(0u32));
    }
    sync_cube();
    out
}

/// Single-slot plane-0 warp-shuffle tree merge for 1-column carriers (e.g.
/// unvectorized `N == 1` or `Indexed`): each lane `t < planes` of plane 0 loads
/// plane `t`'s staged partial and combines via a balanced `Group` shuffle tree,
/// avoiding the O(planes) register blowup of unrolling 16 shared loads in one thread.
#[cube]
fn across_planes_shuffle<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    acc: C,
    #[comptime] planes: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let operation = item.operation;
    let monoid = operation.monoid();
    let with_indices = operation.carrier().carries_indices();
    let index_lines = comptime!(match with_indices {
        true => planes,
        false => 1,
    });
    let mut values = Shared::<[Vector<Acc, N>]>::new_slice(planes);
    let mut indices = Shared::<[Vector<u32, N>]>::new_slice(index_lines);
    if UNIT_POS_PLANE == 0 {
        stage_partial::<Acc, N, C>(&mut values, &mut indices, PLANE_POS as usize, acc, item);
    }
    sync_cube();
    let mut out = C::identity(monoid);
    if PLANE_POS == 0 {
        let lane = UNIT_POS_PLANE as usize;
        let mut partial = C::identity(monoid);
        if lane < planes {
            partial = staged_partial::<Acc, N, C>(&values, &indices, lane, item);
        }
        let share = comptime!(UnitShare::Group {
            unit_bits: planes.next_power_of_two() - 1,
        });
        out = C::across(partial, share, monoid);
    }
    sync_cube();
    out
}
/// The partials of the cube's planes, each already met across its own lanes, met in shared
/// memory, one total for each of the `columns` lines of rows its units lie across: the unit of
/// each plane and column where `stages` is set stages its partial, `acc`, in that column's slot of
/// its plane, the cube meets, the first plane's units combine their column's slots, and the cube
/// meets again so the slots may be staged anew. Only the first plane's units are left with their
/// column's total; the others hold the identity.
#[cube]
pub fn across_planes<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    acc: C,
    column: usize,
    stages: bool,
    #[comptime] columns: usize,
    #[comptime] planes: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let operation = item.operation;
    // A partial is its carrier's lines, a slot each, the indices beside where it keeps any.
    let lines = planes * columns * operation.written_per_row();
    let index_lines = comptime!(match operation.carrier().carries_indices() {
        true => lines,
        false => 1,
    });
    let mut values = Shared::<[Vector<Acc, N>]>::new_slice(lines);
    let mut indices = Shared::<[Vector<u32, N>]>::new_slice(index_lines);
    if stages {
        stage_partial::<Acc, N, C>(
            &mut values,
            &mut indices,
            PLANE_POS as usize * columns + column,
            acc,
            item,
        );
    }

    sync_cube();

    let total =
        merged_by_first_plane::<Acc, N, C>(&values, &indices, column, columns, planes, item);

    sync_cube();
    total
}

/// `acc` staged as partial `partial` of `values` and `indices`, its slots' lines side by side.
#[cube]
fn stage_partial<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    values: &mut Shared<[Vector<Acc, N>]>,
    indices: &mut Shared<[Vector<u32, N>]>,
    partial: usize,
    acc: C,
    #[comptime] item: ReduceWorkItem,
) {
    let operation = item.operation;
    let slots = operation.written_per_row();
    let with_indices = operation.carrier().carries_indices();
    #[unroll]
    for slot in 0..slots {
        values[partial * slots + slot] = C::value_line(&acc, slot);
        if with_indices {
            indices[partial * slots + slot] = C::index_line(&acc, slot);
        }
    }
}

/// The partials of `column` the cube's planes staged in `values` and `indices`, `columns` a
/// plane, combined by the cube's first plane; every other unit is left with the identity.
#[cube]
fn merged_by_first_plane<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    values: &Shared<[Vector<Acc, N>]>,
    indices: &Shared<[Vector<u32, N>]>,
    column: usize,
    #[comptime] columns: usize,
    #[comptime] planes: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let mut total = C::identity(item.operation.monoid());
    if PLANE_POS == 0 {
        total = merged_partials::<Acc, N, C>(values, indices, column, columns, planes, item);
    }
    total
}

/// The partials of `column` the cube's planes staged in `values` and `indices`, `columns` a
/// plane, combined. A carrier of one slot combines its planes in a balanced pairwise binary tree;
/// a top-k's stays a loop, as each of its partials is itself `k` lines.
#[cube]
fn merged_partials<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    values: &Shared<[Vector<Acc, N>]>,
    indices: &Shared<[Vector<u32, N>]>,
    column: usize,
    #[comptime] columns: usize,
    #[comptime] planes: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let operation = item.operation;
    let monoid = operation.monoid();
    let one_slot = operation.written_per_row() == 1;
    if comptime!(one_slot && planes > 0) {
        merged_partials_tree::<Acc, N, C>(values, indices, column, columns, 0usize, planes, item)
    } else {
        let mut total = C::identity(monoid);
        for plane in 0..planes {
            let partial =
                staged_partial::<Acc, N, C>(values, indices, plane * columns + column, item);
            total = C::combine(total, partial, monoid);
        }
        total
    }
}

/// Balanced pairwise binary-tree reduction over staged planes `lo..hi` (`lo < hi`).
#[cube]
fn merged_partials_tree<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    values: &Shared<[Vector<Acc, N>]>,
    indices: &Shared<[Vector<u32, N>]>,
    column: usize,
    #[comptime] columns: usize,
    #[comptime] lo: usize,
    #[comptime] hi: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    if comptime!(hi - lo == 1) {
        staged_partial::<Acc, N, C>(values, indices, lo * columns + column, item)
    } else {
        let mid = comptime!(lo + (hi - lo) / 2);
        let left =
            merged_partials_tree::<Acc, N, C>(values, indices, column, columns, lo, mid, item);
        let right =
            merged_partials_tree::<Acc, N, C>(values, indices, column, columns, mid, hi, item);
        C::combine(left, right, item.operation.monoid())
    }
}

/// Partial `partial` of `values` and `indices` as [`stage_partial`] staged it.
#[cube]
fn staged_partial<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    values: &Shared<[Vector<Acc, N>]>,
    indices: &Shared<[Vector<u32, N>]>,
    partial: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let operation = item.operation;
    let slots = operation.written_per_row();
    let with_indices = operation.carrier().carries_indices();
    let mut staged = C::identity(operation.monoid());
    #[unroll]
    for slot in 0..slots {
        let index = match with_indices {
            true => indices[partial * slots + slot],
            false => Vector::new(0u32),
        };
        C::set_line(&mut staged, slot, values[partial * slots + slot], index);
    }
    staged
}

#[cfg(test)]
mod tests {
    use crate::reduce::testing::{
        CubeStridedMicrokernelLauncher, CubeStridedOverhangMicrokernelLauncher,
    };

    /// The cube's read into a carrier, rows 300 values long along the reduced dimension, four values a
    /// line.
    mod strided_along_300_long_four_wide {
        use super::*;
        every_operation!(CubeStridedMicrokernelLauncher::new(4), Along, 300, 4);
    }

    /// The same across the reduced dimension, each lane its own row.
    mod strided_across_300_long_four_wide {
        use super::*;
        every_operation!(CubeStridedMicrokernelLauncher::new(4), Across, 300, 4);
    }

    /// Rows 10 values long along the reduced dimension, a value a line, laid in three parts and
    /// read as one window: the window runs past the row's end.
    mod along_an_overhanging_window {
        use super::*;

        const MICROKERNEL: CubeStridedOverhangMicrokernelLauncher =
            CubeStridedOverhangMicrokernelLauncher::new(4, 3);

        every_operation!(MICROKERNEL, Along, 10, 1);

        /// Rows 2 values long, shorter than a top 3, the window a value past them: the slot no
        /// value fills keeps the identity's index.
        mod shorter_than_k {
            use super::*;
            reduce_tests!(MICROKERNEL, Along, 2, 1, Plain, [
                top_3: ReduceOperation::TopK { k: 3 },
                arg_top_3: ReduceOperation::ArgTopK { k: 3 },
            ]);
        }
    }

    /// Rows 10 values long across the reduced dimension, each lane its own row, laid in three
    /// parts and read as one window.
    mod across_an_overhanging_window {
        use super::*;

        const MICROKERNEL: CubeStridedOverhangMicrokernelLauncher =
            CubeStridedOverhangMicrokernelLauncher::new(4, 3);

        every_operation!(MICROKERNEL, Across, 10, 4);
    }
}
