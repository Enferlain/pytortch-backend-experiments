use crate::reduce::read::{
    RowsRead, UnitStridedReduceMicrokernel, unit_strided_reduce_microkernel,
};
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
    pub fn new(item: ReduceWorkItem, lanes: usize, planes: usize) -> Self {
        Self {
            item,
            lanes,
            planes,
        }
    }
}

#[cube]
impl CubeStridedReduceMicrokernel {
    /// The lines of `input` accumulated by the cube into `C`, the line at `l` read as line
    /// `first_line + l` of its row (`cube_strided_reduce_microkernel`).
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    pub fn reduce<In: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
        &self,
        input: &Tile,
        first_line: usize,
    ) -> RowsRead<C> {
        cube_strided_reduce_microkernel::<In, Acc, N, C>(
            input,
            first_line,
            comptime!(CubeStridedReduceMicrokernel {
                item: self.item,
                lanes: self.lanes,
                planes: self.planes
            }),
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
pub(crate) fn cube_strided_reduce_microkernel<
    In: Numeric,
    Acc: Numeric,
    N: Size,
    C: Accumulable<Acc, N>,
>(
    input: &Tile,
    first_line: usize,
    #[comptime] microkernel: CubeStridedReduceMicrokernel,
) -> RowsRead<C> {
    let monoid = microkernel.item.operation.monoid();
    let unit = PLANE_POS as usize * microkernel.lanes + UNIT_POS_PLANE as usize;
    let read = unit_strided_reduce_microkernel::<In, Acc, N, C>(
        input,
        unit,
        first_line,
        comptime!(UnitStridedReduceMicrokernel::new(
            microkernel.item,
            microkernel.lanes * microkernel.planes
        )),
    );

    let plane = C::across_row(read.carrier, UnitShare::Plane, monoid, read.row_lane_count);
    let one_column = comptime!(1usize);
    let planes_fit_warp = comptime!(
        microkernel.planes > 0 && microkernel.planes.next_power_of_two() <= microkernel.lanes
    );
    let scalar_plane_tree = comptime!(
        !microkernel.item.operation.carrier().carries_indices()
            && microkernel.item.operation.written_per_row() == 1
            && read.row_lane_count > 1
            && planes_fit_warp
    );
    let total = if comptime!(scalar_plane_tree) {
        across_planes_scalar::<Acc, N, C>(plane, microkernel.planes, microkernel.item)
    } else if comptime!(planes_fit_warp && microkernel.item.operation.written_per_row() == 1) {
        across_planes_shuffle::<Acc, N, C>(plane, microkernel.planes, microkernel.item)
    } else {
        across_planes::<Acc, N, C>(
            plane,
            0,
            UNIT_POS_PLANE == 0,
            one_column,
            microkernel.planes,
            microkernel.item,
        )
    };
    RowsRead::<C> {
        carrier: total,
        value_count: read.value_count,
        row_lane_count: read.row_lane_count,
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

/// Bytes of shared memory [`across_planes`] allocates for `partials` partials of `item`'s carrier, its
/// lines `width` lanes wide: the carriers, and one line in place of the indices of one that keeps none.
pub(crate) fn staged_bytes(item: ReduceWorkItem, partials: usize, width: usize) -> usize {
    let carrier = item.operation.carrier();
    let absent_indices = match carrier.carries_indices() {
        true => 0,
        false => width * size_of::<u32>(),
    };
    partials * carrier.bytes(width, item.accumulator.size()) + absent_indices
}

/// The partials of the cube's planes, each already met across its own lanes, met in shared
/// memory, one total for each of the `columns` lines of rows its units lie across: the unit of
/// each plane and column where `stages` is set stages its partial, `acc`, in that column's slot of
/// its plane, the cube meets, the first plane's units combine their column's slots, and the cube
/// meets again so the slots may be staged anew. Only the first plane's units are left with their
/// column's total; the others hold the identity.
#[cube]
pub(crate) fn across_planes<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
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
    use super::*;
    use crate::reduce::ReduceOperation;
    use crate::reduce::testing::CubeStridedMicrokernelLauncher;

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

    const PARTIAL_COUNT: usize = 4;
    const LINE_LANE_COUNT: usize = 4;

    /// A line of f32 values a partial, and a line in place of the indices.
    #[test]
    fn values_alone_stage_a_line_each_and_one_more() {
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        let line = LINE_LANE_COUNT * size_of::<f32>();
        assert_eq!(
            staged_bytes(item, PARTIAL_COUNT, LINE_LANE_COUNT),
            PARTIAL_COUNT * line + line
        );
    }

    #[test]
    fn indexed_values_stage_two_lines_each() {
        let item = ReduceWorkItem::along_f32(ReduceOperation::ArgMax);
        let line = LINE_LANE_COUNT * size_of::<f32>();
        assert_eq!(
            staged_bytes(item, PARTIAL_COUNT, LINE_LANE_COUNT),
            2 * PARTIAL_COUNT * line
        );
    }
}
