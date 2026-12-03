//! CubeCL kernel entry points for the composed-reduction routine families.

use cubecl::ir::ElemType;
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::compose::{
    ComposeHeldShape, ComposeOuterStage, ComposeStage0, ComposeStage1, GroupReduce,
    cube_compose_held_microkernel, cube_compose_streaming_microkernel,
    cube_groups_compose_held_microkernel, cube_groups_compose_streaming_microkernel,
    plane_compose_held_microkernel, plane_compose_streaming_microkernel,
    unit_compose_held_microkernel, unit_compose_streaming_microkernel,
};
use cubek_microkernel::reduce::ReduceOperation;

/// 1 unit per row, `HeldRow`.
#[cube(launch_unchecked)]
pub(crate) fn unit_compose_held_kernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1<Held = S0::Held>,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] units_per_cube: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
    #[define(Acc)] _acc: ElemType,
) {
    let row = CUBE_POS * units_per_cube + UNIT_POS_X as usize;
    if row < rows {
        unit_compose_held_microkernel::<Acc, N, S0, O, S1>(
            stage0,
            outer,
            stage1,
            row,
            lines_per_row,
            reduced_extent,
            shape,
            operation,
            outer_live_words,
        );
    }
}

/// 1 unit per row, `Streaming`.
#[cube(launch_unchecked)]
pub(crate) fn unit_compose_streaming_kernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] units_per_cube: usize,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
    #[define(Acc)] _acc: ElemType,
) {
    let row = CUBE_POS * units_per_cube + UNIT_POS_X as usize;
    if row < rows {
        unit_compose_streaming_microkernel::<Acc, N, S0, O, S1>(
            stage0,
            outer,
            stage1,
            row,
            lines_per_row,
            reduced_extent,
            operation,
            outer_live_words,
        );
    }
}

/// 1 plane per row, `HeldRow`.
#[cube(launch_unchecked)]
pub(crate) fn plane_compose_held_kernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1<Held = S0::Held>,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] planes_per_cube: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
    #[define(Acc)] _acc: ElemType,
) {
    let row = CUBE_POS * planes_per_cube + PLANE_POS as usize;
    plane_compose_held_microkernel::<Acc, N, S0, O, S1>(
        stage0,
        outer,
        stage1,
        row,
        rows,
        lines_per_row,
        reduced_extent,
        shape,
        operation,
        outer_live_words,
    );
}

/// 1 plane per row, `Streaming`.
#[cube(launch_unchecked)]
pub(crate) fn plane_compose_streaming_kernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] lanes: usize,
    #[comptime] planes_per_cube: usize,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
    #[define(Acc)] _acc: ElemType,
) {
    let row = CUBE_POS * planes_per_cube + PLANE_POS as usize;
    plane_compose_streaming_microkernel::<Acc, N, S0, O, S1>(
        stage0,
        outer,
        stage1,
        row,
        rows,
        lines_per_row,
        reduced_extent,
        lanes,
        operation,
        outer_live_words,
    );
}

/// Power-of-two sub-plane groups (or portable `Halving` groups) per cube, `HeldRow`.
#[cube(launch_unchecked)]
pub(crate) fn cube_groups_compose_held_kernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1<Held = S0::Held>,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] groups: usize,
    #[comptime] group_reduce: GroupReduce,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
    #[define(Acc)] _acc: ElemType,
) {
    let row = CUBE_POS * groups + UNIT_POS_Y as usize;
    cube_groups_compose_held_microkernel::<Acc, N, S0, O, S1>(
        stage0,
        outer,
        stage1,
        row,
        rows,
        lines_per_row,
        reduced_extent,
        shape,
        groups,
        group_reduce,
        operation,
        outer_live_words,
    );
}

/// Power-of-two sub-plane groups (or portable `Halving` groups) per cube, `Streaming`.
#[cube(launch_unchecked)]
pub(crate) fn cube_groups_compose_streaming_kernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] units: usize,
    #[comptime] groups: usize,
    #[comptime] group_reduce: GroupReduce,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
    #[define(Acc)] _acc: ElemType,
) {
    let row = CUBE_POS * groups + UNIT_POS_Y as usize;
    cube_groups_compose_streaming_microkernel::<Acc, N, S0, O, S1>(
        stage0,
        outer,
        stage1,
        row,
        rows,
        lines_per_row,
        reduced_extent,
        units,
        groups,
        group_reduce,
        operation,
        outer_live_words,
    );
}

/// 1 multi-plane cube per row, `HeldRow`.
#[cube(launch_unchecked)]
pub(crate) fn cube_compose_held_kernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1<Held = S0::Held>,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
    #[comptime] shape: ComposeHeldShape,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
    #[define(Acc)] _acc: ElemType,
) {
    let row = CUBE_POS;
    if row < rows {
        cube_compose_held_microkernel::<Acc, N, S0, O, S1>(
            stage0,
            outer,
            stage1,
            row,
            lines_per_row,
            reduced_extent,
            lanes,
            planes,
            shape,
            operation,
            outer_live_words,
        );
    }
}

/// 1 multi-plane cube per row, `Streaming`.
#[cube(launch_unchecked)]
pub(crate) fn cube_compose_streaming_kernel<
    Acc: Numeric,
    N: Size,
    S0: ComposeStage0,
    O: ComposeOuterStage,
    S1: ComposeStage1,
>(
    stage0: &S0::Arg,
    outer: &mut O::Arg,
    stage1: &mut S1::Arg,
    rows: usize,
    lines_per_row: usize,
    reduced_extent: usize,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
    #[comptime] operation: ReduceOperation,
    #[comptime] outer_live_words: usize,
    #[define(Acc)] _acc: ElemType,
) {
    let row = CUBE_POS;
    if row < rows {
        cube_compose_streaming_microkernel::<Acc, N, S0, O, S1>(
            stage0,
            outer,
            stage1,
            row,
            lines_per_row,
            reduced_extent,
            lanes,
            planes,
            operation,
            outer_live_words,
        );
    }
}
