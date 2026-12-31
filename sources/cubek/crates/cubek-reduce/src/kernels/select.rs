//! Heuristic schedule selection when no autotune measurement is available ([`ReduceSelector`]).

use crate::kernels::{
    BATCH, ReduceBinder, ReduceCandidate, ReduceExecutor, ReduceKernel, ReduceRoutineProblem,
    ReduceTensors,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubek_compose::PreparedLaunch;
use cubek_compose::settings::ScopeSettings;
use cubek_microkernel::reduce::{ReduceCarrier, ReduceOperation};
use cubek_std::Hardware;

/// Picks and launches a composable reduce schedule by heuristic over the keyed problem and device.
pub struct ReduceSelector;

/// Outcome of inspecting one split-cube hypercube setting against the device's fill target.
enum SplitFit {
    /// Existing row boxes already fill the device, so splitting rows buys nothing.
    AlreadyFilled,
    /// Splitting yields a launch of `cubes` cubes that meets or exceeds the device fill target.
    FillsDevice,
    /// Splitting yields `cubes` cubes (`parts >= 2`), short of the fill target.
    Partial { cubes: usize },
    /// The row fits in one part, so a split schedule does not apply.
    SinglePart,
}

impl ReduceSelector {
    /// Reduces `tensors` by the first schedule in heuristic priority order on `hw` that accepts
    /// the call:
    ///
    /// 1. Unit schedule when units fill the device and each row is short enough that a unit keeps
    ///    up with a plane.
    /// 2. Plane shuffle schedule when planes fill the device and each row is short enough that a
    ///    single plane keeps up with a multi-plane cube.
    /// 3. Last-arrival hypercube when row boxes alone leave the device idle, reduced extent meets
    ///    `MIN_HYPERCUBE_EXTENT`, and splitting fills more of it.
    /// 4. Preferred cube staged schedule.
    /// 5. Unit schedule fallback.
    ///
    /// # Errors
    ///
    /// Any [`Decline::Broken`] from a schedule that ran or prepared (never masked by fallback),
    /// or the decline from the final unit fallback when the problem is unserved on `hw`.
    pub fn select(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        let problem = tensors.problem();
        let keyed = problem.keyed();
        let unit = filling_the_device(hw, &keyed, ReduceKernel::Unit)?
            .filter(|(_, prepared)| unit_keeps_up(hw, &keyed, prepared.width()))
            .map(|(candidate, _)| candidate.settings());
        let plane = filling_plane_shuffle(hw, &keyed)?
            .filter(|(_, prepared)| plane_keeps_up(hw, &keyed, prepared.width()))
            .map(|(candidate, _)| candidate.settings());
        let hypercube = if problem.reduced_extent() >= MIN_HYPERCUBE_EXTENT {
            hypercube_filling_the_device(hw, &keyed)?.map(|candidate| candidate.settings())
        } else {
            None
        };
        let cube = preferred_cube_staged(hw, problem)?.map(|(candidate, _)| candidate.settings());
        if try_selected(hw, tensors, unit)?
            || try_selected(hw, tensors, plane)?
            || try_selected(hw, tensors, hypercube)?
            || try_selected(hw, tensors, cube)?
        {
            return Ok(());
        }
        ReduceExecutor::execute_kernel(ReduceKernel::Unit, hw, tensors)
    }
}

/// The name of the [`ReduceCandidate`](crate::kernels::ReduceCandidate) that [`ReduceSelector::select`]
/// picks for `problem` on `hw` without measuring, matching its exact top-to-bottom rule order.
pub(crate) fn select_candidate_name(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Option<String> {
    let keyed = problem.keyed();
    if let Some((candidate, prepared)) = filling_the_device(hw, &keyed, ReduceKernel::Unit).ok()?
        && unit_keeps_up(hw, &keyed, prepared.width())
        && candidate.prepare(problem).is_ok()
    {
        return Some(candidate.name().to_owned());
    }
    if let Some((candidate, prepared)) = filling_plane_shuffle(hw, &keyed).ok()?
        && plane_keeps_up(hw, &keyed, prepared.width())
        && candidate.prepare(problem).is_ok()
    {
        return Some(candidate.name().to_owned());
    }
    if problem.reduced_extent() >= MIN_HYPERCUBE_EXTENT
        && let Some(candidate) = hypercube_filling_the_device(hw, &keyed).ok()?
        && candidate.prepare(problem).is_ok()
    {
        return Some(candidate.name().to_owned());
    }
    if let Some((candidate, _)) = preferred_cube_staged(hw, problem).ok()? {
        return Some(candidate.name().to_owned());
    }
    first_served(hw, problem, ReduceKernel::Unit)
        .ok()?
        .map(|(candidate, _)| candidate.name().to_owned())
}

/// Minimum reduced extent before splitting a row across cubes with last-arrival
/// synchronization pays off over a single 16-plane cube-staged reduction
/// (accounting for workspace arrival-counter zeroing and cross-cube merge).
const MIN_HYPERCUBE_EXTENT: usize = 32_768;

/// Whether a unit reading a row alone, `lane_count` values a line, keeps up with a plane reading it
/// together. Along the reduced dim a unit walks line after line so it keeps up only while the row
/// holds no more lines than a plane has lanes. Across the reduced dim neighbouring units coalesce
/// across rows, but a single unit still walks the reduced extent sequentially, so it only keeps up
/// while the reduced extent fits within a plane's lane width (avoiding long serial chains that
/// hurt both occupancy and float32 accuracy).
fn unit_keeps_up(hw: &Hardware, problem: &ReduceRoutineProblem, lane_count: usize) -> bool {
    let steps = if problem.lines_along() == BATCH {
        problem.reduced_extent()
    } else {
        problem.reduced_extent().div_ceil(lane_count)
    };
    hw.plane_dim()
        .ok()
        .is_none_or(|lanes| steps <= lanes as usize)
}

/// Whether one plane reducing a row keeps up with a multi-plane cube.
///
/// Along the reduced dim:
/// - `f64` accumulators keep 53-bit precision without needing wide multi-plane trees, and on
///   reduced-rate FP64 hardware multi-plane cubes amplify warp-shuffle and cross-plane FP64 ALU
///   traffic, so one plane keeps up for any contiguous row whenever planes fill the device.
/// - Other accumulators (`f32`, integers) keep up for short rows (at most 4 lines per lane);
///   longer rows benefit from a multi-plane cube's wider reduction tree and `f32` summation accuracy.
///
/// Across the reduced dim, a plane splits its lanes across `lines_across` columns, so only short
/// reduced extents keep each lane's serial chain small.
fn plane_keeps_up(hw: &Hardware, problem: &ReduceRoutineProblem, lane_count: usize) -> bool {
    let Ok(lanes) = hw.plane_dim() else {
        return true;
    };
    let lanes = lanes as usize;
    if problem.lines_along() == BATCH {
        problem.reduced_extent() <= lanes * 2
    } else if problem.elements.accumulator == ElemType::Float(FloatKind::F64) {
        true
    } else {
        problem.reduced_extent().div_ceil(lane_count) <= lanes * 4
    }
}

/// [`filling_the_device`] for [`ReduceKernel::PlaneShuffle`], preferring `plane_count == 1`
/// (one independent warp per cube) for contiguous `f64` reductions so 1/64-rate FP64 warps avoid
/// multi-warp straggler coupling and fill more cubes at medium row counts.
fn filling_plane_shuffle(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<(ReduceCandidate, PreparedLaunch)>, Decline> {
    if problem.lines_along() != BATCH
        && problem.elements.accumulator == ElemType::Float(FloatKind::F64)
    {
        for candidate in ReduceCandidate::list_for(hw, ReduceKernel::PlaneShuffle)
            .into_iter()
            .filter(|c| {
                matches!(
                    c.settings(),
                    ScopeSettings::Plane(p) if p.planes_per_cube_count == 1
                )
            })
        {
            match candidate.prepare(problem) {
                Ok(prepared) => {
                    if hw.halvings_short_of_filling(&prepared.grid().launch) == 0 {
                        return Ok(Some((candidate, prepared)));
                    }
                }
                Err(broken @ Decline::Broken { .. }) => return Err(broken),
                Err(_) => {}
            }
        }
    }
    filling_the_device(hw, problem, ReduceKernel::PlaneShuffle)
}

/// Preferred [`ReduceKernel::CubeStaged`] candidate for `problem` on `hw`:
/// - Contiguous rows size planes by vectorized line count (`lines = ceil(extent / lane_count)`)
///   rather than raw elements so 4-wide/8-wide vectorized rows do not launch 16-plane cubes with
///   only 1–2 lines per unit:
///   - `lines >= 64 * lanes` (`>= 2048` lines on 32-lane GPUs) prefer 16 planes (capped at 8 for
///     `f64` accumulators to limit FP64 cross-plane merge cost).
///   - `lines >= 16 * lanes` (`>= 512` lines) prefer 8 planes.
///   - Shorter contiguous rows prefer 4 planes.
/// - Strided column reductions (`lines_along == BATCH`) prefer 16 planes when `extent >= 256` and
///   each lane loads fewer than 16 bytes (`lane_count * input.size() < 16`, e.g. `f32`/`bf16`/`i32`
///   `ArgMax`/`ArgMin` capped to `lane_count == 2` by `i64` index output, where 8 warps/cube cannot
///   saturate DRAM), 8 planes for `extent >= 64`, else 4 planes.
///
/// Falls back to [`first_served`] if the preferred plane count is declined on `hw`.
fn preferred_cube_staged(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<(ReduceCandidate, PreparedLaunch)>, Decline> {
    let Some(fallback) = first_served(hw, problem, ReduceKernel::CubeStaged)? else {
        return Ok(None);
    };
    let extent = problem.reduced_extent();
    let lane_count = fallback.1.width();
    let target_planes: u32 = if problem.lines_along() != BATCH {
        let lanes = hw.plane_dim().unwrap_or(32) as usize;
        let lines = extent.div_ceil(lane_count.max(1));
        if lines >= lanes * 64 {
            if problem.elements.accumulator == ElemType::Float(FloatKind::F64) {
                8
            } else {
                16
            }
        } else if lines >= lanes * 16 {
            8
        } else {
            4
        }
    } else if extent >= 256 && lane_count * problem.elements.input.size() < 16 {
        16
    } else if extent >= 64 {
        8
    } else {
        4
    };
    if matches!(
        fallback.0.settings(),
        ScopeSettings::Cube(c) if c.planes_per_cube_count == target_planes
    ) {
        return Ok(Some(fallback));
    }
    for candidate in ReduceCandidate::list_for(hw, ReduceKernel::CubeStaged)
        .into_iter()
        .filter(|c| {
            matches!(
                c.settings(),
                ScopeSettings::Cube(cube) if cube.planes_per_cube_count == target_planes
            )
        })
    {
        match candidate.prepare(problem) {
            Ok(prepared) => return Ok(Some((candidate, prepared))),
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => {}
        }
    }
    Ok(Some(fallback))
}

/// Evaluates whether splitting `problem` with `prepared` on `hw` fills the device.
fn classify_split_fit(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    prepared: &PreparedLaunch,
) -> Option<SplitFit> {
    let units = prepared.grid().launch.units_per_cube();
    let fill = hw.cubes_to_fill(units)? as usize;
    let boxes = problem.row_box_count_at_lane_count(prepared.width());
    let parts = problem
        .reduced_extent()
        .div_ceil(ReduceBinder::part_len(prepared));
    if boxes >= fill {
        return Some(SplitFit::AlreadyFilled);
    }
    if parts < 2 {
        return Some(SplitFit::SinglePart);
    }
    let cubes = boxes * parts;
    match cubes >= fill {
        true => Some(SplitFit::FillsDevice),
        false => Some(SplitFit::Partial { cubes }),
    }
}

/// Picks the first last-arrival hypercube candidate whose cubes fill `hw`, or the one yielding the
/// most cubes when none fills `hw`. Top-k considers only the longest parts to bound the serial
/// merge cost on the last cube.
///
/// # Errors
///
/// Propagates any [`Decline::Broken`] from preparation.
fn hypercube_filling_the_device(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<ReduceCandidate>, Decline> {
    if problem.reduced_extent() < MIN_HYPERCUBE_EXTENT {
        return Ok(None);
    }
    let mut most_cubes = None;
    let most_lines_only = matches!(
        problem.operation.carrier(),
        ReduceCarrier::TopK { .. } | ReduceCarrier::TopValues { .. }
    );
    // Floating-point additive/multiplicative accumulations in f32/f16/bf16 exceed Triton's
    // numerical error band when each lane walks a 32-line serial chain (e.g. 256x32768 on
    // 188-SM Blackwell selecting `planes=4 unit_lines=32`, mean error ratio 1.113x vs 0.953x
    // at `unit_lines=8`). Cap serial chains to `<= 8` lines for these accumulators.
    let cap_fp_serial_chain = matches!(
        problem.elements.accumulator,
        ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
    ) && matches!(
        problem.operation,
        ReduceOperation::Sum | ReduceOperation::Mean | ReduceOperation::Prod
    );
    let candidates = ReduceCandidate::list_for(hw, ReduceKernel::HypercubeLastArrival)
        .into_iter()
        .filter(|candidate| match candidate.settings() {
            ScopeSettings::Hypercube(hc) => {
                (!most_lines_only
                    || hc.unit_line_count == ReduceCandidate::HYPERCUBE_UNIT_LINE_COUNTS[0])
                    && (!cap_fp_serial_chain || hc.unit_line_count <= 8)
            }
            _ => false,
        });
    for candidate in candidates {
        let prepared = match candidate.prepare(problem) {
            Ok(prepared) => prepared,
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => continue,
        };
        match classify_split_fit(hw, problem, &prepared) {
            None | Some(SplitFit::AlreadyFilled) => return Ok(None),
            Some(SplitFit::FillsDevice) => return Ok(Some(candidate)),
            Some(SplitFit::Partial { cubes })
                if most_cubes.as_ref().is_none_or(|(most, _)| cubes > *most) =>
            {
                most_cubes = Some((cubes, candidate));
            }
            Some(SplitFit::Partial { .. } | SplitFit::SinglePart) => {}
        }
    }
    Ok(most_cubes.map(|(_, candidate)| candidate))
}

/// First candidate of `kernel` that prepares `problem` on `hw`, propagating [`Decline::Broken`].
fn first_served(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    kernel: ReduceKernel,
) -> Result<Option<(ReduceCandidate, PreparedLaunch)>, Decline> {
    for candidate in ReduceCandidate::list_for(hw, kernel) {
        match candidate.prepare(problem) {
            Ok(prepared) => return Ok(Some((candidate, prepared))),
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => {}
        }
    }
    Ok(None)
}

/// [`first_served`]'s entry when its launch grid fills `hw`.
fn filling_the_device(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    kernel: ReduceKernel,
) -> Result<Option<(ReduceCandidate, PreparedLaunch)>, Decline> {
    Ok(first_served(hw, problem, kernel)?
        .filter(|(_, prepared)| hw.halvings_short_of_filling(&prepared.grid().launch) == 0))
}

/// Attempts to prepare and launch `settings` on `tensors` when present. Returns `Ok(false)` when
/// absent or on non-broken declines so the caller may fall back, and `Err(broken)` on
/// [`Decline::Broken`].
fn try_selected(
    hw: &Hardware,
    tensors: &ReduceTensors,
    settings: Option<ScopeSettings>,
) -> Result<bool, Decline> {
    let Some(settings) = settings else {
        return Ok(false);
    };
    let launch = PreparedLaunch::prepare_composable_with_workspace(
        hw,
        tensors.problem(),
        &settings,
        tensors.problem().workspace_policy(),
    )
    .and_then(|prepared| ReduceExecutor::execute_prepared(tensors, &prepared));
    match launch {
        Ok(()) => Ok(true),
        Err(broken @ Decline::Broken { .. }) => Err(broken),
        Err(_) => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ReduceWorkspaceCapacity;
    use crate::kernels::testing::{
        ReduceScopeChecker, given_too_little_scratch, sum_of_one_long_row,
    };
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use cubek_test_utils::ScopeChecker;
    use std::sync::Arc;

    /// Across the reduced axis a unit keeps up when the reduced extent fits in a plane's lanes.
    #[test]
    fn a_unit_keeps_up_across_a_short_reduced_axis() {
        let problem = ReduceRoutineProblem::dense(&[16, 100_000], 0, ReduceOperation::Sum);
        assert!(unit_keeps_up(&devices::m2_pro(), &problem, 1));
    }

    /// Across the reduced axis a unit falls behind on a long reduced extent.
    #[test]
    fn a_unit_falls_behind_across_a_long_reduced_axis() {
        let problem = ReduceRoutineProblem::dense(&[256, 40_960], 0, ReduceOperation::Sum);
        assert!(!unit_keeps_up(&devices::m2_pro(), &problem, 1));
    }

    /// Values a line holds.
    const LANE_COUNT: usize = 4;

    #[test]
    fn a_unit_keeps_up_along_a_row_no_longer_than_a_plane() {
        let hw = devices::m2_pro();
        let lanes = hw.plane_dim().expect("an M2 Pro commits to a plane width") as usize;
        let short = ReduceRoutineProblem::dense(&[8, lanes * LANE_COUNT], 1, ReduceOperation::Sum);
        assert!(unit_keeps_up(&hw, &short, LANE_COUNT));
    }

    #[test]
    fn a_unit_falls_behind_along_a_row_longer_than_a_plane() {
        let hw = devices::m2_pro();
        let lanes = hw.plane_dim().expect("an M2 Pro commits to a plane width") as usize;
        let long =
            ReduceRoutineProblem::dense(&[8, lanes * LANE_COUNT + 1], 1, ReduceOperation::Sum);
        assert!(!unit_keeps_up(&hw, &long, LANE_COUNT));
    }

    #[test]
    fn a_unit_keeps_up_where_no_plane_routine_runs() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let long = ReduceRoutineProblem::dense(&[8, 100_000], 1, ReduceOperation::Sum);
        assert!(unit_keeps_up(&hw, &long, 1));
    }

    fn sum_given_scratch(shape: &[usize]) -> ReduceRoutineProblem {
        ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity::UNBOUNDED),
            ..ReduceRoutineProblem::dense(shape, shape.len() - 1, ReduceOperation::Sum)
        }
    }

    const SPLIT_VALUE_COUNT: usize = 400_000;

    fn hypercube_unit_line_count(candidate: &ReduceCandidate) -> usize {
        match candidate.settings() {
            ScopeSettings::Hypercube(hc) => hc.unit_line_count,
            other => panic!("expected hypercube settings, got {other:?}"),
        }
    }

    fn cube_plane_count(candidate: &ReduceCandidate) -> u32 {
        match candidate.settings() {
            ScopeSettings::Cube(cube) => cube.planes_per_cube_count,
            other => panic!("expected cube settings, got {other:?}"),
        }
    }

    #[test]
    fn the_hypercube_takes_its_first_parts_that_fill_the_device() {
        let hw = devices::m2_pro();
        let problem = sum_given_scratch(&[1, SPLIT_VALUE_COUNT]);
        let candidate = hypercube_filling_the_device(&hw, &problem)
            .expect("no broken decline")
            .expect("the row splits");
        assert_eq!(
            hypercube_unit_line_count(&candidate),
            ReduceCandidate::HYPERCUBE_UNIT_LINE_COUNTS[1]
        );
    }

    #[test]
    fn the_hypercube_takes_its_most_cubes_where_none_fills_the_device() {
        let [_, _, shortest] = ReduceCandidate::HYPERCUBE_UNIT_LINE_COUNTS;
        let problem = sum_given_scratch(&[1, 32_768]);
        let candidate = hypercube_filling_the_device(&devices::m2_pro(), &problem)
            .expect("no broken decline")
            .expect("the row splits");
        assert_eq!(hypercube_unit_line_count(&candidate), shortest);
    }

    #[test]
    fn high_sm_float32_sum_caps_hypercube_serial_chain() {
        // Scoped virtual-hardware matrix across L4 (58), RTX 3080 (68), H100 (132),
        // B200 (160), and RTX PRO 6000 Blackwell (188) SMs: floating-point Sum/Mean/Prod
        // must never select `unit_lines > 8` when splitting a row via hypercube-last-arrival.
        for sm_count in [58u32, 68, 132, 160, 188] {
            let mut hw = devices::m2_pro();
            Arc::make_mut(&mut hw.properties)
                .hardware
                .num_streaming_multiprocessors = Some(sm_count);
            for (shape, op) in [
                ([256usize, 32_768], ReduceOperation::Sum),
                ([128, 32_768], ReduceOperation::Mean),
                ([64, 65_536], ReduceOperation::Prod),
            ] {
                let mut problem = sum_given_scratch(&shape);
                problem.operation = op;
                if let Some(candidate) =
                    hypercube_filling_the_device(&hw, &problem).expect("no broken decline")
                {
                    assert!(
                        hypercube_unit_line_count(&candidate) <= 8,
                        "expected unit_lines <= 8 for f32 {op:?} {shape:?} on {sm_count}-SM GPU, got {}",
                        hypercube_unit_line_count(&candidate)
                    );
                }
            }
        }
    }

    #[test]
    fn a_top_k_takes_the_hypercubes_longest_parts() {
        let problem = ReduceRoutineProblem {
            operation: ReduceOperation::TopK { k: 2 },
            ..sum_given_scratch(&[1, SPLIT_VALUE_COUNT])
        };
        let candidate = hypercube_filling_the_device(&devices::m2_pro(), &problem)
            .expect("no broken decline")
            .expect("the row splits");
        assert_eq!(
            hypercube_unit_line_count(&candidate),
            ReduceCandidate::HYPERCUBE_UNIT_LINE_COUNTS[0]
        );
    }

    #[test]
    fn rows_that_fill_the_device_are_not_split() {
        let problem = sum_given_scratch(&[10_000, SPLIT_VALUE_COUNT]);
        assert!(
            hypercube_filling_the_device(&devices::m2_pro(), &problem)
                .expect("not broken")
                .is_none()
        );
    }

    #[test]
    fn a_row_of_one_part_is_not_split() {
        let problem = sum_given_scratch(&[1, 16]);
        assert!(
            hypercube_filling_the_device(&devices::m2_pro(), &problem)
                .expect("not broken")
                .is_none()
        );
    }

    #[test]
    fn no_row_is_split_on_a_device_of_unstated_width() {
        let mut hw = devices::m2_pro();
        Arc::make_mut(&mut hw.properties)
            .hardware
            .num_streaming_multiprocessors = None;
        let problem = sum_given_scratch(&[1, SPLIT_VALUE_COUNT]);
        assert!(
            hypercube_filling_the_device(&hw, &problem)
                .expect("not broken")
                .is_none()
        );
    }

    #[test]
    fn the_first_setting_that_prepares_is_served() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        let served = first_served(&hw, &problem, ReduceKernel::Unit).expect("not broken");
        assert_eq!(
            served.map(|(candidate, _)| candidate.settings()),
            Some(ReduceCandidate::settings_for(&hw, ReduceKernel::Unit)[0])
        );
    }

    #[test]
    fn a_routine_that_declines_every_setting_serves_none() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        assert!(
            first_served(&hw, &problem, ReduceKernel::CubeStaged)
                .expect("not broken")
                .is_none()
        );
    }

    #[test]
    fn a_unit_a_row_fills_the_device_with_many_rows() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[100_000, 8], 1, ReduceOperation::Sum);
        let filling = filling_the_device(&hw, &problem, ReduceKernel::Unit).expect("not broken");
        assert_eq!(
            filling.map(|(candidate, _)| candidate.settings()),
            Some(ReduceCandidate::settings_for(&hw, ReduceKernel::Unit)[0])
        );
    }

    #[test]
    fn a_unit_a_row_leaves_the_device_idle_with_few_rows() {
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        let filling = filling_the_device(&devices::m2_pro(), &problem, ReduceKernel::Unit)
            .expect("not broken");
        assert!(filling.is_none());
    }

    #[test]
    fn a_call_given_too_little_scratch_runs_another_routine() {
        ReduceScopeChecker::buffers(|hw, tensors| {
            ReduceSelector::select(hw, &given_too_little_scratch(tensors))
        })
        .check([sum_of_one_long_row()]);
    }

    #[test]
    fn strided_sub16b_column_argmax_prefers_16_planes() {
        let hw = devices::m2_pro();
        let mut f32_argmax = ReduceRoutineProblem::dense(&[1024, 2048], 0, ReduceOperation::ArgMax);
        f32_argmax.elements.out = ElemType::Int(cubecl::ir::IntKind::I64);
        let picked = preferred_cube_staged(&hw, &f32_argmax).unwrap().unwrap();
        assert_eq!(cube_plane_count(&picked.0), 16);

        let mut i64_argmax = ReduceRoutineProblem::dense(&[1024, 2048], 0, ReduceOperation::ArgMax);
        i64_argmax.elements.input = ElemType::Int(cubecl::ir::IntKind::I64);
        i64_argmax.elements.accumulator = ElemType::Int(cubecl::ir::IntKind::I64);
        i64_argmax.elements.out = ElemType::Int(cubecl::ir::IntKind::I64);
        let picked_i64 = preferred_cube_staged(&hw, &i64_argmax).unwrap().unwrap();
        assert_eq!(cube_plane_count(&picked_i64.0), 8);

        let mut short_argmax = ReduceRoutineProblem::dense(&[64, 2048], 0, ReduceOperation::ArgMax);
        short_argmax.elements.out = ElemType::Int(cubecl::ir::IntKind::I64);
        let picked_short = preferred_cube_staged(&hw, &short_argmax).unwrap().unwrap();
        assert_eq!(cube_plane_count(&picked_short.0), 8);
    }

    mod launched {
        use super::*;
        strategy_reduces_each_problem!(ReduceSelector::select);
    }
}
