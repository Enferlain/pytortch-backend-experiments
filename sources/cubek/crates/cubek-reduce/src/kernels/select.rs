//! Heuristic routine selection when no autotune measurement is available ([`ReduceSelector`]).

use crate::kernels::{
    BATCH, CubeStagedReduceRoutine, HypercubeLastArrivalReduceRoutine,
    HypercubeLastArrivalReduceSettings, PlaneShuffleReduceRoutine, ReduceBlueprint, ReduceExecutor,
    ReduceKernel, ReduceRoutine, ReduceRoutineProblem, ReduceSplitExtents, ReduceTensors,
    UnitDirectReduceRoutine,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubek_microkernel::reduce::ReduceCarrier;
use cubek_std::Hardware;
use cubek_std::routine::{Grid, Routine};

/// Picks and launches a reduce routine by heuristic over the keyed problem and device.
pub struct ReduceSelector;

/// Outcome of inspecting one split-cube hypercube setting against the device's fill target.
enum SplitFit {
    /// Existing row boxes already fill the device, so splitting rows buys nothing.
    AlreadyFilled,
    /// Splitting yields a launch of `cubes` cubes that meets or exceeds the device fill target.
    FillsDevice,
    /// Splitting yields `cubes` cubes (`parts >= 2`), short of the fill target.
    Partial { cubes: usize },
    /// The row fits in one part, so a split routine does not apply.
    SinglePart,
}

impl ReduceSelector {
    /// Reduces `tensors` by the first routine in heuristic priority order on `hw` that accepts
    /// the call:
    ///
    /// 1. Unit routine when units fill the device and each row is short enough that a unit keeps
    ///    up with a plane.
    /// 2. Plane shuffle routine when planes fill the device and each row is short enough that a
    ///    single plane keeps up with a multi-plane cube.
    /// 3. Last-arrival hypercube when row boxes alone leave the device idle, reduced extent meets
    ///    `MIN_HYPERCUBE_EXTENT`, and splitting fills more of it.
    /// 4. Preferred cube staged routine.
    /// 5. Unit routine fallback.
    ///
    /// # Errors
    ///
    /// Any [`Decline::Broken`] from a routine that ran or prepared (never masked by fallback),
    /// or the decline from the final unit fallback when the problem is unserved on `hw`.
    pub fn select(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        let problem = tensors.problem();
        let keyed = problem.keyed();
        if let Some(served) = filling_the_device::<UnitDirectReduceRoutine>(hw, &keyed)?
            && unit_keeps_up(hw, &keyed, served.blueprint.lane_count)
            && try_launch::<UnitDirectReduceRoutine>(hw, tensors, &served.settings)?
        {
            return Ok(());
        }
        if let Some(served) = filling_plane_shuffle(hw, &keyed)?
            && plane_keeps_up(hw, &keyed, served.blueprint.lane_count)
            && try_launch::<PlaneShuffleReduceRoutine>(hw, tensors, &served.settings)?
        {
            return Ok(());
        }
        if problem.reduced_extent() >= MIN_HYPERCUBE_EXTENT
            && let Some(settings) = hypercube_filling_the_device(hw, &keyed)?
            && try_launch::<HypercubeLastArrivalReduceRoutine>(hw, tensors, &settings)?
        {
            return Ok(());
        }
        if let Some(served) = preferred_cube_staged(hw, problem)?
            && try_launch::<CubeStagedReduceRoutine>(hw, tensors, &served.settings)?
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
    if let Some(served) = filling_the_device::<UnitDirectReduceRoutine>(hw, &keyed).ok()?
        && unit_keeps_up(hw, &keyed, served.blueprint.lane_count)
        && UnitDirectReduceRoutine::prepare(hw, problem, &served.settings).is_ok()
    {
        return Some(format!(
            "{} {}",
            UnitDirectReduceRoutine::NAME,
            served.settings
        ));
    }
    if let Some(served) = filling_plane_shuffle(hw, &keyed).ok()?
        && plane_keeps_up(hw, &keyed, served.blueprint.lane_count)
        && PlaneShuffleReduceRoutine::prepare(hw, problem, &served.settings).is_ok()
    {
        return Some(format!(
            "{} {}",
            PlaneShuffleReduceRoutine::NAME,
            served.settings
        ));
    }
    if problem.reduced_extent() >= MIN_HYPERCUBE_EXTENT
        && let Some(settings) = hypercube_filling_the_device(hw, &keyed).ok()?
        && HypercubeLastArrivalReduceRoutine::prepare(hw, problem, &settings).is_ok()
    {
        return Some(format!(
            "{} {settings}",
            HypercubeLastArrivalReduceRoutine::NAME
        ));
    }
    if let Some(served) = preferred_cube_staged(hw, problem).ok()? {
        return Some(format!(
            "{} {}",
            CubeStagedReduceRoutine::NAME,
            served.settings
        ));
    }
    first_served::<UnitDirectReduceRoutine>(hw, problem)
        .ok()?
        .map(|served| format!("{} {}", UnitDirectReduceRoutine::NAME, served.settings))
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

/// [`filling_the_device`] for [`PlaneShuffleReduceRoutine`], preferring `plane_count == 1`
/// (one independent warp per cube) for contiguous `f64` reductions so 1/64-rate FP64 warps avoid
/// multi-warp straggler coupling and fill more cubes at medium row counts.
fn filling_plane_shuffle(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<ServedSetting<PlaneShuffleReduceRoutine>>, Decline> {
    if problem.lines_along() != BATCH
        && problem.elements.accumulator == ElemType::Float(FloatKind::F64)
    {
        for settings in PlaneShuffleReduceRoutine::settings(hw)
            .into_iter()
            .filter(|s| s.plane_count == 1)
        {
            match PlaneShuffleReduceRoutine::prepare(hw, problem, &settings) {
                Ok((blueprint, grid)) => {
                    if hw.halvings_short_of_filling(&grid.launch) == 0 {
                        return Ok(Some(ServedSetting {
                            settings,
                            blueprint,
                            grid,
                        }));
                    }
                }
                Err(broken @ Decline::Broken { .. }) => return Err(broken),
                Err(_) => {}
            }
        }
    }
    filling_the_device::<PlaneShuffleReduceRoutine>(hw, problem)
}

/// Preferred [`CubeStagedReduceRoutine`] setting for `problem` on `hw`:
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
) -> Result<Option<ServedSetting<CubeStagedReduceRoutine>>, Decline> {
    let Some(fallback) = first_served::<CubeStagedReduceRoutine>(hw, problem)? else {
        return Ok(None);
    };
    let extent = problem.reduced_extent();
    let target_planes = if problem.lines_along() != BATCH {
        let lanes = hw.plane_dim().unwrap_or(32) as usize;
        let lines = extent.div_ceil(fallback.blueprint.lane_count.max(1));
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
    } else if extent >= 256 && fallback.blueprint.lane_count * problem.elements.input.size() < 16 {
        16
    } else if extent >= 64 {
        8
    } else {
        4
    };
    if fallback.settings.microkernel.plane_count == target_planes {
        return Ok(Some(fallback));
    }
    for settings in CubeStagedReduceRoutine::settings(hw)
        .into_iter()
        .filter(|s| s.microkernel.plane_count == target_planes)
    {
        match CubeStagedReduceRoutine::prepare(hw, problem, &settings) {
            Ok((blueprint, grid)) => {
                return Ok(Some(ServedSetting {
                    settings,
                    blueprint,
                    grid,
                }));
            }
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => {}
        }
    }
    Ok(Some(fallback))
}

/// Evaluates whether splitting `problem` with `blueprint` on `hw` fills the device.
fn classify_split_fit(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    blueprint: &ReduceBlueprint<<HypercubeLastArrivalReduceRoutine as Routine>::Microkernel>,
) -> Option<SplitFit> {
    let units = blueprint.microkernel.part().units() as u32;
    let fill = hw.cubes_to_fill(units)? as usize;
    let boxes = problem.row_box_count_at_lane_count(blueprint.lane_count);
    let parts = ReduceSplitExtents::new(problem, &blueprint.partitioning).part_count as usize;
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

/// Picks the first last-arrival hypercube setting whose cubes fill `hw`, or the one yielding the
/// most cubes when none fills `hw`. Top-k considers only the longest parts to bound the serial
/// merge cost on the last cube.
///
/// # Errors
///
/// Propagates any [`Decline::Broken`] from `prepare`.
fn hypercube_filling_the_device(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<HypercubeLastArrivalReduceSettings>, Decline> {
    if problem.reduced_extent() < MIN_HYPERCUBE_EXTENT {
        return Ok(None);
    }
    let mut most_cubes = None;
    let most_lines_only = matches!(
        problem.operation.carrier(),
        ReduceCarrier::TopK { .. } | ReduceCarrier::TopValues { .. }
    );
    let settings = HypercubeLastArrivalReduceRoutine::settings(hw)
        .into_iter()
        .filter(|settings| {
            !most_lines_only
                || settings.unit_line_count
                    == HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS[0]
        });
    for settings in settings {
        let blueprint = match HypercubeLastArrivalReduceRoutine::prepare(hw, problem, &settings) {
            Ok((blueprint, _)) => blueprint,
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => continue,
        };
        match classify_split_fit(hw, problem, &blueprint) {
            None | Some(SplitFit::AlreadyFilled) => return Ok(None),
            Some(SplitFit::FillsDevice) => return Ok(Some(settings)),
            Some(SplitFit::Partial { cubes }) => {
                update_most_cubes(&mut most_cubes, cubes, settings)
            }
            Some(SplitFit::SinglePart) => {}
        }
    }
    Ok(most_cubes.map(|(_, settings)| settings))
}

fn update_most_cubes(
    most_cubes: &mut Option<(usize, HypercubeLastArrivalReduceSettings)>,
    cubes: usize,
    settings: HypercubeLastArrivalReduceSettings,
) {
    if most_cubes.as_ref().is_none_or(|(most, _)| cubes > *most) {
        *most_cubes = Some((cubes, settings));
    }
}

/// A routine setting that prepared `problem`, along with its blueprint and launch grid.
struct ServedSetting<R: ReduceRoutine> {
    pub settings: R::Settings,
    pub blueprint: ReduceBlueprint<R::Microkernel>,
    pub grid: Grid,
}

/// First setting of `R` that prepares `problem` on `hw`, propagating [`Decline::Broken`].
fn first_served<R: ReduceRoutine>(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<ServedSetting<R>>, Decline> {
    for settings in R::settings(hw) {
        match R::prepare(hw, problem, &settings) {
            Ok((blueprint, grid)) => {
                return Ok(Some(ServedSetting {
                    settings,
                    blueprint,
                    grid,
                }));
            }
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => {}
        }
    }
    Ok(None)
}

/// [`first_served`]'s entry when its launch grid fills `hw`.
fn filling_the_device<R: ReduceRoutine>(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<ServedSetting<R>>, Decline> {
    Ok(first_served::<R>(hw, problem)?
        .filter(|served| hw.halvings_short_of_filling(&served.grid.launch) == 0))
}

/// Attempts to prepare and launch `R` at `settings` on `tensors`. Returns `Ok(false)` on
/// non-broken declines so the caller may fall back, and `Err(broken)` on [`Decline::Broken`].
fn try_launch<R: ReduceRoutine>(
    hw: &Hardware,
    tensors: &ReduceTensors,
    settings: &R::Settings,
) -> Result<bool, Decline> {
    let launch = R::prepare(hw, tensors.problem(), settings)
        .and_then(|(blueprint, grid)| R::launch(tensors, blueprint, grid));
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

    #[test]
    fn the_hypercube_takes_its_first_parts_that_fill_the_device() {
        let hw = devices::m2_pro();
        let problem = sum_given_scratch(&[1, SPLIT_VALUE_COUNT]);
        let settings = hypercube_filling_the_device(&hw, &problem)
            .expect("no broken decline")
            .expect("the row splits");
        assert_eq!(
            settings.unit_line_count,
            HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS[1]
        );
    }

    #[test]
    fn the_hypercube_takes_its_most_cubes_where_none_fills_the_device() {
        let [_, _, shortest] = HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS;
        let problem = sum_given_scratch(&[1, 32_768]);
        let settings = hypercube_filling_the_device(&devices::m2_pro(), &problem)
            .expect("no broken decline")
            .expect("the row splits");
        assert_eq!(settings.unit_line_count, shortest);
    }

    #[test]
    fn a_top_k_takes_the_hypercubes_longest_parts() {
        let problem = ReduceRoutineProblem {
            operation: ReduceOperation::TopK { k: 2 },
            ..sum_given_scratch(&[1, SPLIT_VALUE_COUNT])
        };
        let settings = hypercube_filling_the_device(&devices::m2_pro(), &problem)
            .expect("no broken decline")
            .expect("the row splits");
        assert_eq!(
            settings.unit_line_count,
            HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS[0]
        );
    }

    #[test]
    fn rows_that_fill_the_device_are_not_split() {
        let problem = sum_given_scratch(&[10_000, SPLIT_VALUE_COUNT]);
        assert_eq!(
            hypercube_filling_the_device(&devices::m2_pro(), &problem),
            Ok(None)
        );
    }

    #[test]
    fn a_row_of_one_part_is_not_split() {
        let problem = sum_given_scratch(&[1, 16]);
        assert_eq!(
            hypercube_filling_the_device(&devices::m2_pro(), &problem),
            Ok(None)
        );
    }

    #[test]
    fn no_row_is_split_on_a_device_of_unstated_width() {
        let mut hw = devices::m2_pro();
        Arc::make_mut(&mut hw.properties)
            .hardware
            .num_streaming_multiprocessors = None;
        let problem = sum_given_scratch(&[1, SPLIT_VALUE_COUNT]);
        assert_eq!(hypercube_filling_the_device(&hw, &problem), Ok(None));
    }

    #[test]
    fn the_first_setting_that_prepares_is_served() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        let served = first_served::<UnitDirectReduceRoutine>(&hw, &problem).expect("not broken");
        assert_eq!(
            served.map(|served| served.settings),
            Some(UnitDirectReduceRoutine::settings(&hw)[0])
        );
    }

    #[test]
    fn a_routine_that_declines_every_setting_serves_none() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        assert!(
            first_served::<CubeStagedReduceRoutine>(&hw, &problem)
                .expect("not broken")
                .is_none()
        );
    }

    #[test]
    fn a_unit_a_row_fills_the_device_with_many_rows() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[100_000, 8], 1, ReduceOperation::Sum);
        let filling =
            filling_the_device::<UnitDirectReduceRoutine>(&hw, &problem).expect("not broken");
        assert_eq!(
            filling.map(|served| served.settings),
            Some(UnitDirectReduceRoutine::settings(&hw)[0])
        );
    }

    #[test]
    fn a_unit_a_row_leaves_the_device_idle_with_few_rows() {
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        let filling = filling_the_device::<UnitDirectReduceRoutine>(&devices::m2_pro(), &problem)
            .expect("not broken");
        assert!(filling.is_none());
    }

    struct BrokenRoutine;

    impl Routine for BrokenRoutine {
        type Problem = ReduceRoutineProblem;
        type Microkernel = cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
        type Settings = usize;
        type Blueprint = ReduceBlueprint<Self::Microkernel>;
        type Partitioning = ();

        fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
            vec![0, 1]
        }

        fn vectorize(
            _microkernel: &Self::Microkernel,
            _partitioning: &(),
            _vectorization: &mut cubecl::tile::launch::Vectorization<
                cubek_microkernel::reduce::ReduceOperand,
            >,
        ) {
        }

        fn prepare(
            _hw: &Hardware,
            _problem: &ReduceRoutineProblem,
            _settings: &Self::Settings,
        ) -> Result<(Self::Blueprint, Grid), Decline> {
            Err(Decline::Broken {
                condition: "synthetic broken invariant",
                cause: None,
            })
        }

        fn estimate(
            _problem: &ReduceRoutineProblem,
            _blueprint: &Self::Blueprint,
            _grid: &Grid,
            _estimate: &mut cubek_std::microkernel::KernelEstimate,
        ) {
        }
    }

    impl ReduceRoutine for BrokenRoutine {
        const NAME: &'static str = "broken-test";
        type Out = cubecl::tile::launch::Bound;

        fn out_arg(out: cubecl::tile::launch::Bound) -> Self::Out {
            out
        }

        fn dispatch<
            F: cubek_microkernel::reduce::ReduceCarrierFamily,
            I: cubecl::tile::launch::TileOperand,
        >(
            _problem: &ReduceRoutineProblem,
            _client: &cubecl::client::Client,
            _launcher: &cubecl::tile::Launcher,
            _binding: crate::kernels::ReduceBinding<
                <I::Arg as cubecl::prelude::LaunchArg>::RuntimeArg,
                Self::Out,
            >,
            _blueprint: ReduceBlueprint<Self::Microkernel>,
            _grid: Grid,
        ) -> Result<(), Decline> {
            unreachable!()
        }
    }

    #[test]
    fn first_served_propagates_broken_without_falling_back() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[4, 16], 1, ReduceOperation::Sum);
        let result = first_served::<BrokenRoutine>(&hw, &problem);
        assert!(matches!(result, Err(decline) if decline.is_broken()));
    }

    #[test]
    fn try_launch_propagates_broken_without_falling_back() {
        let hw = devices::m2_pro();
        let tensors = ReduceTensors::zeros(&[4, 16], 1, ReduceOperation::Sum);
        let launch_result = try_launch::<BrokenRoutine>(&hw, &tensors, &0);
        assert!(matches!(launch_result, Err(decline) if decline.is_broken()));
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
        assert_eq!(picked.settings.microkernel.plane_count, 16);

        let mut i64_argmax = ReduceRoutineProblem::dense(&[1024, 2048], 0, ReduceOperation::ArgMax);
        i64_argmax.elements.input = ElemType::Int(cubecl::ir::IntKind::I64);
        i64_argmax.elements.accumulator = ElemType::Int(cubecl::ir::IntKind::I64);
        i64_argmax.elements.out = ElemType::Int(cubecl::ir::IntKind::I64);
        let picked_i64 = preferred_cube_staged(&hw, &i64_argmax).unwrap().unwrap();
        assert_eq!(picked_i64.settings.microkernel.plane_count, 8);

        let mut short_argmax = ReduceRoutineProblem::dense(&[64, 2048], 0, ReduceOperation::ArgMax);
        short_argmax.elements.out = ElemType::Int(cubecl::ir::IntKind::I64);
        let picked_short = preferred_cube_staged(&hw, &short_argmax).unwrap().unwrap();
        assert_eq!(picked_short.settings.microkernel.plane_count, 8);
    }

    mod launched {
        use super::*;
        strategy_reduces_each_problem!(ReduceSelector::select);
    }
}
