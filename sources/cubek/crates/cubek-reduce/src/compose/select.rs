//! Zero-tuning selection rule for composed reductions (`HeldRow` vs `Streaming`, across `Unit`,
//! `CubeGroups`, `Plane`, and `Cube` cooperative row ownership).

use crate::compose::candidate::{
    ComposeSetting, HALVING_GROUP_UNITS, prepare_setting, sub_plane_group_units,
};
use crate::compose::{ComposeCandidate, ComposeRoutineProblem};
use cubek_std::Hardware;

/// Selects the opaque [`ComposeCandidate`] name for `problem` on `hw` without runtime measurement.
///
/// Every returned name is guaranteed to belong to [`ComposeCandidate::list(hw)`]:
///
/// 1. Very short rows (`<= 8` lines) where 1 unit/row fills the device -> `UnitHeld` (letting
///    wider `HeldRow` topologies try next before falling back to `Streaming`).
/// 2. Sub-plane rows (`lines < plane_dim`) where listed sub-plane `CubeGroups` fill the device ->
///    `CubeGroupsHeld`.
/// 3. Short-to-medium rows (`lines <= 2 * plane_dim`) where 1 plane/row fills the device ->
///    `PlaneHeld`.
/// 4. Medium-to-long rows on plane-capable devices -> `CubeHeld` at the target plane count
///    (escalating up to 32 planes if wider cooperation fits the register budget), seamlessly
///    transitioning to `CubeStreaming` / `PlaneStreaming` / `CubeGroupsStreaming` when `HeldRow`
///    declines.
/// 5. Fallback for devices without a committed plane width -> `CubeGroupsHeld` /
///    `CubeGroupsStreaming` (`Halving`), then `UnitHeld` / `UnitStreaming`.
pub(crate) fn select_candidate_name(
    hw: &Hardware,
    problem: &ComposeRoutineProblem,
) -> Option<String> {
    let lane_count = problem.vector_size(hw);
    let lines = problem.lines_per_row(lane_count);
    let max_units = hw.properties.hardware.max_units_per_cube as usize;
    let unit_cube = 128usize.min(max_units).max(1);

    // 1. Very short rows where one unit per row fills the GPU (HeldRow first).
    if lines <= 8 {
        let held = ComposeSetting::UnitHeld {
            units_per_cube: unit_cube,
        };
        if let Ok(prep) = prepare_setting(hw, problem, held)
            && hw.halvings_short_of_filling(prep.launch()) == 0
        {
            return Some(ComposeCandidate::new(hw.clone(), held).name().to_string());
        }
    }

    if let Ok(lanes_u32) = hw.plane_dim() {
        let lanes = lanes_u32 as usize;
        let allowed_groups = sub_plane_group_units(lanes);

        // 2. Sub-plane rows where listed sub-plane CubeGroups keep every lane busy and fill GPU.
        if !allowed_groups.is_empty() && lines < lanes {
            let min_u = allowed_groups[0];
            let max_u = *allowed_groups.last().unwrap();
            let target_units = lines.div_ceil(4).next_power_of_two().clamp(min_u, max_u);
            for units in ordered_sub_plane_units(target_units, allowed_groups, lines) {
                let held = ComposeSetting::CubeGroupsHeld { units };
                if let Ok(prep) = prepare_setting(hw, problem, held)
                    && hw.halvings_short_of_filling(prep.launch()) == 0
                {
                    return Some(ComposeCandidate::new(hw.clone(), held).name().to_string());
                }
            }
        }

        // 3. Short-to-medium rows where one warp/row (0 shared mem, 0 sync_cube) fills the GPU
        //    without pushing per-thread held registers into low-occupancy territory.
        if lines <= lanes * 2 {
            let held = ComposeSetting::PlaneHeld { planes_per_cube: 4 };
            if let Ok(prep) = prepare_setting(hw, problem, held)
                && hw.halvings_short_of_filling(prep.launch()) == 0
            {
                return Some(ComposeCandidate::new(hw.clone(), held).name().to_string());
            }
        }

        // 4. Medium-to-long rows (or narrow HeldRow declines): CubeHeld preferred (escalating
        //    plane count to fit registers).
        let extent = problem.reduced_extent();
        let held_order: &[usize] = if extent >= 4096 {
            &[16, 8, 4, 2]
        } else if extent >= 1024 {
            &[8, 16, 4, 2]
        } else if lines >= lanes * 4 {
            &[4, 8, 16, 2]
        } else {
            &[2, 4, 8, 16]
        };
        for &planes in held_order {
            let setting = ComposeSetting::CubeHeld { planes };
            if prepare_setting(hw, problem, setting).is_ok() {
                return Some(
                    ComposeCandidate::new(hw.clone(), setting)
                        .name()
                        .to_string(),
                );
            }
        }

        // 5. All HeldRow topologies declined (or over budget): pick Streaming at the best-fit
        //    occupancy topology (narrow -> plane -> cube).
        if lines <= 8 {
            let stream = ComposeSetting::UnitStreaming {
                units_per_cube: unit_cube,
            };
            if let Ok(prep) = prepare_setting(hw, problem, stream)
                && hw.halvings_short_of_filling(prep.launch()) == 0
            {
                return Some(ComposeCandidate::new(hw.clone(), stream).name().to_string());
            }
        }
        if !allowed_groups.is_empty() && lines < lanes {
            let min_u = allowed_groups[0];
            let max_u = *allowed_groups.last().unwrap();
            let target_units = lines.div_ceil(4).next_power_of_two().clamp(min_u, max_u);
            for units in ordered_sub_plane_units(target_units, allowed_groups, lines) {
                let stream = ComposeSetting::CubeGroupsStreaming { units };
                if let Ok(prep) = prepare_setting(hw, problem, stream)
                    && hw.halvings_short_of_filling(prep.launch()) == 0
                {
                    return Some(ComposeCandidate::new(hw.clone(), stream).name().to_string());
                }
            }
        }
        if lines <= lanes * 2 {
            let stream = ComposeSetting::PlaneStreaming { planes_per_cube: 4 };
            if let Ok(prep) = prepare_setting(hw, problem, stream)
                && hw.halvings_short_of_filling(prep.launch()) == 0
            {
                return Some(ComposeCandidate::new(hw.clone(), stream).name().to_string());
            }
        }

        let stream_order: &[usize] = if extent >= 8192 {
            &[32, 16, 8, 4, 2]
        } else if extent >= 2048 {
            &[16, 8, 4, 2]
        } else if extent >= 64 {
            &[8, 4, 16, 2]
        } else {
            &[4, 2, 8, 16]
        };
        for &planes in stream_order {
            let setting = ComposeSetting::CubeStreaming { planes };
            if prepare_setting(hw, problem, setting).is_ok() {
                return Some(
                    ComposeCandidate::new(hw.clone(), setting)
                        .name()
                        .to_string(),
                );
            }
        }

        // Plane fallback if every Cube plane count declined (e.g. tiny shared-memory budget).
        for planes_per_cube in [4usize, 8] {
            let held = ComposeSetting::PlaneHeld { planes_per_cube };
            if prepare_setting(hw, problem, held).is_ok() {
                return Some(ComposeCandidate::new(hw.clone(), held).name().to_string());
            }
            let stream = ComposeSetting::PlaneStreaming { planes_per_cube };
            if prepare_setting(hw, problem, stream).is_ok() {
                return Some(ComposeCandidate::new(hw.clone(), stream).name().to_string());
            }
        }
    } else {
        // 6. Portable fallback for devices without committed plane width (wgpu, RDNA range, CPU).
        let preferred_halving: &[usize] = &[64, 16, 256];
        for &units in preferred_halving {
            if !HALVING_GROUP_UNITS.contains(&units) {
                continue;
            }
            let held = ComposeSetting::CubeGroupsHeld { units };
            if prepare_setting(hw, problem, held).is_ok() {
                return Some(ComposeCandidate::new(hw.clone(), held).name().to_string());
            }
        }
        for &units in preferred_halving {
            if !HALVING_GROUP_UNITS.contains(&units) {
                continue;
            }
            let stream = ComposeSetting::CubeGroupsStreaming { units };
            if prepare_setting(hw, problem, stream).is_ok() {
                return Some(ComposeCandidate::new(hw.clone(), stream).name().to_string());
            }
        }
    }

    // Universal floor: UnitHeld then UnitStreaming.
    let unit_held = ComposeSetting::UnitHeld {
        units_per_cube: unit_cube,
    };
    if prepare_setting(hw, problem, unit_held).is_ok() {
        return Some(
            ComposeCandidate::new(hw.clone(), unit_held)
                .name()
                .to_string(),
        );
    }
    let unit_stream = ComposeSetting::UnitStreaming {
        units_per_cube: unit_cube,
    };
    prepare_setting(hw, problem, unit_stream).ok().map(|_| {
        ComposeCandidate::new(hw.clone(), unit_stream)
            .name()
            .to_string()
    })
}

/// Orders `allowed` starting with `target` (if present and `<= lines`) followed by the remaining
/// listed values `<= lines` descending, so sub-plane groups never allocate permanently idle lanes.
fn ordered_sub_plane_units(target: usize, allowed: &[usize], lines: usize) -> Vec<usize> {
    let mut order = Vec::with_capacity(allowed.len());
    if target <= lines && allowed.contains(&target) {
        order.push(target);
    }
    for &u in allowed.iter().rev() {
        if u <= lines && u != target {
            order.push(u);
        }
    }
    order
}
