//! Zero-tuning selection rule for composed reductions (`HeldRow` vs `Streaming`, across `Unit`,
//! `CubeGroups`, `Plane`, and `Cube` cooperative row ownership).

use crate::compose::candidate::{
    ComposeSetting, HALVING_GROUP_UNITS, prepare_setting, sub_plane_group_units,
};
use crate::compose::{ComposeCandidate, ComposeRoutineProblem};
use cubecl::ir::{ElemType, FloatKind};
use cubek_std::Hardware;

/// Selects the opaque [`ComposeCandidate`] name for `problem` on `hw` without runtime measurement.
///
/// Every returned name is guaranteed to belong to [`ComposeCandidate::list(hw)`]:
///
/// 1. Ultra-short rows (`lines <= 3` on plane-capable GPUs, or `<= 8` without a committed plane
///    width) where 1 unit/row fills the device without strided warp coalescing losses -> `UnitHeld`
///    (streaming uses `lines < min_sub_plane_group`, i.e., `<= 1` line on 32-lane GPUs).
/// 2. Sub-plane rows (`min_sub_plane_group <= lines < plane_dim`) where listed sub-plane
///    `CubeGroups` fill the device -> `CubeGroupsHeld` (preferring the largest group size
///    `<= lines` so each thread reads ~1–2 contiguous lines at full warp coalescing).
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

    let unit_held_max_lines = if hw.plane_dim().is_ok() { 3 } else { 8 };
    let unit_stream_max_lines = match hw.plane_dim() {
        Ok(lanes) => sub_plane_group_units(lanes as usize)
            .first()
            .copied()
            .unwrap_or(9)
            .saturating_sub(1),
        Err(_) => 8,
    };

    // 1. Ultra-short rows where one unit per row fills the GPU without strided warp uncoalescing
    //    or multi-pass streaming amplification. If HeldRow declines (e.g. high-live multi-barrier
    //    bodies), fall through to sub-plane CubeGroupsHeld (including units=2) for coalesced
    //    register retention.
    if lines <= unit_held_max_lines {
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
        let is_f64 = problem.accumulator == ElemType::Float(FloatKind::F64);
        let single_pass_outer_only =
            problem.spec.barrier_count() == 1 && !problem.spec.has_final_element_stage;

        // 2. Sub-plane rows where listed sub-plane CubeGroups keep every lane busy, preserve
        //    contiguous 16-sector warp coalescing (~1-2 lines/unit), and fill the GPU.
        if !allowed_groups.is_empty() && lines < lanes {
            for units in ordered_sub_plane_units(allowed_groups, lines) {
                let held = ComposeSetting::CubeGroupsHeld { units };
                if let Ok(prep) = prepare_setting(hw, problem, held)
                    && hw.halvings_short_of_filling(prep.launch()) == 0
                {
                    return Some(ComposeCandidate::new(hw.clone(), held).name().to_string());
                }
            }
        }

        // 3. One warp/row (0 shared mem, 0 sync_cube) when it fills the GPU:
        //    - Single-pass outer-only `f64` reductions (e.g. `amax`, `amin`, `welford_reduce`)
        //      hold zero cross-barrier live values and run on reduced-rate FP64 pipes, so one
        //      warp/row avoids multiplying warp-shuffle + cross-plane FP64 ALU ops across both
        //      `PlaneHeld` (up to `MAX_LINES_PER_UNIT`) and single-pass `PlaneStreaming`.
        //    - Multi-stage / final-element-stage `f64` reductions (e.g. `layer_norm`, `softmax`,
        //      two-pass `var_mean`) admit `PlaneHeld` up to `4 * lanes` lines (<= 4 lines/unit),
        //      while non-`f64` keeps `2 * lanes`.
        if is_f64 && single_pass_outer_only {
            for setting in [
                ComposeSetting::PlaneHeld { planes_per_cube: 4 },
                ComposeSetting::PlaneStreaming { planes_per_cube: 4 },
            ] {
                if let Ok(prep) = prepare_setting(hw, problem, setting)
                    && hw.halvings_short_of_filling(prep.launch()) == 0
                {
                    return Some(
                        ComposeCandidate::new(hw.clone(), setting)
                            .name()
                            .to_string(),
                    );
                }
            }
        } else if lines <= lanes * if is_f64 { 4 } else { 2 } {
            let held = ComposeSetting::PlaneHeld { planes_per_cube: 4 };
            if let Ok(prep) = prepare_setting(hw, problem, held)
                && hw.halvings_short_of_filling(prep.launch()) == 0
            {
                return Some(ComposeCandidate::new(hw.clone(), held).name().to_string());
            }
        }

        // 4. Medium-to-long rows (or narrow HeldRow declines):
        //    For `f64` when enough rows exist to fill the device with narrow cubes, prefer the
        //    smallest plane count (`2, 4, 8, 16`) that fits the HeldRow register budget and fills
        //    the GPU, minimizing FP64 warp-shuffle and cross-plane merge amplification. Few-row
        //    launches fall through to the standard `held_order` below to keep SMs busy.
        if is_f64 {
            for &planes in &[2usize, 4, 8, 16] {
                let setting = ComposeSetting::CubeHeld { planes };
                if let Ok(prep) = prepare_setting(hw, problem, setting)
                    && hw.halvings_short_of_filling(prep.launch()) == 0
                {
                    return Some(
                        ComposeCandidate::new(hw.clone(), setting)
                            .name()
                            .to_string(),
                    );
                }
            }
        }

        //    Standard `CubeHeld` sized by 16-byte memory-transaction equivalents
        //    (`mem_lines = ceil(extent * elem_bytes / 16)`), targeting ~2 16-byte transactions
        //    per unit so low-precision vectorized rows (e.g. bf16 D=1024 -> 128 mem_lines ->
        //    planes=2) avoid idle warps, while scalar odd-extent rows with large line counts
        //    (`lines >= lanes * 16`, e.g. bf16 D=773) keep `planes=4` so `lines_per_unit <= 8`.
        let mem_lines = problem
            .reduced_extent()
            .saturating_mul(problem.storage_elem.size())
            .div_ceil(16);
        let multi_or_recompute = problem.spec.barrier_count() > 1
            || problem.retention.streaming_recompute_ops_per_elem > 0;
        let held_order: &[usize] = if problem.spec.has_welford() {
            // Pairwise `lines_per_unit == 2` `Welford::combine` gives full-row pairwise tree
            // accuracy at `planes <= 16` (`block <= 512`, 100% Ampere occupancy = 3 blocks/SM)
            // without paying the 1-block/SM occupancy drop of `planes = 32` (`block = 1024`),
            // while avoiding idle warps on medium rows (`D = 1280` -> `planes = 8`).
            if lines >= lanes * 16 {
                &[16, 8, 4, 2, 32]
            } else if lines > lanes * 4 {
                &[8, 4, 16, 2]
            } else if lines > lanes * 2 {
                &[4, 8, 2, 16]
            } else {
                &[2, 4, 8, 16]
            }
        } else if mem_lines >= lanes * 32 {
            if multi_or_recompute {
                &[16, 32, 8, 4, 2]
            } else {
                &[16, 8, 4, 2]
            }
        } else if mem_lines >= lanes * 16 {
            &[8, 16, 4, 2]
        } else if mem_lines >= lanes * 8 || lines >= lanes * 16 {
            &[4, 8, 2, 16]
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
        if lines <= unit_stream_max_lines {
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
            for units in ordered_sub_plane_units(allowed_groups, lines) {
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

        if is_f64 {
            for &planes in &[2usize, 4, 8, 16] {
                let setting = ComposeSetting::CubeStreaming { planes };
                if let Ok(prep) = prepare_setting(hw, problem, setting)
                    && hw.halvings_short_of_filling(prep.launch()) == 0
                {
                    return Some(
                        ComposeCandidate::new(hw.clone(), setting)
                            .name()
                            .to_string(),
                    );
                }
            }
        }

        let stream_order: &[usize] = if problem.spec.has_welford() {
            if lines >= lanes * 32 || mem_lines >= lanes * 64 {
                &[32, 16, 8, 4, 2]
            } else if lines >= lanes * 16 || mem_lines >= lanes * 16 {
                &[16, 8, 4, 2]
            } else if lines >= lanes * 4 {
                &[8, 4, 16, 2]
            } else {
                &[4, 2, 8, 16]
            }
        } else if mem_lines >= lanes * 64 {
            &[32, 16, 8, 4, 2]
        } else if mem_lines >= lanes * 16 {
            &[16, 8, 4, 2]
        } else if mem_lines >= lanes * 2 {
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

/// Lists sub-plane group sizes `<= lines` descending (preferring 1–2 lines/unit for full warp
/// coalescing and minimal per-unit register pressure, with zero permanently idle lanes).
fn ordered_sub_plane_units(allowed: &[usize], lines: usize) -> Vec<usize> {
    allowed
        .iter()
        .rev()
        .copied()
        .filter(|&u| u <= lines)
        .collect()
}
