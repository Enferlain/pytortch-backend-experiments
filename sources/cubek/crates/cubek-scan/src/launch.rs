use cubecl::{CubeCount, client::Client, prelude::*, server::Handle};

use crate::kernels::{
    multi_pass_apply_kernel, multi_pass_reduce_kernel, multi_pass_scan_partials_kernel,
    single_cube_scan_kernel, split_scan_decoupled_kernel,
};
use crate::problem::{ScanBlueprint, ScanError, ScanMode, ScanProblem, StatusFormat};
use crate::program::ScanProgram;

/// Validates that `blueprint` is self-consistent and compatible with `problem`
/// and `expected_mode` before any kernel launch.
pub(crate) fn validate_launch(
    blueprint: &ScanBlueprint,
    problem: &ScanProblem,
    expected_mode: ScanMode,
) -> Result<(), ScanError> {
    problem.validate()?;
    if blueprint.mode != expected_mode {
        return Err(ScanError::InvalidBlueprint(format!(
            "blueprint mode {:?} does not match {:?}",
            blueprint.mode, expected_mode
        )));
    }
    if blueprint.plane_dim == 0
        || blueprint.cube_dim_x == 0
        || !blueprint.cube_dim_x.is_multiple_of(blueprint.plane_dim)
    {
        return Err(ScanError::InvalidBlueprint(format!(
            "invalid cube_dim_x={} for plane_dim={}",
            blueprint.cube_dim_x, blueprint.plane_dim
        )));
    }
    if blueprint.items_per_thread == 0 {
        return Err(ScanError::InvalidBlueprint(
            "items_per_thread must be > 0".into(),
        ));
    }
    let expected_words = problem.item_u32_words();
    if blueprint.item_u32_words != expected_words {
        return Err(ScanError::InvalidBlueprint(format!(
            "blueprint item_u32_words={} != problem {}",
            blueprint.item_u32_words, expected_words
        )));
    }
    match expected_mode {
        ScanMode::SingleCube => {}
        ScanMode::SplitDecoupledLookback => {
            if problem.arity() != 1 {
                return Err(ScanError::SplitRequiresUnaryTuple(problem.arity()));
            }
            let fmt = blueprint.status_format.ok_or_else(|| {
                ScanError::InvalidBlueprint(
                    "SplitDecoupledLookback blueprint missing status_format".into(),
                )
            })?;
            if fmt == StatusFormat::Packed32 && problem.component_bytes[0] > 4 {
                return Err(ScanError::InvalidBlueprint(format!(
                    "Packed32 status format cannot hold {}-byte scan item",
                    problem.component_bytes[0]
                )));
            }
            let expected_tiles = problem.scan_extent.div_ceil(blueprint.tile_size());
            if blueprint.num_tiles != expected_tiles {
                return Err(ScanError::InvalidBlueprint(format!(
                    "blueprint num_tiles={} != expected {}",
                    blueprint.num_tiles, expected_tiles
                )));
            }
        }
        ScanMode::MultiPass => {
            if problem.arity() != 1 {
                return Err(ScanError::SplitRequiresUnaryTuple(problem.arity()));
            }
            let expected_tiles = problem.scan_extent.div_ceil(blueprint.tile_size());
            if blueprint.num_tiles != expected_tiles {
                return Err(ScanError::InvalidBlueprint(format!(
                    "blueprint num_tiles={} != expected {}",
                    blueprint.num_tiles, expected_tiles
                )));
            }
        }
    }
    Ok(())
}

/// Validates both caller-provided word count and the underlying [`Handle`] byte
/// length/alignment before constructing [`BufferArg::from_raw_parts`].
fn validate_workspace(
    blueprint: &ScanBlueprint,
    problem: &ScanProblem,
    workspace: &Handle,
    workspace_u64_words: usize,
) -> Result<(), ScanError> {
    let required = blueprint.workspace_u64_words(problem)?;
    if workspace_u64_words < required {
        return Err(ScanError::WorkspaceTooSmall {
            provided: workspace_u64_words,
            required,
        });
    }
    let req_bytes = (workspace_u64_words as u64)
        .checked_mul(8)
        .ok_or_else(|| ScanError::GridExceeded("workspace byte length overflow".into()))?;
    let avail_bytes = workspace.size_in_used();
    if avail_bytes < req_bytes {
        return Err(ScanError::WorkspaceTooSmall {
            provided: (avail_bytes / 8) as usize,
            required: workspace_u64_words.max(required),
        });
    }
    if !workspace.offset_start.unwrap_or(0).is_multiple_of(8) {
        return Err(ScanError::InvalidBlueprint(
            "workspace handle offset must be 8-byte aligned".into(),
        ));
    }
    Ok(())
}

/// Launches [`single_cube_scan_kernel`] for `program` on `client`.
pub fn launch_single_cube<P: ScanProgram>(
    client: &Client,
    blueprint: &ScanBlueprint,
    problem: &ScanProblem,
    arg: <P::Arg as LaunchArg>::RuntimeArg,
) -> Result<(), ScanError> {
    if problem.outer_numel == 0 || problem.scan_extent == 0 {
        return Ok(());
    }
    validate_launch(blueprint, problem, ScanMode::SingleCube)?;
    let cube_count = blueprint.cube_count(problem)?;
    let cube_dim = blueprint.cube_dim();
    single_cube_scan_kernel::launch::<P>(
        client,
        cube_count,
        cube_dim,
        arg,
        problem.outer_numel,
        problem.scan_extent,
        blueprint.plane_dim,
        blueprint.cube_dim_x,
        blueprint.items_per_thread,
        blueprint.item_u32_words,
    );
    Ok(())
}

/// Launches [`split_scan_decoupled_kernel`] for `program` on `client`.
///
/// Caller MUST supply a zero-filled `workspace` handle containing at least
/// `blueprint.workspace_u64_words(problem)` `u64` words (8 bytes each).
pub fn launch_split_decoupled<P: ScanProgram>(
    client: &Client,
    blueprint: &ScanBlueprint,
    problem: &ScanProblem,
    arg: <P::Arg as LaunchArg>::RuntimeArg,
    workspace: Handle,
    workspace_u64_words: usize,
) -> Result<(), ScanError> {
    if problem.outer_numel == 0 || problem.scan_extent == 0 {
        return Ok(());
    }
    validate_launch(blueprint, problem, ScanMode::SplitDecoupledLookback)?;
    validate_workspace(blueprint, problem, &workspace, workspace_u64_words)?;
    let format = blueprint.status_format.unwrap();
    let cube_count = blueprint.cube_count(problem)?;
    let cube_dim = blueprint.cube_dim();
    // SAFETY: `validate_workspace` verified `workspace.size_in_used() >= workspace_u64_words * 8`
    // and 8-byte alignment, and `workspace_u64_words >= blueprint.workspace_u64_words(problem)`.
    let ws_arg = unsafe { BufferArg::from_raw_parts(workspace, workspace_u64_words) };
    split_scan_decoupled_kernel::launch::<P>(
        client,
        cube_count,
        cube_dim,
        arg,
        ws_arg,
        problem.outer_numel,
        problem.scan_extent,
        blueprint.num_tiles,
        blueprint.plane_dim,
        blueprint.cube_dim_x,
        blueprint.items_per_thread,
        blueprint.item_u32_words,
        format,
    );
    Ok(())
}

/// Launches the deadlock-free 3-pass fallback ([`ScanMode::MultiPass`]) for `program`.
///
/// Caller supplies `partials` handle with at least `outer_numel * num_tiles` `u64` words
/// and a closure producing the runtime arg for each pass.
pub fn launch_multi_pass<P: ScanProgram>(
    client: &Client,
    blueprint: &ScanBlueprint,
    problem: &ScanProblem,
    mut make_arg: impl FnMut() -> <P::Arg as LaunchArg>::RuntimeArg,
    partials: Handle,
    partials_u64_words: usize,
) -> Result<(), ScanError> {
    if problem.outer_numel == 0 || problem.scan_extent == 0 {
        return Ok(());
    }
    validate_launch(blueprint, problem, ScanMode::MultiPass)?;
    validate_workspace(blueprint, problem, &partials, partials_u64_words)?;
    let cube_count = blueprint.cube_count(problem)?;
    let cube_dim = blueprint.cube_dim();
    let outer_u32 = u32::try_from(problem.outer_numel)
        .map_err(|_| ScanError::GridExceeded(format!("outer_numel={}", problem.outer_numel)))?;

    // SAFETY: `validate_workspace` verified `partials.size_in_used() >= partials_u64_words * 8`
    // and 8-byte alignment, and `partials_u64_words >= blueprint.workspace_u64_words(problem)`.
    let p1 = unsafe { BufferArg::from_raw_parts(partials.clone(), partials_u64_words) };
    multi_pass_reduce_kernel::launch::<P>(
        client,
        cube_count.clone(),
        cube_dim,
        make_arg(),
        p1,
        problem.outer_numel,
        problem.scan_extent,
        blueprint.num_tiles,
        blueprint.plane_dim,
        blueprint.cube_dim_x,
        blueprint.items_per_thread,
        blueprint.item_u32_words,
    );

    let p2 = unsafe { BufferArg::from_raw_parts(partials.clone(), partials_u64_words) };
    multi_pass_scan_partials_kernel::launch::<P>(
        client,
        CubeCount::Static(outer_u32, 1, 1),
        cube_dim,
        make_arg(),
        p2,
        problem.outer_numel,
        blueprint.num_tiles,
        blueprint.plane_dim,
        blueprint.cube_dim_x,
        blueprint.item_u32_words,
    );

    let p3 = unsafe { BufferArg::from_raw_parts(partials, partials_u64_words) };
    multi_pass_apply_kernel::launch::<P>(
        client,
        cube_count,
        cube_dim,
        make_arg(),
        p3,
        problem.outer_numel,
        problem.scan_extent,
        blueprint.num_tiles,
        blueprint.plane_dim,
        blueprint.cube_dim_x,
        blueprint.items_per_thread,
        blueprint.item_u32_words,
    );
    Ok(())
}

/// Dispatches a [`ScanProgram`] according to `blueprint.mode`.
pub fn launch_scan<P: ScanProgram>(
    client: &Client,
    blueprint: &ScanBlueprint,
    problem: &ScanProblem,
    mut make_arg: impl FnMut() -> <P::Arg as LaunchArg>::RuntimeArg,
    workspace: Option<(Handle, usize)>,
) -> Result<(), ScanError> {
    match blueprint.mode {
        ScanMode::SingleCube => launch_single_cube::<P>(client, blueprint, problem, make_arg()),
        ScanMode::SplitDecoupledLookback => {
            let required = blueprint.workspace_u64_words(problem)?;
            let (ws, words) = workspace.ok_or(ScanError::WorkspaceTooSmall {
                provided: 0,
                required,
            })?;
            launch_split_decoupled::<P>(client, blueprint, problem, make_arg(), ws, words)
        }
        ScanMode::MultiPass => {
            let required = blueprint.workspace_u64_words(problem)?;
            let (ws, words) = workspace.ok_or(ScanError::WorkspaceTooSmall {
                provided: 0,
                required,
            })?;
            launch_multi_pass::<P>(client, blueprint, problem, make_arg, ws, words)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{StatusFormat, select_blueprint};
    use crate::program::{
        AddF32Scan, AddU64Scan, AffineU32ScanArgLaunch, NonCommutativeAffineU32Scan,
        UnaryF32ScanArgLaunch, UnaryU64ScanArgLaunch,
    };
    use cubecl::{
        features::{AtomicUsage, Features, Plane},
        ir::{
            DeviceIdentity, DeviceProperties, ElemType, HardwareProperties, MemoryDeviceProperties,
            TargetProperties, Type, UIntKind,
        },
    };
    use cubecl_common::profile::TimingMethod;
    use cubek_std::Hardware;
    use std::sync::Arc;

    fn mock_hw(
        plane_dim: u32,
        device_scope: bool,
        device_acq_rel: bool,
        u64_atomics: bool,
    ) -> Hardware {
        let mut features = Features::default();
        features.plane.insert(Plane::Ops);
        features.device_memory_scope = device_scope;
        features.device_acquire_release_atomics = device_acq_rel;
        if u64_atomics {
            features.types.atomic.insert(
                Type::atomic(ElemType::UInt(UIntKind::U64)),
                AtomicUsage::Add | AtomicUsage::LoadStore,
            );
        }
        let hw = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: plane_dim,
            plane_size_max: plane_dim,
            max_bindings: 16,
            max_shared_memory_size: 48 * 1024,
            max_cube_count: (65535, 65535, 65535),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 64),
            num_streaming_multiprocessors: Some(68),
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            max_vector_size: 4,
            cube_mma_reserved_shared_memory: 0,
            max_registers_per_sm: None,
            max_registers_per_cube: None,
            register_alloc_granularity: None,
            max_shared_memory_per_sm: None,
            max_cubes_per_sm: None,
            max_units_per_sm: None,
            max_unit_register_count: None,
        };
        let props = DeviceProperties::new(
            features,
            MemoryDeviceProperties::new(u64::MAX, 4),
            hw,
            TimingMethod::System,
            DeviceIdentity {
                name: "mock-gpu".into(),
                fingerprint: "mock".into(),
                physical: None,
            },
        );
        Hardware::new(Arc::new(props), &TargetProperties::default())
    }

    #[test]
    fn blueprint_selects_decoupled_lookback_and_multipass_fallback_and_arity_bounds() {
        let cuda_hw = mock_hw(32, true, true, true);
        // Metal / Vulkan / pre-sm_70 may set device_memory_scope = true without device_acquire_release_atomics.
        let metal_or_vulkan_hw = mock_hw(32, true, false, true);

        // Single-cube small and multi-tile
        let p_small = ScanProblem {
            outer_numel: 4,
            scan_extent: 2048,
            component_bytes: vec![4, 8],
            split_requested: false,
        };
        let bp_s = select_blueprint(&cuda_hw, &p_small).unwrap();
        assert_eq!(bp_s.mode, ScanMode::SingleCube);
        assert_eq!(bp_s.item_u32_words, 3);
        assert_eq!(bp_s.workspace_u64_words(&p_small).unwrap(), 0);

        // SplitScan f32 -> Packed32 on CUDA sm_70+, MultiPass on Metal/Vulkan/pre-sm_70
        let p_split_32 = ScanProblem {
            outer_numel: 2,
            scan_extent: 100_000,
            component_bytes: vec![4],
            split_requested: true,
        };
        let bp_c32 = select_blueprint(&cuda_hw, &p_split_32).unwrap();
        assert_eq!(bp_c32.mode, ScanMode::SplitDecoupledLookback);
        assert_eq!(bp_c32.status_format, Some(StatusFormat::Packed32));
        assert!(bp_c32.workspace_u64_words(&p_split_32).unwrap() > 2);

        let bp_m32 = select_blueprint(&metal_or_vulkan_hw, &p_split_32).unwrap();
        assert_eq!(bp_m32.mode, ScanMode::MultiPass);
        assert_eq!(bp_m32.status_format, None);
        assert_eq!(
            bp_m32.workspace_u64_words(&p_split_32).unwrap(),
            p_split_32.outer_numel * bp_m32.num_tiles
        );

        // SplitScan u64 -> Split64 on CUDA
        let p_split_64 = ScanProblem {
            outer_numel: 1,
            scan_extent: 1_048_576,
            component_bytes: vec![8],
            split_requested: true,
        };
        let bp_c64 = select_blueprint(&cuda_hw, &p_split_64).unwrap();
        assert_eq!(bp_c64.mode, ScanMode::SplitDecoupledLookback);
        assert_eq!(bp_c64.status_format, Some(StatusFormat::Split64));

        // K > 4 refused
        let p_k5 = ScanProblem {
            outer_numel: 1,
            scan_extent: 32,
            component_bytes: vec![4, 4, 4, 4, 4],
            split_requested: false,
        };
        assert_eq!(
            select_blueprint(&cuda_hw, &p_k5),
            Err(ScanError::UnsupportedArity(5))
        );

        // Keep symbols referenced so kernel launch signatures always typecheck
        let _ = (
            launch_single_cube::<AddF32Scan> as fn(_, _, _, UnaryF32ScanArgLaunch) -> _,
            launch_split_decoupled::<AddU64Scan> as fn(_, _, _, UnaryU64ScanArgLaunch, _, _) -> _,
            launch_single_cube::<NonCommutativeAffineU32Scan>
                as fn(_, _, _, AffineU32ScanArgLaunch) -> _,
        );
        let _ = Arc::new(Type::atomic(ElemType::UInt(UIntKind::U64)));
    }

    #[test]
    fn launch_validation_rejects_mismatched_blueprint_and_small_workspace() {
        let cuda_hw = mock_hw(32, true, true, true);
        let metal_hw = mock_hw(32, true, false, true);

        let p_split = ScanProblem {
            outer_numel: 2,
            scan_extent: 100_000,
            component_bytes: vec![4],
            split_requested: true,
        };
        let bp_split = select_blueprint(&cuda_hw, &p_split).unwrap();
        let bp_mp = select_blueprint(&metal_hw, &p_split).unwrap();

        // Mode mismatch
        assert!(matches!(
            validate_launch(&bp_split, &p_split, ScanMode::MultiPass),
            Err(ScanError::InvalidBlueprint(_))
        ));
        assert!(matches!(
            validate_launch(&bp_mp, &p_split, ScanMode::SplitDecoupledLookback),
            Err(ScanError::InvalidBlueprint(_))
        ));

        // Mismatched item_u32_words
        let p_u64 = ScanProblem {
            outer_numel: 2,
            scan_extent: 100_000,
            component_bytes: vec![8],
            split_requested: true,
        };
        assert!(matches!(
            validate_launch(&bp_split, &p_u64, ScanMode::SplitDecoupledLookback),
            Err(ScanError::InvalidBlueprint(_))
        ));

        // Packed32 with 8-byte item even if item_u32_words matches
        let mut bp_bad_fmt = bp_split.clone();
        bp_bad_fmt.item_u32_words = 2;
        assert!(matches!(
            validate_launch(&bp_bad_fmt, &p_u64, ScanMode::SplitDecoupledLookback),
            Err(ScanError::InvalidBlueprint(_))
        ));

        // Missing status_format on SplitDecoupledLookback
        let mut bp_no_fmt = bp_split.clone();
        bp_no_fmt.status_format = None;
        assert!(matches!(
            validate_launch(&bp_no_fmt, &p_split, ScanMode::SplitDecoupledLookback),
            Err(ScanError::InvalidBlueprint(_))
        ));

        // Mismatched num_tiles
        let mut bp_bad_tiles = bp_mp.clone();
        bp_bad_tiles.num_tiles -= 1;
        assert!(matches!(
            validate_launch(&bp_bad_tiles, &p_split, ScanMode::MultiPass),
            Err(ScanError::InvalidBlueprint(_))
        ));

        // Valid blueprints pass
        assert!(validate_launch(&bp_split, &p_split, ScanMode::SplitDecoupledLookback).is_ok());
        assert!(validate_launch(&bp_mp, &p_split, ScanMode::MultiPass).is_ok());
    }
}
