use cubecl::{CubeCount, client::Client, prelude::*, server::Handle};

use crate::kernels::{
    multi_pass_apply_kernel, multi_pass_reduce_kernel, multi_pass_scan_partials_kernel,
    single_cube_scan_kernel, split_scan_decoupled_kernel,
};
use crate::problem::{ScanBlueprint, ScanError, ScanMode, ScanProblem};
use crate::program::ScanProgram;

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
    let format = blueprint
        .status_format
        .expect("SplitDecoupledLookback blueprint must have status_format");
    let cube_count = blueprint.cube_count(problem)?;
    let cube_dim = blueprint.cube_dim();
    // SAFETY: workspace has `workspace_u64_words` 8-byte elements, zero-initialized on the launch stream.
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
    let cube_count = blueprint.cube_count(problem)?;
    let cube_dim = blueprint.cube_dim();
    let outer_u32 = u32::try_from(problem.outer_numel)
        .map_err(|_| ScanError::GridExceeded(format!("outer_numel={}", problem.outer_numel)))?;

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
            let (ws, words) = workspace.expect("SplitDecoupledLookback requires workspace");
            launch_split_decoupled::<P>(client, blueprint, problem, make_arg(), ws, words)
        }
        ScanMode::MultiPass => {
            let (ws, words) = workspace.expect("MultiPass requires partials workspace");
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
}
