use cubecl::{client::Client, prelude::*};

use crate::kernels::bitonic_sort_kernel;
use crate::problem::{SortBlueprint, SortError, SortProblem};
use crate::program::SortProgram;

/// Launches [`bitonic_sort_kernel`] for `program` on `client`.
pub fn launch_sort<P: SortProgram>(
    client: &Client,
    blueprint: &SortBlueprint,
    problem: &SortProblem,
    arg: <P::Arg as LaunchArg>::RuntimeArg,
) -> Result<(), SortError> {
    if problem.outer_numel == 0 || problem.sort_extent == 0 {
        return Ok(());
    }
    let cube_count = blueprint.cube_count(problem)?;
    let cube_dim = blueprint.cube_dim();
    bitonic_sort_kernel::launch::<P>(
        client,
        cube_count,
        cube_dim,
        arg,
        problem.outer_numel,
        problem.sort_extent,
        blueprint.plane_dim,
        blueprint.padded_extent,
        blueprint.n_dims,
        blueprint.cube_dim_x,
        blueprint.items_per_thread,
        blueprint.value_u32_words,
        blueprint.index_u32_words,
        blueprint.needs_shared_memory,
        problem.stable,
        problem.descending,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{MAX_SORT_EXTENT, select_blueprint};
    use crate::program::{F32I32Sort, F32I32SortArgLaunch};
    use cubecl::{
        features::{Features, Plane},
        ir::{
            DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties,
            TargetProperties,
        },
    };
    use cubecl_common::profile::TimingMethod;
    use cubek_std::Hardware;
    use std::sync::Arc;

    fn mock_hw(plane_dim: u32, smem_bytes: usize) -> Hardware {
        let mut features = Features::default();
        features.plane.insert(Plane::Ops);
        let hw = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: plane_dim,
            plane_size_max: plane_dim,
            max_bindings: 16,
            max_shared_memory_size: smem_bytes,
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
    fn blueprint_covers_warp_only_multiplane_and_smem_gating() {
        let nv32 = mock_hw(32, 48 * 1024);
        let amd64 = mock_hw(64, 64 * 1024);

        // Single-plane P <= 4*W uses zero shared memory on both W=32 and W=64.
        let p_100 = SortProblem {
            outer_numel: 8,
            sort_extent: 100,
            value_bytes: 4,
            index_bytes: 2,
            stable: true,
            descending: false,
        };
        let bp32 = select_blueprint(&nv32, &p_100).unwrap();
        assert_eq!(bp32.padded_extent, 128);
        assert_eq!(bp32.cube_dim_x, 32);
        assert_eq!(bp32.items_per_thread, 4);
        assert!(!bp32.needs_shared_memory);
        assert_eq!(bp32.shared_memory_bytes, 0);

        let bp64 = select_blueprint(&amd64, &p_100).unwrap();
        assert_eq!(bp64.padded_extent, 128);
        assert_eq!(bp64.cube_dim_x, 64);
        assert_eq!(bp64.items_per_thread, 2);
        assert!(!bp64.needs_shared_memory);

        // Default max_rblock=512 uses 128 threads x E=4 with small smem.
        let p_512 = SortProblem {
            outer_numel: 64,
            sort_extent: 512,
            value_bytes: 4,
            index_bytes: 2,
            stable: false,
            descending: true,
        };
        let bp512 = select_blueprint(&nv32, &p_512).unwrap();
        assert_eq!(bp512.cube_dim_x, 128);
        assert_eq!(bp512.items_per_thread, 4);
        assert!(bp512.needs_shared_memory);
        assert!(bp512.shared_memory_bytes <= 8192);

        // 4096 f32+i32 fits 48 KB (36 KB); 8192 f32+i32 exceeds 48 KB and refuses cleanly.
        let p_4096 = SortProblem {
            outer_numel: 2,
            sort_extent: 4096,
            value_bytes: 4,
            index_bytes: 4,
            stable: true,
            descending: false,
        };
        assert!(select_blueprint(&nv32, &p_4096).is_ok());

        let p_8192 = SortProblem {
            outer_numel: 2,
            sort_extent: 8192,
            value_bytes: 4,
            index_bytes: 4,
            stable: true,
            descending: false,
        };
        assert!(matches!(
            select_blueprint(&nv32, &p_8192),
            Err(SortError::SharedMemoryExceeded { .. })
        ));

        // Extent > MAX_SORT_EXTENT refused cleanly.
        let p_huge = SortProblem {
            outer_numel: 1,
            sort_extent: MAX_SORT_EXTENT + 1,
            value_bytes: 4,
            index_bytes: 4,
            stable: false,
            descending: false,
        };
        assert!(matches!(
            select_blueprint(&nv32, &p_huge),
            Err(SortError::ExtentExceeded { .. })
        ));

        // Keep launch signature typechecked.
        let _ = launch_sort::<F32I32Sort> as fn(_, _, _, F32I32SortArgLaunch) -> _;
    }
}
