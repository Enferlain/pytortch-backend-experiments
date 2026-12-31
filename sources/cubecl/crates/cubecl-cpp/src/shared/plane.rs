use cubecl_core::{
    self as cubecl,
    ir::{dialect::plane, prelude::*},
    prelude::*,
};

use cubecl_core::prelude::polyfills::plane::{
    OpAdd, OpMax, OpMin, OpMul, plane_reduce, plane_reduce_exclusive, plane_reduce_inclusive,
};

use crate::{
    shared::{
        convert::promotes_int, lowering::LowerOp, packable, shared_op_with_out, unroll::unrolling,
    },
    target::{CtxTarget, Target},
};

define_scalar!(T);
define_size!(S);

macro_rules! lower_unop {
    ($ty: ty, $reduce: ident, $op: ty $(,$args: expr)*) => {
        #[op_interface_impl]
        impl LowerOp for $ty {
            fn should_lower(&self, ctx: &Context) -> bool {
                ctx.target() != Target::Metal
            }
            fn lower(&self, scope: &Scope) -> Vec<Value> {
                let input = self.input(scope.ctx());
                scope.register_value_type::<T, S>(input);
                vec![$reduce::expand::<T, S, $op>(scope, input.into(), $($args),*).read_value(scope)]
            }
        }
    };
}

lower_unop!(plane::ISumOp, plane_reduce, OpAdd);
lower_unop!(plane::FSumOp, plane_reduce, OpAdd);
lower_unop!(plane::IProdOp, plane_reduce, OpMul);
lower_unop!(plane::FProdOp, plane_reduce, OpMul);
lower_unop!(plane::SMinOp, plane_reduce, OpMin);
lower_unop!(plane::UMinOp, plane_reduce, OpMin);
lower_unop!(plane::FMinOp, plane_reduce, OpMin);
lower_unop!(plane::SMaxOp, plane_reduce, OpMax);
lower_unop!(plane::UMaxOp, plane_reduce, OpMax);
lower_unop!(plane::FMaxOp, plane_reduce, OpMax);

lower_unop!(plane::InclusiveISumOp, plane_reduce_inclusive, OpAdd);
lower_unop!(plane::InclusiveFSumOp, plane_reduce_inclusive, OpAdd);
lower_unop!(plane::InclusiveIProdOp, plane_reduce_inclusive, OpMul);
lower_unop!(plane::InclusiveFProdOp, plane_reduce_inclusive, OpMul);

lower_unop!(plane::ExclusiveISumOp, plane_reduce_exclusive, OpAdd, 0);
lower_unop!(plane::ExclusiveFSumOp, plane_reduce_exclusive, OpAdd, 0);
lower_unop!(plane::ExclusiveIProdOp, plane_reduce_exclusive, OpMul, 1);
lower_unop!(plane::ExclusiveFProdOp, plane_reduce_exclusive, OpMul, 1);

unrolling!(plane::BroadcastOp);
packable!(plane::BroadcastOp);
promotes_int!(plane::BroadcastOp);

unrolling!(plane::ShuffleOp);
packable!(plane::ShuffleOp);
promotes_int!(plane::ShuffleOp);

unrolling!(plane::ShuffleXorOp);
packable!(plane::ShuffleXorOp);
promotes_int!(plane::ShuffleXorOp);

unrolling!(plane::ShuffleUpOp);
packable!(plane::ShuffleUpOp);
promotes_int!(plane::ShuffleUpOp);

unrolling!(plane::ShuffleDownOp);
packable!(plane::ShuffleDownOp);
promotes_int!(plane::ShuffleDownOp);

unrolling!(plane::AllOp);
unrolling!(plane::AnyOp);

#[cube_op(name = "cpp.activemask")]
#[result_ty(argument)]
struct ActiveMask {}
shared_op_with_out!(ActiveMask, |_, _| "__activemask()".into());

#[cube]
fn activemask<T: Int>() -> T {
    intrinsic!(|scope| {
        let mask = ActiveMask::new(scope.ctx_mut(), T::__expand_as_type(scope));
        scope.register_with_result(&mask).into()
    })
}

// Lowest active lane, requires a generic because HIP uses u64 and CUDA uses u32 for `__activemask()`
#[cube]
pub fn elect<T: Int>() -> bool {
    u32::cast_from(activemask::<T>().trailing_zeros()) == UNIT_POS_PLANE
}

#[cfg(all(test, any(feature = "cuda", feature = "hip")))]
mod tests {
    use super::*;
    use crate::shared::{CompilationOptions, CppCompiler};
    use cubecl_core::ir::{
        DeviceIdentity, HardwareProperties, MemoryDeviceProperties, features::Features,
    };
    use cubecl_runtime::{compiler::Compiler, kernel::CubeKernel};
    use std::sync::Arc;

    #[cube(launch)]
    fn plane_shuffles<T: Int>(input: &[T], out: &mut [T]) {
        let idx = UNIT_POS as usize;
        let v = input[idx];
        let a = plane_broadcast(v, 0u32);
        let b = plane_shuffle(a, 1u32);
        let c = plane_shuffle_xor(b, 1u32);
        let d = plane_shuffle_up(c, 1u32);
        let e = plane_shuffle_down(d, 1u32);
        out[idx] = e;
    }

    fn properties() -> Arc<DeviceProperties> {
        Arc::new(DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            HardwareProperties {
                load_width: 128,
                vector_register_count: None,
                max_unit_register_count: None,
                plane_size_min: 32,
                plane_size_max: 32,
                max_bindings: 32,
                max_shared_memory_size: 65536,
                max_cube_count: (u32::MAX, u16::MAX as u32, u16::MAX as u32),
                max_units_per_cube: 1024,
                max_cube_dim: (1024, 1024, 1024),
                num_streaming_multiprocessors: None,
                num_tensor_cores: None,
                min_tensor_cores_dim: None,
                num_cpu_cores: None,
                num_cpu_physical_cores: None,
                last_level_cache_size: None,
                max_vector_size: VectorSize::MAX,
                cube_mma_reserved_shared_memory: 0,
                max_registers_per_sm: None,
                max_registers_per_cube: None,
                register_alloc_granularity: None,
                max_shared_memory_per_sm: None,
                max_cubes_per_sm: None,
                max_units_per_sm: None,
            },
            cubecl_core::profile::TimingMethod::Device,
            DeviceIdentity {
                name: "offline".to_string(),
                fingerprint: "offline".to_string(),
                physical: None,
            },
        ))
    }

    fn settings() -> KernelSettings {
        KernelSettings::new(
            *CubeDim::new_1d(32),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
    }

    fn buf() -> BufferCompilationArg {
        BufferCompilationArg { inplace: None }
    }

    #[cfg(feature = "cuda")]
    fn compile_cuda(kernel: impl CubeKernel) -> String {
        CppCompiler::<crate::target::Cuda>::default()
            .compile(kernel.define(), &CompilationOptions::default())
            .expect("cuda kernel should compile")
            .source
    }

    #[cfg(feature = "hip")]
    fn compile_hip(kernel: impl CubeKernel) -> String {
        CppCompiler::<crate::target::Hip>::default()
            .compile(kernel.define(), &CompilationOptions::default())
            .expect("hip kernel should compile")
            .source
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn small_int_plane_shuffles_promote_to_32bit_on_cuda() {
        for (cpp, promoted_ty, narrow_ty) in [
            (
                compile_cuda(plane_shuffles::PlaneShuffles::<i8>::new(
                    settings(),
                    properties(),
                    Arc::new(TargetProperties::default()),
                    buf(),
                    buf(),
                )),
                "int32_t const",
                "int8",
            ),
            (
                compile_cuda(plane_shuffles::PlaneShuffles::<i16>::new(
                    settings(),
                    properties(),
                    Arc::new(TargetProperties::default()),
                    buf(),
                    buf(),
                )),
                "int32_t const",
                "int16",
            ),
            (
                compile_cuda(plane_shuffles::PlaneShuffles::<u8>::new(
                    settings(),
                    properties(),
                    Arc::new(TargetProperties::default()),
                    buf(),
                    buf(),
                )),
                "uint32_t const",
                "uint8",
            ),
        ] {
            for call in [
                "__shfl_sync(",
                "__shfl_xor_sync(",
                "__shfl_up_sync(",
                "__shfl_down_sync(",
            ] {
                assert!(
                    cpp.contains(call),
                    "expected {call} in CUDA output for {narrow_ty}:\n{cpp}"
                );
            }
            for line in cpp.lines().filter(|l| l.contains("__shfl_")) {
                assert!(
                    line.contains(promoted_ty),
                    "expected promoted `{promoted_ty}` result for `{narrow_ty}` shuffle, got:\n{line}\nfull:\n{cpp}"
                );
            }
        }
    }

    #[cfg(feature = "hip")]
    #[test]
    fn small_int_plane_shuffles_promote_to_32bit_on_hip() {
        for (cpp, promoted_ty, narrow_ty) in [
            (
                compile_hip(plane_shuffles::PlaneShuffles::<i8>::new(
                    settings(),
                    properties(),
                    Arc::new(TargetProperties::default()),
                    buf(),
                    buf(),
                )),
                "int32_t const",
                "int8",
            ),
            (
                compile_hip(plane_shuffles::PlaneShuffles::<i16>::new(
                    settings(),
                    properties(),
                    Arc::new(TargetProperties::default()),
                    buf(),
                    buf(),
                )),
                "int32_t const",
                "int16",
            ),
            (
                compile_hip(plane_shuffles::PlaneShuffles::<u8>::new(
                    settings(),
                    properties(),
                    Arc::new(TargetProperties::default()),
                    buf(),
                    buf(),
                )),
                "uint32_t const",
                "uint8",
            ),
        ] {
            for call in ["__shfl(", "__shfl_xor(", "__shfl_up(", "__shfl_down("] {
                assert!(
                    cpp.contains(call),
                    "expected {call} in HIP output for {narrow_ty}:\n{cpp}"
                );
            }
            for line in cpp.lines().filter(|l| l.contains("__shfl")) {
                assert!(
                    line.contains(promoted_ty),
                    "expected promoted `{promoted_ty}` result for `{narrow_ty}` shuffle, got:\n{line}\nfull:\n{cpp}"
                );
            }
        }
    }
}
