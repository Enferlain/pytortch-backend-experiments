use cubecl_core::{
    self as cubecl,
    ir::{
        dialect::{
            atomic::*,
            synchronization::{MemoryOrder, SyncScope},
        },
        interfaces::TypedExt,
        prelude::*,
    },
    prelude::*,
};
use num_traits::One;
use pliron::{context::Ptr, operation::Operation};

use crate::{
    shared::{
        CppValue, lowering::LowerOp, scoped_block, shared_op, shared_op_with_out, ty::TypeExtCPP,
    },
    target::{CtxTarget, Target},
};

/// The CUDA and HIP function `name` for the atomic `op`: its `_system` variant when the atomic
/// synchronizes at system scope, which reaches the host and peer devices.
pub(crate) fn scoped_name(ctx: &Context, op: Ptr<Operation>, name: &str) -> String {
    match atomic_scope(ctx, op) {
        SyncScope::System => format!("{name}_system"),
        _ => name.into(),
    }
}

/// Refuse a system-scope atomic on a 16-byte value: no `_system` variant takes one.
fn wide_device_scope_only(ctx: &Context, op: Ptr<Operation>) {
    assert!(
        atomic_scope(ctx, op) != SyncScope::System,
        "no system-scope atomic exists for a 16-byte value"
    );
}

#[cube]
fn atomic_i_sub<T: Numeric + CubeNot, N: Size>(
    ptr: Atomic<Vector<T, N>>,
    value: Vector<T, N>,
    #[comptime] sync: SyncScope,
) -> Vector<T, N> {
    ptr.fetch_add_at(!value + Vector::one(), sync)
}

#[cube]
fn atomic_f_sub<T: Numeric + CubeNeg, N: Size>(
    ptr: Atomic<Vector<T, N>>,
    value: Vector<T, N>,
    #[comptime] sync: SyncScope,
) -> Vector<T, N> {
    ptr.fetch_add_at(-value, sync)
}

#[cube]
fn atomic_store<T: Numeric + CubeNeg, N: Size>(
    ptr: Atomic<Vector<T, N>>,
    value: Vector<T, N>,
    #[comptime] sync: SyncScope,
) {
    ptr.exchange_at(value, sync);
}

fn cuda_ptx_scope(scope: SyncScope) -> &'static str {
    match scope {
        SyncScope::Unit | SyncScope::Plane | SyncScope::Cube => "cta",
        SyncScope::Device => "gpu",
        SyncScope::System => "sys",
    }
}

fn hip_memory_scope(scope: SyncScope) -> &'static str {
    match scope {
        SyncScope::Unit | SyncScope::Plane | SyncScope::Cube => "__HIP_MEMORY_SCOPE_WORKGROUP",
        SyncScope::Device => "__HIP_MEMORY_SCOPE_AGENT",
        SyncScope::System => "__HIP_MEMORY_SCOPE_SYSTEM",
    }
}

/// Whether a store of the atomic `op` is a plain volatile store rather than an exchange: on CUDA,
/// for the one- and two-byte values `atomicExch` has no overload for. PTX gives `st.volatile` the
/// semantics of `st.relaxed.sys`, the same rule the atomic load relies on.
fn stores_volatile(ctx: &Context, op: &AtomicStoreOp) -> bool {
    ctx.target() == Target::Cuda && op.value(ctx).get_type(ctx).size(ctx) <= 2
}

shared_op!(AtomicStoreOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let size = op.value(ctx).get_type(ctx).size(ctx);
    if let Some(order) = atomic_order(ctx, op.get_operation()) {
        assert!(
            matches!(order, MemoryOrder::Release | MemoryOrder::AcqRel),
            "ordered atomic store requires Release or AcqRel, got {order:?}"
        );
        let scope = atomic_scope(ctx, op.get_operation());
        let (uint_ty, ptx_ty, ptx_reg) = match size {
            4 => ("uint32_t", "u32", "r"),
            8 => ("uint64_t", "u64", "l"),
            other => panic!("ordered atomic store supports 4- or 8-byte values, got {other}"),
        };
        return match ctx.target() {
            Target::Cuda => {
                let ptx_scope = cuda_ptx_scope(scope);
                format!(
                    "{{ const auto _ord_in = {value}; const {uint_ty} _ord_val = reinterpret_cast<const {uint_ty}&>(_ord_in); \
                     asm volatile(\"st.release.{ptx_scope}.{ptx_ty} [%0], %1;\" :: \"l\"({ptr}), \"{ptx_reg}\"(_ord_val) : \"memory\"); }}\n"
                )
            }
            Target::Hip => {
                let hip_scope = hip_memory_scope(scope);
                format!(
                    "{{ const auto _ord_in = {value}; __hip_atomic_store(reinterpret_cast<{uint_ty}*>({ptr}), \
                     reinterpret_cast<const {uint_ty}&>(_ord_in), __ATOMIC_RELEASE, {hip_scope}); }}\n"
                )
            }
            other => panic!("ordered atomic store is unsupported on target {other:?}"),
        };
    }
    let uint_ty = match size {
        1 => "uint8_t",
        2 => "uint16_t",
        _ => unreachable!("only a one- or two-byte store is left unlowered"),
    };
    format!(
        "*reinterpret_cast<volatile {uint_ty}*>({ptr}) = reinterpret_cast<const {uint_ty}&>({value});\n"
    )
});

// The rewrites below build other atomics, which synchronize at the scope the original asked for.

#[op_interface_impl]
impl LowerOp for AtomicStoreOp {
    fn should_lower(&self, ctx: &Context) -> bool {
        atomic_order(ctx, self.get_operation()).is_none() && !stores_volatile(ctx, self)
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        define_scalar!(T);
        define_size!(S);
        let ptr = self.ptr(scope.ctx());
        let value = self.value(scope.ctx());
        let sync = atomic_scope(scope.ctx(), self.get_operation());
        scope.register_value_type::<T, S>(value);
        atomic_store::expand::<T, S>(scope, ptr.into(), value.into(), sync);
        vec![]
    }
}

macro_rules! lower_atomic_sub {
    ($ty: ty, $name: ident) => {
        #[op_interface_impl]
        impl LowerOp for $ty {
            fn should_lower(&self, ctx: &Context) -> bool {
                ctx.target() != Target::Metal
            }

            fn lower(&self, scope: &Scope) -> Vec<Value> {
                define_scalar!(T);
                define_size!(S);
                let ptr = self.ptr(scope.ctx());
                let value = self.value(scope.ctx());
                let sync = atomic_scope(scope.ctx(), self.get_operation());
                scope.register_value_type::<T, S>(value);
                vec![$name::expand::<T, S>(scope, ptr.into(), value.into(), sync).read_value(scope)]
            }
        }
    };
}

lower_atomic_sub!(AtomicISubOp, atomic_i_sub);
lower_atomic_sub!(AtomicFSubOp, atomic_f_sub);

shared_op_with_out!(AtomicLoadOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let out_ty = op.get_result(ctx).get_type(ctx);
    let size = out_ty.size(ctx);
    if let Some(order) = atomic_order(ctx, op.get_operation()) {
        assert!(
            matches!(order, MemoryOrder::Acquire | MemoryOrder::AcqRel),
            "ordered atomic load requires Acquire or AcqRel, got {order:?}"
        );
        let scope = atomic_scope(ctx, op.get_operation());
        let (uint_ty, ptx_ty, ptx_reg) = match size {
            4 => ("uint32_t", "u32", "r"),
            8 => ("uint64_t", "u64", "l"),
            other => panic!("ordered atomic load supports 4- or 8-byte values, got {other}"),
        };
        return match ctx.target() {
            Target::Cuda => {
                let ptx_scope = cuda_ptx_scope(scope);
                scoped_block! {
                    format!("{uint_ty} tmp;")
                    format!("asm volatile(\"ld.acquire.{ptx_scope}.{ptx_ty} %0, [%1];\" : \"={ptx_reg}\"(tmp) : \"l\"({ptr}) : \"memory\");")
                    format!("return reinterpret_cast<const {}&>(tmp);", out_ty.to_cpp(ctx))
                }
            }
            Target::Hip => {
                let hip_scope = hip_memory_scope(scope);
                scoped_block! {
                    format!("const {uint_ty} tmp = __hip_atomic_load(reinterpret_cast<{uint_ty} const*>({ptr}), __ATOMIC_ACQUIRE, {hip_scope});")
                    format!("return reinterpret_cast<const {}&>(tmp);", out_ty.to_cpp(ctx))
                }
            }
            other => panic!("ordered atomic load is unsupported on target {other:?}"),
        };
    }
    let uint_ty = match size {
        1 => "uint8_t",
        2 => "uint16_t",
        4 => "uint32_t",
        8 => "uint64_t",
        16 => {
            wide_device_scope_only(ctx, op.get_operation());
            return scoped_block! {
                format!("{} tmp;", out_ty.to_cpp(ctx))
                format!("__nv_atomic_load({ptr}, &tmp, __NV_ATOMIC_RELAXED);")
                "return tmp;"
            };
        }
        _ => unreachable!(),
    };
    // A volatile load is relaxed at system scope on CUDA (PTX gives `ld.volatile` the semantics
    // of `ld.relaxed.sys`). HIP makes no such promise, so a system-scope load says so.
    if ctx.target() == Target::Hip && atomic_scope(ctx, op.get_operation()) == SyncScope::System {
        return scoped_block! {
            format!("const {uint_ty} tmp = __hip_atomic_load(reinterpret_cast<{uint_ty} const*>({ptr}), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);")
            format!("return reinterpret_cast<const {}&>(tmp);", out_ty.to_cpp(ctx))
        };
    }
    scoped_block! {
        format!("volatile {uint_ty} const* tmp = reinterpret_cast<volatile {uint_ty} const*>({ptr});")
        format!("const {uint_ty} tmp_2 = *tmp;")
        format!("return reinterpret_cast<const {}&>(tmp_2);", out_ty.to_cpp(ctx))
    }
});

shared_op_with_out!(AtomicExchangeOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let out_ty = op.get_result(ctx).get_type(ctx);
    let uint_ty = match out_ty.size(ctx) {
        1 => "uint8_t",
        2 => "uint16_t",
        4 => "uint32_t",
        8 => "uint64_t",
        16 => {
            wide_device_scope_only(ctx, op.get_operation());
            return format!("atomicExch({ptr}, {value})");
        }
        _ => unreachable!(),
    };
    let exch = scoped_name(ctx, op.get_operation(), "atomicExch");
    let ptr = format!("reinterpret_cast<{uint_ty}*>({ptr})");
    let value = format!("reinterpret_cast<const {uint_ty}&>({value})");
    scoped_block! {
        format!("const {uint_ty} tmp = {exch}({ptr}, {value});")
        format!("return reinterpret_cast<const {}&>(tmp);", out_ty.to_cpp(ctx))
    }
});

shared_op_with_out!(AtomicCompareExchangeWeakOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let cmp = op.cmp(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let out_ty = op.get_result(ctx).get_type(ctx);
    let uint_ty = match out_ty.size(ctx) {
        1 => "uint8_t",
        2 => "uint16_t",
        4 => "uint32_t",
        8 => "uint64_t",
        16 => {
            wide_device_scope_only(ctx, op.get_operation());
            return format!("atomicCAS({ptr}, {cmp}, {value})");
        }
        _ => unreachable!(),
    };
    let cas = scoped_name(ctx, op.get_operation(), "atomicCAS");
    let ptr = format!("reinterpret_cast<{uint_ty}*>({ptr})");
    let cmp = format!("reinterpret_cast<const {uint_ty}&>({cmp})");
    let value = format!("reinterpret_cast<const {uint_ty}&>({value})");
    scoped_block! {
        format!("const {uint_ty} tmp = {cas}({ptr}, {cmp}, {value});")
        format!("return reinterpret_cast<const {}&>(tmp);", out_ty.to_cpp(ctx))
    }
});

shared_op_with_out!(AtomicSMinOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let name = scoped_name(ctx, op.get_operation(), "atomicMin");
    format!("{name}({ptr}, {value})")
});
shared_op_with_out!(AtomicUMinOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let name = scoped_name(ctx, op.get_operation(), "atomicMin");
    format!("{name}({ptr}, {value})")
});
shared_op_with_out!(AtomicFMinOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let name = scoped_name(ctx, op.get_operation(), "atomicMin");
    format!("{name}({ptr}, {value})")
});

shared_op_with_out!(AtomicSMaxOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let name = scoped_name(ctx, op.get_operation(), "atomicMax");
    format!("{name}({ptr}, {value})")
});
shared_op_with_out!(AtomicUMaxOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let name = scoped_name(ctx, op.get_operation(), "atomicMax");
    format!("{name}({ptr}, {value})")
});
shared_op_with_out!(AtomicFMaxOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let name = scoped_name(ctx, op.get_operation(), "atomicMax");
    format!("{name}({ptr}, {value})")
});

shared_op_with_out!(AtomicAndOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let name = scoped_name(ctx, op.get_operation(), "atomicAnd");
    format!("{name}({ptr}, {value})")
});

shared_op_with_out!(AtomicOrOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let name = scoped_name(ctx, op.get_operation(), "atomicOr");
    format!("{name}({ptr}, {value})")
});

shared_op_with_out!(AtomicXorOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let name = scoped_name(ctx, op.get_operation(), "atomicXor");
    format!("{name}({ptr}, {value})")
});

#[cfg(all(test, any(feature = "cuda", feature = "hip")))]
mod tests {
    use crate::shared::{CompilationOptions, CppCompiler};
    #[cfg(feature = "cuda")]
    use crate::target::Cuda;
    #[cfg(feature = "hip")]
    use crate::target::Hip;
    use cubecl_core::{
        self as cubecl, Compiler,
        compute::KernelBuilder,
        ir::{
            AddressType,
            settings::{Dim3, ExecutionMode, KernelSettings},
        },
        prelude::*,
    };
    use half::f16;

    /// A unit's index stored into a 16-bit float atomic.
    #[cube]
    fn store_half() {
        let cells = Shared::<[Atomic<f16>]>::new_slice(32usize);
        cells[UNIT_POS as usize].store(f16::cast_from(UNIT_POS));
    }

    fn store_half_kernel() -> KernelDefinition {
        let builder = KernelBuilder::new(KernelSettings::new(
            Dim3::new_1d(32),
            ExecutionMode::Checked,
            AddressType::U32,
        ));
        store_half::expand(&builder.scope);
        builder.build()
    }

    /// CUDA has no `atomicExch` for two bytes, so a 16-bit atomic store is a volatile store.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_16_bit_atomic_store_on_cuda_is_a_volatile_store() {
        let source = CppCompiler::<Cuda>::default()
            .compile(store_half_kernel(), &CompilationOptions::default())
            .unwrap()
            .to_string();
        assert!(
            source.contains("reinterpret_cast<volatile uint16_t*>"),
            "{source}"
        );
        assert!(!source.contains("atomicExch"), "{source}");
    }

    /// HIP keeps the exchange, whose 16-bit overload it has.
    #[cfg(feature = "hip")]
    #[test]
    fn a_16_bit_atomic_store_on_hip_is_an_exchange() {
        let source = CppCompiler::<Hip>::default()
            .compile(store_half_kernel(), &CompilationOptions::default())
            .unwrap()
            .to_string();
        assert!(source.contains("atomicExch"), "{source}");
    }

    #[cube]
    fn ordered_u64_pair() {
        let buf = Shared::<[Atomic<u64>]>::new_slice(4usize);
        let mut out = Shared::<[u64]>::new_slice(4usize);
        buf[0usize].store_ordered(
            42u64,
            comptime![MemoryOrder::Release],
            comptime![SyncScope::Device],
        );
        let v = buf[0usize].load_ordered(
            comptime![MemoryOrder::Acquire],
            comptime![SyncScope::Device],
        );
        out[0usize] = v;
    }

    fn ordered_u64_kernel() -> KernelDefinition {
        let builder = KernelBuilder::new(KernelSettings::new(
            Dim3::new_1d(32),
            ExecutionMode::Checked,
            AddressType::U32,
        ));
        ordered_u64_pair::expand(&builder.scope);
        builder.build()
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn ordered_u64_atomic_emits_device_release_acquire_ptx_on_cuda() {
        let source = CppCompiler::<Cuda>::default()
            .compile(ordered_u64_kernel(), &CompilationOptions::default())
            .unwrap()
            .to_string();
        assert!(source.contains("st.release.gpu.u64"), "{source}");
        assert!(source.contains("ld.acquire.gpu.u64"), "{source}");
    }

    #[cfg(feature = "hip")]
    #[test]
    fn ordered_u64_atomic_emits_agent_release_acquire_on_hip() {
        let source = CppCompiler::<Hip>::default()
            .compile(ordered_u64_kernel(), &CompilationOptions::default())
            .unwrap()
            .to_string();
        assert!(
            source.contains("__hip_atomic_store")
                && source.contains("__ATOMIC_RELEASE")
                && source.contains("__HIP_MEMORY_SCOPE_AGENT"),
            "{source}"
        );
        assert!(
            source.contains("__hip_atomic_load")
                && source.contains("__ATOMIC_ACQUIRE")
                && source.contains("__HIP_MEMORY_SCOPE_AGENT"),
            "{source}"
        );
    }
}
