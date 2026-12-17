use cubecl_core::ir::{
    attributes::{BoolAttr, ComplexAttr, FloatAttr, IndexAttr, ZeroAttr},
    types::{barrier::BarrierTokenType, scalar::Complex32Type},
    verify_attr_succ,
};
use pliron::{
    attribute::{AttrObj, attr_cast},
    builtin::{attributes::IntegerAttr, ops::ConstantOp},
    common_traits::Named,
    context::Context,
    derive::{attr_interface, attr_interface_impl},
    identifier::Identifier,
    r#type::{TypeHandle, Typed},
    value::Value,
};

use crate::shared::{
    shared_op_with_out,
    ty::{TypeExtCPP, TypedExtCPP},
};
use crate::target::{CtxTarget, Target};

pub trait CppValue {
    fn name(&self, ctx: &Context) -> Identifier;
    fn fmt_left(&self, ctx: &Context) -> String;
}

impl CppValue for Value {
    fn name(&self, ctx: &Context) -> Identifier {
        self.unique_name(ctx)
    }

    fn fmt_left(&self, ctx: &Context) -> String {
        let ty = self.get_type(ctx).deref(ctx);
        let name = self.name(ctx);
        // C++ has weird semantics so this needs to be mutable for use with `std::move`.
        // `std::move` preserves constness for the moved value, and the API requires
        // a non-const `BarrierToken&&`.
        if ty.is::<BarrierTokenType>() {
            format!("{} {}", ty.to_cpp(ctx), name)
        } else {
            format!("{} const {}", ty.to_cpp(ctx), name)
        }
    }
}

#[attr_interface]
pub trait CppConstantAttr {
    verify_attr_succ!();
    fn as_f64(&self, ctx: &Context) -> f64;
    fn to_cpp(&self, ctx: &Context) -> String;
}

#[attr_interface_impl]
impl CppConstantAttr for IndexAttr {
    fn as_f64(&self, _ctx: &Context) -> f64 {
        self.0 as f64
    }
    fn to_cpp(&self, _ctx: &Context) -> String {
        format!("{}", self.0)
    }
}

#[attr_interface_impl]
impl CppConstantAttr for IntegerAttr {
    fn as_f64(&self, _ctx: &Context) -> f64 {
        self.value().to_i128() as f64
    }
    fn to_cpp(&self, ctx: &Context) -> String {
        let is_signed = self.get_type().deref(ctx).is_signed();
        self.value().to_string_decimal(is_signed)
    }
}

#[attr_interface_impl]
impl CppConstantAttr for FloatAttr {
    fn as_f64(&self, ctx: &Context) -> f64 {
        self.float_type(ctx).value_to_f64(self.val)
    }
    fn to_cpp(&self, ctx: &Context) -> String {
        // I would prefer to print the bits and use `bit_cast` but that's not well-supported. Keep
        // an eye on this to make sure it doesn't cause issues.
        let literal = self.float_type(ctx).value_to_string(self.val);
        // An integral floating value must remain a floating C++ literal. In
        // particular, integer `-0` loses the sign before conversion to float.
        if literal
            .chars()
            .all(|c| c.is_ascii_digit() || c == '-' || c == '+')
        {
            format!("{literal}.0")
        } else {
            literal
        }
    }
}

#[attr_interface_impl]
impl CppConstantAttr for ComplexAttr {
    fn as_f64(&self, ctx: &Context) -> f64 {
        self.float_type(ctx).value_to_f64(self.re)
    }
    fn to_cpp(&self, ctx: &Context) -> String {
        let float_ty = self.float_type(ctx);
        let re = float_ty.value_to_string(self.re);
        let im = float_ty.value_to_string(self.im);
        if self.ty.deref(ctx).is::<Complex32Type>() {
            format!("make_cuFloatComplex({re}, {im})")
        } else {
            format!("make_cuDoubleComplex({re}, {im})")
        }
    }
}

#[attr_interface_impl]
impl CppConstantAttr for BoolAttr {
    fn as_f64(&self, _ctx: &Context) -> f64 {
        self.0 as u8 as f64
    }
    fn to_cpp(&self, _ctx: &Context) -> String {
        self.0.to_string()
    }
}

#[attr_interface_impl]
impl CppConstantAttr for ZeroAttr {
    fn as_f64(&self, _ctx: &Context) -> f64 {
        0.0
    }
    fn to_cpp(&self, _ctx: &Context) -> String {
        "{}".to_string()
    }
}

shared_op_with_out!(ConstantOp, |op, ctx| {
    let attr = op.get_attr_builtin_constant_value(ctx).unwrap();
    format_const(ctx, &attr, op.get_result(ctx).get_type(ctx))
});

pub(crate) fn format_const(ctx: &Context, value: &AttrObj, ty: TypeHandle) -> String {
    let const_attr = attr_cast::<dyn CppConstantAttr>(&**value).expect("Should be constant attr");
    if let Some(attr) = value.downcast_ref::<FloatAttr>() {
        let val = attr.float_type(ctx).value_to_f64(attr.val);
        // minifloats are represented as raw bits, so use special handling
        if ty.is_fp8_fp6_fp4(ctx) {
            return format!("{}", attr.val.to_bits());
        }
        let literal = if val.is_nan() {
            "(0.0f/0.0f)".into()
        } else if val.is_infinite() && val.is_sign_positive() {
            "(1.0f/0.0f)".into()
        } else if val.is_infinite() {
            "(-1.0f/0.0f)".into()
        } else {
            attr.to_cpp(ctx)
        };
        // MSL's `bfloat` converts from `float` only explicitly.
        match ctx.target() == Target::Metal && ty.is_bf16(ctx) {
            true => format!("bfloat({literal})"),
            false => literal,
        }
    } else {
        const_attr.to_cpp(ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{shared::operation::OpToCPP, target::Shared};
    use cubecl_core::ir::{ConstantValue, ElemType, FloatKind};
    use pliron::{attribute::boxed_attr_cast, builtin::ops::ConstantOp};

    fn metal_constant(value: f64, kind: FloatKind) -> String {
        let mut ctx = Context::new();
        ctx.set_target(Target::Metal);
        let attr = ConstantValue::Float(value).as_attribute(&ctx, ElemType::Float(kind));
        let op = ConstantOp::new(&mut ctx, boxed_attr_cast(attr).unwrap());
        let msl = OpToCPP::<Shared>::to_cpp(&op, &ctx);
        msl.split_once(" = ").unwrap().1.to_string()
    }

    /// A bf16 literal compiles in MSL only as an explicit conversion from `float`, NaN included.
    #[test]
    fn a_metal_bf16_literal_converts_explicitly() {
        assert_eq!(metal_constant(0.5, FloatKind::BF16), "bfloat(0.5);\n");
        assert_eq!(
            metal_constant(f64::NAN, FloatKind::BF16),
            "bfloat((0.0f/0.0f));\n"
        );
        assert_eq!(metal_constant(0.5, FloatKind::F16), "0.5;\n");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn fp8_nan_decode_and_decode_encode_chains_avoid_sign_erasing_nan_literal() {
        use crate::{shared::CppCompiler, target::Cuda};
        use cubecl_core::{
            Compiler,
            compute::KernelBuilder,
            ir::{
                AddressType, Builtin,
                dialect::{
                    branch::ReturnOp,
                    general::{FpCastOp, ReadBuiltinOp},
                    memory::{IndexOp, StoreOp},
                },
                settings::{Dim3, ExecutionMode, KernelSettings},
                types::{
                    FloatOverflowPolicy, Fp8Format,
                    scalar::{Float8E4M3Type, Float32Type, IndexType},
                },
            },
        };
        use pliron::op::Op;

        let mut b = KernelBuilder::new(KernelSettings::new(
            Dim3::new_1d(32),
            ExecutionMode::Unchecked,
            AddressType::U32,
        ));
        let f32_ty = Float32Type::get(b.ctx()).to_handle();
        let e4m3_ty = Float8E4M3Type::get(b.ctx()).to_handle();
        let idx_ty = IndexType::get(b.ctx()).to_handle();
        let out_pnan_f32 = b.buffer(f32_ty);
        let out_nnan_f32 = b.buffer(f32_ty);
        let out_pnan_e4m3 = b.buffer(e4m3_ty);
        let out_nnan_e4m3 = b.buffer(e4m3_ty);

        let tid =
            b.register_with_result(&ReadBuiltinOp::new(b.ctx_mut(), idx_ty, Builtin::UnitPosX));
        let pnan_attr = FloatAttr::from_fp8_bits(b.ctx(), Fp8Format::E5M2, 0x7e).unwrap();
        let nnan_attr = FloatAttr::from_fp8_bits(b.ctx(), Fp8Format::E5M2, 0xfe).unwrap();
        let c_pnan = b.register_with_result(&ConstantOp::new(b.ctx_mut(), Box::new(pnan_attr)));
        let c_nnan = b.register_with_result(&ConstantOp::new(b.ctx_mut(), Box::new(nnan_attr)));

        let dec_p = b.register_with_result(&FpCastOp::new(
            b.ctx_mut(),
            f32_ty,
            c_pnan,
            FloatOverflowPolicy::DecodePreserve,
        ));
        let dec_n = b.register_with_result(&FpCastOp::new(
            b.ctx_mut(),
            f32_ty,
            c_nnan,
            FloatOverflowPolicy::DecodePreserve,
        ));
        let reenc_p = b.register_with_result(&FpCastOp::new(
            b.ctx_mut(),
            e4m3_ty,
            dec_p,
            FloatOverflowPolicy::SaturateFinite,
        ));
        let reenc_n = b.register_with_result(&FpCastOp::new(
            b.ctx_mut(),
            e4m3_ty,
            dec_n,
            FloatOverflowPolicy::SaturateFinite,
        ));

        let p0 = b.register_with_result(&IndexOp::new(b.ctx_mut(), out_pnan_f32, tid, None));
        let p1 = b.register_with_result(&IndexOp::new(b.ctx_mut(), out_nnan_f32, tid, None));
        let p2 = b.register_with_result(&IndexOp::new(b.ctx_mut(), out_pnan_e4m3, tid, None));
        let p3 = b.register_with_result(&IndexOp::new(b.ctx_mut(), out_nnan_e4m3, tid, None));
        b.register(&StoreOp::new(b.ctx_mut(), p0, dec_p));
        b.register(&StoreOp::new(b.ctx_mut(), p1, dec_n));
        b.register(&StoreOp::new(b.ctx_mut(), p2, reenc_p));
        b.register(&StoreOp::new(b.ctx_mut(), p3, reenc_n));
        b.register(&ReturnOp::new(b.ctx_mut()));

        let def = b.build();
        let entry_func = def.body.state().entry_func;
        // Run SCCPPass explicitly before CppCompiler to confirm NaN decodes do not fold into
        // sign-erasing `(0.0f/0.0f)` literals even when constant propagation runs before lowering.
        {
            let mut analyses = pliron::pass::AnalysisManager::default();
            pliron::pass::Pass::run(
                &mut cubecl_opt::passes::sccp::SCCPPass,
                entry_func.get_operation(),
                def.body.ctx_mut(),
                &mut analyses,
            )
            .expect("SCCPPass should succeed");
        }

        let compiled = CppCompiler::<Cuda>::default()
            .compile(def, &Default::default())
            .expect("CUDA compilation should succeed");
        assert!(
            !compiled.source.contains("(0.0f/0.0f)"),
            "FP8 NaN decode / decode-encode chain must not emit sign-erasing (0.0f/0.0f):\n{}",
            compiled.source
        );
    }
}
