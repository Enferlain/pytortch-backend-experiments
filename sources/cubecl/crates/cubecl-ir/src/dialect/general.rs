use core::cell::Ref;

use alloc::string::{String, ToString};

use cubecl_macros_internal::{const_eval, cube_op, simplify};
use derive_more::From;
use derive_new::new;
use pliron::{
    attribute::AttrObj,
    builtin::{
        attributes::{IntegerAttr, StringAttr, TypeAttr},
        types::IntegerType,
    },
    derive::pliron_attr,
    opts::constants::ConstFoldInterface,
    printable::Printable,
    r#type::type_cast,
    verify_err,
};
use smallvec::{SmallVec, smallvec};
use thiserror::Error;

use crate::{
    Builtin, CanMaterialize, Commutative, ConstantValue, ElemType, FloatKind, HasSideEffects,
    IntKind, NoMemoryEffect, PropagatesUniformity, Pure, UIntKind,
    attributes::{BoolAttr, FloatAttr, IndexAttr, ZeroAttr},
    dialect::{
        math::{index_attr, int_attr},
        pure_binop, pure_unop,
    },
    interfaces::{
        ScalarType, TriviallyUnrollable, TypedExt,
        aliasing::AliasingOp,
        uniformity::{UniformOpInterface, Uniformity},
    },
    prelude::*,
    types::{FloatOverflowPolicy, Fp8Format, scalar::IndexType},
};

#[derive(Error, Debug)]
pub enum SymbolUserOpVerifyErr {
    #[error("Symbol {0} not found")]
    SymbolNotFound(String),
    #[error("Function {0} should have been builtin.func type")]
    NotFunc(String),
    #[error("Function call has incorrect type: {0}")]
    FuncTypeErr(String),
}

#[cube_op(name = "cube.copy")]
#[result_ty(same_as = value)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct CopyOp {
    pub value: Value,
}

simplify!(CopyOp, {
    |_| Some(self.value(ctx)),
});

#[op_interface_impl]
impl AliasingOp for CopyOp {
    fn source_ptr(&self, ctx: &Context) -> SmallVec<[Value; 4]> {
        smallvec![self.value(ctx)]
    }

    fn dest_ptr(&self, ctx: &Context) -> SmallVec<[Value; 4]> {
        smallvec![self.get_result(ctx)]
    }
}

#[cube_op(name = "cube.poison")]
#[result_ty(argument)]
#[op_traits(Pure, CanMaterialize)]
pub struct PoisonOp {}

pure_binop!("cube.bool_and", BoolAndOp);
Commutative!(BoolAndOp);
const_eval!(BoolAndOp, {
    BoolAttr: |lhs, rhs| lhs && rhs,
    // false && x -> false
    custom: |lhs, _| match lhs?.as_const_val(ctx)? {
        ConstantValue::Bool(false) => BoolAttr::per_lane(ctx, self.get_result(ctx), false),
        _ => None
    },
    // x && false -> false
    custom: |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Bool(false) => BoolAttr::per_lane(ctx, self.get_result(ctx), false),
        _ => None
    }
});
simplify!(BoolAndOp, {
    // true && x -> x
    |lhs, _| match lhs?.as_const_val(ctx)? {
        ConstantValue::Bool(true) => Some(self.rhs(ctx)),
        _ => None,
    },
    // x && true -> x
    |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Bool(true) => Some(self.lhs(ctx)),
        _ => None,
    },
    // x && x -> x
    |_, _| match self.lhs(ctx) == self.rhs(ctx) {
        true => Some(self.lhs(ctx)),
        false => None
    }
});

pure_binop!("cube.bool_or", BoolOrOp);
Commutative!(BoolOrOp);
const_eval!(BoolOrOp, {
    BoolAttr: |lhs, rhs| lhs || rhs,
    // true || x -> true
    custom: |lhs, _| match lhs?.as_const_val(ctx)? {
        ConstantValue::Bool(true) => BoolAttr::per_lane(ctx, self.get_result(ctx), true),
        _ => None
    },
    // x || true -> true
    custom: |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Bool(true) => BoolAttr::per_lane(ctx, self.get_result(ctx), true),
        _ => None
    }
});
simplify!(BoolOrOp, {
    // false || x -> x
    |lhs, _| match lhs?.as_const_val(ctx)? {
        ConstantValue::Bool(false) => Some(self.rhs(ctx)),
        _ => None,
    },
    // false || x -> x
    |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Bool(false) => Some(self.lhs(ctx)),
        _ => None,
    },
    // x || x -> x
    |_, _| match self.lhs(ctx) == self.rhs(ctx) {
        true => Some(self.lhs(ctx)),
        false => None
    }
});

pure_unop!("cube.bool_not", BoolNotOp);
const_eval!(BoolNotOp, {
    BoolAttr: |inp| !inp
});

#[cube_op(name = "cube.cast")]
#[result_ty(argument)]
#[op_interfaces(TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct CastOp {
    pub input: Value,
}
const_eval!(CastOp, {
    custom: |inp| {
        // TF32 uses FP32 storage, but casts require backend-specific rounding.
        // Keep the cast until lowering instead of folding it as an FP32 alias.
        if self.result_type(ctx).scalar_ty(ctx).is_tfloat32(ctx) {
            return None;
        }
        let val = inp?.as_const_val(ctx)?;
        let out_ty = self.get_result(ctx).get_type(ctx).deref(ctx);
        let elem = type_cast::<dyn ScalarType>(&*out_ty)?.elem_type(ctx);
        Some(val.cast_to(elem).as_attribute(ctx, elem))
    }
});
simplify!(CastOp, {
    |_| {
        if self.input(ctx).get_type(ctx) == self.result_type(ctx) {
            Some(self.input(ctx))
        } else {
            None
        }
    }
});

#[pliron_attr(name = "cube.float_overflow", format = "$0", verifier = "succ")]
#[derive(new, From, PartialEq, Eq, Clone, Debug, Hash)]
pub struct FloatOverflowPolicyAttr(pub FloatOverflowPolicy);

#[derive(Error, Debug)]
pub enum FpCastVerifyErr {
    #[error("cube.fp_cast vector size mismatch: input {input} lanes vs result {result} lanes")]
    VectorSizeMismatch { input: usize, result: usize },
    #[error("cube.fp_cast requires scalar or vector-of-scalar types, got {in_ty} -> {out_ty}")]
    NonScalarType { in_ty: String, out_ty: String },
    #[error("cube.fp_cast unsupported scalar element type, got {in_ty} -> {out_ty}")]
    UnsupportedScalarType { in_ty: String, out_ty: String },
    #[error("same-format cube.fp_cast ({ty} -> {ty}) is forbidden; use identity or copy")]
    SameFormat { ty: String },
    #[error("invalid cube.fp_cast combination: {src:?} -> {dst:?} with policy {policy:?}")]
    InvalidCombination {
        src: ElemType,
        dst: ElemType,
        policy: FloatOverflowPolicy,
    },
}

fn try_scalar_elem_type(ctx: &Context, scalar_ty: TypeHandle) -> Option<ElemType> {
    let ty_ref = scalar_ty.deref(ctx);
    // `IntegerType::elem_type` panics on bit widths outside `{8, 16, 32, 64}`; guard before calling.
    if let Some(int_ty) = ty_ref.downcast_ref::<IntegerType>()
        && !matches!(int_ty.width(), 8 | 16 | 32 | 64)
    {
        return None;
    }
    type_cast::<dyn ScalarType>(&*ty_ref).map(|s| s.elem_type(ctx))
}

fn fp8_e4m3_or_e5m2(elem: ElemType) -> Option<Fp8Format> {
    match elem {
        ElemType::Float(FloatKind::E4M3) => Some(Fp8Format::E4M3),
        ElemType::Float(FloatKind::E5M2) => Some(Fp8Format::E5M2),
        _ => None,
    }
}

fn is_allowed_fp_cast_non_fp8(elem: ElemType) -> bool {
    matches!(
        elem,
        ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
            | ElemType::Int(IntKind::I8 | IntKind::I16 | IntKind::I32 | IntKind::I64)
            | ElemType::UInt(UIntKind::U8 | UIntKind::U32 | UIntKind::U64)
            | ElemType::Bool
    )
}

/// Fail-closed RTNE FP8 conversion op carrying an explicit [`FloatOverflowPolicy`].
///
/// Separate from [`CastOp`] so existing Burn/CubeK callers remain bit-identical and no pass or
/// target can silently drop or ignore an explicit FP8 conversion policy.
///
/// For [`FloatOverflowPolicy::DecodePreserve`], the FP8 input is decoded to an `f32` intermediate
/// preserving `±inf`; non-`f32` destinations (`f16`, `bf16`, integers, `bool`) then delegate the
/// `f32 -> dst` conversion to ordinary [`CastOp`] semantics, keeping framework-specific exceptional
/// float-to-integer policies separate in the frontend.
#[cube_op(name = "cube.fp_cast", verifier = "custom")]
#[result_ty(argument)]
#[op_interfaces(TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct FpCastOp {
    pub input: Value,
    pub overflow: FloatOverflowPolicyAttr,
}

impl Verify for FpCastOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let operation = self.get_operation().deref(ctx);
        let loc = operation.loc();
        let in_ty = self.input(ctx).get_type(ctx);
        let out_ty = self.result_type(ctx);
        let (Some(in_scalar_ty), Some(out_scalar_ty), Some(in_lanes), Some(out_lanes)) = (
            in_ty.try_get_scalar_ty(ctx),
            out_ty.try_get_scalar_ty(ctx),
            in_ty.try_get_vector_size(ctx),
            out_ty.try_get_vector_size(ctx),
        ) else {
            return verify_err!(
                loc,
                FpCastVerifyErr::NonScalarType {
                    in_ty: in_ty.disp(ctx).to_string(),
                    out_ty: out_ty.disp(ctx).to_string(),
                }
            );
        };
        if in_lanes != out_lanes {
            return verify_err!(
                loc,
                FpCastVerifyErr::VectorSizeMismatch {
                    input: in_lanes,
                    result: out_lanes,
                }
            );
        }
        let in_elem = try_scalar_elem_type(ctx, in_scalar_ty);
        let out_elem = try_scalar_elem_type(ctx, out_scalar_ty);
        let (Some(src), Some(dst)) = (in_elem, out_elem) else {
            return verify_err!(
                loc,
                FpCastVerifyErr::UnsupportedScalarType {
                    in_ty: in_ty.disp(ctx).to_string(),
                    out_ty: out_ty.disp(ctx).to_string(),
                }
            );
        };
        if src == dst {
            return verify_err!(
                loc,
                FpCastVerifyErr::SameFormat {
                    ty: in_scalar_ty.disp(ctx).to_string(),
                }
            );
        }
        let policy = self.overflow(ctx).0;
        let valid = match (fp8_e4m3_or_e5m2(src), fp8_e4m3_or_e5m2(dst), policy) {
            (Some(Fp8Format::E5M2), Some(Fp8Format::E4M3), FloatOverflowPolicy::SaturateFinite) => {
                true
            }
            (
                Some(Fp8Format::E4M3),
                Some(Fp8Format::E5M2),
                FloatOverflowPolicy::SaturateFinite | FloatOverflowPolicy::OverflowToInf,
            ) => true,
            (None, Some(Fp8Format::E4M3), FloatOverflowPolicy::SaturateFinite)
                if is_allowed_fp_cast_non_fp8(src) =>
            {
                true
            }
            (
                None,
                Some(Fp8Format::E5M2),
                FloatOverflowPolicy::SaturateFinite | FloatOverflowPolicy::OverflowToInf,
            ) if is_allowed_fp_cast_non_fp8(src) => true,
            (
                Some(Fp8Format::E4M3 | Fp8Format::E5M2),
                None,
                FloatOverflowPolicy::DecodePreserve,
            ) if is_allowed_fp_cast_non_fp8(dst) => true,
            _ => false,
        };
        if !valid {
            return verify_err!(
                loc,
                FpCastVerifyErr::InvalidCombination { src, dst, policy }
            );
        }
        Ok(())
    }
}

#[op_interface_impl]
impl ConstFoldInterface for FpCastOp {
    fn check_fold(&self, ctx: &Context, operand_attrs: &[Option<AttrObj>]) -> Vec<Option<AttrObj>> {
        vec![(|| -> Option<AttrObj> {
            if self.verify(ctx).is_err() {
                return None;
            }
            let in_ty = self.input(ctx).get_type(ctx);
            let out_ty = self.result_type(ctx);
            if in_ty.vector_size(ctx) != 1 || out_ty.vector_size(ctx) != 1 {
                return None;
            }
            let inp = operand_attrs.first()?.as_ref()?;
            let src = type_cast::<dyn ScalarType>(&*in_ty.deref(ctx))?.elem_type(ctx);
            let dst = type_cast::<dyn ScalarType>(&*out_ty.deref(ctx))?.elem_type(ctx);
            let policy = self.overflow(ctx).0;

            // Decode source into f32 preserving exact bit semantics (including -0.0 and -NaN sign
            // for f32, bf16, e4m3, e5m2) without going through float8-0.7.0's sign-stripping to_f32.
            let val_f32: f32 = if inp.downcast_ref::<ZeroAttr>().is_some() {
                0.0f32
            } else if let Some(attr) = inp.downcast_ref::<FloatAttr>() {
                match src {
                    ElemType::Float(FloatKind::E4M3) => {
                        Fp8Format::E4M3.decode_bits_to_f32(attr.val.to_bits() as u8)?
                    }
                    ElemType::Float(FloatKind::E5M2) => {
                        Fp8Format::E5M2.decode_bits_to_f32(attr.val.to_bits() as u8)?
                    }
                    ElemType::Float(FloatKind::F32) => f32::from_bits(attr.val.to_bits() as u32),
                    ElemType::Float(FloatKind::F16) => {
                        let h = half::f16::from_bits(attr.val.to_bits() as u16);
                        // Half-NaN widening canonicalization is target-dependent (observed on
                        // CUDA/Ampere sm_86 where `float(__half)` turns `-NaN` into `+qNaN`;
                        // bead `ddu`, currently Ampere-qualified). Decline folding F16 NaNs so
                        // constant-folded and runtime lowering cannot diverge on NaN sign.
                        if h.is_nan() {
                            return None;
                        }
                        h.to_f32()
                    }
                    ElemType::Float(FloatKind::BF16) => {
                        // Exact 16-bit shift preserving sign on all 127 negative BF16 NaNs.
                        f32::from_bits((attr.val.to_bits() as u32) << 16)
                    }
                    _ => return None,
                }
            } else if let Some(attr) = inp.downcast_ref::<BoolAttr>() {
                if attr.0 { 1.0f32 } else { 0.0f32 }
            } else {
                let attr = inp.downcast_ref::<IntegerAttr>()?;
                match src {
                    ElemType::Int(IntKind::I8 | IntKind::I16) => attr.value().to_i128() as f32,
                    ElemType::UInt(UIntKind::U8) => attr.value().to_u128() as f32,
                    // Decline wider integer folding so host const-eval stays inside the exact-in-f32 domain.
                    _ => return None,
                }
            };

            if let Some(dst_fp8) = fp8_e4m3_or_e5m2(dst) {
                let bits = dst_fp8.encode_f32_bits(val_f32, policy)?;
                Some(FloatAttr::from_fp8_bits(ctx, dst_fp8, bits)?.into())
            } else {
                match dst {
                    ElemType::Float(FloatKind::F32) => {
                        // C++ `format_const` materializes all non-minifloat NaNs as `(0.0f/0.0f)`,
                        // discarding NaN sign and payload. Decline folding FP8 NaN decodes to F32
                        // until exact NaN literal materialization is supported so runtime lowering
                        // through `fp8_bits_to_f32` preserves exact signed canonical qNaN bits.
                        if val_f32.is_nan() {
                            return None;
                        }
                        Some(FloatAttr::from_f32_bits(ctx, val_f32.to_bits()).into())
                    }
                    ElemType::Float(FloatKind::F16 | FloatKind::BF16) => {
                        // Half-NaN narrowing canonicalization is target-dependent (currently
                        // Ampere-qualified on CUDA sm_86, bead `ddu`). Decline NaN decode folding
                        // to F16/BF16 so host folding and runtime lowering cannot diverge.
                        if val_f32.is_nan() {
                            return None;
                        }
                        Some(FloatAttr::from_f64(ctx, out_ty, val_f32 as f64).into())
                    }
                    _ => None,
                }
            }
        })()]
    }

    fn fold_in_place(
        &self,
        ctx: &mut Context,
        operand_attrs: &[Option<AttrObj>],
        rewriter: &mut dyn Rewriter,
    ) -> IRStatus {
        self.fold_with_materialization(ctx, operand_attrs, rewriter)
    }
}

#[cube_op(name = "cube.reinterpret_cast")]
#[result_ty(argument)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct ReinterpretCastOp {
    pub input: Value,
}
const_eval!(ReinterpretCastOp, {
    custom: |inp| {
        // Too much weirdness around floats, don't bother dealing with it
        let val = match inp?.as_const_val(ctx)? {
            ConstantValue::Int(val) => val as u64,
            ConstantValue::UInt(val) => val,
            _ => None?,
        };
        let out_ty = self.get_result(ctx).get_type(ctx);
        if out_ty.is_int(ctx) {
            Some(int_attr(ctx, out_ty, val as i128))
        } else if out_ty.is_index(ctx) {
            Some(index_attr(val as usize))
        } else {
            None
        }
    }
});
simplify!(ReinterpretCastOp, {
    |_| {
        if self.input(ctx).get_type(ctx) == self.result_type(ctx) {
            Some(self.input(ctx))
        } else {
            None
        }
    }
});

#[op_interface_impl]
impl AliasingOp for ReinterpretCastOp {
    fn source_ptr(&self, ctx: &Context) -> SmallVec<[Value; 4]> {
        smallvec![self.input(ctx)]
    }

    fn dest_ptr(&self, ctx: &Context) -> SmallVec<[Value; 4]> {
        smallvec![self.get_result(ctx)]
    }
}

#[cube_op(name = "cube.select")]
#[result_ty(same_as = true_value)]
#[op_interfaces(TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct SelectOp {
    pub condition: Value,
    pub true_value: Value,
    pub false_value: Value,
}
simplify!(SelectOp, {
    |cond, _, _| match cond?.as_const_val(ctx)? {
        ConstantValue::Bool(true) => Some(self.true_value(ctx)),
        ConstantValue::Bool(false) => Some(self.false_value(ctx)),
        _ => None,
    },
    // select(cond, x, x) -> x
    |_, _, _| match self.true_value(ctx) == self.false_value(ctx) {
        true => Some(self.true_value(ctx)),
        false => None
    }
});

#[pliron_attr(name = "cube.builtin", format, verifier = "succ")]
#[derive(new, From, PartialEq, Clone, Debug, Hash)]
pub struct BuiltinAttr(pub Builtin);

#[cube_op(
    name = "cube.read_builtin",
    format = "attr($builtin, $BuiltinAttr) ` : ` type($0)"
)]
#[result_ty(argument)]
#[op_traits(Pure, CanMaterialize)]
pub struct ReadBuiltinOp {
    pub builtin: BuiltinAttr,
}

#[op_interface_impl]
impl UniformOpInterface for ReadBuiltinOp {
    fn uniformity(&self, ctx: &Context, _operands: &[Uniformity]) -> Uniformity {
        match self.builtin(ctx).0 {
            Builtin::CubeDim
            | Builtin::CubeDimX
            | Builtin::CubeDimY
            | Builtin::CubeDimZ
            | Builtin::CubeClusterDim
            | Builtin::CubeClusterDimX
            | Builtin::CubeClusterDimY
            | Builtin::CubeClusterDimZ
            | Builtin::CubeCount
            | Builtin::CubeCountX
            | Builtin::CubeCountY
            | Builtin::CubeCountZ
            | Builtin::PlaneDim => Uniformity::Device,
            Builtin::CubePosCluster
            | Builtin::CubePosClusterX
            | Builtin::CubePosClusterY
            | Builtin::CubePosClusterZ
            | Builtin::CubePos
            | Builtin::CubePosX
            | Builtin::CubePosY
            | Builtin::CubePosZ => Uniformity::Cube,
            Builtin::PlanePos => Uniformity::Plane,
            Builtin::UnitPos
            | Builtin::UnitPosX
            | Builtin::UnitPosY
            | Builtin::UnitPosZ
            | Builtin::UnitPosPlane
            | Builtin::AbsolutePos
            | Builtin::AbsolutePosX
            | Builtin::AbsolutePosY
            | Builtin::AbsolutePosZ => Uniformity::None,
        }
    }
}

#[cube_op(
    name = "cube.read_scalar",
    format = "`<` attr($ty, $TypeAttr) `>[` attr($id, $IndexAttr) `] : ` type($0)"
)]
#[result_ty(from_inputs = |ctx, ty: &TypeAttr, _| ty.get_type(ctx))]
#[op_traits(Pure, CanMaterialize)]
pub struct ReadScalarOp {
    pub ty: TypeAttr,
    pub id: IndexAttr,
}

#[op_interface_impl]
impl UniformOpInterface for ReadScalarOp {
    fn uniformity(&self, _ctx: &Context, _operands: &[Uniformity]) -> Uniformity {
        Uniformity::Device
    }
}

#[cube_op(name = "cube.free")]
#[result_ty(none)]
pub struct FreeOp {
    pub memory: Value,
}

#[cube_op(
    name = "cube.buffer_len",
    format = "`buffer_` attr($buffer_idx, $IndexAttr) `: ` type($0)"
)]
#[result_ty(fixed = IndexType::get(ctx).into())]
#[op_traits(Pure, CanMaterialize)]
pub struct BufferLenOp {
    pub buffer_idx: IndexAttr,
}

#[op_interface_impl]
impl UniformOpInterface for BufferLenOp {
    fn uniformity(&self, _ctx: &Context, _operands: &[Uniformity]) -> Uniformity {
        Uniformity::Device
    }
}

#[cube_op(name = "cube.shape")]
#[result_ty(fixed = IndexType::get(ctx).into())]
#[op_traits(Pure, CanMaterialize)]
pub struct ShapeOp {
    pub dim: Value,
    pub buffer_idx: IndexAttr,
}

#[op_interface_impl]
impl UniformOpInterface for ShapeOp {
    fn uniformity(&self, _ctx: &Context, _operands: &[Uniformity]) -> Uniformity {
        Uniformity::Device
    }
}

#[cube_op(name = "cube.stride")]
#[result_ty(fixed = IndexType::get(ctx).into())]
#[op_traits(Pure, CanMaterialize)]
pub struct StrideOp {
    pub dim: Value,
    pub buffer_idx: IndexAttr,
}

#[op_interface_impl]
impl UniformOpInterface for StrideOp {
    fn uniformity(&self, _ctx: &Context, _operands: &[Uniformity]) -> Uniformity {
        Uniformity::Device
    }
}

#[cube_op(name = "cube.comment")]
#[result_ty(none)]
#[op_traits(NoMemoryEffect, HasSideEffects)]
pub struct CommentOp {
    pub comment: StringAttr,
}

#[pliron_op(name = "cube.printf", format, attributes = (cube_printf_format_string: StringAttr), verifier = "succ")]
#[op_traits(NoMemoryEffect, HasSideEffects)]
pub struct PrintfOp;

impl PrintfOp {
    pub fn new(ctx: &mut Context, format_string: String, values: Vec<Value>) -> Self {
        let op = Self {
            op: Operation::new(ctx, Self::get_concrete_op_info(), vec![], values, vec![], 0),
        };
        op.set_attr_cube_printf_format_string(ctx, StringAttr::new(format_string));
        op
    }

    pub fn format_string<'a>(&self, ctx: &'a Context) -> Ref<'a, StringAttr> {
        self.get_attr_cube_printf_format_string(ctx).unwrap()
    }

    pub fn args(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attributes::ZeroAttr;
    use crate::types::{
        VectorType,
        scalar::{Float16Type, Float32Type},
    };
    use alloc::boxed::Box;
    use pliron::attribute::AttrObj;
    use pliron::builtin::ops::ConstantOp;
    use pliron::opts::constants::ConstFoldInterface;

    #[test]
    fn cast_of_vector_zero_does_not_fold_or_panic() {
        let mut ctx = Context::default();
        let f16 = Float16Type::get(&ctx);
        let f32 = Float32Type::get(&ctx);
        let vec_f16 = VectorType::get(&ctx, f16.to_handle(), 4);
        let vec_f32 = VectorType::get(&ctx, f32.to_handle(), 4);

        let zero_attr: AttrObj = ZeroAttr::new(vec_f16).into();
        let zero = ConstantOp::new(&mut ctx, Box::new(ZeroAttr::new(vec_f16)));
        let input = zero.get_result(&ctx);
        let cast = CastOp::new(&mut ctx, vec_f32.to_handle(), input);
        let folded = cast.check_fold(&ctx, &[Some(zero_attr)]);

        assert!(folded[0].is_none());
    }

    #[test]
    fn fp_cast_verifier_enforces_complete_fail_closed_matrix() {
        use crate::{
            AddressSpace,
            types::{
                ArrayType, BytesType, PointerType,
                scalar::{
                    BFloat16Type, Float8E4M3Type, Float8E5M2Type, Float8E8M0Type, Float64Type,
                    TFloat32Type,
                },
            },
        };
        use pliron::builtin::types::{IntegerType, Signedness};

        let mut ctx = Context::default();
        let f32_ty = Float32Type::get(&ctx).to_handle();
        let f16_ty = Float16Type::get(&ctx).to_handle();
        let bf16_ty = BFloat16Type::get(&ctx).to_handle();
        let f64_ty = Float64Type::get(&ctx).to_handle();
        let tf32_ty = TFloat32Type::get(&ctx).to_handle();
        let e4m3_ty = Float8E4M3Type::get(&ctx).to_handle();
        let e5m2_ty = Float8E5M2Type::get(&ctx).to_handle();
        let ue8m0_ty = Float8E8M0Type::get(&ctx).to_handle();
        let i8_ty = IntegerType::get(&ctx, 8, Signedness::Signed).to_handle();
        let u8_ty = IntegerType::get(&ctx, 8, Signedness::Unsigned).to_handle();
        let i64_ty = IntegerType::get(&ctx, 64, Signedness::Signed).to_handle();
        let vec4_f32 = VectorType::get(&ctx, f32_ty, 4).to_handle();
        let vec4_e5m2 = VectorType::get(&ctx, e5m2_ty, 4).to_handle();
        let vec2_e5m2 = VectorType::get(&ctx, e5m2_ty, 2).to_handle();

        let check = |ctx: &mut Context, src_ty: TypeHandle, dst_ty: TypeHandle, policy| {
            let input = ConstantOp::new(ctx, Box::new(ZeroAttr::new(src_ty))).get_result(ctx);
            let op = FpCastOp::new(ctx, dst_ty, input, policy);
            op.verify(ctx).is_ok()
        };

        // Valid cases
        assert!(check(
            &mut ctx,
            f32_ty,
            e4m3_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(check(
            &mut ctx,
            f16_ty,
            e4m3_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(check(
            &mut ctx,
            bf16_ty,
            e4m3_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(check(
            &mut ctx,
            i8_ty,
            e4m3_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(check(
            &mut ctx,
            u8_ty,
            e4m3_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(check(
            &mut ctx,
            i64_ty,
            e4m3_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(check(
            &mut ctx,
            e5m2_ty,
            e4m3_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(check(
            &mut ctx,
            f32_ty,
            e5m2_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(check(
            &mut ctx,
            f32_ty,
            e5m2_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(check(
            &mut ctx,
            e4m3_ty,
            e5m2_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(check(
            &mut ctx,
            e4m3_ty,
            e5m2_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(check(
            &mut ctx,
            e4m3_ty,
            f32_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        assert!(check(
            &mut ctx,
            e5m2_ty,
            f32_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        assert!(check(
            &mut ctx,
            e5m2_ty,
            f16_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        assert!(check(
            &mut ctx,
            e5m2_ty,
            bf16_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        assert!(check(
            &mut ctx,
            e4m3_ty,
            i8_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        assert!(check(
            &mut ctx,
            vec4_f32,
            vec4_e5m2,
            FloatOverflowPolicy::OverflowToInf
        ));

        // Invalid cases (fail-closed)
        assert!(!check(
            &mut ctx,
            f32_ty,
            e4m3_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(!check(
            &mut ctx,
            f32_ty,
            e4m3_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        assert!(!check(
            &mut ctx,
            f32_ty,
            e5m2_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        assert!(!check(
            &mut ctx,
            e5m2_ty,
            e4m3_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(!check(
            &mut ctx,
            e4m3_ty,
            f32_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(!check(
            &mut ctx,
            e5m2_ty,
            f32_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(!check(
            &mut ctx,
            e5m2_ty,
            f32_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        // Same-format rejected
        assert!(!check(
            &mut ctx,
            e4m3_ty,
            e4m3_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(!check(
            &mut ctx,
            e5m2_ty,
            e5m2_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(!check(
            &mut ctx,
            e5m2_ty,
            e5m2_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        // F64 rejected at IR boundary
        assert!(!check(
            &mut ctx,
            f64_ty,
            e4m3_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(!check(
            &mut ctx,
            f64_ty,
            e5m2_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(!check(
            &mut ctx,
            e5m2_ty,
            f64_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        // UE8M0, TF32, non-FP8 pairs, and vector width mismatch rejected
        assert!(!check(
            &mut ctx,
            f32_ty,
            ue8m0_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(!check(
            &mut ctx,
            ue8m0_ty,
            f32_ty,
            FloatOverflowPolicy::DecodePreserve
        ));
        assert!(!check(
            &mut ctx,
            tf32_ty,
            e5m2_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(!check(
            &mut ctx,
            f32_ty,
            f16_ty,
            FloatOverflowPolicy::SaturateFinite
        ));
        assert!(!check(
            &mut ctx,
            vec4_f32,
            vec2_e5m2,
            FloatOverflowPolicy::OverflowToInf
        ));
        // Non-scalar wrapper and opaque types must fail verification cleanly without panicking
        let ptr_f32 = PointerType::get(&ctx, f32_ty, AddressSpace::Global(0)).to_handle();
        let ptr_e5m2 = PointerType::get(&ctx, e5m2_ty, AddressSpace::Global(0)).to_handle();
        let arr_f32 = ArrayType::get(&ctx, f32_ty, 4).to_handle();
        let arr_e5m2 = ArrayType::get(&ctx, e5m2_ty, 4).to_handle();
        let bytes_ty = BytesType::get(&ctx).to_handle();
        assert!(!check(
            &mut ctx,
            ptr_f32,
            e5m2_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(!check(
            &mut ctx,
            ptr_f32,
            ptr_e5m2,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(!check(
            &mut ctx,
            arr_f32,
            arr_e5m2,
            FloatOverflowPolicy::OverflowToInf
        ));
        assert!(!check(
            &mut ctx,
            bytes_ty,
            e5m2_ty,
            FloatOverflowPolicy::OverflowToInf
        ));
        // Unconventional integer widths must fail verification cleanly without panicking in
        // `IntegerType::elem_type` (both scalar and vector forms).
        for (width, sign) in [
            (1, Signedness::Signed),
            (4, Signedness::Unsigned),
            (24, Signedness::Signed),
            (128, Signedness::Signed),
        ] {
            let odd_int = IntegerType::get(&ctx, width, sign).to_handle();
            let vec4_odd_int = VectorType::get(&ctx, odd_int, 4).to_handle();
            assert!(!check(
                &mut ctx,
                odd_int,
                e4m3_ty,
                FloatOverflowPolicy::SaturateFinite
            ));
            assert!(!check(
                &mut ctx,
                e4m3_ty,
                odd_int,
                FloatOverflowPolicy::DecodePreserve
            ));
            assert!(!check(
                &mut ctx,
                vec4_odd_int,
                vec4_e5m2,
                FloatOverflowPolicy::OverflowToInf
            ));
            assert!(!check(
                &mut ctx,
                vec4_e5m2,
                vec4_odd_int,
                FloatOverflowPolicy::DecodePreserve
            ));
        }
    }

    #[test]
    fn fp_cast_const_eval_respects_policy_and_preserves_nan_sign() {
        use crate::types::scalar::{BFloat16Type, Float8E4M3Type, Float8E5M2Type};
        use pliron::builtin::types::{IntegerType, Signedness};
        use pliron::utils::apint::{APInt, bw};

        let mut ctx = Context::default();
        let f32_ty = Float32Type::get(&ctx).to_handle();
        let f16_ty = Float16Type::get(&ctx).to_handle();
        let bf16_ty = BFloat16Type::get(&ctx).to_handle();
        let e4m3_ty = Float8E4M3Type::get(&ctx).to_handle();
        let e5m2_ty = Float8E5M2Type::get(&ctx).to_handle();
        let i32_ty = IntegerType::get(&ctx, 32, Signedness::Signed);

        let fold_bits = |ctx: &mut Context,
                         src_attr: AttrObj,
                         src_ty: TypeHandle,
                         dst_ty: TypeHandle,
                         policy: FloatOverflowPolicy|
         -> Option<u128> {
            let input = ConstantOp::new(ctx, Box::new(ZeroAttr::new(src_ty))).get_result(ctx);
            let op = FpCastOp::new(ctx, dst_ty, input, policy);
            let folded = op.check_fold(ctx, &[Some(src_attr)]);
            folded[0]
                .as_ref()
                .and_then(|a| a.downcast_ref::<FloatAttr>())
                .map(|a| a.val.to_bits())
        };

        // 61440.0 (0x4770_0000): SaturateFinite -> 0x7b, OverflowToInf -> 0x7c
        let a_61440: AttrObj = FloatAttr::from_f32_bits(&ctx, 0x4770_0000).into();
        assert_eq!(
            fold_bits(
                &mut ctx,
                a_61440.clone(),
                f32_ty,
                e5m2_ty,
                FloatOverflowPolicy::SaturateFinite
            ),
            Some(0x7b)
        );
        assert_eq!(
            fold_bits(
                &mut ctx,
                a_61440,
                f32_ty,
                e5m2_ty,
                FloatOverflowPolicy::OverflowToInf
            ),
            Some(0x7c)
        );

        // -inf: SaturateFinite -> 0xfb (e5m2) / 0xfe (e4m3), OverflowToInf -> 0xfc (e5m2)
        let a_ninf: AttrObj = FloatAttr::from_f32_bits(&ctx, f32::NEG_INFINITY.to_bits()).into();
        assert_eq!(
            fold_bits(
                &mut ctx,
                a_ninf.clone(),
                f32_ty,
                e5m2_ty,
                FloatOverflowPolicy::SaturateFinite
            ),
            Some(0xfb)
        );
        assert_eq!(
            fold_bits(
                &mut ctx,
                a_ninf.clone(),
                f32_ty,
                e5m2_ty,
                FloatOverflowPolicy::OverflowToInf
            ),
            Some(0xfc)
        );
        assert_eq!(
            fold_bits(
                &mut ctx,
                a_ninf,
                f32_ty,
                e4m3_ty,
                FloatOverflowPolicy::SaturateFinite
            ),
            Some(0xfe)
        );

        // -NaN encode & decode preserve sign bit:
        // e4m3fn canonical qNaN is 0x7f/0xff; e5m2 IEEE canonical qNaN (Fp8Format::E5M2.nan_code()) is 0x7e/0xfe.
        let a_nnan: AttrObj = FloatAttr::from_f32_bits(&ctx, 0xFFC0_0000).into();
        assert_eq!(
            fold_bits(
                &mut ctx,
                a_nnan.clone(),
                f32_ty,
                e4m3_ty,
                FloatOverflowPolicy::SaturateFinite
            ),
            Some(0xff)
        );
        assert_eq!(
            fold_bits(
                &mut ctx,
                a_nnan,
                f32_ty,
                e5m2_ty,
                FloatOverflowPolicy::OverflowToInf
            ),
            Some(0xfe)
        );
        let e5m2_pnan: AttrObj = FloatAttr::from_fp8_bits(&ctx, Fp8Format::E5M2, 0x7e)
            .unwrap()
            .into();
        let e5m2_nnan: AttrObj = FloatAttr::from_fp8_bits(&ctx, Fp8Format::E5M2, 0xfe)
            .unwrap()
            .into();
        // FP8 NaN decodes to F32 decline constant folding so C++ `(0.0f/0.0f)` cannot erase sign.
        assert_eq!(
            fold_bits(
                &mut ctx,
                e5m2_pnan.clone(),
                e5m2_ty,
                f32_ty,
                FloatOverflowPolicy::DecodePreserve
            ),
            None
        );
        assert_eq!(
            fold_bits(
                &mut ctx,
                e5m2_nnan.clone(),
                e5m2_ty,
                f32_ty,
                FloatOverflowPolicy::DecodePreserve
            ),
            None
        );
        // Direct FP8-to-FP8 NaN encodes still fold to exact raw FP8 bits preserving sign.
        assert_eq!(
            fold_bits(
                &mut ctx,
                e5m2_pnan,
                e5m2_ty,
                e4m3_ty,
                FloatOverflowPolicy::SaturateFinite
            ),
            Some(0x7f)
        );
        assert_eq!(
            fold_bits(
                &mut ctx,
                e5m2_nnan.clone(),
                e5m2_ty,
                e4m3_ty,
                FloatOverflowPolicy::SaturateFinite
            ),
            Some(0xff)
        );
        // Decode of e5m2 -inf preserves -inf (never clamped)
        let e5m2_ninf: AttrObj = FloatAttr::from_fp8_bits(&ctx, Fp8Format::E5M2, 0xfc)
            .unwrap()
            .into();
        assert_eq!(
            fold_bits(
                &mut ctx,
                e5m2_ninf,
                e5m2_ty,
                f32_ty,
                FloatOverflowPolicy::DecodePreserve
            ),
            Some(f32::NEG_INFINITY.to_bits() as u128)
        );
        // ZeroAttr folds to +0.0
        let z_e5m2: AttrObj = ZeroAttr::new(e5m2_ty).into();
        assert_eq!(
            fold_bits(
                &mut ctx,
                z_e5m2,
                e5m2_ty,
                f32_ty,
                FloatOverflowPolicy::DecodePreserve
            ),
            Some(0)
        );
        // BF16 -NaN preserves sign; F16 NaN & decode-NaN-to-F16 decline folding (ddu safety)
        use rustc_apfloat::Float as _;
        let bf16_nnan: AttrObj = FloatAttr::new(
            bf16_ty,
            crate::apfloat::APFloat::from_ieee(rustc_apfloat::ieee::IeeeFloat::<
                rustc_apfloat::ieee::BFloatS,
            >::from_bits(0xFFC0)),
        )
        .into();
        assert_eq!(
            fold_bits(
                &mut ctx,
                bf16_nnan,
                bf16_ty,
                e4m3_ty,
                FloatOverflowPolicy::SaturateFinite
            ),
            Some(0xff)
        );
        let f16_nnan: AttrObj = FloatAttr::new(
            f16_ty,
            crate::apfloat::APFloat::from_ieee(rustc_apfloat::ieee::IeeeFloat::<
                rustc_apfloat::ieee::HalfS,
            >::from_bits(0xFE00)),
        )
        .into();
        assert_eq!(
            fold_bits(
                &mut ctx,
                f16_nnan,
                f16_ty,
                e4m3_ty,
                FloatOverflowPolicy::SaturateFinite
            ),
            None
        );
        assert_eq!(
            fold_bits(
                &mut ctx,
                e5m2_nnan,
                e5m2_ty,
                f16_ty,
                FloatOverflowPolicy::DecodePreserve
            ),
            None
        );
        // Wide integer (i32) declines folding
        let i32_attr: AttrObj = IntegerAttr::new(i32_ty, APInt::from_i64(61440, bw(32))).into();
        assert_eq!(
            fold_bits(
                &mut ctx,
                i32_attr,
                i32_ty.to_handle(),
                e5m2_ty,
                FloatOverflowPolicy::OverflowToInf
            ),
            None
        );
    }

    #[test]
    fn fp_cast_prints_parses_and_clones_deterministically() {
        use crate::interfaces::MaterializableOp;
        use crate::types::scalar::Float8E5M2Type;
        use pliron::{
            location::Source,
            parsable::{Parsable, state_stream_from_iterator},
        };

        let mut ctx = Context::default();
        let f32_ty = Float32Type::get(&ctx).to_handle();
        let e5m2_ty = Float8E5M2Type::get(&ctx).to_handle();
        let inp = ConstantOp::new(&mut ctx, Box::new(ZeroAttr::new(f32_ty))).get_result(&ctx);
        let op_sat = FpCastOp::new(&mut ctx, e5m2_ty, inp, FloatOverflowPolicy::SaturateFinite);
        let op_inf = FpCastOp::new(&mut ctx, e5m2_ty, inp, FloatOverflowPolicy::OverflowToInf);

        let printed_sat = op_sat.disp(&ctx).to_string();
        let printed_inf = op_inf.disp(&ctx).to_string();
        assert_ne!(printed_sat, printed_inf);
        assert!(printed_sat.contains("SaturateFinite"), "{printed_sat}");
        assert!(printed_inf.contains("OverflowToInf"), "{printed_inf}");

        // Policy attribute round-trips through Printable / Parsable
        let src = Source::new_from_file(&ctx, "test.ir");
        for policy in [
            FloatOverflowPolicy::SaturateFinite,
            FloatOverflowPolicy::OverflowToInf,
            FloatOverflowPolicy::DecodePreserve,
        ] {
            let attr = FloatOverflowPolicyAttr::new(policy);
            let text = attr.disp(&ctx).to_string();
            let mut stream = state_stream_from_iterator(
                text.chars(),
                pliron::parsable::State::new(&mut ctx, src),
            );
            let (parsed, _) = FloatOverflowPolicyAttr::parse(&mut stream, ()).unwrap();
            assert_eq!(parsed, attr);
        }

        // Complete IR module print -> parse -> verify round-trip covering all three policies
        // (`SaturateFinite`, `OverflowToInf`, `DecodePreserve`) and representative exact FP8
        // constants (+0.0, -0.0, +inf, -inf, +NaN, -NaN).
        {
            use crate::dialect::branch::ReturnOp;
            use crate::types::scalar::Float8E4M3Type;
            use pliron::{
                builtin::{
                    ops::{FuncOp, ModuleOp},
                    types::FunctionType,
                },
                combine::Parser as _,
                identifier::Identifier,
                linked_list::ContainsLinkedList,
                operation::Operation,
            };

            let e4m3_ty = Float8E4M3Type::get(&ctx).to_handle();
            let module = ModuleOp::new(&mut ctx, Identifier::try_from("fp_cast_rt").unwrap());
            let func_ty = FunctionType::get(&ctx, vec![f32_ty, e5m2_ty], vec![]);
            let func = FuncOp::new(&mut ctx, Identifier::try_from("kernel").unwrap(), func_ty);
            let entry = func.get_entry_block(&ctx);
            let arg_f32 = entry.deref(&ctx).get_argument(0);
            let arg_e5m2 = entry.deref(&ctx).get_argument(1);

            let mut ops: Vec<Ptr<Operation>> = Vec::new();
            for (fmt, bits) in [
                (Fp8Format::E4M3, 0x00u8), // +0.0
                (Fp8Format::E4M3, 0x80u8), // -0.0
                (Fp8Format::E4M3, 0x7fu8), // +NaN
                (Fp8Format::E4M3, 0xffu8), // -NaN
                (Fp8Format::E5M2, 0x00u8), // +0.0
                (Fp8Format::E5M2, 0x80u8), // -0.0
                (Fp8Format::E5M2, 0x7cu8), // +inf
                (Fp8Format::E5M2, 0xfcu8), // -inf
                (Fp8Format::E5M2, 0x7eu8), // +NaN
                (Fp8Format::E5M2, 0xfeu8), // -NaN
            ] {
                let attr = FloatAttr::from_fp8_bits(&ctx, fmt, bits).unwrap();
                let c = ConstantOp::new(&mut ctx, Box::new(attr));
                ops.push(c.get_operation());
            }
            let enc_sat = FpCastOp::new(
                &mut ctx,
                e4m3_ty,
                arg_f32,
                FloatOverflowPolicy::SaturateFinite,
            );
            let enc_inf = FpCastOp::new(
                &mut ctx,
                e5m2_ty,
                arg_f32,
                FloatOverflowPolicy::OverflowToInf,
            );
            let dec = FpCastOp::new(
                &mut ctx,
                f32_ty,
                arg_e5m2,
                FloatOverflowPolicy::DecodePreserve,
            );
            let ret = ReturnOp::new(&mut ctx);
            ops.extend([
                enc_sat.get_operation(),
                enc_inf.get_operation(),
                dec.get_operation(),
                ret.get_operation(),
            ]);
            for op in ops {
                op.insert_at_back(entry, &ctx);
            }
            func.get_operation()
                .insert_at_back(module.get_body(&ctx, 0), &ctx);
            module.verify(&ctx).expect("original module should verify");

            let ir_text = module.disp(&ctx).to_string();
            let mut parse_ctx = Context::default();
            let parse_src = Source::new_from_file(&parse_ctx, "roundtrip.ir");
            let parsed_op = {
                let mut stream = state_stream_from_iterator(
                    ir_text.chars(),
                    pliron::parsable::State::new(&mut parse_ctx, parse_src),
                );
                Operation::top_level_parser()
                    .parse_stream(&mut stream)
                    .into_result()
                    .unwrap_or_else(|e| {
                        panic!("failed to parse printed FP8 module:\n{ir_text}\n{e:?}")
                    })
                    .0
            };
            let parsed_mod = parsed_op
                .as_op::<ModuleOp>(&parse_ctx)
                .expect("parsed top-level op must be ModuleOp");
            parsed_mod
                .verify(&parse_ctx)
                .expect("parsed module should verify");

            let parsed_func = parsed_mod
                .get_body(&parse_ctx, 0)
                .deref(&parse_ctx)
                .iter(&parse_ctx)
                .find_map(|op| op.as_op::<FuncOp>(&parse_ctx))
                .expect("parsed module must contain FuncOp");
            let parsed_entry = parsed_func.get_entry_block(&parse_ctx);
            let parsed_const_bits: Vec<u8> = parsed_entry
                .deref(&parse_ctx)
                .iter(&parse_ctx)
                .filter_map(|op| op.as_op::<ConstantOp>(&parse_ctx))
                .map(|c| {
                    let attr = c.get_attr_builtin_constant_value(&parse_ctx).unwrap();
                    attr.downcast_ref::<FloatAttr>().unwrap().val.to_bits() as u8
                })
                .collect();
            assert_eq!(
                parsed_const_bits,
                vec![0x00, 0x80, 0x7f, 0xff, 0x00, 0x80, 0x7c, 0xfc, 0x7e, 0xfe],
                "exact FP8 constant bits (including -0.0, +/-inf, +/-NaN) must survive IR round-trip"
            );
            let parsed_policies: Vec<FloatOverflowPolicy> = parsed_entry
                .deref(&parse_ctx)
                .iter(&parse_ctx)
                .filter_map(|op| op.as_op::<FpCastOp>(&parse_ctx))
                .map(|op| op.overflow(&parse_ctx).0)
                .collect();
            assert_eq!(
                parsed_policies,
                vec![
                    FloatOverflowPolicy::SaturateFinite,
                    FloatOverflowPolicy::OverflowToInf,
                    FloatOverflowPolicy::DecodePreserve,
                ]
            );
        }

        // Materialization / attribute cloning (used by UnrollPass and CppUnrollPass) preserves policy
        let attrs = op_inf.get_operation().deref(&ctx).attributes.clone();
        let cloned = op_inf.materialize(&mut ctx, vec![e5m2_ty], vec![inp], attrs);
        let cloned_op = cloned.as_op::<FpCastOp>(&ctx).unwrap();
        assert_eq!(
            cloned_op.overflow(&ctx).0,
            FloatOverflowPolicy::OverflowToInf
        );
        assert!(cloned_op.verify(&ctx).is_ok());
    }
}
