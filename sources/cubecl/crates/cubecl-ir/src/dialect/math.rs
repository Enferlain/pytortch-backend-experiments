use core::ops::Neg;

use cubecl_common::powi_portable;
use cubecl_macros_internal::{const_eval, cube_op, simplify};
use half::{bf16, f16};
use num_integer::Integer;
use num_traits::Float;
use pliron::{
    attribute::AttrObj,
    builtin::{attributes::IntegerAttr, types::IntegerType},
    opts::constants::ConstFoldInterface,
    utils::apint::{APInt, bw},
};

use crate::{
    CanMaterialize, Commutative, ConstantValue, NoMemoryEffect, NoSideEffects,
    PropagatesUniformity, Pure,
    attributes::{BoolAttr, FloatAttr, IndexAttr, IntAttrExt},
    dialect::{pure_binop, pure_unop},
    interfaces::{
        Deterministic, Expression, ExpressionCanonicalize, ExpressionValue, TriviallyUnrollable,
        TypedExt,
        side_effects::{ConditionallySpeculatable, Speculatability},
    },
    prelude::*,
    types::{VectorType, scalar::BoolType},
};

pure_unop!("math.s_abs", SAbsOp);
const_eval!(SAbsOp, {
    [IntegerAttr(i8, i16, i32, i64)]: |inp| inp.abs(),
});

pure_unop!("math.f_abs", FAbsOp);
const_eval!(FAbsOp, {
    [FloatAttr(f16, bf16, f32, f64)]: |inp| inp.abs(),
});

#[cube_op(name = "math.c_abs")]
#[result_ty(argument)]
#[op_interfaces(TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize)]
pub struct CAbsOp {
    pub input: Value,
}

pure_unop!("math.c_conj", CConjOp);

#[cube_op(name = "math.c_real")]
#[result_ty(argument)]
#[op_interfaces(TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize)]
pub struct CRealOp {
    pub input: Value,
}

#[cube_op(name = "math.c_imag")]
#[result_ty(argument)]
#[op_interfaces(TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize)]
pub struct CImagOp {
    pub input: Value,
}

pure_unop!("math.exp", ExpOp);
const_eval!(ExpOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.exp(),
});

// `2^x` at the precision GPUs compute it natively: within a couple of ulp, and a result below
// the normal range may flush to zero.
pure_unop!("math.exp2", Exp2Op);
const_eval!(Exp2Op, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.exp2(),
});

// Precise `2^x` preserving subnormal results and IEEE-class libm accuracy. Targets that cannot
// satisfy this contract must decline lowering rather than aliasing to approximate `Exp2Op`.
pure_unop!("math.exp2_precise", Exp2PreciseOp);
const_eval!(Exp2PreciseOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.exp2(),
});

pure_unop!("math.log", LogOp);
const_eval!(LogOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.ln(),
});

pure_unop!("math.log2", Log2Op);
const_eval!(Log2Op, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.log2(),
});

pure_unop!("math.log10", Log10Op);
const_eval!(Log10Op, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.log10(),
});

pure_unop!("math.log1p", Log1pOp);
const_eval!(Log1pOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.ln_1p(),
});

pure_unop!("math.expm1", Expm1Op);
const_eval!(Expm1Op, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.exp_m1(),
});

pure_unop!("math.sin", SinOp);
const_eval!(SinOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.sin(),
});

pure_unop!("math.cos", CosOp);
const_eval!(CosOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.cos(),
});

pure_unop!("math.tan", TanOp);
const_eval!(TanOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.tan(),
});

pure_unop!("math.sinh", SinhOp);
const_eval!(SinhOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.sinh(),
});

pure_unop!("math.cosh", CoshOp);
const_eval!(CoshOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.cosh(),
});

pure_unop!("math.tanh", TanhOp);
const_eval!(TanhOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.tanh(),
});

pure_unop!("math.arcsin", ArcSinOp);
const_eval!(ArcSinOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.asin(),
});

pure_unop!("math.arccos", ArcCosOp);
const_eval!(ArcCosOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.acos(),
});

pure_unop!("math.arctan", ArcTanOp);
const_eval!(ArcTanOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.atan(),
});

pure_unop!("math.arcsinh", ArcSinhOp);
const_eval!(ArcSinhOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.asinh(),
});

pure_unop!("math.arccosh", ArcCoshOp);
const_eval!(ArcCoshOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.acosh(),
});

pure_unop!("math.arctanh", ArcTanhOp);
const_eval!(ArcTanhOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.atanh(),
});

pure_unop!("math.degrees", DegreesOp);
const_eval!(DegreesOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.to_degrees(),
});

pure_unop!("math.radians", RadiansOp);
const_eval!(RadiansOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.to_radians(),
});

pure_unop!("math.sqrt", SqrtOp);
const_eval!(SqrtOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.sqrt(),
});

pure_unop!("math.rsqrt", RsqrtOp);
const_eval!(RsqrtOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.sqrt().recip(),
});

pure_unop!("math.cbrt", CbrtOp);
const_eval!(CbrtOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.cbrt(),
});

pure_unop!("math.rcbrt", RcbrtOp);
const_eval!(RcbrtOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.cbrt().recip(),
});

pure_unop!("math.round", RoundOp);
const_eval!(RoundOp, {
    // Ties to even, as the executed `rint`/`llvm.roundeven`.
    FloatAttr(f32, f64): |inp| inp.round_ties_even(),
    // Exact through f32: every integral result is representable in the half type.
    FloatAttr(f16): |inp| f16::from_f32(f32::from(inp).round_ties_even()),
    FloatAttr(bf16): |inp| bf16::from_f32(f32::from(inp).round_ties_even()),
});

pure_unop!("math.floor", FloorOp);
const_eval!(FloorOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.floor(),
});

pure_unop!("math.ceil", CeilOp);
const_eval!(CeilOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.ceil(),
});

pure_unop!("math.trunc", TruncOp);
const_eval!(TruncOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.trunc(),
});

pure_unop!("math.erf", ErfOp);
// Unstable as of now, don't want to make a buggy version myself
// const_eval!(ErfOp, {
//     FloatAttr(f16, bf16, f32, f64): |inp| inp.erf(),
// });

// Complementary error function, inverse error function, and log-gamma. No `const_eval!` until
// verified host implementations exist in Rust std; constants evaluate at runtime via target libm.
pure_unop!("math.erfc", ErfcOp);
pure_unop!("math.erfinv", ErfinvOp);
pure_unop!("math.lgamma", LgammaOp);

pure_unop!("math.recip", RecipOp);
const_eval!(RecipOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| inp.recip(),
});

pure_unop!("math.s_neg", SNegOp);
const_eval!(SNegOp, {
    [IntegerAttr(i8, i16, i32, i64)]: |inp| inp.neg(),
});

pure_unop!("math.f_neg", FNegOp);
const_eval!(FNegOp, {
    [FloatAttr(f16, bf16, f32, f64)]: |inp| inp.neg(),
});

#[cube_op(name = "math.is_nan")]
#[result_ty(from_inputs = pred_result_ty)]
#[op_interfaces(TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct IsNanOp {
    pub input: Value,
}
const_eval!(IsNanOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| -> BoolAttr { inp.is_nan().into() }
});

#[cube_op(name = "math.is_inf")]
#[result_ty(from_inputs = pred_result_ty)]
#[op_interfaces(TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct IsInfOp {
    pub input: Value,
}
const_eval!(IsInfOp, {
    FloatAttr(f16, bf16, f32, f64): |inp| -> BoolAttr { inp.is_infinite().into() }
});

fn pred_result_ty(ctx: &Context, input: &Value) -> TypeHandle {
    let vectorization = input.vector_size(ctx);
    let bool = BoolType::get(ctx).into();
    if vectorization == 1 {
        bool
    } else {
        VectorType::get(ctx, bool, vectorization).into()
    }
}

pure_binop!("math.i_add", IAddOp);
Commutative!(IAddOp);
const_eval!(IAddOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs.wrapping_add(rhs),
});
simplify!(IAddOp, {
    |lhs, _| match lhs?.as_int(ctx)?.is_zero() {
        true => Some(self.rhs(ctx)),
        _ => None,
    },
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        _ => None,
    }
});

pure_binop!("math.f_add", FAddOp);
Commutative!(FAddOp);
const_eval!(FAddOp, {
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs + rhs
});
// No `FAddOp` simplify: `0.0 + x` is not `x` (`+0.0 + -0.0` is `+0.0`).

pure_binop!("math.saturating_s_add", SaturatingSAddOp);
Commutative!(SaturatingSAddOp);
const_eval!(SaturatingSAddOp, {
    [IntegerAttr(i8, i16, i32, i64)]: |lhs, rhs| lhs.saturating_add(rhs)
});
simplify!(SaturatingSAddOp, {
    |lhs, _| match lhs?.as_int(ctx)?.is_zero() {
        true => Some(self.rhs(ctx)),
        false => None,
    },
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        false => None,
    }
});

pure_binop!("math.saturating_u_add", SaturatingUAddOp);
Commutative!(SaturatingUAddOp);
const_eval!(SaturatingUAddOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs.saturating_add(rhs)
});
simplify!(SaturatingUAddOp, {
    |lhs, _| match lhs?.as_int(ctx)?.is_zero() {
        true => Some(self.rhs(ctx)),
        false => None,
    },
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        false => None,
    }
});

pure_binop!("math.i_sub", ISubOp);
const_eval!(ISubOp, {
    [IndexAttr, IntegerAttr(i8, i16, i32, i64), IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs.wrapping_sub(rhs),
    // x - x -> 0. Only for one lane: `int_attr` carries no vectorization.
    custom: |_, _| {
        let result = self.get_result(ctx);
        if self.lhs(ctx) == self.rhs(ctx) && result.vector_size(ctx) == 1 {
            Some(int_attr(ctx, result.get_type(ctx), 0))
        } else {
            None
        }
    }
});
simplify!(ISubOp, {
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        false => None,
    }
});

pure_binop!("math.f_sub", FSubOp);
const_eval!(FSubOp, {
    // No `x - x -> +0` fold: `NaN - NaN` and `inf - inf` are NaN, so the result
    // depends on the runtime operand. Only the both-constants case is folded.
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs - rhs,
});
simplify!(FSubOp, {
    |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Float(val) if val.to_bits() == 0 => Some(self.lhs(ctx)),
        _ => None?,
    }
});

pure_binop!("math.saturating_s_sub", SaturatingSSubOp);
const_eval!(SaturatingSSubOp, {
    [IntegerAttr(i8, i16, i32, i64)]: |lhs, rhs| lhs.saturating_sub(rhs)
});
simplify!(SaturatingSSubOp, {
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        false => None,
    }
});

pure_binop!("math.saturating_u_sub", SaturatingUSubOp);
const_eval!(SaturatingUSubOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs.saturating_sub(rhs)
});
simplify!(SaturatingUSubOp, {
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        false => None,
    }
});

pure_binop!("math.i_mul", IMulOp);
Commutative!(IMulOp);
const_eval!(IMulOp, {
    [IndexAttr, IntegerAttr(i8, i16, i32, i64), IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs.wrapping_mul(rhs),
    // 0 * x -> 0; x * 0 -> 0
    custom: |lhs, rhs| match lhs.or(rhs)?.as_int(ctx)?.is_zero() {
        true => Some(int_attr(ctx, self.result_type(ctx), 0)),
        false => None?
    }
});
simplify!(IMulOp, {
    |lhs, _| match lhs?.as_const_val(ctx)? {
        ConstantValue::Int(1) | ConstantValue::UInt(1) => {
            Some(self.rhs(ctx))
        }
        _ => None?,
    },
    |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Int(1) | ConstantValue::UInt(1) => {
            Some(self.lhs(ctx))
        }
        _ => None?,
    }
});

pure_binop!("math.f_mul", FMulOp);
Commutative!(FMulOp);
const_eval!(FMulOp, {
    // A partial fold (one operand a constant zero) is not sound under IEEE 754:
    // `-4.0 * 0.0` is `-0.0` and `NaN * 0.0` is `NaN`, so the result depends on
    // the runtime operand. Only the both-constant case is folded.
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs * rhs,
});
simplify!(FMulOp, {
    |lhs, _| match lhs?.float_as_f64(ctx) {
        Some(1.0) => Some(self.rhs(ctx)),
        _ => None?,
    },
    |_, rhs| match rhs?.float_as_f64(ctx) {
        Some(1.0) => Some(self.lhs(ctx)),
        _ => None?,
    }
});

#[cube_op(name = "math.s_div")]
#[result_ty(same_as = lhs)]
#[op_interfaces(
    Deterministic,
    SameOperandsType,
    SameOperandsAndResultType,
    TriviallyUnrollable
)]
#[op_traits(CanMaterialize, NoSideEffects, NoMemoryEffect, PropagatesUniformity)] // Not pure because divide by zero
pub struct SDivOp {
    pub lhs: Value,
    pub rhs: Value,
}
const_eval!(SDivOp, {
    // A zero divisor is left to run time: a constant size of zero can sit in a
    // branch that never runs (see `StaticSizes`).
    [IntegerAttr(i8, i16, i32, i64)]: |lhs, rhs| (rhs != 0).then(|| lhs.wrapping_div(rhs))?,
    // 0 / x -> 0
    custom: |lhs, _| match lhs?.as_int(ctx)?.is_zero() {
        true => Some(int_attr(ctx, self.result_type(ctx), 0)),
        false => None
    },
    // x / x -> 1. Only for one lane: `int_attr` carries no vectorization either.
    custom: |_, _| {
        let result = self.get_result(ctx);
        if self.lhs(ctx) == self.rhs(ctx) && result.vector_size(ctx) == 1 {
            Some(int_attr(ctx, result.get_type(ctx), 1))
        } else {
            None
        }
    }
});
simplify!(SDivOp, {
    |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Int(1) => Some(self.lhs(ctx)),
        _ => None?,
    }
});

#[op_interface_impl]
impl ConditionallySpeculatable for SDivOp {
    fn speculatability(&self, ctx: &Context) -> Speculatability {
        let Some(const_val) = const_operand::<IntegerAttr>(ctx, self.get_operation(), 1) else {
            return Speculatability::NotSpeculatable;
        };
        if const_val.value().is_zero() || const_val.value().to_i128() == -1 {
            Speculatability::NotSpeculatable
        } else {
            Speculatability::Speculatable
        }
    }
}

#[cube_op(name = "math.u_div")]
#[result_ty(same_as = lhs)]
#[op_interfaces(
    Deterministic,
    SameOperandsType,
    SameOperandsAndResultType,
    TriviallyUnrollable
)]
#[op_traits(CanMaterialize, NoSideEffects, NoMemoryEffect, PropagatesUniformity)] // Not pure because divide by zero
pub struct UDivOp {
    pub lhs: Value,
    pub rhs: Value,
}
const_eval!(UDivOp, {
    // A zero divisor is left to run time, as for `SDivOp`.
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs.checked_div(rhs)?,
    // 0 / x -> 0
    custom: |lhs, _| match lhs?.as_int(ctx)?.is_zero() {
        true => Some(int_attr(ctx, lhs?.get_type(ctx), 0)),
        false => None
    },
    // x / x -> 1. Only for one lane: `int_attr` carries no vectorization either.
    custom: |_, _| {
        let result = self.get_result(ctx);
        if self.lhs(ctx) == self.rhs(ctx) && result.vector_size(ctx) == 1 {
            Some(int_attr(ctx, result.get_type(ctx), 1))
        } else {
            None
        }
    }
});
simplify!(UDivOp, {
    |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::UInt(1) => Some(self.lhs(ctx)),
        _ => None?,
    }
});

#[op_interface_impl]
impl ConditionallySpeculatable for UDivOp {
    fn speculatability(&self, ctx: &Context) -> Speculatability {
        let Some(const_val) = const_operand::<IntegerAttr>(ctx, self.get_operation(), 1) else {
            return Speculatability::NotSpeculatable;
        };
        if const_val.value().is_zero() {
            Speculatability::NotSpeculatable
        } else {
            Speculatability::Speculatable
        }
    }
}

pure_binop!("math.f_div", FDivOp);
const_eval!(FDivOp, {
    // 0 / x is NaN for x = 0, so the partial fold is not sound; both constants
    // are folded by the arm below.
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs / rhs,
});
simplify!(FDivOp, {
    |_, rhs| match rhs?.float_as_f64(ctx) {
        Some(1.0) => Some(self.lhs(ctx)),
        _ => None?,
    }
});

// A float product rounded to nearest even on its own. Unlike `FMulOp` it is never contracted
// into a following add, whatever the backend's contraction setting.
pure_binop!("math.f_mul_rn", FMulRnOp);
Commutative!(FMulRnOp);
const_eval!(FMulRnOp, {
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs * rhs,
});
simplify!(FMulRnOp, {
    |lhs, _| match lhs?.float_as_f64(ctx) {
        Some(1.0) => Some(self.rhs(ctx)),
        _ => None?,
    },
    |_, rhs| match rhs?.float_as_f64(ctx) {
        Some(1.0) => Some(self.lhs(ctx)),
        _ => None?,
    }
});

// A correctly rounded float quotient (IEEE division), whatever the backend's division
// precision setting.
pure_binop!("math.f_div_rn", FDivRnOp);
const_eval!(FDivRnOp, {
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs / rhs,
});
simplify!(FDivRnOp, {
    |_, rhs| match rhs?.float_as_f64(ctx) {
        Some(1.0) => Some(self.lhs(ctx)),
        _ => None?,
    }
});

pure_binop!("math.arc_tan2", ArcTan2Op);
const_eval!(ArcTan2Op, {
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs.atan2(rhs),
});

pure_binop!("math.powf", PowfOp);
const_eval!(PowfOp, {
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs.powf(rhs),
});

#[cube_op(name = "math.powi")]
#[result_ty(same_as = lhs)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct PowiOp {
    pub lhs: Value,
    pub rhs: Value,
}

impl ConstFoldInterface for PowiOp {
    fn check_fold(&self, ctx: &Context, operand_attrs: &[Option<AttrObj>]) -> Vec<Option<AttrObj>> {
        vec![(|| -> Option<_> {
            let &[Some(lhs), Some(rhs)] = &operand_attrs else {
                return None;
            };
            let lhs = lhs.downcast_ref::<FloatAttr>()?;
            let rhs = rhs.downcast_ref::<IntegerAttr>()?.value().to_i32();
            // f16 and bf16 accumulate in f32 because the error would be too big otherwise.
            // This is also what LLVM does in compiler-rt.
            let res = if let Some(val) = lhs.as_value::<f16>(ctx) {
                lhs.with_value(ctx, f16::from_f32(powi_portable(val.to_f32(), rhs)))
            } else if let Some(val) = lhs.as_value::<bf16>(ctx) {
                lhs.with_value(ctx, bf16::from_f32(powi_portable(val.to_f32(), rhs)))
            } else if let Some(val) = lhs.as_value::<f32>(ctx) {
                lhs.with_value(ctx, powi_portable(val, rhs))
            } else {
                let val = lhs.as_value::<f64>(ctx)?;
                lhs.with_value(ctx, powi_portable(val, rhs))
            };
            Some(res.into())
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

#[cube_op(name = "math.ldexp")]
#[result_ty(same_as = lhs)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct LdexpOp {
    pub lhs: Value,
    pub rhs: Value,
}

pure_binop!("math.hypot", HypotOp);
Commutative!(HypotOp);
const_eval!(HypotOp, {
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs.hypot(rhs),
});

pure_binop!("math.rhypot", RhypotOp);
Commutative!(RhypotOp);
const_eval!(RhypotOp, {
    FloatAttr(f16, bf16, f32, f64): |lhs, rhs| lhs.hypot(rhs).recip(),
});

#[cube_op(name = "math.s_rem")]
#[result_ty(same_as = lhs)]
#[op_interfaces(
    Deterministic,
    SameOperandsType,
    SameOperandsAndResultType,
    TriviallyUnrollable
)]
#[op_traits(CanMaterialize, NoSideEffects, NoMemoryEffect, PropagatesUniformity)] // Not pure because divide by zero
pub struct SRemOp {
    pub lhs: Value,
    pub rhs: Value,
}
const_eval!(SRemOp, {
    // A zero divisor is left to run time, as for `SDivOp`.
    [IntegerAttr(i8, i16, i32, i64)]: |lhs, rhs| (rhs != 0).then(|| lhs.wrapping_rem(rhs))?,
    // 0 % x -> 0
    custom: |lhs, _| match lhs?.as_const_val(ctx)? {
        ConstantValue::Int(0) => Some(int_attr(ctx, lhs?.get_type(ctx), 0)),
        _ => None
    },
    // x % 1 -> 0; x % -1 -> 0, so no `MIN % -1` is left to run
    custom: |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Int(1 | -1) => Some(int_attr(ctx, rhs?.get_type(ctx), 0)),
        _ => None
    }
});

#[op_interface_impl]
impl ConditionallySpeculatable for SRemOp {
    fn speculatability(&self, ctx: &Context) -> Speculatability {
        let Some(const_val) = const_operand::<IntegerAttr>(ctx, self.get_operation(), 1) else {
            return Speculatability::NotSpeculatable;
        };
        if const_val.value().is_zero() || const_val.value().to_i128() == -1 {
            Speculatability::NotSpeculatable
        } else {
            Speculatability::Speculatable
        }
    }
}

#[cube_op(name = "math.u_rem")]
#[result_ty(same_as = lhs)]
#[op_interfaces(
    Deterministic,
    SameOperandsType,
    SameOperandsAndResultType,
    TriviallyUnrollable
)]
#[op_traits(CanMaterialize, NoSideEffects, NoMemoryEffect, PropagatesUniformity)] // Not pure because divide by zero
pub struct URemOp {
    pub lhs: Value,
    pub rhs: Value,
}
const_eval!(URemOp, {
    // A zero divisor is left to run time, as for `SDivOp`.
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs.checked_rem(rhs)?,
    // 0 % x -> 0
    custom: |lhs, _| match lhs?.as_const_val(ctx)? {
        ConstantValue::UInt(0) => Some(int_attr(ctx, lhs?.get_type(ctx), 0)),
        _ => None
    },
    // x % 1 -> 0
    custom: |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::UInt(1) => Some(int_attr(ctx, rhs?.get_type(ctx), 0)),
        _ => None
    }
});

#[op_interface_impl]
impl ConditionallySpeculatable for URemOp {
    fn speculatability(&self, ctx: &Context) -> Speculatability {
        let Some(const_val) = const_operand::<IntegerAttr>(ctx, self.get_operation(), 1) else {
            return Speculatability::NotSpeculatable;
        };
        if const_val.value().is_zero() {
            Speculatability::NotSpeculatable
        } else {
            Speculatability::Speculatable
        }
    }
}

pure_binop!("math.f_rem", FRemOp);
const_eval!(FRemOp, {
    // 0 % x is NaN for x = 0, so no partial fold; both constants fold below.
    [FloatAttr(f16, bf16, f32, f64)]: |lhs, rhs| lhs % rhs,
});

/// Signed floor modulo. A nonzero result has the same sign as the divisor.
/// Division by zero and `MIN mod_floor -1` have no portable result or error guarantee.
#[cube_op(name = "math.s_mod_floor")]
#[result_ty(same_as = lhs)]
#[op_interfaces(
    Deterministic,
    SameOperandsType,
    SameOperandsAndResultType,
    TriviallyUnrollable
)]
#[op_traits(CanMaterialize, NoSideEffects, NoMemoryEffect, PropagatesUniformity)] // Not pure because divide by zero
pub struct SModFloorOp {
    pub lhs: Value,
    pub rhs: Value,
}
const_eval!(SModFloorOp, {
    IntegerAttr(i8, i16, i32, i64): |lhs, rhs| lhs.mod_floor(&rhs),
    // 0 % x -> 0
    custom: |lhs, _| match lhs?.as_const_val(ctx)? {
        ConstantValue::Int(0) => Some(int_attr(ctx, lhs?.get_type(ctx), 0)),
        _ => None?
    },
    // x % 1 -> 0; x % -1 -> 0, so no `MIN mod_floor -1` is left to run
    custom: |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Int(1 | -1) => Some(int_attr(ctx, rhs?.get_type(ctx), 0)),
        _ => None?
    }
});

#[op_interface_impl]
impl ConditionallySpeculatable for SModFloorOp {
    fn speculatability(&self, ctx: &Context) -> Speculatability {
        let Some(const_val) = const_operand::<IntegerAttr>(ctx, self.get_operation(), 1) else {
            return Speculatability::NotSpeculatable;
        };
        if const_val.value().is_zero() {
            Speculatability::NotSpeculatable
        } else {
            Speculatability::Speculatable
        }
    }
}

pure_binop!("math.f_mod_floor", FModFloorOp);
const_eval!(FModFloorOp, {
    // As for `FRemOp`: a zero dividend does not decide the result.
    FloatAttr(f32): |lhs, rhs| {
        let r = lhs % rhs;
        if r != 0.0 && (r < 0.0) != (rhs < 0.0) { r + rhs } else { r }
    },
    FloatAttr(f16, bf16, f64): |lhs, rhs| lhs - (lhs / rhs).floor() * rhs,
});

pure_binop!("math.s_mul_hi", SMulHiOp);
Commutative!(SMulHiOp);
const_eval!(SMulHiOp, {
    IntegerAttr(i64): |lhs, rhs| ((lhs as i128 * rhs as i128) >> 64) as i64,
    IntegerAttr(i32): |lhs, rhs| ((lhs as i64 * rhs as i64) >> 32) as i32,
    // 0 * x -> 0; x * 0 -> 0
    // No rule for a factor of one: the high half of `x * 1` is the sign of `x` (0 or -1), a
    // shift of `x` and no operand of this op.
    custom: |lhs, rhs| match lhs.or(rhs)?.as_const_val(ctx)? {
        ConstantValue::Int(0) => Some(int_attr(ctx, self.result_type(ctx), 0)),
        _ => None?
    }
});

pure_binop!("math.u_mul_hi", UMulHiOp);
Commutative!(UMulHiOp);
const_eval!(UMulHiOp, {
    IndexAttr: |lhs, rhs| ((lhs as u128 * rhs as u128) >> 64) as usize,
    IntegerAttr(u64): |lhs, rhs| ((lhs as u128 * rhs as u128) >> 64) as u64,
    IntegerAttr(u32): |lhs, rhs| ((lhs as u64 * rhs as u64) >> 32) as u32,
    // 0 * x -> 0; x * 0 -> 0
    custom: |lhs, rhs| match lhs.or(rhs)?.as_const_val(ctx)? {
        ConstantValue::UInt(0) => Some(int_attr(ctx, self.result_type(ctx), 0)),
        _ => None?
    },
    // 1 * x -> 0; x * 1 -> 0: the product fits in the low half
    custom: |lhs, rhs| match lhs.or(rhs)?.as_const_val(ctx)? {
        ConstantValue::UInt(1) => Some(int_attr(ctx, self.result_type(ctx), 0)),
        _ => None?
    }
});

pub(super) fn index_attr(val: usize) -> AttrObj {
    AttrObj::from(IndexAttr::new(val))
}

pub(super) fn int_attr(ctx: &Context, ty: TypeHandle, val: i128) -> AttrObj {
    if ty.is_index(ctx) {
        IndexAttr::new(val as usize).into()
    } else {
        let ty = TypedHandle::<IntegerType>::from_handle(ty, ctx).unwrap();
        let width = bw(ty.deref(ctx).width() as usize);
        let val = APInt::from_i128(val, width);
        AttrObj::from(IntegerAttr::new(ty, val))
    }
}

#[cube_op(name = "math.fma")]
#[result_ty(same_as = a)]
#[op_interfaces(SameOperandsType, SameOperandsAndResultType, TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct FmaOp {
    pub a: Value,
    pub b: Value,
    pub c: Value,
}
const_eval!(FmaOp, {
    // One rounding, as the executed `fma`.
    FloatAttr(f32, f64): |a, b, c| a.mul_add(b, c),
    // The half product is exact in f64. The sum is too unless the operands' exponents are far
    // apart; then rounding it to half would round twice, so the fma is left unfolded.
    FloatAttr(f16, bf16): |a, b, c| {
        let product = f64::from(a) * f64::from(b);
        let addend = f64::from(c);
        let sum = product + addend;
        // TwoSum: the exact rounding error of `sum`.
        let rounded_addend = sum - product;
        let error = (product - (sum - rounded_addend)) + (addend - rounded_addend);
        if sum.is_finite() && error != 0.0 {
            None?
        }
        num_traits::FromPrimitive::from_f64(sum)?
    },
});

#[op_interface_impl]
impl ExpressionCanonicalize for FmaOp {
    fn canonical_expression(
        &self,
        ctx: &Context,
        mut operands: Vec<ExpressionValue>,
    ) -> Expression {
        if operands[0] > operands[1] {
            operands.swap(0, 1)
        }
        Expression::new(
            self.result_type(ctx),
            Self::get_opid_static(),
            operands,
            Default::default(),
        )
    }
}

/// Dot product of four packed signed 8-bit integers, plus an `i32` accumulator.
#[cube_op(name = "math.dp4a")]
#[result_ty(same_as = a)]
#[op_interfaces(SameOperandsType, SameOperandsAndResultType, TriviallyUnrollable)]
#[op_traits(Pure, CanMaterialize)]
pub struct Dp4aOp {
    pub a: Value,
    pub b: Value,
    pub c: Value,
}
const_eval!(Dp4aOp, {
    IntegerAttr(i32): |a, b, c| dp4a_const(a, b, c),
});

#[op_interface_impl]
impl ExpressionCanonicalize for Dp4aOp {
    fn canonical_expression(
        &self,
        ctx: &Context,
        mut operands: Vec<ExpressionValue>,
    ) -> Expression {
        if operands[0] > operands[1] {
            operands.swap(0, 1)
        }
        Expression::new(
            self.result_type(ctx),
            Self::get_opid_static(),
            operands,
            Default::default(),
        )
    }
}

fn dp4a_const(a: i32, b: i32, c: i32) -> i32 {
    let byte = |value: i32, shift: u32| ((value as u32 >> shift) as u8) as i8 as i32;
    [0, 8, 16, 24].into_iter().fold(c, |acc, shift| {
        acc.wrapping_add(byte(a, shift).wrapping_mul(byte(b, shift)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::scalar::Float32Type;
    use alloc::boxed::Box;
    use pliron::builtin::ops::ConstantOp;

    #[test]
    fn f32_mod_floor_folds_without_rounding_the_quotient() {
        let mut ctx = Context::default();
        let ty = Float32Type::get(&ctx).to_handle();
        // Five copies of the f32 divisor overshoot 2 by one ulp of the divisor.
        let y = 0.4f32;
        for (x, expected) in [(2.0, y.next_down()), (-2.0, y - y.next_down())] {
            let attrs = [x, f64::from(y)].map(|v| FloatAttr::from_f64(&ctx, ty, v));
            let [lhs, rhs] = attrs
                .each_ref()
                .map(|attr| ConstantOp::new(&mut ctx, Box::new(attr.clone())).get_result(&ctx));
            let op = FModFloorOp::new(&mut ctx, lhs, rhs);
            let folded = op.check_fold(&ctx, &attrs.map(|attr| Some(attr.into())));
            let result = folded[0]
                .as_ref()
                .unwrap()
                .downcast_ref::<FloatAttr>()
                .unwrap();
            assert_eq!(result.as_value::<f32>(&ctx), Some(expected));
        }
    }

    #[test]
    fn evaluates_signed_bytes_and_wraps_accumulator() {
        let a = i32::from_le_bytes([1, -2i8 as u8, 127, -128i8 as u8]);
        let b = i32::from_le_bytes([-3i8 as u8, 4, -5i8 as u8, 6]);
        let dot = -3 - 8 - 635 - 768;

        assert_eq!(dp4a_const(a, b, 10), dot + 10);
        assert_eq!(dp4a_const(a, b, i32::MIN), i32::MIN.wrapping_add(dot));
    }
}

#[cfg(test)]
mod transcendental_const_eval_tests {
    use super::*;
    use crate::types::scalar::Float32Type;
    use alloc::boxed::Box;
    use pliron::{builtin::ops::ConstantOp, op::op_cast, opts::constants::ConstFoldInterface};

    fn f32_const(ctx: &mut Context, value: f32) -> (Value, Option<AttrObj>) {
        let ty = Float32Type::get(ctx).to_handle();
        let attr = FloatAttr::from_f64(ctx, ty, f64::from(value));
        let val = ConstantOp::new(ctx, Box::new(attr.clone())).get_result(ctx);
        (val, Some(Box::new(attr) as AttrObj))
    }

    fn folded_f32(ctx: &Context, folded: &[Option<AttrObj>]) -> f32 {
        folded[0]
            .as_ref()
            .expect("expected folded constant")
            .downcast_ref::<FloatAttr>()
            .expect("expected FloatAttr")
            .as_value::<f32>(ctx)
            .expect("expected f32 value")
    }

    fn assert_f32_bits(actual: f32, expected: f32, label: &str) {
        if expected.is_nan() {
            assert!(actual.is_nan(), "{label}: expected NaN, got {actual:?}");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{label}: expected {expected:?} ({:#010x}), got {actual:?} ({:#010x})",
                expected.to_bits(),
                actual.to_bits()
            );
        }
    }

    #[test]
    fn exp2_precise_log2_log10_const_fold_specials_and_subnormals() {
        let mut ctx = Context::default();
        let tiny_sub = f32::from_bits(1);

        for (x, want) in [
            (-0.0_f32, 1.0_f32),
            (0.0_f32, 1.0_f32),
            (-130.0_f32, f32::from_bits(1 << 19)), // exact subnormal 2^-130
            (-149.0_f32, tiny_sub),                // smallest f32 subnormal 2^-149
            (-150.0_f32, 0.0_f32),                 // underflow to +0.0
            (f32::NEG_INFINITY, 0.0_f32),
            (f32::INFINITY, f32::INFINITY),
            (f32::NAN, f32::NAN),
        ] {
            let (v, a) = f32_const(&mut ctx, x);
            let out = Exp2PreciseOp::new(&mut ctx, v).check_fold(&ctx, &[a]);
            assert_f32_bits(folded_f32(&ctx, &out), want, "exp2_precise");
        }

        for (x, want) in [
            (1.0_f32, 0.0_f32),
            (0.0_f32, f32::NEG_INFINITY),
            (-0.0_f32, f32::NEG_INFINITY),
            (-1.0_f32, f32::NAN),
            (tiny_sub, -149.0_f32),
            (f32::INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::NAN),
            (f32::NAN, f32::NAN),
        ] {
            let (v, a) = f32_const(&mut ctx, x);
            let out = Log2Op::new(&mut ctx, v).check_fold(&ctx, &[a]);
            assert_f32_bits(folded_f32(&ctx, &out), want, "log2");
        }

        for (x, want) in [
            (1.0_f32, 0.0_f32),
            (10.0_f32, 1.0_f32),
            (1000.0_f32, 3.0_f32),
            (tiny_sub, tiny_sub.log10()),
            (0.0_f32, f32::NEG_INFINITY),
            (-0.0_f32, f32::NEG_INFINITY),
            (-1.0_f32, f32::NAN),
            (f32::INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::NAN),
            (f32::NAN, f32::NAN),
        ] {
            let (v, a) = f32_const(&mut ctx, x);
            let out = Log10Op::new(&mut ctx, v).check_fold(&ctx, &[a]);
            assert_f32_bits(folded_f32(&ctx, &out), want, "log10");
        }

        // Verify f16, bf16, and f64 arms fold accurately too.
        use crate::types::scalar::{BFloat16Type, Float16Type, Float64Type};
        let f16_ty = Float16Type::get(&ctx).to_handle();
        let bf16_ty = BFloat16Type::get(&ctx).to_handle();
        let f64_ty = Float64Type::get(&ctx).to_handle();
        for (ty, x, want_exp2, want_log2, want_log10) in [
            (f16_ty, 8.0_f64, 256.0_f64, 3.0_f64, 8.0_f32.log10() as f64),
            (bf16_ty, 8.0_f64, 256.0_f64, 3.0_f64, 8.0_f32.log10() as f64),
            (f64_ty, 8.0_f64, 256.0_f64, 3.0_f64, 8.0_f64.log10()),
        ] {
            let attr = FloatAttr::from_f64(&ctx, ty, x);
            let val = ConstantOp::new(&mut ctx, Box::new(attr.clone())).get_result(&ctx);
            let attr_opt = Some(Box::new(attr) as AttrObj);
            let s = core::slice::from_ref(&attr_opt);
            let e = Exp2PreciseOp::new(&mut ctx, val).check_fold(&ctx, s);
            let l2 = Log2Op::new(&mut ctx, val).check_fold(&ctx, s);
            let l10 = Log10Op::new(&mut ctx, val).check_fold(&ctx, s);
            let read = |f: &[Option<AttrObj>]| {
                let a = f[0].as_ref().unwrap().downcast_ref::<FloatAttr>().unwrap();
                a.float_type(&ctx).value_to_f64(a.val)
            };
            assert!((read(&e) - want_exp2).abs() < 1e-3);
            assert!((read(&l2) - want_log2).abs() < 1e-3);
            assert!((read(&l10) - want_log10).abs() < 1e-2);
        }
    }

    #[test]
    fn existing_transcendental_const_fold_signed_zeros_subnormals_and_boundaries() {
        let mut ctx = Context::default();
        let tiny_sub = f32::from_bits(1);

        // Signed-zero and subnormal preservation for odd-near-zero transcendentals.
        for x in [-0.0_f32, 0.0_f32, -tiny_sub, tiny_sub] {
            let (v, a) = f32_const(&mut ctx, x);
            let s = core::slice::from_ref(&a);
            for (name, out) in [
                ("expm1", Expm1Op::new(&mut ctx, v).check_fold(&ctx, s)),
                ("log1p", Log1pOp::new(&mut ctx, v).check_fold(&ctx, s)),
                ("tan", TanOp::new(&mut ctx, v).check_fold(&ctx, s)),
                ("tanh", TanhOp::new(&mut ctx, v).check_fold(&ctx, s)),
                ("sinh", SinhOp::new(&mut ctx, v).check_fold(&ctx, s)),
                ("asin", ArcSinOp::new(&mut ctx, v).check_fold(&ctx, s)),
                ("atan", ArcTanOp::new(&mut ctx, v).check_fold(&ctx, s)),
                ("asinh", ArcSinhOp::new(&mut ctx, v).check_fold(&ctx, s)),
                ("atanh", ArcTanhOp::new(&mut ctx, v).check_fold(&ctx, s)),
            ] {
                assert_f32_bits(folded_f32(&ctx, &out), x, name);
            }
        }

        // Domain boundaries.
        let (neg_one, neg_one_a) = f32_const(&mut ctx, -1.0);
        let (pos_one, pos_one_a) = f32_const(&mut ctx, 1.0);
        let (two, two_a) = f32_const(&mut ctx, 2.0);
        let (half, half_a) = f32_const(&mut ctx, 0.5);
        let out =
            Log1pOp::new(&mut ctx, neg_one).check_fold(&ctx, core::slice::from_ref(&neg_one_a));
        assert_f32_bits(folded_f32(&ctx, &out), f32::NEG_INFINITY, "log1p(-1)");
        let out =
            ArcTanhOp::new(&mut ctx, pos_one).check_fold(&ctx, core::slice::from_ref(&pos_one_a));
        assert_f32_bits(folded_f32(&ctx, &out), f32::INFINITY, "atanh(1)");
        let out =
            ArcTanhOp::new(&mut ctx, neg_one).check_fold(&ctx, core::slice::from_ref(&neg_one_a));
        assert_f32_bits(folded_f32(&ctx, &out), f32::NEG_INFINITY, "atanh(-1)");
        let out = ArcSinOp::new(&mut ctx, two).check_fold(&ctx, core::slice::from_ref(&two_a));
        assert_f32_bits(folded_f32(&ctx, &out), f32::NAN, "asin(2)");
        let out = ArcCosOp::new(&mut ctx, two).check_fold(&ctx, core::slice::from_ref(&two_a));
        assert_f32_bits(folded_f32(&ctx, &out), f32::NAN, "acos(2)");
        let out = ArcCoshOp::new(&mut ctx, half).check_fold(&ctx, core::slice::from_ref(&half_a));
        assert_f32_bits(folded_f32(&ctx, &out), f32::NAN, "acosh(0.5)");

        // Powf, Atan2, Hypot special identities.
        for (a, b, want) in [
            (1.0_f32, f32::NAN, 1.0_f32),
            (f32::NAN, 0.0_f32, 1.0_f32),
            (f32::NAN, -0.0_f32, 1.0_f32),
            (-1.0_f32, f32::INFINITY, 1.0_f32),
            (-1.0_f32, f32::NEG_INFINITY, 1.0_f32),
            (-2.0_f32, 0.5_f32, f32::NAN),
            (-0.0_f32, -3.0_f32, f32::NEG_INFINITY),
            (-0.0_f32, -2.0_f32, f32::INFINITY),
        ] {
            let (va, aa) = f32_const(&mut ctx, a);
            let (vb, ab) = f32_const(&mut ctx, b);
            let out = PowfOp::new(&mut ctx, va, vb).check_fold(&ctx, &[aa, ab]);
            assert_f32_bits(folded_f32(&ctx, &out), want, "powf");
        }

        for (y, x, want) in [
            (0.0_f32, 0.0_f32, 0.0_f32),
            (-0.0_f32, 0.0_f32, -0.0_f32),
            (0.0_f32, -0.0_f32, core::f32::consts::PI),
            (-0.0_f32, -0.0_f32, -core::f32::consts::PI),
        ] {
            let (vy, ay) = f32_const(&mut ctx, y);
            let (vx, ax) = f32_const(&mut ctx, x);
            let out = ArcTan2Op::new(&mut ctx, vy, vx).check_fold(&ctx, &[ay, ax]);
            assert_f32_bits(folded_f32(&ctx, &out), want, "atan2");
        }

        for (a, b, want) in [
            (f32::INFINITY, f32::NAN, f32::INFINITY),
            (f32::NEG_INFINITY, f32::NAN, f32::INFINITY),
            (f32::NAN, f32::NEG_INFINITY, f32::INFINITY),
            (-0.0_f32, -0.0_f32, 0.0_f32),
        ] {
            let (va, aa) = f32_const(&mut ctx, a);
            let (vb, ab) = f32_const(&mut ctx, b);
            let out = HypotOp::new(&mut ctx, va, vb).check_fold(&ctx, &[aa, ab]);
            assert_f32_bits(folded_f32(&ctx, &out), want, "hypot");
        }
    }

    #[test]
    fn erf_erfc_erfinv_lgamma_do_not_const_fold() {
        let mut ctx = Context::default();
        let (v, _) = f32_const(&mut ctx, 0.5);
        for op in [
            ErfOp::new(&mut ctx, v).get_operation(),
            ErfcOp::new(&mut ctx, v).get_operation(),
            ErfinvOp::new(&mut ctx, v).get_operation(),
            LgammaOp::new(&mut ctx, v).get_operation(),
        ] {
            let op_obj = Operation::get_op_dyn(op, &ctx);
            assert!(
                op_cast::<dyn ConstFoldInterface>(&*op_obj).is_none(),
                "{} should not implement ConstFoldInterface",
                op_obj.get_opid()
            );
        }
    }
}
