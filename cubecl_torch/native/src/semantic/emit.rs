//! Scalar IR replay for semantic descriptor ops and index expressions.

use super::Error;
use super::validate::{Emitter, dtype};
use crate::ir::{constant, elem, fp8_format, integer};
use cubecl_core::ir::{
    ElemType, OpInserter, Scope, UIntKind,
    dialect::{
        bitwise::{
            BitwiseAndOp, BitwiseNotOp, BitwiseOrOp, BitwiseXorOp, ShiftLeftOp, ShiftRightOp,
        },
        branch::{ConditionOp, IfOp, WhileOp},
        cmp::*,
        general::{BoolNotOp, BufferLenOp, CastOp, FpCastOp, ReinterpretCastOp, SelectOp},
        math::*,
        memory::{IndexOp, LoadOp, StoreOp},
    },
    pliron::{r#type::Typed, value::Value as IrValue},
    types::{FloatOverflowPolicy, Fp8Format, scalar::IndexType},
};
use serde_json::Value;
use std::collections::HashMap;

/// UB-free signed int64 abs: `x < 0 ? (0u64 - x as u64) as i64 : x`.
pub(crate) fn index_abs(s: &Scope, x: IrValue) -> Result<IrValue, Error> {
    let zero_i = constant(s, &serde_json::json!(0), "int64")?;
    let negative = s.register_with_result(&SLessThanOp::new(s.ctx_mut(), x, zero_i));
    let neg_i = wrapping(s, "int64", zero_i, x, |s, a, b| {
        s.register_with_result(&ISubOp::new(s.ctx_mut(), a, b))
    })?;
    Ok(s.register_with_result(&SelectOp::new(s.ctx_mut(), negative, neg_i, x)))
}

pub(crate) fn emit_predicate_with<F>(s: &Scope, v: &Value, eval_int: &F) -> Result<IrValue, Error>
where
    F: Fn(&Scope, &Value) -> Result<IrValue, Error>,
{
    Ok(match v["op"].as_str().unwrap() {
        "bool_constant" => constant(s, &v["value"], "bool")?,
        op @ ("lt" | "le" | "gt" | "ge" | "eq" | "ne") => {
            let args = v["args"].as_array().unwrap();
            let lhs = eval_int(s, &args[0])?;
            let rhs = eval_int(s, &args[1])?;
            match op {
                "lt" => s.register_with_result(&SLessThanOp::new(s.ctx_mut(), lhs, rhs)),
                "le" => s.register_with_result(&SLessThanOrEqualOp::new(s.ctx_mut(), lhs, rhs)),
                "gt" => s.register_with_result(&SGreaterThanOp::new(s.ctx_mut(), lhs, rhs)),
                "ge" => s.register_with_result(&SGreaterThanOrEqualOp::new(s.ctx_mut(), lhs, rhs)),
                "eq" => s.register_with_result(&IEqualOp::new(s.ctx_mut(), lhs, rhs)),
                "ne" => s.register_with_result(&INotEqualOp::new(s.ctx_mut(), lhs, rhs)),
                _ => unreachable!(),
            }
        }
        "not" => {
            let args = v["args"].as_array().unwrap();
            let operand = emit_predicate_with(s, &args[0], eval_int)?;
            s.register_with_result(&BoolNotOp::new(s.ctx_mut(), operand))
        }
        op @ ("and" | "or") => {
            let args = v["args"].as_array().unwrap();
            let mut result = emit_predicate_with(s, &args[0], eval_int)?;
            for arg in &args[1..] {
                let rhs = emit_predicate_with(s, arg, eval_int)?;
                result = if op == "and" {
                    s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), result, rhs))
                } else {
                    s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), result, rhs))
                };
            }
            result
        }
        _ => unreachable!(),
    })
}

pub(crate) fn index(
    s: &Scope,
    v: &Value,
    linear: IrValue,
    scalars: &[IrValue],
) -> Result<IrValue, Error> {
    Ok(match v["op"].as_str().unwrap() {
        "linear" => linear,
        "constant" => constant(s, &v["value"], "int64")?,
        "scalar" => scalars[v["slot"].as_u64().unwrap() as usize],
        "abs" => {
            let args = v["args"].as_array().unwrap();
            let operand = index(s, &args[0], linear, scalars)?;
            index_abs(s, operand)?
        }
        "where" => {
            let args = v["args"].as_array().unwrap();
            let cond =
                emit_predicate_with(s, &args[0], &|s, expr| index(s, expr, linear, scalars))?;
            let then_v = index(s, &args[1], linear, scalars)?;
            let else_v = index(s, &args[2], linear, scalars)?;
            s.register_with_result(&SelectOp::new(s.ctx_mut(), cond, then_v, else_v))
        }
        op => {
            let args = v["args"].as_array().unwrap();
            let mut result = index(s, &args[0], linear, scalars)?;
            for arg in &args[1..] {
                let rhs = index(s, arg, linear, scalars)?;
                result = match op {
                    "add" => s.register_with_result(&IAddOp::new(s.ctx_mut(), result, rhs)),
                    "mul" => s.register_with_result(&IMulOp::new(s.ctx_mut(), result, rhs)),
                    "max" => s.register_with_result(&SMaxOp::new(s.ctx_mut(), result, rhs)),
                    "min" => s.register_with_result(&SMinOp::new(s.ctx_mut(), result, rhs)),
                    "mod" => s.register_with_result(&SModFloorOp::new(s.ctx_mut(), result, rhs)),
                    "floor_div" => {
                        // Positive divisor: adjust a truncating quotient only for a
                        // negative remainder. Avoid a-rem, which can overflow near i64::MIN.
                        let quotient =
                            s.register_with_result(&SDivOp::new(s.ctx_mut(), result, rhs));
                        let remainder =
                            s.register_with_result(&SRemOp::new(s.ctx_mut(), result, rhs));
                        let zero = constant(s, &serde_json::json!(0), "int64")?;
                        let one = constant(s, &serde_json::json!(1), "int64")?;
                        let negative =
                            s.register_with_result(&SLessThanOp::new(s.ctx_mut(), remainder, zero));
                        let adjusted =
                            s.register_with_result(&ISubOp::new(s.ctx_mut(), quotient, one));
                        s.register_with_result(&SelectOp::new(
                            s.ctx_mut(),
                            negative,
                            adjusted,
                            quotient,
                        ))
                    }
                    _ => unreachable!(),
                };
            }
            result
        }
    })
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Float,
    Signed,
    Unsigned,
    Bool,
}
/// How a value dtype computes: it selects each op's instruction.
pub(crate) fn kind(ty: &str) -> Kind {
    match integer(ty) {
        None => Kind::Float,
        Some((_, 1)) => Kind::Bool,
        Some((true, _)) => Kind::Signed,
        Some((false, _)) => Kind::Unsigned,
    }
}
/// Test-only, from `validate_reads`: report an index past the access's buffer.
pub(crate) fn validate_access(s: &Scope, op: &Value, index: IrValue) {
    let buffer = op["buffer"].as_u64().unwrap() as usize;
    let length = s.register_with_result(&BufferLenOp::new(s.ctx_mut(), buffer));
    cubecl_core::io::validate_index::expand(s, "buffer", index.into(), length.into(), "tile");
}

/// The unsigned type of the same width for a signed dtype. C++ signed overflow
/// and left shifts into or of the sign bit are undefined, and NVRTC folds
/// compares on them, so signed add, sub, mul, neg and left shift run in this
/// type, where they wrap as eager's do.
fn wrapping_type(ty: &str) -> Option<ElemType> {
    match ty {
        "int8" => Some(ElemType::UInt(UIntKind::U8)),
        "int16" => Some(ElemType::UInt(UIntKind::U16)),
        "int32" => Some(ElemType::UInt(UIntKind::U32)),
        "int64" => Some(ElemType::UInt(UIntKind::U64)),
        _ => None,
    }
}
/// `op(a, b)` for integers of `ty`, computed in its wrapping type when it has
/// one. The reinterpretations are free on the GPU.
pub(crate) fn wrapping(
    s: &Scope,
    ty: &str,
    a: IrValue,
    b: IrValue,
    op: impl Fn(&Scope, IrValue, IrValue) -> IrValue,
) -> Result<IrValue, Error> {
    let Some(unsigned) = wrapping_type(ty) else {
        return Ok(op(s, a, b));
    };
    let reinterpret = |to: ElemType, v: IrValue| {
        let to = to.to_type(s.ctx());
        s.register_with_result(&ReinterpretCastOp::new(s.ctx_mut(), to, v))
    };
    let result = op(s, reinterpret(unsigned, a), reinterpret(unsigned, b));
    Ok(reinterpret(elem(ty)?, result))
}
/// The kind of an emitted value, from its IR element type.
fn value_kind(s: &Scope, v: IrValue) -> Result<Kind, Error> {
    let ty = v.get_type(s.ctx());
    for name in [
        "float32", "float64", "bool", "int8", "int16", "int32", "int64", "uint8",
    ] {
        if elem(name)?.to_type(s.ctx()) == ty {
            return Ok(kind(name));
        }
    }
    Err("comparison of an unsupported value type".into())
}
/// `a <name> b` for two values of one kind, with a bool result. Bool orders
/// False < True through an unsigned comparison of 0/1.
fn compare(s: &Scope, name: &str, kind: Kind, a: IrValue, b: IrValue) -> Result<IrValue, Error> {
    macro_rules! op {
        ($t:ty) => {
            s.register_with_result(&<$t>::new(s.ctx_mut(), a, b))
        };
    }
    Ok(match (kind, name) {
        (Kind::Bool, "eq") => op!(BoolEqualOp),
        (Kind::Bool, "ne") => op!(BoolNotEqualOp),
        (Kind::Bool, _) => {
            let byte = elem("uint8")?.to_type(s.ctx());
            let a = s.register_with_result(&CastOp::new(s.ctx_mut(), byte, a));
            let b = s.register_with_result(&CastOp::new(s.ctx_mut(), byte, b));
            return compare(s, name, Kind::Unsigned, a, b);
        }
        (Kind::Float, "eq") => op!(FEqualOp),
        (Kind::Float, "ne") => op!(FNotEqualOp),
        (Kind::Float, "lt") => op!(FLessThanOp),
        (Kind::Float, "le") => op!(FLessThanOrEqualOp),
        (Kind::Float, "gt") => op!(FGreaterThanOp),
        (Kind::Float, "ge") => op!(FGreaterThanOrEqualOp),
        (_, "eq") => op!(IEqualOp),
        (_, "ne") => op!(INotEqualOp),
        (Kind::Signed, "lt") => op!(SLessThanOp),
        (Kind::Signed, "le") => op!(SLessThanOrEqualOp),
        (Kind::Signed, "gt") => op!(SGreaterThanOp),
        (Kind::Signed, "ge") => op!(SGreaterThanOrEqualOp),
        (Kind::Unsigned, "lt") => op!(ULessThanOp),
        (Kind::Unsigned, "le") => op!(ULessThanOrEqualOp),
        (Kind::Unsigned, "gt") => op!(UGreaterThanOp),
        (Kind::Unsigned, "ge") => op!(UGreaterThanOrEqualOp),
        _ => return Err(format!("unsupported comparison {name}").into()),
    })
}
/// Integer division and C remainder as eager CUDA for every nonzero divisor.
/// A zero divisor is replaced by 1 before dividing, as Triton's floordiv does:
/// the result is unspecified, but NVRTC cannot exploit a division by zero.
fn divide(s: &Scope, name: &str, ty: &str, a: IrValue, b: IrValue) -> Result<IrValue, Error> {
    let signed = kind(ty) == Kind::Signed;
    let int = |v: i64| constant(s, &serde_json::json!(v), ty);
    let zero = int(0)?;
    let is_zero = compare(s, "eq", kind(ty), b, zero)?;
    let b = s.register_with_result(&SelectOp::new(s.ctx_mut(), is_zero, int(1)?, b));
    let quotient = || {
        if signed {
            s.register_with_result(&SDivOp::new(s.ctx_mut(), a, b))
        } else {
            s.register_with_result(&UDivOp::new(s.ctx_mut(), a, b))
        }
    };
    let remainder = || {
        if signed {
            s.register_with_result(&SRemOp::new(s.ctx_mut(), a, b))
        } else {
            s.register_with_result(&URemOp::new(s.ctx_mut(), a, b))
        }
    };
    Ok(match name {
        "mod" => remainder(),
        "floordiv" if signed => {
            // c10::div_floor_integer: one less when the remainder is nonzero
            // and its sign differs from the divisor's.
            let q = quotient();
            let r = remainder();
            let inexact = compare(s, "ne", Kind::Signed, r, zero)?;
            let r_negative = compare(s, "lt", Kind::Signed, r, zero)?;
            let b_negative = compare(s, "lt", Kind::Signed, b, zero)?;
            let signs = compare(s, "ne", Kind::Bool, r_negative, b_negative)?;
            let adjust = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), inexact, signs));
            let lower = s.register_with_result(&ISubOp::new(s.ctx_mut(), q, int(1)?));
            s.register_with_result(&SelectOp::new(s.ctx_mut(), adjust, lower, q))
        }
        // truncdiv; unsigned floor division truncates too.
        _ => quotient(),
    })
}
/// `a << b` or `a >> b` as eager CUDA: an amount below 0 or at least the
/// width gives 0, or the sign fill for a signed right shift. The amount is
/// clamped before shifting, so no shift is out of range for NVRTC to exploit.
fn shift(s: &Scope, left: bool, ty: &str, a: IrValue, b: IrValue) -> Result<IrValue, Error> {
    let (signed, width) = integer(ty).ok_or("shift of a non-integer")?;
    let int = |v: i64| constant(s, &serde_json::json!(v), ty);
    let zero = int(0)?;
    let in_range = {
        let below = compare(s, "lt", kind(ty), b, int(i64::from(width))?)?;
        if signed {
            let nonnegative = compare(s, "ge", Kind::Signed, b, zero)?;
            s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), nonnegative, below))
        } else {
            below
        }
    };
    let amount = s.register_with_result(&SelectOp::new(s.ctx_mut(), in_range, b, zero));
    let (shifted, outside) = if left {
        let shifted = wrapping(s, ty, a, amount, |s, a, b| {
            s.register_with_result(&ShiftLeftOp::new(s.ctx_mut(), a, b))
        })?;
        (shifted, zero)
    } else {
        let shifted = s.register_with_result(&ShiftRightOp::new(s.ctx_mut(), a, amount));
        let fill = if signed {
            let last = int(i64::from(width) - 1)?;
            s.register_with_result(&ShiftRightOp::new(s.ctx_mut(), a, last))
        } else {
            zero
        };
        (shifted, fill)
    };
    Ok(s.register_with_result(&SelectOp::new(s.ctx_mut(), in_range, shifted, outside)))
}
pub(crate) fn emit(
    s: &Scope,
    ops: &[Value],
    arrays: &[IrValue],
    linear: IrValue,
    scalars: &[IrValue],
    values: &mut HashMap<String, IrValue>,
) -> Result<(), Error> {
    emit_with(s, ops, arrays, linear, scalars, values, emit)
}
pub(crate) fn emit_with(
    s: &Scope,
    ops: &[Value],
    arrays: &[IrValue],
    linear: IrValue,
    scalars: &[IrValue],
    values: &mut HashMap<String, IrValue>,
    region_emit: Emitter,
) -> Result<(), Error> {
    for op in ops {
        let name = op["op"].as_str().unwrap();
        let ty = dtype(op)?;
        let args: Vec<_> = op["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| values[a.as_str().unwrap()])
            .collect();
        macro_rules! unary {
            ($t:ty) => {
                s.register_with_result(&<$t>::new(s.ctx_mut(), args[0]))
            };
        }
        macro_rules! binary {
            ($t:ty) => {
                s.register_with_result(&<$t>::new(s.ctx_mut(), args[0], args[1]))
            };
        }
        macro_rules! wrapping {
            ($t:ty, $a:expr, $b:expr) => {
                wrapping(s, ty, $a, $b, |s, a, b| {
                    s.register_with_result(&<$t>::new(s.ctx_mut(), a, b))
                })?
            };
        }
        // Integer and bool results select the integer instruction of an op.
        let int = kind(ty) != Kind::Float;
        let out = match name {
            "constant" => constant(s, &op["value"], ty)?,
            "index" => index(s, &op["index"], linear, scalars)?,
            // Float scalar values travel as their bit pattern in an i64 metadata slot.
            "scalar_value" => s.register_with_result(&ReinterpretCastOp::new(
                s.ctx_mut(),
                elem("float64")?.to_type(s.ctx()),
                scalars[op["slot"].as_u64().unwrap() as usize],
            )),
            "bitcast" => s.register_with_result(&ReinterpretCastOp::new(
                s.ctx_mut(),
                elem(ty)?.to_type(s.ctx()),
                args[0],
            )),
            "cast" => {
                let dst_ty = elem(ty)?.to_type(s.ctx());
                if let Some(dst_fp8) = fp8_format(ty) {
                    let policy = match (dst_fp8, op["overflow"].as_str()) {
                        (Fp8Format::E4M3, Some("saturate_finite")) => {
                            FloatOverflowPolicy::SaturateFinite
                        }
                        (Fp8Format::E5M2, Some("saturate_finite")) => {
                            FloatOverflowPolicy::SaturateFinite
                        }
                        (Fp8Format::E5M2, Some("overflow_to_inf")) => {
                            FloatOverflowPolicy::OverflowToInf
                        }
                        _ => return Err("invalid fp8 cast overflow policy".into()),
                    };
                    s.register_with_result(&FpCastOp::new(s.ctx_mut(), dst_ty, args[0], policy))
                } else if matches!(
                    Fp8Format::of_type(s.ctx(), args[0].get_type(s.ctx())),
                    Some(Fp8Format::E4M3 | Fp8Format::E5M2)
                ) {
                    s.register_with_result(&FpCastOp::new(
                        s.ctx_mut(),
                        dst_ty,
                        args[0],
                        FloatOverflowPolicy::DecodePreserve,
                    ))
                } else {
                    s.register_with_result(&CastOp::new(s.ctx_mut(), dst_ty, args[0]))
                }
            }
            "load" | "store" => {
                let idx = index(s, &op["index"], linear, scalars)?;
                let idx = s.register_with_result(&CastOp::new(
                    s.ctx_mut(),
                    IndexType::get(s.ctx()).to_handle(),
                    idx,
                ));
                if op["validate"] == true {
                    validate_access(s, op, idx);
                }
                let ptr = s.register_with_result(&IndexOp::new(
                    s.ctx_mut(),
                    arrays[op["buffer"].as_u64().unwrap() as usize],
                    idx,
                    None,
                ));
                if name == "store" {
                    s.register(&StoreOp::new(s.ctx_mut(), ptr, args[0]));
                    continue;
                }
                let load = LoadOp::new(s.ctx_mut(), ptr);
                if op["streaming"] == true {
                    load.set_streaming(s.ctx());
                } else if op["retained"] == true {
                    load.set_retained(s.ctx());
                }
                s.register_with_result(&load)
            }
            "sin" => unary!(SinOp),
            "cos" => unary!(CosOp),
            "tan" => unary!(TanOp),
            "tanh" => unary!(TanhOp),
            "sinh" => unary!(SinhOp),
            "cosh" => unary!(CoshOp),
            "asin" => unary!(ArcSinOp),
            "acos" => unary!(ArcCosOp),
            "atan" => unary!(ArcTanOp),
            "atan2" => binary!(ArcTan2Op),
            "asinh" => unary!(ArcSinhOp),
            "acosh" => unary!(ArcCoshOp),
            "atanh" => unary!(ArcTanhOp),
            "exp" => unary!(ExpOp),
            // Precise subnormal-preserving 2^x (distinct from approximate `Exp2Op`).
            "exp2" => unary!(Exp2PreciseOp),
            "expm1" => unary!(Expm1Op),
            "log" => unary!(LogOp),
            "log2" => unary!(Log2Op),
            "log10" => unary!(Log10Op),
            "log1p" => unary!(Log1pOp),
            "erf" => unary!(ErfOp),
            "erfc" => unary!(ErfcOp),
            "erfinv" => unary!(ErfinvOp),
            "lgamma" => unary!(LgammaOp),
            "pow" => binary!(PowfOp),
            "hypot" => binary!(HypotOp),
            "ldexp" => binary!(LdexpOp),
            "sqrt" => unary!(SqrtOp),
            "rsqrt" => unary!(RsqrtOp),
            "reciprocal" => {
                let one = constant(s, &serde_json::json!(1.0), ty)?;
                s.register_with_result(&FDivOp::new(s.ctx_mut(), one, args[0]))
            }
            "add" if int => wrapping!(IAddOp, args[0], args[1]),
            "add" => binary!(FAddOp),
            "sub" if int => wrapping!(ISubOp, args[0], args[1]),
            "sub" => binary!(FSubOp),
            "mul" if int => wrapping!(IMulOp, args[0], args[1]),
            "mul" => binary!(FMulOp),
            "neg" if int => {
                // Two's complement 0 - a, wrapping at the minimum as eager.
                let zero = constant(s, &serde_json::json!(0), ty)?;
                wrapping!(ISubOp, zero, args[0])
            }
            "neg" => unary!(FNegOp),
            "abs" => match kind(ty) {
                // fabs (PTX abs.f32): clears the sign bit; NaN payload open.
                Kind::Float => unary!(FAbsOp),
                // a < 0 ? 0 - a : a, wrapping at the minimum as eager; C++ abs on
                // int is undefined there.
                Kind::Signed => {
                    let zero = constant(s, &serde_json::json!(0), ty)?;
                    let negated = wrapping!(ISubOp, zero, args[0]);
                    let negative = compare(s, "lt", Kind::Signed, args[0], zero)?;
                    s.register_with_result(&SelectOp::new(s.ctx_mut(), negative, negated, args[0]))
                }
                _ => args[0],
            },
            "truediv" => binary!(FDivOp),
            // fma(), __fmul_rn and __fdiv_rn in CUDA C++: unaffected by --fmad and
            // --prec-div.
            "fma" => s.register_with_result(&FmaOp::new(s.ctx_mut(), args[0], args[1], args[2])),
            "mul_rn" => binary!(FMulRnOp),
            "div_rn" => binary!(FDivRnOp),
            // NaN-propagating, -0 < +0: PTX max/min.NaN.f32 on sm_80+, as
            // Triton's tl.maximum/minimum(..., PropagateNan.ALL).
            "maximum" | "minimum" => {
                let max = name == "maximum";
                match kind(ty) {
                    Kind::Float if max => binary!(FMaxNanOp),
                    Kind::Float => binary!(FMinNanOp),
                    Kind::Signed if max => binary!(SMaxOp),
                    Kind::Signed => binary!(SMinOp),
                    Kind::Unsigned if max => binary!(UMaxOp),
                    Kind::Unsigned => binary!(UMinOp),
                    // False < True.
                    Kind::Bool if max => binary!(BitwiseOrOp),
                    Kind::Bool => binary!(BitwiseAndOp),
                }
            }
            // Non-NaN-propagating float max (`fmaxf`/`fmax`, IEEE maxNum):
            // matches PyTorch/Inductor `ops.fmaximum`.
            "fmaximum" => binary!(FMaxOp),
            "bitwise_and" => binary!(BitwiseAndOp),
            "bitwise_or" => binary!(BitwiseOrOp),
            "bitwise_xor" if kind(ty) == Kind::Bool => binary!(BoolNotEqualOp),
            "bitwise_xor" => binary!(BitwiseXorOp),
            // Never C++ `~` on a bool: it promotes to int and is always nonzero.
            "bitwise_not" if kind(ty) == Kind::Bool => unary!(BoolNotOp),
            "bitwise_not" => unary!(BitwiseNotOp),
            // CUDA fmod: exact, unaffected by --fmad. Never FModFloorOp, whose
            // a - floor(a/b)*b is inexact for large quotients.
            "fmod" | "mod" if kind(ty) == Kind::Float => binary!(FRemOp),
            "truncdiv" | "floordiv" | "mod" => divide(s, name, ty, args[0], args[1])?,
            "bitwise_left_shift" | "bitwise_right_shift" => {
                shift(s, name == "bitwise_left_shift", ty, args[0], args[1])?
            }
            "isnan" => unary!(IsNanOp),
            "isinf" => unary!(IsInfOp),
            // floor, ceil, trunc and rint in CUDA C++; exact, so float16/bfloat16
            // values rounded in float32 store unchanged.
            "floor" => unary!(FloorOp),
            "ceil" => unary!(CeilOp),
            "trunc" => unary!(TruncOp),
            "round" => unary!(RoundOp),
            "eq" | "ne" | "lt" | "le" | "gt" | "ge" => {
                compare(s, name, value_kind(s, args[0])?, args[0], args[1])?
            }
            "where" => {
                s.register_with_result(&SelectOp::new(s.ctx_mut(), args[0], args[1], args[2]))
            }
            "bucketize" => emit_bucketize(s, op, &args, arrays, linear, scalars)?,
            "masked" => {
                let local = s.create_local_mut(elem(ty)?.to_type(s.ctx()), None);
                let branch = IfOp::new(s.ctx_mut(), args[0]);
                {
                    let child =
                        s.branch_child(OpInserter::new_at_block_end(branch.then_block(s.ctx())));
                    let mut inner = values.clone();
                    region_emit(
                        &child,
                        op["body"].as_array().unwrap(),
                        arrays,
                        linear,
                        scalars,
                        &mut inner,
                    )?;
                    child.register(&StoreOp::new(
                        child.ctx_mut(),
                        local,
                        inner[op["result"].as_str().unwrap()],
                    ));
                    child.terminate_yield();
                }
                {
                    let child =
                        s.branch_child(OpInserter::new_at_block_end(branch.else_block(s.ctx())));
                    let fill = constant(&child, &op["other"], ty)?;
                    child.register(&StoreOp::new(child.ctx_mut(), local, fill));
                    child.terminate_yield();
                }
                s.register(&branch);
                s.register_with_result(&LoadOp::new(s.ctx_mut(), local))
            }
            _ => unreachable!(),
        };
        values.insert(op["id"].as_str().unwrap().into(), out);
    }
    Ok(())
}

/// Lockstep binary search in signed 64-bit address arithmetic matching pinned
/// PyTorch Inductor ``triton_helpers.bucketize_binary_search`` with explicit
/// logical sorter bounds, storage bounds, and INT32 output range safety.
fn emit_bucketize(
    s: &Scope,
    op: &Value,
    args: &[IrValue],
    arrays: &[IrValue],
    linear: IrValue,
    scalars: &[IrValue],
) -> Result<IrValue, Error> {
    let out_ty = dtype(op)?;
    let cmp_ty = op["compare_dtype"].as_str().unwrap();
    let cmp_sem_ty = op
        .get("compare_semantic_dtype")
        .and_then(Value::as_str)
        .unwrap_or(cmp_ty);
    let cmp_kind = kind(cmp_ty);
    let cmp_ir_ty = elem(cmp_ty)?.to_type(s.ctx());
    let cmp_sem_ir_ty = elem(cmp_sem_ty)?.to_type(s.ctx());
    let right = op["right"].as_bool().unwrap();
    let val = args[0];
    let b_idx = args[1];
    let b_buf = op["boundaries_buffer"].as_u64().unwrap() as usize;
    let b_size = index(s, &op["boundaries_size"], linear, scalars)?;
    let b_stor = index(s, &op["boundaries_storage_size"], linear, scalars)?;
    let b_stride = index(s, &op["boundaries_stride"], linear, scalars)?;
    let has_sorter = op.get("sorter_buffer").is_some_and(|v| !v.is_null());
    let (s_idx, s_buf, s_stor, s_stride) = if has_sorter {
        (
            Some(args[2]),
            Some(op["sorter_buffer"].as_u64().unwrap() as usize),
            Some(index(s, &op["sorter_storage_size"], linear, scalars)?),
            Some(index(s, &op["sorter_stride"], linear, scalars)?),
        )
    } else {
        (None, None, None, None)
    };

    let i64_ty = elem("int64")?.to_type(s.ctx());
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(s.ctx());
    let zero_i64 = constant(s, &serde_json::json!(0), "int64")?;
    let one_i64 = constant(s, &serde_json::json!(1), "int64")?;
    let i64_max = constant(s, &serde_json::json!(i64::MAX), "int64")?;
    let one_u64 = s.register_with_result(&CastOp::new(s.ctx_mut(), u64_ty, one_i64));

    // Loop-invariant preconditions: non-negative extents/storage/strides and
    // overflow-free `(b_size - 1) * stride <= i64::MAX` so `mid * stride` and
    // `mid_elem * stride` can never overflow signed 64-bit arithmetic.
    let max_b_size = if out_ty == "int32" {
        constant(s, &serde_json::json!(i32::MAX as i64), "int64")?
    } else {
        constant(s, &serde_json::json!(i64::MAX - 1), "int64")?
    };
    let b_size_ge0 =
        s.register_with_result(&SGreaterThanOrEqualOp::new(s.ctx_mut(), b_size, zero_i64));
    let b_size_le_max =
        s.register_with_result(&SLessThanOrEqualOp::new(s.ctx_mut(), b_size, max_b_size));
    let b_stor_ge0 =
        s.register_with_result(&SGreaterThanOrEqualOp::new(s.ctx_mut(), b_stor, zero_i64));
    let b_stride_ge0 =
        s.register_with_result(&SGreaterThanOrEqualOp::new(s.ctx_mut(), b_stride, zero_i64));
    let b_size_le1 = s.register_with_result(&SLessThanOrEqualOp::new(s.ctx_mut(), b_size, one_i64));
    let b_stride_pos =
        s.register_with_result(&SGreaterThanOp::new(s.ctx_mut(), b_stride, zero_i64));
    let b_stride_safe =
        s.register_with_result(&SelectOp::new(s.ctx_mut(), b_stride_pos, b_stride, one_i64));
    let b_max_idx = s.register_with_result(&SDivOp::new(s.ctx_mut(), i64_max, b_stride_safe));
    let b_last = wrapping(s, "int64", b_size, one_i64, |s, x, y| {
        s.register_with_result(&ISubOp::new(s.ctx_mut(), x, y))
    })?;
    let b_last_fits =
        s.register_with_result(&SLessThanOrEqualOp::new(s.ctx_mut(), b_last, b_max_idx));
    let b_stride_zero = s.register_with_result(&IEqualOp::new(s.ctx_mut(), b_stride, zero_i64));
    let b_trivial =
        s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), b_size_le1, b_stride_zero));
    let b_mul_ok = s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), b_trivial, b_last_fits));
    let mut precond =
        s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), b_size_ge0, b_size_le_max));
    precond = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), precond, b_stor_ge0));
    precond = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), precond, b_stride_ge0));
    precond = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), precond, b_mul_ok));
    if let (Some(ss), Some(sst)) = (s_stor, s_stride) {
        let s_stor_ge0 =
            s.register_with_result(&SGreaterThanOrEqualOp::new(s.ctx_mut(), ss, zero_i64));
        let s_stride_ge0 =
            s.register_with_result(&SGreaterThanOrEqualOp::new(s.ctx_mut(), sst, zero_i64));
        let s_stride_pos = s.register_with_result(&SGreaterThanOp::new(s.ctx_mut(), sst, zero_i64));
        let s_stride_safe =
            s.register_with_result(&SelectOp::new(s.ctx_mut(), s_stride_pos, sst, one_i64));
        let s_max_idx = s.register_with_result(&SDivOp::new(s.ctx_mut(), i64_max, s_stride_safe));
        let s_last_fits =
            s.register_with_result(&SLessThanOrEqualOp::new(s.ctx_mut(), b_last, s_max_idx));
        let s_stride_zero = s.register_with_result(&IEqualOp::new(s.ctx_mut(), sst, zero_i64));
        let s_trivial =
            s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), b_size_le1, s_stride_zero));
        let s_mul_ok =
            s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), s_trivial, s_last_fits));
        precond = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), precond, s_stor_ge0));
        precond = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), precond, s_stride_ge0));
        precond = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), precond, s_mul_ok));
    }
    s.register(&crate::require::RequireOp::new(s.ctx_mut(), precond));

    let val_is_nan = if cmp_kind == Kind::Float {
        Some(s.register_with_result(&IsNanOp::new(s.ctx_mut(), val)))
    } else {
        None
    };

    let low_var = s.create_local_mut(i64_ty, None);
    let high_var = s.create_local_mut(i64_ty, None);
    let range_var = s.create_local_mut(i64_ty, None);
    s.register(&StoreOp::new(s.ctx_mut(), low_var, zero_i64));
    s.register(&StoreOp::new(s.ctx_mut(), high_var, b_size));
    let init_range = wrapping(s, "int64", b_size, one_i64, |s, x, y| {
        s.register_with_result(&IAddOp::new(s.ctx_mut(), x, y))
    })?;
    s.register(&StoreOp::new(s.ctx_mut(), range_var, init_range));

    let while_op = WhileOp::new(s.ctx_mut());
    {
        let cond_scope =
            s.branch_child(OpInserter::new_at_block_end(while_op.before_block(s.ctx())));
        let cur_range =
            cond_scope.register_with_result(&LoadOp::new(cond_scope.ctx_mut(), range_var));
        let keep_going = cond_scope.register_with_result(&SGreaterThanOp::new(
            cond_scope.ctx_mut(),
            cur_range,
            one_i64,
        ));
        cond_scope.register(&ConditionOp::new(cond_scope.ctx_mut(), keep_going));
    }
    {
        let body = s.branch_child(OpInserter::new_at_block_end(while_op.after_block(s.ctx())));
        let low = body.register_with_result(&LoadOp::new(body.ctx_mut(), low_var));
        let high = body.register_with_result(&LoadOp::new(body.ctx_mut(), high_var));
        let cur_range = body.register_with_result(&LoadOp::new(body.ctx_mut(), range_var));

        // mid = low + ((u64)(high - low) >> 1): overflow-safe for all 0 <= low <= high.
        let diff = wrapping(&body, "int64", high, low, |s, x, y| {
            s.register_with_result(&ISubOp::new(s.ctx_mut(), x, y))
        })?;
        let diff_u = body.register_with_result(&CastOp::new(body.ctx_mut(), u64_ty, diff));
        let half_u = body.register_with_result(&ShiftRightOp::new(body.ctx_mut(), diff_u, one_u64));
        let half = body.register_with_result(&CastOp::new(body.ctx_mut(), i64_ty, half_u));
        let mid = wrapping(&body, "int64", low, half, |s, x, y| {
            s.register_with_result(&IAddOp::new(s.ctx_mut(), x, y))
        })?;

        let mid_ge0 =
            body.register_with_result(&SGreaterThanOrEqualOp::new(body.ctx_mut(), mid, zero_i64));
        let mid_lt_n = body.register_with_result(&SLessThanOp::new(body.ctx_mut(), mid, b_size));
        let mid_valid =
            body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), mid_ge0, mid_lt_n));

        let (b_addr, mask) = if let (Some(si), Some(sb), Some(ss), Some(sst)) =
            (s_idx, s_buf, s_stor, s_stride)
        {
            let s_off = wrapping(&body, "int64", mid, sst, |s, x, y| {
                s.register_with_result(&IMulOp::new(s.ctx_mut(), x, y))
            })?;
            let s_addr = wrapping(&body, "int64", si, s_off, |s, x, y| {
                s.register_with_result(&IAddOp::new(s.ctx_mut(), x, y))
            })?;
            // Since `s_off >= 0` is proven by the loop-invariant stride-product
            // precondition, signed addition `si + s_off` overflows iff `s_addr < si`.
            let s_no_ovf =
                body.register_with_result(&SGreaterThanOrEqualOp::new(body.ctx_mut(), s_addr, si));
            let s_ge0 = body.register_with_result(&SGreaterThanOrEqualOp::new(
                body.ctx_mut(),
                s_addr,
                zero_i64,
            ));
            let s_lt = body.register_with_result(&SLessThanOp::new(body.ctx_mut(), s_addr, ss));
            let s_in0 = body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), s_ge0, s_lt));
            let s_in =
                body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), s_in0, s_no_ovf));
            let s_mask =
                body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), mid_valid, s_in));

            let mid_elem_var = body.create_local_mut(i64_ty, None);
            let s_if = IfOp::new(body.ctx_mut(), s_mask);
            {
                let then_s =
                    body.branch_child(OpInserter::new_at_block_end(s_if.then_block(body.ctx())));
                let s_idx_cast = then_s.register_with_result(&CastOp::new(
                    then_s.ctx_mut(),
                    IndexType::get(then_s.ctx()).to_handle(),
                    s_addr,
                ));
                let s_ptr = then_s.register_with_result(&IndexOp::new(
                    then_s.ctx_mut(),
                    arrays[sb],
                    s_idx_cast,
                    None,
                ));
                let s_raw = then_s.register_with_result(&LoadOp::new(then_s.ctx_mut(), s_ptr));
                let s_i64 = if s_raw.get_type(then_s.ctx()) == i64_ty {
                    s_raw
                } else {
                    then_s.register_with_result(&CastOp::new(then_s.ctx_mut(), i64_ty, s_raw))
                };
                then_s.register(&StoreOp::new(then_s.ctx_mut(), mid_elem_var, s_i64));
                then_s.terminate_yield();
            }
            {
                let else_s =
                    body.branch_child(OpInserter::new_at_block_end(s_if.else_block(body.ctx())));
                else_s.register(&StoreOp::new(else_s.ctx_mut(), mid_elem_var, zero_i64));
                else_s.terminate_yield();
            }
            body.register(&s_if);
            let mid_elem = body.register_with_result(&LoadOp::new(body.ctx_mut(), mid_elem_var));

            // Logical sorter bounds check (0 <= mid_elem < b_size) AND storage bounds check.
            // Use wrapping 64-bit arithmetic so malformed extreme sorter entries (e.g. i64::MAX)
            // never cause signed-overflow UB before bounds checks execute.
            let me_ge0 = body.register_with_result(&SGreaterThanOrEqualOp::new(
                body.ctx_mut(),
                mid_elem,
                zero_i64,
            ));
            let me_lt =
                body.register_with_result(&SLessThanOp::new(body.ctx_mut(), mid_elem, b_size));
            let me_ok =
                body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), me_ge0, me_lt));

            let b_off = wrapping(&body, "int64", mid_elem, b_stride, |s, x, y| {
                s.register_with_result(&IMulOp::new(s.ctx_mut(), x, y))
            })?;
            let b_addr = wrapping(&body, "int64", b_idx, b_off, |s, x, y| {
                s.register_with_result(&IAddOp::new(s.ctx_mut(), x, y))
            })?;
            let b_no_ovf = body.register_with_result(&SGreaterThanOrEqualOp::new(
                body.ctx_mut(),
                b_addr,
                b_idx,
            ));
            let b_ge0 = body.register_with_result(&SGreaterThanOrEqualOp::new(
                body.ctx_mut(),
                b_addr,
                zero_i64,
            ));
            let b_lt = body.register_with_result(&SLessThanOp::new(body.ctx_mut(), b_addr, b_stor));
            let b_in0 = body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), b_ge0, b_lt));
            let b_in =
                body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), b_in0, b_no_ovf));
            let m0 = body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), s_mask, me_ok));
            let mask = body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), m0, b_in));
            (b_addr, mask)
        } else {
            let b_off = wrapping(&body, "int64", mid, b_stride, |s, x, y| {
                s.register_with_result(&IMulOp::new(s.ctx_mut(), x, y))
            })?;
            let b_addr = wrapping(&body, "int64", b_idx, b_off, |s, x, y| {
                s.register_with_result(&IAddOp::new(s.ctx_mut(), x, y))
            })?;
            let b_no_ovf = body.register_with_result(&SGreaterThanOrEqualOp::new(
                body.ctx_mut(),
                b_addr,
                b_idx,
            ));
            let b_ge0 = body.register_with_result(&SGreaterThanOrEqualOp::new(
                body.ctx_mut(),
                b_addr,
                zero_i64,
            ));
            let b_lt = body.register_with_result(&SLessThanOp::new(body.ctx_mut(), b_addr, b_stor));
            let b_in0 = body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), b_ge0, b_lt));
            let b_in =
                body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), b_in0, b_no_ovf));
            let mask =
                body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), mid_valid, b_in));
            (b_addr, mask)
        };

        let bound_var = body.create_local_mut(cmp_ir_ty, None);
        let b_if = IfOp::new(body.ctx_mut(), mask);
        {
            let then_b =
                body.branch_child(OpInserter::new_at_block_end(b_if.then_block(body.ctx())));
            let b_idx_cast = then_b.register_with_result(&CastOp::new(
                then_b.ctx_mut(),
                IndexType::get(then_b.ctx()).to_handle(),
                b_addr,
            ));
            let b_ptr = then_b.register_with_result(&IndexOp::new(
                then_b.ctx_mut(),
                arrays[b_buf],
                b_idx_cast,
                None,
            ));
            let b_raw = then_b.register_with_result(&LoadOp::new(then_b.ctx_mut(), b_ptr));
            // Preserve semantic promotion rounding (e.g. int32 -> fp16/bf16) before
            // widening to the FP32 comparison type when cmp_sem_ty != cmp_ty.
            let b_sem = if cmp_sem_ty != cmp_ty && b_raw.get_type(then_b.ctx()) != cmp_sem_ir_ty {
                then_b.register_with_result(&CastOp::new(then_b.ctx_mut(), cmp_sem_ir_ty, b_raw))
            } else {
                b_raw
            };
            let b_cmp = if b_sem.get_type(then_b.ctx()) == cmp_ir_ty {
                b_sem
            } else {
                then_b.register_with_result(&CastOp::new(then_b.ctx_mut(), cmp_ir_ty, b_sem))
            };
            then_b.register(&StoreOp::new(then_b.ctx_mut(), bound_var, b_cmp));
            then_b.terminate_yield();
        }
        {
            let else_b =
                body.branch_child(OpInserter::new_at_block_end(b_if.else_block(body.ctx())));
            let zero_cmp = if cmp_kind == Kind::Bool {
                constant(&else_b, &serde_json::json!(false), "bool")?
            } else {
                constant(&else_b, &serde_json::json!(0), cmp_ty)?
            };
            else_b.register(&StoreOp::new(else_b.ctx_mut(), bound_var, zero_cmp));
            else_b.terminate_yield();
        }
        body.register(&b_if);
        let bound_val = body.register_with_result(&LoadOp::new(body.ctx_mut(), bound_var));

        let cmp_op = if right { "ge" } else { "gt" };
        let cmp = compare(&body, cmp_op, cmp_kind, val, bound_val)?;
        let is_above = if let Some(nan_flag) = val_is_nan {
            body.register_with_result(&BitwiseOrOp::new(body.ctx_mut(), cmp, nan_flag))
        } else {
            cmp
        };
        let go_right =
            body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), is_above, mask));
        let mid_plus_1 = wrapping(&body, "int64", mid, one_i64, |s, x, y| {
            s.register_with_result(&IAddOp::new(s.ctx_mut(), x, y))
        })?;
        // Match pinned triton_helpers.bucketize_binary_search:
        // low = where(is_above & mask, mid + 1, low), high = where(is_above, high, mid).
        let next_low =
            body.register_with_result(&SelectOp::new(body.ctx_mut(), go_right, mid_plus_1, low));
        let next_high =
            body.register_with_result(&SelectOp::new(body.ctx_mut(), is_above, high, mid));
        // full_range = (full_range + 1) >> 1 (unsigned shift; cur_range > 1).
        let rp1 = wrapping(&body, "int64", cur_range, one_i64, |s, x, y| {
            s.register_with_result(&IAddOp::new(s.ctx_mut(), x, y))
        })?;
        let rp1_u = body.register_with_result(&CastOp::new(body.ctx_mut(), u64_ty, rp1));
        let next_range_u =
            body.register_with_result(&ShiftRightOp::new(body.ctx_mut(), rp1_u, one_u64));
        let next_range =
            body.register_with_result(&CastOp::new(body.ctx_mut(), i64_ty, next_range_u));

        body.register(&StoreOp::new(body.ctx_mut(), low_var, next_low));
        body.register(&StoreOp::new(body.ctx_mut(), high_var, next_high));
        body.register(&StoreOp::new(body.ctx_mut(), range_var, next_range));
        body.terminate_yield();
    }
    s.register(&while_op);

    let result_i64 = s.register_with_result(&LoadOp::new(s.ctx_mut(), low_var));
    if out_ty == "int32" {
        Ok(s.register_with_result(&CastOp::new(
            s.ctx_mut(),
            elem("int32")?.to_type(s.ctx()),
            result_i64,
        )))
    } else {
        Ok(result_i64)
    }
}
