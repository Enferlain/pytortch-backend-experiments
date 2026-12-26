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
        branch::IfOp,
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
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(s.ctx());
    let i64_ty = elem("int64")?.to_type(s.ctx());
    let zero_u = s.register_with_result(&CastOp::new(s.ctx_mut(), u64_ty, zero_i));
    let x_u = s.register_with_result(&CastOp::new(s.ctx_mut(), u64_ty, x));
    let neg_u = s.register_with_result(&ISubOp::new(s.ctx_mut(), zero_u, x_u));
    let neg_i = s.register_with_result(&CastOp::new(s.ctx_mut(), i64_ty, neg_u));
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
