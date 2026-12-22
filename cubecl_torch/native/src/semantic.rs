//! The semantic op layer shared by every descriptor schema: index
//! expressions, op validation and scalar replay into IR. Physical choices
//! remain a separate, checked plan.
use crate::ir::{constant, elem, fp8_format, integer, validate_constant};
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
type Error = Box<dyn std::error::Error>;
// A descriptor-size sanity bound, not a kernel limit (eager CUDA OffsetCalculator MAX_DIMS).
pub(crate) const MAX_RANK: usize = 25;
/// Buffers a kernel may declare, inputs and outputs together.
pub(crate) const MAX_BUFFERS: usize = 16;
/// The buffer contract: read buffers, then one or more write buffers. A read
/// buffer is only loaded; each write buffer is written by a store or atomic and
/// never loaded. A pointwise kernel may store an output several times (each unit
/// runs them in program order at its own element, as a fill then a predicated
/// store); a reduction kernel stores each output exactly once, since a per-row
/// and a per-element store to one buffer would race.
pub(crate) fn check_buffers(
    buffers: &[Value],
    ops: &[Value],
    reduction: bool,
) -> Result<(), Error> {
    if !(1..=MAX_BUFFERS).contains(&buffers.len()) {
        return Err(format!(
            "{} buffers declared, outside 1..={MAX_BUFFERS}",
            buffers.len()
        )
        .into());
    }
    let first_write = buffers
        .iter()
        .position(|b| b["access"] == "write")
        .ok_or("descriptor declares no output buffer")?;
    for (i, b) in buffers.iter().enumerate() {
        let expected = if i < first_write { "read" } else { "write" };
        if b["access"] != expected {
            return Err(format!(
                "buffer {i} has access {}, expected {expected}: inputs precede outputs",
                b["access"].as_str().unwrap_or("missing")
            )
            .into());
        }
    }
    fn writes(ops: &[Value], buffers: &[Value], count: &mut [usize]) -> Result<(), Error> {
        for op in ops {
            let name = op["op"].as_str().unwrap_or("");
            if matches!(name, "load" | "store" | "atomic_add") {
                let i = op["buffer"]
                    .as_u64()
                    .ok_or("memory operation without buffer")? as usize;
                let b = buffers.get(i).ok_or_else(|| {
                    format!(
                        "{name} of buffer {i} outside the {} declared",
                        buffers.len()
                    )
                })?;
                if name == "load" {
                    if b["access"] != "read" {
                        return Err(format!("load from output buffer {i}").into());
                    }
                } else if b["access"] != "write" {
                    return Err(format!("{name} into input buffer {i}").into());
                } else {
                    count[i] += 1;
                }
            }
            if let Some(body) = op["body"].as_array() {
                writes(body, buffers, count)?;
            }
        }
        Ok(())
    }
    let mut count = vec![0; buffers.len()];
    writes(ops, buffers, &mut count)?;
    for (i, &n) in count.iter().enumerate().skip(first_write) {
        match n {
            0 => return Err(format!("output buffer {i} is never written").into()),
            n if n > 1 && reduction => {
                return Err(format!("output buffer {i} is written by {n} stores").into());
            }
            _ => {}
        }
    }
    Ok(())
}
pub(crate) fn dtype(v: &Value) -> Result<&str, Error> {
    v["dtype"].as_str().ok_or_else(|| "dtype missing".into())
}
// Symbol positivity is a descriptor ABI contract, checked again on runtime arguments.
fn positive_index(v: &Value, scalars: &[Value]) -> bool {
    match v["op"].as_str() {
        Some("constant") => v["value"].as_i64().is_some_and(|x| x > 0),
        Some("scalar") => v["slot"]
            .as_u64()
            .and_then(|slot| scalars.get(slot as usize))
            .is_some_and(|s| s["positive"] == true),
        Some("add" | "mul") => v["args"]
            .as_array()
            .is_some_and(|a| !a.is_empty() && a.iter().all(|x| positive_index(x, scalars))),
        _ => false,
    }
}
pub(crate) fn check_index(v: &Value, scalars: &[Value], linear: bool) -> Result<(), Error> {
    match v["op"].as_str().ok_or("index op missing")? {
        "linear" if linear => {}
        "constant" => {
            v["value"].as_i64().ok_or("index constant missing")?;
        }
        "scalar" => {
            let slot = v["slot"].as_u64().ok_or("scalar slot missing")? as usize;
            if slot >= scalars.len() {
                return Err("invalid scalar slot".into());
            }
            if scalars[slot]["dtype"] != "int64" {
                return Err("index expression references a float scalar value".into());
            }
        }
        "add" | "mul" | "floor_div" | "mod" => {
            let a = v["args"].as_array().ok_or("index args")?;
            let op = v["op"].as_str().unwrap();
            if a.len() < 2 || ((op == "mod" || op == "floor_div") && a.len() != 2) {
                return Err("index arity".into());
            }
            if (op == "mod" || op == "floor_div") && !positive_index(&a[1], scalars) {
                return Err("index divisor requires positive constant/scalar domain".into());
            }
            for x in a {
                check_index(x, scalars, linear)?;
            }
        }
        _ => return Err("unsupported index expression".into()),
    };
    Ok(())
}
/// A value dtype's size in bytes.
fn size(ty: &str) -> Result<u32, Error> {
    Ok(match (ty, integer(ty)) {
        ("float64", _) => 8,
        ("float32", _) => 4,
        ("float16" | "bfloat16", _) => 2,
        ("float8_e4m3fn" | "float8_e5m2", _) => 1,
        (_, Some((_, width))) => width / 8,
        _ => return Err(format!("no size for {ty}").into()),
    })
}
const FLOAT: &[&str] = &["float32", "float64"];
// Numbers exclude bool; INT also excludes floats; ANY is every value dtype.
const INT: &[&str] = &["int8", "int16", "int32", "int64", "uint8"];
const NUMBER: &[&str] = &[
    "float32", "float64", "int8", "int16", "int32", "int64", "uint8",
];
const ANY: &[&str] = &[
    "float32", "float64", "bool", "int8", "int16", "int32", "int64", "uint8",
];
// Integers with bool: the bitwise ops.
const INTEGER: &[&str] = &["bool", "int8", "int16", "int32", "int64", "uint8"];
/// Value-op typing: (op, arity, operand dtypes, result dtype; None is the
/// operands' dtype). Operands share one dtype. Mirrors Python's
/// `admission.OP_RULES`, whose float16/bfloat16 compute here as float32.
const VALUE_OPS: &[(&str, usize, &[&str], Option<&str>)] = &[
    ("sin", 1, FLOAT, None),
    ("cos", 1, FLOAT, None),
    ("tan", 1, FLOAT, None),
    ("tanh", 1, FLOAT, None),
    ("sinh", 1, FLOAT, None),
    ("cosh", 1, FLOAT, None),
    ("asin", 1, FLOAT, None),
    ("acos", 1, FLOAT, None),
    ("atan", 1, FLOAT, None),
    ("atan2", 2, FLOAT, None),
    ("asinh", 1, FLOAT, None),
    ("acosh", 1, FLOAT, None),
    ("atanh", 1, FLOAT, None),
    ("neg", 1, NUMBER, None),
    ("abs", 1, NUMBER, None),
    ("exp", 1, FLOAT, None),
    ("exp2", 1, FLOAT, None),
    ("expm1", 1, FLOAT, None),
    ("log", 1, FLOAT, None),
    ("log2", 1, FLOAT, None),
    ("log10", 1, FLOAT, None),
    ("log1p", 1, FLOAT, None),
    ("erf", 1, FLOAT, None),
    ("erfc", 1, FLOAT, None),
    ("erfinv", 1, FLOAT, None),
    ("lgamma", 1, FLOAT, None),
    ("pow", 2, FLOAT, None),
    ("hypot", 2, FLOAT, None),
    ("sqrt", 1, FLOAT, None),
    ("rsqrt", 1, FLOAT, None),
    ("reciprocal", 1, FLOAT, None),
    ("add", 2, NUMBER, None),
    ("sub", 2, NUMBER, None),
    ("mul", 2, NUMBER, None),
    ("truediv", 2, FLOAT, None),
    // Explicit rounding: one rounding, a product never contracted, IEEE division.
    ("fma", 3, FLOAT, None),
    ("mul_rn", 2, FLOAT, None),
    ("div_rn", 2, FLOAT, None),
    ("maximum", 2, ANY, None),
    ("minimum", 2, ANY, None),
    ("bitwise_and", 2, INTEGER, None),
    ("bitwise_or", 2, INTEGER, None),
    ("bitwise_xor", 2, INTEGER, None),
    ("bitwise_not", 1, INTEGER, None),
    ("truncdiv", 2, INT, None),
    ("floordiv", 2, INT, None),
    // C remainder: truncating, exact for floats (CUDA fmod), as eager.
    ("mod", 2, NUMBER, None),
    ("fmod", 2, FLOAT, None),
    ("bitwise_left_shift", 2, INT, None),
    ("bitwise_right_shift", 2, INT, None),
    ("isnan", 1, FLOAT, Some("bool")),
    ("isinf", 1, FLOAT, Some("bool")),
    // Integral values: half to even for round, as eager and Triton's nearbyint.
    ("floor", 1, FLOAT, None),
    ("ceil", 1, FLOAT, None),
    ("trunc", 1, FLOAT, None),
    ("round", 1, FLOAT, None),
    ("eq", 2, ANY, Some("bool")),
    ("ne", 2, ANY, Some("bool")),
    ("lt", 2, ANY, Some("bool")),
    ("le", 2, ANY, Some("bool")),
    ("gt", 2, ANY, Some("bool")),
    ("ge", 2, ANY, Some("bool")),
];
pub(crate) fn validate_ops_no_fp8(
    ops: &[Value],
    buffers: &[Value],
    scalars: &[Value],
    values: &mut HashMap<String, String>,
    depth: usize,
) -> Result<(), Error> {
    validate_ops(ops, buffers, scalars, values, depth, false)
}

pub(crate) fn validate_ops(
    ops: &[Value],
    buffers: &[Value],
    scalars: &[Value],
    values: &mut HashMap<String, String>,
    depth: usize,
    allow_fp8: bool,
) -> Result<(), Error> {
    if depth > 8 || ops.len() > 4096 {
        return Err("descriptor region limit".into());
    }
    for op in ops {
        let ty = dtype(op)?;
        let value = |t: &str| {
            matches!(t, "float32" | "float64" | "float16" | "bfloat16")
                || (allow_fp8 && fp8_format(t).is_some())
                || integer(t).is_some()
        };
        let sem_ty = op["semantic_dtype"]
            .as_str()
            .ok_or("semantic dtype missing")?;
        if !value(ty) || !value(sem_ty) {
            return Err("unsupported Stage2 value dtype".into());
        }
        if (fp8_format(ty).is_some() || fp8_format(sem_ty).is_some()) && ty != sem_ty {
            return Err("FP8 operations require dtype == semantic_dtype".into());
        }
        elem(ty)?;
        elem(sem_ty)?;
        let args = op["args"].as_array().ok_or("operand list")?;
        let types: Vec<_> = args
            .iter()
            .map(|a| {
                a.as_str()
                    .and_then(|n| values.get(n))
                    .map(String::as_str)
                    .ok_or("unknown SSA operand")
            })
            .collect::<Result<_, _>>()?;
        let name = op["op"].as_str().ok_or("op missing")?;
        let rule = VALUE_OPS.iter().find(|(n, ..)| *n == name);
        let arity = match (name, rule) {
            (_, Some((_, arity, ..))) => *arity,
            ("load" | "constant" | "index" | "scalar_value", _) => 0,
            ("store" | "cast" | "bitcast" | "masked", _) => 1,
            ("ldexp", _) => 2,
            ("where", _) => 3,
            _ => return Err(format!("unsupported semantic op {name}").into()),
        };
        if types.len() != arity {
            return Err("operation arity".into());
        }
        match name {
            "load" | "store" => {
                let index = op["buffer"].as_u64().ok_or("buffer missing")? as usize;
                let b = buffers.get(index).ok_or("buffer out of range")?;
                if b["dtype"] != ty || b["access"] != if name == "load" { "read" } else { "write" }
                {
                    return Err("buffer access/type mismatch".into());
                }
                check_index(&op["index"], scalars, true)?;
                if name == "store" && types[0] != ty {
                    return Err("store conversion missing".into());
                }
            }
            "constant" => {
                validate_constant(&op["value"], ty)?;
            }
            "index" => {
                if ty != "int64" {
                    return Err("index dtype".into());
                }
                check_index(&op["index"], scalars, true)?;
            }
            "masked" => {
                if types[0] != "bool" {
                    return Err("masked predicate".into());
                }
                let mut inner = values.clone();
                validate_ops(
                    op["body"].as_array().ok_or("region missing")?,
                    buffers,
                    scalars,
                    &mut inner,
                    depth + 1,
                    allow_fp8,
                )?;
                if inner
                    .get(op["result"].as_str().ok_or("region result")?)
                    .map(String::as_str)
                    != Some(ty)
                {
                    return Err("region result type".into());
                }
                validate_constant(&op["other"], ty).map_err(|e| format!("masked fill: {e}"))?;
            }
            "where" => {
                if types[0] != "bool" || types[1] != ty || types[2] != ty {
                    return Err("select operand type".into());
                }
            }
            "scalar_value" => {
                let slot = op["slot"].as_u64().ok_or("scalar value slot")? as usize;
                if scalars.get(slot).map(|s| &s["dtype"]) != Some(&Value::from("float64"))
                    || ty != "float64"
                {
                    return Err("scalar value requires a float64 scalar slot".into());
                }
            }
            "bitcast" => {
                // Never to or from bool: a reinterpreted byte need not be 0 or 1.
                if types[0] == "bool" || ty == "bool" || size(types[0])? != size(ty)? {
                    return Err("bitcast requires equal sizes".into());
                }
            }
            "cast" => {
                if (types[0] == "float64" && fp8_format(ty).is_some())
                    || (fp8_format(types[0]).is_some() && ty == "float64")
                {
                    return Err("float64 <-> fp8 cast is unsupported".into());
                }
                if let Some(dst_fp8) = fp8_format(ty) {
                    if types[0] == ty {
                        return Err(
                            "same-format fp8 cast is forbidden; use identity or copy".into()
                        );
                    }
                    let valid_policy = matches!(
                        (dst_fp8, op.get("overflow").and_then(Value::as_str)),
                        (Fp8Format::E4M3, Some("saturate_finite"))
                            | (Fp8Format::E5M2, Some("saturate_finite" | "overflow_to_inf"))
                    );
                    if !valid_policy {
                        return Err(format!(
                            "cast to {ty} requires valid explicit overflow policy"
                        )
                        .into());
                    }
                } else if op.get("overflow").is_some() {
                    return Err("cast overflow policy is only valid for fp8 target dtypes".into());
                }
            }
            "ldexp" => {
                if !FLOAT.contains(&types[0]) || types[1] != "int32" || ty != types[0] {
                    return Err("ldexp requires float operand and int32 exponent".into());
                }
            }
            _ => {
                let (_, _, operands, result) = rule.ok_or("value op without a typing rule")?;
                if !operands.contains(&types[0])
                    || types.iter().any(|t| *t != types[0])
                    || ty != result.unwrap_or(types[0])
                {
                    return Err(format!(
                        "{name} over {} requires explicit {} compute conversion",
                        types[0],
                        operands.join("/")
                    )
                    .into());
                }
            }
        }
        if name != "store" {
            let id = op["id"].as_str().ok_or("SSA result missing")?;
            if values.insert(id.into(), ty.into()).is_some() {
                return Err("duplicate SSA result".into());
            }
        }
    }
    Ok(())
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
        op => {
            let args = v["args"].as_array().unwrap();
            let mut result = index(s, &args[0], linear, scalars)?;
            for arg in &args[1..] {
                let rhs = index(s, arg, linear, scalars)?;
                result = match op {
                    "add" => s.register_with_result(&IAddOp::new(s.ctx_mut(), result, rhs)),
                    "mul" => s.register_with_result(&IMulOp::new(s.ctx_mut(), result, rhs)),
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

pub(crate) type Validator =
    fn(&[Value], &[Value], &[Value], &mut HashMap<String, String>, usize) -> Result<(), Error>;
pub(crate) type Emitter = fn(
    &Scope,
    &[Value],
    &[IrValue],
    IrValue,
    &[IrValue],
    &mut HashMap<String, IrValue>,
) -> Result<(), Error>;
pub(crate) fn validate_description(
    d: &Value,
    schema: u64,
    validate: Validator,
) -> Result<(), Error> {
    if d["schema"] != schema || d["index_dtype"] != "int64" {
        return Err("unsupported semantic schema".into());
    }
    let buffers = d["buffers"].as_array().ok_or("buffers missing")?;
    check_buffers(buffers, d["ops"].as_array().ok_or("ops missing")?, false)?;
    let scalar_defs = d["scalars"].as_array().ok_or("scalars missing")?;
    let ns = scalar_defs.len();
    if ns > 32 {
        return Err("scalar limit".into());
    }
    for (i, scalar) in d["scalars"].as_array().unwrap().iter().enumerate() {
        if !(scalar["dtype"] == "int64"
            || scalar["dtype"] == "float64" && scalar["positive"] != true)
            || scalar["id"] != i
            || (scalar.get("positive").is_some() && !scalar["positive"].is_boolean())
        {
            return Err("scalar schema".into());
        }
    }
    check_index(&d["numel"], scalar_defs, false)?;
    for b in buffers {
        if !(matches!(dtype(b)?, "float32" | "float16" | "bfloat16" | "bool")
            || schema == 4
                && matches!(
                    dtype(b)?,
                    "float64"
                        | "int8"
                        | "int16"
                        | "int32"
                        | "int64"
                        | "uint8"
                        | "float8_e4m3fn"
                        | "float8_e5m2"
                ))
        {
            return Err("storage dtype".into());
        }
        let sizes = b["size"].as_array().ok_or("sizes")?;
        let strides = b["stride"].as_array().ok_or("strides")?;
        if sizes.len() > MAX_RANK || sizes.len() != strides.len() {
            return Err("layout rank".into());
        }
        for x in sizes.iter().chain(strides) {
            check_index(x, scalar_defs, false)?;
        }
        check_index(&b["offset"], scalar_defs, false)?;
    }
    let ops = d["ops"].as_array().ok_or("ops missing")?;
    validate(ops, buffers, scalar_defs, &mut HashMap::new(), 0)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn check(ops: Value) -> Result<(), Error> {
        validate_ops(
            ops.as_array().unwrap(),
            &[],
            &[],
            &mut HashMap::new(),
            0,
            true,
        )
    }

    fn check_no_fp8(ops: Value) -> Result<(), Error> {
        validate_ops(
            ops.as_array().unwrap(),
            &[],
            &[],
            &mut HashMap::new(),
            0,
            false,
        )
    }

    fn constant_op(id: &str, ty: &str, value: Value) -> Value {
        json!({"id": id, "op": "constant", "args": [], "dtype": ty, "semantic_dtype": ty, "value": value})
    }

    fn buffer_contract(access: &[&str], ops: Value) -> Result<(), Error> {
        let buffers: Vec<Value> = access.iter().map(|a| json!({"access": a})).collect();
        check_buffers(&buffers, ops.as_array().unwrap(), true)
    }

    #[test]
    fn buffer_contract_admits_several_outputs_and_names_each_violation() {
        let load = |b: u64| json!({"op": "load", "buffer": b});
        let store = |b: u64| json!({"op": "store", "buffer": b});
        buffer_contract(&["read", "write"], json!([load(0), store(1)])).unwrap();
        buffer_contract(
            &["read", "read", "write", "write", "write"],
            json!([load(0), load(1), store(2), store(3), store(4)]),
        )
        .unwrap();
        // A store inside a masked body counts as that buffer's one store.
        buffer_contract(
            &["read", "write"],
            json!([load(0), {"op": "masked", "body": [store(1)]}]),
        )
        .unwrap();
        // A pointwise kernel may fill an output, then store to it again under a mask.
        let buffers = [json!({"access": "read"}), json!({"access": "write"})];
        let fill_then_predicated = json!([load(0), store(1), {"op": "masked", "body": [store(1)]}]);
        check_buffers(&buffers, fill_then_predicated.as_array().unwrap(), false).unwrap();
        let error = |access: &[&str], ops| buffer_contract(access, ops).unwrap_err().to_string();
        assert_eq!(
            error(&["read", "write"], json!([load(0), store(0)])),
            "store into input buffer 0"
        );
        assert_eq!(
            error(&["read", "write"], json!([load(1), store(1)])),
            "load from output buffer 1"
        );
        assert_eq!(
            error(&["read", "write", "write"], json!([load(0), store(1)])),
            "output buffer 2 is never written"
        );
        assert_eq!(
            error(&["read", "write"], json!([load(0), store(1), store(1)])),
            "output buffer 1 is written by 2 stores"
        );
        assert_eq!(
            error(&["write", "read"], json!([store(0), load(1)])),
            "buffer 1 has access read, expected write: inputs precede outputs"
        );
        assert_eq!(
            error(&["read"], json!([load(0)])),
            "descriptor declares no output buffer"
        );
        let mut access = vec!["read"; MAX_BUFFERS];
        access.push("write");
        assert_eq!(
            error(&access, json!([])),
            format!("17 buffers declared, outside 1..={MAX_BUFFERS}")
        );
    }

    #[test]
    fn bitcast_requires_equal_sizes() {
        let bitcast = |ty: &str| {
            json!([
                constant_op("c", "int32", json!(7)),
                {"id": "b", "op": "bitcast", "args": ["c"], "dtype": ty, "semantic_dtype": ty},
            ])
        };
        check(bitcast("float32")).unwrap();
        assert!(check(json!([
            constant_op("c", "uint8", json!(2)),
            {"id": "b", "op": "bitcast", "args": ["c"], "dtype": "bool", "semantic_dtype": "bool"},
        ]))
        .is_err());
        let error = check(bitcast("int16")).unwrap_err().to_string();
        assert_eq!(error, "bitcast requires equal sizes");
    }

    #[test]
    fn integer_ops_require_one_operand_dtype() {
        let add = |a: &str, b: &str, op: &str| {
            json!([
                constant_op("a", a, json!(1)),
                constant_op("b", b, json!(2)),
                {"id": "c", "op": op, "args": ["a", "b"], "dtype": a, "semantic_dtype": a},
            ])
        };
        check(add("int8", "int8", "add")).unwrap();
        check(add("uint8", "uint8", "bitwise_right_shift")).unwrap();
        assert!(check(add("int8", "int16", "add")).is_err());
        assert!(check(add("float32", "float32", "floordiv")).is_err());
        let bools = json!([
            constant_op("a", "bool", json!(true)),
            {"id": "c", "op": "add", "args": ["a", "a"], "dtype": "bool", "semantic_dtype": "bool"},
        ]);
        assert!(check(bools).is_err());
    }

    #[test]
    fn abs_takes_numbers_but_not_bool() {
        let abs = |ty: &str, value: Value| {
            json!([
                constant_op("a", ty, value),
                {"id": "b", "op": "abs", "args": ["a"], "dtype": ty, "semantic_dtype": ty},
            ])
        };
        for ty in ["float32", "int8", "int16", "int32", "int64", "uint8"] {
            check(abs(ty, json!(1))).unwrap();
        }
        let error = check(abs("bool", json!(true))).unwrap_err().to_string();
        assert!(error.starts_with("abs over bool requires"), "{error}");
    }

    #[test]
    fn explicit_rounding_ops_take_floats_only() {
        let float = |v: f64| constant_op("x", "float32", json!(v));
        check(json!([
            float(1.5),
            {"id": "f", "op": "fma", "args": ["x", "x", "x"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "m", "op": "mul_rn", "args": ["x", "x"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "d", "op": "div_rn", "args": ["x", "x"], "dtype": "float32", "semantic_dtype": "float32"},
        ]))
        .unwrap();
        let int_fma = json!([
            constant_op("a", "int32", json!(2)),
            {"id": "f", "op": "fma", "args": ["a", "a", "a"], "dtype": "int32", "semantic_dtype": "int32"},
        ]);
        let error = check(int_fma).unwrap_err().to_string();
        assert!(error.contains("fma") && error.contains("int32"), "{error}");
        let two = json!([
            float(1.5),
            {"id": "f", "op": "fma", "args": ["x", "x"], "dtype": "float32", "semantic_dtype": "float32"},
        ]);
        assert_eq!(check(two).unwrap_err().to_string(), "operation arity");
    }

    #[test]
    fn float_remainders_take_floats_and_mod_takes_integers_too() {
        let rem = |op: &str, ty: &str, value: Value| {
            json!([
                constant_op("a", ty, value),
                {"id": "r", "op": op, "args": ["a", "a"], "dtype": ty, "semantic_dtype": ty},
            ])
        };
        check(rem("fmod", "float32", json!(1.5))).unwrap();
        check(rem("mod", "float32", json!(1.5))).unwrap();
        check(rem("mod", "int32", json!(3))).unwrap();
        let error = check(rem("fmod", "int32", json!(3)))
            .unwrap_err()
            .to_string();
        assert!(error.contains("fmod") && error.contains("int32"), "{error}");
        for op in ["fmod", "mod"] {
            let error = check(rem(op, "bool", json!(true))).unwrap_err().to_string();
            assert!(error.contains(op) && error.contains("bool"), "{error}");
        }
    }

    #[test]
    fn rounding_and_isinf_take_floats_only() {
        let unary = |op: &str, ty: &str, result: &str, value: Value| {
            json!([
                constant_op("a", ty, value),
                {"id": "r", "op": op, "args": ["a"], "dtype": result, "semantic_dtype": result},
            ])
        };
        for op in ["floor", "ceil", "trunc", "round"] {
            check(unary(op, "float32", "float32", json!(1.5))).unwrap();
            let error = check(unary(op, "bool", "bool", json!(true)))
                .unwrap_err()
                .to_string();
            assert!(error.contains(op) && error.contains("bool"), "{error}");
            // Integer operands never reach the descriptor: the front end
            // returns them unchanged.
            assert!(check(unary(op, "int32", "int32", json!(3))).is_err());
        }
        check(unary("isinf", "float32", "bool", json!(1.5))).unwrap();
        assert!(check(unary("isinf", "float32", "float32", json!(1.5))).is_err());
    }

    #[test]
    fn log_takes_floats_only() {
        let unary = |ty: &str, result: &str, value: Value| {
            json!([
                constant_op("a", ty, value),
                {"id": "r", "op": "log", "args": ["a"], "dtype": result, "semantic_dtype": result},
            ])
        };
        check(unary("float32", "float32", json!(1.5))).unwrap();
        for (ty, value) in [
            ("int32", json!(3)),
            ("int64", json!(3)),
            ("bool", json!(true)),
        ] {
            let error = check(unary(ty, ty, value)).unwrap_err().to_string();
            assert!(error.contains("log") && error.contains(ty), "{error}");
        }
        assert!(check(unary("float32", "int32", json!(1.5))).is_err());
        let two = json!([
            constant_op("a", "float32", json!(1.5)),
            {"id": "r", "op": "log", "args": ["a", "a"], "dtype": "float32", "semantic_dtype": "float32"},
        ]);
        assert_eq!(check(two).unwrap_err().to_string(), "operation arity");
    }

    #[test]
    fn transcendental_ops_take_floats_only_and_check_arity() {
        let unaries = [
            "exp2", "expm1", "log2", "log10", "log1p", "tan", "tanh", "sinh", "cosh", "asin",
            "acos", "atan", "asinh", "acosh", "atanh", "erf", "erfc", "erfinv", "lgamma",
        ];
        let binaries = ["pow", "atan2", "hypot"];

        for op in unaries {
            check(json!([
                constant_op("a", "float32", json!(0.5)),
                {"id": "r", "op": op, "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
            ]))
            .unwrap();
            for (ty, value) in [
                ("int32", json!(2)),
                ("int64", json!(2)),
                ("bool", json!(true)),
            ] {
                let error = check(json!([
                    constant_op("a", ty, value),
                    {"id": "r", "op": op, "args": ["a"], "dtype": ty, "semantic_dtype": ty},
                ]))
                .unwrap_err()
                .to_string();
                assert!(error.contains(op) && error.contains(ty), "{error}");
            }
            let bad_arity = check(json!([
                constant_op("a", "float32", json!(0.5)),
                {"id": "r", "op": op, "args": ["a", "a"], "dtype": "float32", "semantic_dtype": "float32"},
            ]))
            .unwrap_err()
            .to_string();
            assert_eq!(bad_arity, "operation arity");
        }

        for op in binaries {
            check(json!([
                constant_op("a", "float32", json!(1.5)),
                constant_op("b", "float32", json!(2.0)),
                {"id": "r", "op": op, "args": ["a", "b"], "dtype": "float32", "semantic_dtype": "float32"},
            ]))
            .unwrap();
            for (ty, value) in [
                ("int32", json!(2)),
                ("int64", json!(2)),
                ("bool", json!(true)),
            ] {
                let error = check(json!([
                    constant_op("a", ty, value.clone()),
                    constant_op("b", ty, value),
                    {"id": "r", "op": op, "args": ["a", "b"], "dtype": ty, "semantic_dtype": ty},
                ]))
                .unwrap_err()
                .to_string();
                assert!(error.contains(op) && error.contains(ty), "{error}");
            }
            let bad_arity = check(json!([
                constant_op("a", "float32", json!(1.5)),
                {"id": "r", "op": op, "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
            ]))
            .unwrap_err()
            .to_string();
            assert_eq!(bad_arity, "operation arity");
        }
    }

    #[test]
    fn fp8_cast_overflow_bitcast_and_allow_fp8_rules() {
        // Valid FP8 casts and overflow policies.
        check(json!([
            constant_op("x", "float32", json!(1.5)),
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
             "semantic_dtype": "float8_e4m3fn", "overflow": "saturate_finite"},
            {"id": "b", "op": "cast", "args": ["x"], "dtype": "float8_e5m2",
             "semantic_dtype": "float8_e5m2", "overflow": "saturate_finite"},
            {"id": "c", "op": "cast", "args": ["x"], "dtype": "float8_e5m2",
             "semantic_dtype": "float8_e5m2", "overflow": "overflow_to_inf"},
            {"id": "d", "op": "cast", "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "e", "op": "cast", "args": ["a"], "dtype": "float8_e5m2",
             "semantic_dtype": "float8_e5m2", "overflow": "overflow_to_inf"},
            {"id": "f", "op": "bitcast", "args": ["a"], "dtype": "uint8", "semantic_dtype": "uint8"},
            {"id": "g", "op": "bitcast", "args": ["f"], "dtype": "float8_e5m2",
             "semantic_dtype": "float8_e5m2"},
            {"id": "h", "op": "bitcast", "args": ["g"], "dtype": "int8", "semantic_dtype": "int8"},
        ]))
        .unwrap();

        // Invalid overflow policies (missing, null, wrong policy for e4m3, present on non-fp8).
        for bad in [
            json!([
                constant_op("x", "float32", json!(1.5)),
                {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
                 "semantic_dtype": "float8_e4m3fn"},
            ]),
            json!([
                constant_op("x", "float32", json!(1.5)),
                {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
                 "semantic_dtype": "float8_e4m3fn", "overflow": "overflow_to_inf"},
            ]),
            json!([
                constant_op("x", "float32", json!(1.5)),
                {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e5m2",
                 "semantic_dtype": "float8_e5m2", "overflow": null},
            ]),
            json!([
                constant_op("x", "float8_e4m3fn", json!(1.5)),
                {"id": "a", "op": "cast", "args": ["x"], "dtype": "float32",
                 "semantic_dtype": "float32", "overflow": "saturate_finite"},
            ]),
            json!([
                constant_op("x", "float32", json!(1.5)),
                {"id": "a", "op": "cast", "args": ["x"], "dtype": "float16",
                 "semantic_dtype": "float16", "overflow": null},
            ]),
            // Same-format FP8 cast rejected.
            json!([
                constant_op("x", "float8_e4m3fn", json!(1.5)),
                {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
                 "semantic_dtype": "float8_e4m3fn", "overflow": "saturate_finite"},
            ]),
            // FP8 bitcast to bool or wrong size rejected.
            json!([
                constant_op("x", "float8_e4m3fn", json!(1.5)),
                {"id": "a", "op": "bitcast", "args": ["x"], "dtype": "bool", "semantic_dtype": "bool"},
            ]),
            json!([
                constant_op("x", "float8_e4m3fn", json!(1.5)),
                {"id": "a", "op": "bitcast", "args": ["x"], "dtype": "int16", "semantic_dtype": "int16"},
            ]),
            // FP8 arithmetic rejected.
            json!([
                constant_op("x", "float8_e4m3fn", json!(1.5)),
                {"id": "a", "op": "add", "args": ["x", "x"], "dtype": "float8_e4m3fn",
                 "semantic_dtype": "float8_e4m3fn"},
            ]),
            // FP8 dtype != semantic_dtype rejected across all ops (F01).
            json!([
                constant_op("x", "float32", json!(1.5)),
                {"id": "a", "op": "add", "args": ["x", "x"], "dtype": "float32",
                 "semantic_dtype": "float8_e4m3fn"},
            ]),
            json!([
                {"id": "x", "op": "constant", "args": [], "value": 1.5,
                 "dtype": "float8_e5m2", "semantic_dtype": "float32"},
            ]),
            json!([
                constant_op("x", "float32", json!(1.5)),
                {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
                 "semantic_dtype": "float8_e5m2", "overflow": "saturate_finite"},
            ]),
        ] {
            assert!(check(bad.clone()).is_err(), "expected rejection: {bad}");
        }

        // float64 scalar_value -> fp8 rejected.
        let scalars = vec![json!({"dtype": "float64", "id": 0, "positive": false})];
        let f64_to_fp8 = json!([
            {"id": "s", "op": "scalar_value", "args": [], "slot": 0,
             "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "c", "op": "cast", "args": ["s"], "dtype": "float8_e4m3fn",
             "semantic_dtype": "float8_e4m3fn", "overflow": "saturate_finite"},
        ]);
        assert!(
            validate_ops(
                f64_to_fp8.as_array().unwrap(),
                &[],
                &scalars,
                &mut HashMap::new(),
                0,
                true,
            )
            .is_err()
        );

        // allow_fp8 = false rejects FP8 both at top level and recursively inside masked.
        let transient_fp8 = json!([
            constant_op("x", "float32", json!(1.5)),
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
             "semantic_dtype": "float8_e4m3fn", "overflow": "saturate_finite"},
            {"id": "b", "op": "cast", "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
        ]);
        check(transient_fp8.clone()).unwrap();
        assert!(check_no_fp8(transient_fp8).is_err());

        let masked_transient_fp8 = json!([
            constant_op("m", "bool", json!(true)),
            constant_op("x", "float32", json!(1.5)),
            {"id": "r", "op": "masked", "args": ["m"], "dtype": "float32", "semantic_dtype": "float32",
             "other": 0.0, "result": "b", "body": [
                {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e5m2",
                 "semantic_dtype": "float8_e5m2", "overflow": "overflow_to_inf"},
                {"id": "b", "op": "cast", "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
             ]},
        ]);
        check(masked_transient_fp8.clone()).unwrap();
        assert!(check_no_fp8(masked_transient_fp8).is_err());
    }

    #[test]
    fn float64_ops_bitcast_ldexp_casts_and_fp8_refusal() {
        check(json!([
            constant_op("x", "float64", json!(1.5)),
            constant_op("y", "float64", json!(2.25)),
            constant_op("e", "int32", json!(-3)),
            {"id": "sum", "op": "add", "args": ["x", "y"], "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "rec", "op": "reciprocal", "args": ["sum"], "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "fma", "op": "fma", "args": ["x", "y", "rec"], "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "exp", "op": "exp2", "args": ["fma"], "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "ld", "op": "ldexp", "args": ["exp", "e"], "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "bits", "op": "bitcast", "args": ["ld"], "dtype": "int64", "semantic_dtype": "int64"},
            {"id": "back", "op": "bitcast", "args": ["bits"], "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "cmp", "op": "lt", "args": ["back", "y"], "dtype": "bool", "semantic_dtype": "bool"},
            {"id": "i32v", "op": "cast", "args": ["back"], "dtype": "int32", "semantic_dtype": "int32"},
            {"id": "f64_from_i32", "op": "cast", "args": ["i32v"], "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "bf16v", "op": "cast", "args": ["f64_from_i32"], "dtype": "bfloat16", "semantic_dtype": "bfloat16"},
        ]))
        .unwrap();

        // float64 bitcast to mismatched width rejected.
        assert!(
            check(json!([
                constant_op("x", "float64", json!(1.5)),
                {"id": "b", "op": "bitcast", "args": ["x"], "dtype": "int32", "semantic_dtype": "int32"},
            ]))
            .is_err()
        );

        // ldexp requires float + int32 -> same float.
        for bad in [
            json!([
                constant_op("x", "float64", json!(1.5)),
                constant_op("e", "int64", json!(2)),
                {"id": "r", "op": "ldexp", "args": ["x", "e"], "dtype": "float64", "semantic_dtype": "float64"},
            ]),
            json!([
                constant_op("x", "int32", json!(1)),
                constant_op("e", "int32", json!(2)),
                {"id": "r", "op": "ldexp", "args": ["x", "e"], "dtype": "int32", "semantic_dtype": "int32"},
            ]),
            json!([
                constant_op("x", "float64", json!(1.5)),
                constant_op("e", "int32", json!(2)),
                {"id": "r", "op": "ldexp", "args": ["x", "e"], "dtype": "float32", "semantic_dtype": "float32"},
            ]),
        ] {
            assert!(check(bad.clone()).is_err(), "expected rejection: {bad}");
        }

        // float64 <-> fp8 remains rejected in both directions.
        for fp8 in ["float8_e4m3fn", "float8_e5m2"] {
            assert!(
                check(json!([
                    constant_op("x", "float64", json!(1.5)),
                    {"id": "c", "op": "cast", "args": ["x"], "dtype": fp8, "semantic_dtype": fp8, "overflow": "saturate_finite"},
                ]))
                .is_err()
            );
            assert!(
                check(json!([
                    constant_op("x", fp8, json!(1.5)),
                    {"id": "c", "op": "cast", "args": ["x"], "dtype": "float64", "semantic_dtype": "float64"},
                ]))
                .is_err()
            );
        }
    }
}
