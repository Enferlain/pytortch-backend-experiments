//! Stage4 stateful/data-dependent semantics. Existing scalar physical builder is reused.
use crate::ir::{constant, elem, fp8_format, validate_constant};
use crate::{pointwise, semantic};
use cubecl_core::ir::{
    ConstantValue, ElemType, IntKind, Scope, UIntKind,
    dialect::{
        bitwise::{BitwiseAndOp, BitwiseOrOp, BitwiseXorOp, ShiftLeftOp, ShiftRightOp},
        cmp::{IEqualOp, INotEqualOp, SMaxOp, SMinOp},
        general::{CastOp, SelectOp},
        math::{
            CosOp, FAddOp, FMulOp, IAddOp, IMulOp, ISubOp, LogOp, SinOp, SqrtOp, UMulHiOp, URemOp,
        },
    },
    pliron::{attribute::boxed_attr_cast, builtin::ops::ConstantOp, value::Value as IrValue},
};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
type Error = Box<dyn std::error::Error>;
fn cast(s: &Scope, v: IrValue, t: ElemType) -> IrValue {
    s.register_with_result(&CastOp::new(s.ctx_mut(), t.to_type(s.ctx()), v))
}
fn u32_const(s: &Scope, v: u32) -> IrValue {
    let attr = ConstantValue::UInt(v as u64).as_attribute(s.ctx(), ElemType::UInt(UIntKind::U32));
    s.register_with_result(&ConstantOp::new(
        s.ctx_mut(),
        boxed_attr_cast(attr).unwrap(),
    ))
}
fn u64_const(s: &Scope, v: u64) -> IrValue {
    let attr = ConstantValue::UInt(v).as_attribute(s.ctx(), ElemType::UInt(UIntKind::U64));
    s.register_with_result(&ConstantOp::new(
        s.ctx_mut(),
        boxed_attr_cast(attr).unwrap(),
    ))
}
fn shift_right_u32(s: &Scope, v: IrValue, bits: u32) -> IrValue {
    let n = u32_const(s, bits);
    s.register_with_result(&ShiftRightOp::new(s.ctx_mut(), v, n))
}
fn shift_right_u64(s: &Scope, v: IrValue, bits: u64) -> IrValue {
    let n = u64_const(s, bits);
    s.register_with_result(&ShiftRightOp::new(s.ctx_mut(), v, n))
}
fn xor(s: &Scope, a: IrValue, b: IrValue) -> IrValue {
    s.register_with_result(&BitwiseXorOp::new(s.ctx_mut(), a, b))
}

// Random123 Philox4x32-10 in pure 32-bit unsigned arithmetic using UMulHiOp (__umulhi).
// Key = (low32(seed), high32(seed)), counter = (counter_u32, 0, 0, 0).
// Returns the 4 uint32 output words [c0, c1, c2, c3].
pub(crate) fn philox4x32_10(s: &Scope, seed: IrValue, counter_u32: IrValue) -> [IrValue; 4] {
    let seed_u64 = cast(s, seed, ElemType::UInt(UIntKind::U64));
    let mut k = [
        cast(s, seed_u64, ElemType::UInt(UIntKind::U32)),
        cast(
            s,
            shift_right_u64(s, seed_u64, 32),
            ElemType::UInt(UIntKind::U32),
        ),
    ];
    let zero = u32_const(s, 0);
    let mut c = [counter_u32, zero, zero, zero];
    let m0 = u32_const(s, 0xD251_1F53);
    let m1 = u32_const(s, 0xCD9E_8D57);
    let w0 = u32_const(s, 0x9E37_79B9);
    let w1 = u32_const(s, 0xBB67_AE85);
    for round in 0..10 {
        let hi0 = s.register_with_result(&UMulHiOp::new(s.ctx_mut(), c[0], m0));
        let lo0 = s.register_with_result(&IMulOp::new(s.ctx_mut(), c[0], m0));
        let hi1 = s.register_with_result(&UMulHiOp::new(s.ctx_mut(), c[2], m1));
        let lo1 = s.register_with_result(&IMulOp::new(s.ctx_mut(), c[2], m1));
        c = [
            xor(s, xor(s, hi1, c[1]), k[0]),
            lo1,
            xor(s, xor(s, hi0, c[3]), k[1]),
            lo0,
        ];
        if round < 9 {
            k[0] = s.register_with_result(&IAddOp::new(s.ctx_mut(), k[0], w0));
            k[1] = s.register_with_result(&IAddOp::new(s.ctx_mut(), k[1], w1));
        }
    }
    c
}

fn word_to_top24_f32(s: &Scope, word_u32: IrValue) -> Result<IrValue, Error> {
    let bits = shift_right_u32(s, word_u32, 8);
    let f = cast(s, bits, elem("float32")?);
    let scale = constant(s, &json!(1.0 / 16777216.0), "float32")?;
    Ok(s.register_with_result(&FMulOp::new(s.ctx_mut(), f, scale)))
}

// Open-interval (0, 1] mapping matching cuRAND curand_normal:
// u = f32(word_u32) * 2^-32 + 2^-33. Under no_contraction, u(0) = 2^-33 > 0 and
// u(u32::MAX) = 1.0f, so log(u) <= 0.0f and sqrt(-2 * log(u)) is always finite.
fn word_to_open01_f32(s: &Scope, word_u32: IrValue) -> Result<IrValue, Error> {
    let f = cast(s, word_u32, elem("float32")?);
    let scale = constant(s, &json!(1.0 / 4294967296.0), "float32")?;
    let half = constant(s, &json!(0.5 / 4294967296.0), "float32")?;
    let scaled = s.register_with_result(&FMulOp::new(s.ctx_mut(), f, scale));
    Ok(s.register_with_result(&FAddOp::new(s.ctx_mut(), scaled, half)))
}

fn box_muller_pair(s: &Scope, w_a: IrValue, w_b: IrValue) -> Result<(IrValue, IrValue), Error> {
    let u1 = word_to_open01_f32(s, w_a)?;
    let u2 = word_to_open01_f32(s, w_b)?;
    let neg_two = constant(s, &json!(-2.0), "float32")?;
    let two_pi = constant(s, &json!(std::f64::consts::TAU), "float32")?;
    let log_u1 = s.register_with_result(&LogOp::new(s.ctx_mut(), u1));
    let neg_two_log = s.register_with_result(&FMulOp::new(s.ctx_mut(), neg_two, log_u1));
    let r = s.register_with_result(&SqrtOp::new(s.ctx_mut(), neg_two_log));
    let th = s.register_with_result(&FMulOp::new(s.ctx_mut(), two_pi, u2));
    let cos_th = s.register_with_result(&CosOp::new(s.ctx_mut(), th));
    let sin_th = s.register_with_result(&SinOp::new(s.ctx_mut(), th));
    let n0 = s.register_with_result(&FMulOp::new(s.ctx_mut(), r, cos_th));
    let n1 = s.register_with_result(&FMulOp::new(s.ctx_mut(), r, sin_th));
    Ok((n0, n1))
}

fn randint64_from_words(
    s: &Scope,
    w_lo: IrValue,
    w_hi: IrValue,
    low: IrValue,
    high: IrValue,
) -> IrValue {
    let lo64 = cast(s, w_lo, ElemType::UInt(UIntKind::U64));
    let hi64 = cast(s, w_hi, ElemType::UInt(UIntKind::U64));
    let hi_shifted = s.register_with_result(&ShiftLeftOp::new(s.ctx_mut(), hi64, u64_const(s, 32)));
    let bits = s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), lo64, hi_shifted));
    let low_u64 = cast(s, low, ElemType::UInt(UIntKind::U64));
    let high_u64 = cast(s, high, ElemType::UInt(UIntKind::U64));
    let range = s.register_with_result(&ISubOp::new(s.ctx_mut(), high_u64, low_u64));
    let is_zero = s.register_with_result(&IEqualOp::new(s.ctx_mut(), range, u64_const(s, 0)));
    let safe_range =
        s.register_with_result(&SelectOp::new(s.ctx_mut(), is_zero, u64_const(s, 1), range));
    let rem = s.register_with_result(&URemOp::new(s.ctx_mut(), bits, safe_range));
    let sum = s.register_with_result(&IAddOp::new(s.ctx_mut(), low_u64, rem));
    cast(s, sum, ElemType::Int(IntKind::I64))
}

fn rand_scalar(
    s: &Scope,
    seed: IrValue,
    counter: IrValue,
    quad_indexed: bool,
) -> Result<IrValue, Error> {
    // The replay counter is i32. Preserve its 32 bits as u32 without sign extension.
    let ctr_u32 = cast(s, counter, ElemType::UInt(UIntKind::U32));
    if !quad_indexed {
        let words = philox4x32_10(s, seed, ctr_u32);
        return word_to_top24_f32(s, words[0]);
    }
    let quad = shift_right_u32(s, ctr_u32, 2);
    let words = philox4x32_10(s, seed, quad);
    let bit0 = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), ctr_u32, u32_const(s, 1)));
    let bit1 = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), ctr_u32, u32_const(s, 2)));
    let odd = s.register_with_result(&INotEqualOp::new(s.ctx_mut(), bit0, u32_const(s, 0)));
    let hi = s.register_with_result(&INotEqualOp::new(s.ctx_mut(), bit1, u32_const(s, 0)));
    let w01 = s.register_with_result(&SelectOp::new(s.ctx_mut(), odd, words[1], words[0]));
    let w23 = s.register_with_result(&SelectOp::new(s.ctx_mut(), odd, words[3], words[2]));
    let word = s.register_with_result(&SelectOp::new(s.ctx_mut(), hi, w23, w01));
    word_to_top24_f32(s, word)
}

fn randn_scalar(s: &Scope, seed: IrValue, counter: IrValue) -> Result<IrValue, Error> {
    let ctr_u32 = cast(s, counter, ElemType::UInt(UIntKind::U32));
    let quad = shift_right_u32(s, ctr_u32, 2);
    let words = philox4x32_10(s, seed, quad);
    let bit0 = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), ctr_u32, u32_const(s, 1)));
    let bit1 = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), ctr_u32, u32_const(s, 2)));
    let odd = s.register_with_result(&INotEqualOp::new(s.ctx_mut(), bit0, u32_const(s, 0)));
    let hi = s.register_with_result(&INotEqualOp::new(s.ctx_mut(), bit1, u32_const(s, 0)));
    let w_a = s.register_with_result(&SelectOp::new(s.ctx_mut(), hi, words[2], words[0]));
    let w_b = s.register_with_result(&SelectOp::new(s.ctx_mut(), hi, words[3], words[1]));
    let (n0, n1) = box_muller_pair(s, w_a, w_b)?;
    Ok(s.register_with_result(&SelectOp::new(s.ctx_mut(), odd, n1, n0)))
}

fn randint64_scalar(
    s: &Scope,
    seed: IrValue,
    counter: IrValue,
    low: IrValue,
    high: IrValue,
) -> IrValue {
    let ctr_u32 = cast(s, counter, ElemType::UInt(UIntKind::U32));
    let pair = shift_right_u32(s, ctr_u32, 1);
    let words = philox4x32_10(s, seed, pair);
    let bit0 = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), ctr_u32, u32_const(s, 1)));
    let hi = s.register_with_result(&INotEqualOp::new(s.ctx_mut(), bit0, u32_const(s, 0)));
    let w_lo = s.register_with_result(&SelectOp::new(s.ctx_mut(), hi, words[2], words[0]));
    let w_hi = s.register_with_result(&SelectOp::new(s.ctx_mut(), hi, words[3], words[1]));
    randint64_from_words(s, w_lo, w_hi, low, high)
}

/// Amortized vectorized RNG emission for aligned unit-stride counters in `vector_pointwise`.
/// Precondition: `counter_lane0` is aligned to `min(width, 4)` for `rand`/`randn`
/// and to `2` for `randint64`, with `width` in `{2, 4, 8}`.
pub(crate) fn emit_rand_vec(
    s: &Scope,
    seed: IrValue,
    counter_lane0: IrValue,
    width: usize,
) -> Result<Vec<IrValue>, Error> {
    let ctr0 = cast(s, counter_lane0, ElemType::UInt(UIntKind::U32));
    if width == 2 {
        let quad0 = shift_right_u32(s, ctr0, 2);
        let words = philox4x32_10(s, seed, quad0);
        let bit1 = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), ctr0, u32_const(s, 2)));
        let hi = s.register_with_result(&INotEqualOp::new(s.ctx_mut(), bit1, u32_const(s, 0)));
        let w_a = s.register_with_result(&SelectOp::new(s.ctx_mut(), hi, words[2], words[0]));
        let w_b = s.register_with_result(&SelectOp::new(s.ctx_mut(), hi, words[3], words[1]));
        return Ok(vec![word_to_top24_f32(s, w_a)?, word_to_top24_f32(s, w_b)?]);
    }
    debug_assert!(width == 4 || width == 8);
    let mut out = Vec::with_capacity(width);
    for chunk in 0..(width / 4) {
        let ctr_chunk = if chunk == 0 {
            ctr0
        } else {
            s.register_with_result(&IAddOp::new(
                s.ctx_mut(),
                ctr0,
                u32_const(s, (chunk * 4) as u32),
            ))
        };
        let q = shift_right_u32(s, ctr_chunk, 2);
        let words = philox4x32_10(s, seed, q);
        for w in words {
            out.push(word_to_top24_f32(s, w)?);
        }
    }
    Ok(out)
}

pub(crate) fn emit_randn_vec(
    s: &Scope,
    seed: IrValue,
    counter_lane0: IrValue,
    width: usize,
) -> Result<Vec<IrValue>, Error> {
    let ctr0 = cast(s, counter_lane0, ElemType::UInt(UIntKind::U32));
    if width == 2 {
        let quad0 = shift_right_u32(s, ctr0, 2);
        let words = philox4x32_10(s, seed, quad0);
        let bit1 = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), ctr0, u32_const(s, 2)));
        let hi = s.register_with_result(&INotEqualOp::new(s.ctx_mut(), bit1, u32_const(s, 0)));
        let w_a = s.register_with_result(&SelectOp::new(s.ctx_mut(), hi, words[2], words[0]));
        let w_b = s.register_with_result(&SelectOp::new(s.ctx_mut(), hi, words[3], words[1]));
        let (n0, n1) = box_muller_pair(s, w_a, w_b)?;
        return Ok(vec![n0, n1]);
    }
    debug_assert!(width == 4 || width == 8);
    let mut out = Vec::with_capacity(width);
    for chunk in 0..(width / 4) {
        let ctr_chunk = if chunk == 0 {
            ctr0
        } else {
            s.register_with_result(&IAddOp::new(
                s.ctx_mut(),
                ctr0,
                u32_const(s, (chunk * 4) as u32),
            ))
        };
        let q = shift_right_u32(s, ctr_chunk, 2);
        let words = philox4x32_10(s, seed, q);
        let (n0, n1) = box_muller_pair(s, words[0], words[1])?;
        let (n2, n3) = box_muller_pair(s, words[2], words[3])?;
        out.extend([n0, n1, n2, n3]);
    }
    Ok(out)
}

pub(crate) fn emit_randint64_vec(
    s: &Scope,
    seed: IrValue,
    counter_lane0: IrValue,
    low: IrValue,
    high: IrValue,
    width: usize,
) -> Vec<IrValue> {
    debug_assert!(width.is_multiple_of(2));
    let ctr0 = cast(s, counter_lane0, ElemType::UInt(UIntKind::U32));
    let mut out = Vec::with_capacity(width);
    for chunk in 0..(width / 2) {
        let ctr_chunk = if chunk == 0 {
            ctr0
        } else {
            s.register_with_result(&IAddOp::new(
                s.ctx_mut(),
                ctr0,
                u32_const(s, (chunk * 2) as u32),
            ))
        };
        let p = shift_right_u32(s, ctr_chunk, 1);
        let words = philox4x32_10(s, seed, p);
        out.push(randint64_from_words(s, words[0], words[1], low, high));
        out.push(randint64_from_words(s, words[2], words[3], low, high));
    }
    out
}
fn validate(
    ops: &[Value],
    buffers: &[Value],
    scalars: &[Value],
    values: &mut HashMap<String, String>,
    depth: usize,
) -> Result<(), Error> {
    validate_region(
        ops,
        buffers,
        scalars,
        values,
        &mut HashSet::new(),
        depth,
        true,
        true,
    )
}
pub(crate) fn validate_reduction_op(
    op: &Value,
    buffers: &[Value],
    scalars: &[Value],
    values: &mut HashMap<String, String>,
    checked: &mut HashSet<String>,
) -> Result<(), Error> {
    validate_region(
        std::slice::from_ref(op),
        buffers,
        scalars,
        values,
        checked,
        0,
        false,
        false,
    )
}
#[allow(clippy::too_many_arguments)]
fn validate_region(
    ops: &[Value],
    buffers: &[Value],
    scalars: &[Value],
    values: &mut HashMap<String, String>,
    checked: &mut HashSet<String>,
    depth: usize,
    allow_fp8: bool,
    allow_atomic_rng: bool,
) -> Result<(), Error> {
    if depth > 8 || ops.len() > 4096 {
        return Err("Stage4 region limit".into());
    }
    for op in ops {
        let name = op["op"].as_str().ok_or("operation missing")?;
        if matches!(name, "load" | "store" | "atomic_add") {
            if name == "atomic_add" && !allow_atomic_rng {
                return Err("atomic_add unsupported in reduction".into());
            }
            let buffer = op["buffer"].as_u64().ok_or("memory buffer")? as usize;
            let b = buffers.get(buffer).ok_or("memory buffer out of range")?;
            let ty = op["dtype"].as_str().ok_or("memory dtype")?;
            if !allow_fp8 && fp8_format(ty).is_some() {
                return Err("fp8 unsupported in reduction".into());
            }
            let access_ok = match name {
                "load" => matches!(b["access"].as_str(), Some("read" | "read_write")),
                "store" => matches!(b["access"].as_str(), Some("write" | "read_write")),
                "atomic_add" => b["access"] == "write",
                _ => false,
            };
            if b["dtype"] != ty || op["semantic_dtype"] != ty || !access_ok {
                return Err("memory access/type mismatch".into());
            }
            checked_index(&op["index"], scalars, values, checked)?;
            let args = op["args"].as_array().ok_or("memory operands")?;
            if name == "load" {
                if !args.is_empty() {
                    return Err("load arity".into());
                }
                let id = op["id"].as_str().ok_or("load SSA")?;
                if values.insert(id.into(), ty.into()).is_some() {
                    return Err("duplicate SSA".into());
                }
            } else {
                if args.len() != 1
                    || values
                        .get(args[0].as_str().ok_or("store SSA")?)
                        .map(String::as_str)
                        != Some(ty)
                {
                    return Err("store conversion/arity".into());
                }
                if name == "atomic_add"
                    && (!matches!(
                        ty,
                        "float32" | "float64" | "float16" | "bfloat16" | "int32" | "int64"
                    ) || op["effect"] != "atomic_rmw")
                {
                    return Err("unsupported atomic dtype/effect".into());
                }
            }
        } else if name == "indirect" {
            let args = op["args"].as_array().ok_or("indirect operands")?;
            if args.len() != 1
                || values
                    .get(args[0].as_str().ok_or("index SSA")?)
                    .map(String::as_str)
                    != Some("int64")
                || op["dtype"] != "int64"
                || op["semantic_dtype"] != "int64"
                || op["bounds"] != "require_in_range"
            {
                return Err("unsupported indirect bounds/dtype".into());
            }
            semantic::check_index(&op["size"], scalars, false)?;
            let id = op["id"].as_str().ok_or("index result")?;
            if values.insert(id.into(), "int64".into()).is_some() {
                return Err("duplicate SSA".into());
            }
            checked.insert(id.into());
        } else if name == "masked" {
            let args = op["args"].as_array().ok_or("mask operands")?;
            if args.len() != 1
                || values
                    .get(args[0].as_str().unwrap_or(""))
                    .map(String::as_str)
                    != Some("bool")
            {
                return Err("mask predicate".into());
            }
            let mut inner = values.clone();
            let mut inner_checked = checked.clone();
            validate_region(
                op["body"].as_array().ok_or("mask body")?,
                buffers,
                scalars,
                &mut inner,
                &mut inner_checked,
                depth + 1,
                allow_fp8,
                allow_atomic_rng,
            )?;
            let ty = op["dtype"].as_str().ok_or("mask dtype")?;
            let sem_ty = op["semantic_dtype"].as_str().ok_or("mask semantic dtype")?;
            if !allow_fp8 && (fp8_format(ty).is_some() || fp8_format(sem_ty).is_some()) {
                return Err("fp8 unsupported in reduction".into());
            }
            elem(ty)?;
            elem(sem_ty)?;
            if (fp8_format(ty).is_some() || fp8_format(sem_ty).is_some()) && ty != sem_ty {
                return Err("mask fp8 semantic dtype mismatch".into());
            }
            if inner
                .get(op["result"].as_str().ok_or("mask result")?)
                .map(String::as_str)
                != Some(ty)
            {
                return Err("mask result type".into());
            }
            validate_constant(&op["other"], ty).map_err(|e| format!("mask fill: {e}"))?;
            let id = op["id"].as_str().ok_or("mask SSA")?;
            if values.insert(id.into(), ty.into()).is_some() {
                return Err("duplicate SSA".into());
            }
        } else if name == "rand" {
            if !allow_atomic_rng {
                return Err("rand unsupported in reduction".into());
            }
            let args = op["args"].as_array().ok_or("rand operands")?;
            if args.len() != 2
                || values
                    .get(args[0].as_str().ok_or("seed")?)
                    .map(String::as_str)
                    != Some("int64")
                || values
                    .get(args[1].as_str().ok_or("counter")?)
                    .map(String::as_str)
                    != Some("int32")
                || op["dtype"] != "float32"
                || op["semantic_dtype"] != "float32"
                || !matches!(
                    op["algorithm"].as_str(),
                    Some("philox4x32_10_top24" | "philox4x32_10_4x_top24")
                )
            {
                return Err("unsupported RNG contract".into());
            }
            let id = op["id"].as_str().ok_or("RNG SSA")?;
            if values.insert(id.into(), "float32".into()).is_some() {
                return Err("duplicate RNG SSA".into());
            }
        } else if name == "randn" {
            if !allow_atomic_rng {
                return Err("randn unsupported in reduction".into());
            }
            let args = op["args"].as_array().ok_or("randn operands")?;
            if args.len() != 2
                || values
                    .get(args[0].as_str().ok_or("seed")?)
                    .map(String::as_str)
                    != Some("int64")
                || values
                    .get(args[1].as_str().ok_or("counter")?)
                    .map(String::as_str)
                    != Some("int32")
                || op["dtype"] != "float32"
                || op["semantic_dtype"] != "float32"
                || op["algorithm"] != "philox4x32_10_4x_box_muller"
            {
                return Err("unsupported RNG contract".into());
            }
            let id = op["id"].as_str().ok_or("RNG SSA")?;
            if values.insert(id.into(), "float32".into()).is_some() {
                return Err("duplicate RNG SSA".into());
            }
        } else if name == "randint64" {
            if !allow_atomic_rng {
                return Err("randint64 unsupported in reduction".into());
            }
            let args = op["args"].as_array().ok_or("randint64 operands")?;
            if args.len() != 4
                || values
                    .get(args[0].as_str().ok_or("seed")?)
                    .map(String::as_str)
                    != Some("int64")
                || values
                    .get(args[1].as_str().ok_or("counter")?)
                    .map(String::as_str)
                    != Some("int32")
                || values
                    .get(args[2].as_str().ok_or("low")?)
                    .map(String::as_str)
                    != Some("int64")
                || values
                    .get(args[3].as_str().ok_or("high")?)
                    .map(String::as_str)
                    != Some("int64")
                || op["dtype"] != "int64"
                || op["semantic_dtype"] != "int64"
                || op["algorithm"] != "philox4x32_10_2x_mod_u64"
            {
                return Err("unsupported RNG contract".into());
            }
            let id = op["id"].as_str().ok_or("RNG SSA")?;
            if values.insert(id.into(), "int64".into()).is_some() {
                return Err("duplicate RNG SSA".into());
            }
        } else {
            semantic::validate_ops(
                std::slice::from_ref(op),
                buffers,
                scalars,
                values,
                depth,
                allow_fp8,
            )?;
        }
    }
    Ok(())
}
pub(crate) fn emit(
    s: &Scope,
    ops: &[Value],
    arrays: &[IrValue],
    linear: IrValue,
    scalars: &[IrValue],
    values: &mut HashMap<String, IrValue>,
) -> Result<(), Error> {
    for op in ops {
        let value = if matches!(op["op"].as_str(), Some("load" | "store" | "atomic_add")) {
            use cubecl_core::ir::{
                dialect::{
                    atomic::{AtomicFAddOp, AtomicIAddOp},
                    memory::{IndexOp, LoadOp, StoreOp},
                },
                types::scalar::IndexType,
            };
            let idx = address(s, &op["index"], linear, scalars, values)?;
            let idx = s.register_with_result(&CastOp::new(
                s.ctx_mut(),
                IndexType::get(s.ctx()).to_handle(),
                idx,
            ));
            if op["validate"] == true {
                semantic::validate_access(s, op, idx);
            }
            let ptr = s.register_with_result(&IndexOp::new(
                s.ctx_mut(),
                arrays[op["buffer"].as_u64().unwrap() as usize],
                idx,
                None,
            ));
            if op["op"] == "load" {
                let load = LoadOp::new(s.ctx_mut(), ptr);
                if op["streaming"] == true {
                    load.set_streaming(s.ctx());
                } else if op["retained"] == true {
                    load.set_retained(s.ctx());
                }
                Some(s.register_with_result(&load))
            } else {
                let arg = values[op["args"][0].as_str().unwrap()];
                if op["op"] == "atomic_add" {
                    if matches!(op["dtype"].as_str(), Some("int32" | "int64")) {
                        s.register_with_result(&AtomicIAddOp::new(s.ctx_mut(), ptr, arg));
                    } else {
                        s.register_with_result(&AtomicFAddOp::new(s.ctx_mut(), ptr, arg));
                    }
                } else {
                    s.register(&StoreOp::new(s.ctx_mut(), ptr, arg));
                }
                None
            }
        } else if op["op"] == "indirect" {
            use cubecl_core::ir::dialect::{
                bitwise::BitwiseAndOp,
                cmp::{SGreaterThanOrEqualOp, SLessThanOp},
            };
            let arg = values[op["args"][0].as_str().unwrap()];
            let size = semantic::index(s, &op["size"], linear, scalars)?;
            let zero = constant(s, &json!(0), "int64")?;
            let lower = s.register_with_result(&SGreaterThanOrEqualOp::new(s.ctx_mut(), arg, zero));
            let upper = s.register_with_result(&SLessThanOp::new(s.ctx_mut(), arg, size));
            let valid = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), lower, upper));
            s.register(&crate::require::RequireOp::new(s.ctx_mut(), valid));
            Some(arg)
        } else if op["op"] == "rand" {
            let args = op["args"].as_array().unwrap();
            Some(rand_scalar(
                s,
                values[args[0].as_str().unwrap()],
                values[args[1].as_str().unwrap()],
                op["algorithm"] == "philox4x32_10_4x_top24",
            )?)
        } else if op["op"] == "randn" {
            let args = op["args"].as_array().unwrap();
            Some(randn_scalar(
                s,
                values[args[0].as_str().unwrap()],
                values[args[1].as_str().unwrap()],
            )?)
        } else if op["op"] == "randint64" {
            let args = op["args"].as_array().unwrap();
            Some(randint64_scalar(
                s,
                values[args[0].as_str().unwrap()],
                values[args[1].as_str().unwrap()],
                values[args[2].as_str().unwrap()],
                values[args[3].as_str().unwrap()],
            ))
        } else {
            semantic::emit_with(
                s,
                std::slice::from_ref(op),
                arrays,
                linear,
                scalars,
                values,
                emit,
            )?;
            None
        };
        if let Some(v) = value {
            values.insert(op["id"].as_str().unwrap().into(), v);
        }
    }
    Ok(())
}
pub(crate) fn validate_description(d: &Value) -> Result<(), Error> {
    let ops = d["ops"].as_array().ok_or("operation list")?;
    fn contains(ops: &[Value], name: &str) -> bool {
        ops.iter().any(|op| {
            op["op"] == name
                || op["body"]
                    .as_array()
                    .is_some_and(|body| contains(body, name))
        })
    }
    let rng = contains(ops, "rand") || contains(ops, "randn") || contains(ops, "randint64");
    if rng
        && d["numel"]["op"] == "constant"
        && d["numel"]["value"]
            .as_i64()
            .is_some_and(|n| n > i32::MAX as i64)
    {
        return Err("unsupported RNG physical extent".into());
    }
    let atomic = contains(ops, "atomic_add");
    if d["effects"]
        != json!({"rng":if rng {Some("explicit_seed_counter")} else {None},"mutation":atomic})
    {
        return Err("unsupported state/effect declaration".into());
    }
    semantic::validate_description(d, 4, validate)
}

pub fn build(d: &Value) -> Result<cubecl_runtime::kernel::KernelDefinition, Error> {
    validate_description(d)?;
    pointwise::scalar::build_with(d, 4, validate, emit)
}

fn checked_predicate(
    v: &Value,
    scalars: &[Value],
    values: &HashMap<String, String>,
    checked: &HashSet<String>,
) -> Result<(), Error> {
    match v["op"].as_str().ok_or("predicate op missing")? {
        "bool_constant" => {
            v["value"]
                .as_bool()
                .ok_or("predicate bool_constant missing")?;
        }
        "lt" | "le" | "gt" | "ge" | "eq" | "ne" => {
            let args = v["args"].as_array().ok_or("predicate operands")?;
            if args.len() != 2 {
                return Err("predicate arity".into());
            }
            checked_index(&args[0], scalars, values, checked)?;
            checked_index(&args[1], scalars, values, checked)?;
        }
        "not" => {
            let args = v["args"].as_array().ok_or("predicate operands")?;
            if args.len() != 1 {
                return Err("predicate arity".into());
            }
            checked_predicate(&args[0], scalars, values, checked)?;
        }
        "and" | "or" => {
            let args = v["args"].as_array().ok_or("predicate operands")?;
            if args.len() < 2 {
                return Err("predicate arity".into());
            }
            for a in args {
                checked_predicate(a, scalars, values, checked)?;
            }
        }
        _ => return Err("unsupported address predicate".into()),
    }
    Ok(())
}

fn checked_index(
    v: &Value,
    scalars: &[Value],
    values: &HashMap<String, String>,
    checked: &HashSet<String>,
) -> Result<(), Error> {
    if v["op"] == "value" {
        if !checked.contains(v["id"].as_str().ok_or("indirect reference")?) {
            return Err("address requires a checked indirect SSA".into());
        }
        if values
            .get(v["id"].as_str().ok_or("indirect reference")?)
            .map(String::as_str)
            != Some("int64")
        {
            return Err("indirect reference requires i64 SSA".into());
        }
        return Ok(());
    }
    if v["op"] == "abs" {
        let args = v["args"].as_array().ok_or("address operands")?;
        if args.len() != 1 {
            return Err("address arity".into());
        }
        return checked_index(&args[0], scalars, values, checked);
    }
    if v["op"] == "where" {
        let args = v["args"].as_array().ok_or("address operands")?;
        if args.len() != 3 {
            return Err("address arity".into());
        }
        checked_predicate(&args[0], scalars, values, checked)?;
        checked_index(&args[1], scalars, values, checked)?;
        checked_index(&args[2], scalars, values, checked)?;
        return Ok(());
    }
    if matches!(
        v["op"].as_str(),
        Some("add" | "mul" | "floor_div" | "mod" | "max" | "min")
    ) {
        let args = v["args"].as_array().ok_or("address operands")?;
        if args.len() < 2
            || (matches!(v["op"].as_str(), Some("floor_div" | "mod")) && args.len() != 2)
        {
            return Err("address arity".into());
        }
        if matches!(v["op"].as_str(), Some("floor_div" | "mod")) {
            fn has_value(v: &Value) -> bool {
                v["op"] == "value"
                    || v["args"]
                        .as_array()
                        .is_some_and(|a| a.iter().any(has_value))
            }
            if has_value(v) {
                return Err("indirect quotient/modulo unsupported".into());
            }
            let mut direct = v.clone();
            direct["args"][0] = json!({"op":"constant","value":0});
            semantic::check_index(&direct, scalars, true)?;
        }
        for a in args {
            checked_index(a, scalars, values, checked)?
        }
        return Ok(());
    }
    semantic::check_index(v, scalars, true)
}
fn address(
    s: &Scope,
    v: &Value,
    linear: IrValue,
    scalars: &[IrValue],
    values: &HashMap<String, IrValue>,
) -> Result<IrValue, Error> {
    if v["op"] == "value" {
        return Ok(values[v["id"].as_str().unwrap()]);
    }
    if v["op"] == "abs" {
        let args = v["args"].as_array().unwrap();
        let operand = address(s, &args[0], linear, scalars, values)?;
        return semantic::index_abs(s, operand);
    }
    if v["op"] == "where" {
        let args = v["args"].as_array().unwrap();
        let cond = semantic::emit_predicate_with(s, &args[0], &|s, expr| {
            address(s, expr, linear, scalars, values)
        })?;
        let then_v = address(s, &args[1], linear, scalars, values)?;
        let else_v = address(s, &args[2], linear, scalars, values)?;
        return Ok(s.register_with_result(&SelectOp::new(s.ctx_mut(), cond, then_v, else_v)));
    }
    if matches!(v["op"].as_str(), Some("add" | "mul" | "max" | "min")) {
        let args = v["args"].as_array().unwrap();
        let mut result = address(s, &args[0], linear, scalars, values)?;
        for a in &args[1..] {
            let rhs = address(s, a, linear, scalars, values)?;
            result = match v["op"].as_str().unwrap() {
                "add" => s.register_with_result(&IAddOp::new(s.ctx_mut(), result, rhs)),
                "mul" => s.register_with_result(&IMulOp::new(s.ctx_mut(), result, rhs)),
                "max" => s.register_with_result(&SMaxOp::new(s.ctx_mut(), result, rhs)),
                "min" => s.register_with_result(&SMinOp::new(s.ctx_mut(), result, rhs)),
                _ => unreachable!(),
            };
        }
        return Ok(result);
    }
    semantic::index(s, v, linear, scalars)
}
