//! IR-building helpers shared by the kernel builders: storage dtypes,
//! constants, guarded branches and indexed or vector pointers.
use cubecl_core::ir::{
    ConstantValue, ElemType, FloatKind, IntKind, OpInserter, Scope, UIntKind,
    attributes::FloatAttr,
    dialect::{
        branch::IfOp,
        general::{CastOp, ReinterpretCastOp},
        memory::IndexOp,
    },
    f64_to_f32_round_to_odd,
    pliron::{
        attribute::boxed_attr_cast,
        builtin::ops::ConstantOp,
        r#type::{TypeHandle, Typed},
        value::Value as IrValue,
    },
    types::{FloatOverflowPolicy, Fp8Format, PointerType, VectorType, scalar::IndexType},
};
use serde_json::{Value, json};
type Error = Box<dyn std::error::Error>;

/// Authoritative static dtype facts for the Rust compiler and bridge.
///
/// Mirrors `cubecl_torch/runtime/dtypes.py` `SPECS` and is checked for exact
/// parity by `cubecl_torch/testing/test_dtype_consistency.py`. Capability
/// policies (storage, reductions, vectorization) stay owned by their callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DtypeFact {
    pub name: &'static str,
    pub elem: ElemType,
    pub bytes: usize,
    pub kind: &'static str,
    pub signed: bool,
    pub bits: u32,
}

pub const DTYPE_FACTS: &[DtypeFact] = &[
    DtypeFact {
        name: "float32",
        elem: ElemType::Float(FloatKind::F32),
        bytes: 4,
        kind: "float",
        signed: true,
        bits: 32,
    },
    DtypeFact {
        name: "float16",
        elem: ElemType::Float(FloatKind::F16),
        bytes: 2,
        kind: "float",
        signed: true,
        bits: 16,
    },
    DtypeFact {
        name: "bfloat16",
        elem: ElemType::Float(FloatKind::BF16),
        bytes: 2,
        kind: "float",
        signed: true,
        bits: 16,
    },
    DtypeFact {
        name: "float8_e4m3fn",
        elem: ElemType::Float(FloatKind::E4M3),
        bytes: 1,
        kind: "float",
        signed: true,
        bits: 8,
    },
    DtypeFact {
        name: "float8_e5m2",
        elem: ElemType::Float(FloatKind::E5M2),
        bytes: 1,
        kind: "float",
        signed: true,
        bits: 8,
    },
    // IEEE binary64 float storage, compute, and lifted scalar values.
    DtypeFact {
        name: "float64",
        elem: ElemType::Float(FloatKind::F64),
        bytes: 8,
        kind: "float",
        signed: true,
        bits: 64,
    },
    DtypeFact {
        name: "bool",
        elem: ElemType::Bool,
        bytes: 1,
        kind: "bool",
        signed: false,
        bits: 1,
    },
    DtypeFact {
        name: "int8",
        elem: ElemType::Int(IntKind::I8),
        bytes: 1,
        kind: "int",
        signed: true,
        bits: 8,
    },
    DtypeFact {
        name: "int16",
        elem: ElemType::Int(IntKind::I16),
        bytes: 2,
        kind: "int",
        signed: true,
        bits: 16,
    },
    DtypeFact {
        name: "int32",
        elem: ElemType::Int(IntKind::I32),
        bytes: 4,
        kind: "int",
        signed: true,
        bits: 32,
    },
    DtypeFact {
        name: "int64",
        elem: ElemType::Int(IntKind::I64),
        bytes: 8,
        kind: "int",
        signed: true,
        bits: 64,
    },
    DtypeFact {
        name: "uint8",
        elem: ElemType::UInt(UIntKind::U8),
        bytes: 1,
        kind: "int",
        signed: false,
        bits: 8,
    },
];

pub fn dtype_facts() -> &'static [DtypeFact] {
    DTYPE_FACTS
}

pub fn dtype_fact(name: &str) -> Option<&'static DtypeFact> {
    DTYPE_FACTS.iter().find(|f| f.name == name)
}

pub fn integer(name: &str) -> Option<(bool, u32)> {
    dtype_fact(name)
        .filter(|f| matches!(f.kind, "bool" | "int"))
        .map(|f| (f.signed, f.bits))
}

pub fn elem(name: &str) -> Result<ElemType, Error> {
    dtype_fact(name)
        .map(|f| f.elem)
        .ok_or_else(|| format!("unsupported dtype {name}").into())
}

pub fn elem_name(elem: ElemType) -> Result<&'static str, Error> {
    DTYPE_FACTS
        .iter()
        .find(|f| f.elem == elem)
        .map(|f| f.name)
        .ok_or_else(|| format!("unsupported elem dtype {elem:?}").into())
}

pub fn elem_bytes(name: &str) -> Result<usize, Error> {
    dtype_fact(name)
        .map(|f| f.bytes)
        .ok_or_else(|| format!("unsupported dtype {name}").into())
}

pub fn dtype_facts_json() -> String {
    let entries: Vec<Value> = DTYPE_FACTS
        .iter()
        .map(|f| {
            json!({
                "name": f.name,
                "itemsize": f.bytes,
                "kind": f.kind,
                "signed": f.signed,
                "bits": f.bits,
            })
        })
        .collect();
    Value::Array(entries).to_string()
}
pub(crate) fn fp8_format(name: &str) -> Option<Fp8Format> {
    match name {
        "float8_e4m3fn" => Some(Fp8Format::E4M3),
        "float8_e5m2" => Some(Fp8Format::E5M2),
        _ => None,
    }
}

/// Encode a JSON literal into raw FP8 bits under PyTorch's default conversion
/// policy for `ty` (`SaturateFinite` for `float8_e4m3fn`, `OverflowToInf` for
/// `float8_e5m2`), preserving `-0.0`, `±NaN` (`"nan"` / `"-nan"`), and `±inf`
/// without double-rounding JSON `f64` literals.
pub(crate) fn fp8_constant_bits(v: &Value, ty: &str) -> Result<u8, Error> {
    let fmt = fp8_format(ty).ok_or_else(|| format!("{ty} is not an fp8 dtype"))?;
    let policy = match fmt {
        Fp8Format::E4M3 => FloatOverflowPolicy::SaturateFinite,
        Fp8Format::E5M2 => FloatOverflowPolicy::OverflowToInf,
        Fp8Format::UE8M0 => return Err("ue8m0 constants unsupported".into()),
    };
    let f32_val = if let Some(f) = v.as_f64() {
        f64_to_f32_round_to_odd(f)
    } else {
        match v.as_str() {
            Some("nan") => f32::from_bits(0x7fc0_0000),
            Some("-nan") => f32::from_bits(0xffc0_0000),
            Some("inf") => f32::INFINITY,
            Some("-inf") => f32::NEG_INFINITY,
            _ => return Err("invalid fp8 constant".into()),
        }
    };
    fmt.encode_f32_bits(f32_val, policy)
        .ok_or_else(|| format!("invalid fp8 constant encoding for {ty}").into())
}

/// Validate any descriptor constant (integer, bool, float, or FP8).
pub(crate) fn validate_constant(v: &Value, ty: &str) -> Result<(), Error> {
    if fp8_format(ty).is_some() {
        fp8_constant_bits(v, ty).map(|_| ())
    } else {
        constant_value(v, ty).map(|_| ())
    }
}

/// The descriptor constant `v` as a value of `ty`, range-checked for integers.
pub(crate) fn constant_value(v: &Value, ty: &str) -> Result<ConstantValue, Error> {
    if fp8_format(ty).is_some() {
        return Err("fp8 constants require fp8_constant_bits".into());
    }
    Ok(match integer(ty) {
        Some((_, 1)) => ConstantValue::Bool(v.as_bool().ok_or("bool constant missing")?),
        Some((true, width)) => {
            let x = v.as_i64().ok_or("integer constant missing")?;
            if width < 64 && !(-(1i64 << (width - 1))..1i64 << (width - 1)).contains(&x) {
                return Err(format!("constant {x} outside {ty}").into());
            }
            ConstantValue::Int(x)
        }
        Some((false, width)) => {
            let x = v.as_u64().ok_or("unsigned constant missing")?;
            if x >= 1u64 << width {
                return Err(format!("constant {x} outside {ty}").into());
            }
            ConstantValue::UInt(x)
        }
        None => ConstantValue::Float(if let Some(f) = v.as_f64() {
            f
        } else {
            match v.as_str() {
                Some("nan") => f64::NAN,
                Some("inf") => f64::INFINITY,
                Some("-inf") => f64::NEG_INFINITY,
                _ => return Err("invalid float constant".into()),
            }
        }),
    })
}
pub(crate) fn constant(s: &Scope, v: &Value, ty: &str) -> Result<IrValue, Error> {
    if let Some(fmt) = fp8_format(ty) {
        let bits = fp8_constant_bits(v, ty)?;
        let attr = FloatAttr::from_fp8_bits(s.ctx(), fmt, bits).ok_or("fp8 constant attr")?;
        return Ok(s.register_with_result(&ConstantOp::new(s.ctx_mut(), Box::new(attr))));
    }
    let attr = constant_value(v, ty)?.as_attribute(s.ctx(), elem(ty)?);
    Ok(s.register_with_result(&ConstantOp::new(
        s.ctx_mut(),
        boxed_attr_cast(attr).ok_or("constant attr")?,
    )))
}

pub(crate) fn pointer(s: &Scope, array: IrValue, coordinate: IrValue) -> IrValue {
    let index = s.register_with_result(&CastOp::new(
        s.ctx_mut(),
        IndexType::get(s.ctx()).to_handle(),
        coordinate,
    ));
    s.register_with_result(&IndexOp::new(s.ctx_mut(), array, index, None))
}

pub(crate) fn branch<F>(s: &Scope, cond: IrValue, body: F) -> Result<(), Error>
where
    F: FnOnce(&Scope) -> Result<(), Error>,
{
    let op = IfOp::new(s.ctx_mut(), cond);
    let child = s.branch_child(OpInserter::new_at_block_end(op.then_block(s.ctx())));
    body(&child)?;
    child.terminate_yield();
    s.branch_child(OpInserter::new_at_block_end(op.else_block(s.ctx())))
        .terminate_yield();
    s.register(&op);
    Ok(())
}
pub(crate) fn vector_type(s: &Scope, ty: &str, width: usize) -> Result<TypeHandle, Error> {
    Ok(VectorType::get(s.ctx(), elem(ty)?.to_type(s.ctx()), width).to_handle())
}
pub(crate) fn vector_pointer(
    s: &Scope,
    p: IrValue,
    ty: &str,
    width: usize,
) -> Result<IrValue, Error> {
    let space = p
        .get_type(s.ctx())
        .deref(s.ctx())
        .downcast_ref::<PointerType>()
        .ok_or("vector reinterpret requires a pointer")?
        .address_space;
    let t = PointerType::get(s.ctx(), vector_type(s, ty, width)?, space).to_handle();
    Ok(s.register_with_result(&ReinterpretCastOp::new(s.ctx_mut(), t, p)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn integer_constants_are_range_checked_per_width() {
        for (ty, low, high) in [
            ("int8", json!(-128), json!(127)),
            ("int16", json!(-32768), json!(32767)),
            ("int32", json!(i32::MIN), json!(i32::MAX)),
            ("int64", json!(i64::MIN), json!(i64::MAX)),
            ("uint8", json!(0), json!(255)),
        ] {
            elem(ty).unwrap();
            constant_value(&low, ty).unwrap();
            constant_value(&high, ty).unwrap();
        }
        for (ty, v) in [
            ("int8", json!(-129)),
            ("int8", json!(128)),
            ("int16", json!(32768)),
            ("int32", json!(i32::MAX as i64 + 1)),
            ("uint8", json!(256)),
            ("uint8", json!(-1)),
            ("int64", json!(1.5)),
            ("bool", json!(1)),
        ] {
            assert!(constant_value(&v, ty).is_err(), "{ty} {v}");
        }
        assert!(elem("uint16").is_err());
        assert_eq!(integer("uint8"), Some((false, 8)));
        assert_eq!(integer("float32"), None);
    }

    #[test]
    fn dtype_facts_round_trip_and_match_elem_size() {
        for fact in dtype_facts() {
            assert_eq!(elem(fact.name).unwrap(), fact.elem);
            assert_eq!(elem_name(fact.elem).unwrap(), fact.name);
            assert_eq!(elem_bytes(fact.name).unwrap(), fact.bytes);
            assert_eq!(fact.elem.size(), fact.bytes);
        }
        assert!(elem_name(ElemType::UInt(UIntKind::U16)).is_err());
        assert!(elem_bytes("uint16").is_err());
        let parsed: Value = serde_json::from_str(&dtype_facts_json()).unwrap();
        assert_eq!(parsed.as_array().unwrap().len(), dtype_facts().len());
    }

    #[test]
    fn fp8_constants_preserve_sign_policy_and_round_once() {
        // Signed zeros, signed NaNs, infinities, and overflow policy defaults.
        let neg_zero: Value = serde_json::from_str("-0.0").unwrap();
        assert_eq!(
            fp8_constant_bits(&json!(0.0), "float8_e4m3fn").unwrap(),
            0x00
        );
        assert_eq!(fp8_constant_bits(&neg_zero, "float8_e4m3fn").unwrap(), 0x80);
        assert_eq!(
            fp8_constant_bits(&json!("nan"), "float8_e4m3fn").unwrap(),
            0x7f
        );
        assert_eq!(
            fp8_constant_bits(&json!("-nan"), "float8_e4m3fn").unwrap(),
            0xff
        );
        assert_eq!(
            fp8_constant_bits(&json!("inf"), "float8_e4m3fn").unwrap(),
            0x7e
        );
        assert_eq!(
            fp8_constant_bits(&json!("-inf"), "float8_e4m3fn").unwrap(),
            0xfe
        );
        assert_eq!(
            fp8_constant_bits(&json!(500.0), "float8_e4m3fn").unwrap(),
            0x7e
        );
        assert_eq!(
            fp8_constant_bits(&json!(-500.0), "float8_e4m3fn").unwrap(),
            0xfe
        );

        assert_eq!(fp8_constant_bits(&json!(0.0), "float8_e5m2").unwrap(), 0x00);
        assert_eq!(fp8_constant_bits(&neg_zero, "float8_e5m2").unwrap(), 0x80);
        assert_eq!(
            fp8_constant_bits(&json!("nan"), "float8_e5m2").unwrap(),
            0x7e
        );
        assert_eq!(
            fp8_constant_bits(&json!("-nan"), "float8_e5m2").unwrap(),
            0xfe
        );
        assert_eq!(
            fp8_constant_bits(&json!("inf"), "float8_e5m2").unwrap(),
            0x7c
        );
        assert_eq!(
            fp8_constant_bits(&json!("-inf"), "float8_e5m2").unwrap(),
            0xfc
        );
        assert_eq!(
            fp8_constant_bits(&json!(61440.0), "float8_e5m2").unwrap(),
            0x7c
        );
        assert_eq!(
            fp8_constant_bits(&json!(-61440.0), "float8_e5m2").unwrap(),
            0xfc
        );
        assert_eq!(
            fp8_constant_bits(&json!(60000.0), "float8_e5m2").unwrap(),
            0x7b
        );

        // Round-to-odd f64 -> f32 prevents double rounding on FP8 midpoints:
        // e4m3fn midpoint between 1.0 (0x38, even) and 1.125 (0x39, odd) is 1.0625.
        // 1.0625 + 2^-40 is strictly above the midpoint, so exact RTNE rounds up to 1.125 (0x39).
        // Naive `as f32` would round it down to exact 1.0625f32 and then tie-to-even back to 1.0 (0x38).
        let just_above_midpoint = 1.0625f64 + f64::from_bits(0x3d70_0000_0000_0000); // + 2^-40
        assert_eq!(just_above_midpoint as f32, 1.0625f32);
        assert_eq!(
            fp8_constant_bits(&json!(just_above_midpoint), "float8_e4m3fn").unwrap(),
            0x39
        );
        // Exact midpoint 1.0625 ties to even -> 1.0 (0x38).
        assert_eq!(
            fp8_constant_bits(&json!(1.0625), "float8_e4m3fn").unwrap(),
            0x38
        );

        // Non-FP8 floats keep rejecting "-nan" so non-FP8 descriptors are unchanged.
        assert!(constant_value(&json!("-nan"), "float32").is_err());
        assert!(constant_value(&json!("-nan"), "float16").is_err());
        assert!(constant_value(&json!("-nan"), "bfloat16").is_err());
        assert!(validate_constant(&json!("-nan"), "float32").is_err());
        assert!(validate_constant(&json!("-nan"), "float8_e4m3fn").is_ok());
        assert!(validate_constant(&json!("-nan"), "float8_e5m2").is_ok());
    }
}
