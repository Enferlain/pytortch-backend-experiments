//! Reduction combiners (sum, prod, max/min, any, xor_sum, Welford): identity,
//! combine, plane collectives, and the compensated sum.
use crate::ir::constant;
use crate::semantic;
use cubecl_core::ir::{
    Scope,
    dialect::{
        bitwise::{BitwiseAndOp, BitwiseOrOp, BitwiseXorOp},
        cmp::{
            BoolNotEqualOp, FEqualOp, FLessThanOrEqualOp, FMaxNanOp, FMinNanOp, SMaxOp, SMinOp,
            UMaxOp, UMinOp,
        },
        general::{CastOp, SelectOp},
        math::{FAbsOp, FAddOp, FDivOp, FMulOp, FSubOp, IAddOp, IMulOp},
        memory::StoreOp,
    },
    pliron::{r#type::Typed, value::Value as IrValue},
    types::scalar::BoolType,
};
use serde_json::{Value, json};
type Error = Box<dyn std::error::Error>;

/// Accumulator dtype for schema-3 reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AccType {
    F32,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl AccType {
    /// Canonical shared-memory allocation order: `F32` then `F64` first (so
    /// existing float32/float64 kernels emit bit-identical IR), followed by
    /// descending alignment (`I64`, `I32`, `I16`, `I8`, `U8`, `Bool`).
    pub(crate) const ALL: [AccType; 8] = [
        AccType::F32,
        AccType::F64,
        AccType::I64,
        AccType::I32,
        AccType::I16,
        AccType::I8,
        AccType::U8,
        AccType::Bool,
    ];

    pub(crate) fn index(self) -> usize {
        match self {
            AccType::F32 => 0,
            AccType::F64 => 1,
            AccType::I64 => 2,
            AccType::I32 => 3,
            AccType::I16 => 4,
            AccType::I8 => 5,
            AccType::U8 => 6,
            AccType::Bool => 7,
        }
    }

    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "float32" => Some(AccType::F32),
            "float64" => Some(AccType::F64),
            "int64" => Some(AccType::I64),
            "int32" => Some(AccType::I32),
            "int16" => Some(AccType::I16),
            "int8" => Some(AccType::I8),
            "uint8" => Some(AccType::U8),
            "bool" => Some(AccType::Bool),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            AccType::F32 => "float32",
            AccType::F64 => "float64",
            AccType::I64 => "int64",
            AccType::I32 => "int32",
            AccType::I16 => "int16",
            AccType::I8 => "int8",
            AccType::U8 => "uint8",
            AccType::Bool => "bool",
        }
    }

    #[cfg(test)]
    pub(crate) fn bytes(self) -> usize {
        match self {
            AccType::F32 | AccType::I32 => 4,
            AccType::F64 | AccType::I64 => 8,
            AccType::I16 => 2,
            AccType::I8 | AccType::U8 | AccType::Bool => 1,
        }
    }

    pub(crate) fn is_float(self) -> bool {
        matches!(self, AccType::F32 | AccType::F64)
    }

    pub(crate) fn is_signed_int(self) -> bool {
        matches!(
            self,
            AccType::I8 | AccType::I16 | AccType::I32 | AccType::I64
        )
    }

    pub(crate) fn is_int(self) -> bool {
        matches!(
            self,
            AccType::I8 | AccType::I16 | AccType::I32 | AccType::I64 | AccType::U8
        )
    }

    fn max_finite(self) -> f64 {
        match self {
            AccType::F32 => f32::MAX as f64,
            AccType::F64 => f64::MAX,
            _ => unreachable!("max_finite is only defined for float accumulators"),
        }
    }

    fn zero_json(self) -> Value {
        match self {
            AccType::F32 | AccType::F64 => json!(0.0),
            AccType::Bool => json!(false),
            _ => json!(0),
        }
    }

    fn one_json(self) -> Value {
        match self {
            AccType::F32 | AccType::F64 => json!(1.0),
            AccType::Bool => json!(true),
            _ => json!(1),
        }
    }

    fn min_value_json(self) -> Value {
        match self {
            AccType::F32 | AccType::F64 => json!("-inf"),
            AccType::I8 => json!(i8::MIN),
            AccType::I16 => json!(i16::MIN),
            AccType::I32 => json!(i32::MIN),
            AccType::I64 => json!(i64::MIN),
            AccType::U8 => json!(0),
            AccType::Bool => json!(false),
        }
    }

    fn max_value_json(self) -> Value {
        match self {
            AccType::F32 | AccType::F64 => json!("inf"),
            AccType::I8 => json!(i8::MAX),
            AccType::I16 => json!(i16::MAX),
            AccType::I32 => json!(i32::MAX),
            AccType::I64 => json!(i64::MAX),
            AccType::U8 => json!(u8::MAX),
            AccType::Bool => json!(true),
        }
    }
}

// Knuth TwoSum / Ogita-Rump-Oishi Sum2: retain the low-order addition
// residual separately. No reassociation or contraction permission is required.
// When ordinary addition becomes nonfinite, discard compensation so inf/NaN
// propagation follows ordinary addition rather than an inf-inf residual.
pub(crate) fn compensated_add(
    s: &Scope,
    acc: AccType,
    a: IrValue,
    c: IrValue,
    b: IrValue,
) -> Result<(IrValue, IrValue), Error> {
    let t = s.register_with_result(&FAddOp::new(s.ctx_mut(), a, b));
    let z = s.register_with_result(&FSubOp::new(s.ctx_mut(), t, a));
    let tz = s.register_with_result(&FSubOp::new(s.ctx_mut(), t, z));
    let low_a = s.register_with_result(&FSubOp::new(s.ctx_mut(), a, tz));
    let low_b = s.register_with_result(&FSubOp::new(s.ctx_mut(), b, z));
    let residual = s.register_with_result(&FAddOp::new(s.ctx_mut(), low_a, low_b));
    let corrected = s.register_with_result(&FAddOp::new(s.ctx_mut(), c, residual));
    let magnitude = s.register_with_result(&FAbsOp::new(s.ctx_mut(), t));
    let finite = s.register_with_result(&FLessThanOrEqualOp::new(
        s.ctx_mut(),
        magnitude,
        constant(s, &json!(acc.max_finite()), acc.name())?,
    ));
    let correction = s.register_with_result(&SelectOp::new(
        s.ctx_mut(),
        finite,
        corrected,
        constant(s, &json!(0.0), acc.name())?,
    ));
    Ok((t, correction))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CombinerKind {
    Sum,
    Prod,
    /// NaN-propagating, -0 < +0 for floats; signed/unsigned/bool max otherwise.
    Max,
    Min,
    /// Logical OR over `bool`.
    Any,
    /// Bitwise XOR over integers and `bool`.
    XorSum,
    /// Welford (mean, m2, weight) of one value per element.
    WelfordReduce,
    /// Welford of (mean, m2, weight) partials: split second stages, and
    /// masked first stages over (x, 0, 1).
    WelfordCombine,
}

/// A reduction type paired with its accumulator dtype, after CubeK's
/// `ReduceInstruction`. Values are slices of `arity()` components; every site
/// that once emitted a sum asks the combiner, in the same order, so the
/// float32 sum's IR is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Combiner {
    pub(crate) kind: CombinerKind,
    pub(crate) acc: AccType,
}

impl Combiner {
    pub(crate) fn from_descriptor(op: &Value) -> Result<Self, Error> {
        let kind_name = op["reduction_type"].as_str().unwrap_or("missing");
        let acc_name = op["accumulator_dtype"].as_str().unwrap_or("missing");
        let err = || {
            Err(
                format!("unsupported reduction operator/accumulator: {kind_name}/{acc_name}")
                    .into(),
            )
        };
        let Some(acc) = AccType::from_name(acc_name) else {
            return err();
        };
        let kind = match kind_name {
            "sum" => CombinerKind::Sum,
            "prod" => CombinerKind::Prod,
            "max" => CombinerKind::Max,
            "min" => CombinerKind::Min,
            "any" => CombinerKind::Any,
            "xor_sum" => CombinerKind::XorSum,
            "welford_reduce" => CombinerKind::WelfordReduce,
            "welford_combine" => CombinerKind::WelfordCombine,
            _ => return err(),
        };
        let supported = match kind {
            CombinerKind::Sum | CombinerKind::Prod | CombinerKind::Max | CombinerKind::Min => true,
            CombinerKind::Any => acc == AccType::Bool,
            CombinerKind::XorSum => !acc.is_float(),
            CombinerKind::WelfordReduce | CombinerKind::WelfordCombine => acc.is_float(),
        };
        if !supported {
            return err();
        }
        Ok(Combiner { kind, acc })
    }

    pub(crate) fn arity(self) -> usize {
        match self.kind {
            CombinerKind::Sum
            | CombinerKind::Prod
            | CombinerKind::Max
            | CombinerKind::Min
            | CombinerKind::Any
            | CombinerKind::XorSum => 1,
            CombinerKind::WelfordReduce | CombinerKind::WelfordCombine => 3,
        }
    }

    /// Operands of the reduction op: values lifted together per element.
    pub(crate) fn operands(self) -> usize {
        match self.kind {
            CombinerKind::WelfordCombine => 3,
            _ => 1,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self.kind {
            CombinerKind::Sum => "sum",
            CombinerKind::Prod => "prod",
            CombinerKind::Max => "max",
            CombinerKind::Min => "min",
            CombinerKind::Any => "any",
            CombinerKind::XorSum => "xor_sum",
            CombinerKind::WelfordReduce => "welford_reduce",
            CombinerKind::WelfordCombine => "welford_combine",
        }
    }

    /// Plans whose arithmetic is specific to one combiner or accumulator dtype.
    /// `final_plane` (`independent_planes_final9`) and `plane_shared_reference512`
    /// remain frozen float32-sum-only templates; `shared_tree_compensated` is
    /// float-sum-only across float32 and float64.
    pub(crate) fn supports(self, strategy: &str, final_plane: bool) -> bool {
        if final_plane || strategy == "plane_shared_reference512" {
            return self.kind == CombinerKind::Sum && self.acc == AccType::F32;
        }
        if strategy == "shared_tree_compensated" {
            return self.kind == CombinerKind::Sum && self.acc.is_float();
        }
        true
    }

    pub(crate) fn identity(self, s: &Scope) -> Result<Vec<IrValue>, Error> {
        let ty = self.acc.name();
        match self.kind {
            CombinerKind::Sum | CombinerKind::Any | CombinerKind::XorSum => {
                Ok(vec![constant(s, &self.acc.zero_json(), ty)?])
            }
            CombinerKind::Prod => Ok(vec![constant(s, &self.acc.one_json(), ty)?]),
            CombinerKind::Max => Ok(vec![constant(s, &self.acc.min_value_json(), ty)?]),
            CombinerKind::Min => Ok(vec![constant(s, &self.acc.max_value_json(), ty)?]),
            CombinerKind::WelfordReduce | CombinerKind::WelfordCombine => {
                let zero = constant(s, &json!(0.0), ty)?;
                Ok(vec![zero; 3])
            }
        }
    }

    /// Fresh locals, each initialised to its identity component; also returns
    /// the identity values for later neutral stores.
    pub(crate) fn identity_locals(
        self,
        s: &Scope,
        ty: cubecl_core::ir::pliron::r#type::TypeHandle,
    ) -> Result<(Vec<IrValue>, Vec<IrValue>), Error> {
        // Identity constants are created once, after the first local, which
        // is where the sum emitted its single constant.
        let mut locals = Vec::new();
        let mut identity = Vec::new();
        for i in 0..self.arity() {
            let local = s.create_local_mut(ty, None);
            if identity.is_empty() {
                identity = self.identity(s)?;
            }
            s.register(&StoreOp::new(s.ctx_mut(), local, identity[i]));
            locals.push(local);
        }
        Ok((locals, identity))
    }

    /// One reduced element, given as its `operands()` values, as
    /// accumulator components.
    pub(crate) fn lift(self, s: &Scope, values: &[IrValue]) -> Result<Vec<IrValue>, Error> {
        let ty = self.acc.name();
        Ok(match self.kind {
            CombinerKind::Sum
            | CombinerKind::Prod
            | CombinerKind::Max
            | CombinerKind::Min
            | CombinerKind::Any
            | CombinerKind::XorSum => vec![values[0]],
            CombinerKind::WelfordReduce => vec![
                values[0],
                constant(s, &json!(0.0), ty)?,
                constant(s, &json!(1.0), ty)?,
            ],
            CombinerKind::WelfordCombine => values.to_vec(),
        })
    }

    /// The logical reduction result of a final accumulator.
    /// Multi-value results are read through their components; the
    /// reduction's own id names the first one.
    pub(crate) fn output(self, value: &[IrValue]) -> IrValue {
        value[0]
    }

    /// Add one element (its operand values) to a private accumulator.
    /// Welford uses Triton's incremental update (`triton_helpers.
    /// welford_reduce`): one division and fewer roundings than combining the
    /// lifted (x, 0, 1). Every other type combines the lifted element.
    pub(crate) fn accumulate(
        self,
        s: &Scope,
        old: &[IrValue],
        operands: &[IrValue],
    ) -> Result<Vec<IrValue>, Error> {
        if self.kind != CombinerKind::WelfordReduce {
            let lifted = self.lift(s, operands)?;
            return Ok(self.combine(s, old, &lifted));
        }
        let (mean, m2, weight, x) = (old[0], old[1], old[2], operands[0]);
        let one = constant(s, &json!(1.0), self.acc.name())?;
        let delta = s.register_with_result(&FSubOp::new(s.ctx_mut(), x, mean));
        let weight = s.register_with_result(&FAddOp::new(s.ctx_mut(), weight, one));
        let step = s.register_with_result(&FDivOp::new(s.ctx_mut(), delta, weight));
        let mean = s.register_with_result(&FAddOp::new(s.ctx_mut(), mean, step));
        let spread = s.register_with_result(&FSubOp::new(s.ctx_mut(), x, mean));
        let spread = s.register_with_result(&FMulOp::new(s.ctx_mut(), delta, spread));
        let m2 = s.register_with_result(&FAddOp::new(s.ctx_mut(), m2, spread));
        Ok(vec![mean, m2, weight])
    }

    pub(crate) fn combine(self, s: &Scope, lhs: &[IrValue], rhs: &[IrValue]) -> Vec<IrValue> {
        match (self.kind, self.acc) {
            (CombinerKind::Sum, acc) if acc.is_float() => {
                vec![s.register_with_result(&FAddOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::Sum, acc) if acc.is_int() => vec![
                semantic::wrapping(s, acc.name(), lhs[0], rhs[0], |s, a, b| {
                    s.register_with_result(&IAddOp::new(s.ctx_mut(), a, b))
                })
                .expect("validated integer accumulator"),
            ],
            (CombinerKind::Sum | CombinerKind::Max | CombinerKind::Any, AccType::Bool) => {
                vec![s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::Prod, acc) if acc.is_float() => {
                vec![s.register_with_result(&FMulOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::Prod, acc) if acc.is_int() => vec![
                semantic::wrapping(s, acc.name(), lhs[0], rhs[0], |s, a, b| {
                    s.register_with_result(&IMulOp::new(s.ctx_mut(), a, b))
                })
                .expect("validated integer accumulator"),
            ],
            (CombinerKind::Prod | CombinerKind::Min, AccType::Bool) => {
                vec![s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::Max, acc) if acc.is_float() => {
                vec![s.register_with_result(&FMaxNanOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::Max, acc) if acc.is_signed_int() => {
                vec![s.register_with_result(&SMaxOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::Max, AccType::U8) => {
                vec![s.register_with_result(&UMaxOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::Min, acc) if acc.is_float() => {
                vec![s.register_with_result(&FMinNanOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::Min, acc) if acc.is_signed_int() => {
                vec![s.register_with_result(&SMinOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::Min, AccType::U8) => {
                vec![s.register_with_result(&UMinOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::XorSum, AccType::Bool) => {
                vec![s.register_with_result(&BoolNotEqualOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::XorSum, acc) if acc.is_int() => {
                vec![s.register_with_result(&BitwiseXorOp::new(s.ctx_mut(), lhs[0], rhs[0]))]
            }
            (CombinerKind::WelfordReduce | CombinerKind::WelfordCombine, acc) => {
                welford_combine(s, acc, lhs, rhs)
            }
            _ => unreachable!("validated combiner/accumulator pair"),
        }
    }

    /// The plane collective for this combiner.
    /// - Float sums keep `plane::FSumOp` so existing float32/float64 sum IR stays
    ///   unchanged.
    /// - Bool OR (`any`/`sum`/`max`) uses `plane::AnyOp`; bool AND (`prod`/`min`)
    ///   uses `plane::AllOp`.
    /// - Signed integer `sum`/`prod` use the explicit butterfly so every plane
    ///   combine goes through UB-free modular `semantic::wrapping` instead of
    ///   signed C++ `+`/`*` in `plane_reduce`.
    /// - Float `max`/`min` (NaN-propagating) and `prod`, integer `max`/`min`/
    ///   `xor_sum`, and bool `xor_sum` use the explicit descending butterfly.
    /// - Welford is not bitwise commutative, so butterfly lane 0 is broadcast.
    pub(crate) fn plane(self, s: &Scope, value: &[IrValue]) -> Result<Vec<IrValue>, Error> {
        match (self.kind, self.acc) {
            (CombinerKind::Sum, acc) if acc.is_float() => Ok(vec![s.register_with_result(
                &cubecl_core::ir::dialect::plane::FSumOp::new(s.ctx_mut(), value[0]),
            )]),
            (CombinerKind::Any | CombinerKind::Sum | CombinerKind::Max, AccType::Bool) => {
                Ok(vec![s.register_with_result(
                    &cubecl_core::ir::dialect::plane::AnyOp::new(s.ctx_mut(), value[0]),
                )])
            }
            (CombinerKind::Prod | CombinerKind::Min, AccType::Bool) => {
                Ok(vec![s.register_with_result(
                    &cubecl_core::ir::dialect::plane::AllOp::new(s.ctx_mut(), value[0]),
                )])
            }
            (CombinerKind::WelfordReduce | CombinerKind::WelfordCombine, _) => {
                let value = self.butterfly(s, value.to_vec(), &[16, 8, 4, 2, 1])?;
                Ok(broadcast(s, &value))
            }
            _ => self.butterfly(s, value.to_vec(), &[16, 8, 4, 2, 1]),
        }
    }

    /// Explicit shuffle-XOR butterfly over `distances`, combining with this
    /// combiner's own combine.
    pub(crate) fn butterfly(
        self,
        s: &Scope,
        mut value: Vec<IrValue>,
        distances: &[u32],
    ) -> Result<Vec<IrValue>, Error> {
        for distance in distances {
            let mask = constant(s, &json!(distance), "int32")?;
            let rhs: Vec<_> = value
                .iter()
                .map(|v| shuffle_xor_value(s, *v, mask))
                .collect();
            value = self.combine(s, &value, &rhs);
        }
        Ok(value)
    }
}

/// CUDA `__shfl_xor_sync` has no `bool` overload (implicit promotion is
/// ambiguous between `int` and `unsigned int`). Promote `bool` through `u32`
/// around shuffles; non-bool types emit `ShuffleXorOp` directly.
fn shuffle_xor_value(s: &Scope, v: IrValue, mask: IrValue) -> IrValue {
    let bool_ty = BoolType::get(s.ctx()).to_handle();
    if v.get_type(s.ctx()) == bool_ty {
        let u32_ty =
            cubecl_core::ir::ElemType::UInt(cubecl_core::ir::UIntKind::U32).to_type(s.ctx());
        let widened = s.register_with_result(&CastOp::new(s.ctx_mut(), u32_ty, v));
        let shuffled = s.register_with_result(&cubecl_core::ir::dialect::plane::ShuffleXorOp::new(
            s.ctx_mut(),
            widened,
            mask,
        ));
        return s.register_with_result(&CastOp::new(s.ctx_mut(), bool_ty, shuffled));
    }
    s.register_with_result(&cubecl_core::ir::dialect::plane::ShuffleXorOp::new(
        s.ctx_mut(),
        v,
        mask,
    ))
}

/// Lane 0's value on every lane of the plane.
pub(crate) fn broadcast(s: &Scope, value: &[IrValue]) -> Vec<IrValue> {
    let bool_ty = BoolType::get(s.ctx()).to_handle();
    value
        .iter()
        .map(|v| {
            if v.get_type(s.ctx()) == bool_ty {
                let u32_ty = cubecl_core::ir::ElemType::UInt(cubecl_core::ir::UIntKind::U32)
                    .to_type(s.ctx());
                let widened = s.register_with_result(&CastOp::new(s.ctx_mut(), u32_ty, *v));
                let b = s.register_with_result(&cubecl_core::ir::dialect::plane::BroadcastOp::new(
                    s.ctx_mut(),
                    widened,
                    cubecl_core::ir::attributes::IndexAttr::new(0),
                ));
                return s.register_with_result(&CastOp::new(s.ctx_mut(), bool_ty, b));
            }
            s.register_with_result(&cubecl_core::ir::dialect::plane::BroadcastOp::new(
                s.ctx_mut(),
                *v,
                cubecl_core::ir::attributes::IndexAttr::new(0),
            ))
        })
        .collect()
}

/// Chan's parallel Welford update in Triton's guarded form
/// (`triton_helpers.welford_combine`): equal means give delta 0 (equal
/// infinities, no inf - inf) and an empty pair gives ratio 0, so a finite
/// accumulator combined with the (0, 0, 0) identity is unchanged. An empty
/// lhs gives ratio exactly 1 (not Triton's w_b / w), so the identity on the
/// left is neutral too under approximate division. The m2 term keeps
/// Triton's left-to-right product, so non-power-of-two ratios round as
/// Triton's do, but its delta is 0 when either side is empty: that contributes
/// exactly 0 even when delta * delta would overflow (Triton's inf * 0 = NaN).
fn welford_combine(s: &Scope, acc: AccType, a: &[IrValue], b: &[IrValue]) -> Vec<IrValue> {
    let ty = acc.name();
    let f = |v: f64| constant(s, &json!(v), ty).unwrap();
    let add = |x, y| s.register_with_result(&FAddOp::new(s.ctx_mut(), x, y));
    let mul = |x, y| s.register_with_result(&FMulOp::new(s.ctx_mut(), x, y));
    let select = |c, x, y| s.register_with_result(&SelectOp::new(s.ctx_mut(), c, x, y));
    let (mean_a, m2_a, w_a) = (a[0], a[1], a[2]);
    let (mean_b, m2_b, w_b) = (b[0], b[1], b[2]);
    let same = s.register_with_result(&FEqualOp::new(s.ctx_mut(), mean_a, mean_b));
    let difference = s.register_with_result(&FSubOp::new(s.ctx_mut(), mean_b, mean_a));
    let delta = select(same, f(0.0), difference);
    let weight = add(w_a, w_b);
    let empty = s.register_with_result(&FEqualOp::new(s.ctx_mut(), weight, f(0.0)));
    let ratio = s.register_with_result(&FDivOp::new(s.ctx_mut(), w_b, weight));
    let ratio = select(empty, f(0.0), ratio);
    // An empty lhs takes the rhs exactly: w_b / w_b under approximate
    // division can be 1 - ulp, which would drift the mean of constant rows.
    let lhs_empty = s.register_with_result(&FEqualOp::new(s.ctx_mut(), w_a, f(0.0)));
    let ratio = select(lhs_empty, f(1.0), ratio);
    let mean = add(mean_a, mul(delta, ratio));
    let rhs_empty = s.register_with_result(&FEqualOp::new(s.ctx_mut(), w_b, f(0.0)));
    let spread = select(lhs_empty, f(0.0), delta);
    let spread = select(rhs_empty, f(0.0), spread);
    let m2 = add(add(m2_a, m2_b), mul(mul(mul(spread, spread), w_a), ratio));
    vec![mean, m2, weight]
}

// compensated_add's finite correction bound relies on the <=1,048,576 extent
// enforced in stage5.artifact.Kernel._layout; this is not arbitrary-length Sum2.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combiners_map_descriptor_types() {
        for acc in AccType::ALL {
            for (kind, expected_kind) in [
                ("sum", CombinerKind::Sum),
                ("prod", CombinerKind::Prod),
                ("max", CombinerKind::Max),
                ("min", CombinerKind::Min),
            ] {
                let op = json!({"reduction_type": kind, "accumulator_dtype": acc.name()});
                let combiner = Combiner::from_descriptor(&op).unwrap();
                assert_eq!(
                    combiner,
                    Combiner {
                        kind: expected_kind,
                        acc
                    }
                );
                assert_eq!(combiner.name(), kind);
                assert_eq!(combiner.arity(), 1);
                assert_eq!(combiner.operands(), 1);
            }
        }
        // any is bool-only.
        let any_bool = Combiner::from_descriptor(&json!({
            "reduction_type": "any", "accumulator_dtype": "bool"
        }))
        .unwrap();
        assert_eq!(
            any_bool,
            Combiner {
                kind: CombinerKind::Any,
                acc: AccType::Bool
            }
        );
        // xor_sum is integer + bool (non-float).
        for acc in [
            AccType::I8,
            AccType::I16,
            AccType::I32,
            AccType::I64,
            AccType::U8,
            AccType::Bool,
        ] {
            let op = json!({"reduction_type": "xor_sum", "accumulator_dtype": acc.name()});
            let combiner = Combiner::from_descriptor(&op).unwrap();
            assert_eq!(
                combiner,
                Combiner {
                    kind: CombinerKind::XorSum,
                    acc
                }
            );
            assert_eq!(combiner.arity(), 1);
            assert_eq!(combiner.operands(), 1);
        }
        // Welford is float32 / float64 only.
        for acc in [AccType::F32, AccType::F64] {
            for (kind, expected_kind, arity, operands) in [
                ("welford_reduce", CombinerKind::WelfordReduce, 3, 1),
                ("welford_combine", CombinerKind::WelfordCombine, 3, 3),
            ] {
                let op = json!({"reduction_type": kind, "accumulator_dtype": acc.name()});
                let combiner = Combiner::from_descriptor(&op).unwrap();
                assert_eq!(
                    combiner,
                    Combiner {
                        kind: expected_kind,
                        acc
                    }
                );
                assert_eq!(combiner.arity(), arity);
                assert_eq!(combiner.operands(), operands);
            }
        }
        // Invalid pairs are rejected with the named error prefix.
        for op in [
            json!({"reduction_type": "xor_sum", "accumulator_dtype": "float32"}),
            json!({"reduction_type": "xor_sum", "accumulator_dtype": "float64"}),
            json!({"reduction_type": "any", "accumulator_dtype": "int32"}),
            json!({"reduction_type": "any", "accumulator_dtype": "float32"}),
            json!({"reduction_type": "welford_reduce", "accumulator_dtype": "int64"}),
            json!({"reduction_type": "welford_combine", "accumulator_dtype": "bool"}),
            json!({"reduction_type": "max", "accumulator_dtype": "float16"}),
            json!({"reduction_type": "welford_reduce", "accumulator_dtype": "bfloat16"}),
            json!({"accumulator_dtype": "float32"}),
        ] {
            let error = Combiner::from_descriptor(&op).unwrap_err().to_string();
            assert!(
                error.starts_with("unsupported reduction operator/accumulator: "),
                "{op} -> {error}"
            );
        }
    }

    #[test]
    fn sum_only_plans_reject_other_combiners_and_non_float_sums() {
        let strategies = [
            "shared_tree",
            "shared_tree_compensated",
            "plane_shared",
            "plane_shared_load_batch",
            "plane_shared_reference512",
            "independent_planes",
            "coalesced_columns",
        ];
        let f32_sum = Combiner {
            kind: CombinerKind::Sum,
            acc: AccType::F32,
        };
        let f64_sum = Combiner {
            kind: CombinerKind::Sum,
            acc: AccType::F64,
        };
        for strategy in strategies {
            assert!(f32_sum.supports(strategy, false));
            assert_eq!(
                f64_sum.supports(strategy, false),
                strategy != "plane_shared_reference512",
                "{strategy}"
            );
            let non_sum_allowed = !matches!(
                strategy,
                "shared_tree_compensated" | "plane_shared_reference512"
            );
            // Integer and bool sums must reject float-sum-only strategies too.
            for acc in [
                AccType::I8,
                AccType::I16,
                AccType::I32,
                AccType::I64,
                AccType::U8,
                AccType::Bool,
            ] {
                let int_sum = Combiner {
                    kind: CombinerKind::Sum,
                    acc,
                };
                assert_eq!(
                    int_sum.supports(strategy, false),
                    non_sum_allowed,
                    "{strategy} {acc:?}"
                );
                assert!(!int_sum.supports("independent_planes", true));
            }
            for acc in [AccType::F32, AccType::F64] {
                for other_kind in [
                    CombinerKind::Prod,
                    CombinerKind::Max,
                    CombinerKind::Min,
                    CombinerKind::WelfordReduce,
                    CombinerKind::WelfordCombine,
                ] {
                    let other = Combiner {
                        kind: other_kind,
                        acc,
                    };
                    assert_eq!(
                        other.supports(strategy, false),
                        non_sum_allowed,
                        "{strategy}"
                    );
                    assert!(!other.supports("independent_planes", true));
                }
            }
            for other in [
                Combiner {
                    kind: CombinerKind::Any,
                    acc: AccType::Bool,
                },
                Combiner {
                    kind: CombinerKind::XorSum,
                    acc: AccType::I32,
                },
                Combiner {
                    kind: CombinerKind::XorSum,
                    acc: AccType::Bool,
                },
                Combiner {
                    kind: CombinerKind::Prod,
                    acc: AccType::I64,
                },
            ] {
                assert_eq!(
                    other.supports(strategy, false),
                    non_sum_allowed,
                    "{strategy}"
                );
                assert!(!other.supports("independent_planes", true));
            }
        }
        assert!(f32_sum.supports("independent_planes", true));
        assert!(!f64_sum.supports("independent_planes", true));
    }
}
