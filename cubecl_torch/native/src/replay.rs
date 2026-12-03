//! The recorded body's emitter, for the runtime bridge's fused reduce
//! (fused-reduction-bridge 3.1): the descriptor compiler's own op emitter,
//! called from inside CubeK's kernel expansion instead of a kernel of ours.
//!
//! A reduction descriptor's ops split at its one reduction into the operand's
//! ops (replayed per element in `read_input`) and the per-output ops and stores
//! (replayed in `write_output`, with the reduced value bound to the reduction's
//! id). Index expressions name the output coordinate `linear` and the reduction
//! coordinate `{"op": "reduction"}`, which [`bind_reduction`] turns into scalar
//! slot `slot` for [`emit`].
use crate::reduction::analysis;
use crate::semantic;
use cubecl_core::ir::{Scope, pliron::value::Value as IrValue};
use serde_json::Value;
use std::collections::HashMap;

pub type Error = Box<dyn std::error::Error>;

/// Checks a reduction descriptor (schema 3) as the descriptor compiler does
/// before building any kernel: buffers, scalars, indices and ops.
pub fn validate(descriptor: &Value) -> Result<(), Error> {
    analysis::validate_description(descriptor)
}

/// `ops` with every reduction coordinate in their indices read from scalar
/// slot `slot` instead.
pub fn bind_reduction(ops: &[Value], slot: usize) -> Vec<Value> {
    match analysis::bind_coordinate(&Value::Array(ops.to_vec()), slot) {
        Value::Array(bound) => bound,
        _ => unreachable!("bind_coordinate keeps an array an array"),
    }
}

/// The element type of a descriptor dtype name (`"float32"`, `"bfloat16"`, ...).
pub fn elem(dtype: &str) -> Result<cubecl_core::ir::ElemType, Error> {
    crate::ir::elem(dtype)
}

/// A constant of descriptor dtype `dtype` (`"int64"` for index arithmetic).
pub fn constant(scope: &Scope, value: i64, dtype: &str) -> Result<IrValue, Error> {
    crate::ir::constant(scope, &serde_json::json!(value), dtype)
}

/// A zero constant of descriptor dtype `dtype` (`false` for `"bool"`, `0.0` for floats, `0` for ints).
pub fn zero(scope: &Scope, dtype: &str) -> Result<IrValue, Error> {
    let val = match dtype {
        "bool" => serde_json::json!(false),
        "float16" | "bfloat16" | "float32" | "float64" => serde_json::json!(0.0),
        _ => serde_json::json!(0),
    };
    crate::ir::constant(scope, &val, dtype)
}

/// Emits `ops` into `scope`: loads and stores through `arrays` (indexed by
/// each op's `buffer`), indices over `linear` and `scalars`, every result
/// inserted into `values` by its id (which may hold values defined before).
pub fn emit(
    scope: &Scope,
    ops: &[Value],
    arrays: &[IrValue],
    linear: IrValue,
    scalars: &[IrValue],
    values: &mut HashMap<String, IrValue>,
) -> Result<(), Error> {
    semantic::emit(scope, ops, arrays, linear, scalars, values)
}

/// Emits `ops` into `scope` starting from pre-populated `seeds` (such as a
/// reduced scalar, broadcast outer values, or register-held live slots) and
/// returns the IR values named by `requested` in order.
pub fn emit_with_seeds(
    scope: &Scope,
    ops: &[Value],
    arrays: &[IrValue],
    linear: IrValue,
    scalars: &[IrValue],
    seeds: &HashMap<String, IrValue>,
    requested: &[String],
) -> Result<Vec<IrValue>, Error> {
    let mut values = seeds.clone();
    semantic::emit(scope, ops, arrays, linear, scalars, &mut values)?;
    requested
        .iter()
        .map(|id| {
            values
                .get(id)
                .copied()
                .ok_or_else(|| Error::from(format!("seeded replay did not produce {id:?}")))
        })
        .collect()
}
