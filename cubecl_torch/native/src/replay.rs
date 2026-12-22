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
use crate::ir::{pointer, vector_pointer, vector_type};
use crate::reduction::analysis;
use crate::reduction::vector as red_vector;
use crate::semantic;
use cubecl_core::ir::{
    Scope,
    dialect::{
        cmp::INotEqualOp,
        general::CastOp,
        math::IAddOp,
        memory::{LoadOp, StoreOp},
        vector::{CompositeConstructOp, CompositeExtractOp},
    },
    pliron::value::Value as IrValue,
};
use serde_json::{Value, json};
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

pub use crate::ir::{DtypeFact, dtype_fact, dtype_facts, dtype_facts_json, elem_bytes, elem_name};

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
    let fact = crate::ir::dtype_fact(dtype).ok_or_else(|| format!("unsupported dtype {dtype}"))?;
    let val = match fact.kind {
        "bool" => serde_json::json!(false),
        "float" => serde_json::json!(0.0),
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

/// Static linear coefficient of the reduction coordinate in `index`, when
/// `index` is affine in that coordinate (`Some(1)` for unit-stride contiguous
/// access, `Some(0)` for reduction-invariant broadcast access).
pub fn reduction_coefficient(index: &Value, bound_slot: Option<usize>) -> Option<i64> {
    red_vector::reduction_coefficient(index, bound_slot)
}

/// Emits `ops` across `lanes` contiguous elements starting at `r_base` (binding
/// `r_base + lane` into scalar slot `base_scalars.len()`), using aligned
/// `VectorType` `LoadOp`s and `StoreOp`s whenever `buf_vec_widths[buffer]`
/// admits `per > 1`, `op["validate"] != true`, and
/// `reduction_coefficient(&op["index"], Some(reduction_slot)) == Some(1)`.
///
/// Reduction-invariant loads (`reduction_coefficient == Some(0)`, unvalidated)
/// are hoisted once per line. Per-lane arithmetic stays scalar, preserving
/// exact floating-point and low-precision cast semantics.
///
/// Returns one `Vec<IrValue>` of length `lanes` for each SSA id in `requested`.
#[allow(clippy::too_many_arguments)]
pub fn emit_vector_line(
    scope: &Scope,
    ops: &[Value],
    arrays: &[IrValue],
    linear: IrValue,
    base_scalars: &[IrValue],
    r_base: IrValue,
    lanes: usize,
    buf_vec_widths: &[usize],
    per_lane_seeds: &[HashMap<String, IrValue>],
    requested: &[String],
) -> Result<Vec<Vec<IrValue>>, Error> {
    assert_eq!(per_lane_seeds.len(), lanes);
    let reduction_slot = base_scalars.len();
    let mut base_with_r = Vec::with_capacity(reduction_slot + 1);
    base_with_r.extend_from_slice(base_scalars);
    base_with_r.push(r_base);

    if lanes == 1 {
        let out = emit_with_seeds(
            scope,
            ops,
            arrays,
            linear,
            &base_with_r,
            &per_lane_seeds[0],
            requested,
        )?;
        return Ok(out.into_iter().map(|v| vec![v]).collect());
    }

    // 1. Pre-load vectorized (`coeff == 1`, `per > 1`) and hoisted (`coeff == 0`) loads.
    let mut preloaded: HashMap<&str, Vec<IrValue>> = HashMap::new();
    for op in ops {
        if op["op"].as_str() != Some("load") || op["validate"] == true {
            continue;
        }
        let Some(id) = op["id"].as_str() else {
            continue;
        };
        let Some(buf) = op["buffer"].as_u64().map(|v| v as usize) else {
            continue;
        };
        let Some(dtype) = op["dtype"].as_str() else {
            continue;
        };
        let coeff = red_vector::reduction_coefficient(&op["index"], Some(reduction_slot));
        let per = buf_vec_widths.get(buf).copied().unwrap_or(1);
        if coeff == Some(1) && per > 1 && lanes.is_multiple_of(per) {
            let base_idx = semantic::index(scope, &op["index"], linear, &base_with_r)?;
            let is_bool = dtype == "bool";
            let vec_dtype = if is_bool { "uint8" } else { dtype };
            let mut lane_vals = Vec::with_capacity(lanes);
            for chunk in 0..(lanes / per) {
                let coord = if chunk == 0 {
                    base_idx
                } else {
                    let off = crate::ir::constant(scope, &json!(chunk * per), "int64")?;
                    scope.register_with_result(&IAddOp::new(scope.ctx_mut(), base_idx, off))
                };
                let ptr =
                    vector_pointer(scope, pointer(scope, arrays[buf], coord), vec_dtype, per)?;
                let load = LoadOp::new(scope.ctx_mut(), ptr);
                if op["streaming"] == true {
                    load.set_streaming(scope.ctx());
                } else if op["retained"] == true {
                    load.set_retained(scope.ctx());
                }
                let vec_val = scope.register_with_result(&load);
                for k in 0..per {
                    let mut v = scope.register_with_result(&CompositeExtractOp::new(
                        scope.ctx_mut(),
                        vec_val,
                        k,
                    ));
                    if is_bool {
                        let zero = crate::ir::constant(scope, &json!(0), "uint8")?;
                        v = scope.register_with_result(&INotEqualOp::new(scope.ctx_mut(), v, zero));
                    }
                    lane_vals.push(v);
                }
            }
            preloaded.insert(id, lane_vals);
        } else if coeff == Some(0) {
            let coord = semantic::index(scope, &op["index"], linear, &base_with_r)?;
            let ptr = pointer(scope, arrays[buf], coord);
            let load = LoadOp::new(scope.ctx_mut(), ptr);
            if op["streaming"] == true {
                load.set_streaming(scope.ctx());
            } else if op["retained"] == true {
                load.set_retained(scope.ctx());
            }
            let scalar_val = scope.register_with_result(&load);
            preloaded.insert(id, vec![scalar_val; lanes]);
        }
    }

    // Identify vectorizable top-level stores (`coeff == 1`, `per > 1`, unvalidated).
    let mut vec_stores: Vec<(usize, usize)> = Vec::new();
    let mut vec_store_map: HashMap<usize, usize> = HashMap::new();
    for (op_idx, op) in ops.iter().enumerate() {
        if op["op"].as_str() != Some("store") || op["validate"] == true {
            continue;
        }
        let Some(buf) = op["buffer"].as_u64().map(|v| v as usize) else {
            continue;
        };
        let per = buf_vec_widths.get(buf).copied().unwrap_or(1);
        if per > 1
            && lanes.is_multiple_of(per)
            && red_vector::reduction_coefficient(&op["index"], Some(reduction_slot)) == Some(1)
        {
            let pos = vec_stores.len();
            vec_stores.push((op_idx, per));
            vec_store_map.insert(op_idx, pos);
        }
    }
    let mut store_lanes: Vec<Vec<IrValue>> = vec![Vec::with_capacity(lanes); vec_stores.len()];
    let mut collected: Vec<Vec<IrValue>> = vec![Vec::with_capacity(lanes); requested.len()];

    // 2. Per-lane scalar compute replay.
    for (lane, lane_seed) in per_lane_seeds.iter().enumerate() {
        let mut values = lane_seed.clone();
        for (&id, vals) in &preloaded {
            values.insert(id.to_string(), vals[lane]);
        }
        let r_lane = if lane == 0 {
            r_base
        } else {
            let off = crate::ir::constant(scope, &json!(lane), "int64")?;
            scope.register_with_result(&IAddOp::new(scope.ctx_mut(), r_base, off))
        };
        let mut lane_scalars = Vec::with_capacity(reduction_slot + 1);
        lane_scalars.extend_from_slice(base_scalars);
        lane_scalars.push(r_lane);

        for (op_idx, op) in ops.iter().enumerate() {
            if op["op"].as_str() == Some("load")
                && let Some(id) = op["id"].as_str()
                && preloaded.contains_key(id)
            {
                continue;
            }
            if let Some(&spos) = vec_store_map.get(&op_idx) {
                let val_id = op["args"][0].as_str().ok_or("vector store operand")?;
                let v = *values
                    .get(val_id)
                    .ok_or_else(|| Error::from(format!("missing store operand {val_id:?}")))?;
                store_lanes[spos].push(v);
                continue;
            }
            semantic::emit(
                scope,
                std::slice::from_ref(op),
                arrays,
                linear,
                &lane_scalars,
                &mut values,
            )?;
        }

        for (r_idx, id) in requested.iter().enumerate() {
            let v = *values
                .get(id)
                .ok_or_else(|| Error::from(format!("vector replay did not produce {id:?}")))?;
            collected[r_idx].push(v);
        }
    }

    // 3. Emit aligned vectorized stores.
    for (spos, &(op_idx, per)) in vec_stores.iter().enumerate() {
        let op = &ops[op_idx];
        let buf = op["buffer"].as_u64().ok_or("store buffer")? as usize;
        let dtype = op["dtype"].as_str().ok_or("store dtype")?;
        let base_idx = semantic::index(scope, &op["index"], linear, &base_with_r)?;
        let is_bool = dtype == "bool";
        let vec_dtype = if is_bool { "uint8" } else { dtype };
        let u8_ty = is_bool.then(|| crate::ir::elem("uint8").unwrap().to_type(scope.ctx()));
        for chunk in 0..(lanes / per) {
            let coord = if chunk == 0 {
                base_idx
            } else {
                let off = crate::ir::constant(scope, &json!(chunk * per), "int64")?;
                scope.register_with_result(&IAddOp::new(scope.ctx_mut(), base_idx, off))
            };
            let ptr = vector_pointer(scope, pointer(scope, arrays[buf], coord), vec_dtype, per)?;
            let chunk_vals: Vec<IrValue> = if let Some(u8_ty) = u8_ty {
                store_lanes[spos][chunk * per..(chunk + 1) * per]
                    .iter()
                    .map(|&v| scope.register_with_result(&CastOp::new(scope.ctx_mut(), u8_ty, v)))
                    .collect()
            } else {
                store_lanes[spos][chunk * per..(chunk + 1) * per].to_vec()
            };
            let vec_val = scope.register_with_result(&CompositeConstructOp::new(
                scope.ctx_mut(),
                vector_type(scope, vec_dtype, per)?,
                chunk_vals,
            ));
            scope.register(&StoreOp::new(scope.ctx_mut(), ptr, vec_val));
        }
    }

    Ok(collected)
}
