//! Vector loads for reduction plans, and the unit-stride proof they rely on.
use crate::ir::{constant, pointer, vector_pointer};
use crate::semantic;
use cubecl_core::ir::{
    Scope,
    dialect::{general::CastOp, math::IAddOp, memory::LoadOp, vector::CompositeExtractOp},
    pliron::value::Value as IrValue,
    types::scalar::IndexType,
};
use serde_json::{Value, json};
use std::collections::HashMap;
type Error = Box<dyn std::error::Error>;

// Vector memory + scalar semantic replay preserves every low-precision barrier.
// The physical adapter supplies a reduction coordinate; no IR handle is encoded
// in the semantic description. Uniform loads stay scalar broadcasts.
pub(crate) fn reduction_vector_values(
    s: &Scope,
    ops: &[Value],
    arrays: &[IrValue],
    outer: IrValue,
    args: &[IrValue],
    ready: &HashMap<String, IrValue>,
    request: (&[&str], usize),
) -> Result<Vec<Vec<IrValue>>, Error> {
    let (result, width) = request;
    let slot = args.len() - 1;
    let mut loaded = HashMap::new();
    for op in ops.iter().filter(|v| v["op"] == "load") {
        let coordinate = semantic::index(s, &op["index"], outer, args)?;
        let ptr = pointer(
            s,
            arrays[op["buffer"].as_u64().unwrap() as usize],
            coordinate,
        );
        let vector = reduction_coefficient(&op["index"], Some(slot))
            .ok_or("vector reduction-axis coefficient")?
            == 1;
        if op["validate"] == true {
            validate_line(s, op, coordinate, if vector { width } else { 1 })?;
        }
        let ptr = if vector {
            vector_pointer(s, ptr, op["dtype"].as_str().unwrap(), width)?
        } else {
            ptr
        };
        let load = LoadOp::new(s.ctx_mut(), ptr);
        if op["streaming"] == true {
            load.set_streaming(s.ctx());
        } else if op["retained"] == true {
            load.set_retained(s.ctx());
        }
        loaded.insert(
            op["id"].as_str().unwrap(),
            (s.register_with_result(&load), vector),
        );
    }
    let mut results = Vec::new();
    for lane in 0..width {
        let mut values = ready.clone();
        let offset = constant(s, &json!(lane), "int64")?;
        let coordinate = s.register_with_result(&IAddOp::new(s.ctx_mut(), args[slot], offset));
        let mut args = args.to_vec();
        args[slot] = coordinate;
        for op in ops {
            if op["op"] == "load" {
                let (value, vector) = loaded[op["id"].as_str().unwrap()];
                let value = if vector {
                    s.register_with_result(&CompositeExtractOp::new(s.ctx_mut(), value, lane))
                } else {
                    value
                };
                values.insert(op["id"].as_str().unwrap().into(), value);
            } else {
                semantic::emit(
                    s,
                    std::slice::from_ref(op),
                    arrays,
                    outer,
                    &args,
                    &mut values,
                )?;
            }
        }
        results.push(result.iter().map(|id| values[*id]).collect());
    }
    Ok(results)
}

/// `validate_reads`: a line of `width` elements at `coordinate` lies in `op`'s
/// buffer when its last element does.
pub(crate) fn validate_line(
    s: &Scope,
    op: &Value,
    coordinate: IrValue,
    width: usize,
) -> Result<(), Error> {
    let last = constant(s, &json!(width - 1), "int64")?;
    let last = s.register_with_result(&IAddOp::new(s.ctx_mut(), coordinate, last));
    let index = IndexType::get(s.ctx()).to_handle();
    let last = s.register_with_result(&CastOp::new(s.ctx_mut(), index, last));
    semantic::validate_access(s, op, last);
    Ok(())
}

pub(crate) fn reduction_coefficient(v: &Value, bound_slot: Option<usize>) -> Option<i64> {
    match v["op"].as_str()? {
        "reduction" => Some(1),
        "scalar" if bound_slot.is_some_and(|slot| v["slot"] == slot) => Some(1),
        "linear" | "scalar" | "constant" => Some(0),
        "add" => v["args"].as_array()?.iter().try_fold(0i64, |n, x| {
            n.checked_add(reduction_coefficient(x, bound_slot)?)
        }),
        "mul" => {
            let args = v["args"].as_array()?;
            let mut coefficient = 0i64;
            for (i, x) in args.iter().enumerate() {
                let c = reduction_coefficient(x, bound_slot)?;
                if c != 0 {
                    if coefficient != 0 {
                        return None;
                    }
                    coefficient = args.iter().enumerate().filter(|(j, _)| *j != i).try_fold(
                        c,
                        |n, (_, a)| {
                            if a["op"] != "constant" {
                                return None;
                            }
                            n.checked_mul(a["value"].as_i64()?)
                        },
                    )?;
                }
            }
            Some(coefficient)
        }
        _ => None,
    }
}

fn is_r_node(node: &Value, bound_slot: Option<usize>) -> bool {
    match node["op"].as_str() {
        Some("reduction") => true,
        Some("scalar") => bound_slot.is_some_and(|slot| node["slot"].as_u64() == Some(slot as u64)),
        _ => false,
    }
}

fn uses_r(node: &Value, bound_slot: Option<usize>) -> bool {
    match node["op"].as_str() {
        Some("reduction") => true,
        Some("scalar") => bound_slot.is_some_and(|slot| node["slot"].as_u64() == Some(slot as u64)),
        Some("constant" | "linear" | "bool_constant") => false,
        Some(_) => node["args"]
            .as_array()
            .is_none_or(|args| args.iter().any(|a| uses_r(a, bound_slot))),
        None => true,
    }
}

fn pow2_cap(max_width: usize) -> usize {
    if max_width <= 1 {
        1
    } else {
        1usize << max_width.ilog2()
    }
}

fn pow2_dividing(v: usize, cap: usize) -> usize {
    if cap <= 1 {
        return 1;
    }
    if v == 0 {
        return cap;
    }
    v.isolate_lowest_one().min(cap).max(1)
}

/// Evaluates an `r`-independent, `linear`-independent index subexpression using
/// concrete host `runtime_scalars`. Returns `None` if the subexpression depends
/// on `linear` or `r`, overflows `i64`, or uses an unsupported op / non-positive divisor.
fn eval_r_independent_const(
    node: &Value,
    bound_slot: Option<usize>,
    runtime_scalars: &[i64],
) -> Option<i64> {
    if is_r_node(node, bound_slot) {
        return None;
    }
    match node["op"].as_str()? {
        "constant" => node["value"].as_i64(),
        "scalar" => {
            let slot = node["slot"].as_u64()? as usize;
            runtime_scalars.get(slot).copied()
        }
        "add" => node["args"].as_array()?.iter().try_fold(0i64, |acc, a| {
            acc.checked_add(eval_r_independent_const(a, bound_slot, runtime_scalars)?)
        }),
        "mul" => node["args"].as_array()?.iter().try_fold(1i64, |acc, a| {
            acc.checked_mul(eval_r_independent_const(a, bound_slot, runtime_scalars)?)
        }),
        "floor_div" => {
            let args = node["args"].as_array()?;
            if args.len() != 2 {
                return None;
            }
            let lhs = eval_r_independent_const(&args[0], bound_slot, runtime_scalars)?;
            let rhs = eval_r_independent_const(&args[1], bound_slot, runtime_scalars)?;
            if rhs <= 0 {
                return None;
            }
            lhs.checked_div_euclid(rhs)
        }
        "mod" => {
            let args = node["args"].as_array()?;
            if args.len() != 2 {
                return None;
            }
            let lhs = eval_r_independent_const(&args[0], bound_slot, runtime_scalars)?;
            let rhs = eval_r_independent_const(&args[1], bound_slot, runtime_scalars)?;
            if rhs <= 0 {
                return None;
            }
            lhs.checked_rem_euclid(rhs)
        }
        "abs" => {
            let args = node["args"].as_array()?;
            if args.len() != 1 {
                return None;
            }
            eval_r_independent_const(&args[0], bound_slot, runtime_scalars)?.checked_abs()
        }
        "max" | "min" => {
            let args = node["args"].as_array()?;
            if args.len() < 2 {
                return None;
            }
            let mut acc = eval_r_independent_const(&args[0], bound_slot, runtime_scalars)?;
            let is_max = node["op"].as_str() == Some("max");
            for a in &args[1..] {
                let v = eval_r_independent_const(a, bound_slot, runtime_scalars)?;
                acc = if is_max { acc.max(v) } else { acc.min(v) };
            }
            Some(acc)
        }
        _ => None,
    }
}

/// Largest power of two `<= cap` guaranteed to divide an `r`-independent
/// expression for every `linear >= 0`.
fn div_pow2_r_independent(
    node: &Value,
    bound_slot: Option<usize>,
    runtime_scalars: &[i64],
    cap: usize,
) -> usize {
    if cap <= 1 {
        return 1;
    }
    if let Some(v) = eval_r_independent_const(node, bound_slot, runtime_scalars) {
        return pow2_dividing(v.unsigned_abs() as usize, cap);
    }
    match node["op"].as_str() {
        Some("linear") => 1,
        Some("add") => node["args"].as_array().map_or(1, |args| {
            args.iter().fold(cap, |acc, a| {
                acc.min(div_pow2_r_independent(a, bound_slot, runtime_scalars, cap))
            })
        }),
        Some("mul") => node["args"].as_array().map_or(1, |args| {
            args.iter().fold(1usize, |acc, a| {
                acc.saturating_mul(div_pow2_r_independent(a, bound_slot, runtime_scalars, cap))
                    .min(cap)
            })
        }),
        Some("abs") => node["args"]
            .as_array()
            .and_then(|a| (a.len() == 1).then_some(&a[0]))
            .map_or(1, |a| {
                div_pow2_r_independent(a, bound_slot, runtime_scalars, cap)
            }),
        Some("max" | "min") => node["args"].as_array().map_or(1, |args| {
            if args.len() < 2 {
                return 1;
            }
            args.iter().fold(cap, |acc, a| {
                acc.min(div_pow2_r_independent(a, bound_slot, runtime_scalars, cap))
            })
        }),
        Some("where") => node["args"]
            .as_array()
            .and_then(|a| (a.len() == 3).then_some((&a[1], &a[2])))
            .map_or(1, |(t, e)| {
                div_pow2_r_independent(t, bound_slot, runtime_scalars, cap)
                    .min(div_pow2_r_independent(e, bound_slot, runtime_scalars, cap))
            }),
        _ => 1,
    }
}

/// Proves whether `node` is block-constant across `[r_base, r_base + W)` for
/// every `W | constancy_pow2` (assuming `r_base >= 0` and `W | r_base`), and
/// returns `(constancy_pow2, value_div_pow2)`.
fn block_const_constancy_and_div(
    node: &Value,
    bound_slot: Option<usize>,
    runtime_scalars: &[i64],
    cap: usize,
) -> Option<(usize, usize)> {
    if !uses_r(node, bound_slot) {
        return Some((
            cap,
            div_pow2_r_independent(node, bound_slot, runtime_scalars, cap),
        ));
    }
    match node["op"].as_str()? {
        "floor_div" => {
            let args = node["args"].as_array()?;
            if args.len() != 2 {
                return None;
            }
            let m = eval_r_independent_const(&args[1], bound_slot, runtime_scalars)?;
            if m <= 0 {
                return None;
            }
            if is_r_node(&args[0], bound_slot) {
                Some((pow2_dividing(m as usize, cap), 1))
            } else {
                let (c_lhs, _) =
                    block_const_constancy_and_div(&args[0], bound_slot, runtime_scalars, cap)?;
                Some((c_lhs, 1))
            }
        }
        "mod" => {
            let args = node["args"].as_array()?;
            if args.len() != 2 {
                return None;
            }
            let m = eval_r_independent_const(&args[1], bound_slot, runtime_scalars)?;
            if m <= 0 || is_r_node(&args[0], bound_slot) {
                return None;
            }
            let (c_lhs, _) =
                block_const_constancy_and_div(&args[0], bound_slot, runtime_scalars, cap)?;
            Some((c_lhs, 1))
        }
        "mul" => {
            let args = node["args"].as_array()?;
            if args.is_empty() {
                return None;
            }
            let mut constancy = cap;
            let mut div = 1usize;
            for a in args {
                let (c, d) = block_const_constancy_and_div(a, bound_slot, runtime_scalars, cap)?;
                constancy = constancy.min(c);
                div = div.saturating_mul(d).min(cap);
            }
            Some((constancy, div))
        }
        "add" => {
            let args = node["args"].as_array()?;
            if args.is_empty() {
                return None;
            }
            let mut constancy = cap;
            let mut div = cap;
            for a in args {
                let (c, d) = block_const_constancy_and_div(a, bound_slot, runtime_scalars, cap)?;
                constancy = constancy.min(c);
                div = div.min(d);
            }
            Some((constancy, div))
        }
        _ => None,
    }
}

/// Matches a unit-stride inner reduction term (`r`, `mod(r, D)` with `D >= 2`,
/// or `1 * <inner>`) and returns the largest power of two `<= cap` dividing `D`
/// (`cap` for bare `r`) so `term(r_base + k) == term(r_base) + k` and
/// `term(r_base) % W == 0` for all `W | result` and `W | r_base`.
fn match_unit_inner_r_term(
    node: &Value,
    bound_slot: Option<usize>,
    runtime_scalars: &[i64],
    cap: usize,
) -> Option<usize> {
    if is_r_node(node, bound_slot) {
        return Some(cap);
    }
    match node["op"].as_str()? {
        "mod" => {
            let args = node["args"].as_array()?;
            if args.len() != 2 || !is_r_node(&args[0], bound_slot) {
                return None;
            }
            let d = eval_r_independent_const(&args[1], bound_slot, runtime_scalars)?;
            if d <= 1 {
                return None;
            }
            Some(pow2_dividing(d as usize, cap))
        }
        "mul" => {
            let args = node["args"].as_array()?;
            let mut inner_pow2 = None;
            for a in args {
                if uses_r(a, bound_slot) {
                    if inner_pow2.is_some() {
                        return None;
                    }
                    inner_pow2 = Some(match_unit_inner_r_term(
                        a,
                        bound_slot,
                        runtime_scalars,
                        cap,
                    )?);
                } else if eval_r_independent_const(a, bound_slot, runtime_scalars)? != 1 {
                    return None;
                }
            }
            inner_pow2
        }
        _ => None,
    }
}

fn flatten_add_terms<'a>(node: &'a Value, out: &mut Vec<&'a Value>) {
    if node["op"].as_str() == Some("add")
        && let Some(args) = node["args"].as_array()
    {
        for a in args {
            flatten_add_terms(a, out);
        }
    } else {
        out.push(node);
    }
}

/// Host-side proof of the largest power-of-two vector width `W` dividing
/// `max_width` such that for every `linear >= 0` and every `r_base >= 0`
/// divisible by `W`:
///
/// 1. `index(linear, runtime_scalars, r_base + k) == index(linear, runtime_scalars, r_base) + k`
///    for all `0 <= k < W` (no inner-segment boundary crossed within a vector access), and
/// 2. `index(linear, runtime_scalars, r_base) % W == 0` (element alignment from buffer base).
///
/// Returns `Some(W)` (`1 <= W <= max_width`) when `index` is provably unit-stride
/// along `r` within each `W`-aligned block, or `None` when not provably unit-stride.
pub fn segmented_unit_stride_alignment(
    index: &Value,
    bound_slot: Option<usize>,
    runtime_scalars: &[i64],
    max_width: usize,
) -> Option<usize> {
    if max_width == 0 {
        return None;
    }
    let cap = pow2_cap(max_width);
    let mut terms = Vec::new();
    flatten_add_terms(index, &mut terms);
    if terms.is_empty() {
        return None;
    }

    let mut unit_r_count = 0usize;
    let mut allowed = cap;
    for term in terms {
        if !uses_r(term, bound_slot) {
            let d = div_pow2_r_independent(term, bound_slot, runtime_scalars, cap);
            allowed = allowed.min(d);
        } else if let Some(c_inner) =
            match_unit_inner_r_term(term, bound_slot, runtime_scalars, cap)
        {
            unit_r_count += 1;
            if unit_r_count > 1 {
                return None;
            }
            allowed = allowed.min(c_inner);
        } else if let Some((c_block, d_block)) =
            block_const_constancy_and_div(term, bound_slot, runtime_scalars, cap)
        {
            allowed = allowed.min(c_block).min(d_block);
        } else {
            return None;
        }
    }
    if unit_r_count != 1 {
        return None;
    }
    Some(allowed.max(1))
}

#[cfg(test)]
mod tests {
    use super::segmented_unit_stride_alignment;
    use serde_json::json;

    #[test]
    fn segmented_alignment_flat_and_sdxl_multi_segment() {
        // Flat contiguous: 4096 * linear + r (r at slot 0).
        let flat = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "constant", "value": 4096}, {"op": "linear"}]},
                {"op": "scalar", "slot": 0}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&flat, Some(0), &[], 4),
            Some(4)
        );
        assert_eq!(
            segmented_unit_stride_alignment(&flat, Some(0), &[], 8),
            Some(8)
        );

        // SDXL Downsample2D bias grad: 4096 * linear + 1310720 * floor_div(r, 4096) + mod(r, 4096).
        let sdxl = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "constant", "value": 4096}, {"op": "linear"}]},
                {"op": "mul", "args": [
                    {"op": "constant", "value": 1310720},
                    {"op": "floor_div", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 4096}]}
                ]},
                {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 4096}]}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&sdxl, Some(0), &[], 4),
            Some(4)
        );
        assert_eq!(
            segmented_unit_stride_alignment(&sdxl, Some(0), &[], 8),
            Some(8)
        );

        // 3-segment reduction: 4096*linear + 131072*floor_div(r, 64) + 16*mod(floor_div(r, 8), 8) + mod(r, 8).
        let three_seg = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "constant", "value": 4096}, {"op": "linear"}]},
                {"op": "mul", "args": [
                    {"op": "constant", "value": 131072},
                    {"op": "floor_div", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 64}]}
                ]},
                {"op": "mul", "args": [
                    {"op": "constant", "value": 16},
                    {"op": "mod", "args": [
                        {"op": "floor_div", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 8}]},
                        {"op": "constant", "value": 8}
                    ]}
                ]},
                {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 8}]}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&three_seg, Some(0), &[], 8),
            Some(8)
        );
    }

    #[test]
    fn segmented_alignment_negative_boundary_and_stride_controls() {
        // [2, 6] / [100, 1] -> total extent 12 divisible by 4, but inner segment 6 caps W at 2!
        let seg_2_6 = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "constant", "value": 12}, {"op": "linear"}]},
                {"op": "mul", "args": [
                    {"op": "constant", "value": 100},
                    {"op": "floor_div", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 6}]}
                ]},
                {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 6}]}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&seg_2_6, Some(0), &[], 4),
            Some(2)
        );

        // [2, 4] / [6, 1] -> inner segment 4 divisible by 4, but segment stride 6 caps W at 2!
        let seg_2_4_s6 = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "constant", "value": 12}, {"op": "linear"}]},
                {"op": "mul", "args": [
                    {"op": "constant", "value": 6},
                    {"op": "floor_div", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 4}]}
                ]},
                {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 4}]}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&seg_2_4_s6, Some(0), &[], 4),
            Some(2)
        );

        // Odd inner segment [3, 5] -> capped at 1 (scalar).
        let seg_3_5 = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "constant", "value": 16}, {"op": "linear"}]},
                {"op": "mul", "args": [
                    {"op": "constant", "value": 64},
                    {"op": "floor_div", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 5}]}
                ]},
                {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 5}]}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&seg_3_5, Some(0), &[], 4),
            Some(1)
        );

        // Non-unit innermost stride (2 * mod(r, 4)) -> refused (None).
        let non_unit = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "constant", "value": 16}, {"op": "linear"}]},
                {"op": "mul", "args": [
                    {"op": "constant", "value": 2},
                    {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 4}]}
                ]}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&non_unit, Some(0), &[], 4),
            None
        );

        // Constant offset +1 breaks element alignment -> capped at 1.
        let unaligned_off = json!({
            "op": "add",
            "args": [
                {"op": "constant", "value": 1},
                {"op": "mul", "args": [{"op": "constant", "value": 16}, {"op": "linear"}]},
                {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 4}]}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&unaligned_off, Some(0), &[], 4),
            Some(1)
        );

        // Non-linear / duplicated r expressions -> refused (None).
        let abs_r = json!({"op": "abs", "args": [{"op": "scalar", "slot": 0}]});
        assert_eq!(
            segmented_unit_stride_alignment(&abs_r, Some(0), &[], 4),
            None
        );
        let double_r = json!({
            "op": "add",
            "args": [
                {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 4}]},
                {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 4}]}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&double_r, Some(0), &[], 4),
            None
        );
        let r_invariant =
            json!({"op": "mul", "args": [{"op": "constant", "value": 16}, {"op": "linear"}]});
        assert_eq!(
            segmented_unit_stride_alignment(&r_invariant, Some(0), &[], 4),
            None
        );

        // Negative dividend in Euclidean `mod(-4, 6) == 2` (NOT truncating `-4`!):
        // must cap alignment at 2, never 4!
        let neg_mod_offset = json!({
            "op": "add",
            "args": [
                {"op": "mod", "args": [{"op": "constant", "value": -4}, {"op": "constant", "value": 6}]},
                {"op": "mul", "args": [{"op": "constant", "value": 16}, {"op": "linear"}]},
                {"op": "mod", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 4}]}
            ]
        });
        assert_eq!(
            segmented_unit_stride_alignment(&neg_mod_offset, Some(0), &[], 4),
            Some(2)
        );
    }

    #[test]
    fn segmented_alignment_dynamic_equal_extent_transition() {
        // Dynamic 2-segment index with runtime scalars [s0 = C, s1 = H, s2 = W], r at slot 3:
        // (H*W)*linear + (C*H*W)*floor_div(r, H*W) + mod(r, H*W).
        let hw = json!({"op": "mul", "args": [{"op": "scalar", "slot": 1}, {"op": "scalar", "slot": 2}]});
        let chw = json!({"op": "mul", "args": [{"op": "scalar", "slot": 0}, hw.clone()]});
        let dyn_idx = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [hw.clone(), {"op": "linear"}]},
                {"op": "mul", "args": [
                    chw,
                    {"op": "floor_div", "args": [{"op": "scalar", "slot": 3}, hw.clone()]}
                ]},
                {"op": "mod", "args": [{"op": "scalar", "slot": 3}, hw]}
            ]
        });
        // N=3, inner H*W = 1*4 = 4 -> total extent 12, width 4.
        assert_eq!(
            segmented_unit_stride_alignment(&dyn_idx, Some(3), &[16, 1, 4], 4),
            Some(4)
        );
        // N=2, inner H*W = 2*3 = 6 -> SAME total extent 12, but inner segment 6 caps width at 2!
        assert_eq!(
            segmented_unit_stride_alignment(&dyn_idx, Some(3), &[16, 2, 3], 4),
            Some(2)
        );
    }
}
