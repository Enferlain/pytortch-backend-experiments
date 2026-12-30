//! Descriptor validation: buffer contracts, index expressions, and typed op rules.

use super::{Error, MAX_BUFFERS, MAX_RANK};
use crate::ir::{elem, fp8_format, integer, validate_constant};
use cubecl_core::ir::{Scope, pliron::value::Value as IrValue, types::Fp8Format};
use serde_json::Value;
use std::collections::HashMap;

/// The buffer contract: `read` buffers, then `read_write` buffers, then `write`
/// buffers, with at least one writable (`read_write` or `write`) buffer and at
/// most `MAX_BUFFERS` total. Every `read_write` buffer must be loaded before it
/// is stored, use identical direct non-indirect index expressions on every load
/// and store, never use `atomic_add`, and (in reductions) never be an `outer`
/// store whose buffer is also read by a `reduction`-scope store closure.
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
    let mut phase = 0u8; // 0 = read, 1 = read_write, 2 = write
    let mut has_writable = false;
    for (i, b) in buffers.iter().enumerate() {
        let access = b["access"].as_str().unwrap_or("missing");
        let next_phase = match access {
            "read" => 0,
            "read_write" => {
                has_writable = true;
                1
            }
            "write" => {
                has_writable = true;
                2
            }
            other => {
                return Err(format!(
                    "buffer {i} has unsupported access {other}: expected read, read_write, or write"
                )
                .into());
            }
        };
        if next_phase < phase {
            let expected = match phase {
                1 => "read_write or write",
                2 => "write",
                _ => "read",
            };
            return Err(format!(
                "buffer {i} has access {access}, expected {expected}: inputs precede outputs"
            )
            .into());
        }
        phase = next_phase;
        if let Some(pw) = b.get("partial_write") {
            let Some(flag) = pw.as_bool() else {
                return Err(format!("buffer {i} partial_write must be a boolean").into());
            };
            if flag && access != "write" {
                return Err(
                    format!("buffer {i} partial_write is only valid on write buffers").into(),
                );
            }
        }
    }
    if !has_writable {
        return Err("descriptor declares no output buffer".into());
    }

    fn index_has_indirect_value(v: &Value) -> bool {
        if v["op"] == "value" {
            return true;
        }
        v["args"]
            .as_array()
            .is_some_and(|args| args.iter().any(index_has_indirect_value))
    }

    #[allow(clippy::too_many_arguments)]
    fn walk<'a>(
        ops: &'a [Value],
        buffers: &[Value],
        reduction: bool,
        load_count: &mut [usize],
        write_count: &mut [usize],
        stored_rw: &mut std::collections::HashSet<usize>,
        rw_index: &mut [Option<&'a Value>],
        pw_index: &mut [Option<&'a Value>],
    ) -> Result<(), Error> {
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
                let access = b["access"].as_str().unwrap_or("");
                match name {
                    "load" => {
                        if access == "write" {
                            return Err(format!("load from output buffer {i}").into());
                        }
                        if b.get("partial_write").and_then(Value::as_bool) == Some(true) {
                            let idx = op.get("index").ok_or_else(|| {
                                format!("partial_write buffer {i} store missing index")
                            })?;
                            if index_has_indirect_value(idx) {
                                return Err(format!(
                                    "indirect index on partial_write buffer {i} unsupported"
                                )
                                .into());
                            }
                            match pw_index[i] {
                                None => pw_index[i] = Some(idx),
                                Some(prev) if prev != idx => {
                                    return Err(format!(
                                        "multiple distinct store index expressions on partial_write buffer {i} unsupported"
                                    )
                                    .into());
                                }
                                Some(_) => {}
                            }
                        }
                        if access == "read_write" {
                            if stored_rw.contains(&i) {
                                return Err(format!(
                                    "load after store on read_write buffer {i} unsupported"
                                )
                                .into());
                            }
                            let idx = op.get("index").ok_or_else(|| {
                                format!("read_write buffer {i} load missing index")
                            })?;
                            if index_has_indirect_value(idx) {
                                return Err(format!(
                                    "indirect index on read_write buffer {i} unsupported"
                                )
                                .into());
                            }
                            match rw_index[i] {
                                None => rw_index[i] = Some(idx),
                                Some(prev) if prev != idx => {
                                    return Err(format!(
                                        "mismatched load/store index expressions on read_write buffer {i}"
                                    )
                                    .into());
                                }
                                Some(_) => {}
                            }
                        }
                        load_count[i] += 1;
                    }
                    "store" => {
                        if access == "read" {
                            return Err(format!("store into input buffer {i}").into());
                        }
                        if reduction && op.get("index").is_some_and(index_has_indirect_value) {
                            return Err(format!(
                                "indirect store index on buffer {i} in reduction kernel unsupported"
                            )
                            .into());
                        }
                        if b.get("partial_write").and_then(Value::as_bool) == Some(true) {
                            let idx = op.get("index").ok_or_else(|| {
                                format!("partial_write buffer {i} store missing index")
                            })?;
                            if index_has_indirect_value(idx) {
                                return Err(format!(
                                    "indirect index on partial_write buffer {i} unsupported"
                                )
                                .into());
                            }
                            match pw_index[i] {
                                None => pw_index[i] = Some(idx),
                                Some(prev) if prev != idx => {
                                    return Err(format!(
                                        "multiple distinct store index expressions on partial_write buffer {i} unsupported"
                                    )
                                    .into());
                                }
                                Some(_) => {}
                            }
                        }
                        if access == "read_write" {
                            let idx = op.get("index").ok_or_else(|| {
                                format!("read_write buffer {i} store missing index")
                            })?;
                            if index_has_indirect_value(idx) {
                                return Err(format!(
                                    "indirect index on read_write buffer {i} unsupported"
                                )
                                .into());
                            }
                            match rw_index[i] {
                                None => rw_index[i] = Some(idx),
                                Some(prev) if prev != idx => {
                                    return Err(format!(
                                        "mismatched load/store index expressions on read_write buffer {i}"
                                    )
                                    .into());
                                }
                                Some(_) => {}
                            }
                            stored_rw.insert(i);
                        }
                        write_count[i] += 1;
                    }
                    "atomic_add" => {
                        if access == "read" {
                            return Err(format!("atomic_add into input buffer {i}").into());
                        }
                        if b.get("partial_write").and_then(Value::as_bool) == Some(true) {
                            let idx = op.get("index").ok_or_else(|| {
                                format!("partial_write buffer {i} store missing index")
                            })?;
                            if index_has_indirect_value(idx) {
                                return Err(format!(
                                    "indirect index on partial_write buffer {i} unsupported"
                                )
                                .into());
                            }
                            match pw_index[i] {
                                None => pw_index[i] = Some(idx),
                                Some(prev) if prev != idx => {
                                    return Err(format!(
                                        "multiple distinct store index expressions on partial_write buffer {i} unsupported"
                                    )
                                    .into());
                                }
                                Some(_) => {}
                            }
                        }
                        if access == "read_write" {
                            return Err(format!(
                                "atomic_add into read_write buffer {i} unsupported"
                            )
                            .into());
                        }
                        write_count[i] += 1;
                    }
                    _ => unreachable!(),
                }
            } else if name == "bucketize" {
                for field in ["boundaries_buffer", "sorter_buffer"] {
                    let Some(val) = op.get(field) else {
                        continue;
                    };
                    if val.is_null() {
                        continue;
                    }
                    let i = val
                        .as_u64()
                        .ok_or_else(|| format!("bucketize {field} missing"))?
                        as usize;
                    let b = buffers.get(i).ok_or_else(|| {
                        format!(
                            "bucketize {field} {i} outside the {} declared",
                            buffers.len()
                        )
                    })?;
                    if b["access"].as_str() != Some("read") {
                        return Err(format!("bucketize {field} {i} must be read-only").into());
                    }
                    load_count[i] += 1;
                }
            }
            if let Some(body) = op["body"].as_array() {
                walk(
                    body,
                    buffers,
                    reduction,
                    load_count,
                    write_count,
                    stored_rw,
                    rw_index,
                    pw_index,
                )?;
            }
        }
        Ok(())
    }

    let mut load_count = vec![0usize; buffers.len()];
    let mut write_count = vec![0usize; buffers.len()];
    let mut stored_rw = std::collections::HashSet::new();
    let mut rw_index = vec![None; buffers.len()];
    let mut pw_index = vec![None; buffers.len()];
    walk(
        ops,
        buffers,
        reduction,
        &mut load_count,
        &mut write_count,
        &mut stored_rw,
        &mut rw_index,
        &mut pw_index,
    )?;

    for (i, b) in buffers.iter().enumerate() {
        let access = b["access"].as_str().unwrap_or("");
        if access == "read_write" && load_count[i] == 0 {
            return Err(format!("read_write buffer {i} is never read").into());
        }
        if matches!(access, "read_write" | "write") {
            match write_count[i] {
                0 => return Err(format!("output buffer {i} is never written").into()),
                n if n > 1 && reduction => {
                    return Err(format!("output buffer {i} is written by {n} stores").into());
                }
                _ => {}
            }
        }
    }

    // Schema-3 cross-phase isolation: `outer` stores run on unit 0 before
    // `reduction`-scope (per-element) stores replay across all threads without
    // an intervening barrier. Reject any reduction where an `outer`-scope
    // `read_write` buffer is also read by a `reduction`-scope store closure.
    if reduction {
        let outer_rw: std::collections::HashSet<usize> = ops
            .iter()
            .filter(|op| op["op"] == "store" && op["iteration_scope"] == "outer")
            .filter_map(|op| op["buffer"].as_u64().map(|b| b as usize))
            .filter(|&b| buffers.get(b).is_some_and(|v| v["access"] == "read_write"))
            .collect();
        if !outer_rw.is_empty() {
            let reductions: std::collections::HashSet<String> = ops
                .iter()
                .filter(|op| matches!(op["op"].as_str(), Some("reduction" | "reduction_component")))
                .filter_map(|op| op["id"].as_str().map(String::from))
                .collect();
            let mut per_elem_deps = std::collections::HashSet::new();
            for op in ops
                .iter()
                .filter(|op| op["op"] == "store" && op["iteration_scope"] != "outer")
            {
                if let Some(args) = op["args"].as_array() {
                    for a in args {
                        if let Some(id) = a.as_str() {
                            crate::reduction::analysis::dependencies(
                                id,
                                ops,
                                &reductions,
                                &mut per_elem_deps,
                            );
                        }
                    }
                }
                for id in crate::reduction::analysis::index_value_ids(&op["index"]) {
                    crate::reduction::analysis::dependencies(
                        id,
                        ops,
                        &reductions,
                        &mut per_elem_deps,
                    );
                }
            }
            fn check_cross_phase(
                ops: &[Value],
                outer_rw: &std::collections::HashSet<usize>,
                deps: &std::collections::HashSet<String>,
                in_dep_body: bool,
            ) -> Result<(), Error> {
                for op in ops {
                    let active =
                        in_dep_body || op["id"].as_str().is_some_and(|id| deps.contains(id));
                    if active
                        && op["op"] == "load"
                        && let Some(b) = op["buffer"].as_u64().map(|x| x as usize)
                        && outer_rw.contains(&b)
                    {
                        return Err(format!(
                            "outer read_write buffer {b} cannot be read by reduction-scope store"
                        )
                        .into());
                    }
                    if let Some(body) = op["body"].as_array() {
                        check_cross_phase(body, outer_rw, deps, active)?;
                    }
                }
                Ok(())
            }
            check_cross_phase(ops, &outer_rw, &per_elem_deps, false)?;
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
        Some("max") => v["args"]
            .as_array()
            .is_some_and(|a| a.len() >= 2 && a.iter().any(|x| positive_index(x, scalars))),
        Some("min") => v["args"]
            .as_array()
            .is_some_and(|a| a.len() >= 2 && a.iter().all(|x| positive_index(x, scalars))),
        Some("where") => v["args"].as_array().is_some_and(|a| {
            a.len() == 3 && positive_index(&a[1], scalars) && positive_index(&a[2], scalars)
        }),
        _ => false,
    }
}
pub(crate) fn check_predicate(v: &Value, scalars: &[Value], linear: bool) -> Result<(), Error> {
    match v["op"].as_str().ok_or("predicate op missing")? {
        "bool_constant" => {
            v["value"]
                .as_bool()
                .ok_or("predicate bool_constant missing")?;
        }
        "lt" | "le" | "gt" | "ge" | "eq" | "ne" => {
            let a = v["args"].as_array().ok_or("predicate args")?;
            if a.len() != 2 {
                return Err("predicate arity".into());
            }
            check_index(&a[0], scalars, linear)?;
            check_index(&a[1], scalars, linear)?;
        }
        "not" => {
            let a = v["args"].as_array().ok_or("predicate args")?;
            if a.len() != 1 {
                return Err("predicate arity".into());
            }
            check_predicate(&a[0], scalars, linear)?;
        }
        "and" | "or" => {
            let a = v["args"].as_array().ok_or("predicate args")?;
            if a.len() < 2 {
                return Err("predicate arity".into());
            }
            for x in a {
                check_predicate(x, scalars, linear)?;
            }
        }
        _ => return Err("unsupported index predicate".into()),
    }
    Ok(())
}
/// Statically evaluates pure-constant index subexpressions (including inactive
/// `where` branches) to reject guaranteed signed-i64 overflow before device
/// emission, matching runtime left-to-right `[-i64::MAX, i64::MAX]` checks.
fn const_eval_predicate(v: &Value) -> Result<Option<bool>, Error> {
    match v["op"].as_str().ok_or("predicate op missing")? {
        "bool_constant" => Ok(v["value"].as_bool()),
        op @ ("lt" | "le" | "gt" | "ge" | "eq" | "ne") => {
            let a = v["args"].as_array().ok_or("predicate args")?;
            let lhs = const_eval_index(&a[0])?;
            let rhs = const_eval_index(&a[1])?;
            Ok(match (lhs, rhs) {
                (Some(x), Some(y)) => Some(match op {
                    "lt" => x < y,
                    "le" => x <= y,
                    "gt" => x > y,
                    "ge" => x >= y,
                    "eq" => x == y,
                    "ne" => x != y,
                    _ => unreachable!(),
                }),
                _ => None,
            })
        }
        "not" => {
            let a = v["args"].as_array().ok_or("predicate args")?;
            Ok(const_eval_predicate(&a[0])?.map(|b| !b))
        }
        op @ ("and" | "or") => {
            let a = v["args"].as_array().ok_or("predicate args")?;
            let mut vals = Vec::with_capacity(a.len());
            for x in a {
                vals.push(const_eval_predicate(x)?);
            }
            if vals.iter().all(Option::is_some) {
                let res = if op == "and" {
                    vals.into_iter().all(|b| b.unwrap())
                } else {
                    vals.into_iter().any(|b| b.unwrap())
                };
                Ok(Some(res))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

fn const_eval_index(v: &Value) -> Result<Option<i64>, Error> {
    let val = match v["op"].as_str().ok_or("index op missing")? {
        "linear" | "scalar" => return Ok(None),
        "constant" => {
            let c = v["value"].as_i64().ok_or("index constant missing")?;
            if c == i64::MIN {
                return Err("index constant outside bounded signed i64".into());
            }
            c
        }
        "abs" => {
            let a = v["args"].as_array().ok_or("index args")?;
            let Some(x) = const_eval_index(&a[0])? else {
                return Ok(None);
            };
            x.checked_abs().ok_or("signed index arithmetic overflow")?
        }
        "where" => {
            let a = v["args"].as_array().ok_or("index args")?;
            let cond = const_eval_predicate(&a[0])?;
            let then_v = const_eval_index(&a[1])?;
            let else_v = const_eval_index(&a[2])?;
            match (cond, then_v, else_v) {
                (Some(c), Some(t), Some(e)) => {
                    if c {
                        t
                    } else {
                        e
                    }
                }
                _ => return Ok(None),
            }
        }
        op @ ("add" | "mul" | "floor_div" | "mod" | "max" | "min") => {
            let a = v["args"].as_array().ok_or("index args")?;
            let mut vals = Vec::with_capacity(a.len());
            for x in a {
                vals.push(const_eval_index(x)?);
            }
            if !vals.iter().all(Option::is_some) {
                return Ok(None);
            }
            let ints: Vec<i64> = vals.into_iter().map(Option::unwrap).collect();
            match op {
                "add" => ints
                    .into_iter()
                    .try_fold(0i64, |acc, x| {
                        acc.checked_add(x).filter(|&next| next != i64::MIN)
                    })
                    .ok_or("signed index arithmetic overflow")?,
                "mul" => ints
                    .into_iter()
                    .try_fold(1i64, |acc, x| {
                        acc.checked_mul(x).filter(|&next| next != i64::MIN)
                    })
                    .ok_or("signed index arithmetic overflow")?,
                "floor_div" => {
                    let [x, y] = ints.as_slice() else {
                        return Err("index arity".into());
                    };
                    if *y <= 0 {
                        return Err("index divisor requires positive constant/scalar domain".into());
                    }
                    x.checked_div_euclid(*y)
                        .ok_or("signed index arithmetic overflow")?
                }
                "mod" => {
                    let [x, y] = ints.as_slice() else {
                        return Err("index arity".into());
                    };
                    if *y <= 0 {
                        return Err("index divisor requires positive constant/scalar domain".into());
                    }
                    x.checked_rem_euclid(*y)
                        .ok_or("signed index arithmetic overflow")?
                }
                "max" => ints.into_iter().max().unwrap(),
                "min" => ints.into_iter().min().unwrap(),
                _ => unreachable!(),
            }
        }
        _ => return Ok(None),
    };
    if val == i64::MIN {
        return Err("signed index arithmetic overflow".into());
    }
    Ok(Some(val))
}

pub(crate) fn check_index(v: &Value, scalars: &[Value], linear: bool) -> Result<(), Error> {
    match v["op"].as_str().ok_or("index op missing")? {
        "linear" if linear => {}
        "constant" => {
            let val = v["value"].as_i64().ok_or("index constant missing")?;
            if val == i64::MIN {
                return Err("index constant outside bounded signed i64".into());
            }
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
        "abs" => {
            let a = v["args"].as_array().ok_or("index args")?;
            if a.len() != 1 {
                return Err("index arity".into());
            }
            check_index(&a[0], scalars, linear)?;
        }
        "where" => {
            let a = v["args"].as_array().ok_or("index args")?;
            if a.len() != 3 {
                return Err("index arity".into());
            }
            check_predicate(&a[0], scalars, linear)?;
            check_index(&a[1], scalars, linear)?;
            check_index(&a[2], scalars, linear)?;
        }
        "add" | "mul" | "floor_div" | "mod" | "max" | "min" => {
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
    const_eval_index(v)?;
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
    ("fmaximum", 2, FLOAT, None),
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
            ("bucketize", _) => {
                if op.get("sorter_buffer").is_some_and(|v| !v.is_null()) {
                    3
                } else {
                    2
                }
            }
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
                let access_ok = if name == "load" {
                    matches!(b["access"].as_str(), Some("read" | "read_write"))
                } else {
                    matches!(b["access"].as_str(), Some("write" | "read_write"))
                };
                if b["dtype"] != ty || !access_ok {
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
            "bucketize" => {
                if !matches!(ty, "int32" | "int64") || sem_ty != ty {
                    return Err("bucketize output dtype must be int32 or int64".into());
                }
                let cmp_ty = op["compare_dtype"]
                    .as_str()
                    .ok_or("bucketize compare_dtype missing")?;
                if fp8_format(cmp_ty).is_some()
                    || (!matches!(cmp_ty, "float32" | "float64") && integer(cmp_ty).is_none())
                {
                    return Err("unsupported bucketize compare_dtype".into());
                }
                elem(cmp_ty)?;
                if let Some(sem_val) = op.get("compare_semantic_dtype").filter(|v| !v.is_null()) {
                    let cmp_sem_ty = sem_val
                        .as_str()
                        .ok_or("bucketize compare_semantic_dtype must be a string")?;
                    if fp8_format(cmp_sem_ty).is_some() {
                        return Err("unsupported bucketize compare_semantic_dtype".into());
                    }
                    elem(cmp_sem_ty)?;
                    let matches_cmp = cmp_sem_ty == cmp_ty
                        || (matches!(cmp_sem_ty, "float16" | "bfloat16") && cmp_ty == "float32");
                    if !matches_cmp {
                        return Err(
                            "bucketize compare_semantic_dtype incompatible with compare_dtype"
                                .into(),
                        );
                    }
                }
                if types[0] != cmp_ty || types[1] != "int64" {
                    return Err("bucketize operand types mismatch".into());
                }
                if op["right"].as_bool().is_none() {
                    return Err("bucketize right flag must be bool".into());
                }
                let b_idx = op["boundaries_buffer"]
                    .as_u64()
                    .ok_or("bucketize boundaries_buffer missing")?
                    as usize;
                let b_buf = buffers
                    .get(b_idx)
                    .ok_or("bucketize boundaries_buffer out of range")?;
                let b_ty = b_buf["dtype"]
                    .as_str()
                    .ok_or("bucketize boundaries dtype missing")?;
                if b_buf["access"].as_str() != Some("read") || fp8_format(b_ty).is_some() {
                    return Err("bucketize boundaries buffer must be non-FP8 read-only".into());
                }
                elem(b_ty)?;
                check_index(&op["boundaries_size"], scalars, false)?;
                check_index(&op["boundaries_storage_size"], scalars, false)?;
                check_index(&op["boundaries_stride"], scalars, false)?;
                let const_i64 = |v: &Value| {
                    if v.get("op").and_then(Value::as_str) == Some("constant") {
                        v.get("value").and_then(Value::as_i64)
                    } else {
                        None
                    }
                };
                let b_size_c = const_i64(&op["boundaries_size"]);
                let b_stor_c = const_i64(&op["boundaries_storage_size"]);
                let b_stride_c = const_i64(&op["boundaries_stride"]);
                if let Some(n) = b_size_c {
                    if !(0..i64::MAX).contains(&n) {
                        return Err(
                            "bucketize boundaries_size out of valid non-negative int64 range"
                                .into(),
                        );
                    }
                    if ty == "int32" && n > i32::MAX as i64 {
                        return Err("bucketize boundaries_size exceeds int32 output range".into());
                    }
                }
                if let Some(n) = b_stor_c {
                    if n < 0 {
                        return Err("bucketize boundaries_storage_size must be non-negative".into());
                    }
                    if let Some(span) = static_buffer_span(b_buf)?
                        && n > span
                    {
                        return Err(
                            "bucketize boundaries_storage_size exceeds boundaries buffer storage span"
                                .into(),
                        );
                    }
                }
                if let Some(st) = b_stride_c {
                    if st < 0 {
                        return Err("bucketize boundaries_stride must be non-negative".into());
                    }
                    if let Some(n) = b_size_c
                        && n > 1
                        && (n - 1).checked_mul(st).is_none()
                    {
                        return Err("bucketize boundaries stride product overflows int64".into());
                    }
                }
                if op.get("sorter_buffer").is_some_and(|v| !v.is_null()) {
                    if types[2] != "int64" {
                        return Err("bucketize sorter_indices must be int64".into());
                    }
                    let s_idx = op["sorter_buffer"]
                        .as_u64()
                        .ok_or("bucketize sorter_buffer missing")?
                        as usize;
                    let s_buf = buffers
                        .get(s_idx)
                        .ok_or("bucketize sorter_buffer out of range")?;
                    let s_ty = s_buf["dtype"]
                        .as_str()
                        .ok_or("bucketize sorter dtype missing")?;
                    if s_buf["access"].as_str() != Some("read")
                        || !integer(s_ty).is_some_and(|(_, bits)| bits > 1)
                    {
                        return Err(
                            "bucketize sorter buffer must be non-bool integer read-only".into()
                        );
                    }
                    elem(s_ty)?;
                    check_index(&op["sorter_storage_size"], scalars, false)?;
                    check_index(&op["sorter_stride"], scalars, false)?;
                    let s_stor_c = const_i64(&op["sorter_storage_size"]);
                    let s_stride_c = const_i64(&op["sorter_stride"]);
                    if let Some(n) = s_stor_c {
                        if n < 0 {
                            return Err("bucketize sorter_storage_size must be non-negative".into());
                        }
                        if let Some(span) = static_buffer_span(s_buf)?
                            && n > span
                        {
                            return Err(
                                "bucketize sorter_storage_size exceeds sorter buffer storage span"
                                    .into(),
                            );
                        }
                    }
                    if let Some(st) = s_stride_c {
                        if st < 0 {
                            return Err("bucketize sorter_stride must be non-negative".into());
                        }
                        if let Some(n) = b_size_c
                            && n > 1
                            && (n - 1).checked_mul(st).is_none()
                        {
                            return Err("bucketize sorter stride product overflows int64".into());
                        }
                    }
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

/// Computes the exact static element span `offset + 1 + sum((size - 1) * stride)`
/// (or `0` when any size is `0`) if `offset`, all `size`s, and all `stride`s are
/// integer constants; returns `Ok(None)` if any layout expression is dynamic.
fn static_buffer_span(buf: &Value) -> Result<Option<i64>, Error> {
    let const_i64 = |v: &Value| -> Option<i64> {
        if v.get("op").and_then(Value::as_str) == Some("constant") {
            v.get("value").and_then(Value::as_i64)
        } else {
            None
        }
    };
    let Some(offset) = const_i64(&buf["offset"]) else {
        return Ok(None);
    };
    if offset < 0 {
        return Err("buffer offset must be non-negative".into());
    }
    let sizes = buf["size"].as_array().ok_or("sizes")?;
    let strides = buf["stride"].as_array().ok_or("strides")?;
    if sizes.len() != strides.len() {
        return Err("layout rank".into());
    }
    let mut c_sizes = Vec::with_capacity(sizes.len());
    let mut c_strides = Vec::with_capacity(strides.len());
    for (s, st) in sizes.iter().zip(strides.iter()) {
        let (Some(sv), Some(stv)) = (const_i64(s), const_i64(st)) else {
            return Ok(None);
        };
        if sv < 0 || stv < 0 {
            return Err("buffer size and stride must be non-negative".into());
        }
        c_sizes.push(sv);
        c_strides.push(stv);
    }
    if c_sizes.contains(&0) {
        return Ok(Some(0));
    }
    let mut span = offset
        .checked_add(1)
        .ok_or("buffer static storage span overflows int64")?;
    for (sv, stv) in c_sizes.into_iter().zip(c_strides) {
        let term = (sv - 1)
            .checked_mul(stv)
            .ok_or("buffer static storage span overflows int64")?;
        span = span
            .checked_add(term)
            .ok_or("buffer static storage span overflows int64")?;
    }
    Ok(Some(span))
}
