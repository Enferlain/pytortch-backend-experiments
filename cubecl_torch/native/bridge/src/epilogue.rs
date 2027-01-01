//! Shared fused-epilogue descriptor parsing, address-confinement & write-injectivity
//! verification, alias/alignment binding planning, and workspace memory checks for
//! bridged CubeK matmul and convolution templates.

use crate::ffi::ptr_align;
use crate::fusion::RecordedBuffer;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_torch_compiler::replay;
use serde_json::Value;
use std::collections::HashMap;

type Error = Box<dyn std::error::Error>;
type RadixDigit = (i64, i64, i64);

/// Validated epilogue descriptor for a matmul/conv fused sink.
#[derive(Clone, Debug)]
pub struct ParsedMatmulEpilogue {
    pub ops_json: String,
    pub input_id: String,
    pub total_buffers: usize,
    pub elems: Vec<ElemType>,
    /// Active `(desc_buf_idx, writable)` pairs referenced by `ops`.
    pub active_buffers: Vec<(usize, bool)>,
    /// Every `(desc_buf_idx, index_ast)` for `load` ops.
    pub loads: Vec<(usize, Value)>,
    /// Every `(desc_buf_idx, index_ast)` for `store` ops.
    pub stores: Vec<(usize, Value)>,
    pub bool_output: bool,
}

impl ParsedMatmulEpilogue {
    pub fn parse(descriptor_json: &str, input_id: &str) -> Result<Self, Error> {
        let desc: Value = serde_json::from_str(descriptor_json)?;
        // Reuse the descriptor validator's op/dtype checks on schema-3/epilogue descriptors.
        let buffers = desc["buffers"]
            .as_array()
            .ok_or("epilogue descriptor missing buffers")?;
        let total_buffers = buffers.len();
        let mut elems = Vec::with_capacity(total_buffers);
        for (i, b) in buffers.iter().enumerate() {
            let dtype = b["dtype"]
                .as_str()
                .ok_or_else(|| format!("epilogue buffer {i} missing dtype"))?;
            elems.push(replay::elem(dtype)?);
        }
        if desc["scalars"].as_array().is_some_and(|s| !s.is_empty()) {
            return Err("matmul epilogue: runtime scalars are not supported".into());
        }
        let ops = desc["ops"]
            .as_array()
            .ok_or("epilogue descriptor missing ops")?;
        for (i, op) in ops.iter().enumerate() {
            if !op.get("args").is_some_and(|v| v.is_array()) {
                return Err(format!("matmul epilogue: op {i} missing 'args' array").into());
            }
            if let Some(name) = op["op"].as_str()
                && matches!(
                    name,
                    "reduction"
                        | "reduction_component"
                        | "masked"
                        | "indirect"
                        | "rand"
                        | "randn"
                        | "randint64"
                        | "load_seed"
                        | "atomic_add"
                        | "scan"
                        | "sort"
                        | "bucketize"
                        | "scalar_value"
                )
            {
                return Err(format!("matmul epilogue: unsupported op {name:?}").into());
            }
        }
        // Collect referenced buffers in first-seen order and track loads/stores.
        let mut order: Vec<usize> = Vec::new();
        let mut writable: HashMap<usize, bool> = HashMap::new();
        let mut loads: Vec<(usize, Value)> = Vec::new();
        let mut stores: Vec<(usize, Value)> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let op_name = op["op"].as_str().unwrap_or("");
            if matches!(op_name, "load" | "store") {
                let buf = op
                    .get("buffer")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .ok_or_else(|| format!("epilogue op {i} ({op_name}) missing buffer index"))?;
                if buf >= total_buffers {
                    return Err(format!("epilogue op references out-of-range buffer {buf}").into());
                }
                let index = op
                    .get("index")
                    .ok_or_else(|| format!("epilogue op {i} ({op_name}) missing index"))?
                    .clone();
                let is_store = op_name == "store";
                let entry = writable.entry(buf).or_insert_with(|| {
                    order.push(buf);
                    false
                });
                *entry |= is_store;
                if is_store {
                    stores.push((buf, index));
                } else {
                    loads.push((buf, index));
                }
            } else if let Some(buf) = op
                .get("buffer")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
            {
                if buf >= total_buffers {
                    return Err(format!("epilogue op references out-of-range buffer {buf}").into());
                }
                writable.entry(buf).or_insert_with(|| {
                    order.push(buf);
                    false
                });
            }
        }
        let active_buffers: Vec<(usize, bool)> =
            order.into_iter().map(|b| (b, writable[&b])).collect();
        let ops_json = serde_json::to_string(ops)?;
        Ok(Self {
            ops_json,
            input_id: input_id.to_string(),
            total_buffers,
            elems,
            active_buffers,
            loads,
            stores,
            bool_output: false,
        })
    }
}

pub(crate) fn validate_workspace_memory(
    ws_p_mem: (u64, u64),
    ws_a_mem: (u64, u64),
    other_mems: &[(u64, u64)],
) -> Result<(), String> {
    if !ws_a_mem.0.is_multiple_of(4) {
        return Err(format!(
            "matmul arrivals workspace pointer {:#x} is not 4-byte aligned",
            ws_a_mem.0
        ));
    }
    if ranges_overlap(ws_p_mem, ws_a_mem) {
        return Err("matmul partials and arrivals workspaces overlap".into());
    }
    for (idx, &other) in other_mems.iter().enumerate() {
        if ranges_overlap(ws_p_mem, other) {
            return Err(format!(
                "matmul partials workspace aliases kernel buffer {idx}"
            ));
        }
        if ranges_overlap(ws_a_mem, other) {
            return Err(format!(
                "matmul arrivals workspace aliases kernel buffer {idx}"
            ));
        }
    }
    Ok(())
}

/// Evaluates a pure-constant integer expression in strict signed `i64`.
fn eval_const_i64(node: &Value) -> Result<i64, String> {
    let (lo, hi) = eval_index_range(node, 0)?;
    if lo != hi {
        return Err("expected constant integer expression".into());
    }
    Ok(lo)
}

fn eval_predicate_truth(node: &Value, numel: usize) -> Result<Option<bool>, String> {
    let obj = node
        .as_object()
        .ok_or_else(|| "epilogue index predicate must be a JSON object".to_string())?;
    let op = obj
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| "epilogue index predicate missing 'op'".to_string())?;
    if op == "bool_constant" {
        let v = obj
            .get("value")
            .and_then(Value::as_bool)
            .ok_or_else(|| "bool_constant missing boolean 'value'".to_string())?;
        return Ok(Some(v));
    }
    let args = obj
        .get("args")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("predicate op {op:?} missing 'args'"))?;
    match op {
        "lt" | "le" | "gt" | "ge" | "eq" | "ne" => {
            if args.len() != 2 {
                return Err(format!("comparison op {op:?} requires 2 args"));
            }
            let (a_lo, a_hi) = eval_index_range(&args[0], numel)?;
            let (b_lo, b_hi) = eval_index_range(&args[1], numel)?;
            let truth = match op {
                "lt" => {
                    if a_hi < b_lo {
                        Some(true)
                    } else if a_lo >= b_hi {
                        Some(false)
                    } else {
                        None
                    }
                }
                "le" => {
                    if a_hi <= b_lo {
                        Some(true)
                    } else if a_lo > b_hi {
                        Some(false)
                    } else {
                        None
                    }
                }
                "gt" => {
                    if a_lo > b_hi {
                        Some(true)
                    } else if a_hi <= b_lo {
                        Some(false)
                    } else {
                        None
                    }
                }
                "ge" => {
                    if a_lo >= b_hi {
                        Some(true)
                    } else if a_hi < b_lo {
                        Some(false)
                    } else {
                        None
                    }
                }
                "eq" => {
                    if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
                        Some(true)
                    } else if a_hi < b_lo || b_hi < a_lo {
                        Some(false)
                    } else {
                        None
                    }
                }
                _ => {
                    if a_hi < b_lo || b_hi < a_lo {
                        Some(true)
                    } else if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
                        Some(false)
                    } else {
                        None
                    }
                }
            };
            Ok(truth)
        }
        "not" => {
            if args.len() != 1 {
                return Err("predicate 'not' requires 1 arg".into());
            }
            Ok(eval_predicate_truth(&args[0], numel)?.map(|b| !b))
        }
        "and" | "or" => {
            if args.len() < 2 {
                return Err(format!("predicate {op:?} requires >= 2 args"));
            }
            let mut results = Vec::with_capacity(args.len());
            for a in args {
                results.push(eval_predicate_truth(a, numel)?);
            }
            if op == "and" {
                if results.contains(&Some(false)) {
                    Ok(Some(false))
                } else if results.iter().all(|r| *r == Some(true)) {
                    Ok(Some(true))
                } else {
                    Ok(None)
                }
            } else if results.contains(&Some(true)) {
                Ok(Some(true))
            } else if results.iter().all(|r| *r == Some(false)) {
                Ok(Some(false))
            } else {
                Ok(None)
            }
        }
        _ => Err(format!("unsupported epilogue index predicate op {op:?}")),
    }
}

/// Conservative exact integer range `(lo, hi)` (inclusive) for a direct index
/// AST over `linear in [0, numel)`, enforcing left-to-right signed `i64`
/// non-overflow (matching `cubecl_torch/runtime/validation.py::_index_range`).
fn eval_index_range(node: &Value, numel: usize) -> Result<(i64, i64), String> {
    let obj = node
        .as_object()
        .ok_or_else(|| "epilogue index AST must be a JSON object".to_string())?;
    let op = obj
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| "epilogue index AST missing 'op'".to_string())?;
    match op {
        "constant" => {
            let v = obj
                .get("value")
                .and_then(Value::as_i64)
                .ok_or_else(|| "epilogue index constant must be a signed int64".to_string())?;
            Ok((v, v))
        }
        "linear" => {
            if numel == 0 {
                return Err("linear index evaluated on empty domain".into());
            }
            let hi = i64::try_from(numel - 1)
                .map_err(|_| "epilogue linear extent exceeds signed int64".to_string())?;
            Ok((0, hi))
        }
        "add" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| "index 'add' requires non-empty args".to_string())?;
            let (mut lo, mut hi) = eval_index_range(&args[0], numel)?;
            for a in &args[1..] {
                let (r_lo, r_hi) = eval_index_range(a, numel)?;
                lo = lo
                    .checked_add(r_lo)
                    .ok_or_else(|| "epilogue index add underflow/overflow".to_string())?;
                hi = hi
                    .checked_add(r_hi)
                    .ok_or_else(|| "epilogue index add overflow".to_string())?;
            }
            Ok((lo, hi))
        }
        "mul" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| "index 'mul' requires non-empty args".to_string())?;
            let (mut lo, mut hi) = eval_index_range(&args[0], numel)?;
            for a in &args[1..] {
                let (r_lo, r_hi) = eval_index_range(a, numel)?;
                let cands = [
                    lo.checked_mul(r_lo),
                    lo.checked_mul(r_hi),
                    hi.checked_mul(r_lo),
                    hi.checked_mul(r_hi),
                ];
                let mut new_lo = i64::MAX;
                let mut new_hi = i64::MIN;
                for c in cands {
                    let v = c.ok_or_else(|| "epilogue index mul overflow".to_string())?;
                    new_lo = new_lo.min(v);
                    new_hi = new_hi.max(v);
                }
                lo = new_lo;
                hi = new_hi;
            }
            Ok((lo, hi))
        }
        "floor_div" | "mod" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("index {op:?} requires 2 args"))?;
            let rhs = eval_const_i64(&args[1])?;
            if rhs <= 0 {
                return Err(format!("index {op:?} requires positive constant divisor"));
            }
            let (l_lo, l_hi) = eval_index_range(&args[0], numel)?;
            if l_lo < 0 {
                return Err(format!("index {op:?} requires non-negative dividend"));
            }
            if op == "floor_div" {
                Ok((l_lo / rhs, l_hi / rhs))
            } else if l_hi < rhs {
                Ok((l_lo, l_hi))
            } else {
                Ok((0, rhs - 1))
            }
        }
        "max" | "min" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| a.len() >= 2)
                .ok_or_else(|| format!("index {op:?} requires >= 2 args"))?;
            let mut ranges = Vec::with_capacity(args.len());
            for a in args {
                ranges.push(eval_index_range(a, numel)?);
            }
            if op == "max" {
                Ok((
                    ranges.iter().map(|r| r.0).max().unwrap(),
                    ranges.iter().map(|r| r.1).max().unwrap(),
                ))
            } else {
                Ok((
                    ranges.iter().map(|r| r.0).min().unwrap(),
                    ranges.iter().map(|r| r.1).min().unwrap(),
                ))
            }
        }
        "abs" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 1)
                .ok_or_else(|| "index 'abs' requires 1 arg".to_string())?;
            let (lo, hi) = eval_index_range(&args[0], numel)?;
            if lo >= 0 {
                Ok((lo, hi))
            } else if hi <= 0 {
                let n_hi = hi
                    .checked_neg()
                    .ok_or_else(|| "epilogue index abs overflow".to_string())?;
                let n_lo = lo
                    .checked_neg()
                    .ok_or_else(|| "epilogue index abs overflow".to_string())?;
                Ok((n_hi, n_lo))
            } else {
                let n_lo = lo
                    .checked_neg()
                    .ok_or_else(|| "epilogue index abs overflow".to_string())?;
                Ok((0, n_lo.max(hi)))
            }
        }
        "where" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .ok_or_else(|| "index 'where' requires 3 args".to_string())?;
            let truth = eval_predicate_truth(&args[0], numel)?;
            let t_rng = eval_index_range(&args[1], numel)?;
            let e_rng = eval_index_range(&args[2], numel)?;
            match truth {
                Some(true) => Ok(t_rng),
                Some(false) => Ok(e_rng),
                None => Ok((t_rng.0.min(e_rng.0), t_rng.1.max(e_rng.1))),
            }
        }
        _ => Err(format!("unsupported epilogue index op {op:?}")),
    }
}

/// Extracts radix digits `(const_off, Vec<(div, mod_val, stride)>)` from a
/// direct linear index AST (matching `validation.py::_extract_radix_digits`).
fn extract_radix_digits(node: &Value, numel: i64) -> Option<(i64, Vec<RadixDigit>)> {
    let obj = node.as_object()?;
    let op = obj.get("op")?.as_str()?;
    if let Ok(c) = eval_const_i64(node) {
        return Some((c, Vec::new()));
    }
    match op {
        "linear" => {
            if numel < 1 {
                return None;
            }
            if numel == 1 {
                Some((0, Vec::new()))
            } else {
                Some((0, vec![(1, numel, 1)]))
            }
        }
        "add" => {
            let args = obj.get("args")?.as_array()?;
            if args.is_empty() {
                return None;
            }
            let mut off: i64 = 0;
            let mut digits = Vec::new();
            for a in args {
                let (po, pd) = extract_radix_digits(a, numel)?;
                off = off.checked_add(po)?;
                digits.extend(pd);
            }
            Some((off, digits))
        }
        "mul" => {
            let args = obj.get("args")?.as_array()?;
            if args.is_empty() {
                return None;
            }
            let mut scale: i64 = 1;
            let mut var_args = Vec::new();
            for a in args {
                if let Ok(c) = eval_const_i64(a) {
                    scale = scale.checked_mul(c)?;
                } else {
                    var_args.push(a);
                }
            }
            if scale <= 0 || var_args.len() != 1 {
                return None;
            }
            let (po, pd) = extract_radix_digits(var_args[0], numel)?;
            let scaled_off = scale.checked_mul(po)?;
            let mut scaled_digits = Vec::with_capacity(pd.len());
            for (d, m, st) in pd {
                let sst = scale.checked_mul(st)?;
                if sst <= 0 {
                    return None;
                }
                scaled_digits.push((d, m, sst));
            }
            Some((scaled_off, scaled_digits))
        }
        "floor_div" => {
            let args = obj.get("args")?.as_array()?;
            if args.len() != 2 {
                return None;
            }
            let d = eval_const_i64(&args[1]).ok()?;
            if d <= 0 || numel < 1 {
                return None;
            }
            let lhs = args[0].as_object()?;
            match lhs.get("op")?.as_str()? {
                "linear" => {
                    if numel == 1 {
                        return Some((0, Vec::new()));
                    }
                    if numel % d != 0 {
                        return None;
                    }
                    Some((0, vec![(d, numel / d, 1)]))
                }
                "mod" => {
                    let margs = lhs.get("args")?.as_array()?;
                    if margs.len() != 2
                        || margs[0].get("op").and_then(Value::as_str) != Some("linear")
                    {
                        return None;
                    }
                    let m = eval_const_i64(&margs[1]).ok()?;
                    if m <= 0 || m % d != 0 || numel % d != 0 {
                        return None;
                    }
                    Some((0, vec![(d, (m / d).min(numel / d), 1)]))
                }
                _ => None,
            }
        }
        "mod" => {
            let args = obj.get("args")?.as_array()?;
            if args.len() != 2 {
                return None;
            }
            let m = eval_const_i64(&args[1]).ok()?;
            if m <= 0 || numel < 1 {
                return None;
            }
            let lhs = args[0].as_object()?;
            match lhs.get("op")?.as_str()? {
                "linear" => Some((0, vec![(1, m.min(numel), 1)])),
                "floor_div" => {
                    let dargs = lhs.get("args")?.as_array()?;
                    if dargs.len() != 2
                        || dargs[0].get("op").and_then(Value::as_str) != Some("linear")
                    {
                        return None;
                    }
                    let d = eval_const_i64(&dargs[1]).ok()?;
                    if d <= 0 {
                        return None;
                    }
                    if numel == 1 {
                        return Some((0, Vec::new()));
                    }
                    if numel % d != 0 {
                        return None;
                    }
                    Some((0, vec![(d, m.min(numel / d), 1)]))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Proves a store index AST is bijective (injective across all `linear in [0, numel)`)
/// and strictly confined inside `[0, buf_elems)` with no `i64` overflow.
fn prove_injective_store(
    node: &Value,
    numel: usize,
    buf_elems: i64,
    buf_idx: usize,
) -> Result<(), String> {
    if numel == 0 {
        return Ok(());
    }
    let numel_i64 = i64::try_from(numel)
        .map_err(|_| format!("epilogue buffer {buf_idx}: numel exceeds signed int64"))?;
    let (lo, hi) = eval_index_range(node, numel)?;
    if lo < 0 || hi >= buf_elems {
        return Err(format!(
            "epilogue buffer {buf_idx} store index range [{lo}, {hi}] out of bounds [0, {buf_elems})"
        ));
    }
    let (const_off, digits) = extract_radix_digits(node, numel_i64).ok_or_else(|| {
        format!("epilogue buffer {buf_idx} store index is not provably injective")
    })?;
    if const_off < 0 {
        return Err(format!(
            "epilogue buffer {buf_idx} store has negative constant offset {const_off}"
        ));
    }
    // 1. Prove exact radix coverage of `linear in [0, numel)`.
    let mut active: Vec<(i64, i64, i64)> = digits.into_iter().filter(|d| d.1 > 1).collect();
    active.sort_by_key(|d| d.0);
    let mut next_div: i64 = 1;
    for &(div, mod_val, _) in &active {
        if div != next_div {
            return Err(format!(
                "epilogue buffer {buf_idx} store index is not injective across linear domain [0, {numel})"
            ));
        }
        next_div = next_div
            .checked_mul(mod_val)
            .ok_or_else(|| format!("epilogue buffer {buf_idx} store radix product overflow"))?;
    }
    if next_div != numel_i64 {
        return Err(format!(
            "epilogue buffer {buf_idx} store index covers {next_div} elements, expected {numel} (non-injective)"
        ));
    }
    // 2. Prove strictly nested positive strides (no inter-digit collisions).
    active.sort_by_key(|d| d.2);
    let mut span: i64 = 0;
    for &(_, mod_val, st) in &active {
        if st <= 0 || span >= st {
            return Err(format!(
                "epilogue buffer {buf_idx} store index has colliding/non-injective strides"
            ));
        }
        let step = (mod_val - 1)
            .checked_mul(st)
            .ok_or_else(|| format!("epilogue buffer {buf_idx} store stride span overflow"))?;
        span = span
            .checked_add(step)
            .ok_or_else(|| format!("epilogue buffer {buf_idx} store span overflow"))?;
    }
    let max_off = const_off
        .checked_add(span)
        .ok_or_else(|| format!("epilogue buffer {buf_idx} store max offset overflow"))?;
    if max_off >= buf_elems {
        return Err(format!(
            "epilogue buffer {buf_idx} store max offset {max_off} >= buffer elements {buf_elems}"
        ));
    }
    Ok(())
}

/// Validates address confinement for every load/store, injectivity for every
/// store, and index equality for every read/write sharing an aliased buffer.
fn validate_epilogue_accesses(
    parsed: &ParsedMatmulEpilogue,
    numel: usize,
    epilogue_mem: &[(u64, u64)],
) -> Result<(), String> {
    if numel == 0 {
        return Ok(());
    }
    // 1. Prove every load is confined to `[0, buf_elems)` without `i64` overflow.
    for (buf_idx, idx_ast) in &parsed.loads {
        let (_, bytes) = epilogue_mem[*buf_idx];
        let elem_bytes = parsed.elems[*buf_idx].size() as u64;
        let buf_elems = i64::try_from(bytes / elem_bytes)
            .map_err(|_| format!("epilogue buffer {buf_idx} element count exceeds int64"))?;
        let (lo, hi) = eval_index_range(idx_ast, numel)?;
        if lo < 0 || hi >= buf_elems {
            return Err(format!(
                "epilogue buffer {buf_idx} load index range [{lo}, {hi}] out of bounds [0, {buf_elems})"
            ));
        }
    }
    // 2. Prove every store is injective and confined to `[0, buf_elems)`.
    for (buf_idx, idx_ast) in &parsed.stores {
        let (_, bytes) = epilogue_mem[*buf_idx];
        let elem_bytes = parsed.elems[*buf_idx].size() as u64;
        let buf_elems = i64::try_from(bytes / elem_bytes)
            .map_err(|_| format!("epilogue buffer {buf_idx} element count exceeds int64"))?;
        prove_injective_store(idx_ast, numel, buf_elems, *buf_idx)?;
    }
    // 3. For every writable memory region (exact `(ptr, bytes)` alias group —
    //    partial overlap with any writer is already refused by `build_epilogue_plan`),
    //    require every store AND every load targeting that memory to use the exact
    //    same index expression (preventing cross-coordinate read-write or multi-store races).
    let mut group_store_idx: HashMap<(u64, u64), &Value> = HashMap::new();
    for (buf_idx, idx_ast) in &parsed.stores {
        let mem = epilogue_mem[*buf_idx];
        match group_store_idx.get(&mem) {
            None => {
                group_store_idx.insert(mem, idx_ast);
            }
            Some(prev) if *prev != idx_ast => {
                return Err(format!(
                    "epilogue buffer {buf_idx} has multiple stores with distinct index expressions"
                ));
            }
            Some(_) => {}
        }
    }
    for (buf_idx, idx_ast) in &parsed.loads {
        let mem = epilogue_mem[*buf_idx];
        if let Some(store_idx) = group_store_idx.get(&mem)
            && *store_idx != idx_ast
        {
            return Err(format!(
                "aliased read/write epilogue buffer {buf_idx} load index does not match store index"
            ));
        }
    }
    Ok(())
}

/// Alias + writability plan for one active epilogue buffer binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EpilogueBindingSlot {
    pub(crate) desc_idx: usize,
    pub(crate) elem: ElemType,
    pub(crate) writable: bool,
    /// `Some(pos)` when this slot aliases an earlier kernel buffer position
    /// (`2+` = earlier non-alias epilogue binding).
    pub(crate) alias_pos: Option<usize>,
    /// Minimum required byte span for warm launch validation.
    pub(crate) min_bytes: u64,
    /// Minimum required pointer alignment in bytes (1..=16) frozen into
    /// `ReplayWriteSpec::buffer_aligns`.
    pub(crate) required_align: usize,
}

pub(crate) fn build_epilogue_plan(
    parsed: &ParsedMatmulEpilogue,
    numel: usize,
    lhs_mem: (u64, u64),
    rhs_mem: (u64, u64),
    epilogue_mem: &[(u64, u64)],
) -> Result<(Vec<EpilogueBindingSlot>, Vec<usize>), String> {
    if epilogue_mem.len() != parsed.total_buffers {
        return Err(format!(
            "epilogue received {} buffers, expected {}",
            epilogue_mem.len(),
            parsed.total_buffers
        ));
    }
    // Check if any writable active buffer shares memory with lhs/rhs (data race).
    for &(desc_idx, is_w) in &parsed.active_buffers {
        let mem = epilogue_mem[desc_idx];
        if is_w && (ranges_overlap(mem, lhs_mem) || ranges_overlap(mem, rhs_mem)) {
            return Err(format!(
                "writable epilogue buffer {desc_idx} aliases matmul input lhs/rhs"
            ));
        }
    }
    // Pre-pass: if multiple active buffers point to the exact same `(ptr, bytes)`
    // and any of them is writable, mark the base binding writable (`ReadWrite`)
    // so CUDA never emits a `const` pointer for an in-place aliased residual.
    let mut mem_writable: HashMap<(u64, u64), bool> = HashMap::new();
    for &(desc_idx, is_w) in &parsed.active_buffers {
        let entry = mem_writable.entry(epilogue_mem[desc_idx]).or_insert(false);
        *entry |= is_w;
    }

    // Only alias epilogue bindings against earlier epilogue bindings (positions >= 2)
    // that share the exact `(ptr, bytes, elem)`. Read-only epilogue buffers sharing
    // memory with `lhs`/`rhs` (positions 0/1) MUST NOT use `BufferArg::alias(0|1)`
    // because `lhs`/`rhs` are vectorized `TileTensor` bindings (`line_size > 1`),
    // whereas `RecordedBuffer` is scalar (`line_size == 1`); reading immutable memory
    // through distinct `const __restrict__` pointers is well-defined in CUDA C++.
    let mut seen: HashMap<((u64, u64), ElemType), usize> = HashMap::new();
    let mut seen_mem: Vec<((u64, u64), bool)> = Vec::new();
    let mut next_binding_pos: usize = 2;

    let mut slots = Vec::with_capacity(parsed.active_buffers.len());
    let mut buffer_aligns = vec![1usize; parsed.total_buffers];

    for &(desc_idx, is_w) in &parsed.active_buffers {
        let (ptr, bytes) = epilogue_mem[desc_idx];
        let elem = parsed.elems[desc_idx];
        let elem_bytes = elem.size() as u64;
        if bytes % elem_bytes != 0 {
            return Err(format!(
                "epilogue buffer {desc_idx} byte length {bytes} is not a multiple of element size {elem_bytes}"
            ));
        }
        let align = ptr_align(ptr).min(16);
        buffer_aligns[desc_idx] = align;

        let alias_pos = if let Some(&pos) = seen.get(&((ptr, bytes), elem)) {
            Some(pos)
        } else {
            // Reject partial or cross-dtype overlap with any already-registered
            // epilogue buffer when either side writes.
            let eff_w = mem_writable.get(&(ptr, bytes)).copied().unwrap_or(is_w);
            for &(other_mem, other_w) in &seen_mem {
                if (eff_w || other_w) && ranges_overlap((ptr, bytes), other_mem) {
                    return Err(format!(
                        "epilogue buffer {desc_idx} partially overlaps another kernel buffer"
                    ));
                }
            }
            let pos = next_binding_pos;
            next_binding_pos += 1;
            seen.insert(((ptr, bytes), elem), pos);
            seen_mem.push(((ptr, bytes), eff_w));
            None
        };

        let eff_writable = if alias_pos.is_some() {
            is_w
        } else {
            mem_writable.get(&(ptr, bytes)).copied().unwrap_or(is_w)
        };
        slots.push(EpilogueBindingSlot {
            desc_idx,
            elem,
            writable: eff_writable,
            alias_pos,
            min_bytes: bytes,
            required_align: align,
        });
    }

    validate_epilogue_accesses(parsed, numel, epilogue_mem)?;

    Ok((slots, buffer_aligns))
}

pub(crate) fn ranges_overlap((p0, s0): (u64, u64), (p1, s1): (u64, u64)) -> bool {
    if s0 == 0 || s1 == 0 {
        return false;
    }
    let e0 = p0.saturating_add(s0);
    let e1 = p1.saturating_add(s1);
    p0 < e1 && p1 < e0
}

pub(crate) fn build_epilogue_seq_arg(
    slots: &[EpilogueBindingSlot],
    handles: &[Handle],
    mem: &[(u64, u64)],
) -> Result<SequenceArg<RecordedBuffer>, String> {
    let mut seq = SequenceArg::<RecordedBuffer>::new();
    for slot in slots {
        let (ptr, bytes) = mem[slot.desc_idx];
        if bytes < slot.min_bytes {
            return Err(format!(
                "epilogue buffer {} byte span {bytes} < prepared minimum {}",
                slot.desc_idx, slot.min_bytes
            ));
        }
        let elem_bytes = slot.elem.size() as u64;
        if bytes % elem_bytes != 0 {
            return Err(format!(
                "epilogue buffer {} byte span {bytes} not a multiple of element size {elem_bytes}",
                slot.desc_idx
            ));
        }
        if slot.required_align > 1 && ptr_align(ptr) < slot.required_align {
            return Err(format!(
                "epilogue buffer {} alignment {} < prepared alignment {}",
                slot.desc_idx,
                ptr_align(ptr),
                slot.required_align
            ));
        }
        let len = (bytes / elem_bytes) as usize;
        let arg = match slot.alias_pos {
            Some(pos) => BufferArg::alias(pos, len),
            // SAFETY: caller guarantees handle covers `bytes` bytes (`len` elements of `slot.elem`).
            None => unsafe { BufferArg::from_raw_parts(handles[slot.desc_idx].clone(), len) },
        };
        seq.push((arg, slot.elem, slot.writable));
    }
    Ok(seq)
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn epilogue_plan_aliases_inplace_residual_and_rejects_lhs_write_alias() {
        let desc = json!({
            "buffers": [
                {"dtype": "bfloat16"},
                {"dtype": "bfloat16"}
            ],
            "ops": [
                {"id": "r", "op": "load", "buffer": 0, "dtype": "bfloat16", "index": {"op": "linear"}, "args": []},
                {"id": "rf", "op": "cast", "dtype": "float32", "args": ["r"]},
                {"id": "s", "op": "add", "dtype": "float32", "args": ["acc", "rf"]},
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["s"]},
                {"op": "store", "buffer": 1, "dtype": "bfloat16", "index": {"op": "linear"}, "args": ["o"]}
            ]
        })
        .to_string();
        let parsed = ParsedMatmulEpilogue::parse(&desc, "acc").unwrap();
        // In-place residual: epilogue buf0 (read) and buf1 (write) share the same pointer.
        let (slots, aligns) = build_epilogue_plan(
            &parsed,
            2048,
            (0x1000, 4096),
            (0x2000, 4096),
            &[(0x3000, 4096), (0x3000, 4096)],
        )
        .unwrap();
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].alias_pos, None);
        assert!(
            slots[0].writable,
            "base binding must be ReadWrite when aliased by store"
        );
        assert_eq!(slots[1].alias_pos, Some(2));
        assert_eq!(aligns, vec![16, 16]);

        // Self-aliased lhs == rhs with read-only epilogue referencing lhs:
        // read-only epilogue buffers must bind independently (not alias vectorized
        // TileTensor pos 0/1) so line_size stays scalar (`1`).
        let (sa_slots, _) = build_epilogue_plan(
            &parsed,
            2048,
            (0x1000, 4096),
            (0x1000, 4096),
            &[(0x1000, 4096), (0x3000, 4096)],
        )
        .unwrap();
        assert_eq!(sa_slots[0].alias_pos, None);
        assert_eq!(sa_slots[1].alias_pos, None);

        // Writing to lhs must be rejected cleanly.
        assert!(
            build_epilogue_plan(
                &parsed,
                2048,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 4096), (0x1000, 4096)],
            )
            .is_err()
        );

        // Missing 'args' array must be rejected cleanly during parse.
        let bad_desc = json!({
            "buffers": [{"dtype": "bfloat16"}],
            "ops": [{"id": "r", "op": "load", "buffer": 0, "dtype": "bfloat16", "index": {"op": "linear"}}]
        })
        .to_string();
        assert!(ParsedMatmulEpilogue::parse(&bad_desc, "acc").is_err());
    }

    #[test]
    fn epilogue_plan_enforces_injective_confined_writes_and_aliased_reads() {
        // 1. Store to constant index 0 across numel > 1 must be refused (cross-coordinate race).
        let const0_desc = json!({
            "buffers": [{"dtype": "bfloat16"}],
            "ops": [
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["acc"]},
                {"op": "store", "buffer": 0, "dtype": "bfloat16", "index": {"op": "constant", "value": 0}, "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_c0 = ParsedMatmulEpilogue::parse(&const0_desc, "acc").unwrap();
        assert!(
            build_epilogue_plan(
                &parsed_c0,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 4096)]
            )
            .is_err()
        );

        // 2. Colliding modulo store (`linear % 16` for numel=64) must be refused.
        let mod_store_desc = json!({
            "buffers": [{"dtype": "bfloat16"}],
            "ops": [
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["acc"]},
                {"op": "store", "buffer": 0, "dtype": "bfloat16",
                 "index": {"op": "mod", "args": [{"op": "linear"}, {"op": "constant", "value": 16}]},
                 "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_mod = ParsedMatmulEpilogue::parse(&mod_store_desc, "acc").unwrap();
        assert!(
            build_epilogue_plan(
                &parsed_mod,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 4096)]
            )
            .is_err()
        );

        // 3. Undersized store or load buffer must be refused (address confinement).
        let lin_desc = json!({
            "buffers": [{"dtype": "bfloat16"}, {"dtype": "bfloat16"}],
            "ops": [
                {"id": "r", "op": "load", "buffer": 0, "dtype": "bfloat16", "index": {"op": "linear"}, "args": []},
                {"id": "rf", "op": "cast", "dtype": "float32", "args": ["r"]},
                {"id": "s", "op": "add", "dtype": "float32", "args": ["acc", "rf"]},
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["s"]},
                {"op": "store", "buffer": 1, "dtype": "bfloat16", "index": {"op": "linear"}, "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_lin = ParsedMatmulEpilogue::parse(&lin_desc, "acc").unwrap();
        // 64 bf16 elems need 128 bytes; 64 bytes is out-of-bounds.
        assert!(
            build_epilogue_plan(
                &parsed_lin,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 64), (0x4000, 128)]
            )
            .is_err()
        );
        assert!(
            build_epilogue_plan(
                &parsed_lin,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 128), (0x4000, 64)]
            )
            .is_err()
        );

        // 4. Aliased read-write with mismatched load vs store index must be refused.
        let race_rw_desc = json!({
            "buffers": [{"dtype": "bfloat16"}, {"dtype": "bfloat16"}],
            "ops": [
                {"id": "r", "op": "load", "buffer": 0, "dtype": "bfloat16",
                 "index": {"op": "mod", "args": [
                     {"op": "add", "args": [{"op": "linear"}, {"op": "constant", "value": 1}]},
                     {"op": "constant", "value": 64}
                 ]},
                 "args": []},
                {"id": "rf", "op": "cast", "dtype": "float32", "args": ["r"]},
                {"id": "s", "op": "add", "dtype": "float32", "args": ["acc", "rf"]},
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["s"]},
                {"op": "store", "buffer": 1, "dtype": "bfloat16", "index": {"op": "linear"}, "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_race = ParsedMatmulEpilogue::parse(&race_rw_desc, "acc").unwrap();
        // Distinct buffers: valid read + injective store!
        assert!(
            build_epilogue_plan(
                &parsed_race,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 128), (0x4000, 128)]
            )
            .is_ok()
        );
        // Same buffer (aliased): refused as cross-coordinate read-write race!
        assert!(
            build_epilogue_plan(
                &parsed_race,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 128), (0x3000, 128)]
            )
            .is_err()
        );

        // 5. Valid radix-decomposed transposed store `(linear % 16) * 4 + (linear // 16)` for numel=64.
        let transpose_desc = json!({
            "buffers": [{"dtype": "bfloat16"}],
            "ops": [
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["acc"]},
                {"op": "store", "buffer": 0, "dtype": "bfloat16",
                 "index": {"op": "add", "args": [
                     {"op": "mul", "args": [
                         {"op": "mod", "args": [{"op": "linear"}, {"op": "constant", "value": 16}]},
                         {"op": "constant", "value": 4}
                     ]},
                     {"op": "floor_div", "args": [{"op": "linear"}, {"op": "constant", "value": 16}]}
                 ]},
                 "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_tr = ParsedMatmulEpilogue::parse(&transpose_desc, "acc").unwrap();
        assert!(
            build_epilogue_plan(
                &parsed_tr,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 128)]
            )
            .is_ok()
        );

        // 6. Workspace overlap and alignment checks.
        assert!(validate_workspace_memory((0x5000, 4096), (0x6000, 64), &[(0x1000, 4096)]).is_ok());
        assert!(
            validate_workspace_memory((0x5000, 4096), (0x5000, 64), &[(0x1000, 4096)]).is_err()
        );
        assert!(
            validate_workspace_memory((0x1000, 4096), (0x6000, 64), &[(0x1000, 4096)]).is_err()
        );
        assert!(
            validate_workspace_memory((0x5000, 4096), (0x6002, 64), &[(0x1000, 4096)]).is_err()
        );
    }
}
