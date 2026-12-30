//! Scan descriptor parser, purity validator, and prologue/epilogue live-carry analysis.

use cubecl::ir::ElemType;
use cubecl_stage0::replay;
use cubek_scan::{MAX_SCAN_TUPLE_ARITY, ScanProblem};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

/// Comptime-hashable scan specification embedded in [`super::program::RecordedScanArg`].
#[derive(Clone, Debug, Eq)]
pub struct ScanSpec {
    pub spec_hash: u64,
    pub prologue_ops_json: String,
    pub combine_ops_json: String,
    pub epilogue_ops_json: String,
    pub scan_input_ids: Vec<String>,
    pub scan_output_ids: Vec<String>,
    pub scan_elems: Vec<ElemType>,
    pub combine_lhs_ids: Vec<String>,
    pub combine_rhs_ids: Vec<String>,
    pub combine_out_ids: Vec<String>,
    pub carry_ids: Vec<String>,
    pub carry_elems: Vec<ElemType>,
    pub buffer_slots: Vec<usize>,
    pub total_buffers: usize,
    pub num_scalars: usize,
}

impl PartialEq for ScanSpec {
    fn eq(&self, other: &Self) -> bool {
        self.spec_hash == other.spec_hash
            && self.prologue_ops_json == other.prologue_ops_json
            && self.combine_ops_json == other.combine_ops_json
            && self.epilogue_ops_json == other.epilogue_ops_json
            && self.scan_input_ids == other.scan_input_ids
            && self.scan_output_ids == other.scan_output_ids
            && self.scan_elems == other.scan_elems
            && self.combine_lhs_ids == other.combine_lhs_ids
            && self.combine_rhs_ids == other.combine_rhs_ids
            && self.combine_out_ids == other.combine_out_ids
            && self.carry_ids == other.carry_ids
            && self.carry_elems == other.carry_elems
            && self.buffer_slots == other.buffer_slots
            && self.total_buffers == other.total_buffers
            && self.num_scalars == other.num_scalars
    }
}

impl Hash for ScanSpec {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.spec_hash.hash(state);
    }
}

/// Parsed and validated scan descriptor cached by descriptor JSON string.
pub struct ParsedScan {
    pub spec: Arc<ScanSpec>,
    pub elems: Vec<ElemType>,
    pub writables: Vec<bool>,
    pub component_bytes: Vec<usize>,
    pub split_requested: bool,
    pub force_multipass: bool,
    pub num_scalars: usize,
}

impl ParsedScan {
    pub fn problem(&self, outer_numel: usize, scan_extent: usize) -> ScanProblem {
        ScanProblem {
            outer_numel,
            scan_extent,
            component_bytes: self.component_bytes.clone(),
            split_requested: self.split_requested,
        }
    }

    pub fn parse(desc: &Value) -> Result<Self, String> {
        let buffers = desc["buffers"]
            .as_array()
            .ok_or("scan descriptor missing buffers array")?;
        let mut elems = Vec::with_capacity(buffers.len());
        let mut writables = Vec::with_capacity(buffers.len());
        for (i, buf) in buffers.iter().enumerate() {
            let dt = buf["dtype"]
                .as_str()
                .ok_or_else(|| format!("buffers[{i}] missing dtype"))?;
            let elem = replay::elem(dt).map_err(|e| format!("buffers[{i}] dtype {dt:?}: {e}"))?;
            let access = buf["access"]
                .as_str()
                .ok_or_else(|| format!("buffers[{i}] missing access"))?;
            if !matches!(access, "read" | "write" | "read_write") {
                return Err(format!("buffers[{i}] unsupported access {access:?}"));
            }
            elems.push(elem);
            writables.push(access != "read");
        }

        let scalars = desc["scalars"]
            .as_array()
            .ok_or("scan descriptor missing scalars array")?;
        let num_scalars = scalars.len();
        let split_requested = desc
            .get("split_requested")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let force_multipass = desc
            .get("force_multipass")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let ops = desc["ops"]
            .as_array()
            .ok_or("scan descriptor missing ops array")?;
        if ops.is_empty() {
            return Err("scan descriptor ops cannot be empty".into());
        }

        // Locate the single top-level `scan` op and forbid nested/disallowed ops.
        let mut scan_pos: Option<usize> = None;
        for (idx, op) in ops.iter().enumerate() {
            let name = op["op"].as_str().ok_or("op missing 'op' name")?;
            if name == "scan" {
                if scan_pos.is_some() {
                    return Err("multiple scan ops in one kernel are unsupported".into());
                }
                scan_pos = Some(idx);
            } else {
                validate_outer_op(op)?;
            }
        }
        let scan_idx = scan_pos.ok_or("scan descriptor contains no 'scan' op")?;
        let scan_op = &ops[scan_idx];

        let scan_dtypes_arr = scan_op["dtypes"]
            .as_array()
            .ok_or("scan op missing dtypes array")?;
        let arity = scan_dtypes_arr.len();
        if arity == 0 || arity > MAX_SCAN_TUPLE_ARITY {
            return Err(format!(
                "scan tuple arity {arity} outside 1..={MAX_SCAN_TUPLE_ARITY}"
            ));
        }
        if split_requested && arity != 1 {
            return Err(format!("SplitScan requires tuple arity 1, got {arity}"));
        }

        let mut scan_elems = Vec::with_capacity(arity);
        for dt_val in scan_dtypes_arr {
            let dt = dt_val.as_str().ok_or("scan dtype must be string")?;
            let elem = replay::elem(dt).map_err(|e| format!("scan dtype {dt:?}: {e}"))?;
            if elem.size() == 0 || elem.size() > 8 {
                return Err(format!("unsupported scan element size for {dt:?}"));
            }
            scan_elems.push(elem);
        }

        let parse_str_list = |v: &Value, label: &str| -> Result<Vec<String>, String> {
            let arr = v
                .as_array()
                .ok_or_else(|| format!("scan op missing {label}"))?;
            if arr.len() != arity {
                return Err(format!(
                    "scan op {label} len {} != arity {arity}",
                    arr.len()
                ));
            }
            arr.iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| format!("scan op {label} entries must be strings"))
                })
                .collect()
        };

        let scan_input_ids = parse_str_list(&scan_op["args"], "args")?;
        let scan_output_ids = parse_str_list(&scan_op["output_ids"], "output_ids")?;
        let combine_lhs_ids = parse_str_list(&scan_op["combine_lhs_ids"], "combine_lhs_ids")?;
        let combine_rhs_ids = parse_str_list(&scan_op["combine_rhs_ids"], "combine_rhs_ids")?;
        let combine_out_ids = parse_str_list(&scan_op["combine_out_ids"], "combine_out_ids")?;
        let combine_ops = scan_op["combine_ops"]
            .as_array()
            .ok_or("scan op missing combine_ops")?
            .clone();

        // Enforce strict purity on combine_fn SSA DAG.
        for op in &combine_ops {
            validate_pure_combine_op(op)?;
        }

        let raw_prologue = ops[..scan_idx].to_vec();
        let raw_epilogue = ops[scan_idx + 1..].to_vec();

        // Enforce write-safety & buffer-ownership contracts matching semantic::validate:
        // - No stores in prologue (MultiPass runs load_prologue in both Pass 1 and Pass 3)
        // - No stores to read-only buffers; no loads from write-only buffers
        // - No indirect load/store on read_write or partial_write buffers
        // - Exact load/store index compatibility on read_write buffers and single store
        //   index on partial_write buffers
        // - Every writable buffer must be written at least once
        validate_buffer_ownership(buffers, &raw_prologue, &raw_epilogue)?;

        // Rewrite `{"op": "reduction"}` index nodes to `{"op": "scalar", "slot": num_scalars}`.
        let prologue_ops = replay::bind_reduction(&raw_prologue, num_scalars);
        let epilogue_ops = replay::bind_reduction(&raw_epilogue, num_scalars);

        // Compute values defined in prologue_ops that are live in epilogue_ops (carried in registers).
        let mut prologue_defs: Vec<(String, ElemType)> = Vec::new();
        let mut prologue_def_map: HashMap<String, ElemType> = HashMap::new();
        for op in &prologue_ops {
            if let Some(id) = op.get("id").and_then(Value::as_str)
                && let Some(dt) = op.get("dtype").and_then(Value::as_str)
            {
                let elem = replay::elem(dt)
                    .map_err(|e| format!("prologue op {id:?} dtype {dt:?}: {e}"))?;
                prologue_defs.push((id.to_owned(), elem));
                prologue_def_map.insert(id.to_owned(), elem);
            }
        }
        let mut epilogue_uses: HashSet<String> = HashSet::new();
        for op in &epilogue_ops {
            collect_op_value_uses(op, &mut epilogue_uses);
        }
        let mut carry_ids = Vec::new();
        let mut carry_elems = Vec::new();
        for (id, elem) in prologue_defs {
            if epilogue_uses.contains(&id) {
                carry_ids.push(id);
                carry_elems.push(elem);
            }
        }

        let component_bytes = scan_elems.iter().map(|e| e.size()).collect();
        let buffer_slots: Vec<usize> = (0..buffers.len()).collect();
        let prologue_ops_json = serde_json::to_string(&prologue_ops).map_err(|e| e.to_string())?;
        let combine_ops_json = serde_json::to_string(&combine_ops).map_err(|e| e.to_string())?;
        let epilogue_ops_json = serde_json::to_string(&epilogue_ops).map_err(|e| e.to_string())?;
        let mut h = DefaultHasher::new();
        prologue_ops_json.hash(&mut h);
        combine_ops_json.hash(&mut h);
        epilogue_ops_json.hash(&mut h);
        scan_input_ids.hash(&mut h);
        scan_output_ids.hash(&mut h);
        scan_elems.hash(&mut h);
        combine_lhs_ids.hash(&mut h);
        combine_rhs_ids.hash(&mut h);
        combine_out_ids.hash(&mut h);
        carry_ids.hash(&mut h);
        carry_elems.hash(&mut h);
        buffer_slots.hash(&mut h);
        buffers.len().hash(&mut h);
        num_scalars.hash(&mut h);
        let spec_hash = h.finish();
        let spec = Arc::new(ScanSpec {
            spec_hash,
            prologue_ops_json,
            combine_ops_json,
            epilogue_ops_json,
            scan_input_ids,
            scan_output_ids,
            scan_elems,
            combine_lhs_ids,
            combine_rhs_ids,
            combine_out_ids,
            carry_ids,
            carry_elems,
            buffer_slots,
            total_buffers: buffers.len(),
            num_scalars,
        });

        Ok(Self {
            spec,
            elems,
            writables,
            component_bytes,
            split_requested,
            force_multipass,
            num_scalars,
        })
    }
}

fn index_has_indirect_value(tree: &Value) -> bool {
    let Some(obj) = tree.as_object() else {
        return false;
    };
    if obj.get("op").and_then(Value::as_str) == Some("value") {
        return true;
    }
    obj.get("args")
        .and_then(Value::as_array)
        .is_some_and(|args| args.iter().any(index_has_indirect_value))
}

pub(crate) fn validate_buffer_ownership(
    buffers: &[Value],
    prologue_ops: &[Value],
    epilogue_ops: &[Value],
) -> Result<(), String> {
    let n = buffers.len();
    let mut rw_index: Vec<Option<&Value>> = vec![None; n];
    let mut pw_index: Vec<Option<&Value>> = vec![None; n];
    let mut write_counts: Vec<usize> = vec![0; n];

    fn walk<'a>(
        ops: &'a [Value],
        allow_store: bool,
        buffers: &[Value],
        rw_index: &mut [Option<&'a Value>],
        pw_index: &mut [Option<&'a Value>],
        write_counts: &mut [usize],
    ) -> Result<(), String> {
        for op in ops {
            let name = op.get("op").and_then(Value::as_str).unwrap_or("");
            match name {
                "load" => {
                    let i = op
                        .get("buffer")
                        .and_then(Value::as_u64)
                        .ok_or("load missing buffer index")? as usize;
                    let b = buffers
                        .get(i)
                        .ok_or_else(|| format!("load buffer {i} out of range"))?;
                    let access = b.get("access").and_then(Value::as_str).unwrap_or("");
                    if access == "write" {
                        return Err(format!("load from write-only buffer {i}"));
                    }
                    if access == "read_write" {
                        let idx = op
                            .get("index")
                            .ok_or_else(|| format!("read_write buffer {i} load missing index"))?;
                        if index_has_indirect_value(idx) {
                            return Err(format!(
                                "indirect load index on read_write buffer {i} unsupported"
                            ));
                        }
                        match rw_index[i] {
                            None => rw_index[i] = Some(idx),
                            Some(prev) if prev != idx => {
                                return Err(format!(
                                    "mismatched load/store index expressions on read_write buffer {i}"
                                ));
                            }
                            Some(_) => {}
                        }
                    }
                }
                "store" => {
                    if !allow_store {
                        return Err("store inside scan/sort prologue is unsupported".into());
                    }
                    let i = op
                        .get("buffer")
                        .and_then(Value::as_u64)
                        .ok_or("store missing buffer index")? as usize;
                    let b = buffers
                        .get(i)
                        .ok_or_else(|| format!("store buffer {i} out of range"))?;
                    let access = b.get("access").and_then(Value::as_str).unwrap_or("");
                    if access == "read" {
                        return Err(format!("store into read-only input buffer {i}"));
                    }
                    if b.get("partial_write").and_then(Value::as_bool) == Some(true) {
                        let idx = op.get("index").ok_or_else(|| {
                            format!("partial_write buffer {i} store missing index")
                        })?;
                        if index_has_indirect_value(idx) {
                            return Err(format!(
                                "indirect store index on partial_write buffer {i} unsupported"
                            ));
                        }
                        match pw_index[i] {
                            None => pw_index[i] = Some(idx),
                            Some(prev) if prev != idx => {
                                return Err(format!(
                                    "multiple distinct store index expressions on partial_write buffer {i} unsupported"
                                ));
                            }
                            Some(_) => {}
                        }
                    }
                    if access == "read_write" {
                        let idx = op
                            .get("index")
                            .ok_or_else(|| format!("read_write buffer {i} store missing index"))?;
                        if index_has_indirect_value(idx) {
                            return Err(format!(
                                "indirect store index on read_write buffer {i} unsupported"
                            ));
                        }
                        match rw_index[i] {
                            None => rw_index[i] = Some(idx),
                            Some(prev) if prev != idx => {
                                return Err(format!(
                                    "mismatched load/store index expressions on read_write buffer {i}"
                                ));
                            }
                            Some(_) => {}
                        }
                    }
                    write_counts[i] += 1;
                }
                _ => {}
            }
            if let Some(body) = op.get("body").and_then(Value::as_array) {
                walk(body, allow_store, buffers, rw_index, pw_index, write_counts)?;
            }
        }
        Ok(())
    }

    walk(
        prologue_ops,
        false,
        buffers,
        &mut rw_index,
        &mut pw_index,
        &mut write_counts,
    )?;
    walk(
        epilogue_ops,
        true,
        buffers,
        &mut rw_index,
        &mut pw_index,
        &mut write_counts,
    )?;

    let mut any_writable = false;
    for (i, b) in buffers.iter().enumerate() {
        let access = b.get("access").and_then(Value::as_str).unwrap_or("");
        if access != "read" {
            any_writable = true;
            if write_counts[i] == 0 {
                return Err(format!(
                    "writable buffer {i} ({access}) has no store in epilogue"
                ));
            }
        }
    }
    if !any_writable {
        return Err("descriptor writes no buffer".into());
    }
    Ok(())
}

fn index_has_indirect_value(tree: &Value) -> bool {
    let Some(obj) = tree.as_object() else {
        return false;
    };
    if obj.get("op").and_then(Value::as_str) == Some("value") {
        return true;
    }
    obj.get("args")
        .and_then(Value::as_array)
        .is_some_and(|args| args.iter().any(index_has_indirect_value))
}

pub(crate) fn validate_buffer_ownership(
    buffers: &[Value],
    prologue_ops: &[Value],
    epilogue_ops: &[Value],
) -> Result<(), String> {
    let n = buffers.len();
    let mut rw_index: Vec<Option<&Value>> = vec![None; n];
    let mut pw_index: Vec<Option<&Value>> = vec![None; n];
    let mut write_counts: Vec<usize> = vec![0; n];

    fn walk<'a>(
        ops: &'a [Value],
        allow_store: bool,
        buffers: &[Value],
        rw_index: &mut [Option<&'a Value>],
        pw_index: &mut [Option<&'a Value>],
        write_counts: &mut [usize],
    ) -> Result<(), String> {
        for op in ops {
            let name = op.get("op").and_then(Value::as_str).unwrap_or("");
            match name {
                "load" => {
                    let i = op
                        .get("buffer")
                        .and_then(Value::as_u64)
                        .ok_or("load missing buffer index")? as usize;
                    let b = buffers
                        .get(i)
                        .ok_or_else(|| format!("load buffer {i} out of range"))?;
                    let access = b.get("access").and_then(Value::as_str).unwrap_or("");
                    if access == "write" {
                        return Err(format!("load from write-only buffer {i}"));
                    }
                    if access == "read_write" {
                        let idx = op
                            .get("index")
                            .ok_or_else(|| format!("read_write buffer {i} load missing index"))?;
                        if index_has_indirect_value(idx) {
                            return Err(format!(
                                "indirect load index on read_write buffer {i} unsupported"
                            ));
                        }
                        match rw_index[i] {
                            None => rw_index[i] = Some(idx),
                            Some(prev) if prev != idx => {
                                return Err(format!(
                                    "mismatched load/store index expressions on read_write buffer {i}"
                                ));
                            }
                            Some(_) => {}
                        }
                    }
                }
                "store" => {
                    if !allow_store {
                        return Err(
                            "store inside scan/sort prologue is unsupported".into(),
                        );
                    }
                    let i = op
                        .get("buffer")
                        .and_then(Value::as_u64)
                        .ok_or("store missing buffer index")? as usize;
                    let b = buffers
                        .get(i)
                        .ok_or_else(|| format!("store buffer {i} out of range"))?;
                    let access = b.get("access").and_then(Value::as_str).unwrap_or("");
                    if access == "read" {
                        return Err(format!("store into read-only input buffer {i}"));
                    }
                    if b.get("partial_write").and_then(Value::as_bool) == Some(true) {
                        let idx = op.get("index").ok_or_else(|| {
                            format!("partial_write buffer {i} store missing index")
                        })?;
                        if index_has_indirect_value(idx) {
                            return Err(format!(
                                "indirect store index on partial_write buffer {i} unsupported"
                            ));
                        }
                        match pw_index[i] {
                            None => pw_index[i] = Some(idx),
                            Some(prev) if prev != idx => {
                                return Err(format!(
                                    "multiple distinct store index expressions on partial_write buffer {i} unsupported"
                                ));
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
                                "indirect store index on read_write buffer {i} unsupported"
                            ));
                        }
                        match rw_index[i] {
                            None => rw_index[i] = Some(idx),
                            Some(prev) if prev != idx => {
                                return Err(format!(
                                    "mismatched load/store index expressions on read_write buffer {i}"
                                ));
                            }
                            Some(_) => {}
                        }
                    }
                    write_counts[i] += 1;
                }
                _ => {}
            }
            if let Some(body) = op.get("body").and_then(Value::as_array) {
                walk(body, allow_store, buffers, rw_index, pw_index, write_counts)?;
            }
        }
        Ok(())
    }

    walk(
        prologue_ops,
        false,
        buffers,
        &mut rw_index,
        &mut pw_index,
        &mut write_counts,
    )?;
    walk(
        epilogue_ops,
        true,
        buffers,
        &mut rw_index,
        &mut pw_index,
        &mut write_counts,
    )?;

    let mut any_writable = false;
    for (i, b) in buffers.iter().enumerate() {
        let access = b.get("access").and_then(Value::as_str).unwrap_or("");
        if access != "read" {
            any_writable = true;
            if write_counts[i] == 0 {
                return Err(format!(
                    "writable buffer {i} ({access}) has no store in epilogue"
                ));
            }
        }
    }
    if !any_writable {
        return Err("descriptor writes no buffer".into());
    }
    Ok(())
}

fn validate_outer_op(op: &Value) -> Result<(), String> {
    let name = op["op"].as_str().ok_or("op missing 'op' name")?;
    if matches!(
        name,
        "scan"
            | "sort"
            | "reduction"
            | "reduction_component"
            | "atomic_add"
            | "rand"
            | "randn"
            | "randint64"
            | "bucketize"
    ) {
        return Err(format!("op {name:?} is unsupported inside a scan kernel"));
    }
    if let Some(body) = op.get("body").and_then(Value::as_array) {
        for sub in body {
            validate_outer_op(sub)?;
        }
    }
    Ok(())
}

fn validate_pure_combine_op(op: &Value) -> Result<(), String> {
    let name = op["op"].as_str().ok_or("combine op missing 'op' name")?;
    if matches!(
        name,
        "load"
            | "store"
            | "atomic_add"
            | "rand"
            | "randn"
            | "randint64"
            | "bucketize"
            | "indirect"
            | "reduction"
            | "reduction_component"
            | "scan"
            | "sort"
            | "masked"
            | "index_expr"
    ) {
        return Err(format!("impure op {name:?} forbidden in scan combine_fn"));
    }
    if op.get("buffer").is_some() || op.get("buffer_name").is_some() {
        return Err("buffer reference forbidden in scan combine_fn".into());
    }
    if let Some(idx) = op.get("index")
        && !idx.is_null()
    {
        return Err("index expression forbidden in scan combine_fn".into());
    }
    if let Some(body) = op.get("body").and_then(Value::as_array) {
        for sub in body {
            validate_pure_combine_op(sub)?;
        }
    }
    Ok(())
}

fn collect_index_value_uses(tree: &Value, out: &mut HashSet<String>) {
    let Some(obj) = tree.as_object() else {
        return;
    };
    if obj.get("op").and_then(Value::as_str) == Some("value")
        && let Some(id) = obj.get("id").and_then(Value::as_str)
    {
        out.insert(id.to_owned());
    }
    if let Some(args) = obj.get("args").and_then(Value::as_array) {
        for arg in args {
            collect_index_value_uses(arg, out);
        }
    }
}

fn collect_op_value_uses(op: &Value, out: &mut HashSet<String>) {
    if let Some(args) = op.get("args").and_then(Value::as_array) {
        for arg in args {
            if let Some(id) = arg.as_str() {
                out.insert(id.to_owned());
            }
        }
    }
    if let Some(mask) = op.get("mask").and_then(Value::as_str) {
        out.insert(mask.to_owned());
    }
    if let Some(res) = op.get("result").and_then(Value::as_str) {
        out.insert(res.to_owned());
    }
    if let Some(idx) = op.get("index") {
        collect_index_value_uses(idx, out);
    }
    if let Some(body) = op.get("body").and_then(Value::as_array) {
        for sub in body {
            collect_op_value_uses(sub, out);
        }
    }
}
