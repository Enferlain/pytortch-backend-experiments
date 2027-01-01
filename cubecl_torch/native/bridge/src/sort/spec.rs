//! Sort descriptor parser and prologue/epilogue live-carry analysis.

use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl_torch_compiler::replay;
use cubek_sort::SortProblem;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

/// Comptime-hashable sort specification embedded in [`super::program::RecordedSortArg`].
#[derive(Clone, Debug, Eq)]
pub struct SortSpec {
    pub spec_hash: u64,
    pub prologue_ops_json: String,
    pub epilogue_ops_json: String,
    pub val_input_id: String,
    pub idx_input_id: String,
    pub val_output_id: String,
    pub idx_output_id: String,
    pub val_elem: ElemType,
    pub idx_elem: ElemType,
    pub carry_ids: Vec<String>,
    pub carry_elems: Vec<ElemType>,
    pub buffer_slots: Vec<usize>,
    pub total_buffers: usize,
    pub num_scalars: usize,
}

impl PartialEq for SortSpec {
    fn eq(&self, other: &Self) -> bool {
        self.spec_hash == other.spec_hash
            && self.prologue_ops_json == other.prologue_ops_json
            && self.epilogue_ops_json == other.epilogue_ops_json
            && self.val_input_id == other.val_input_id
            && self.idx_input_id == other.idx_input_id
            && self.val_output_id == other.val_output_id
            && self.idx_output_id == other.idx_output_id
            && self.val_elem == other.val_elem
            && self.idx_elem == other.idx_elem
            && self.carry_ids == other.carry_ids
            && self.carry_elems == other.carry_elems
            && self.buffer_slots == other.buffer_slots
            && self.total_buffers == other.total_buffers
            && self.num_scalars == other.num_scalars
    }
}

impl Hash for SortSpec {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.spec_hash.hash(state);
    }
}

/// Parsed and validated sort descriptor cached by descriptor JSON string.
pub struct ParsedSort {
    pub spec: Arc<SortSpec>,
    pub elems: Vec<ElemType>,
    pub writables: Vec<bool>,
    pub value_bytes: usize,
    pub index_bytes: usize,
    pub stable: bool,
    pub descending: bool,
    pub num_scalars: usize,
}

impl ParsedSort {
    pub fn problem(&self, outer_numel: usize, sort_extent: usize) -> SortProblem {
        SortProblem {
            outer_numel,
            sort_extent,
            value_bytes: self.value_bytes,
            index_bytes: self.index_bytes,
            stable: self.stable,
            descending: self.descending,
        }
    }

    pub fn parse(desc: &Value) -> Result<Self, String> {
        let buffers = desc["buffers"]
            .as_array()
            .ok_or("sort descriptor missing buffers array")?;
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
            .ok_or("sort descriptor missing scalars array")?;
        let num_scalars = scalars.len();

        let ops = desc["ops"]
            .as_array()
            .ok_or("sort descriptor missing ops array")?;
        if ops.is_empty() {
            return Err("sort descriptor ops cannot be empty".into());
        }

        // Locate the single top-level `sort` op and forbid nested/disallowed ops.
        let mut sort_pos: Option<usize> = None;
        for (idx, op) in ops.iter().enumerate() {
            let name = op["op"].as_str().ok_or("op missing 'op' name")?;
            if name == "sort" {
                if sort_pos.is_some() {
                    return Err("multiple sort ops in one kernel are unsupported".into());
                }
                sort_pos = Some(idx);
            } else if is_disallowed_sort_op(name) {
                return Err(format!("op {name:?} is unsupported inside sort kernel"));
            }
        }
        let sort_pos = sort_pos.ok_or("sort descriptor missing 'sort' op")?;
        let sort_op = &ops[sort_pos];
        let prologue_ops = &ops[..sort_pos];
        let epilogue_ops = &ops[sort_pos + 1..];

        // Forbid nested sort/scan/reduction inside masked subblocks.
        for op in prologue_ops.iter().chain(epilogue_ops.iter()) {
            check_no_nested_sort(op)?;
        }

        // Enforce write-safety & buffer-ownership contracts (no prologue stores,
        // no stores to read-only inputs, no loads from write-only outputs, exact
        // read_write / partial_write index compatibility).
        crate::scan::validate_buffer_ownership(buffers, prologue_ops, epilogue_ops)?;

        let dtypes = sort_op["dtypes"]
            .as_array()
            .ok_or("sort op missing dtypes")?;
        let args = sort_op["args"].as_array().ok_or("sort op missing args")?;
        let output_ids = sort_op["output_ids"]
            .as_array()
            .ok_or("sort op missing output_ids")?;
        if dtypes.len() != 2 || args.len() != 2 || output_ids.len() != 2 {
            return Err(format!(
                "sort op requires (value, index) pair (arity 2), got dtypes={} args={} outputs={}",
                dtypes.len(),
                args.len(),
                output_ids.len()
            ));
        }

        let val_dt = dtypes[0]
            .as_str()
            .ok_or("sort value dtype must be string")?;
        let idx_dt = dtypes[1]
            .as_str()
            .ok_or("sort index dtype must be string")?;
        let val_elem = replay::elem(val_dt).map_err(|e| format!("sort value dtype: {e}"))?;
        if !is_supported_sort_value_elem(val_elem) {
            return Err(format!("unsupported sort value dtype {val_elem:?}"));
        }
        let idx_elem = replay::elem(idx_dt).map_err(|e| format!("sort index dtype: {e}"))?;
        if !matches!(idx_elem, ElemType::Int(_) | ElemType::UInt(_)) {
            return Err(format!(
                "sort index dtype must be integer, got {idx_elem:?}"
            ));
        }
        let value_bytes = val_elem.size();
        let index_bytes = idx_elem.size();

        let val_input_id = args[0]
            .as_str()
            .ok_or("sort args[0] must be string")?
            .to_owned();
        let idx_input_id = args[1]
            .as_str()
            .ok_or("sort args[1] must be string")?
            .to_owned();
        let val_output_id = output_ids[0]
            .as_str()
            .ok_or("sort output_ids[0] must be string")?
            .to_owned();
        let idx_output_id = output_ids[1]
            .as_str()
            .ok_or("sort output_ids[1] must be string")?
            .to_owned();

        let stable = sort_op
            .get("stable")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let descending = sort_op
            .get("descending")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        // Identify prologue SSA values referenced by the epilogue (`carry_ids`).
        let mut prologue_defs: HashMap<String, ElemType> = HashMap::new();
        for op in prologue_ops {
            if let Some(id) = op.get("id").and_then(Value::as_str)
                && let Some(dt) = op.get("dtype").and_then(Value::as_str)
                && let Ok(el) = replay::elem(dt)
            {
                prologue_defs.insert(id.to_owned(), el);
            }
        }
        let mut epilogue_uses: HashSet<String> = HashSet::new();
        for op in epilogue_ops {
            collect_op_value_uses(op, &mut epilogue_uses);
        }
        let mut carry_ids = Vec::new();
        let mut carry_elems = Vec::new();
        for op in prologue_ops {
            if let Some(id) = op.get("id").and_then(Value::as_str)
                && epilogue_uses.contains(id)
                && id != val_output_id
                && id != idx_output_id
                && let Some(&el) = prologue_defs.get(id)
            {
                carry_ids.push(id.to_owned());
                carry_elems.push(el);
            }
        }

        let bound_prologue = replay::bind_reduction(prologue_ops, num_scalars);
        let bound_epilogue = replay::bind_reduction(epilogue_ops, num_scalars);
        let prologue_ops_json = serde_json::to_string(&bound_prologue)
            .map_err(|e| format!("serialize prologue: {e}"))?;
        let epilogue_ops_json = serde_json::to_string(&bound_epilogue)
            .map_err(|e| format!("serialize epilogue: {e}"))?;

        let buffer_slots: Vec<usize> = (0..buffers.len()).collect();
        let total_buffers = buffers.len();
        let mut hasher = DefaultHasher::new();
        prologue_ops_json.hash(&mut hasher);
        epilogue_ops_json.hash(&mut hasher);
        val_input_id.hash(&mut hasher);
        idx_input_id.hash(&mut hasher);
        val_output_id.hash(&mut hasher);
        idx_output_id.hash(&mut hasher);
        val_elem.hash(&mut hasher);
        idx_elem.hash(&mut hasher);
        carry_ids.hash(&mut hasher);
        carry_elems.hash(&mut hasher);
        buffer_slots.hash(&mut hasher);
        total_buffers.hash(&mut hasher);
        num_scalars.hash(&mut hasher);
        let spec_hash = hasher.finish();

        let spec = Arc::new(SortSpec {
            spec_hash,
            prologue_ops_json,
            epilogue_ops_json,
            val_input_id,
            idx_input_id,
            val_output_id,
            idx_output_id,
            val_elem,
            idx_elem,
            carry_ids,
            carry_elems,
            buffer_slots,
            total_buffers,
            num_scalars,
        });

        Ok(Self {
            spec,
            elems,
            writables,
            value_bytes,
            index_bytes,
            stable,
            descending,
            num_scalars,
        })
    }
}

fn is_disallowed_sort_op(name: &str) -> bool {
    matches!(
        name,
        "sort"
            | "scan"
            | "reduction"
            | "reduction_component"
            | "atomic_add"
            | "rand"
            | "randn"
            | "randint64"
            | "bucketize"
    )
}

fn is_supported_sort_value_elem(elem: ElemType) -> bool {
    matches!(
        elem,
        ElemType::Bool
            | ElemType::UInt(UIntKind::U8 | UIntKind::U16 | UIntKind::U32 | UIntKind::U64)
            | ElemType::Int(IntKind::I8 | IntKind::I16 | IntKind::I32 | IntKind::I64)
            | ElemType::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64)
    )
}

fn check_no_nested_sort(op: &Value) -> Result<(), String> {
    if let Some(body) = op.get("body").and_then(Value::as_array) {
        for sub in body {
            let name = sub.get("op").and_then(Value::as_str).unwrap_or("");
            if is_disallowed_sort_op(name) {
                return Err(format!(
                    "nested op {name:?} inside masked subblock of sort kernel is unsupported"
                ));
            }
            check_no_nested_sort(sub)?;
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
