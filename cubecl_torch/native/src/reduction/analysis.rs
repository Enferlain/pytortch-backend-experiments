//! Schema 3 validation and dataflow: binding the reduction coordinate,
//! dependency closures and coordinate/effect queries.
use super::combiner::{AccType, Combiner, CombinerKind};
use crate::effects::validate_reduction_op;
use crate::semantic::{MAX_RANK, check_buffers, check_index};
use cubecl_core::ir::pliron::value::Value as IrValue;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
type Error = Box<dyn std::error::Error>;

// Physical coordinates are bound only here. A semantic reduction coordinate is
// mapped to an extra emitter value slot, never to a runtime metadata argument.
pub(crate) fn bind_coordinate(v: &Value, slot: usize) -> Value {
    if v["op"] == "reduction" && v.get("dtype").is_none() {
        return json!({"op":"scalar", "slot":slot});
    }
    match v {
        Value::Array(a) => Value::Array(a.iter().map(|x| bind_coordinate(x, slot)).collect()),
        Value::Object(o) => Value::Object(
            o.iter()
                .map(|(k, v)| (k.clone(), bind_coordinate(v, slot)))
                .collect(),
        ),
        _ => v.clone(),
    }
}

/// Extracts every `"value"` SSA id referenced inside an index or predicate AST.
pub(crate) fn index_value_ids(v: &Value) -> Vec<&str> {
    fn walk<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
        if v["op"] == "value" {
            if let Some(id) = v["id"].as_str() {
                out.push(id);
            }
            return;
        }
        if let Some(args) = v["args"].as_array() {
            for arg in args {
                walk(arg, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(v, &mut out);
    out
}

pub(crate) fn dependencies(
    id: &str,
    ops: &[Value],
    ready: &HashSet<String>,
    needed: &mut HashSet<String>,
) {
    if ready.contains(id) || !needed.insert(id.into()) {
        return;
    }
    if let Some(op) = ops.iter().find(|op| op["id"] == id) {
        for a in op["args"].as_array().unwrap() {
            dependencies(a.as_str().unwrap(), ops, ready, needed);
        }
        if let Some(index) = op.get("index") {
            for value_id in index_value_ids(index) {
                dependencies(value_id, ops, ready, needed);
            }
        }
        if let Some(result) = op["result"].as_str() {
            dependencies(result, ops, ready, needed);
        }
        // Mask bodies may refer to enclosing SSA values. Local body ids are
        // emitted by the shared lazy-region emitter, not extracted from it.
        fn region(v: &Value, ops: &[Value], ready: &HashSet<String>, needed: &mut HashSet<String>) {
            if let Some(a) = v["args"].as_array() {
                for x in a {
                    dependencies(x.as_str().unwrap(), ops, ready, needed);
                }
            }
            if let Some(index) = v.get("index") {
                for value_id in index_value_ids(index) {
                    dependencies(value_id, ops, ready, needed);
                }
            }
            if let Some(result) = v["result"].as_str() {
                dependencies(result, ops, ready, needed);
            }
            if let Some(body) = v["body"].as_array() {
                for x in body {
                    region(x, ops, ready, needed);
                }
            }
        }
        if let Some(body) = op["body"].as_array() {
            for v in body {
                region(v, ops, ready, needed);
            }
        }
    }
}

/// The ops computing `ids`, in descriptor order. Reductions and their
/// components are values in `ready` once reduced, never re-emitted.
pub(crate) fn closure(ids: &[&str], ops: &[Value], ready: &HashMap<String, IrValue>) -> Vec<Value> {
    let mut needed = HashSet::new();
    let ready = ready.keys().cloned().collect();
    for id in ids {
        dependencies(id, ops, &ready, &mut needed);
    }
    ops.iter()
        .filter(|op| {
            !matches!(op["op"].as_str(), Some("reduction" | "reduction_component"))
                && op["id"].as_str().is_some_and(|id| needed.contains(id))
        })
        .cloned()
        .collect()
}

pub(crate) fn operand_ids(op: &Value) -> Vec<&str> {
    op["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a.as_str().unwrap())
        .collect()
}

pub(crate) fn contains_coordinate(v: &Value) -> bool {
    if v["op"] == "reduction" && v.get("dtype").is_none() {
        return true;
    }
    match v {
        Value::Array(a) => a.iter().any(contains_coordinate),
        Value::Object(o) => o.values().any(contains_coordinate),
        _ => false,
    }
}

pub(crate) fn region_has_effect(v: &Value) -> bool {
    if matches!(v["op"].as_str(), Some("store" | "reduction")) && v.get("dtype").is_some() {
        return true;
    }
    v["body"]
        .as_array()
        .is_some_and(|a| a.iter().any(region_has_effect))
}

pub(crate) fn validate_description(d: &Value) -> Result<(), Error> {
    if d["schema"] != 3 || d["index_dtype"] != "int64" {
        return Err("unsupported reduction schema".into());
    }
    let buffers = d["buffers"].as_array().ok_or("buffers missing")?;
    check_buffers(
        buffers,
        d["ops"].as_array().ok_or("operations missing")?,
        true,
    )?;
    if !buffers
        .iter()
        .any(|b| matches!(b["access"].as_str(), Some("read" | "read_write")))
    {
        return Err("a reduction reads at least one buffer".into());
    }
    let defs = d["scalars"]
        .as_array()
        .ok_or("scalar definitions missing")?;
    if defs.len() > 32 {
        return Err("scalar limit".into());
    }
    for (i, v) in defs.iter().enumerate() {
        if !(v["dtype"] == "int64" || v["dtype"] == "float64" && v["positive"] == false)
            || v["id"] != i
            || !v["positive"].is_boolean()
        {
            return Err("scalar schema".into());
        }
    }
    check_index(&d["outer"], defs, false)?;
    check_index(&d["reduction_extent"], defs, false)?;
    if d["numel"] != d["outer"] {
        return Err("outer logical domain mismatch".into());
    }
    for b in buffers {
        if !matches!(
            b["dtype"].as_str(),
            Some(
                "float32"
                    | "float64"
                    | "float16"
                    | "bfloat16"
                    | "bool"
                    | "int8"
                    | "int16"
                    | "int32"
                    | "int64"
                    | "uint8"
            )
        ) {
            return Err("storage contract".into());
        }
        let size = b["size"].as_array().ok_or("size missing")?;
        let stride = b["stride"].as_array().ok_or("stride missing")?;
        if size.len() != stride.len() || size.len() > MAX_RANK {
            return Err("layout rank".into());
        }
        for v in size
            .iter()
            .chain(stride)
            .chain(std::iter::once(&b["offset"]))
        {
            check_index(v, defs, false)?;
        }
    }
    let ops = d["ops"].as_array().ok_or("operations missing")?;
    // Runtime symbols and the private reduction coordinate are distinct even
    // before the physical adapter binds the latter into an emitter argument.
    fn runtime_slots(v: &Value, count: usize) -> Result<(), Error> {
        if v["op"] == "scalar" && v["slot"].as_u64().ok_or("scalar slot")? >= count as u64 {
            return Err(
                "invalid runtime scalar slot; reduction coordinate must be explicit".into(),
            );
        }
        match v {
            Value::Array(a) => {
                for x in a {
                    runtime_slots(x, count)?;
                }
            }
            Value::Object(o) => {
                for x in o.values() {
                    runtime_slots(x, count)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    runtime_slots(&d["ops"], defs.len())?;
    fn indirect_size_invariant(ops: &[Value]) -> Result<(), Error> {
        for op in ops {
            if op["op"] == "indirect" && contains_coordinate(&op["size"]) {
                return Err("indirect size cannot depend on reduction coordinate".into());
            }
            if let Some(body) = op["body"].as_array() {
                indirect_size_invariant(body)?;
            }
        }
        Ok(())
    }
    indirect_size_invariant(ops)?;
    let mut bound = bind_coordinate(&Value::Array(ops.clone()), defs.len())
        .as_array()
        .unwrap()
        .clone();
    let mut extended_defs = defs.clone();
    extended_defs.push(json!({"dtype":"int64","positive":false}));
    let mut reductions = 0;
    let mut combiners = HashMap::new();
    for op in &mut bound {
        if op["op"] == "reduction" {
            reductions += 1;
            let combiner = Combiner::from_descriptor(op)?;
            if !matches!(combiner.arity(), 1..=3) {
                return Err("multi-value reduction accumulators unsupported".into());
            }
            let operands = op["args"].as_array().ok_or("operand list")?.len();
            if op["reduction_type"].as_str() == Some("online_softmax_reduce")
                && !matches!(operands, 1 | 2)
            {
                return Err(format!(
                    "reduction type online_softmax_reduce takes 1 or 2 operand(s), got {operands}"
                )
                .into());
            }
            if operands != combiner.operands() {
                return Err(format!(
                    "reduction type {} takes {} operand(s), got {}",
                    combiner.name(),
                    combiner.operands(),
                    operands
                )
                .into());
            }
            let expected_result_dtype = combiner.result_type().name();
            let valid_storage = |name: Option<&str>| {
                matches!(
                    name,
                    Some(
                        "float32"
                            | "float64"
                            | "float16"
                            | "bfloat16"
                            | "bool"
                            | "int8"
                            | "int16"
                            | "int32"
                            | "int64"
                            | "uint8"
                    )
                )
            };
            let is_float_name = |name: Option<&str>| {
                matches!(name, Some("float32" | "float64" | "float16" | "bfloat16"))
            };
            let source_dtype = op["source_dtype"].as_str();
            let semantic_dtype = op["semantic_dtype"].as_str();
            if op["dtype"] != expected_result_dtype || !valid_storage(source_dtype) {
                return Err("unsupported reduction operator/accumulator".into());
            }
            if !valid_storage(semantic_dtype) {
                return Err("reduction result semantic dtype".into());
            }
            let expected_arg_acc = |src: Option<&str>| -> Option<AccType> {
                match src {
                    Some("float16" | "bfloat16" | "float32") => Some(AccType::F32),
                    Some("float64") => Some(AccType::F64),
                    Some("int8") => Some(AccType::I8),
                    Some("int16") => Some(AccType::I16),
                    Some("int32") => Some(AccType::I32),
                    Some("int64") => Some(AccType::I64),
                    Some("uint8") => Some(AccType::U8),
                    Some("bool") => Some(AccType::Bool),
                    _ => None,
                }
            };
            let domain_ok = match combiner.kind {
                CombinerKind::FMax
                | CombinerKind::WelfordReduce
                | CombinerKind::WelfordCombine
                | CombinerKind::OnlineSoftmaxReduce
                | CombinerKind::OnlineSoftmaxCombine => {
                    is_float_name(source_dtype) && is_float_name(semantic_dtype)
                }
                CombinerKind::Any => source_dtype == Some("bool") && semantic_dtype == Some("bool"),
                CombinerKind::XorSum => {
                    !is_float_name(source_dtype) && !is_float_name(semantic_dtype)
                }
                CombinerKind::ArgMax | CombinerKind::ArgMin => {
                    semantic_dtype == Some("int64")
                        && expected_arg_acc(source_dtype) == Some(combiner.acc)
                }
                CombinerKind::ArgMaxValue
                | CombinerKind::ArgMinValue
                | CombinerKind::ArgMaxWithValue
                | CombinerKind::ArgMinWithValue => {
                    semantic_dtype == source_dtype
                        && expected_arg_acc(source_dtype) == Some(combiner.acc)
                }
                CombinerKind::Sum | CombinerKind::Prod | CombinerKind::Max | CombinerKind::Min => {
                    if combiner.acc.is_float() {
                        is_float_name(semantic_dtype)
                    } else {
                        !is_float_name(semantic_dtype)
                    }
                }
            };
            if !domain_ok {
                return Err("unsupported reduction operator/accumulator".into());
            }
            combiners.insert(
                op["id"].as_str().ok_or("reduction id")?.to_string(),
                (combiner, source_dtype.unwrap().to_string()),
            );
            // Type-check the same SSA edge as a cast to the reduction's output
            // dtype; no IR is built until every scalar op and reduction record
            // is validated. Every operand is checked as an explicit
            // accumulator-dtype conversion below.
            op["op"] = "cast".into();
            op["args"] = json!([op["args"][0]]);
        } else if op["op"] == "reduction_component" {
            // One component of an earlier multi-value reduction, typed by that
            // component's exact type (e.g. value_acc for component 0, int64 for
            // component 1 of argmax_with_value/argmin_with_value).
            let source = op["args"]
                .as_array()
                .filter(|a| a.len() == 1)
                .and_then(|a| a[0].as_str())
                .ok_or("reduction component requires one reduction operand")?;
            let (combiner, source_dtype) = combiners
                .get(source)
                .ok_or("reduction component of an unknown or later reduction")?;
            let index = op["index"].as_u64().ok_or("reduction component index")?;
            let Some(comp_ty) = combiner.component_type(index as usize) else {
                return Err(format!(
                    "reduction type {} has no component {index}",
                    combiner.name()
                )
                .into());
            };
            let comp_name = comp_ty.name();
            let sem_dtype = op["semantic_dtype"].as_str();
            let sem_ok = if combiner.is_arg() && index == 0 {
                // Value component must carry the exact semantic dtype of its
                // source reduction (e.g. bfloat16 computed in float32, or
                // float64 computed in float64).
                sem_dtype == Some(source_dtype.as_str())
            } else {
                sem_dtype == Some(comp_name)
            };
            if op["dtype"] != comp_name || !sem_ok {
                return Err("reduction component dtype".into());
            }
            op["op"] = "cast".into();
        } else if op["op"] == "store"
            && !matches!(op["iteration_scope"].as_str(), Some("outer" | "reduction"))
        {
            return Err("store iteration scope missing".into());
        }
        if let Some(body) = op["body"].as_array()
            && body.iter().any(region_has_effect)
        {
            return Err("masked reduction/effect unsupported".into());
        }
    }
    if !(1..=4).contains(&reductions) {
        return Err("one to four reductions per cooperative schedule required".into());
    }
    let mut types = HashMap::new();
    let mut checked = HashSet::new();
    for (original, bound_op) in ops.iter().zip(&bound) {
        if original["op"] == "reduction" {
            let acc = original["accumulator_dtype"]
                .as_str()
                .ok_or("reduction accumulator dtype missing")?;
            for argument in original["args"].as_array().ok_or("operand list")? {
                let argument = argument.as_str().ok_or("reduction operand missing")?;
                if types.get(argument).map(String::as_str) != Some(acc) {
                    return Err(
                        format!("reduction requires explicit {acc} input conversion").into(),
                    );
                }
            }
        }
        validate_reduction_op(bound_op, buffers, &extended_defs, &mut types, &mut checked)?;
    }
    let reduced_ids: HashSet<_> = ops
        .iter()
        .filter(|op| matches!(op["op"].as_str(), Some("reduction" | "reduction_component")))
        .map(|op| op["id"].as_str().unwrap().to_string())
        .collect();
    for store in ops
        .iter()
        .filter(|op| op["op"] == "store" && op["iteration_scope"] == "outer")
    {
        let mut needed = HashSet::new();
        dependencies(
            store["args"][0].as_str().unwrap(),
            ops,
            &reduced_ids,
            &mut needed,
        );
        for value_id in index_value_ids(&store["index"]) {
            dependencies(value_id, ops, &reduced_ids, &mut needed);
        }
        if contains_coordinate(&store["index"])
            || ops.iter().any(|op| {
                op["id"].as_str().is_some_and(|id| needed.contains(id)) && contains_coordinate(op)
            })
        {
            return Err("outer store depends on a varying reduction coordinate".into());
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixture's bf16 row sum: load, cast, reduce, round, store.
    fn sum_descriptor() -> Value {
        json!({"schema": 3, "index_dtype": "int64",
            "buffers": [
                {"access": "read", "dtype": "bfloat16", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 1}, {"op": "scalar", "slot": 0}],
                 "stride": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 1}]},
                {"access": "write", "dtype": "bfloat16", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}],
            "numel": {"op": "scalar", "slot": 0}, "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [{"dtype": "int64", "id": 0, "positive": true},
                        {"dtype": "int64", "id": 1, "positive": true}],
            "ops": [
                {"op": "load", "id": "tmp0", "args": [], "buffer": 0, "dtype": "bfloat16",
                 "semantic_dtype": "bfloat16",
                 "index": {"op": "add", "args": [{"op": "linear"}, {"op": "mul",
                     "args": [{"op": "reduction"}, {"op": "scalar", "slot": 0}]}]}},
                {"op": "cast", "id": "tmp1", "args": ["tmp0"], "dtype": "float32",
                 "semantic_dtype": "bfloat16"},
                {"op": "reduction", "id": "tmp2", "args": ["tmp1"], "dtype": "float32",
                 "semantic_dtype": "bfloat16", "source_dtype": "bfloat16",
                 "accumulator_dtype": "float32", "reduction_type": "sum"},
                {"op": "cast", "id": "tmp3", "args": ["tmp2"], "dtype": "bfloat16",
                 "semantic_dtype": "bfloat16"},
                {"op": "store", "args": ["tmp3"], "buffer": 1, "dtype": "bfloat16",
                 "semantic_dtype": "bfloat16", "index": {"op": "linear"},
                 "iteration_scope": "outer"}]})
    }

    #[test]
    fn sum_descriptor_is_valid() {
        validate_description(&sum_descriptor()).unwrap();
    }

    #[test]
    fn reduction_operand_count_follows_its_type() {
        let mut d = sum_descriptor();
        d["ops"][2]["args"] = json!(["tmp1", "tmp1"]);
        let error = validate_description(&d).unwrap_err().to_string();
        assert_eq!(error, "reduction type sum takes 1 operand(s), got 2");
        d["ops"][2]["args"] = json!([]);
        let error = validate_description(&d).unwrap_err().to_string();
        assert_eq!(error, "reduction type sum takes 1 operand(s), got 0");
    }

    #[test]
    fn single_value_reductions_have_no_components() {
        let component = |args: Value, index: u64| {
            let mut d = sum_descriptor();
            let ops = d["ops"].as_array_mut().unwrap();
            ops.insert(
                3,
                json!({"op": "reduction_component", "id": "tmp9", "args": args,
                "index": index, "dtype": "float32", "semantic_dtype": "float32"}),
            );
            validate_description(&d).unwrap_err().to_string()
        };
        assert_eq!(
            component(json!(["tmp2"]), 0),
            "reduction type sum has no component 0"
        );
        assert_eq!(
            component(json!(["tmp1"]), 0),
            "reduction component of an unknown or later reduction"
        );
        assert_eq!(
            component(json!(["tmp2", "tmp2"]), 0),
            "reduction component requires one reduction operand"
        );
    }

    #[test]
    fn reduction_rejects_fp8_buffers_and_transient_fp8_values() {
        // FP8 storage buffer rejected.
        let mut fp8_buf = sum_descriptor();
        fp8_buf["buffers"][0]["dtype"] = json!("float8_e4m3fn");
        assert!(validate_description(&fp8_buf).is_err());

        // Top-level transient FP8 SSA value (f32 -> e4m3fn -> f32) with non-FP8 buffers rejected.
        let mut transient = sum_descriptor();
        let ops = transient["ops"].as_array_mut().unwrap();
        ops.insert(
            2,
            json!({"op": "cast", "id": "fp8_tmp", "args": ["tmp1"], "dtype": "float8_e4m3fn",
                   "semantic_dtype": "float8_e4m3fn", "overflow": "saturate_finite"}),
        );
        ops.insert(
            3,
            json!({"op": "cast", "id": "fp8_back", "args": ["fp8_tmp"], "dtype": "float32",
                   "semantic_dtype": "float32"}),
        );
        ops[4]["args"] = json!(["fp8_back"]);
        assert!(validate_description(&transient).is_err());

        // Nested transient FP8 SSA value inside a masked body rejected.
        let mut masked_transient = sum_descriptor();
        let ops = masked_transient["ops"].as_array_mut().unwrap();
        ops.insert(
            2,
            json!({"op": "constant", "id": "pred", "args": [], "dtype": "bool",
                   "semantic_dtype": "bool", "value": true}),
        );
        ops.insert(
            3,
            json!({"op": "masked", "id": "masked_out", "args": ["pred"], "dtype": "float32",
            "semantic_dtype": "float32", "other": 0.0, "result": "inner_f32",
            "body": [
                {"op": "cast", "id": "inner_fp8", "args": ["tmp1"], "dtype": "float8_e5m2",
                 "semantic_dtype": "float8_e5m2", "overflow": "overflow_to_inf"},
                {"op": "cast", "id": "inner_f32", "args": ["inner_fp8"], "dtype": "float32",
                 "semantic_dtype": "float32"},
            ]}),
        );
        ops[4]["args"] = json!(["masked_out"]);
        assert!(validate_description(&masked_transient).is_err());
    }

    #[test]
    fn integer_bool_prod_any_xor_validation_and_malformed_rejection() {
        let make = |rtype: &str, src: &str, acc: &str, sem: &str| {
            let mut d = sum_descriptor();
            d["buffers"][0]["dtype"] = json!(src);
            d["buffers"][1]["dtype"] = json!(sem);
            let mut ops = vec![json!({
                "op": "load", "id": "tmp0", "args": [], "buffer": 0, "dtype": src,
                "semantic_dtype": src,
                "index": {"op": "add", "args": [{"op": "linear"}, {"op": "mul",
                    "args": [{"op": "reduction"}, {"op": "scalar", "slot": 0}]}]}
            })];
            let red_in = if src != acc {
                ops.push(json!({
                    "op": "cast", "id": "tmp1", "args": ["tmp0"], "dtype": acc,
                    "semantic_dtype": src
                }));
                "tmp1"
            } else {
                "tmp0"
            };
            ops.push(json!({
                "op": "reduction", "id": "tmp2", "args": [red_in], "dtype": acc,
                "semantic_dtype": sem, "source_dtype": src,
                "accumulator_dtype": acc, "reduction_type": rtype
            }));
            let store_in = if acc != sem {
                ops.push(json!({
                    "op": "cast", "id": "tmp3", "args": ["tmp2"], "dtype": sem,
                    "semantic_dtype": sem
                }));
                "tmp3"
            } else {
                "tmp2"
            };
            ops.push(json!({
                "op": "store", "args": [store_in], "buffer": 1, "dtype": sem,
                "semantic_dtype": sem, "index": {"op": "linear"},
                "iteration_scope": "outer"
            }));
            d["ops"] = Value::Array(ops);
            d
        };

        for (rtype, src, acc, sem) in [
            ("sum", "int8", "int8", "int8"),
            ("sum", "int8", "int64", "int64"),
            ("sum", "bool", "int64", "int64"),
            ("sum", "bool", "bool", "bool"),
            ("max", "int16", "int16", "int16"),
            ("min", "uint8", "uint8", "uint8"),
            ("max", "bool", "bool", "bool"),
            ("min", "bool", "bool", "bool"),
            ("prod", "float32", "float32", "float32"),
            ("prod", "float64", "float64", "float64"),
            ("prod", "bfloat16", "float32", "bfloat16"),
            ("prod", "int32", "int32", "int32"),
            ("prod", "int64", "int64", "int64"),
            ("prod", "bool", "bool", "bool"),
            ("any", "bool", "bool", "bool"),
            ("xor_sum", "int8", "int8", "int8"),
            ("xor_sum", "int64", "int64", "int64"),
            ("xor_sum", "uint8", "uint8", "uint8"),
            ("xor_sum", "bool", "bool", "bool"),
        ] {
            validate_description(&make(rtype, src, acc, sem))
                .unwrap_or_else(|e| panic!("expected valid {rtype}/{src}/{acc}/{sem}: {e}"));
        }

        // Malformed combinations must be rejected.
        for (rtype, src, acc, sem) in [
            ("xor_sum", "float32", "float32", "float32"),
            ("xor_sum", "float32", "int32", "int32"),
            ("any", "int32", "int32", "int32"),
            ("any", "int32", "bool", "bool"),
            ("welford_reduce", "int32", "int32", "int32"),
            ("welford_reduce", "int32", "float32", "float32"),
            ("sum", "float32", "int64", "float32"),
            ("prod", "int32", "float32", "int32"),
        ] {
            assert!(
                validate_description(&make(rtype, src, acc, sem)).is_err(),
                "expected rejection for {rtype}/{src}/{acc}/{sem}"
            );
        }
    }

    #[test]
    fn arg_reductions_and_heterogeneous_components_validate_and_reject_malformed() {
        let make_arg = |rtype: &str, src: &str, acc: &str, out_dtype: &str, sem: &str| {
            let mut d = sum_descriptor();
            d["buffers"][0]["dtype"] = json!(src);
            d["buffers"][1]["dtype"] = json!(out_dtype);
            let mut ops = vec![json!({
                "op": "load", "id": "tmp0", "args": [], "buffer": 0, "dtype": src,
                "semantic_dtype": src,
                "index": {"op": "add", "args": [{"op": "linear"}, {"op": "mul",
                    "args": [{"op": "reduction"}, {"op": "scalar", "slot": 0}]}]}
            })];
            let red_in = if src != acc {
                ops.push(json!({
                    "op": "cast", "id": "tmp1", "args": ["tmp0"], "dtype": acc,
                    "semantic_dtype": src
                }));
                "tmp1"
            } else {
                "tmp0"
            };
            ops.push(json!({
                "op": "reduction", "id": "tmp2", "args": [red_in], "dtype": out_dtype,
                "semantic_dtype": sem, "source_dtype": src,
                "accumulator_dtype": acc, "reduction_type": rtype
            }));
            ops.push(json!({
                "op": "store", "args": ["tmp2"], "buffer": 1, "dtype": out_dtype,
                "semantic_dtype": sem, "index": {"op": "linear"},
                "iteration_scope": "outer"
            }));
            d["ops"] = Value::Array(ops);
            d
        };

        for (rtype, src, acc, out_dt, sem) in [
            ("argmax", "float32", "float32", "int64", "int64"),
            ("argmin", "bfloat16", "float32", "int64", "int64"),
            ("argmax", "float64", "float64", "int64", "int64"),
            ("argmin", "int8", "int8", "int64", "int64"),
            ("argmax", "uint8", "uint8", "int64", "int64"),
            ("argmin", "bool", "bool", "int64", "int64"),
            ("argmax_value", "float32", "float32", "float32", "float32"),
            ("argmin_value", "int32", "int32", "int32", "int32"),
        ] {
            validate_description(&make_arg(rtype, src, acc, out_dt, sem))
                .unwrap_or_else(|e| panic!("expected valid {rtype}/{src}/{acc}: {e}"));
        }

        // argmax_with_value heterogeneous components: 0 -> acc (float32, semantic bfloat16), 1 -> int64.
        let mut with_val = sum_descriptor();
        with_val["buffers"].as_array_mut().unwrap().push(json!({
            "access": "write", "dtype": "int64", "offset": {"op": "constant", "value": 0},
            "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]
        }));
        with_val["ops"] = json!([
            {"op": "load", "id": "x0", "args": [], "buffer": 0, "dtype": "bfloat16",
             "semantic_dtype": "bfloat16",
             "index": {"op": "add", "args": [{"op": "linear"}, {"op": "mul",
                 "args": [{"op": "reduction"}, {"op": "scalar", "slot": 0}]}]}},
            {"op": "cast", "id": "x1", "args": ["x0"], "dtype": "float32",
             "semantic_dtype": "bfloat16"},
            {"op": "reduction", "id": "r", "args": ["x1"], "dtype": "float32",
             "semantic_dtype": "bfloat16", "source_dtype": "bfloat16",
             "accumulator_dtype": "float32", "reduction_type": "argmax_with_value"},
            {"op": "reduction_component", "id": "v", "args": ["r"], "index": 0,
             "dtype": "float32", "semantic_dtype": "bfloat16"},
            {"op": "reduction_component", "id": "idx", "args": ["r"], "index": 1,
             "dtype": "int64", "semantic_dtype": "int64"},
            {"op": "cast", "id": "v_bf16", "args": ["v"], "dtype": "bfloat16",
             "semantic_dtype": "bfloat16"},
            {"op": "store", "args": ["v_bf16"], "buffer": 1, "dtype": "bfloat16",
             "semantic_dtype": "bfloat16", "index": {"op": "linear"}, "iteration_scope": "outer"},
            {"op": "store", "args": ["idx"], "buffer": 2, "dtype": "int64",
             "semantic_dtype": "int64", "index": {"op": "linear"}, "iteration_scope": "outer"}
        ]);
        validate_description(&with_val).unwrap();

        // Wrong component dtype for index 1 (float32 instead of int64) must fail.
        let mut bad_comp = with_val.clone();
        bad_comp["ops"][4]["dtype"] = json!("float32");
        bad_comp["ops"][4]["semantic_dtype"] = json!("float32");
        assert!(validate_description(&bad_comp).is_err());

        // Component index 2 on argmax_with_value must fail.
        let mut bad_idx = with_val.clone();
        bad_idx["ops"][4]["index"] = json!(2);
        assert!(validate_description(&bad_idx).is_err());

        // argmax cannot have reduction_component projections.
        let mut bad_argmax_comp = make_arg("argmax", "float32", "float32", "int64", "int64");
        bad_argmax_comp["ops"].as_array_mut().unwrap().insert(
            2,
            json!({"op": "reduction_component", "id": "c", "args": ["tmp2"], "index": 0,
                   "dtype": "float32", "semantic_dtype": "float32"}),
        );
        assert!(validate_description(&bad_argmax_comp).is_err());

        // argmax with non-int64 output dtype must fail.
        assert!(
            validate_description(&make_arg(
                "argmax", "float32", "float32", "float32", "float32"
            ))
            .is_err()
        );

        // Review 3/5 F01: lossy or mismatched source -> value-accumulator mappings must fail.
        for (rtype, src, acc, out_dt, sem) in [
            ("argmax", "float64", "float32", "int64", "int64"),
            ("argmin", "float32", "float64", "int64", "int64"),
            ("argmax", "int64", "int32", "int64", "int64"),
            ("argmin", "int8", "uint8", "int64", "int64"),
            ("argmax", "int16", "int32", "int64", "int64"),
            ("argmax_value", "float64", "float32", "float32", "float64"),
            ("argmax_value", "bfloat16", "float32", "float32", "float32"),
            ("argmin_value", "float16", "float32", "float32", "bfloat16"),
        ] {
            assert!(
                validate_description(&make_arg(rtype, src, acc, out_dt, sem)).is_err(),
                "expected invalid mapping {rtype}/{src}/{acc}/{sem} to be rejected"
            );
        }

        // Review 3/5 F01: value projection (component 0) semantic_dtype must match source_dtype.
        for bad_sem in ["float32", "float16", "float64"] {
            let mut bad_proj = with_val.clone();
            bad_proj["ops"][3]["semantic_dtype"] = json!(bad_sem);
            assert!(
                validate_description(&bad_proj).is_err(),
                "expected bfloat16 argmax_with_value component 0 with semantic_dtype={bad_sem} to fail"
            );
        }
        // argmax_with_value reduction itself with lossy float64 -> float32 must fail.
        let mut lossy_with_val = with_val.clone();
        lossy_with_val["buffers"][0]["dtype"] = json!("float64");
        lossy_with_val["ops"][0]["dtype"] = json!("float64");
        lossy_with_val["ops"][0]["semantic_dtype"] = json!("float64");
        lossy_with_val["ops"][1]["semantic_dtype"] = json!("float64");
        lossy_with_val["ops"][2]["source_dtype"] = json!("float64");
        lossy_with_val["ops"][2]["semantic_dtype"] = json!("float64");
        lossy_with_val["ops"][3]["semantic_dtype"] = json!("float64");
        assert!(validate_description(&lossy_with_val).is_err());
    }

    #[test]
    fn indirect_reduction_validation_closure_and_malformed_rejection() {
        let make_indirect = || {
            json!({
                "schema": 3, "index_dtype": "int64",
                "buffers": [
                    {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                     "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                    {"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 2}, {"op": "scalar", "slot": 1}],
                     "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                    {"access": "write", "dtype": "float32", "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
                ],
                "numel": {"op": "scalar", "slot": 0},
                "outer": {"op": "scalar", "slot": 0},
                "reduction_extent": {"op": "scalar", "slot": 1},
                "scalars": [
                    {"dtype": "int64", "id": 0, "positive": true},
                    {"dtype": "int64", "id": 1, "positive": true},
                    {"dtype": "int64", "id": 2, "positive": true}
                ],
                "ops": [
                    {"op": "load", "id": "idx_raw", "args": [], "buffer": 0, "dtype": "int64",
                     "semantic_dtype": "int64",
                     "index": {"op": "add", "args": [
                         {"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]},
                         {"op": "reduction"}]}},
                    {"op": "indirect", "id": "idx_chk", "args": ["idx_raw"], "dtype": "int64",
                     "semantic_dtype": "int64", "bounds": "require_in_range",
                     "size": {"op": "scalar", "slot": 2}},
                    {"op": "load", "id": "val", "args": [], "buffer": 1, "dtype": "float32",
                     "semantic_dtype": "float32",
                     "index": {"op": "add", "args": [
                         {"op": "mul", "args": [{"op": "value", "id": "idx_chk"}, {"op": "scalar", "slot": 1}]},
                         {"op": "reduction"}]}},
                    {"op": "reduction", "id": "red", "args": ["val"], "dtype": "float32",
                     "semantic_dtype": "float32", "source_dtype": "float32",
                     "accumulator_dtype": "float32", "reduction_type": "sum"},
                    {"op": "store", "args": ["red"], "buffer": 2, "dtype": "float32",
                     "semantic_dtype": "float32", "index": {"op": "linear"},
                     "iteration_scope": "outer"}
                ]
            })
        };

        let valid = make_indirect();
        validate_description(&valid).unwrap();

        // Closure of "val" must include both "idx_chk" and "idx_raw" via op["index"].
        let ops = valid["ops"].as_array().unwrap();
        let closed = closure(&["val"], ops, &HashMap::new());
        let ids: Vec<&str> = closed.iter().filter_map(|op| op["id"].as_str()).collect();
        assert_eq!(ids, vec!["idx_raw", "idx_chk", "val"]);

        // Indirect inside a masked subblock validates and captures outer index loads.
        let mut masked = make_indirect();
        masked["ops"] = json!([
            {"op": "constant", "id": "pred", "args": [], "dtype": "bool",
             "semantic_dtype": "bool", "value": true},
            {"op": "masked", "id": "mval", "args": ["pred"], "dtype": "float32",
             "semantic_dtype": "float32", "other": 0.0, "result": "val",
             "body": [
                 {"op": "load", "id": "idx_raw", "args": [], "buffer": 0, "dtype": "int64",
                  "semantic_dtype": "int64",
                  "index": {"op": "add", "args": [
                      {"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]},
                      {"op": "reduction"}]}},
                 {"op": "indirect", "id": "idx_chk", "args": ["idx_raw"], "dtype": "int64",
                  "semantic_dtype": "int64", "bounds": "require_in_range",
                  "size": {"op": "scalar", "slot": 2}},
                 {"op": "load", "id": "val", "args": [], "buffer": 1, "dtype": "float32",
                  "semantic_dtype": "float32",
                  "index": {"op": "add", "args": [
                      {"op": "mul", "args": [{"op": "value", "id": "idx_chk"}, {"op": "scalar", "slot": 1}]},
                      {"op": "reduction"}]}}
             ]},
            {"op": "reduction", "id": "red", "args": ["mval"], "dtype": "float32",
             "semantic_dtype": "float32", "source_dtype": "float32",
             "accumulator_dtype": "float32", "reduction_type": "sum"},
            {"op": "store", "args": ["red"], "buffer": 2, "dtype": "float32",
             "semantic_dtype": "float32", "index": {"op": "linear"},
             "iteration_scope": "outer"}
        ]);
        validate_description(&masked).unwrap();

        // Unchecked SSA in load index rejected.
        let mut unchecked = make_indirect();
        unchecked["ops"][2]["index"]["args"][0]["args"][0]["id"] = json!("idx_raw");
        assert!(validate_description(&unchecked).is_err());

        // Indirect quotient/modulo rejected.
        let mut div_indirect = make_indirect();
        div_indirect["ops"][2]["index"] = json!({
            "op": "floor_div",
            "args": [{"op": "value", "id": "idx_chk"}, {"op": "constant", "value": 2}]
        });
        assert!(validate_description(&div_indirect).is_err());

        // Indirect store addresses in schema-3 reductions are rejected for both outer-scope
        // (even when outer-coordinate-invariant) and reduction-scope stores.
        let mut outer_indirect_store = make_indirect();
        outer_indirect_store["ops"][0]["index"] = json!({"op": "linear"});
        outer_indirect_store["ops"][4]["index"] = json!({"op": "value", "id": "idx_chk"});
        let err = validate_description(&outer_indirect_store)
            .unwrap_err()
            .to_string();
        assert!(err.contains("indirect store index"), "{err}");

        let mut red_indirect_store = make_indirect();
        red_indirect_store["ops"][4]["iteration_scope"] = json!("reduction");
        red_indirect_store["ops"][4]["index"] = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "value", "id": "idx_chk"}, {"op": "scalar", "slot": 1}]},
                {"op": "reduction"}
            ]
        });
        let err = validate_description(&red_indirect_store)
            .unwrap_err()
            .to_string();
        assert!(err.contains("indirect store index"), "{err}");

        // atomic_add inside a reduction rejected.
        let mut atomic = make_indirect();
        atomic["ops"][4]["op"] = json!("atomic_add");
        atomic["ops"][4]["effect"] = json!("atomic_rmw");
        assert!(validate_description(&atomic).is_err());

        // RNG inside a reduction rejected.
        let mut rng = make_indirect();
        rng["ops"].as_array_mut().unwrap().insert(
            0,
            json!({"op": "constant", "id": "seed", "args": [], "dtype": "int64",
                   "semantic_dtype": "int64", "value": 1}),
        );
        rng["ops"].as_array_mut().unwrap().insert(
            1,
            json!({"op": "constant", "id": "ctr", "args": [], "dtype": "int32",
                   "semantic_dtype": "int32", "value": 0}),
        );
        rng["ops"].as_array_mut().unwrap().insert(
            2,
            json!({"op": "rand", "id": "r0", "args": ["seed", "ctr"], "dtype": "float32",
                   "semantic_dtype": "float32", "algorithm": "philox4x32_10_4x_top24"}),
        );
        assert!(validate_description(&rng).is_err());

        // Reduction-dependent indirect size rejected.
        let mut varying_size = make_indirect();
        varying_size["ops"][1]["size"] = json!({"op": "reduction"});
        assert!(validate_description(&varying_size).is_err());
    }

    #[test]
    fn fmax_and_online_softmax_validation_and_malformed_rejection() {
        // fmax over f32, f64, and bf16->f32.
        for (src, acc, sem) in [
            ("float32", "float32", "float32"),
            ("float64", "float64", "float64"),
            ("bfloat16", "float32", "bfloat16"),
            ("float16", "float32", "float16"),
        ] {
            let mut d = sum_descriptor();
            d["buffers"][0]["dtype"] = json!(src);
            d["buffers"][1]["dtype"] = json!(sem);
            let mut ops = vec![json!({
                "op": "load", "id": "tmp0", "args": [], "buffer": 0, "dtype": src,
                "semantic_dtype": src,
                "index": {"op": "add", "args": [{"op": "linear"}, {"op": "mul",
                    "args": [{"op": "reduction"}, {"op": "scalar", "slot": 0}]}]}
            })];
            let red_in = if src != acc {
                ops.push(json!({
                    "op": "cast", "id": "tmp1", "args": ["tmp0"], "dtype": acc,
                    "semantic_dtype": src
                }));
                "tmp1"
            } else {
                "tmp0"
            };
            ops.push(json!({
                "op": "reduction", "id": "tmp2", "args": [red_in], "dtype": acc,
                "semantic_dtype": sem, "source_dtype": src,
                "accumulator_dtype": acc, "reduction_type": "fmax"
            }));
            let store_in = if acc != sem {
                ops.push(json!({
                    "op": "cast", "id": "tmp3", "args": ["tmp2"], "dtype": sem,
                    "semantic_dtype": sem
                }));
                "tmp3"
            } else {
                "tmp2"
            };
            ops.push(json!({
                "op": "store", "args": [store_in], "buffer": 1, "dtype": sem,
                "semantic_dtype": sem, "index": {"op": "linear"},
                "iteration_scope": "outer"
            }));
            d["ops"] = Value::Array(ops);
            validate_description(&d)
                .unwrap_or_else(|e| panic!("expected valid fmax {src}/{acc}/{sem}: {e}"));
        }

        // fmax rejects integer/bool, non-float source/semantic dtype, and reduction_component.
        for bad_ty in ["int32", "bool"] {
            let mut bad_fmax = sum_descriptor();
            bad_fmax["buffers"][0]["dtype"] = json!(bad_ty);
            bad_fmax["buffers"][1]["dtype"] = json!(bad_ty);
            bad_fmax["ops"] = json!([
                {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": bad_ty, "semantic_dtype": bad_ty,
                 "index": {"op": "add", "args": [{"op": "linear"}, {"op": "mul", "args": [{"op": "reduction"}, {"op": "scalar", "slot": 0}]}]}},
                {"op": "reduction", "id": "r", "args": ["x"], "dtype": bad_ty, "semantic_dtype": bad_ty,
                 "source_dtype": bad_ty, "accumulator_dtype": bad_ty, "reduction_type": "fmax"},
                {"op": "store", "args": ["r"], "buffer": 1, "dtype": bad_ty, "semantic_dtype": bad_ty,
                 "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]);
            assert!(
                validate_description(&bad_fmax).is_err(),
                "fmax should reject {bad_ty}"
            );
        }
        let mut fmax_with_comp = sum_descriptor();
        fmax_with_comp["ops"][2]["reduction_type"] = json!("fmax");
        fmax_with_comp["ops"].as_array_mut().unwrap().insert(
            3,
            json!({"op": "reduction_component", "id": "c0", "args": ["tmp2"], "index": 0,
                   "dtype": "float32", "semantic_dtype": "float32"}),
        );
        assert!(validate_description(&fmax_with_comp).is_err());

        // Non-float source_dtype or semantic_dtype with float32 accumulator rejected for fmax/online_softmax_reduce.
        let mut fmax_int_src = sum_descriptor();
        fmax_int_src["ops"][2]["reduction_type"] = json!("fmax");
        fmax_int_src["ops"][2]["source_dtype"] = json!("int32");
        assert!(validate_description(&fmax_int_src).is_err());

        // 1-operand and 2-operand online_softmax_reduce validate for f32 and f64.
        let make_os = |acc: &str, arity: usize, comp_idx: u64| {
            let mut d = sum_descriptor();
            d["buffers"] = json!([
                {"access": "read", "dtype": acc, "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 1}, {"op": "scalar", "slot": 0}],
                 "stride": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 1}]},
                {"access": "read", "dtype": acc, "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 1}, {"op": "scalar", "slot": 0}],
                 "stride": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 1}]},
                {"access": "write", "dtype": acc, "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
                {"access": "write", "dtype": acc, "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
            ]);
            let idx = json!({"op": "add", "args": [{"op": "linear"}, {"op": "mul",
                "args": [{"op": "reduction"}, {"op": "scalar", "slot": 0}]}]});
            let red_args: Vec<Value> = match arity {
                0 => vec![],
                1 => vec![json!("m")],
                2 => vec![json!("m"), json!("s")],
                _ => vec![json!("m"), json!("s"), json!("m")],
            };
            d["ops"] = json!([
                {"op": "load", "id": "m", "args": [], "buffer": 0, "dtype": acc, "semantic_dtype": acc, "index": idx.clone()},
                {"op": "load", "id": "s", "args": [], "buffer": 1, "dtype": acc, "semantic_dtype": acc, "index": idx},
                {"op": "reduction", "id": "os", "args": red_args, "dtype": acc, "semantic_dtype": acc,
                 "source_dtype": acc, "accumulator_dtype": acc, "reduction_type": "online_softmax_reduce"},
                {"op": "reduction_component", "id": "om", "args": ["os"], "index": 0, "dtype": acc, "semantic_dtype": acc},
                {"op": "reduction_component", "id": "os_sum", "args": ["os"], "index": comp_idx, "dtype": acc, "semantic_dtype": acc},
                {"op": "store", "args": ["om"], "buffer": 2, "dtype": acc, "semantic_dtype": acc,
                 "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "args": ["os_sum"], "buffer": 3, "dtype": acc, "semantic_dtype": acc,
                 "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]);
            d
        };
        for acc in ["float32", "float64"] {
            for arity in [1usize, 2] {
                validate_description(&make_os(acc, arity, 1)).unwrap_or_else(|e| {
                    panic!("expected valid online_softmax {acc} arity={arity}: {e}")
                });
            }
        }
        // Reject 0 or 3 operands.
        for bad_arity in [0usize, 3] {
            let err = validate_description(&make_os("float32", bad_arity, 1))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("takes 1 or 2 operand(s)"),
                "unexpected arity error: {err}"
            );
        }
        // Reject component index 2, mismatched component dtype/semantic_dtype, and non-float accumulator.
        let err = validate_description(&make_os("float32", 1, 2))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("has no component 2"),
            "unexpected component error: {err}"
        );
        let mut bad_comp_dtype = make_os("float32", 1, 1);
        bad_comp_dtype["ops"][4]["dtype"] = json!("float64");
        bad_comp_dtype["ops"][4]["semantic_dtype"] = json!("float64");
        assert!(validate_description(&bad_comp_dtype).is_err());
        let mut bad_comp_sem = make_os("float32", 1, 1);
        bad_comp_sem["ops"][4]["semantic_dtype"] = json!("bfloat16");
        assert!(validate_description(&bad_comp_sem).is_err());
        assert!(validate_description(&make_os("int32", 1, 1)).is_err());
    }
}
