//! Physical adapter: validates the physical plan and dispatches to the
//! reduction, pointwise or column builder. Semantic operations remain the
//! validated schema 2-4 DAG.
use crate::reduction::reduction_coefficient;
use crate::{effects, pointwise, reduction};
use serde_json::{Value, json};
type Error = Box<dyn std::error::Error>;

pub fn build(d: &Value) -> Result<cubecl_runtime::kernel::KernelDefinition, Error> {
    let entry = d["entrypoint"].as_str().ok_or("entrypoint")?;
    if !entry.starts_with("cubecl5_")
        || !entry.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err("invalid entrypoint".into());
    }
    let schema = d["semantic_schema"].as_u64().ok_or("semantic schema")?;
    let mut sem = d.clone();
    sem["schema"] = schema.into();
    match schema {
        3 => reduction::validate_description(&sem)?,
        4 => effects::validate_description(&sem)?,
        _ => return Err("unsupported semantic schema".into()),
    }
    let p = &d["physical_plan"];
    if p["version"] != 2 {
        return Err("physical plan version".into());
    }
    let strategy = p["strategy"].as_str().ok_or("physical strategy")?;
    if strategy == "bounded_column_pointwise" {
        let expected = json!({"version":2,"strategy":"bounded_column_pointwise","workgroup":[256,1,1],"vector_width":1,"elements_per_unit":1,"outputs_per_workgroup":1,"plane_width":0});
        if p != &expected {
            return Err("qualified column physical plan".into());
        }
        let mut original = sem.clone();
        for key in ["semantic_schema", "physical_plan", "entrypoint"] {
            original.as_object_mut().unwrap().remove(key);
        }
        return pointwise::column::build(&original, entry);
    }
    let accumulators = match p.get("private_accumulators") {
        None => 1,
        Some(value) => value.as_u64().ok_or("private accumulator count")?,
    };
    let independent = strategy == "shared_tree_multi_accumulator";
    // Welford rows may run independent planes with vector chains: several
    // accumulators per lane, each reading whole vectors (welford-reductions 7).
    // Only when every reduction is Welford: a fused sum must keep its
    // qualified plans.
    let welford = d["ops"].as_array().is_some_and(|ops| {
        let mut kinds = ops
            .iter()
            .filter(|op| op["op"] == "reduction")
            .map(|op| op["reduction_type"].as_str().unwrap_or(""))
            .peekable();
        kinds.peek().is_some() && kinds.all(|t| t.starts_with("welford"))
    });
    let vector_chains = strategy == "independent_planes"
        && welford
        && p["vector_width"].as_u64().is_some_and(|w| w > 1);
    let reference512 = strategy == "plane_shared_reference512";
    let batched = strategy == "plane_shared_load_batch" || reference512;
    let combined = (strategy == "plane_shared" || batched) && accumulators == 4;
    let private_merge = match p.get("private_merge") {
        None => "halving",
        Some(value) => value.as_str().ok_or("private merge order")?,
    };
    // Welford "lanes": one accumulator per vector lane (wide-reduction-workgroups).
    let lanes = private_merge == "lanes"
        && strategy == "plane_shared"
        && welford
        && accumulators == 1
        && p["vector_width"].as_u64().is_some_and(|w| w > 1);
    if private_merge != "halving"
        && !(private_merge == "adjacent" && batched && accumulators == 4)
        && !lanes
    {
        return Err("unsupported private merge order".into());
    }
    if batched && accumulators != 4 {
        return Err("load-batch plan requires exactly four accumulators".into());
    }
    if (independent && !matches!(accumulators, 2 | 4))
        || (vector_chains && !matches!(accumulators, 1 | 2 | 4 | 8 | 16))
        || (!independent && !combined && !vector_chains && accumulators != 1)
    {
        return Err("unsupported private accumulator policy".into());
    }
    if !matches!(
        strategy,
        "plane_shared"
            | "plane_shared_load_batch"
            | "plane_shared_reference512"
            | "independent_planes"
            | "independent_planes_final9"
    ) && p["plane_width"] != 0
    {
        return Err("non-plane physical plan must have plane_width=0".into());
    }
    let dims = p["workgroup"].as_array().ok_or("workgroup")?;
    if dims.len() != 3 {
        return Err("workgroup rank".into());
    }
    let mut workgroup = [0u32; 3];
    for (i, v) in dims.iter().enumerate() {
        workgroup[i] = u32::try_from(v.as_u64().ok_or("workgroup dimension")?)?;
    }
    let width = p["vector_width"].as_u64().ok_or("vector width")? as usize;
    let elements = p["elements_per_unit"].as_u64().ok_or("elements per unit")?;
    let outputs = p["outputs_per_workgroup"]
        .as_u64()
        .ok_or("outputs per workgroup")?;
    if elements != 1
        && !(strategy == "scalar_pointwise" && workgroup == [128, 1, 1] && elements == 4)
    {
        return Err("elements mapping".into());
    }
    if schema == 3 {
        if !matches!(
            strategy,
            "shared_tree_reduction_baseline"
                | "shared_tree_multi_accumulator"
                | "shared_tree_compensated"
                | "shared_tree"
                | "plane_shared"
                | "plane_shared_load_batch"
                | "plane_shared_reference512"
                | "independent_planes"
                | "independent_planes_final9"
                | "coalesced_columns"
                | "coalesced_columns_compensated"
        ) {
            return Err("reduction physical strategy".into());
        }
        let legal = match strategy {
            "shared_tree_reduction_baseline" => {
                workgroup == [256, 1, 1] && outputs == 1 && width == 1
            }
            "shared_tree_multi_accumulator" => {
                workgroup == [256, 1, 1] && outputs == 1 && width == 1
            }
            // 512 units: long-row sums keep compensation, the only plans in
            // Triton's band there (wide-reduction-workgroups 3.2).
            "shared_tree_compensated" => {
                matches!(workgroup, [256, 1, 1] | [512, 1, 1]) && outputs == 1 && width == 1
            }
            "shared_tree" => {
                matches!(workgroup, [64, 1, 1] | [128, 1, 1]) && outputs == 1 && width == 1
            }
            // 512 units: Triton's 16 warps for long rows (wide-reduction-workgroups).
            "plane_shared" | "plane_shared_load_batch" => {
                matches!(
                    workgroup,
                    [64, 1, 1] | [128, 1, 1] | [256, 1, 1] | [512, 1, 1]
                ) && outputs == 1
                    && (width == 1 || (workgroup[0] != 64 && matches!(width, 2 | 4 | 8)))
            }
            "plane_shared_reference512" => {
                workgroup == [512, 1, 1]
                    && outputs == 1
                    && width == 1
                    && accumulators == 4
                    && private_merge == "adjacent"
            }
            "independent_planes" => {
                matches!(workgroup, [32, 4, 1] | [32, 8, 1])
                    && outputs == workgroup[1] as u64
                    && (width == 1 || (vector_chains && matches!(width, 2 | 4 | 8)))
            }
            "independent_planes_final9" => workgroup == [32, 4, 1] && outputs == 4 && width == 1,
            "coalesced_columns" => {
                matches!(workgroup, [32, 4, 1] | [32, 8, 1] | [32, 16, 1])
                    && outputs == 32
                    && width == 1
            }
            "coalesced_columns_compensated" => {
                matches!(workgroup, [32, 8, 1] | [32, 16, 1]) && outputs == 32 && width == 1
            }
            _ => false,
        };
        if !legal || elements != 1 {
            return Err("reduction dimensions".into());
        }
        if combined
            && (workgroup != [if reference512 { 512 } else { 256 }, 1, 1]
                || width != 1
                || outputs != 1)
        {
            return Err("combined private/plane topology".into());
        }
        if matches!(
            strategy,
            "plane_shared"
                | "plane_shared_load_batch"
                | "plane_shared_reference512"
                | "independent_planes"
                | "independent_planes_final9"
        ) && p["plane_width"] != 32
        {
            return Err("plane width must match queried CUDA32 target".into());
        }
        if strategy == "shared_tree_reduction_baseline"
            && (workgroup != [256, 1, 1] || width != 1 || outputs != 1)
        {
            return Err("frozen tree plan".into());
        }
        if width > 1 {
            for op in sem["ops"].as_array().unwrap() {
                if op["op"] == "masked" {
                    return Err("reduction vector lazy region unsupported".into());
                }
                if op["op"] == "indirect" {
                    return Err("reduction vector indirect addressing unsupported".into());
                }
                if op["op"] == "bucketize" {
                    return Err("reduction vector bucketize unsupported".into());
                }
                if op["op"] == "load" {
                    let ty = op["dtype"].as_str().unwrap();
                    if !matches!(
                        ty,
                        "float32"
                            | "float64"
                            | "float16"
                            | "bfloat16"
                            | "int8"
                            | "int16"
                            | "int32"
                            | "int64"
                            | "uint8"
                    ) || width * crate::ir::elem_bytes(ty)? > 16
                    {
                        return Err("reduction vector storage width".into());
                    }
                    if !matches!(reduction_coefficient(&op["index"], None), Some(0 | 1)) {
                        return Err("reduction vector addressing not proven unit stride".into());
                    }
                }
            }
        }
        if strategy == "independent_planes_final9" {
            validate_final9(&sem)?;
            // Reuse the qualified probe emitter, with a distinct normal plan
            // identity. Generic FSum and all partial emitters stay unchanged.
            return reduction::build_physical_codegen(
                &sem,
                workgroup,
                "independent_planes",
                width,
                accumulators as usize,
                private_merge,
                reduction::CodegenOptions {
                    final_plane: true,
                    ..Default::default()
                },
            );
        }
        return reduction::build_physical(
            &sem,
            workgroup,
            strategy,
            width,
            accumulators as usize,
            private_merge,
        );
    }
    if outputs != 1
        || workgroup[1..] != [1, 1]
        || !matches!(workgroup[0], 64 | 128 | 256)
        || !matches!(
            strategy,
            "scalar_pointwise_baseline" | "scalar_pointwise" | "vector_pointwise"
        )
    {
        return Err("pointwise physical topology".into());
    }
    if strategy == "scalar_pointwise_baseline"
        && (workgroup != [256, 1, 1] || width != 1 || elements != 1)
    {
        return Err("frozen scalar plan".into());
    }
    if !matches!(width, 1 | 2 | 4 | 8)
        || (width != 1 && strategy != "vector_pointwise")
        || (strategy == "vector_pointwise" && width == 1)
    {
        return Err("vector plan".into());
    }
    if width == 8 && workgroup[0] == 64 {
        return Err("uncatalogued vector plan".into());
    }
    if strategy == "scalar_pointwise" && workgroup[0] == 256 {
        return Err("use the frozen named scalar256 plan".into());
    }
    let ops = sem["ops"].as_array().unwrap();
    if width > 1 {
        if sem["effects"]["mutation"] != false
            || (!sem["effects"]["rng"].is_null()
                && sem["effects"]["rng"] != "explicit_seed_counter")
        {
            return Err("effectful vectors unsupported".into());
        }
        for op in ops {
            if matches!(
                op["op"].as_str(),
                Some("masked" | "indirect" | "atomic_add" | "bucketize")
            ) {
                return Err("vector lazy/effect region unsupported".into());
            }
            if matches!(op["op"].as_str(), Some("load" | "store")) {
                let scalar_broadcast = op["op"] == "load" && op["index"]["op"] == "constant";
                if scalar_broadcast {
                    continue;
                }
                if op["index"]["op"] != "linear" {
                    return Err("vector addressing requires proven direct linear access".into());
                }
                // 16-byte transactions at most over catalog widths (2, 4, 8):
                // int64/float64 up to 2 lanes, int32/float32 up to 4, 16-bit and 8-bit up to 8.
                let ty = op["dtype"].as_str().unwrap();
                if !matches!(
                    ty,
                    "float32"
                        | "float64"
                        | "float16"
                        | "bfloat16"
                        | "float8_e4m3fn"
                        | "float8_e5m2"
                        | "int8"
                        | "int16"
                        | "int32"
                        | "int64"
                        | "uint8"
                ) {
                    return Err("vector storage width".into());
                }
                let bytes = crate::ir::elem_bytes(ty)?;
                if width * bytes > 16 {
                    return Err("vector storage width".into());
                }
            }
        }
    }
    pointwise::physical::build(d, &sem, workgroup, width, elements, schema)
}

/// Native enforcement of stage5.final_plan's intentionally narrow contract.
fn validate_final9(d: &Value) -> Result<(), Error> {
    let c = |n: i64| json!({"op": "constant", "value": n});
    let outer = json!({"op": "scalar", "slot": 0});
    if d["schema"] != 3
        || d["index_dtype"] != "int64"
        || d["scalars"] != json!([{"dtype": "int64", "id": 0, "positive": true}])
        || d["outer"] != outer
        || d["numel"] != outer
        || d["reduction_extent"] != c(9)
        || d.get("effects").is_some_and(|e| {
            e.as_object()
                .is_none_or(|e| e.values().any(|v| v != &json!(false)))
        })
    {
        return Err("qualified final requires pure constant9 FP32 sum with scalar outer".into());
    }
    let ops = d["ops"].as_array().ok_or("final ops")?;
    let buffers = d["buffers"].as_array().ok_or("final buffers")?;
    if buffers.len() != 2 {
        return Err("qualified final requires exactly two buffers".into());
    }
    let ty = buffers[1]["dtype"].as_str().ok_or("final output dtype")?;
    let expected_buffers = json!([
        {"access": "read", "dtype": "float32", "offset": c(0),
         "size": [outer, c(9)], "stride": [c(9), c(1)]},
        {"access": "write", "dtype": ty, "offset": c(0),
         "size": [outer], "stride": [c(1)]}
    ]);
    if !matches!(ty, "float32" | "float16" | "bfloat16") || d["buffers"] != expected_buffers {
        return Err(
            "qualified final requires contiguous FP32 partials and supported output storage".into(),
        );
    }
    if ops.len() != if ty == "float32" { 3 } else { 7 } {
        return Err(
            "qualified final requires the qualified load, sum, cast and owner sequence".into(),
        );
    }
    let ids = ops[..ops.len() - 1]
        .iter()
        .map(|o| o["id"].as_str().ok_or("final SSA id"))
        .collect::<Result<Vec<_>, _>>()?;
    if ids.iter().collect::<std::collections::HashSet<_>>().len() != ids.len() {
        return Err("qualified final requires unique SSA values".into());
    }
    let load = ids[0];
    let total = ids[if ty == "float32" { 1 } else { 2 }];
    let mut expected_ops = vec![json!(
        {"op": "load", "id": load, "args": [], "buffer": 0,
         "dtype": "float32", "semantic_dtype": "float32",
         "index": {"op": "add", "args": [{"op": "reduction"},
                   {"op": "mul", "args": [c(9), {"op": "linear"}]}]}}
    )];
    if ty != "float32" {
        expected_ops.push(json!({"op": "cast", "id": ids[1], "args": [load],
                                "dtype": "float32", "semantic_dtype": ty}));
    }
    expected_ops.push(json!({"op": "reduction", "id": total,
        "args": [if ty == "float32" { load } else { ids[1] }],
        "dtype": "float32", "semantic_dtype": ty,
        "accumulator_dtype": "float32", "source_dtype": ty,
        "reduction_type": "sum"}));
    if ty != "float32" {
        for (i, cast_type) in [(3, ty), (4, "float32"), (5, ty)] {
            expected_ops.push(json!({"op": "cast", "id": ids[i], "args": [ids[i-1]],
                                    "dtype": cast_type, "semantic_dtype": ty}));
        }
    }
    expected_ops.push(json!(
        {"op": "store", "args": [ids[ids.len()-1]], "buffer": 1,
         "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"},
         "iteration_scope": "outer"}
    ));
    if d["ops"] != json!(expected_ops) {
        return Err(
            "qualified final requires direct FP32 sum and unmodified outer owner store".into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A float32 row sum with a unit-stride row, under `plan`.
    fn row_sum(plan: Value) -> Value {
        json!({"schema": 5, "semantic_schema": 3, "index_dtype": "int64",
            "entrypoint": "cubecl5_plan_test", "physical_plan": plan,
            "buffers": [
                {"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                 "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                {"access": "write", "dtype": "float32", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}],
            "numel": {"op": "scalar", "slot": 0}, "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [{"dtype": "int64", "id": 0, "positive": true},
                        {"dtype": "int64", "id": 1, "positive": true}],
            "ops": [
                {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": "float32",
                 "semantic_dtype": "float32",
                 "index": {"op": "add", "args": [{"op": "reduction"}, {"op": "mul",
                     "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}]}},
                {"op": "reduction", "id": "s", "args": ["x"], "dtype": "float32",
                 "semantic_dtype": "float32", "source_dtype": "float32",
                 "accumulator_dtype": "float32", "reduction_type": "sum"},
                {"op": "store", "args": ["s"], "buffer": 1, "dtype": "float32",
                 "semantic_dtype": "float32", "index": {"op": "linear"},
                 "iteration_scope": "outer"}]})
    }

    fn plan(strategy: &str, workgroup: [u64; 3], width: u64, accumulators: u64) -> Value {
        json!({"version": 2, "strategy": strategy, "workgroup": workgroup,
            "vector_width": width, "elements_per_unit": 1, "outputs_per_workgroup": 1,
            "plane_width": 32, "private_accumulators": accumulators})
    }

    #[test]
    fn lane_accumulators_are_welford_only() {
        let mut lanes = plan("plane_shared", [512, 1, 1], 4, 1);
        lanes["private_merge"] = "lanes".into();
        let error = build(&row_sum(lanes)).err().expect("refused for a sum");
        assert_eq!(error.to_string(), "unsupported private merge order");
    }

    #[test]
    fn plane_plans_admit_512_units() {
        for width in [1, 2, 4] {
            build(&row_sum(plan("plane_shared", [512, 1, 1], width, 1)))
                .unwrap_or_else(|e| panic!("width {width}: {e}"));
        }
        for (strategy, workgroup, accumulators, why) in [
            ("plane_shared", [1024, 1, 1], 1, "reduction dimensions"),
            ("plane_shared", [512, 2, 1], 1, "reduction dimensions"),
            (
                "plane_shared",
                [512, 1, 1],
                4,
                "combined private/plane topology",
            ),
            (
                "plane_shared_load_batch",
                [512, 1, 1],
                4,
                "combined private/plane topology",
            ),
        ] {
            let error = build(&row_sum(plan(strategy, workgroup, 1, accumulators)))
                .err()
                .expect("refused");
            assert_eq!(error.to_string(), why, "{strategy} {workgroup:?}");
        }
    }

    #[test]
    fn pointwise_vector_plans_admit_fp8_widths_2_4_8() {
        for ty in ["float8_e4m3fn", "float8_e5m2"] {
            let policy = if ty == "float8_e4m3fn" {
                "saturate_finite"
            } else {
                "overflow_to_inf"
            };
            for width in [1u64, 2, 4, 8] {
                let strategy = if width == 1 {
                    "scalar_pointwise_baseline"
                } else {
                    "vector_pointwise"
                };
                let desc = json!({
                    "schema": 5, "semantic_schema": 4, "index_dtype": "int64",
                    "entrypoint": "cubecl5_fp8_vec_test",
                    "physical_plan": {
                        "version": 2, "strategy": strategy, "workgroup": [256, 1, 1],
                        "vector_width": width, "elements_per_unit": 1,
                        "outputs_per_workgroup": 1, "plane_width": 0
                    },
                    "effects": {"rng": null, "mutation": false},
                    "buffers": [
                        {"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
                         "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
                        {"access": "write", "dtype": ty, "offset": {"op": "constant", "value": 0},
                         "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
                    ],
                    "numel": {"op": "scalar", "slot": 0},
                    "scalars": [{"dtype": "int64", "id": 0, "positive": true}],
                    "ops": [
                        {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": "float32",
                         "semantic_dtype": "float32", "index": {"op": "linear"}},
                        {"op": "cast", "id": "y", "args": ["x"], "dtype": ty,
                         "semantic_dtype": ty, "overflow": policy},
                        {"op": "store", "args": ["y"], "buffer": 1, "dtype": ty,
                         "semantic_dtype": ty, "index": {"op": "linear"}}
                    ]
                });
                let result = build(&desc);
                if width == 8 {
                    // float32 input at width 8 exceeds 16 bytes (32 > 16) and must be refused.
                    assert!(result.is_err(), "{ty} f32->fp8 width 8 must exceed 16B");
                } else {
                    result.unwrap_or_else(|e| panic!("{ty} width {width}: {e}"));
                }
            }
            // Pure fp8 -> fp8 copy admits width 8 (8 * 1B <= 16B).
            let copy_w8 = json!({
                "schema": 5, "semantic_schema": 4, "index_dtype": "int64",
                "entrypoint": "cubecl5_fp8_copy8_test",
                "physical_plan": {
                    "version": 2, "strategy": "vector_pointwise", "workgroup": [256, 1, 1],
                    "vector_width": 8, "elements_per_unit": 1,
                    "outputs_per_workgroup": 1, "plane_width": 0
                },
                "effects": {"rng": null, "mutation": false},
                "buffers": [
                    {"access": "read", "dtype": ty, "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
                    {"access": "write", "dtype": ty, "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
                ],
                "numel": {"op": "scalar", "slot": 0},
                "scalars": [{"dtype": "int64", "id": 0, "positive": true}],
                "ops": [
                    {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": ty,
                     "semantic_dtype": ty, "index": {"op": "linear"}},
                    {"op": "store", "args": ["x"], "buffer": 1, "dtype": ty,
                     "semantic_dtype": ty, "index": {"op": "linear"}}
                ]
            });
            build(&copy_w8).unwrap_or_else(|e| panic!("{ty} copy width 8: {e}"));
        }
    }

    #[test]
    fn pointwise_float64_vector_masked_and_atomic_rules() {
        for width in [1u64, 2, 4, 8] {
            let strategy = if width == 1 {
                "scalar_pointwise_baseline"
            } else {
                "vector_pointwise"
            };
            let desc = json!({
                "schema": 5, "semantic_schema": 4, "index_dtype": "int64",
                "entrypoint": "cubecl5_f64_vec_test",
                "physical_plan": {
                    "version": 2, "strategy": strategy, "workgroup": [256, 1, 1],
                    "vector_width": width, "elements_per_unit": 1,
                    "outputs_per_workgroup": 1, "plane_width": 0
                },
                "effects": {"rng": null, "mutation": false},
                "buffers": [
                    {"access": "read", "dtype": "float64", "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
                    {"access": "write", "dtype": "float64", "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
                ],
                "numel": {"op": "scalar", "slot": 0},
                "scalars": [{"dtype": "int64", "id": 0, "positive": true}],
                "ops": [
                    {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": "float64",
                     "semantic_dtype": "float64", "index": {"op": "linear"}},
                    {"op": "constant", "id": "e", "args": [], "dtype": "int32",
                     "semantic_dtype": "int32", "value": -3},
                    {"op": "ldexp", "id": "s", "args": ["x", "e"], "dtype": "float64",
                     "semantic_dtype": "float64"},
                    {"op": "reciprocal", "id": "r", "args": ["s"], "dtype": "float64",
                     "semantic_dtype": "float64"},
                    {"op": "store", "args": ["r"], "buffer": 1, "dtype": "float64",
                     "semantic_dtype": "float64", "index": {"op": "linear"}}
                ]
            });
            let result = build(&desc);
            if width > 2 {
                assert!(result.is_err(), "float64 width {width} must exceed 16B");
            } else {
                result.unwrap_or_else(|e| panic!("float64 width {width}: {e}"));
            }
        }

        // float64 masked region + atomic_add build cleanly under scalar plan.
        let masked_atomic = json!({
            "schema": 5, "semantic_schema": 4, "index_dtype": "int64",
            "entrypoint": "cubecl5_f64_masked_atomic",
            "physical_plan": {
                "version": 2, "strategy": "scalar_pointwise_baseline", "workgroup": [256, 1, 1],
                "vector_width": 1, "elements_per_unit": 1,
                "outputs_per_workgroup": 1, "plane_width": 0
            },
            "effects": {"rng": null, "mutation": true},
            "buffers": [
                {"access": "read", "dtype": "float64", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
                {"access": "write", "dtype": "float64", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
            ],
            "numel": {"op": "scalar", "slot": 0},
            "scalars": [{"dtype": "int64", "id": 0, "positive": true}],
            "ops": [
                {"op": "constant", "id": "pred", "args": [], "dtype": "bool",
                 "semantic_dtype": "bool", "value": true},
                {"op": "masked", "id": "mv", "args": ["pred"], "dtype": "float64",
                 "semantic_dtype": "float64", "other": -0.0, "result": "x", "body": [
                    {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": "float64",
                     "semantic_dtype": "float64", "index": {"op": "linear"}}
                 ]},
                {"op": "atomic_add", "args": ["mv"], "buffer": 1, "dtype": "float64",
                 "semantic_dtype": "float64", "index": {"op": "linear"}, "effect": "atomic_rmw"}
            ]
        });
        build(&masked_atomic).unwrap();
    }

    #[test]
    fn rng_ops_validate_vectorize_and_compile_to_32bit_umulhi_cuda() {
        use cubecl_cpp::{
            shared::{CompilationOptions, CppCompiler},
            target::Cuda,
        };
        use cubecl_runtime::compiler::Compiler;

        let make_plan = |width: u64| {
            let strategy = if width == 1 {
                "scalar_pointwise_baseline"
            } else {
                "vector_pointwise"
            };
            json!({
                "version": 2, "strategy": strategy, "workgroup": [256, 1, 1],
                "vector_width": width, "elements_per_unit": 1,
                "outputs_per_workgroup": 1, "plane_width": 0
            })
        };

        let make_rand_like = |op: &str, algo: &str, out_ty: &str, width: u64| {
            let mut ops = vec![
                json!({"op": "load", "id": "seed", "args": [], "buffer": 0, "dtype": "int64",
                       "semantic_dtype": "int64", "index": {"op": "constant", "value": 0}}),
                json!({"op": "index", "id": "idx", "args": [], "dtype": "int64",
                       "semantic_dtype": "int64", "index": {"op": "linear"}}),
                json!({"op": "cast", "id": "ctr", "args": ["idx"], "dtype": "int32",
                       "semantic_dtype": "int32"}),
                json!({"op": op, "id": "r", "args": ["seed", "ctr"], "dtype": "float32",
                       "semantic_dtype": "float32", "algorithm": algo}),
            ];
            let store_arg = if out_ty == "float32" {
                "r"
            } else {
                ops.push(
                    json!({"op": "cast", "id": "rc", "args": ["r"], "dtype": out_ty,
                                "semantic_dtype": out_ty}),
                );
                "rc"
            };
            ops.push(
                json!({"op": "store", "args": [store_arg], "buffer": 1, "dtype": out_ty,
                            "semantic_dtype": out_ty, "index": {"op": "linear"}}),
            );
            json!({
                "schema": 5, "semantic_schema": 4, "index_dtype": "int64",
                "entrypoint": format!("cubecl5_rng_{op}_{out_ty}_w{width}"),
                "physical_plan": make_plan(width),
                "effects": {"rng": "explicit_seed_counter", "mutation": false},
                "buffers": [
                    {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "constant", "value": 1}], "stride": [{"op": "constant", "value": 1}]},
                    {"access": "write", "dtype": out_ty, "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
                ],
                "numel": {"op": "scalar", "slot": 0},
                "scalars": [{"dtype": "int64", "id": 0, "positive": true}],
                "ops": ops
            })
        };

        let make_randint = |width: u64| {
            json!({
                "schema": 5, "semantic_schema": 4, "index_dtype": "int64",
                "entrypoint": format!("cubecl5_rng_randint64_w{width}"),
                "physical_plan": make_plan(width),
                "effects": {"rng": "explicit_seed_counter", "mutation": false},
                "buffers": [
                    {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "constant", "value": 1}], "stride": [{"op": "constant", "value": 1}]},
                    {"access": "write", "dtype": "int64", "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
                ],
                "numel": {"op": "scalar", "slot": 0},
                "scalars": [{"dtype": "int64", "id": 0, "positive": true}],
                "ops": [
                    {"op": "load", "id": "seed", "args": [], "buffer": 0, "dtype": "int64",
                     "semantic_dtype": "int64", "index": {"op": "constant", "value": 0}},
                    {"op": "index", "id": "idx", "args": [], "dtype": "int64",
                     "semantic_dtype": "int64", "index": {"op": "linear"}},
                    {"op": "cast", "id": "ctr", "args": ["idx"], "dtype": "int32",
                     "semantic_dtype": "int32"},
                    {"op": "constant", "id": "lo", "args": [], "dtype": "int64",
                     "semantic_dtype": "int64", "value": -100},
                    {"op": "constant", "id": "hi", "args": [], "dtype": "int64",
                     "semantic_dtype": "int64", "value": 100},
                    {"op": "randint64", "id": "r", "args": ["seed", "ctr", "lo", "hi"],
                     "dtype": "int64", "semantic_dtype": "int64",
                     "algorithm": "philox4x32_10_2x_mod_u64"},
                    {"op": "store", "args": ["r"], "buffer": 1, "dtype": "int64",
                     "semantic_dtype": "int64", "index": {"op": "linear"}}
                ]
            })
        };

        let mut compiler = CppCompiler::<Cuda>::default();
        let opts = CompilationOptions::default();

        // Legacy philox4x32_10_top24 stays valid.
        build(&make_rand_like("rand", "philox4x32_10_top24", "float32", 1)).unwrap();

        // Quad-indexed rand & randn compile cleanly across widths 1, 2, 4 (f32), 8 (bf16), 2 (f64).
        for (op, algo) in [
            ("rand", "philox4x32_10_4x_top24"),
            ("randn", "philox4x32_10_4x_box_muller"),
        ] {
            for (ty, ok_widths, bad_widths) in [
                ("float32", &[1u64, 2, 4][..], &[8u64][..]),
                ("bfloat16", &[1u64, 2, 4, 8][..], &[][..]),
                ("float64", &[1u64, 2][..], &[4u64, 8][..]),
            ] {
                for &w in ok_widths {
                    let def = build(&make_rand_like(op, algo, ty, w))
                        .unwrap_or_else(|e| panic!("{op} {ty} w={w}: {e}"));
                    if ty == "float32" && w == 4 {
                        let compiled = compiler.compile(def, &opts).unwrap();
                        let src = compiled.source;
                        let umulhi_count = src.matches("__umulhi").count();
                        // Full-vector branch emits 1 Philox (20 __umulhi) + 4-lane scalar tail (80) = 100.
                        // Unamortized width=4 would emit (4 + 4) * 20 = 160.
                        assert!(
                            (20..=110).contains(&umulhi_count),
                            "{op} w=4 expected amortized __umulhi count, got {umulhi_count}"
                        );
                        if op == "randn" {
                            assert!(src.contains("log(") && src.contains("sqrt("));
                            assert!(src.contains("cos(") && src.contains("sin("));
                        }
                    } else if (ty == "bfloat16" && w == 8) || (ty == "float64" && w == 2) {
                        let compiled = compiler.compile(def, &opts).unwrap();
                        let src = compiled.source;
                        assert!(src.contains("__umulhi"));
                    }
                }
                for &w in bad_widths {
                    assert!(
                        build(&make_rand_like(op, algo, ty, w)).is_err(),
                        "{op} {ty} w={w} must exceed 16B"
                    );
                }
            }
        }

        // Negative aligned offset (k = -4 for w=8 rand) compiles cleanly with wrapped u32 chunking.
        let mut neg_off = make_rand_like("rand", "philox4x32_10_4x_top24", "bfloat16", 8);
        neg_off["ops"][1]["index"] =
            json!({"op": "add", "args": [{"op": "linear"}, {"op": "constant", "value": -4}]});
        let neg_def = build(&neg_off).unwrap();
        let neg_src = compiler.compile(neg_def, &opts).unwrap().source;
        assert!(neg_src.contains("__umulhi"));

        // Pair-indexed randint64 builds for w=1,2 and rejects w=4 (int64x4 = 32B > 16B).
        build(&make_randint(1)).unwrap();
        let def_ri2 = build(&make_randint(2)).unwrap();
        let compiled_ri2 = compiler.compile(def_ri2, &opts).unwrap();
        let src_ri2 = compiled_ri2.source;
        let ri_umulhi = src_ri2.matches("__umulhi").count();
        // Full-vector branch emits 1 Philox (20 __umulhi) + 2-lane scalar tail (40) = 60.
        assert!(
            (20..=70).contains(&ri_umulhi),
            "randint64 w=2 expected amortized __umulhi count, got {ri_umulhi}"
        );
        assert!(src_ri2.contains('%'), "randint64 must emit unsigned modulo");
        assert!(build(&make_randint(4)).is_err());

        // Malformed RNG contracts are rejected.
        assert!(
            build(&make_rand_like(
                "randn",
                "philox4x32_10_top24",
                "float32",
                1
            ))
            .is_err()
        );
        assert!(build(&make_rand_like("rand", "bogus_algo", "float32", 1)).is_err());
        let mut bad_eff = make_randint(1);
        bad_eff["effects"] = json!({"rng": null, "mutation": false});
        assert!(build(&bad_eff).is_err());
        let mut bad_mut = make_randint(2);
        bad_mut["effects"] = json!({"rng": "explicit_seed_counter", "mutation": true});
        assert!(build(&bad_mut).is_err());
    }
}
