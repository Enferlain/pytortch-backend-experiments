//! Unit and CUDA codegen tests for the cooperative reduction emitter.

use super::*;
use crate::reduction::combiner::CombinerKind;

#[test]
fn adjacent_merge_rejects_invalid_chain_count_before_ir_construction() {
    for count in [0, 1, 2, 3, 5] {
        let error = build_physical(
            &json!({}),
            [256, 1, 1],
            "plane_shared_load_batch",
            1,
            count,
            "adjacent",
        )
        .err()
        .expect("invalid adjacent chain count must fail locally");
        assert_eq!(
            error.to_string(),
            "adjacent private merge requires four accumulators"
        );
    }
}

fn f64_reduction_descriptor(rtype: &str, with_component: bool) -> Value {
    let mut ops = vec![
        json!({"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": "float64",
               "semantic_dtype": "float64",
               "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}}),
        json!({"op": "reduction", "id": "r", "args": ["x"], "dtype": "float64",
               "semantic_dtype": "float64", "source_dtype": "float64",
               "accumulator_dtype": "float64", "reduction_type": rtype}),
    ];
    if with_component {
        ops.push(
            json!({"op": "reduction_component", "id": "m2", "args": ["r"],
                        "index": 1, "dtype": "float64", "semantic_dtype": "float64"}),
        );
        ops.push(
            json!({"op": "store", "args": ["m2"], "buffer": 1, "dtype": "float64",
                        "semantic_dtype": "float64", "index": {"op": "linear"},
                        "iteration_scope": "outer"}),
        );
    } else {
        ops.push(
            json!({"op": "store", "args": ["r"], "buffer": 1, "dtype": "float64",
                        "semantic_dtype": "float64", "index": {"op": "linear"},
                        "iteration_scope": "outer"}),
        );
    }
    json!({
        "schema": 3, "index_dtype": "int64", "entrypoint": "cubecl5_f64_red_test",
        "buffers": [
            {"access": "read", "dtype": "float64", "offset": {"op": "constant", "value": 0},
             "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
             "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
            {"access": "write", "dtype": "float64", "offset": {"op": "constant", "value": 0},
             "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
        ],
        "numel": {"op": "scalar", "slot": 0},
        "outer": {"op": "scalar", "slot": 0},
        "reduction_extent": {"op": "scalar", "slot": 1},
        "scalars": [
            {"dtype": "int64", "id": 0, "positive": true},
            {"dtype": "int64", "id": 1, "positive": true}
        ],
        "ops": ops
    })
}

#[test]
fn float64_reductions_build_across_native_plans_and_reject_frozen_f32_templates() {
    let sum = f64_reduction_descriptor("sum", false);
    build_physical(&sum, [256, 1, 1], "shared_tree", 1, 1, "halving").unwrap();
    build_physical(
        &sum,
        [256, 1, 1],
        "shared_tree_compensated",
        1,
        1,
        "halving",
    )
    .unwrap();
    build_physical(&sum, [256, 1, 1], "plane_shared", 2, 1, "halving").unwrap();
    build_physical(&sum, [32, 4, 1], "independent_planes", 1, 1, "halving").unwrap();
    build_physical(&sum, [32, 4, 1], "coalesced_columns", 1, 1, "halving").unwrap();

    // Frozen f32 templates reject float64.
    assert!(
        build_physical(
            &sum,
            [512, 1, 1],
            "plane_shared_reference512",
            1,
            4,
            "adjacent"
        )
        .is_err()
    );
    let mut small_sum = sum.clone();
    small_sum["reduction_extent"] = json!({"op": "constant", "value": 9});
    assert!(
        build_physical_codegen(
            &small_sum,
            [32, 4, 1],
            "independent_planes",
            1,
            1,
            "halving",
            CodegenOptions {
                final_plane: true,
                ..Default::default()
            },
        )
        .is_err()
    );

    for rtype in ["max", "min"] {
        let d = f64_reduction_descriptor(rtype, false);
        build_physical(&d, [256, 1, 1], "shared_tree", 1, 1, "halving").unwrap();
        build_physical(&d, [256, 1, 1], "plane_shared", 2, 1, "halving").unwrap();
    }
    let welf = f64_reduction_descriptor("welford_reduce", true);
    build_physical(&welf, [256, 1, 1], "shared_tree", 1, 1, "halving").unwrap();
    build_physical(&welf, [256, 1, 1], "plane_shared", 2, 1, "lanes").unwrap();

    // Mixed float32 + float64 multi-reduction builds cleanly on native cooperative plans.
    let mixed = json!({
        "schema": 3, "index_dtype": "int64", "entrypoint": "cubecl5_mixed_f32_f64",
        "buffers": [
            {"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
             "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
             "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
            {"access": "read", "dtype": "float64", "offset": {"op": "constant", "value": 0},
             "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
             "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
            {"access": "write", "dtype": "float32", "offset": {"op": "constant", "value": 0},
             "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
            {"access": "write", "dtype": "float64", "offset": {"op": "constant", "value": 0},
             "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
        ],
        "numel": {"op": "scalar", "slot": 0},
        "outer": {"op": "scalar", "slot": 0},
        "reduction_extent": {"op": "scalar", "slot": 1},
        "scalars": [
            {"dtype": "int64", "id": 0, "positive": true},
            {"dtype": "int64", "id": 1, "positive": true}
        ],
        "ops": [
            {"op": "load", "id": "a", "args": [], "buffer": 0, "dtype": "float32",
             "semantic_dtype": "float32",
             "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}},
            {"op": "load", "id": "b", "args": [], "buffer": 1, "dtype": "float64",
             "semantic_dtype": "float64",
             "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}},
            {"op": "reduction", "id": "ra", "args": ["a"], "dtype": "float32",
             "semantic_dtype": "float32", "source_dtype": "float32",
             "accumulator_dtype": "float32", "reduction_type": "sum"},
            {"op": "reduction", "id": "rb", "args": ["b"], "dtype": "float64",
             "semantic_dtype": "float64", "source_dtype": "float64",
             "accumulator_dtype": "float64", "reduction_type": "sum"},
            {"op": "store", "args": ["ra"], "buffer": 2, "dtype": "float32",
             "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
            {"op": "store", "args": ["rb"], "buffer": 3, "dtype": "float64",
             "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"}
        ]
    });
    build_physical(&mixed, [256, 1, 1], "shared_tree", 1, 1, "halving").unwrap();
    build_physical(&mixed, [256, 1, 1], "plane_shared", 1, 1, "halving").unwrap();
}

#[test]
fn integer_bool_prod_any_xor_build_and_compile_to_cuda_and_check_shared_accounting() {
    use cubecl_cpp::{
        shared::{CompilationOptions, CppCompiler},
        target::Cuda,
    };
    use cubecl_runtime::compiler::Compiler;

    let make = |rtype: &str, ty: &str| {
        json!({
            "schema": 3, "index_dtype": "int64",
            "entrypoint": format!("cubecl5_{rtype}_{ty}_test"),
            "buffers": [
                {"access": "read", "dtype": ty, "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                 "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                {"access": "write", "dtype": ty, "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
            ],
            "numel": {"op": "scalar", "slot": 0},
            "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [
                {"dtype": "int64", "id": 0, "positive": true},
                {"dtype": "int64", "id": 1, "positive": true}
            ],
            "ops": [
                {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": ty,
                 "semantic_dtype": ty,
                 "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}},
                {"op": "reduction", "id": "r", "args": ["x"], "dtype": ty,
                 "semantic_dtype": ty, "source_dtype": ty,
                 "accumulator_dtype": ty, "reduction_type": rtype},
                {"op": "store", "args": ["r"], "buffer": 1, "dtype": ty,
                 "semantic_dtype": ty, "index": {"op": "linear"},
                 "iteration_scope": "outer"}
            ]
        })
    };

    let mut compiler = CppCompiler::<Cuda>::default();
    let opts = CompilationOptions::default();

    for (rtype, ty) in [
        ("sum", "int8"),
        ("sum", "int16"),
        ("sum", "int32"),
        ("sum", "int64"),
        ("sum", "uint8"),
        ("sum", "bool"),
        ("prod", "float32"),
        ("prod", "float64"),
        ("prod", "int8"),
        ("prod", "int32"),
        ("prod", "int64"),
        ("prod", "uint8"),
        ("prod", "bool"),
        ("max", "int8"),
        ("max", "int64"),
        ("max", "uint8"),
        ("max", "bool"),
        ("min", "int16"),
        ("min", "int32"),
        ("min", "uint8"),
        ("min", "bool"),
        ("any", "bool"),
        ("xor_sum", "int8"),
        ("xor_sum", "int32"),
        ("xor_sum", "int64"),
        ("xor_sum", "uint8"),
        ("xor_sum", "bool"),
    ] {
        let d = make(rtype, ty);
        for (wg, strat) in [
            ([256, 1, 1], "shared_tree"),
            ([256, 1, 1], "plane_shared"),
            ([32, 4, 1], "independent_planes"),
            ([32, 4, 1], "coalesced_columns"),
        ] {
            let def = build_physical(&d, wg, strat, 1, 1, "halving")
                .unwrap_or_else(|e| panic!("build {rtype}/{ty} {strat}: {e}"));
            let compiled = compiler
                .compile(def, &opts)
                .unwrap_or_else(|e| panic!("compile {rtype}/{ty} {strat}: {e}"));
            // Signed integer sum/prod must never emit UB-prone signed add/mul
            // directly on the signed accumulator type without unsigned wrap.
            if matches!(rtype, "sum" | "prod") && matches!(ty, "int8" | "int16" | "int32" | "int64")
            {
                assert!(
                    compiled.source.contains("uint"),
                    "expected unsigned wrapping reinterpretation in {rtype}/{ty} {strat}:\n{}",
                    compiled.source
                );
            }
            if strat == "independent_planes" {
                assert_eq!(compiled.shared_memory_size, 0);
            }
        }
        // Float-sum-only compensated plan must reject integer/bool sum and all non-sum combiners.
        assert!(
            build_physical(&d, [256, 1, 1], "shared_tree_compensated", 1, 1, "halving").is_err(),
            "shared_tree_compensated must reject {rtype}/{ty}"
        );
    }

    // Verify shared-memory byte accounting against launcher.c's 56 B/unit guard.
    let mut worst_case = SharedArities::default();
    worst_case.record(Combiner {
        kind: CombinerKind::WelfordReduce,
        acc: AccType::F64,
    });
    worst_case.record(Combiner {
        kind: CombinerKind::WelfordReduce,
        acc: AccType::F32,
    });
    worst_case.record(Combiner {
        kind: CombinerKind::Sum,
        acc: AccType::I64,
    });
    worst_case.record(Combiner {
        kind: CombinerKind::Sum,
        acc: AccType::I32,
    });
    // 3*8 (f64) + 3*4 (f32) + 1*8 (i64) + 1*4 (i32) = 48 B/unit (plus 1 more i64 slot for
    // argmax(i64) in Checkpoint 3 -> 56 B/unit <= launcher.c 56 * units, 28672 <= 49152).
    assert_eq!(worst_case.total_bytes(1), 48);
    assert_eq!(worst_case.total_bytes(512), 48 * 512);
    assert!(worst_case.total_bytes(512) + 8 * 512 <= 56 * 512);
    assert!(worst_case.total_bytes(512) + 8 * 512 <= 49152);
}

#[test]
fn arg_reductions_compile_to_cuda_and_verify_worst_case_56b_shared_accounting() {
    use cubecl_cpp::{
        shared::{CompilationOptions, CppCompiler},
        target::Cuda,
    };
    use cubecl_runtime::compiler::Compiler;

    let mut compiler = CppCompiler::<Cuda>::default();
    let opts = CompilationOptions::default();

    for (rtype, val_ty) in [
        ("argmax", "float32"),
        ("argmin", "float64"),
        ("argmax", "int8"),
        ("argmin", "int64"),
        ("argmax", "uint8"),
        ("argmin", "bool"),
        ("argmax_value", "float32"),
        ("argmin_value", "int32"),
        ("argmax_with_value", "float32"),
        ("argmin_with_value", "int64"),
    ] {
        let is_with_val = matches!(rtype, "argmax_with_value" | "argmin_with_value");
        let out_ty = if matches!(rtype, "argmax" | "argmin") {
            "int64"
        } else {
            val_ty
        };
        let mut buffers = vec![
            json!({"access": "read", "dtype": val_ty, "offset": {"op": "constant", "value": 0},
                   "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                   "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]}),
            json!({"access": "write", "dtype": out_ty, "offset": {"op": "constant", "value": 0},
                   "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}),
        ];
        let mut ops = vec![
            json!({"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": val_ty,
                   "semantic_dtype": val_ty,
                   "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}}),
            json!({"op": "reduction", "id": "r", "args": ["x"], "dtype": out_ty,
                   "semantic_dtype": out_ty, "source_dtype": val_ty,
                   "accumulator_dtype": val_ty, "reduction_type": rtype}),
        ];
        if is_with_val {
            buffers.push(json!({"access": "write", "dtype": "int64", "offset": {"op": "constant", "value": 0},
                   "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}));
            ops.push(
                json!({"op": "reduction_component", "id": "v", "args": ["r"], "index": 0,
                   "dtype": val_ty, "semantic_dtype": val_ty}),
            );
            ops.push(
                json!({"op": "reduction_component", "id": "idx", "args": ["r"], "index": 1,
                   "dtype": "int64", "semantic_dtype": "int64"}),
            );
            ops.push(json!({"op": "store", "args": ["v"], "buffer": 1, "dtype": val_ty,
                   "semantic_dtype": val_ty, "index": {"op": "linear"}, "iteration_scope": "outer"}));
            ops.push(json!({"op": "store", "args": ["idx"], "buffer": 2, "dtype": "int64",
                   "semantic_dtype": "int64", "index": {"op": "linear"}, "iteration_scope": "outer"}));
        } else {
            ops.push(json!({"op": "store", "args": ["r"], "buffer": 1, "dtype": out_ty,
                   "semantic_dtype": out_ty, "index": {"op": "linear"}, "iteration_scope": "outer"}));
        }
        let d = json!({
            "schema": 3, "index_dtype": "int64",
            "entrypoint": format!("cubecl5_{rtype}_{val_ty}_test"),
            "buffers": buffers,
            "numel": {"op": "scalar", "slot": 0},
            "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [
                {"dtype": "int64", "id": 0, "positive": true},
                {"dtype": "int64", "id": 1, "positive": true}
            ],
            "ops": ops
        });
        for (wg, strat, vw) in [
            ([256, 1, 1], "shared_tree", 1),
            ([256, 1, 1], "plane_shared", 1),
            ([32, 4, 1], "independent_planes", 1),
            ([32, 4, 1], "coalesced_columns", 1),
        ] {
            let def = build_physical(&d, wg, strat, vw, 1, "halving")
                .unwrap_or_else(|e| panic!("build {rtype}/{val_ty} {strat}: {e}"));
            let compiled = compiler
                .compile(def, &opts)
                .unwrap_or_else(|e| panic!("compile {rtype}/{val_ty} {strat}: {e}"));
            if strat == "independent_planes" {
                assert_eq!(compiled.shared_memory_size, 0);
            }
        }
        if val_ty == "float32" {
            let def = build_physical(&d, [256, 1, 1], "plane_shared", 4, 1, "halving")
                .unwrap_or_else(|e| panic!("vec4 {rtype}/{val_ty}: {e}"));
            compiler.compile(def, &opts).unwrap();
        }
        assert!(
            build_physical(&d, [256, 1, 1], "shared_tree_compensated", 1, 1, "halving").is_err()
        );
    }

    // Exact worst-case 4-reduction shared-memory accounting against launcher.c (56 B/unit <= 49152 B).
    let mut worst = SharedArities::default();
    worst.record(Combiner {
        kind: CombinerKind::WelfordReduce,
        acc: AccType::F64,
    });
    worst.record(Combiner {
        kind: CombinerKind::ArgMaxWithValue,
        acc: AccType::I64,
    });
    worst.record(Combiner {
        kind: CombinerKind::WelfordReduce,
        acc: AccType::F32,
    });
    worst.record(Combiner {
        kind: CombinerKind::Sum,
        acc: AccType::I32,
    });
    assert_eq!(worst.total_bytes(1), 56);
    assert_eq!(worst.total_bytes(512), 56 * 512);
    assert!(worst.total_bytes(512) <= 49152);
}

#[test]
fn indirect_reductions_and_masked_indirect_compile_to_cuda_and_reject_vector_width() {
    use cubecl_core::Compiler;
    use cubecl_cpp::{
        shared::{CompilationOptions, CppCompiler},
        target::Cuda,
    };

    let indirect_desc = json!({
        "schema": 3, "index_dtype": "int64",
        "entrypoint": "cubecl5_indirect_red_test",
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
    });

    let mut masked_indirect_desc = indirect_desc.clone();
    masked_indirect_desc["entrypoint"] = json!("cubecl5_masked_indirect_red_test");
    masked_indirect_desc["ops"] = json!([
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

    let mut compiler = CppCompiler::<Cuda>::default();
    let opts = CompilationOptions::default();

    for desc in [&indirect_desc, &masked_indirect_desc] {
        for (wg, strat) in [
            ([256, 1, 1], "shared_tree"),
            ([256, 1, 1], "shared_tree_compensated"),
            ([256, 1, 1], "plane_shared"),
            ([512, 1, 1], "plane_shared"),
            ([32, 4, 1], "independent_planes"),
            ([32, 4, 1], "coalesced_columns"),
        ] {
            let def = build_physical(desc, wg, strat, 1, 1, "halving")
                .unwrap_or_else(|e| panic!("build indirect {strat}: {e}"));
            let compiled = compiler
                .compile(def, &opts)
                .unwrap_or_else(|e| panic!("compile indirect {strat}: {e}"));
            assert!(
                compiled.source.contains("__trap"),
                "expected RequireOp __trap in indirect reduction CUDA source for {strat}"
            );
        }
        // vector_width > 1 must be refused both in emitter and in plan adapter.
        assert!(build_physical(desc, [256, 1, 1], "plane_shared", 4, 1, "halving").is_err());
        let mut plan_desc = desc.clone();
        plan_desc["semantic_schema"] = json!(3);
        plan_desc["physical_plan"] = json!({
            "version": 2, "strategy": "plane_shared", "workgroup": [256, 1, 1],
            "vector_width": 4, "elements_per_unit": 1, "outputs_per_workgroup": 1,
            "plane_width": 32
        });
        assert!(crate::plan::build(&plan_desc).is_err());
    }
}

#[test]
fn fmax_and_online_softmax_build_and_compile_to_cuda() {
    use cubecl_cpp::{
        shared::{CompilationOptions, CppCompiler},
        target::Cuda,
    };
    use cubecl_runtime::compiler::Compiler;

    let mut compiler = CppCompiler::<Cuda>::default();
    let opts = CompilationOptions::default();

    let idx = json!({"op": "add", "args": [
        {"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]},
        {"op": "reduction"}
    ]});

    // 1. fmax across f32 and f64 on all non-sum-only strategies.
    for ty in ["float32", "float64"] {
        let fmax_desc = json!({
            "schema": 3, "index_dtype": "int64",
            "entrypoint": format!("cubecl5_fmax_{ty}_test"),
            "buffers": [
                {"access": "read", "dtype": ty, "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                 "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                {"access": "write", "dtype": ty, "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
            ],
            "numel": {"op": "scalar", "slot": 0},
            "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [
                {"dtype": "int64", "id": 0, "positive": true},
                {"dtype": "int64", "id": 1, "positive": true}
            ],
            "ops": [
                {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": ty, "semantic_dtype": ty, "index": idx.clone()},
                {"op": "reduction", "id": "r", "args": ["x"], "dtype": ty, "semantic_dtype": ty,
                 "source_dtype": ty, "accumulator_dtype": ty, "reduction_type": "fmax"},
                {"op": "store", "args": ["r"], "buffer": 1, "dtype": ty, "semantic_dtype": ty,
                 "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        for (wg, strat) in [
            ([256, 1, 1], "shared_tree"),
            ([256, 1, 1], "plane_shared"),
            ([32, 4, 1], "independent_planes"),
            ([32, 4, 1], "coalesced_columns"),
        ] {
            let def = build_physical(&fmax_desc, wg, strat, 1, 1, "halving")
                .unwrap_or_else(|e| panic!("build fmax {ty} {strat}: {e}"));
            let compiled = compiler
                .compile(def, &opts)
                .unwrap_or_else(|e| panic!("compile fmax {ty} {strat}: {e}"));
            assert!(
                !compiled.source.contains("max.NaN")
                    && (compiled.source.contains("max(") || compiled.source.contains("fmax")),
                "fmax {ty} {strat} must emit non-NaN-propagating max, not max.NaN"
            );
        }
        // Also verify vector_width > 1, private_accumulators > 1, and plan::build.
        let vw = if ty == "float64" { 2 } else { 4 };
        for (strat, wg, width, accs, pwidth) in [
            ("plane_shared", [256, 1, 1], vw, 1, 32),
            ("plane_shared_load_batch", [256, 1, 1], 1, 4, 32),
            ("shared_tree_multi_accumulator", [256, 1, 1], 1, 4, 0),
        ] {
            let mut plan_desc = fmax_desc.clone();
            plan_desc["semantic_schema"] = json!(3);
            plan_desc["physical_plan"] = json!({
                "version": 2, "strategy": strat, "workgroup": wg,
                "vector_width": width, "elements_per_unit": 1,
                "outputs_per_workgroup": 1, "plane_width": pwidth,
                "private_accumulators": accs
            });
            let def = crate::plan::build(&plan_desc)
                .unwrap_or_else(|e| panic!("plan::build fmax {ty} {strat}: {e}"));
            let _ = compiler.compile(def, &opts).unwrap();
        }
        // Float-sum-only strategies reject fmax.
        assert!(
            build_physical(
                &fmax_desc,
                [256, 1, 1],
                "shared_tree_compensated",
                1,
                1,
                "halving"
            )
            .is_err()
        );
        assert!(
            build_physical(
                &fmax_desc,
                [512, 1, 1],
                "plane_shared_reference512",
                1,
                4,
                "adjacent"
            )
            .is_err()
        );
    }

    // 2. 1-operand and 2-operand online_softmax_reduce across f32 and f64 on all strategies.
    for ty in ["float32", "float64"] {
        for arity in [1usize, 2] {
            let red_args = if arity == 1 {
                json!(["m"])
            } else {
                json!(["m", "s"])
            };
            let os_desc = json!({
                "schema": 3, "index_dtype": "int64",
                "entrypoint": format!("cubecl5_online_softmax_{arity}_{ty}_test"),
                "buffers": [
                    {"access": "read", "dtype": ty, "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                     "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                    {"access": "read", "dtype": ty, "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                     "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                    {"access": "write", "dtype": ty, "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
                    {"access": "write", "dtype": ty, "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
                ],
                "numel": {"op": "scalar", "slot": 0},
                "outer": {"op": "scalar", "slot": 0},
                "reduction_extent": {"op": "scalar", "slot": 1},
                "scalars": [
                    {"dtype": "int64", "id": 0, "positive": true},
                    {"dtype": "int64", "id": 1, "positive": true}
                ],
                "ops": [
                    {"op": "load", "id": "m", "args": [], "buffer": 0, "dtype": ty, "semantic_dtype": ty, "index": idx.clone()},
                    {"op": "load", "id": "s", "args": [], "buffer": 1, "dtype": ty, "semantic_dtype": ty, "index": idx.clone()},
                    {"op": "reduction", "id": "os", "args": red_args, "dtype": ty, "semantic_dtype": ty,
                     "source_dtype": ty, "accumulator_dtype": ty, "reduction_type": "online_softmax_reduce"},
                    {"op": "reduction_component", "id": "om", "args": ["os"], "index": 0, "dtype": ty, "semantic_dtype": ty},
                    {"op": "reduction_component", "id": "osum", "args": ["os"], "index": 1, "dtype": ty, "semantic_dtype": ty},
                    {"op": "store", "args": ["om"], "buffer": 2, "dtype": ty, "semantic_dtype": ty,
                     "index": {"op": "linear"}, "iteration_scope": "outer"},
                    {"op": "store", "args": ["osum"], "buffer": 3, "dtype": ty, "semantic_dtype": ty,
                     "index": {"op": "linear"}, "iteration_scope": "outer"}
                ]
            });
            for (wg, strat) in [
                ([256, 1, 1], "shared_tree"),
                ([256, 1, 1], "plane_shared"),
                ([32, 4, 1], "independent_planes"),
                ([32, 4, 1], "coalesced_columns"),
            ] {
                let def = build_physical(&os_desc, wg, strat, 1, 1, "halving")
                    .unwrap_or_else(|e| panic!("build os{arity} {ty} {strat}: {e}"));
                let _ = compiler
                    .compile(def, &opts)
                    .unwrap_or_else(|e| panic!("compile os{arity} {ty} {strat}: {e}"));
            }
            let vw = if ty == "float64" { 2 } else { 4 };
            for (strat, wg, width, accs, pwidth) in [
                ("plane_shared", [256, 1, 1], vw, 1, 32),
                ("plane_shared_load_batch", [256, 1, 1], 1, 4, 32),
                ("shared_tree_multi_accumulator", [256, 1, 1], 1, 4, 0),
            ] {
                let mut plan_desc = os_desc.clone();
                plan_desc["semantic_schema"] = json!(3);
                plan_desc["physical_plan"] = json!({
                    "version": 2, "strategy": strat, "workgroup": wg,
                    "vector_width": width, "elements_per_unit": 1,
                    "outputs_per_workgroup": 1, "plane_width": pwidth,
                    "private_accumulators": accs
                });
                let def = crate::plan::build(&plan_desc)
                    .unwrap_or_else(|e| panic!("plan::build os{arity} {ty} {strat}: {e}"));
                let _ = compiler.compile(def, &opts).unwrap();
            }
            assert!(
                build_physical(
                    &os_desc,
                    [256, 1, 1],
                    "shared_tree_compensated",
                    1,
                    1,
                    "halving"
                )
                .is_err()
            );
            assert!(
                build_physical(
                    &os_desc,
                    [32, 8, 1],
                    "coalesced_columns_compensated",
                    1,
                    1,
                    "halving"
                )
                .is_err()
            );
            assert!(
                build_physical(
                    &os_desc,
                    [512, 1, 1],
                    "plane_shared_reference512",
                    1,
                    4,
                    "adjacent"
                )
                .is_err()
            );
        }
    }
}

#[test]
fn coalesced_columns_single_pass_fusion_and_compensated_build_to_cuda() {
    use cubecl_cpp::{
        shared::{CompilationOptions, CppCompiler},
        target::Cuda,
    };
    use cubecl_runtime::compiler::Compiler;

    let mut compiler = CppCompiler::<Cuda>::default();
    let opts = CompilationOptions::default();
    let col_idx = json!({
        "op": "add",
        "args": [
            {"op": "linear"},
            {"op": "mul", "args": [{"op": "constant", "value": 64}, {"op": "reduction"}]}
        ]
    });
    // Multi-output column sum (2 independent sums) + reduction-independent
    // reduction-scope store -> fuses into ONE RangeLoopOp in coalesced_columns.
    let multi_and_store = json!({
        "schema": 3,
        "entrypoint": "cubecl5_col_fused_test",
        "index_dtype": "int64",
        "outer": {"op": "constant", "value": 64},
        "numel": {"op": "constant", "value": 64},
        "reduction_extent": {"op": "constant", "value": 256},
        "scalars": [],
        "buffers": [
            {"dtype": "float32", "access": "read", "size": [{"op": "constant", "value": 256}, {"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
            {"dtype": "float32", "access": "write", "size": [{"op": "constant", "value": 256}, {"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
            {"dtype": "float32", "access": "write", "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
            {"dtype": "float32", "access": "write", "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}}
        ],
        "ops": [
            {"id": "t0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": col_idx},
            {"id": "t1", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["t0", "t0"]},
            {"op": "store", "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "reduction", "index": col_idx, "args": ["t1"]},
            {"id": "r0", "op": "reduction", "reduction_type": "sum", "accumulator_dtype": "float32", "source_dtype": "float32", "dtype": "float32", "semantic_dtype": "float32", "args": ["t0"]},
            {"id": "r1", "op": "reduction", "reduction_type": "sum", "accumulator_dtype": "float32", "source_dtype": "float32", "dtype": "float32", "semantic_dtype": "float32", "args": ["t1"]},
            {"op": "store", "buffer": 2, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "outer", "index": {"op": "linear"}, "args": ["r0"]},
            {"op": "store", "buffer": 3, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "outer", "index": {"op": "linear"}, "args": ["r1"]}
        ]
    });
    for (strat, wg) in [
        ("coalesced_columns", [32, 16, 1]),
        ("coalesced_columns_compensated", [32, 8, 1]),
        ("coalesced_columns_compensated", [32, 16, 1]),
    ] {
        let mut plan_desc = multi_and_store.clone();
        plan_desc["semantic_schema"] = json!(3);
        plan_desc["physical_plan"] = json!({
            "version": 2, "strategy": strat, "workgroup": wg,
            "vector_width": 1, "elements_per_unit": 1,
            "outputs_per_workgroup": 32, "plane_width": 0
        });
        let def = crate::plan::build(&plan_desc)
            .unwrap_or_else(|e| panic!("plan::build {strat} {wg:?}: {e}"));
        let src = compiler
            .compile(def, &opts)
            .unwrap_or_else(|e| panic!("compile {strat} {wg:?}: {e}"))
            .to_string();
        // Exactly one `for (` loop over the reduction extent (all 2 sums + pre-store fused).
        assert_eq!(
            src.matches("for(").count(),
            1,
            "{strat} {wg:?} should emit a single fused reduction loop, got:\n{src}"
        );
        if strat == "coalesced_columns_compensated" {
            // Residual scratch doubles shared array size (`32 * y * 2`) and uses
            // column-strided `shared_index` (`* 32 + lane_outer`) for residuals.
            let expected_elems = 32 * wg[1] * 2;
            assert!(
                src.contains(&format!("array<float, {expected_elems}>")),
                "{strat} {wg:?} must size compensated column shared array to {expected_elems}, got:\n{src}"
            );
        }
    }

    // Float64 compensated column reduction builds and compiles cleanly.
    let f64_col = json!({
        "schema": 3,
        "entrypoint": "cubecl5_col_f64_comp_test",
        "index_dtype": "int64",
        "outer": {"op": "constant", "value": 64},
        "numel": {"op": "constant", "value": 64},
        "reduction_extent": {"op": "constant", "value": 256},
        "scalars": [],
        "buffers": [
            {"dtype": "float64", "access": "read", "size": [{"op": "constant", "value": 256}, {"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
            {"dtype": "float64", "access": "write", "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}}
        ],
        "ops": [
            {"id": "t0", "op": "load", "args": [], "buffer": 0, "dtype": "float64", "semantic_dtype": "float64", "index": col_idx},
            {"id": "r0", "op": "reduction", "reduction_type": "sum", "accumulator_dtype": "float64", "source_dtype": "float64", "dtype": "float64", "semantic_dtype": "float64", "args": ["t0"]},
            {"op": "store", "buffer": 1, "dtype": "float64", "semantic_dtype": "float64", "iteration_scope": "outer", "index": {"op": "linear"}, "args": ["r0"]}
        ]
    });
    let f64_def = build_physical(
        &f64_col,
        [32, 8, 1],
        "coalesced_columns_compensated",
        1,
        1,
        "halving",
    )
    .unwrap();
    let f64_src = compiler.compile(f64_def, &opts).unwrap().to_string();
    assert!(f64_src.contains("array<double, 512>"), "{f64_src}");

    // Hazard guard: read_write buffer disables pre-store fusion (must emit 2 loops: reduction + store).
    let mut rw_col = multi_and_store.clone();
    rw_col["buffers"][0]["access"] = json!("read_write");
    rw_col["ops"] = json!([
        {"id": "t0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": col_idx},
        {"id": "t1", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["t0", "t0"]},
        {"op": "store", "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "reduction", "index": col_idx, "args": ["t1"]},
        {"id": "r0", "op": "reduction", "reduction_type": "sum", "accumulator_dtype": "float32", "source_dtype": "float32", "dtype": "float32", "semantic_dtype": "float32", "args": ["t0"]},
        {"op": "store", "buffer": 2, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "outer", "index": {"op": "linear"}, "args": ["r0"]}
    ]);
    rw_col["buffers"] = json!([
        {"dtype": "float32", "access": "read_write", "size": [{"op": "constant", "value": 256}, {"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"dtype": "float32", "access": "write", "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}}
    ]);
    rw_col["ops"][4]["buffer"] = json!(1);
    let rw_def = build_physical(&rw_col, [32, 8, 1], "coalesced_columns", 1, 1, "halving").unwrap();
    let rw_src = compiler.compile(rw_def, &opts).unwrap().to_string();
    assert_eq!(
        rw_src.matches("for(").count(),
        2,
        "read_write column reduction must not fuse pre-store into reduction pass:\n{rw_src}"
    );

    // Reduction-dependent reduction-scope store must stay in post-reduction store pass (2 loops).
    let dep_store = json!({
        "schema": 3,
        "entrypoint": "cubecl5_col_dep_store_test",
        "index_dtype": "int64",
        "outer": {"op": "constant", "value": 64},
        "numel": {"op": "constant", "value": 64},
        "reduction_extent": {"op": "constant", "value": 256},
        "scalars": [],
        "buffers": [
            {"dtype": "float32", "access": "read", "size": [{"op": "constant", "value": 256}, {"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
            {"dtype": "float32", "access": "write", "size": [{"op": "constant", "value": 256}, {"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}}
        ],
        "ops": [
            {"id": "t0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": col_idx},
            {"id": "r0", "op": "reduction", "reduction_type": "sum", "accumulator_dtype": "float32", "source_dtype": "float32", "dtype": "float32", "semantic_dtype": "float32", "args": ["t0"]},
            {"id": "t1", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["t0", "r0"]},
            {"op": "store", "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "reduction", "index": col_idx, "args": ["t1"]}
        ]
    });
    let dep_def =
        build_physical(&dep_store, [32, 8, 1], "coalesced_columns", 1, 1, "halving").unwrap();
    let dep_src = compiler.compile(dep_def, &opts).unwrap().to_string();
    assert_eq!(
        dep_src.matches("for(").count(),
        2,
        "reduction-dependent store must stay in second loop:\n{dep_src}"
    );

    // Dependent 2-layer column reduction (r1 depends on r0) must emit 2 separate loops.
    let two_layer = json!({
        "schema": 3,
        "entrypoint": "cubecl5_col_two_layer_test",
        "index_dtype": "int64",
        "outer": {"op": "constant", "value": 64},
        "numel": {"op": "constant", "value": 64},
        "reduction_extent": {"op": "constant", "value": 256},
        "scalars": [],
        "buffers": [
            {"dtype": "float32", "access": "read", "size": [{"op": "constant", "value": 256}, {"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
            {"dtype": "float32", "access": "write", "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}}
        ],
        "ops": [
            {"id": "t0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": col_idx},
            {"id": "r0", "op": "reduction", "reduction_type": "sum", "accumulator_dtype": "float32", "source_dtype": "float32", "dtype": "float32", "semantic_dtype": "float32", "args": ["t0"]},
            {"id": "t1", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["t0", "r0"]},
            {"id": "t2", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["t1", "t1"]},
            {"id": "r1", "op": "reduction", "reduction_type": "sum", "accumulator_dtype": "float32", "source_dtype": "float32", "dtype": "float32", "semantic_dtype": "float32", "args": ["t2"]},
            {"op": "store", "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "outer", "index": {"op": "linear"}, "args": ["r1"]}
        ]
    });
    let def2 = build_physical(
        &two_layer,
        [32, 16, 1],
        "coalesced_columns_compensated",
        1,
        1,
        "halving",
    )
    .unwrap();
    let src2 = compiler.compile(def2, &opts).unwrap().to_string();
    assert_eq!(
        src2.matches("for(").count(),
        2,
        "dependent 2-layer column reduction must emit 2 loops, got:\n{src2}"
    );
}
