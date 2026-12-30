//! Unit tests for semantic op validation across integers, floats, FP8, and float64.

use super::*;
use serde_json::{Value, json};
use std::collections::HashMap;

fn check(ops: Value) -> Result<(), Error> {
    validate_ops(
        ops.as_array().unwrap(),
        &[],
        &[],
        &mut HashMap::new(),
        0,
        true,
    )
}

fn check_no_fp8(ops: Value) -> Result<(), Error> {
    validate_ops(
        ops.as_array().unwrap(),
        &[],
        &[],
        &mut HashMap::new(),
        0,
        false,
    )
}

fn constant_op(id: &str, ty: &str, value: Value) -> Value {
    json!({"id": id, "op": "constant", "args": [], "dtype": ty, "semantic_dtype": ty, "value": value})
}

fn buffer_contract(access: &[&str], ops: Value) -> Result<(), Error> {
    let buffers: Vec<Value> = access.iter().map(|a| json!({"access": a})).collect();
    check_buffers(&buffers, ops.as_array().unwrap(), true)
}

#[test]
fn buffer_contract_admits_several_outputs_and_names_each_violation() {
    let load = |b: u64| json!({"op": "load", "buffer": b});
    let store = |b: u64| json!({"op": "store", "buffer": b});
    buffer_contract(&["read", "write"], json!([load(0), store(1)])).unwrap();
    buffer_contract(
        &["read", "read", "write", "write", "write"],
        json!([load(0), load(1), store(2), store(3), store(4)]),
    )
    .unwrap();
    // A store inside a masked body counts as that buffer's one store.
    buffer_contract(
        &["read", "write"],
        json!([load(0), {"op": "masked", "body": [store(1)]}]),
    )
    .unwrap();
    // A pointwise kernel may fill an output, then store to it again under a mask.
    let buffers = [json!({"access": "read"}), json!({"access": "write"})];
    let fill_then_predicated = json!([load(0), store(1), {"op": "masked", "body": [store(1)]}]);
    check_buffers(&buffers, fill_then_predicated.as_array().unwrap(), false).unwrap();
    let error = |access: &[&str], ops| buffer_contract(access, ops).unwrap_err().to_string();
    assert_eq!(
        error(&["read", "write"], json!([load(0), store(0)])),
        "store into input buffer 0"
    );
    assert_eq!(
        error(&["read", "write"], json!([load(1), store(1)])),
        "load from output buffer 1"
    );
    assert_eq!(
        error(&["read", "write", "write"], json!([load(0), store(1)])),
        "output buffer 2 is never written"
    );
    assert_eq!(
        error(&["read", "write"], json!([load(0), store(1), store(1)])),
        "output buffer 1 is written by 2 stores"
    );
    assert_eq!(
        error(&["write", "read"], json!([store(0), load(1)])),
        "buffer 1 has access read, expected write: inputs precede outputs"
    );
    assert_eq!(
        error(&["read"], json!([load(0)])),
        "descriptor declares no output buffer"
    );
    let mut access = vec!["read"; MAX_BUFFERS];
    access.push("write");
    assert_eq!(
        error(&access, json!([])),
        format!("17 buffers declared, outside 1..={MAX_BUFFERS}")
    );
}

#[test]
fn bitcast_requires_equal_sizes() {
    let bitcast = |ty: &str| {
        json!([
            constant_op("c", "int32", json!(7)),
            {"id": "b", "op": "bitcast", "args": ["c"], "dtype": ty, "semantic_dtype": ty},
        ])
    };
    check(bitcast("float32")).unwrap();
    assert!(
        check(json!([
            constant_op("c", "uint8", json!(2)),
            {"id": "b", "op": "bitcast", "args": ["c"], "dtype": "bool", "semantic_dtype": "bool"},
        ]))
        .is_err()
    );
    let error = check(bitcast("int16")).unwrap_err().to_string();
    assert_eq!(error, "bitcast requires equal sizes");
}

#[test]
fn integer_ops_require_one_operand_dtype() {
    let add = |a: &str, b: &str, op: &str| {
        json!([
            constant_op("a", a, json!(1)),
            constant_op("b", b, json!(2)),
            {"id": "c", "op": op, "args": ["a", "b"], "dtype": a, "semantic_dtype": a},
        ])
    };
    check(add("int8", "int8", "add")).unwrap();
    check(add("uint8", "uint8", "bitwise_right_shift")).unwrap();
    assert!(check(add("int8", "int16", "add")).is_err());
    assert!(check(add("float32", "float32", "floordiv")).is_err());
    let bools = json!([
        constant_op("a", "bool", json!(true)),
        {"id": "c", "op": "add", "args": ["a", "a"], "dtype": "bool", "semantic_dtype": "bool"},
    ]);
    assert!(check(bools).is_err());
}

#[test]
fn abs_takes_numbers_but_not_bool() {
    let abs = |ty: &str, value: Value| {
        json!([
            constant_op("a", ty, value),
            {"id": "b", "op": "abs", "args": ["a"], "dtype": ty, "semantic_dtype": ty},
        ])
    };
    for ty in ["float32", "int8", "int16", "int32", "int64", "uint8"] {
        check(abs(ty, json!(1))).unwrap();
    }
    let error = check(abs("bool", json!(true))).unwrap_err().to_string();
    assert!(error.starts_with("abs over bool requires"), "{error}");
}

#[test]
fn explicit_rounding_ops_take_floats_only() {
    let float = |v: f64| constant_op("x", "float32", json!(v));
    check(json!([
        float(1.5),
        {"id": "f", "op": "fma", "args": ["x", "x", "x"], "dtype": "float32", "semantic_dtype": "float32"},
        {"id": "m", "op": "mul_rn", "args": ["x", "x"], "dtype": "float32", "semantic_dtype": "float32"},
        {"id": "d", "op": "div_rn", "args": ["x", "x"], "dtype": "float32", "semantic_dtype": "float32"},
    ]))
    .unwrap();
    let int_fma = json!([
        constant_op("a", "int32", json!(2)),
        {"id": "f", "op": "fma", "args": ["a", "a", "a"], "dtype": "int32", "semantic_dtype": "int32"},
    ]);
    let error = check(int_fma).unwrap_err().to_string();
    assert!(error.contains("fma") && error.contains("int32"), "{error}");
    let two = json!([
        float(1.5),
        {"id": "f", "op": "fma", "args": ["x", "x"], "dtype": "float32", "semantic_dtype": "float32"},
    ]);
    assert_eq!(check(two).unwrap_err().to_string(), "operation arity");
}

#[test]
fn float_remainders_take_floats_and_mod_takes_integers_too() {
    let rem = |op: &str, ty: &str, value: Value| {
        json!([
            constant_op("a", ty, value),
            {"id": "r", "op": op, "args": ["a", "a"], "dtype": ty, "semantic_dtype": ty},
        ])
    };
    check(rem("fmod", "float32", json!(1.5))).unwrap();
    check(rem("mod", "float32", json!(1.5))).unwrap();
    check(rem("mod", "int32", json!(3))).unwrap();
    let error = check(rem("fmod", "int32", json!(3)))
        .unwrap_err()
        .to_string();
    assert!(error.contains("fmod") && error.contains("int32"), "{error}");
    for op in ["fmod", "mod"] {
        let error = check(rem(op, "bool", json!(true))).unwrap_err().to_string();
        assert!(error.contains(op) && error.contains("bool"), "{error}");
    }
}

#[test]
fn rounding_and_isinf_take_floats_only() {
    let unary = |op: &str, ty: &str, result: &str, value: Value| {
        json!([
            constant_op("a", ty, value),
            {"id": "r", "op": op, "args": ["a"], "dtype": result, "semantic_dtype": result},
        ])
    };
    for op in ["floor", "ceil", "trunc", "round"] {
        check(unary(op, "float32", "float32", json!(1.5))).unwrap();
        let error = check(unary(op, "bool", "bool", json!(true)))
            .unwrap_err()
            .to_string();
        assert!(error.contains(op) && error.contains("bool"), "{error}");
        // Integer operands never reach the descriptor: the front end
        // returns them unchanged.
        assert!(check(unary(op, "int32", "int32", json!(3))).is_err());
    }
    check(unary("isinf", "float32", "bool", json!(1.5))).unwrap();
    assert!(check(unary("isinf", "float32", "float32", json!(1.5))).is_err());
}

#[test]
fn log_takes_floats_only() {
    let unary = |ty: &str, result: &str, value: Value| {
        json!([
            constant_op("a", ty, value),
            {"id": "r", "op": "log", "args": ["a"], "dtype": result, "semantic_dtype": result},
        ])
    };
    check(unary("float32", "float32", json!(1.5))).unwrap();
    for (ty, value) in [
        ("int32", json!(3)),
        ("int64", json!(3)),
        ("bool", json!(true)),
    ] {
        let error = check(unary(ty, ty, value)).unwrap_err().to_string();
        assert!(error.contains("log") && error.contains(ty), "{error}");
    }
    assert!(check(unary("float32", "int32", json!(1.5))).is_err());
    let two = json!([
        constant_op("a", "float32", json!(1.5)),
        {"id": "r", "op": "log", "args": ["a", "a"], "dtype": "float32", "semantic_dtype": "float32"},
    ]);
    assert_eq!(check(two).unwrap_err().to_string(), "operation arity");
}

#[test]
fn transcendental_ops_take_floats_only_and_check_arity() {
    let unaries = [
        "exp2", "expm1", "log2", "log10", "log1p", "tan", "tanh", "sinh", "cosh", "asin", "acos",
        "atan", "asinh", "acosh", "atanh", "erf", "erfc", "erfinv", "lgamma",
    ];
    let binaries = ["pow", "atan2", "hypot"];

    for op in unaries {
        check(json!([
            constant_op("a", "float32", json!(0.5)),
            {"id": "r", "op": op, "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
        ]))
        .unwrap();
        for (ty, value) in [
            ("int32", json!(2)),
            ("int64", json!(2)),
            ("bool", json!(true)),
        ] {
            let error = check(json!([
                constant_op("a", ty, value),
                {"id": "r", "op": op, "args": ["a"], "dtype": ty, "semantic_dtype": ty},
            ]))
            .unwrap_err()
            .to_string();
            assert!(error.contains(op) && error.contains(ty), "{error}");
        }
        let bad_arity = check(json!([
            constant_op("a", "float32", json!(0.5)),
            {"id": "r", "op": op, "args": ["a", "a"], "dtype": "float32", "semantic_dtype": "float32"},
        ]))
        .unwrap_err()
        .to_string();
        assert_eq!(bad_arity, "operation arity");
    }

    for op in binaries {
        check(json!([
            constant_op("a", "float32", json!(1.5)),
            constant_op("b", "float32", json!(2.0)),
            {"id": "r", "op": op, "args": ["a", "b"], "dtype": "float32", "semantic_dtype": "float32"},
        ]))
        .unwrap();
        for (ty, value) in [
            ("int32", json!(2)),
            ("int64", json!(2)),
            ("bool", json!(true)),
        ] {
            let error = check(json!([
                constant_op("a", ty, value.clone()),
                constant_op("b", ty, value),
                {"id": "r", "op": op, "args": ["a", "b"], "dtype": ty, "semantic_dtype": ty},
            ]))
            .unwrap_err()
            .to_string();
            assert!(error.contains(op) && error.contains(ty), "{error}");
        }
        let bad_arity = check(json!([
            constant_op("a", "float32", json!(1.5)),
            {"id": "r", "op": op, "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
        ]))
        .unwrap_err()
        .to_string();
        assert_eq!(bad_arity, "operation arity");
    }
}

#[test]
fn fp8_cast_overflow_bitcast_and_allow_fp8_rules() {
    // Valid FP8 casts and overflow policies.
    check(json!([
        constant_op("x", "float32", json!(1.5)),
        {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
         "semantic_dtype": "float8_e4m3fn", "overflow": "saturate_finite"},
        {"id": "b", "op": "cast", "args": ["x"], "dtype": "float8_e5m2",
         "semantic_dtype": "float8_e5m2", "overflow": "saturate_finite"},
        {"id": "c", "op": "cast", "args": ["x"], "dtype": "float8_e5m2",
         "semantic_dtype": "float8_e5m2", "overflow": "overflow_to_inf"},
        {"id": "d", "op": "cast", "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
        {"id": "e", "op": "cast", "args": ["a"], "dtype": "float8_e5m2",
         "semantic_dtype": "float8_e5m2", "overflow": "overflow_to_inf"},
        {"id": "f", "op": "bitcast", "args": ["a"], "dtype": "uint8", "semantic_dtype": "uint8"},
        {"id": "g", "op": "bitcast", "args": ["f"], "dtype": "float8_e5m2",
         "semantic_dtype": "float8_e5m2"},
        {"id": "h", "op": "bitcast", "args": ["g"], "dtype": "int8", "semantic_dtype": "int8"},
    ]))
    .unwrap();

    // Invalid overflow policies (missing, null, wrong policy for e4m3, present on non-fp8).
    for bad in [
        json!([
            constant_op("x", "float32", json!(1.5)),
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
             "semantic_dtype": "float8_e4m3fn"},
        ]),
        json!([
            constant_op("x", "float32", json!(1.5)),
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
             "semantic_dtype": "float8_e4m3fn", "overflow": "overflow_to_inf"},
        ]),
        json!([
            constant_op("x", "float32", json!(1.5)),
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e5m2",
             "semantic_dtype": "float8_e5m2", "overflow": null},
        ]),
        json!([
            constant_op("x", "float8_e4m3fn", json!(1.5)),
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float32",
             "semantic_dtype": "float32", "overflow": "saturate_finite"},
        ]),
        json!([
            constant_op("x", "float32", json!(1.5)),
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float16",
             "semantic_dtype": "float16", "overflow": null},
        ]),
        // Same-format FP8 cast rejected.
        json!([
            constant_op("x", "float8_e4m3fn", json!(1.5)),
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
             "semantic_dtype": "float8_e4m3fn", "overflow": "saturate_finite"},
        ]),
        // FP8 bitcast to bool or wrong size rejected.
        json!([
            constant_op("x", "float8_e4m3fn", json!(1.5)),
            {"id": "a", "op": "bitcast", "args": ["x"], "dtype": "bool", "semantic_dtype": "bool"},
        ]),
        json!([
            constant_op("x", "float8_e4m3fn", json!(1.5)),
            {"id": "a", "op": "bitcast", "args": ["x"], "dtype": "int16", "semantic_dtype": "int16"},
        ]),
        // FP8 arithmetic rejected.
        json!([
            constant_op("x", "float8_e4m3fn", json!(1.5)),
            {"id": "a", "op": "add", "args": ["x", "x"], "dtype": "float8_e4m3fn",
             "semantic_dtype": "float8_e4m3fn"},
        ]),
        // FP8 dtype != semantic_dtype rejected across all ops (F01).
        json!([
            constant_op("x", "float32", json!(1.5)),
            {"id": "a", "op": "add", "args": ["x", "x"], "dtype": "float32",
             "semantic_dtype": "float8_e4m3fn"},
        ]),
        json!([
            {"id": "x", "op": "constant", "args": [], "value": 1.5,
             "dtype": "float8_e5m2", "semantic_dtype": "float32"},
        ]),
        json!([
            constant_op("x", "float32", json!(1.5)),
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
             "semantic_dtype": "float8_e5m2", "overflow": "saturate_finite"},
        ]),
    ] {
        assert!(check(bad.clone()).is_err(), "expected rejection: {bad}");
    }

    // float64 scalar_value -> fp8 rejected.
    let scalars = vec![json!({"dtype": "float64", "id": 0, "positive": false})];
    let f64_to_fp8 = json!([
        {"id": "s", "op": "scalar_value", "args": [], "slot": 0,
         "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "c", "op": "cast", "args": ["s"], "dtype": "float8_e4m3fn",
         "semantic_dtype": "float8_e4m3fn", "overflow": "saturate_finite"},
    ]);
    assert!(
        validate_ops(
            f64_to_fp8.as_array().unwrap(),
            &[],
            &scalars,
            &mut HashMap::new(),
            0,
            true,
        )
        .is_err()
    );

    // allow_fp8 = false rejects FP8 both at top level and recursively inside masked.
    let transient_fp8 = json!([
        constant_op("x", "float32", json!(1.5)),
        {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e4m3fn",
         "semantic_dtype": "float8_e4m3fn", "overflow": "saturate_finite"},
        {"id": "b", "op": "cast", "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
    ]);
    check(transient_fp8.clone()).unwrap();
    assert!(check_no_fp8(transient_fp8).is_err());

    let masked_transient_fp8 = json!([
        constant_op("m", "bool", json!(true)),
        constant_op("x", "float32", json!(1.5)),
        {"id": "r", "op": "masked", "args": ["m"], "dtype": "float32", "semantic_dtype": "float32",
         "other": 0.0, "result": "b", "body": [
            {"id": "a", "op": "cast", "args": ["x"], "dtype": "float8_e5m2",
             "semantic_dtype": "float8_e5m2", "overflow": "overflow_to_inf"},
            {"id": "b", "op": "cast", "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
         ]},
    ]);
    check(masked_transient_fp8.clone()).unwrap();
    assert!(check_no_fp8(masked_transient_fp8).is_err());
}

#[test]
fn float64_ops_bitcast_ldexp_casts_and_fp8_refusal() {
    check(json!([
        constant_op("x", "float64", json!(1.5)),
        constant_op("y", "float64", json!(2.25)),
        constant_op("e", "int32", json!(-3)),
        {"id": "sum", "op": "add", "args": ["x", "y"], "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "rec", "op": "reciprocal", "args": ["sum"], "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "fma", "op": "fma", "args": ["x", "y", "rec"], "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "exp", "op": "exp2", "args": ["fma"], "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "ld", "op": "ldexp", "args": ["exp", "e"], "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "bits", "op": "bitcast", "args": ["ld"], "dtype": "int64", "semantic_dtype": "int64"},
        {"id": "back", "op": "bitcast", "args": ["bits"], "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "cmp", "op": "lt", "args": ["back", "y"], "dtype": "bool", "semantic_dtype": "bool"},
        {"id": "i32v", "op": "cast", "args": ["back"], "dtype": "int32", "semantic_dtype": "int32"},
        {"id": "f64_from_i32", "op": "cast", "args": ["i32v"], "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "bf16v", "op": "cast", "args": ["f64_from_i32"], "dtype": "bfloat16", "semantic_dtype": "bfloat16"},
    ]))
    .unwrap();

    // float64 bitcast to mismatched width rejected.
    assert!(
        check(json!([
            constant_op("x", "float64", json!(1.5)),
            {"id": "b", "op": "bitcast", "args": ["x"], "dtype": "int32", "semantic_dtype": "int32"},
        ]))
        .is_err()
    );

    // ldexp requires float + int32 -> same float.
    for bad in [
        json!([
            constant_op("x", "float64", json!(1.5)),
            constant_op("e", "int64", json!(2)),
            {"id": "r", "op": "ldexp", "args": ["x", "e"], "dtype": "float64", "semantic_dtype": "float64"},
        ]),
        json!([
            constant_op("x", "int32", json!(1)),
            constant_op("e", "int32", json!(2)),
            {"id": "r", "op": "ldexp", "args": ["x", "e"], "dtype": "int32", "semantic_dtype": "int32"},
        ]),
        json!([
            constant_op("x", "float64", json!(1.5)),
            constant_op("e", "int32", json!(2)),
            {"id": "r", "op": "ldexp", "args": ["x", "e"], "dtype": "float32", "semantic_dtype": "float32"},
        ]),
    ] {
        assert!(check(bad.clone()).is_err(), "expected rejection: {bad}");
    }

    // float64 <-> fp8 remains rejected in both directions.
    for fp8 in ["float8_e4m3fn", "float8_e5m2"] {
        assert!(
            check(json!([
                constant_op("x", "float64", json!(1.5)),
                {"id": "c", "op": "cast", "args": ["x"], "dtype": fp8, "semantic_dtype": fp8, "overflow": "saturate_finite"},
            ]))
            .is_err()
        );
        assert!(
            check(json!([
                constant_op("x", fp8, json!(1.5)),
                {"id": "c", "op": "cast", "args": ["x"], "dtype": "float64", "semantic_dtype": "float64"},
            ]))
            .is_err()
        );
    }
}

#[test]
fn max_min_index_validation_and_positivity() {
    let scalars = vec![
        json!({"dtype": "int64", "id": 0, "positive": true}),
        json!({"dtype": "int64", "id": 1, "positive": false}),
    ];
    // max with at least one positive branch is accepted as a floor_div / mod divisor.
    let max_pos = json!({
        "op": "floor_div",
        "args": [
            {"op": "linear"},
            {"op": "max", "args": [{"op": "constant", "value": 1}, {"op": "add", "args": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": -1}]}]}
        ]
    });
    check_index(&max_pos, &scalars, true).unwrap();

    // min with all positive branches is accepted as a divisor.
    let min_pos = json!({
        "op": "mod",
        "args": [
            {"op": "linear"},
            {"op": "min", "args": [{"op": "constant", "value": 4}, {"op": "scalar", "slot": 0}]}
        ]
    });
    check_index(&min_pos, &scalars, true).unwrap();

    // min with any non-positive branch is rejected as a divisor.
    let min_nonpos = json!({
        "op": "floor_div",
        "args": [
            {"op": "linear"},
            {"op": "min", "args": [{"op": "constant", "value": 4}, {"op": "scalar", "slot": 1}]}
        ]
    });
    assert!(check_index(&min_nonpos, &scalars, true).is_err());

    // max with no positive branch is rejected as a divisor.
    let max_nonpos = json!({
        "op": "floor_div",
        "args": [
            {"op": "linear"},
            {"op": "max", "args": [{"op": "constant", "value": 0}, {"op": "scalar", "slot": 1}]}
        ]
    });
    assert!(check_index(&max_nonpos, &scalars, true).is_err());

    // Arity < 2 is rejected for max and min.
    for op in ["max", "min"] {
        let bad_arity = json!({"op": op, "args": [{"op": "constant", "value": 1}]});
        assert!(check_index(&bad_arity, &scalars, false).is_err());
    }
}

#[test]
fn abs_where_predicate_validation_and_positivity() {
    let scalars = vec![
        json!({"dtype": "int64", "id": 0, "positive": true}),
        json!({"dtype": "int64", "id": 1, "positive": false}),
    ];
    // Valid nested abs + where with compound predicate.
    let valid = json!({
        "op": "where",
        "args": [
            {
                "op": "and",
                "args": [
                    {"op": "lt", "args": [{"op": "linear"}, {"op": "scalar", "slot": 0}]},
                    {"op": "not", "args": [{"op": "eq", "args": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 0}]}]}
                ]
            },
            {"op": "abs", "args": [{"op": "add", "args": [{"op": "linear"}, {"op": "constant", "value": -4}]}]},
            {"op": "scalar", "slot": 0}
        ]
    });
    check_index(&valid, &scalars, true).unwrap();

    // where with both branches structurally positive is accepted as a divisor.
    let where_pos_div = json!({
        "op": "floor_div",
        "args": [
            {"op": "linear"},
            {
                "op": "where",
                "args": [
                    {"op": "lt", "args": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 0}]},
                    {"op": "scalar", "slot": 0},
                    {"op": "constant", "value": 3}
                ]
            }
        ]
    });
    check_index(&where_pos_div, &scalars, true).unwrap();

    // abs and where with a non-positive branch are rejected as structural divisors.
    let abs_div = json!({
        "op": "floor_div",
        "args": [{"op": "linear"}, {"op": "abs", "args": [{"op": "scalar", "slot": 1}]}]
    });
    assert!(check_index(&abs_div, &scalars, true).is_err());

    let where_nonpos_div = json!({
        "op": "mod",
        "args": [
            {"op": "linear"},
            {
                "op": "where",
                "args": [
                    {"op": "bool_constant", "value": true},
                    {"op": "scalar", "slot": 0},
                    {"op": "scalar", "slot": 1}
                ]
            }
        ]
    });
    assert!(check_index(&where_nonpos_div, &scalars, true).is_err());

    // Inactive where branch with invalid divisor is still rejected (eager validation).
    let bad_inactive = json!({
        "op": "where",
        "args": [
            {"op": "bool_constant", "value": true},
            {"op": "constant", "value": 1},
            {"op": "floor_div", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}
        ]
    });
    assert!(check_index(&bad_inactive, &scalars, true).is_err());

    // Type mismatches, arity errors, and i64::MIN constant are rejected.
    for bad in [
        json!({"op": "abs", "args": []}),
        json!({"op": "abs", "args": [{"op": "constant", "value": 1}, {"op": "constant", "value": 2}]}),
        json!({"op": "where", "args": [{"op": "constant", "value": 1}, {"op": "constant", "value": 2}, {"op": "constant", "value": 3}]}),
        json!({"op": "where", "args": [{"op": "bool_constant", "value": true}, {"op": "bool_constant", "value": false}, {"op": "constant", "value": 3}]}),
        json!({"op": "lt", "args": [{"op": "constant", "value": 1}, {"op": "constant", "value": 2}]}),
        json!({"op": "constant", "value": i64::MIN}),
        // Statically evaluable constant overflow (including inactive where branches
        // and intermediate n-ary folds crossing i64::MIN).
        json!({
            "op": "where",
            "args": [
                {"op": "bool_constant", "value": true},
                {"op": "constant", "value": 1},
                {"op": "add", "args": [{"op": "constant", "value": i64::MAX}, {"op": "constant", "value": 1}]}
            ]
        }),
        json!({
            "op": "where",
            "args": [
                {"op": "bool_constant", "value": true},
                {"op": "constant", "value": 1},
                {
                    "op": "add",
                    "args": [
                        {"op": "constant", "value": -i64::MAX},
                        {"op": "constant", "value": -1},
                        {"op": "constant", "value": 1}
                    ]
                }
            ]
        }),
    ] {
        assert!(check_index(&bad, &scalars, true).is_err());
    }
}

#[test]
fn read_write_and_partial_write_buffer_contracts() {
    let lin = json!({"op": "linear"});
    let shifted = json!({"op": "add", "args": [{"op": "linear"}, {"op": "constant", "value": 1}]});
    let indirect = json!({"op": "value", "id": "i0"});
    let load =
        |id: &str, b: u64, idx: Value| json!({"id": id, "op": "load", "buffer": b, "index": idx});
    let store = |b: u64, idx: Value, args: Value| json!({"op": "store", "buffer": b, "index": idx, "args": args});

    // Valid read -> read_write -> write order and single read_write buffer.
    let valid_rw = [
        json!({"access": "read"}),
        json!({"access": "read_write"}),
        json!({"access": "write", "partial_write": true}),
    ];
    check_buffers(
        &valid_rw,
        json!([
            load("v0", 0, lin.clone()),
            load("v1", 1, lin.clone()),
            store(1, lin.clone(), json!(["v1"])),
            store(2, lin.clone(), json!(["v0"]))
        ])
        .as_array()
        .unwrap(),
        false,
    )
    .unwrap();
    check_buffers(
        &[json!({"access": "read_write"})],
        json!([
            load("v0", 0, lin.clone()),
            store(0, lin.clone(), json!(["v0"]))
        ])
        .as_array()
        .unwrap(),
        false,
    )
    .unwrap();

    // Ordering violations.
    assert!(
        check_buffers(
            &[json!({"access": "read_write"}), json!({"access": "read"})],
            json!([
                load("v0", 0, lin.clone()),
                load("v1", 1, lin.clone()),
                store(0, lin.clone(), json!(["v0"]))
            ])
            .as_array()
            .unwrap(),
            false,
        )
        .is_err()
    );
    assert!(
        check_buffers(
            &[json!({"access": "write"}), json!({"access": "read_write"})],
            json!([
                load("v0", 1, lin.clone()),
                store(0, lin.clone(), json!(["v0"])),
                store(1, lin.clone(), json!(["v0"]))
            ])
            .as_array()
            .unwrap(),
            false,
        )
        .is_err()
    );

    // partial_write only valid on write buffers.
    assert!(
        check_buffers(
            &[json!({"access": "read_write", "partial_write": true})],
            json!([
                load("v0", 0, lin.clone()),
                store(0, lin.clone(), json!(["v0"]))
            ])
            .as_array()
            .unwrap(),
            false,
        )
        .is_err()
    );
    // partial_write allows multiple stores at the exact same direct index (e.g. fill + masked),
    // but refuses multiple distinct store index expressions (linear vs linear + 1) or indirect indices.
    check_buffers(
        &[json!({"access": "write", "partial_write": true})],
        json!([
            store(0, lin.clone(), json!(["v0"])),
            {"op": "masked", "args": ["m"], "body": [store(0, lin.clone(), json!(["v1"]))]}
        ])
        .as_array()
        .unwrap(),
        false,
    )
    .unwrap();
    let err = check_buffers(
        &[json!({"access": "write", "partial_write": true})],
        json!([
            store(0, lin.clone(), json!(["v0"])),
            store(0, shifted.clone(), json!(["v1"]))
        ])
        .as_array()
        .unwrap(),
        false,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("multiple distinct store index expressions"),
        "{err}"
    );
    assert!(
        check_buffers(
            &[json!({"access": "write", "partial_write": true})],
            json!([store(0, indirect.clone(), json!(["v0"]))])
                .as_array()
                .unwrap(),
            false,
        )
        .is_err()
    );

    // Missing load on read_write.
    assert!(
        check_buffers(
            &[json!({"access": "read_write"})],
            json!([store(0, lin.clone(), json!(["v0"]))])
                .as_array()
                .unwrap(),
            false,
        )
        .is_err()
    );

    // Store before load on read_write (top-level and across masked block).
    assert!(
        check_buffers(
            &[json!({"access": "read_write"})],
            json!([
                load("v0", 0, lin.clone()),
                store(0, lin.clone(), json!(["v0"])),
                load("v1", 0, lin.clone())
            ])
            .as_array()
            .unwrap(),
            false,
        )
        .is_err()
    );
    assert!(
        check_buffers(
            &[json!({"access": "read_write"})],
            json!([
                load("v0", 0, lin.clone()),
                {"op": "masked", "body": [store(0, lin.clone(), json!(["v0"]))]},
                load("v1", 0, lin.clone())
            ])
            .as_array()
            .unwrap(),
            false,
        )
        .is_err()
    );

    // Mismatched or indirect index on read_write (catches x[1:].copy_(x[:-1])).
    assert!(
        check_buffers(
            &[json!({"access": "read_write"})],
            json!([load("v0", 0, lin.clone()), store(0, shifted, json!(["v0"]))])
                .as_array()
                .unwrap(),
            false,
        )
        .is_err()
    );
    assert!(
        check_buffers(
            &[json!({"access": "read_write"})],
            json!([
                load("v0", 0, indirect.clone()),
                store(0, indirect, json!(["v0"]))
            ])
            .as_array()
            .unwrap(),
            false,
        )
        .is_err()
    );

    // atomic_add forbidden on read_write.
    assert!(
        check_buffers(
            &[json!({"access": "read_write"})],
            json!([
                load("v0", 0, lin.clone()),
                {"op": "atomic_add", "buffer": 0, "index": lin.clone(), "args": ["v0"]}
            ])
            .as_array()
            .unwrap(),
            false,
        )
        .is_err()
    );

    // Schema-3 cross-phase isolation: outer read_write buffer cannot be read by
    // a reduction-scope store closure.
    let cross_phase_bufs = [
        json!({"access": "read"}),
        json!({"access": "read_write"}),
        json!({"access": "write"}),
    ];
    let r_idx = json!({"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 8}]}, {"op": "reduction"}]});
    let cross_phase_ops = json!([
        {"id": "x", "op": "load", "buffer": 0, "index": r_idx.clone(), "args": []},
        {"id": "y", "op": "load", "buffer": 1, "index": lin.clone(), "args": []},
        {"id": "s", "op": "reduction", "args": ["x"]},
        {"id": "y_new", "op": "add", "args": ["y", "s"]},
        {"op": "store", "buffer": 1, "iteration_scope": "outer", "index": lin.clone(), "args": ["y_new"]},
        {"id": "z_val", "op": "add", "args": ["y", "x"]},
        {"op": "store", "buffer": 2, "iteration_scope": "reduction", "index": r_idx, "args": ["z_val"]}
    ]);
    assert!(check_buffers(&cross_phase_bufs, cross_phase_ops.as_array().unwrap(), true).is_err());
}

#[test]
fn read_write_pointwise_vector_and_single_buffer_reduction_and_extended_atomics_build() {
    // 1. Vector pointwise over single read_write buffer builds cleanly.
    let rw_vec = json!({
        "semantic_schema": 4,
        "entrypoint": "cubecl5_rw_vec",
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": 1024},
        "effects": {"rng": null, "mutation": false},
        "scalars": [],
        "buffers": [{
            "access": "read_write", "dtype": "float32",
            "size": [{"op": "constant", "value": 1024}],
            "stride": [{"op": "constant", "value": 1}],
            "offset": {"op": "constant", "value": 0}
        }],
        "ops": [
            {"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}},
            {"id": "c1", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0},
            {"id": "v1", "op": "add", "args": ["v0", "c1"], "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "args": ["v1"], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}}
        ],
        "physical_plan": {
            "version": 2, "strategy": "vector_pointwise",
            "workgroup": [256, 1, 1], "vector_width": 4,
            "elements_per_unit": 1, "outputs_per_workgroup": 1, "plane_width": 0
        }
    });
    crate::plan::build(&rw_vec).unwrap();

    // 2. Single-buffer schema-3 read_write reduction builds cleanly across plane_shared and independent_planes.
    let r_idx = json!({"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 64}]}, {"op": "reduction"}]});
    for (strategy, wg, out_pw) in [
        ("plane_shared", json!([256, 1, 1]), 1),
        ("independent_planes", json!([32, 4, 1]), 4),
    ] {
        let rw_red = json!({
            "semantic_schema": 3,
            "entrypoint": "cubecl5_rw_red",
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": 16},
            "outer": {"op": "constant", "value": 16},
            "reduction_extent": {"op": "constant", "value": 64},
            "scalars": [],
            "buffers": [{
                "access": "read_write", "dtype": "float32",
                "size": [{"op": "constant", "value": 16}, {"op": "constant", "value": 64}],
                "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            }],
            "ops": [
                {"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": r_idx.clone()},
                {"id": "s0", "op": "reduction", "reduction_type": "sum", "args": ["v0"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "v1", "op": "add", "args": ["v0", "s0"], "dtype": "float32", "semantic_dtype": "float32"},
                {"op": "store", "args": ["v1"], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "reduction", "index": r_idx.clone()}
            ],
            "physical_plan": {
                "version": 2, "strategy": strategy,
                "workgroup": wg, "vector_width": 1,
                "elements_per_unit": 1, "outputs_per_workgroup": out_pw, "plane_width": 32
            }
        });
        crate::plan::build(&rw_red).unwrap();
    }

    // 3. Extended atomic_add dtypes (f16, bf16, i32, i64) build cleanly; int8 stays rejected.
    for (ty, expect_ok) in [
        ("float16", true),
        ("bfloat16", true),
        ("int32", true),
        ("int64", true),
        ("int8", false),
    ] {
        let atomic_desc = json!({
            "semantic_schema": 4,
            "entrypoint": "cubecl5_atom_test",
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": 64},
            "effects": {"rng": null, "mutation": true},
            "scalars": [],
            "buffers": [
                {"access": "read", "dtype": ty, "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
                {"access": "write", "dtype": ty, "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}}
            ],
            "ops": [
                {"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"}},
                {"op": "atomic_add", "args": ["v0"], "buffer": 1, "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"}, "effect": "atomic_rmw"}
            ],
            "physical_plan": {
                "version": 2, "strategy": "scalar_pointwise_baseline",
                "workgroup": [256, 1, 1], "vector_width": 1,
                "elements_per_unit": 1, "outputs_per_workgroup": 1, "plane_width": 0
            }
        });
        assert_eq!(crate::plan::build(&atomic_desc).is_ok(), expect_ok, "{ty}");
    }
}

#[test]
fn fmaximum_takes_floats_only_and_lowers_to_fmax() {
    use cubecl_cpp::{
        shared::{CompilationOptions, CppCompiler},
        target::Cuda,
    };
    use cubecl_runtime::compiler::Compiler;

    for ty in ["float32", "float64"] {
        check(json!([
            constant_op("a", ty, json!(1.5)),
            constant_op("b", ty, json!(2.5)),
            {"id": "r", "op": "fmaximum", "args": ["a", "b"], "dtype": ty, "semantic_dtype": ty},
        ]))
        .unwrap();
    }
    for (ty, val) in [
        ("int32", json!(3)),
        ("int64", json!(3)),
        ("uint8", json!(3)),
        ("bool", json!(true)),
        ("float16", json!(1.5)),
        ("bfloat16", json!(1.5)),
    ] {
        assert!(
            check(json!([
                constant_op("a", ty, val.clone()),
                constant_op("b", ty, val),
                {"id": "r", "op": "fmaximum", "args": ["a", "b"], "dtype": ty, "semantic_dtype": ty},
            ]))
            .is_err(),
            "fmaximum should reject {ty}"
        );
    }
    assert_eq!(
        check(json!([
            constant_op("a", "float32", json!(1.5)),
            {"id": "r", "op": "fmaximum", "args": ["a"], "dtype": "float32", "semantic_dtype": "float32"},
        ]))
        .unwrap_err()
        .to_string(),
        "operation arity"
    );

    let mut compiler = CppCompiler::<Cuda>::default();
    let opts = CompilationOptions::default();
    for ty in ["float32", "float64"] {
        let desc = json!({
            "semantic_schema": 4,
            "entrypoint": format!("cubecl5_fmaximum_{ty}_test"),
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": 64},
            "effects": {"rng": null, "mutation": false},
            "scalars": [],
            "buffers": [
                {"access": "read", "dtype": ty, "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
                {"access": "read", "dtype": ty, "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
                {"access": "write", "dtype": ty, "size": [{"op": "constant", "value": 64}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}}
            ],
            "ops": [
                {"id": "a", "op": "load", "args": [], "buffer": 0, "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"}},
                {"id": "b", "op": "load", "args": [], "buffer": 1, "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"}},
                {"id": "r", "op": "fmaximum", "args": ["a", "b"], "dtype": ty, "semantic_dtype": ty},
                {"op": "store", "args": ["r"], "buffer": 2, "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"}}
            ],
            "physical_plan": {
                "version": 2, "strategy": "scalar_pointwise_baseline",
                "workgroup": [256, 1, 1], "vector_width": 1,
                "elements_per_unit": 1, "outputs_per_workgroup": 1, "plane_width": 0
            }
        });
        let def = crate::plan::build(&desc).unwrap();
        let compiled = compiler.compile(def, &opts).unwrap();
        assert!(
            !compiled.source.contains("max.NaN") && compiled.source.contains("max("),
            "fmaximum ({ty}) must lower to non-NaN-propagating FMaxOp (max), not max.NaN:\n{}",
            compiled.source
        );
    }
}

#[test]
fn bucketize_validation_range_bounds_and_cuda_codegen() {
    use cubecl_cpp::{
        shared::{CompilationOptions, CppCompiler},
        target::Cuda,
    };
    use cubecl_runtime::compiler::Compiler;

    let make_desc = |out_ty: &str, b_size: i64, with_sorter: bool, width: u64| {
        let mut buffers = vec![
            json!({"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
                   "size": [{"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 1}]}),
            json!({"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
                   "size": [{"op": "constant", "value": b_size}], "stride": [{"op": "constant", "value": 1}]}),
        ];
        let mut ops = vec![
            json!({"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": "float32",
                   "semantic_dtype": "float32", "index": {"op": "linear"}}),
            json!({"id": "b0", "op": "constant", "args": [], "dtype": "int64",
                   "semantic_dtype": "int64", "value": 0}),
        ];
        let out_buf = if with_sorter {
            buffers.push(json!({"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
                                "size": [{"op": "constant", "value": b_size}], "stride": [{"op": "constant", "value": 1}]}));
            ops.push(
                json!({"id": "s0", "op": "constant", "args": [], "dtype": "int64",
                            "semantic_dtype": "int64", "value": 0}),
            );
            3
        } else {
            2
        };
        buffers.push(json!({"access": "write", "dtype": out_ty, "offset": {"op": "constant", "value": 0},
                            "size": [{"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 1}]}));
        let mut b_op = json!({
            "id": "r",
            "op": "bucketize",
            "args": if with_sorter { json!(["v0", "b0", "s0"]) } else { json!(["v0", "b0"]) },
            "dtype": out_ty,
            "semantic_dtype": out_ty,
            "compare_dtype": "float32",
            "right": true,
            "boundaries_buffer": 1,
            "boundaries_size": {"op": "constant", "value": b_size},
            "boundaries_storage_size": {"op": "constant", "value": b_size},
            "boundaries_stride": {"op": "constant", "value": 1}
        });
        if with_sorter {
            b_op["sorter_buffer"] = json!(2);
            b_op["sorter_storage_size"] = json!({"op": "constant", "value": b_size});
            b_op["sorter_stride"] = json!({"op": "constant", "value": 1});
        }
        ops.push(b_op);
        ops.push(
            json!({"op": "store", "args": ["r"], "buffer": out_buf, "dtype": out_ty,
                        "semantic_dtype": out_ty, "index": {"op": "linear"}}),
        );
        json!({
            "schema": 5,
            "semantic_schema": 4,
            "index_dtype": "int64",
            "entrypoint": "cubecl5_bucketize_test",
            "physical_plan": {
                "version": 2,
                "strategy": if width == 1 { "scalar_pointwise_baseline" } else { "vector_pointwise" },
                "workgroup": [256, 1, 1],
                "vector_width": width,
                "elements_per_unit": 1,
                "outputs_per_workgroup": 1,
                "plane_width": 0
            },
            "effects": {"rng": null, "mutation": false},
            "buffers": buffers,
            "numel": {"op": "constant", "value": 16},
            "scalars": [],
            "ops": ops
        })
    };

    let mut compiler = CppCompiler::<Cuda>::default();
    let opts = CompilationOptions::default();

    // Valid int64 and int32 (with and without sorter) compile to CUDA while-loop code.
    for (ty, sorter) in [
        ("int64", false),
        ("int32", false),
        ("int64", true),
        ("int32", true),
    ] {
        let def = crate::plan::build(&make_desc(ty, 8, sorter, 1)).unwrap();
        let src = compiler.compile(def, &opts).unwrap().source;
        assert!(
            src.contains("while"),
            "expected binary-search while loop in {src}"
        );
    }

    // Vector width > 1 is refused.
    assert!(crate::plan::build(&make_desc("int64", 8, false, 4)).is_err());

    // Static boundaries_size > i32::MAX with int32 output is refused.
    assert!(crate::plan::build(&make_desc("int32", (i32::MAX as i64) + 1, false, 1)).is_err());

    // Non-read-only boundaries buffer is refused.
    let mut rw_b = make_desc("int64", 8, false, 1);
    rw_b["buffers"][1]["access"] = json!("read_write");
    assert!(crate::plan::build(&rw_b).is_err());

    // Bool sorter buffer is refused.
    let mut bool_s = make_desc("int64", 8, true, 1);
    bool_s["buffers"][2]["dtype"] = json!("bool");
    assert!(crate::plan::build(&bool_s).is_err());

    // F02: boundaries_storage_size exceeding static buffer span (4-elem buffer, size=8, stor=8) is refused.
    let mut over_b_stor = make_desc("int64", 8, false, 1);
    over_b_stor["buffers"][1]["size"] = json!([{"op": "constant", "value": 4}]);
    assert!(crate::plan::build(&over_b_stor).is_err());

    // F02: sorter_storage_size exceeding static sorter buffer span is refused.
    let mut over_s_stor = make_desc("int64", 8, true, 1);
    over_s_stor["buffers"][2]["size"] = json!([{"op": "constant", "value": 4}]);
    assert!(crate::plan::build(&over_s_stor).is_err());

    // F02: negative boundaries_size on int64, i64::MAX, negative stride, and stride overflow refused.
    let mut neg_b_size = make_desc("int64", 8, false, 1);
    neg_b_size["ops"][2]["boundaries_size"] = json!({"op": "constant", "value": -1});
    assert!(crate::plan::build(&neg_b_size).is_err());

    let mut max_b_size = make_desc("int64", 8, false, 1);
    max_b_size["ops"][2]["boundaries_size"] = json!({"op": "constant", "value": i64::MAX});
    assert!(crate::plan::build(&max_b_size).is_err());

    let mut neg_stride = make_desc("int64", 8, false, 1);
    neg_stride["ops"][2]["boundaries_stride"] = json!({"op": "constant", "value": -1});
    assert!(crate::plan::build(&neg_stride).is_err());

    let mut ovf_stride = make_desc("int64", 8, false, 1);
    ovf_stride["ops"][2]["boundaries_stride"] = json!({"op": "constant", "value": i64::MAX / 2});
    assert!(crate::plan::build(&ovf_stride).is_err());

    // F01: compare_semantic_dtype compatibility check and valid int32 -> f16 -> f32 codegen.
    let mut bad_sem = make_desc("int64", 8, false, 1);
    bad_sem["ops"][2]["compare_semantic_dtype"] = json!("float64");
    assert!(crate::plan::build(&bad_sem).is_err());

    let mut f16_sem = make_desc("int64", 8, false, 1);
    f16_sem["buffers"][1]["dtype"] = json!("int32");
    f16_sem["ops"][2]["compare_semantic_dtype"] = json!("float16");
    let def_f16 = crate::plan::build(&f16_sem).unwrap();
    let src_f16 = compiler.compile(def_f16, &opts).unwrap().source;
    assert!(
        src_f16.contains("__half"),
        "expected f16 rounding cast in {src_f16}"
    );
}
