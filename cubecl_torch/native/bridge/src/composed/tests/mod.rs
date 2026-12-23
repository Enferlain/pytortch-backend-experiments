//! Unit tests for composed-reduction Stage-DAG analysis, retention policy, and GPU execution.

mod gpu_combiners;
mod gpu_core;

use super::retention::*;
use super::semantic::*;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl_stage0::replay;
use serde_json::{Value, json};

pub(super) fn idx_2d(cols: usize) -> Value {
    json!({
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": cols}]},
            {"op": "reduction"}
        ]
    })
}

pub(super) fn buf_2d(rows: usize, cols: usize, dtype: &str, access: &str) -> Value {
    json!({
        "dtype": dtype,
        "access": access,
        "size": [{"op": "constant", "value": rows}, {"op": "constant", "value": cols}],
        "stride": [{"op": "constant", "value": cols}, {"op": "constant", "value": 1}],
        "offset": {"op": "constant", "value": 0}
    })
}

pub(super) fn buf_1d(len: usize, dtype: &str, access: &str) -> Value {
    json!({
        "dtype": dtype,
        "access": access,
        "size": [{"op": "constant", "value": len}],
        "stride": [{"op": "constant", "value": 1}],
        "offset": {"op": "constant", "value": 0}
    })
}

pub(super) fn layout_2d(rows: usize, cols: usize) -> Value {
    json!({
        "outer": {"dims": [rows], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]}
    })
}

/// Captured-shape RMSNorm forward descriptor (with optional bf16/fp16 storage cast).
pub(super) fn rmsnorm_fwd_desc(rows: usize, cols: usize, storage: &str) -> Value {
    let mut ops = vec![json!({
        "id": "x_raw", "op": "load", "args": [], "buffer": 0,
        "dtype": storage, "semantic_dtype": storage, "index": idx_2d(cols)
    })];
    let x_f32 = if storage == "float32" {
        "x_raw"
    } else {
        ops.push(json!({"id": "x_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["x_raw"]}));
        "x_f32"
    };
    ops.extend([
        json!({"id": "sq", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": [x_f32, x_f32]}),
        json!({
            "id": "s", "op": "reduction", "reduction_type": "sum",
            "dtype": "float32", "semantic_dtype": "float32",
            "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["sq"]
        }),
        json!({"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64}),
        json!({"id": "mean_sq", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "inv_d"]}),
        json!({"id": "eps", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1e-6}),
        json!({"id": "var_eps", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["mean_sq", "eps"]}),
        json!({"id": "rstd", "op": "rsqrt", "dtype": "float32", "semantic_dtype": "float32", "args": ["var_eps"]}),
        json!({
            "op": "store", "buffer": 2, "args": ["rstd"],
            "dtype": "float32", "semantic_dtype": "float32",
            "index": {"op": "linear"}, "iteration_scope": "outer"
        }),
        json!({
            "id": "w_raw", "op": "load", "args": [], "buffer": 1,
            "dtype": storage, "semantic_dtype": storage,
            "index": {"op": "reduction"}
        }),
    ]);
    let w_f32 = if storage == "float32" {
        "w_raw"
    } else {
        ops.push(json!({"id": "w_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["w_raw"]}));
        "w_f32"
    };
    ops.extend([
        json!({"id": "norm", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": [x_f32, "rstd"]}),
        json!({"id": "scaled", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["norm", w_f32]}),
    ]);
    let out_id = if storage == "float32" {
        "scaled"
    } else {
        ops.push(json!({"id": "out_cast", "op": "cast", "dtype": storage, "semantic_dtype": storage, "args": ["scaled"]}));
        "out_cast"
    };
    ops.push(json!({
        "op": "store", "buffer": 3, "args": [out_id],
        "dtype": storage, "semantic_dtype": storage,
        "index": idx_2d(cols), "iteration_scope": "reduction"
    }));

    json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": cols},
        "buffers": [
            buf_2d(rows, cols, storage, "read"),
            buf_1d(cols, storage, "read"),
            buf_1d(rows, "float32", "write"),
            buf_2d(rows, cols, storage, "write"),
        ],
        "scalars": [],
        "ops": ops,
    })
}

/// Captured-shape RMSNorm backward `dx` descriptor with shared intermediate `dy * w`,
/// narrowed `x` in bf16, and outer-domain `rstd[x]` load read in both `PerOuter` and `Stage1`.
pub(super) fn rmsnorm_dx_desc(rows: usize, cols: usize, storage: &str) -> Value {
    let mut ops = vec![
        json!({"id": "dy_raw", "op": "load", "args": [], "buffer": 0, "dtype": storage, "semantic_dtype": storage, "index": idx_2d(cols)}),
        json!({"id": "w_raw", "op": "load", "args": [], "buffer": 1, "dtype": storage, "semantic_dtype": storage, "index": {"op": "reduction"}}),
        json!({"id": "x_raw", "op": "load", "args": [], "buffer": 2, "dtype": storage, "semantic_dtype": storage, "index": idx_2d(cols)}),
    ];
    let (dy_f32, w_f32, x_f32) = if storage == "float32" {
        ("dy_raw", "w_raw", "x_raw")
    } else {
        ops.push(json!({"id": "dy_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["dy_raw"]}));
        ops.push(json!({"id": "w_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["w_raw"]}));
        ops.push(json!({"id": "x_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["x_raw"]}));
        ("dy_f32", "w_f32", "x_f32")
    };
    ops.extend([
        json!({"id": "tmp2", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": [dy_f32, w_f32]}),
        json!({"id": "tmp4", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["tmp2", x_f32]}),
        json!({
            "id": "s", "op": "reduction", "reduction_type": "sum",
            "dtype": "float32", "semantic_dtype": "float32",
            "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["tmp4"]
        }),
        json!({"id": "rstd", "op": "load", "args": [], "buffer": 3, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}}),
        json!({"id": "rstd2", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["rstd", "rstd"]}),
        json!({"id": "sr2", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "rstd2"]}),
        json!({"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64}),
        json!({"id": "c", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["sr2", "inv_d"]}),
        json!({"id": "xc", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": [x_f32, "c"]}),
        json!({"id": "diff", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["tmp2", "xc"]}),
        json!({"id": "dx_f32", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["rstd", "diff"]}),
    ]);
    let dx_id = if storage == "float32" {
        "dx_f32"
    } else {
        ops.push(json!({"id": "dx_cast", "op": "cast", "dtype": storage, "semantic_dtype": storage, "args": ["dx_f32"]}));
        "dx_cast"
    };
    ops.push(json!({
        "op": "store", "buffer": 4, "args": [dx_id],
        "dtype": storage, "semantic_dtype": storage,
        "index": idx_2d(cols), "iteration_scope": "reduction"
    }));

    json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": cols},
        "buffers": [
            buf_2d(rows, cols, storage, "read"),
            buf_1d(cols, storage, "read"),
            buf_2d(rows, cols, storage, "read"),
            buf_1d(rows, "float32", "read"),
            buf_2d(rows, cols, storage, "write"),
        ],
        "scalars": [],
        "ops": ops,
    })
}

/// Non-normalization row-centering descriptor (`y = x - mean(x)`).
pub(super) fn row_center_desc(rows: usize, cols: usize) -> Value {
    json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": cols},
        "buffers": [
            buf_2d(rows, cols, "float32", "read"),
            buf_2d(rows, cols, "float32", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
            {"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64},
            {"id": "m", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "inv_d"]},
            {"id": "y", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "m"]},
            {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
        ]
    })
}

/// Non-normalization L2 normalization descriptor (`y = x * rsqrt(sum(x^2) + eps)`).
pub(super) fn l2_norm_desc(rows: usize, cols: usize) -> Value {
    json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": cols},
        "buffers": [
            buf_2d(rows, cols, "float32", "read"),
            buf_2d(rows, cols, "float32", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
            {"id": "sq", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "x"]},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["sq"]},
            {"id": "eps", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1e-12},
            {"id": "se", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "eps"]},
            {"id": "inv", "op": "rsqrt", "dtype": "float32", "semantic_dtype": "float32", "args": ["se"]},
            {"id": "y", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "inv"]},
            {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
        ]
    })
}

/// Softmax (K = 2 sequential barriers: max -> exp/sum -> div), rejected in Milestone 1.
pub(super) fn softmax_desc(rows: usize, cols: usize) -> Value {
    json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": cols},
        "buffers": [
            buf_2d(rows, cols, "float32", "read"),
            buf_2d(rows, cols, "float32", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
            {"id": "m", "op": "reduction", "reduction_type": "max", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
            {"id": "d", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "m"]},
            {"id": "e", "op": "exp", "dtype": "float32", "semantic_dtype": "float32", "args": ["d"]},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["e"]},
            {"id": "y", "op": "truediv", "dtype": "float32", "semantic_dtype": "float32", "args": ["e", "s"]},
            {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
        ]
    })
}

/// LayerNorm (K = 2 sequential barriers: sum(x) -> sum((x - mean)^2) -> norm), rejected in M1.
pub(super) fn layernorm_desc(rows: usize, cols: usize) -> Value {
    json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": cols},
        "buffers": [
            buf_2d(rows, cols, "float32", "read"),
            buf_2d(rows, cols, "float32", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
            {"id": "s1", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
            {"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64},
            {"id": "mean", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s1", "inv_d"]},
            {"id": "d", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "mean"]},
            {"id": "d2", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["d", "d"]},
            {"id": "s2", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["d2"]},
            {"id": "var", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s2", "inv_d"]},
            {"id": "eps", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1e-5},
            {"id": "ve", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["var", "eps"]},
            {"id": "rstd", "op": "rsqrt", "dtype": "float32", "semantic_dtype": "float32", "args": ["ve"]},
            {"id": "y", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["d", "rstd"]},
            {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
        ]
    })
}

#[test]
fn analyzes_rmsnorm_fwd_f32_and_bf16_narrowing() {
    let f32_body = ComposedBody::new(&rmsnorm_fwd_desc(64, 4096, "float32"), &layout_2d(64, 4096))
        .expect("rmsnorm_fwd f32");
    assert_eq!(f32_body.dag.barrier_count, 1);
    assert_eq!(f32_body.dag.outer_stores.len(), 1);
    assert_eq!(f32_body.dag.reduction_stores.len(), 1);
    assert_eq!(f32_body.retention.retained_slots.len(), 1);
    assert_eq!(f32_body.retention.retained_slots[0].id, "x_raw");
    assert_eq!(f32_body.retention.live_bytes_per_elem, 4);
    assert_eq!(f32_body.retention.outer_live_words, 1);
    assert_eq!(f32_body.storage_elem, ElemType::Float(FloatKind::F32));

    // bf16 RMSNorm: semantic ElementLive is `x_f32` (f32), while physical RetentionPlan
    // narrows it to `x_raw` (bf16, 2 B/elem), halving HeldRow register footprint!
    let bf16_body = ComposedBody::new(
        &rmsnorm_fwd_desc(64, 4096, "bfloat16"),
        &layout_2d(64, 4096),
    )
    .expect("rmsnorm_fwd bf16");
    assert_eq!(bf16_body.dag.element_live.len(), 1);
    assert_eq!(bf16_body.dag.element_live[0].id, "x_f32");
    assert_eq!(bf16_body.dag.element_live[0].dtype, "float32");
    assert_eq!(
        bf16_body.retention.choices,
        vec![(
            "x_f32".to_string(),
            RetentionChoice::RetainNarrowed {
                source_id: "x_raw".to_string(),
                source_dtype: "bfloat16".to_string(),
            }
        )]
    );
    assert_eq!(bf16_body.retention.retained_slots.len(), 1);
    assert_eq!(bf16_body.retention.retained_slots[0].id, "x_raw");
    assert_eq!(
        bf16_body.retention.retained_slots[0].elem,
        ElemType::Float(FloatKind::BF16)
    );
    assert_eq!(bf16_body.retention.live_bytes_per_elem, 2);
    assert_eq!(bf16_body.storage_elem, ElemType::Float(FloatKind::BF16));

    // Verify load cache eviction hints are tagged BEFORE `bind_reduction`:
    // - full-domain x_raw is streaming (`evict_first`) in Stage 0 HeldRow and Stage 1 Streaming,
    //   and retained (`evict_last`) in Stage 0 Streaming (reused in Pass 2);
    // - outer-broadcast w_raw (`index: reduction`) is retained (`evict_last`) in Stage 1.
    let load_hint = |stage_ops: &[Value], id: &str| {
        let op = stage_ops
            .iter()
            .find(|op| op["id"].as_str() == Some(id))
            .expect("expected load op");
        (op["retained"] == true, op["streaming"] == true)
    };
    assert_eq!(
        load_hint(&f32_body.retention.barriers[0].held_ops, "x_raw"),
        (false, true)
    );
    assert_eq!(
        load_hint(&f32_body.retention.barriers[0].streaming_ops, "x_raw"),
        (true, false)
    );
    assert_eq!(
        load_hint(&f32_body.retention.final_held_ops, "w_raw"),
        (true, false)
    );
    assert_eq!(
        load_hint(&f32_body.retention.final_streaming_ops, "x_raw"),
        (false, true)
    );
    assert_eq!(
        load_hint(&f32_body.retention.final_streaming_ops, "w_raw"),
        (true, false)
    );
}

#[test]
fn analyzes_rmsnorm_dx_fma_preserving_peel_and_heterogeneous_slots() {
    let bf16_dx = ComposedBody::new(&rmsnorm_dx_desc(32, 4096, "bfloat16"), &layout_2d(32, 4096))
        .expect("rmsnorm_dx bf16");
    assert_eq!(bf16_dx.dag.barrier_count, 1);
    assert_eq!(bf16_dx.dag.outer_stores.len(), 0);
    assert_eq!(bf16_dx.dag.reduction_stores.len(), 1);
    // Semantic ElementLive cuts stay pure: `x_f32` and `tmp2 = dy_f32 * w_f32`.
    let sem_ids: Vec<&str> = bf16_dx
        .dag
        .element_live
        .iter()
        .map(|lv| lv.id.as_str())
        .collect();
    assert_eq!(sem_ids, vec!["x_f32", "tmp2"]);
    // FMA-preserving physical RetentionPlan peels `tmp2 = mul(dy_f32, w_f32)`
    // (which feeds Stage-1 `sub`) into narrowed `dy_raw: bf16` (2 B) + L1-reloaded
    // outer-broadcast `w_raw`, preserving `fma(dy, w, -(x * c))` and reducing
    // held footprint to [x_raw: bf16, dy_raw: bf16] = 4 B!
    assert_eq!(bf16_dx.retention.retained_slots.len(), 2);
    assert_eq!(bf16_dx.retention.retained_slots[0].id, "x_raw");
    assert_eq!(
        bf16_dx.retention.retained_slots[0].elem,
        ElemType::Float(FloatKind::BF16)
    );
    assert_eq!(bf16_dx.retention.retained_slots[1].id, "dy_raw");
    assert_eq!(
        bf16_dx.retention.retained_slots[1].elem,
        ElemType::Float(FloatKind::BF16)
    );
    assert_eq!(bf16_dx.retention.live_bytes_per_elem, 4);
    // OuterLive cuts: depth-0 `rstd` load AND depth-1 `c`, both broadcast (2 words).
    let outer_ids: Vec<&str> = bf16_dx
        .retention
        .outer_live_slots
        .iter()
        .map(|s| s.id.as_str())
        .collect();
    assert_eq!(outer_ids, vec!["rstd", "c"]);
    assert_eq!(bf16_dx.retention.outer_live_words, 2);
    // HeldRow final stage reloads only L1 outer-broadcast `w` (buffer 1) and writes `dx` (buffer 4).
    assert_eq!(
        referenced_buffers_across([bf16_dx.retention.final_held_ops.as_slice()]),
        vec![(1, false), (4, true)]
    );
    // Streaming final stage reloads dy(0), w(1), x(2) and writes dx(4).
    assert_eq!(
        referenced_buffers_across([bf16_dx.retention.final_streaming_ops.as_slice()]).len(),
        4
    );

    // Non-FMA shared intermediate (e.g. `mul` feeding `mul`, not `add`/`sub`)
    // retains heterogeneous `[x_raw: bf16 (2 B), tmp2: f32 (4 B)] = 6 B`.
    let mut hetero_desc = rmsnorm_dx_desc(32, 4096, "bfloat16");
    for op in hetero_desc["ops"].as_array_mut().unwrap() {
        if op["id"].as_str() == Some("diff") {
            op["op"] = json!("mul");
        }
    }
    let hetero = ComposedBody::new(&hetero_desc, &layout_2d(32, 4096)).expect("hetero");
    assert_eq!(hetero.retention.retained_slots.len(), 2);
    assert_eq!(hetero.retention.retained_slots[0].id, "x_raw");
    assert_eq!(
        hetero.retention.retained_slots[0].elem,
        ElemType::Float(FloatKind::BF16)
    );
    assert_eq!(hetero.retention.retained_slots[1].id, "tmp2");
    assert_eq!(
        hetero.retention.retained_slots[1].elem,
        ElemType::Float(FloatKind::F32)
    );
    assert_eq!(hetero.retention.live_bytes_per_elem, 6);
}

#[test]
fn analyzes_row_center_and_l2_norm() {
    let rc = ComposedBody::new(&row_center_desc(16, 773), &layout_2d(16, 773)).expect("row_center");
    assert_eq!(rc.retention.retained_slots.len(), 1);
    assert_eq!(rc.retention.outer_live_words, 1);
    // FMA-preserving OuterLive broadcasts raw `sum` so Stage 1 replays `x - sum / 773.0`.
    assert_eq!(rc.retention.outer_live_slots[0].id, "s");
    assert!(referenced_buffers_across([rc.retention.barriers[0].outer_ops.as_slice()]).is_empty());

    let l2 = ComposedBody::new(&l2_norm_desc(16, 1024), &layout_2d(16, 1024)).expect("l2_norm");
    assert_eq!(l2.retention.retained_slots.len(), 1);
    assert_eq!(l2.retention.outer_live_words, 1);
    assert!(referenced_buffers_across([l2.retention.barriers[0].outer_ops.as_slice()]).is_empty());

    // Verify `index_vec_alignment` on contiguous, padded, transposed, and odd strides.
    let idx_aligned = idx_2d(4096);
    let idx_bound = replay::bind_reduction(&[json!({"index": idx_aligned})], 0)[0]["index"].clone();
    assert_eq!(index_vec_alignment(&idx_bound, 0, &[], 8), 8);
    let idx_pad70 = replay::bind_reduction(&[json!({"index": idx_2d(70)})], 0)[0]["index"].clone();
    assert_eq!(index_vec_alignment(&idx_pad70, 0, &[], 8), 2);
    let idx_odd = replay::bind_reduction(&[json!({"index": idx_2d(773)})], 0)[0]["index"].clone();
    assert_eq!(index_vec_alignment(&idx_odd, 0, &[], 8), 1);
}

#[test]
fn analyzes_softmax_layernorm_dead_slot_reuse_and_refuses_unsupported() {
    // Softmax (K = 2): x lives [0, 1], e lives [1, 2] -> dead-slot reuse into 1 f32 slot (4 B/elem)!
    let sm_desc = softmax_desc(8, 256);
    let sm = ComposedBody::new(&sm_desc, &layout_2d(8, 256)).expect("softmax");
    assert_eq!(sm.dag.barrier_count, 2);
    assert_eq!(sm.retention.physical_held_slots.len(), 1);
    assert_eq!(sm.retention.live_bytes_per_elem, 4);
    assert_eq!(sm.retention.retained_slots.len(), 2);
    assert_eq!(sm.retention.retained_slots[0].slot_idx, 0);
    assert_eq!(sm.retention.retained_slots[1].slot_idx, 0);
    assert!(sm.retention.has_final_element_stage);
    assert!(sm.retention.streaming_recompute_ops_per_elem >= 4);
    // `LiveValue.defining_ops` stays strictly inside its producer stage (no crossed reductions).
    let sm_ops = sm_desc["ops"].as_array().unwrap();
    for lv in sm.dag.element_live.iter().chain(sm.dag.outer_live.iter()) {
        assert!(
            lv.defining_ops
                .iter()
                .all(|&i| sm_ops[i]["op"].as_str() != Some("reduction")),
            "LiveValue {} defining_ops crossed a reduction barrier",
            lv.id
        );
    }

    // LayerNorm (K = 2): x lives [0, 1], d = x - mean lives [1, 2] -> dead-slot reuse (4 B/elem)!
    let ln = ComposedBody::new(&layernorm_desc(8, 256), &layout_2d(8, 256)).expect("layernorm");
    assert_eq!(ln.dag.barrier_count, 2);
    assert_eq!(ln.retention.physical_held_slots.len(), 1);
    assert_eq!(ln.retention.live_bytes_per_elem, 4);

    // Pure outer-only reduction (0 reduction-scope stores) is now admitted with write_bytes = 0.
    let outer_only = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": 8},
        "outer": {"op": "constant", "value": 8},
        "reduction_extent": {"op": "constant", "value": 64},
        "buffers": [
            buf_2d(8, 64, "float32", "read"),
            buf_1d(8, "float32", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(64)},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
            {"op": "store", "buffer": 1, "args": ["s"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"}
        ]
    });
    let oo = ComposedBody::new(&outer_only, &layout_2d(8, 64)).expect("outer_only");
    assert!(!oo.retention.has_final_element_stage);
    assert_eq!(oo.write_bytes_per_elem, 0);
    assert_eq!(oo.retention.live_bytes_per_elem, 0);

    // Non-contiguous reduction stride refused with named error.
    let strided = json!({
        "outer": {"dims": [8], "strides": [1]},
        "reduction": {"dims": [64], "strides": [8]}
    });
    let strided_err = ComposedBody::new(&outer_only, &strided)
        .unwrap_err()
        .to_string();
    assert!(
        strided_err.contains("non-contiguous reduction layout"),
        "unexpected strided error: {strided_err}"
    );

    // Coupled welford_reduce and argmax are admitted, while unsupported reduction types
    // and malformed Welford/arg descriptors are refused with named errors.
    let mut welford = row_center_desc(8, 64);
    welford["ops"][1]["reduction_type"] = json!("welford_reduce");
    assert!(ComposedBody::new(&welford, &layout_2d(8, 64)).is_ok());

    let mut argmax_bad = row_center_desc(8, 64);
    argmax_bad["ops"][1]["reduction_type"] = json!("argmax");
    assert!(ComposedBody::new(&argmax_bad, &layout_2d(8, 64)).is_err());

    let mut bad_rt = row_center_desc(8, 64);
    bad_rt["ops"][1]["reduction_type"] = json!("online_softmax_reduce");
    let bad_rt_err = ComposedBody::new(&bad_rt, &layout_2d(8, 64))
        .unwrap_err()
        .to_string();
    assert!(
        bad_rt_err.contains("unsupported reduction"),
        "unexpected unsupported reduction error: {bad_rt_err}"
    );

    let mut bad_combine = row_center_desc(8, 64);
    bad_combine["ops"][1]["reduction_type"] = json!("welford_combine");
    let bad_combine_err = ComposedBody::new(&bad_combine, &layout_2d(8, 64))
        .unwrap_err()
        .to_string();
    assert!(
        bad_combine_err.contains("takes 3 operand(s), got 1"),
        "unexpected bad welford_combine error: {bad_combine_err}"
    );

    let mut bad_comp = row_center_desc(8, 64);
    bad_comp["ops"][1]["reduction_type"] = json!("welford_reduce");
    bad_comp["ops"].as_array_mut().unwrap().insert(
        2,
        json!({
            "id": "bad_c",
            "op": "reduction_component",
            "args": ["s"],
            "index": 3,
            "dtype": "float32",
            "semantic_dtype": "float32"
        }),
    );
    let bad_comp_err = ComposedBody::new(&bad_comp, &layout_2d(8, 64))
        .unwrap_err()
        .to_string();
    assert!(
        bad_comp_err.contains("has no component 3"),
        "unexpected bad reduction_component error: {bad_comp_err}"
    );

    let mut int_welford = row_center_desc(8, 64);
    int_welford["ops"][1]["reduction_type"] = json!("welford_reduce");
    int_welford["ops"][1]["accumulator_dtype"] = json!("int32");
    int_welford["ops"][1]["dtype"] = json!("int32");
    let int_welford_err = ComposedBody::new(&int_welford, &layout_2d(8, 64))
        .unwrap_err()
        .to_string();
    assert!(
        int_welford_err.contains("floating-point") || int_welford_err.contains("int32"),
        "unexpected int welford error: {int_welford_err}"
    );
}

pub(super) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1) + 0x7fff;
    (bits.wrapping_add(round) >> 16) as u16
}

pub(super) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub(super) fn test_cuda_client() -> Client {
    assert_eq!(crate::bridge_init(0), 0);
    crate::device::device(0)
        .expect("bridged device 0")
        .client
        .clone()
}

#[test]
fn rejects_mismatched_logical_and_layout_extents() {
    // Static descriptor outer=16, reduction=64 vs mismatched layouts.
    let desc = row_center_desc(16, 64);
    let bad_outer = ComposedBody::new(&desc, &layout_2d(8, 64))
        .unwrap_err()
        .to_string();
    assert!(
        bad_outer.contains("layout outer extent 8 disagrees with descriptor outer 16"),
        "unexpected outer mismatch error: {bad_outer}"
    );
    let bad_red = ComposedBody::new(&desc, &layout_2d(16, 32))
        .unwrap_err()
        .to_string();
    assert!(
        bad_red
            .contains("layout reduction extent 32 disagrees with descriptor reduction_extent 64"),
        "unexpected reduction mismatch error: {bad_red}"
    );
}

pub(super) fn load_captured_fixtures() -> serde_json::Map<String, Value> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testing/data/multi_reduction_fixtures.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let root: Value = serde_json::from_str(&text).expect("parse multi_reduction_fixtures.json");
    root["fixtures"]
        .as_object()
        .expect("fixtures object")
        .clone()
}

pub(super) fn first_fixture_layout(fx: &Value) -> Value {
    let layouts = fx["layouts"].as_object().expect("fixture layouts");
    let (_, first) = layouts.iter().next().expect("at least one layout");
    json!({
        "outer": first["outer"],
        "reduction": first["reduction"],
    })
}

#[test]
fn analyzes_all_captured_multi_reduction_fixtures() {
    let fixtures = load_captured_fixtures();
    assert_eq!(fixtures.len(), 22, "expected 22 captured fixtures");

    for (name, fx) in &fixtures {
        let desc = &fx["descriptor"];
        let layout = first_fixture_layout(fx);
        let expect_admit = fx["expected_admitted_m2b"].as_bool().unwrap();
        let res = ComposedBody::new(desc, &layout);
        if expect_admit {
            let body = res.unwrap_or_else(|e| panic!("fixture {name} should be admitted: {e}"));
            let expected_barriers: Vec<Vec<String>> = fx["expected_barriers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| {
                    b.as_array()
                        .unwrap()
                        .iter()
                        .map(|s| s.as_str().unwrap().to_string())
                        .collect()
                })
                .collect();
            let got_barriers: Vec<Vec<String>> = body
                .dag
                .barriers
                .iter()
                .map(|b| b.iter().map(|r| r.reduction_type.clone()).collect())
                .collect();
            assert_eq!(
                got_barriers, expected_barriers,
                "fixture {name} barrier structure mismatch"
            );
            let expect_has_final = fx["expected_store_scopes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s.as_str() == Some("reduction"));
            assert_eq!(
                body.retention.has_final_element_stage, expect_has_final,
                "fixture {name} final-stage mismatch"
            );
            if !expect_has_final {
                assert_eq!(
                    body.write_bytes_per_elem, 0,
                    "outer-only fixture {name} must report 0 write bytes"
                );
            }
        } else {
            let err = res
                .expect_err(&format!("fixture {name} should be refused"))
                .to_string();
            match name.as_str() {
                "layernorm_bwd_k1_strided" => assert!(
                    err.contains("non-contiguous reduction layout"),
                    "unexpected refusal for {name}: {err}"
                ),
                "group_norm_masked_stage0" => {
                    assert!(
                        err.contains("layout missing") || err.contains("masked"),
                        "unexpected refusal for {name}: {err}"
                    );
                    let sem_err = ComposedSemantic::new(desc, true)
                        .expect_err("masked descriptor must also fail semantic analysis")
                        .to_string();
                    assert!(
                        sem_err.contains("masked"),
                        "unexpected semantic refusal for {name}: {sem_err}"
                    );
                }
                other => panic!("unexpected negative fixture {other}: {err}"),
            }
        }
    }

    // Verify dead-slot reuse on captured Softmax (f32: 1 slot = 4 B, bf16: narrowed x_raw bf16 + e f32 = 6 B)
    // and LayerNorm (1 slot = 4 B, and `div_rn` mean broadcast directly without peeling!).
    let sm_f32 = ComposedBody::new(
        &fixtures["softmax_fwd"]["descriptor"],
        &first_fixture_layout(&fixtures["softmax_fwd"]),
    )
    .unwrap();
    assert_eq!(sm_f32.retention.physical_held_slots.len(), 1);
    assert_eq!(sm_f32.retention.live_bytes_per_elem, 4);

    let sm_bf16 = ComposedBody::new(
        &fixtures["softmax_fwd_bf16"]["descriptor"],
        &first_fixture_layout(&fixtures["softmax_fwd_bf16"]),
    )
    .unwrap();
    assert_eq!(sm_bf16.retention.retained_slots[0].id, "tmp0");
    assert_eq!(
        sm_bf16.retention.retained_slots[0].elem,
        ElemType::Float(FloatKind::BF16)
    );
    assert_eq!(sm_bf16.retention.live_bytes_per_elem, 6);

    let ln_fwd = ComposedBody::new(
        &fixtures["layernorm_fwd"]["descriptor"],
        &first_fixture_layout(&fixtures["layernorm_fwd"]),
    )
    .unwrap();
    assert_eq!(ln_fwd.retention.physical_held_slots.len(), 1);
    assert_eq!(ln_fwd.retention.live_bytes_per_elem, 4);
    // `tmp4 = div_rn(tmp1, tmp3)` MUST NOT be peeled into `tmp1`!
    assert_eq!(ln_fwd.retention.outer_live_slots[0].id, "tmp4");
}
