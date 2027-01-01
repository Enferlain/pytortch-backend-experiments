//! GPU integration tests for composed reductions (held/streaming, gated, dynamic, multi-reduction fixtures).

use super::{
    bf16_to_f32, buf_1d, buf_2d, f32_to_bf16, first_fixture_layout, idx_2d, l2_norm_desc,
    layout_2d, load_captured_fixtures, rmsnorm_dx_desc, rmsnorm_fwd_desc, row_center_desc,
    test_cuda_client,
};
use crate::composed::dag::*;
use crate::composed::launch::*;
use crate::composed::semantic::*;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubek_reduce::compose::{ComposeCandidate, ComposeRoutineProblem};
use serde_json::json;

#[test]
fn gpu_launches_rmsnorm_fwd_dx_row_center_and_l2_held_and_streaming() {
    use cubek_std::Hardware;

    let client = test_cuda_client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // 1. bf16 RMSNorm forward (heterogeneous outer f32 rstd + bf16 x/w/out, narrowed HeldRow)
    let rows = 9usize;
    let cols = 128usize;
    let body_fwd = ComposedBody::new(
        &rmsnorm_fwd_desc(rows, cols, "bfloat16"),
        &layout_2d(rows, cols),
    )
    .expect("bf16 rmsnorm_fwd");
    let x_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.25)
        .collect();
    let w_f32: Vec<f32> = (0..cols)
        .map(|i| 0.5 + ((i * 7) % 11) as f32 * 0.1)
        .collect();
    let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();

    let x_h = client.create_from_slice(u16::as_bytes(&x_bf16));
    let w_h = client.create_from_slice(u16::as_bytes(&w_bf16));

    let prob_fwd = body_fwd.problem();
    let held_cand = candidates
        .iter()
        .find(|c| c.is_held() && c.try_prepare_problem(&prob_fwd).is_ok())
        .expect("held candidate");
    let stream_cand = candidates
        .iter()
        .find(|c| !c.is_held() && c.try_prepare_problem(&prob_fwd).is_ok())
        .expect("streaming candidate");

    for cand in [held_cand, stream_cand] {
        let rstd_h = client.empty(rows * 4);
        let out_h = client.empty(rows * cols * 2);
        let bufs = vec![
            (x_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
            (w_h.clone(), ElemType::Float(FloatKind::BF16), cols),
            (rstd_h.clone(), ElemType::Float(FloatKind::F32), rows),
            (out_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
        ];
        launch(&client, cand, &body_fwd, &bufs, &[])
            .unwrap_or_else(|e| panic!("launch {} on bf16 rmsnorm_fwd failed: {e}", cand.name()));
        let rstd_bytes = client.read_one(rstd_h).unwrap();
        let out_bytes = client.read_one(out_h).unwrap();
        let rstd_got = f32::from_bytes(&rstd_bytes);
        let out_got = u16::from_bytes(&out_bytes);
        for r in 0..rows {
            let s: f64 = (0..cols)
                .map(|c| {
                    let v = bf16_to_f32(x_bf16[r * cols + c]) as f64;
                    v * v
                })
                .sum();
            let ref_rstd = 1.0 / (s / cols as f64 + 1e-6).sqrt();
            assert!(
                (rstd_got[r] as f64 - ref_rstd).abs() < 1e-5,
                "{} bf16 rmsnorm_fwd rstd[{r}] mismatch: got {} ref {ref_rstd}",
                cand.name(),
                rstd_got[r]
            );
            for c in 0..cols {
                let ref_val = bf16_to_f32(f32_to_bf16(
                    bf16_to_f32(x_bf16[r * cols + c]) * rstd_got[r] * bf16_to_f32(w_bf16[c]),
                ));
                let got = bf16_to_f32(out_got[r * cols + c]);
                assert!(
                    (got - ref_val).abs() <= 1e-2,
                    "{} bf16 rmsnorm_fwd out[{r},{c}] mismatch: got {got} ref {ref_val}",
                    cand.name(),
                );
            }
        }
    }

    // 2. bf16 RMSNorm dx (heterogeneous HeldLine [bf16, f32] + 2 broadcast OuterLive words!)
    // Use uneven row length D = 773 to exercise scalar tail & uneven bounds!
    let rows_dx = 5usize;
    let cols_dx = 773usize;
    let body_dx = ComposedBody::new(
        &rmsnorm_dx_desc(rows_dx, cols_dx, "bfloat16"),
        &layout_2d(rows_dx, cols_dx),
    )
    .expect("bf16 rmsnorm_dx");
    let dy_bf16: Vec<u16> = (0..rows_dx * cols_dx)
        .map(|i| f32_to_bf16((((i * 11 + 2) % 13) as f32 - 6.0) * 0.125))
        .collect();
    let x_dx_bf16: Vec<u16> = (0..rows_dx * cols_dx)
        .map(|i| f32_to_bf16((((i * 7 + 1) % 15) as f32 - 7.0) * 0.125))
        .collect();
    let w_dx_bf16: Vec<u16> = (0..cols_dx)
        .map(|i| f32_to_bf16(0.75 + ((i * 5) % 9) as f32 * 0.0625))
        .collect();
    let rstd_dx: Vec<f32> = (0..rows_dx).map(|r| 0.5 + r as f32 * 0.1).collect();

    let dy_h = client.create_from_slice(u16::as_bytes(&dy_bf16));
    let w_dx_h = client.create_from_slice(u16::as_bytes(&w_dx_bf16));
    let x_dx_h = client.create_from_slice(u16::as_bytes(&x_dx_bf16));
    let rstd_dx_h = client.create_from_slice(f32::as_bytes(&rstd_dx));

    let prob_dx = body_dx.problem();
    let held_dx = candidates
        .iter()
        .find(|c| c.is_held() && c.try_prepare_problem(&prob_dx).is_ok())
        .expect("held dx candidate");
    let stream_dx = candidates
        .iter()
        .find(|c| !c.is_held() && c.try_prepare_problem(&prob_dx).is_ok())
        .expect("streaming dx candidate");

    for cand in [held_dx, stream_dx] {
        let dx_h = client.empty(rows_dx * cols_dx * 2);
        let bufs = vec![
            (
                dy_h.clone(),
                ElemType::Float(FloatKind::BF16),
                rows_dx * cols_dx,
            ),
            (w_dx_h.clone(), ElemType::Float(FloatKind::BF16), cols_dx),
            (
                x_dx_h.clone(),
                ElemType::Float(FloatKind::BF16),
                rows_dx * cols_dx,
            ),
            (rstd_dx_h.clone(), ElemType::Float(FloatKind::F32), rows_dx),
            (
                dx_h.clone(),
                ElemType::Float(FloatKind::BF16),
                rows_dx * cols_dx,
            ),
        ];
        launch(&client, cand, &body_dx, &bufs, &[])
            .unwrap_or_else(|e| panic!("launch {} on bf16 rmsnorm_dx failed: {e}", cand.name()));
        let dx_bytes = client.read_one(dx_h).unwrap();
        let dx_got = u16::from_bytes(&dx_bytes);
        for (r, &rstd_r) in rstd_dx.iter().enumerate() {
            let mut s = 0.0f64;
            for (c, &w_c) in w_dx_bf16.iter().enumerate() {
                let idx = r * cols_dx + c;
                s += (bf16_to_f32(dy_bf16[idx]) as f64)
                    * (bf16_to_f32(w_c) as f64)
                    * (bf16_to_f32(x_dx_bf16[idx]) as f64);
            }
            let rr = rstd_r as f64;
            let coeff = s * rr * rr / cols_dx as f64;
            for (c, &w_c) in w_dx_bf16.iter().enumerate() {
                let idx = r * cols_dx + c;
                let ref_dx = rr
                    * ((bf16_to_f32(dy_bf16[idx]) as f64) * (bf16_to_f32(w_c) as f64)
                        - (bf16_to_f32(x_dx_bf16[idx]) as f64) * coeff);
                let got = bf16_to_f32(dx_got[idx]) as f64;
                assert!(
                    (got - ref_dx).abs() <= 2e-2,
                    "{} bf16 rmsnorm_dx [{r},{c}] mismatch: got {got} ref {ref_dx}",
                    cand.name()
                );
            }
        }
    }

    // 3. Non-normalization row-centering (`y = x - mean(x)`) at uneven D = 37 across HeldRow + Streaming
    let rows_rc = 7usize;
    let cols_rc = 37usize;
    let body_rc = ComposedBody::new(
        &row_center_desc(rows_rc, cols_rc),
        &layout_2d(rows_rc, cols_rc),
    )
    .expect("row_center");
    let rc_in: Vec<f32> = (0..rows_rc * cols_rc)
        .map(|i| ((i * 5 + 3) % 19) as f32 - 9.0)
        .collect();
    let rc_in_h = client.create_from_slice(f32::as_bytes(&rc_in));
    let prob_rc = body_rc.problem();
    for want_held in [true, false] {
        let cand = candidates
            .iter()
            .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_rc).is_ok())
            .expect("row_center candidate");
        let rc_out_h = client.empty(rows_rc * cols_rc * 4);
        let bufs = vec![
            (
                rc_in_h.clone(),
                ElemType::Float(FloatKind::F32),
                rows_rc * cols_rc,
            ),
            (
                rc_out_h.clone(),
                ElemType::Float(FloatKind::F32),
                rows_rc * cols_rc,
            ),
        ];
        launch(&client, cand, &body_rc, &bufs, &[]).unwrap();
        let out_bytes = client.read_one(rc_out_h).unwrap();
        let out = f32::from_bytes(&out_bytes);
        for r in 0..rows_rc {
            let mean: f64 = (0..cols_rc)
                .map(|c| rc_in[r * cols_rc + c] as f64)
                .sum::<f64>()
                / cols_rc as f64;
            for c in 0..cols_rc {
                let expected = rc_in[r * cols_rc + c] as f64 - mean;
                let got = out[r * cols_rc + c] as f64;
                assert!(
                    (got - expected).abs() < 1e-5,
                    "{} row_center[{r},{c}] mismatch: got {got} ref {expected}",
                    cand.name()
                );
            }
        }
    }

    // 4. Non-normalization L2 norm (`y = x * rsqrt(sum(x^2) + eps)`) at D = 256 across Cube + Plane
    let rows_l2 = 4usize;
    let cols_l2 = 256usize;
    let body_l2 = ComposedBody::new(
        &l2_norm_desc(rows_l2, cols_l2),
        &layout_2d(rows_l2, cols_l2),
    )
    .expect("l2_norm");
    let l2_in: Vec<f32> = (0..rows_l2 * cols_l2)
        .map(|i| (((i * 3 + 1) % 9) as f32 - 4.0) * 0.5)
        .collect();
    let l2_in_h = client.create_from_slice(f32::as_bytes(&l2_in));
    let prob_l2 = body_l2.problem();
    for prefix in ["plane-held", "cube-held", "cube-streaming"] {
        let cand = candidates
            .iter()
            .find(|c| c.name().starts_with(prefix) && c.try_prepare_problem(&prob_l2).is_ok())
            .unwrap_or_else(|| panic!("missing candidate {prefix}"));
        let l2_out_h = client.empty(rows_l2 * cols_l2 * 4);
        let bufs = vec![
            (
                l2_in_h.clone(),
                ElemType::Float(FloatKind::F32),
                rows_l2 * cols_l2,
            ),
            (
                l2_out_h.clone(),
                ElemType::Float(FloatKind::F32),
                rows_l2 * cols_l2,
            ),
        ];
        launch(&client, cand, &body_l2, &bufs, &[]).unwrap();
        let out_bytes = client.read_one(l2_out_h).unwrap();
        let out = f32::from_bytes(&out_bytes);
        for r in 0..rows_l2 {
            let s: f64 = (0..cols_l2)
                .map(|c| {
                    let v = l2_in[r * cols_l2 + c] as f64;
                    v * v
                })
                .sum();
            let inv = 1.0 / (s + 1e-12).sqrt();
            for c in 0..cols_l2 {
                let expected = l2_in[r * cols_l2 + c] as f64 * inv;
                let got = out[r * cols_l2 + c] as f64;
                assert!(
                    (got - expected).abs() < 1e-5,
                    "{} l2_norm[{r},{c}] mismatch: got {got} ref {expected}",
                    cand.name()
                );
            }
        }
    }
}

#[test]
fn gpu_launches_gated_zero_live_1d_and_mixed_dtype_outputs() {
    use cubek_std::Hardware;

    let client = test_cuda_client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // 1. Gated row scaling (`y = gate * (x * rsqrt(sum(x^2) + eps))`) with bf16 inputs -> f32 output.
    // Verifies:
    // - Stage-1-only input `gate` is NOT put in `element_live` or `retained_slots`
    // - Mixed-dtype (bf16 input, f32 output) selects f32 `storage_elem` ceiling (lane_count <= 4)
    let rows = 6usize;
    let cols = 64usize;
    let gated_desc = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": cols},
        "buffers": [
            buf_2d(rows, cols, "bfloat16", "read"),
            buf_2d(rows, cols, "bfloat16", "read"),
            buf_2d(rows, cols, "float32", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "x_raw", "op": "load", "args": [], "buffer": 0, "dtype": "bfloat16", "semantic_dtype": "bfloat16", "index": idx_2d(cols)},
            {"id": "x_f32", "op": "cast", "args": ["x_raw"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "sq", "op": "mul", "args": ["x_f32", "x_f32"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["sq"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
            {"id": "eps", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1e-6},
            {"id": "se", "op": "add", "args": ["s", "eps"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "inv", "op": "rsqrt", "args": ["se"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "g_raw", "op": "load", "args": [], "buffer": 1, "dtype": "bfloat16", "semantic_dtype": "bfloat16", "index": idx_2d(cols)},
            {"id": "g_f32", "op": "cast", "args": ["g_raw"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "nx", "op": "mul", "args": ["x_f32", "inv"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "y", "op": "mul", "args": ["g_f32", "nx"], "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "buffer": 2, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
        ]
    });
    let body_g = ComposedBody::new(&gated_desc, &layout_2d(rows, cols)).expect("gated");
    assert_eq!(body_g.dag.element_live.len(), 1);
    assert_eq!(body_g.dag.element_live[0].id, "x_f32");
    assert_eq!(body_g.retention.retained_slots.len(), 1);
    assert_eq!(body_g.retention.retained_slots[0].id, "x_raw");
    assert_eq!(body_g.retention.live_bytes_per_elem, 2);
    assert_eq!(body_g.storage_elem, ElemType::Float(FloatKind::F32));

    let x_bf16: Vec<u16> = (0..rows * cols)
        .map(|i| f32_to_bf16((((i * 7 + 2) % 11) as f32 - 5.0) * 0.25))
        .collect();
    let g_bf16: Vec<u16> = (0..rows * cols)
        .map(|i| f32_to_bf16(0.5 + ((i * 3) % 7) as f32 * 0.125))
        .collect();
    let x_h = client.create_from_slice(u16::as_bytes(&x_bf16));
    let g_h = client.create_from_slice(u16::as_bytes(&g_bf16));
    let prob_g = body_g.problem();
    for want_held in [true, false] {
        let cand = candidates
            .iter()
            .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_g).is_ok())
            .expect("gated candidate");
        assert!(cand.try_prepare_problem(&prob_g).unwrap().lane_count() <= 4);
        let out_h = client.empty(rows * cols * 4);
        let bufs = vec![
            (x_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
            (g_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
            (out_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
        ];
        launch(&client, cand, &body_g, &bufs, &[]).unwrap();
        let out_bytes = client.read_one(out_h).unwrap();
        let out = f32::from_bytes(&out_bytes);
        for r in 0..rows {
            let s: f64 = (0..cols)
                .map(|c| {
                    let v = bf16_to_f32(x_bf16[r * cols + c]) as f64;
                    v * v
                })
                .sum();
            let inv = 1.0 / (s + 1e-6).sqrt();
            for c in 0..cols {
                let idx = r * cols + c;
                let expected =
                    (bf16_to_f32(g_bf16[idx]) as f64) * (bf16_to_f32(x_bf16[idx]) as f64) * inv;
                assert!(
                    (out[idx] as f64 - expected).abs() < 1e-5,
                    "{} gated[{r},{c}] mismatch: got {} ref {expected}",
                    cand.name(),
                    out[idx]
                );
            }
        }
    }

    // 2. Zero-ElementLive broadcast store (`y[r] = sum(x)`) on 1D layout (`outer.dims = []`)
    // AND D = 1 edge case!
    for cols_1d in [1usize, 19usize] {
        let desc_1d = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": 1},
            "outer": {"op": "constant", "value": 1},
            "reduction_extent": {"op": "constant", "value": cols_1d},
            "buffers": [
                buf_1d(cols_1d, "float32", "read"),
                buf_1d(cols_1d, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"op": "store", "buffer": 1, "args": ["s"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}, "iteration_scope": "reduction"}
            ]
        });
        let layout_1d = json!({
            "outer": {"dims": [], "strides": []},
            "reduction": {"dims": [cols_1d], "strides": [1]}
        });
        let body_1d = ComposedBody::new(&desc_1d, &layout_1d).expect("1d zero-live");
        assert_eq!(body_1d.retention.retained_slots.len(), 0);
        assert_eq!(body_1d.retention.live_bytes_per_elem, 0);
        assert_eq!(body_1d.retention.outer_live_words, 1);

        let x_vals: Vec<f32> = (0..cols_1d).map(|i| (i as f32) * 0.5 + 1.0).collect();
        let ref_sum: f32 = x_vals.iter().sum();
        let x_h = client.create_from_slice(f32::as_bytes(&x_vals));
        let prob_1d = body_1d.problem();
        for want_held in [true, false] {
            let cand = candidates
                .iter()
                .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_1d).is_ok())
                .expect("1d candidate");
            let y_h = client.empty(cols_1d * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), cols_1d),
                (y_h.clone(), ElemType::Float(FloatKind::F32), cols_1d),
            ];
            launch(&client, cand, &body_1d, &bufs, &[]).unwrap();
            let out_bytes = client.read_one(y_h).unwrap();
            let out = f32::from_bytes(&out_bytes);
            for (c, &got) in out.iter().enumerate() {
                assert!(
                    (got - ref_sum).abs() < 1e-5,
                    "{} 1d(D={cols_1d})[{c}] mismatch: got {got} ref {ref_sum}",
                    cand.name()
                );
            }
        }
    }
}

#[test]
fn gpu_regression_index_op_reduction_domain_and_1d_held_retention() {
    use cubek_std::Hardware;

    let client = test_cuda_client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // Regression 1: `"op": "index"` referencing `{"op": "reduction"}` must be
    // `Domain::Element` (never broadcast from `r = 0` via `OuterStage`), and
    // recomputed rather than occupying a HeldRow register slot.
    // Computes: `s[x] = sum_r(x[x, r] * float(r))`, `y[x, r] = x[x, r] - s[x] / D + float(r)`.
    let rows = 4usize;
    let cols = 32usize;
    let idx_desc = json!({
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
            {"id": "r_i64", "op": "index", "args": [], "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "reduction"}},
            {"id": "r_f32", "op": "cast", "args": ["r_i64"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "xr", "op": "mul", "args": ["x", "r_f32"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["xr"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
            {"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64},
            {"id": "m", "op": "mul", "args": ["s", "inv_d"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "d", "op": "sub", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "y", "op": "add", "args": ["d", "r_f32"], "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
        ]
    });
    let body_idx = ComposedBody::new(&idx_desc, &layout_2d(rows, cols)).expect("index_op body");
    // `r_i64` and `r_f32` must be Element domain (not Outer!) and recomputed (only `x` held).
    assert_eq!(body_idx.dag.op_domains[1], Domain::Element);
    assert_eq!(body_idx.dag.op_domains[2], Domain::Element);
    assert_eq!(body_idx.retention.outer_live_slots.len(), 1);
    assert_eq!(body_idx.retention.outer_live_slots[0].id, "s");
    assert_eq!(body_idx.retention.retained_slots.len(), 1);
    assert_eq!(body_idx.retention.retained_slots[0].id, "x");
    assert_eq!(body_idx.retention.live_bytes_per_elem, 4);

    let x_in: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.25)
        .collect();
    let x_h = client.create_from_slice(f32::as_bytes(&x_in));
    let prob_idx = body_idx.problem();
    for want_held in [true, false] {
        let cand = candidates
            .iter()
            .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_idx).is_ok())
            .expect("index_op candidate");
        let y_h = client.empty(rows * cols * 4);
        let bufs = vec![
            (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
        ];
        launch(&client, cand, &body_idx, &bufs, &[]).unwrap();
        let out_bytes = client.read_one(y_h).unwrap();
        let out = f32::from_bytes(&out_bytes);
        for r in 0..rows {
            let s: f64 = (0..cols)
                .map(|c| (x_in[r * cols + c] as f64) * (c as f64))
                .sum();
            let m = s / cols as f64;
            for c in 0..cols {
                let expected = (x_in[r * cols + c] as f64) - m + (c as f64);
                let got = out[r * cols + c] as f64;
                assert!(
                    (got - expected).abs() < 1e-4,
                    "{} index_op[{r},{c}] mismatch: got {got} ref {expected}",
                    cand.name()
                );
            }
        }
    }

    // Regression 2: 1D layout (`outer.dims = []`) full-domain input `x` must be
    // retained in HeldRow (not misclassified as an outer-broadcast reload).
    let cols_1d = 64usize;
    let rc_1d_desc = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": 1},
        "outer": {"op": "constant", "value": 1},
        "reduction_extent": {"op": "constant", "value": cols_1d},
        "buffers": [
            buf_1d(cols_1d, "float32", "read"),
            buf_1d(cols_1d, "float32", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
            {"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols_1d as f64},
            {"id": "m", "op": "mul", "args": ["s", "inv_d"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "y", "op": "sub", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}, "iteration_scope": "reduction"}
        ]
    });
    let layout_1d = json!({
        "outer": {"dims": [], "strides": []},
        "reduction": {"dims": [cols_1d], "strides": [1]}
    });
    let body_1d_rc = ComposedBody::new(&rc_1d_desc, &layout_1d).expect("1d row_center");
    assert_eq!(body_1d_rc.retention.retained_slots.len(), 1);
    assert_eq!(body_1d_rc.retention.retained_slots[0].id, "x");
    assert_eq!(body_1d_rc.retention.live_bytes_per_elem, 4);
    assert_eq!(body_1d_rc.read_bytes_per_elem, 4);
    // HeldRow final stage must NOT reload buffer 0!
    assert_eq!(
        referenced_buffers_across([body_1d_rc.retention.final_held_ops.as_slice()]),
        vec![(1, true)]
    );

    let x1d: Vec<f32> = (0..cols_1d).map(|c| (c as f32) * 0.5 - 10.0).collect();
    let mean1d: f64 = x1d.iter().map(|&v| v as f64).sum::<f64>() / cols_1d as f64;
    let x1d_h = client.create_from_slice(f32::as_bytes(&x1d));
    let prob_1d_rc = body_1d_rc.problem();
    for want_held in [true, false] {
        let cand = candidates
            .iter()
            .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_1d_rc).is_ok())
            .expect("1d row_center candidate");
        let y_h = client.empty(cols_1d * 4);
        let bufs = vec![
            (x1d_h.clone(), ElemType::Float(FloatKind::F32), cols_1d),
            (y_h.clone(), ElemType::Float(FloatKind::F32), cols_1d),
        ];
        launch(&client, cand, &body_1d_rc, &bufs, &[]).unwrap();
        let out_bytes = client.read_one(y_h).unwrap();
        let out = f32::from_bytes(&out_bytes);
        for (c, &got) in out.iter().enumerate() {
            let expected = x1d[c] as f64 - mean1d;
            assert!(
                (got as f64 - expected).abs() < 1e-5,
                "{} 1d_row_center[{c}] mismatch: got {got} ref {expected}",
                cand.name()
            );
        }
    }
}

#[test]
fn gpu_launches_dynamic_descriptor_across_held_and_streaming() {
    use cubek_std::Hardware;

    let client = test_cuda_client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // Dynamic descriptor with runtime scalars:
    //   slot 0: rows (int64, positive)
    //   slot 1: cols (int64, positive)
    //   slot 2: inv_d = 1.0 / cols (float64 scalar_value, passed as i64 bits)
    // Computes: `y[r, c] = x[r, c] - sum_c(x[r, c]) * float32(inv_d)`
    let dyn_idx = json!({
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]},
            {"op": "reduction"}
        ]
    });
    let dyn_buf = |access: &str| {
        json!({
            "dtype": "float32",
            "access": access,
            "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
            "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}],
            "offset": {"op": "constant", "value": 0}
        })
    };
    let dyn_desc = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "scalar", "slot": 0},
        "outer": {"op": "scalar", "slot": 0},
        "reduction_extent": {"op": "scalar", "slot": 1},
        "scalars": [
            {"dtype": "int64", "id": 0, "positive": true},
            {"dtype": "int64", "id": 1, "positive": true},
            {"dtype": "float64", "id": 2, "positive": false},
        ],
        "buffers": [dyn_buf("read"), dyn_buf("write")],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": dyn_idx},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
            {"id": "inv_f64", "op": "scalar_value", "args": [], "slot": 2, "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "inv_d", "op": "cast", "args": ["inv_f64"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "m", "op": "mul", "args": ["s", "inv_d"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "y", "op": "sub", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": dyn_idx, "iteration_scope": "reduction"}
        ]
    });

    // Negative test: runtime scalars disagree with layout.
    let body_check = ComposedBody::new(&dyn_desc, &layout_2d(4, 64)).expect("dyn body");
    let err = body_check
        .validate_runtime_extents(&[4, 128, (1.0f64 / 128.0).to_bits() as i64])
        .unwrap_err();
    assert!(
        err.contains("layout reduction extent 64 disagrees with descriptor reduction_extent 128"),
        "unexpected dynamic mismatch error: {err}"
    );

    // Run the EXACT SAME dynamic descriptor across shapes crossing HeldRow -> Streaming!
    let mut saw_held = false;
    let mut saw_streaming = false;
    for (rows, cols) in [(4usize, 64usize), (2usize, 65536usize)] {
        let body = ComposedBody::new(&dyn_desc, &layout_2d(rows, cols)).expect("dyn body");
        let prob = body.problem();
        let selected_name =
            ComposeCandidate::select_by_rule(&hw, &prob).expect("rule selects candidate");
        let cand = candidates
            .iter()
            .find(|c| c.name() == selected_name)
            .expect("selected candidate listed");
        saw_held |= cand.is_held();
        saw_streaming |= !cand.is_held();

        let x_vals: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7 + 3) % 11) as f32 - 5.0)
            .collect();
        let x_h = client.create_from_slice(f32::as_bytes(&x_vals));
        let y_h = client.empty(rows * cols * 4);
        let inv_bits = (1.0f64 / cols as f64).to_bits() as i64;
        let runtime_scalars = [rows as i64, cols as i64, inv_bits];
        let bufs = vec![
            (x_h, ElemType::Float(FloatKind::F32), rows * cols),
            (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
        ];
        launch(&client, cand, &body, &bufs, &runtime_scalars).unwrap_or_else(|e| {
            panic!(
                "dynamic launch {} at ({rows}, {cols}) failed: {e}",
                cand.name()
            )
        });
        let out_bytes = client.read_one(y_h).unwrap();
        let out = f32::from_bytes(&out_bytes);
        for r in 0..rows {
            let mean: f64 =
                (0..cols).map(|c| x_vals[r * cols + c] as f64).sum::<f64>() / cols as f64;
            for c in [0, 1, cols / 2, cols - 1] {
                let expected = x_vals[r * cols + c] as f64 - mean;
                let got = out[r * cols + c] as f64;
                assert!(
                    (got - expected).abs() < 1e-4,
                    "{} dynamic({rows},{cols})[{r},{c}] mismatch: got {got} ref {expected}",
                    cand.name()
                );
            }
        }
    }
    assert!(
        saw_held && saw_streaming,
        "expected dynamic transition across HeldRow ({saw_held}) and Streaming ({saw_streaming})"
    );
}

#[test]
fn gpu_launches_captured_multi_reduction_vertical_slice() {
    use cubek_std::Hardware;

    let fixtures = load_captured_fixtures();
    let client = test_cuda_client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    let cube_pair = |prob: &ComposeRoutineProblem, label: &str| {
        let held = candidates
            .iter()
            .find(|c| c.name().starts_with("cube-held") && c.try_prepare_problem(prob).is_ok())
            .unwrap_or_else(|| panic!("missing cube-held for {label}"));
        let stream = candidates
            .iter()
            .find(|c| c.name().starts_with("cube-streaming") && c.try_prepare_problem(prob).is_ok())
            .unwrap_or_else(|| panic!("missing cube-streaming for {label}"));
        [held, stream]
    };

    // 1. softmax_fwd (K = 2 dependent, dead-slot reuse, f32[64, 512])
    {
        let fx = &fixtures["softmax_fwd"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, cols) = (64usize, 512usize);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.25)
            .collect();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for cand in cube_pair(&body.problem(), "softmax_fwd") {
            let y_h = client.empty(rows * cols * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let exps: Vec<f64> = row.iter().map(|&v| ((v as f64) - m).exp()).collect();
                let s: f64 = exps.iter().sum();
                for c in 0..cols {
                    let expected = exps[c] / s;
                    assert!(
                        (y[r * cols + c] as f64 - expected).abs() < 1e-6,
                        "{} softmax_fwd[{r},{c}]: got {} ref {expected}",
                        cand.name(),
                        y[r * cols + c]
                    );
                }
            }
        }
    }

    // 2. softmax_fwd_bf16 (K = 2, narrowed bf16 + f32 exp slot)
    {
        let fx = &fixtures["softmax_fwd_bf16"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, cols) = (64usize, 512usize);
        let x_bf16: Vec<u16> = (0..rows * cols)
            .map(|i| f32_to_bf16((((i * 13 + 5) % 23) as f32 - 11.0) * 0.25))
            .collect();
        let x_h = client.create_from_slice(u16::as_bytes(&x_bf16));
        for cand in cube_pair(&body.problem(), "softmax_fwd_bf16") {
            let y_h = client.empty(rows * cols * 2);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
                (y_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let y = u16::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
            for r in 0..rows {
                let vals: Vec<f64> = (0..cols)
                    .map(|c| bf16_to_f32(x_bf16[r * cols + c]) as f64)
                    .collect();
                let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = vals.iter().map(|&v| (v - m).exp()).collect();
                let s: f64 = exps.iter().sum();
                for c in 0..cols {
                    let expected = exps[c] / s;
                    let got = bf16_to_f32(y[r * cols + c]) as f64;
                    assert!(
                        (got - expected).abs() < 1e-2,
                        "{} softmax_fwd_bf16[{r},{c}]: got {got} ref {expected}",
                        cand.name()
                    );
                }
            }
        }
    }

    // 3. log_softmax_fwd (K = 2 with generic `log` op)
    {
        let fx = &fixtures["log_softmax_fwd"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, cols) = (64usize, 512usize);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 11 + 7) % 31) as f32 - 15.0) * 0.2)
            .collect();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for cand in cube_pair(&body.problem(), "log_softmax_fwd") {
            let y_h = client.empty(rows * cols * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let s: f64 = row.iter().map(|&v| ((v as f64) - m).exp()).sum();
                let lse = m + s.ln();
                for c in 0..cols {
                    let expected = (row[c] as f64) - lse;
                    assert!(
                        (y[r * cols + c] as f64 - expected).abs() < 1e-5,
                        "{} log_softmax_fwd[{r},{c}]: got {} ref {expected}",
                        cand.name(),
                        y[r * cols + c]
                    );
                }
            }
        }
    }

    // 4. logsumexp (K = 2 outer-only, cross-barrier outer reuse + ±inf edge rows)
    {
        let fx = &fixtures["logsumexp"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, cols) = (64usize, 512usize);
        let mut x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.25)
            .collect();
        // Row 0: all -inf -> logsumexp = -inf; Row 1: contains +inf -> +inf.
        x[..cols].fill(f32::NEG_INFINITY);
        x[cols + 17] = f32::INFINITY;
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for cand in cube_pair(&body.problem(), "logsumexp") {
            let y_h = client.empty(rows * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (y_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
            assert_eq!(
                y[0],
                f32::NEG_INFINITY,
                "{} logsumexp -inf row",
                cand.name()
            );
            assert_eq!(y[1], f32::INFINITY, "{} logsumexp +inf row", cand.name());
            for r in 2..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let s: f64 = row.iter().map(|&v| ((v as f64) - m).exp()).sum();
                let expected = m + s.ln();
                assert!(
                    (y[r] as f64 - expected).abs() < 1e-5,
                    "{} logsumexp[{r}]: got {} ref {expected}",
                    cand.name(),
                    y[r]
                );
            }
        }
    }

    // 5. layernorm_fwd (K = 2, dual-scope outer + reduction stores, `div_rn` zero-var constant row!)
    {
        let fx = &fixtures["layernorm_fwd"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let prob = body.problem();
        let (rows, cols) = (prob.row_count(), prob.reduced_extent());
        let mut x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.25)
            .collect();
        // Constant non-power-of-two row (0.3) tests `div_rn` zero-variance preservation!
        x[..cols].fill(0.3f32);
        let w: Vec<f32> = (0..cols).map(|c| 0.5 + (c % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..cols).map(|c| -0.2 + (c % 5) as f32 * 0.05).collect();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let w_h = client.create_from_slice(f32::as_bytes(&w));
        let b_h = client.create_from_slice(f32::as_bytes(&b));
        for cand in cube_pair(&prob, "layernorm_fwd") {
            let mean_h = client.empty(rows * 4);
            let rstd_h = client.empty(rows * 4);
            let out_h = client.empty(rows * cols * 4);
            // Buffers in fixture: 0=x, 1=weight, 2=bias, 3=mean, 4=rstd, 5=out
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (w_h.clone(), ElemType::Float(FloatKind::F32), cols),
                (b_h.clone(), ElemType::Float(FloatKind::F32), cols),
                (mean_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (rstd_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (out_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let mean = f32::from_bytes(&client.read_one(mean_h).unwrap()).to_vec();
            let rstd = f32::from_bytes(&client.read_one(rstd_h).unwrap()).to_vec();
            let out = f32::from_bytes(&client.read_one(out_h).unwrap()).to_vec();
            // Row 0 is constant 0.3 -> exact mean = 0.3, exact var = 0 -> rstd = 1/sqrt(1e-5)!
            assert_eq!(
                mean[0],
                0.3f32,
                "{} layernorm_fwd const row mean",
                cand.name()
            );
            let expected_const_rstd = 1.0f64 / (1e-5f64).sqrt();
            assert!(
                (rstd[0] as f64 - expected_const_rstd).abs() < 1e-2,
                "{} layernorm_fwd const row rstd: got {} ref {expected_const_rstd}",
                cand.name(),
                rstd[0]
            );
            for r in [0usize, 1, 17, rows / 2, rows - 1] {
                let row = &x[r * cols..(r + 1) * cols];
                let m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let v: f64 = row.iter().map(|&u| (u as f64 - m).powi(2)).sum::<f64>() / cols as f64;
                let rs = 1.0 / (v + 1e-5).sqrt();
                assert!((mean[r] as f64 - m).abs() < 1e-5);
                assert!((rstd[r] as f64 - rs).abs() < 1e-3);
                for c in [0, 17, cols / 2, cols - 1] {
                    let expected = ((row[c] as f64) - m) * rs * (w[c] as f64) + (b[c] as f64);
                    assert!(
                        (out[r * cols + c] as f64 - expected).abs() < 1e-4,
                        "{} layernorm_fwd[{r},{c}]: got {} ref {expected}",
                        cand.name(),
                        out[r * cols + c]
                    );
                }
            }
        }
    }

    // 6. layernorm_bwd_dx (K = 1, M = 2 parallel sums)
    {
        let fx = &fixtures["layernorm_bwd_dx"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let prob = body.problem();
        let (rows, cols) = (prob.row_count(), prob.reduced_extent());
        let dy: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + 2) % 13) as f32 - 6.0) * 0.25)
            .collect();
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();
        let w: Vec<f32> = (0..cols).map(|c| 0.5 + (c % 9) as f32 * 0.1).collect();
        let mean: Vec<f32> = (0..rows).map(|r| (r % 5) as f32 * 0.1 - 0.2).collect();
        let rstd: Vec<f32> = (0..rows).map(|r| 0.8 + (r % 4) as f32 * 0.1).collect();
        let dy_h = client.create_from_slice(f32::as_bytes(&dy));
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let w_h = client.create_from_slice(f32::as_bytes(&w));
        let mean_h = client.create_from_slice(f32::as_bytes(&mean));
        let rstd_h = client.create_from_slice(f32::as_bytes(&rstd));
        // Inspect descriptor buffer order: 0=dy, 1=w, 2=x, 3=mean, 4=rstd, 5=dx
        // Verify sizes match fixture descriptor before launching.
        let desc_bufs = fx["descriptor"]["buffers"].as_array().unwrap();
        let buf_lens: Vec<usize> = desc_bufs
            .iter()
            .map(|b| {
                b["size"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d["value"].as_u64().unwrap() as usize)
                    .product()
            })
            .collect();
        assert_eq!(
            buf_lens,
            vec![rows * cols, cols, rows * cols, rows, rows, rows * cols]
        );
        for cand in cube_pair(&prob, "layernorm_bwd_dx") {
            let dx_h = client.empty(rows * cols * 4);
            let bufs = vec![
                (dy_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (w_h.clone(), ElemType::Float(FloatKind::F32), cols),
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (mean_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (rstd_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (dx_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let dx = f32::from_bytes(&client.read_one(dx_h).unwrap()).to_vec();
            for r in [0usize, 1, 17, rows / 2, rows - 1] {
                let mut s1 = 0.0f64;
                let mut s2 = 0.0f64;
                for (c, &w_c) in w.iter().enumerate().take(cols) {
                    let idx = r * cols + c;
                    let dyw = (dy[idx] as f64) * (w_c as f64);
                    let xhat = ((x[idx] as f64) - (mean[r] as f64)) * (rstd[r] as f64);
                    s1 += dyw;
                    s2 += dyw * xhat;
                }
                let scale = (rstd[r] as f64) / (cols as f64);
                for c in [0, 31, cols / 2, cols - 1] {
                    let idx = r * cols + c;
                    let dyw = (dy[idx] as f64) * (w[c] as f64);
                    let xhat = ((x[idx] as f64) - (mean[r] as f64)) * (rstd[r] as f64);
                    let expected = scale * (dyw * (cols as f64) - s1 - xhat * s2);
                    assert!(
                        (dx[idx] as f64 - expected).abs() < 1e-4,
                        "{} layernorm_bwd_dx[{r},{c}]: got {} ref {expected}",
                        cand.name(),
                        dx[idx]
                    );
                }
            }
        }
    }

    // 7. minmax_norm (K = 1, M = 2 parallel Min + Max, including NaN propagation row!)
    {
        let fx = &fixtures["minmax_norm"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, cols) = (64usize, 512usize);
        let mut x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 9 + 1) % 21) as f32 - 10.0) * 0.5)
            .collect();
        x[cols + 73] = f32::NAN;
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for cand in cube_pair(&body.problem(), "minmax_norm") {
            let y_h = client.empty(rows * cols * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
            // Row 1 had a NaN -> every output element in row 1 must be NaN!
            for c in [0, 73, cols - 1] {
                assert!(
                    y[cols + c].is_nan(),
                    "{} minmax_norm NaN row[{c}] expected NaN, got {}",
                    cand.name(),
                    y[cols + c]
                );
            }
            for r in [0usize, 2, 15, rows - 1] {
                let row = &x[r * cols..(r + 1) * cols];
                let mn = row.iter().copied().fold(f32::INFINITY, f32::min) as f64;
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                for c in [0, 17, cols - 1] {
                    let expected = ((row[c] as f64) - mn) / (mx - mn + 1e-6);
                    assert!(
                        (y[r * cols + c] as f64 - expected).abs() < 1e-5,
                        "{} minmax_norm[{r},{c}]: got {} ref {expected}",
                        cand.name(),
                        y[r * cols + c]
                    );
                }
            }
        }
    }

    // 8. cosine_sim (K = 2, M = [2, 1], outer-only!)
    {
        let fx = &fixtures["cosine_sim"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, cols) = (64usize, 512usize);
        let a: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 5 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();
        let b: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 11 + 1) % 19) as f32 - 9.0) * 0.25)
            .collect();
        let a_h = client.create_from_slice(f32::as_bytes(&a));
        let b_h = client.create_from_slice(f32::as_bytes(&b));
        for cand in cube_pair(&body.problem(), "cosine_sim") {
            let out_h = client.empty(rows * 4);
            let bufs = vec![
                (a_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (b_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (out_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let out = f32::from_bytes(&client.read_one(out_h).unwrap()).to_vec();
            for r in 0..rows {
                let na = a[r * cols..(r + 1) * cols]
                    .iter()
                    .map(|&v| (v as f64).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-8);
                let nb = b[r * cols..(r + 1) * cols]
                    .iter()
                    .map(|&v| (v as f64).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-8);
                let expected: f64 = (0..cols)
                    .map(|c| (a[r * cols + c] as f64 / na) * (b[r * cols + c] as f64 / nb))
                    .sum();
                assert!(
                    (out[r] as f64 - expected).abs() < 1e-5,
                    "{} cosine_sim[{r}]: got {} ref {expected}",
                    cand.name(),
                    out[r]
                );
            }
        }
    }

    // 9. two_sum_stats (K = 1, M = 2, outer-only, 0 held bytes!)
    {
        let fx = &fixtures["two_sum_stats"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, cols) = (64usize, 512usize);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 3 + 1) % 15) as f32 - 7.0) * 0.25)
            .collect();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for cand in cube_pair(&body.problem(), "two_sum_stats") {
            let s1_h = client.empty(rows * 4);
            let s2_h = client.empty(rows * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (s1_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (s2_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let s1 = f32::from_bytes(&client.read_one(s1_h).unwrap()).to_vec();
            let s2 = f32::from_bytes(&client.read_one(s2_h).unwrap()).to_vec();
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let ref1: f64 = row.iter().map(|&v| v as f64).sum();
                let ref2: f64 = row.iter().map(|&v| (v as f64).powi(2)).sum();
                assert!((s1[r] as f64 - ref1).abs() < 1e-4);
                assert!((s2[r] as f64 - ref2).abs() < 1e-3);
            }
        }
    }

    // 10. var_mean (K = 2, outer-only, `div_rn` zero-variance constant row!)
    {
        let fx = &fixtures["var_mean"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, cols) = (64usize, 512usize);
        let mut x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13 + 7) % 25) as f32 - 12.0) * 0.25)
            .collect();
        x[..cols].fill(0.7f32);
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for cand in cube_pair(&body.problem(), "var_mean") {
            let mean_h = client.empty(rows * 4);
            let var_h = client.empty(rows * 4);
            // Inductor var_mean buffer order: 0=x, 1=mean, 2=var
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (mean_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (var_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let mean = f32::from_bytes(&client.read_one(mean_h).unwrap()).to_vec();
            let var = f32::from_bytes(&client.read_one(var_h).unwrap()).to_vec();
            assert_eq!(mean[0], 0.7f32, "{} var_mean const row mean", cand.name());
            assert_eq!(
                var[0],
                0.0f32,
                "{} var_mean const row exact zero var",
                cand.name()
            );
            for r in 1..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let v: f64 = row.iter().map(|&u| (u as f64 - m).powi(2)).sum::<f64>() / cols as f64;
                assert!((mean[r] as f64 - m).abs() < 1e-5);
                assert!((var[r] as f64 - v).abs() < 1e-4);
            }
        }
    }

    // 11. Non-power-of-two D = 300 `div_rn` zero-variance constant row (discriminative against
    //     `mul(sum, 1/300.0)` rounding drift where `(0.3f32 * 300.0f32) * (1.0f32 / 300.0f32) != 0.3f32`!).
    {
        let (rows, cols) = (8usize, 300usize);
        let div_rn_desc = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_1d(rows, "float32", "write"),
                buf_1d(rows, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "s1", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "n_c", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": cols as f64},
                {"id": "mean", "op": "div_rn", "args": ["s1", "n_c"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "d", "op": "sub", "args": ["x", "mean"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "d2", "op": "mul", "args": ["d", "d"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "s2", "op": "reduction", "reduction_type": "sum", "args": ["d2"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"op": "store", "buffer": 1, "args": ["mean"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"id": "var", "op": "truediv", "args": ["s2", "n_c"], "dtype": "float32", "semantic_dtype": "float32"},
                {"op": "store", "buffer": 2, "args": ["var"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let body = ComposedBody::new(&div_rn_desc, &layout_2d(rows, cols)).unwrap();
        assert_eq!(body.retention.outer_live_slots[0].id, "mean");
        // Value 0.3f32 across D = 300: sum(300 * 0.3) = 90.0f32 exact; 90.0f32 / 300.0f32 == 0.3f32
        // under IEEE div_rn, whereas 90.0f32 * (1.0f32 / 300.0f32) != 0.3f32!
        let x = vec![0.3f32; rows * cols];
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for cand in cube_pair(&body.problem(), "div_rn_d300") {
            let mean_h = client.empty(rows * 4);
            let var_h = client.empty(rows * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (mean_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (var_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let mean = f32::from_bytes(&client.read_one(mean_h).unwrap()).to_vec();
            let var = f32::from_bytes(&client.read_one(var_h).unwrap()).to_vec();
            for r in 0..rows {
                assert_eq!(mean[r], 0.3f32, "{} div_rn D=300 mean[{r}]", cand.name());
                assert_eq!(
                    var[r],
                    0.0f32,
                    "{} div_rn D=300 exact zero var[{r}]",
                    cand.name()
                );
            }
        }
    }
}

/// Direct bridge GPU qualification for `OpVecPlan::SegmentedVector { width: 2 }`
/// loads AND stores inside a `lane_count == 4` kernel where chunk 0 (`r_base + 0`)
/// and chunk 1 (`r_base + 2`) are separated by a physical poison-filled stride gap.
#[test]
fn gpu_segmented_vector_width2_inside_lane4_poison_gap_load_and_store() {
    use cubecl_torch_compiler::replay::OpVecPlan;
    use cubek_std::Hardware;

    const POISON: f32 = 1.0e9;
    let client = test_cuda_client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    let rows = 8usize;
    let total_r = 8usize; // [2, 4] for primary buf0, [4, 2] for gapped secondary buf1 & store buf2

    // Primary buf0: outer=[8] stride 4, reduction=[2, 4] strides [80, 1] (len 160, gaps at [32..80], [112..160]).
    let idx_buf0 = json!({
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "constant", "value": 4}, {"op": "linear"}]},
            {"op": "mul", "args": [
                {"op": "constant", "value": 80},
                {"op": "floor_div", "args": [{"op": "reduction"}, {"op": "constant", "value": 4}]}
            ]},
            {"op": "mod", "args": [{"op": "reduction"}, {"op": "constant", "value": 4}]}
        ]
    });
    // Secondary gapped outer-broadcast buf1: reduction=[4, 2] strides [10, 1] (len 40, gaps at [2..10], [12..20], ...).
    let idx_buf1 = json!({
        "op": "add",
        "args": [
            {"op": "mul", "args": [
                {"op": "constant", "value": 10},
                {"op": "floor_div", "args": [{"op": "reduction"}, {"op": "constant", "value": 2}]}
            ]},
            {"op": "mod", "args": [{"op": "reduction"}, {"op": "constant", "value": 2}]}
        ]
    });
    // Gapped reduction-scope store buf2: outer=[8] stride 40, reduction=[4, 2] strides [10, 1] (len 320).
    let idx_buf2 = json!({
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "constant", "value": 40}, {"op": "linear"}]},
            {"op": "mul", "args": [
                {"op": "constant", "value": 10},
                {"op": "floor_div", "args": [{"op": "reduction"}, {"op": "constant", "value": 2}]}
            ]},
            {"op": "mod", "args": [{"op": "reduction"}, {"op": "constant", "value": 2}]}
        ]
    });

    let desc = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": total_r},
        "buffers": [
            {
                "dtype": "float32", "access": "read",
                "size": [{"op": "constant", "value": 2}, {"op": "constant", "value": rows}, {"op": "constant", "value": 4}],
                "stride": [{"op": "constant", "value": 80}, {"op": "constant", "value": 4}, {"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            },
            {
                "dtype": "float32", "access": "read",
                "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 2}],
                "stride": [{"op": "constant", "value": 10}, {"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            },
            {
                "dtype": "float32", "access": "write",
                "size": [{"op": "constant", "value": rows}, {"op": "constant", "value": 4}, {"op": "constant", "value": 2}],
                "stride": [{"op": "constant", "value": 40}, {"op": "constant", "value": 10}, {"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            },
            buf_1d(rows, "float32", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_buf0},
            {"id": "w", "op": "load", "args": [], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": idx_buf1},
            {"id": "xw", "op": "add", "args": ["x", "w"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["xw"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
            {"op": "store", "buffer": 3, "args": ["s"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
            {"id": "centered", "op": "sub", "args": ["xw", "s"], "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "buffer": 2, "args": ["centered"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_buf2, "iteration_scope": "reduction"}
        ]
    });
    let primary_layout = json!({
        "outer": {"dims": [rows], "strides": [4]},
        "reduction": {"dims": [2, 4], "strides": [80, 1]}
    });
    let body = ComposedBody::new(&desc, &primary_layout).expect("gapped multi-segment body");
    let problem = body.problem();
    assert_eq!(
        problem.vector_size(&hw),
        4,
        "primary layout must select lane_count=4"
    );

    // Verify exact per-op plans in BOTH HeldRow and Streaming ProgramSpecs before GPU launch:
    // buf0 load -> SegmentedVector { width: 4 }, buf1 load -> SegmentedVector { width: 2 },
    // buf2 store -> SegmentedVector { width: 2 }!
    for is_held in [true, false] {
        let spec = build_program_spec(&body.semantic, is_held, 4, &[16, 16, 16, 16], &[]);
        let b_plans = &spec.barriers[0].elem_op_vec_plans;
        assert!(
            b_plans.contains(&OpVecPlan::SegmentedVector { width: 4 }),
            "is_held={is_held}: expected primary load SegmentedVector(4), got {b_plans:?}"
        );
        assert!(
            b_plans.contains(&OpVecPlan::SegmentedVector { width: 2 }),
            "is_held={is_held}: expected secondary gapped load SegmentedVector(2), got {b_plans:?}"
        );
        let f_plans = &spec.final_stage.as_ref().expect("final stage").op_vec_plans;
        assert!(
            f_plans.contains(&OpVecPlan::SegmentedVector { width: 2 }),
            "is_held={is_held}: expected gapped store SegmentedVector(2), got {f_plans:?}"
        );
    }

    // Populate buf0 and buf1 with finite values in active slots and POISON in every stride gap.
    let mut buf0 = vec![POISON; 160];
    for row in 0..rows {
        for r in 0..total_r {
            let off = row * 4 + (r / 4) * 80 + (r % 4);
            buf0[off] = ((row * 13 + r * 7 + 3) % 19) as f32 * 0.25 - 2.0;
        }
    }
    let mut buf1 = vec![POISON; 40];
    for r in 0..total_r {
        let off = (r / 2) * 10 + (r % 2);
        buf1[off] = (r as f32 + 1.0) * 0.5;
    }
    let buf0_h = client.create_from_slice(f32::as_bytes(&buf0));
    let buf1_h = client.create_from_slice(f32::as_bytes(&buf1));

    // Pick both a HeldRow and a Streaming candidate and verify lane_count == 4 on each.
    let held_cand = candidates
        .iter()
        .find(|c| c.is_held() && c.try_prepare_problem(&problem).is_ok())
        .expect("applicable HeldRow candidate");
    let stream_cand = candidates
        .iter()
        .find(|c| !c.is_held() && c.try_prepare_problem(&problem).is_ok())
        .expect("applicable Streaming candidate");

    for cand in [held_cand, stream_cand] {
        let prep = cand.try_prepare_problem(&problem).expect("prepare");
        assert_eq!(
            prep.lane_count(),
            4,
            "{} must run at lane_count=4",
            cand.name()
        );

        // Pre-fill buf2 with POISON so any out-of-segment vector store clobbers a canary!
        let buf2_init = vec![POISON; rows * 40];
        let buf2_h = client.create_from_slice(f32::as_bytes(&buf2_init));
        let buf3_h = client.empty(rows * 4);
        let bufs = vec![
            (buf0_h.clone(), ElemType::Float(FloatKind::F32), buf0.len()),
            (buf1_h.clone(), ElemType::Float(FloatKind::F32), buf1.len()),
            (
                buf2_h.clone(),
                ElemType::Float(FloatKind::F32),
                buf2_init.len(),
            ),
            (buf3_h.clone(), ElemType::Float(FloatKind::F32), rows),
        ];
        launch(&client, cand, &body, &bufs, &[]).unwrap();

        let got_out2 = f32::from_bytes(&client.read_one(buf2_h).unwrap()).to_vec();
        let got_sum = f32::from_bytes(&client.read_one(buf3_h).unwrap()).to_vec();

        let mut active_mask = vec![false; rows * 40];
        for row in 0..rows {
            let mut sum_ref = 0.0f64;
            for r in 0..total_r {
                let x = buf0[row * 4 + (r / 4) * 80 + (r % 4)] as f64;
                let w = buf1[(r / 2) * 10 + (r % 2)] as f64;
                sum_ref += x + w;
            }
            assert!(
                (got_sum[row] as f64 - sum_ref).abs() < 1e-5,
                "{} outer sum[{row}]: got {} ref {sum_ref}",
                cand.name(),
                got_sum[row]
            );
            for r in 0..total_r {
                let x = buf0[row * 4 + (r / 4) * 80 + (r % 4)] as f64;
                let w = buf1[(r / 2) * 10 + (r % 2)] as f64;
                let expected = (x + w) - sum_ref;
                let dst = row * 40 + (r / 2) * 10 + (r % 2);
                active_mask[dst] = true;
                assert!(
                    (got_out2[dst] as f64 - expected).abs() < 1e-5,
                    "{} gapped store[{row},{r}] (off {dst}): got {} ref {expected}",
                    cand.name(),
                    got_out2[dst]
                );
            }
        }
        for (idx, (&val, &is_active)) in got_out2.iter().zip(&active_mask).enumerate() {
            if !is_active {
                assert_eq!(
                    val.to_bits(),
                    POISON.to_bits(),
                    "{} clobbered poison gap canary at buf2[{idx}]: got {val}",
                    cand.name()
                );
            }
        }
    }
}

/// Direct bridge GPU qualification for `PreparedComposedReduce::launch` live
/// revalidation: a dynamic launcher prepared at width 4 (`[3, 4]`, extent 12)
/// MUST refuse an equal-total-extent runtime geometry (`[2, 6]`, extent 12,
/// width 2) BEFORE GPU kernel submission (leaving sentinel output untouched),
/// while continuing to accept compatible width-4 geometries.
#[test]
fn gpu_prepared_width4_refuses_equal_extent_width2_before_submission() {
    use cubek_std::Hardware;

    const SENTINEL: f32 = -777.0;
    let client = test_cuda_client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // Dynamic 2-segment sum(dim=(0, 2)): scalars [s0 = C, s1 = N, s2 = HW].
    let dyn_idx = json!({
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "scalar", "slot": 2}, {"op": "linear"}]},
            {"op": "mul", "args": [
                {"op": "mul", "args": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 2}]},
                {"op": "floor_div", "args": [{"op": "reduction"}, {"op": "scalar", "slot": 2}]}
            ]},
            {"op": "mod", "args": [{"op": "reduction"}, {"op": "scalar", "slot": 2}]}
        ]
    });
    let dyn_desc = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "scalar", "slot": 0},
        "outer": {"op": "scalar", "slot": 0},
        "reduction_extent": {"op": "mul", "args": [{"op": "scalar", "slot": 1}, {"op": "scalar", "slot": 2}]},
        "buffers": [
            {
                "dtype": "float32", "access": "read",
                "size": [{"op": "scalar", "slot": 1}, {"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 2}],
                "stride": [
                    {"op": "mul", "args": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 2}]},
                    {"op": "scalar", "slot": 2},
                    {"op": "constant", "value": 1}
                ],
                "offset": {"op": "constant", "value": 0}
            },
            {
                "dtype": "float32", "access": "write",
                "size": [{"op": "scalar", "slot": 0}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            },
        ],
        "scalars": [
            {"id": 0, "dtype": "int64", "positive": true},
            {"id": 1, "dtype": "int64", "positive": true},
            {"id": 2, "dtype": "int64", "positive": true},
        ],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": dyn_idx},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
            {"op": "store", "buffer": 1, "args": ["s"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"}
        ]
    });
    // Initial geometry: C=8, N=3, HW=4 (total reduction extent = 12, lane_count = 4).
    let lay_3_4 = json!({
        "outer": {"dims": [8], "strides": [4]},
        "reduction": {"dims": [3, 4], "strides": [32, 1]}
    });
    let body = ComposedBody::new(&dyn_desc, &lay_3_4).expect("dynamic [3,4] body");
    let problem = body.problem();
    assert_eq!(problem.vector_size(&hw), 4);
    let cand = candidates
        .iter()
        .find(|c| c.try_prepare_problem(&problem).is_ok())
        .expect("applicable composed candidate");

    let x_3_4: Vec<f32> = (0..(3 * 8 * 4)).map(|i| (i as f32) * 0.125 - 4.0).collect();
    let x_3_4_h = client.create_from_slice(f32::as_bytes(&x_3_4));
    let out_3_4_h = client.empty(8 * 4);
    let bufs_3_4 = vec![
        (
            x_3_4_h.clone(),
            ElemType::Float(FloatKind::F32),
            x_3_4.len(),
        ),
        (out_3_4_h.clone(), ElemType::Float(FloatKind::F32), 8),
    ];
    let prepared = prepare_with_aligns(
        &client,
        cand,
        &body,
        &bufs_3_4,
        &[16, 16],
        &[8, 3, 4],
        false, // dynamic (static_sizes == false)
    )
    .expect("prepare width-4 dynamic launcher");
    assert_eq!(prepared.launcher().prepared().lane_count(), 4);

    // 1. Launch at prepared width-4 geometry [8, 3, 4] succeeds and matches host reference.
    prepared
        .launch(&client, &bufs_3_4, &[16, 16], &[8, 3, 4])
        .expect("launch [8, 3, 4]");
    let got_3_4 = f32::from_bytes(&client.read_one(out_3_4_h).unwrap()).to_vec();
    for (c, &got_val) in got_3_4.iter().enumerate() {
        let mut ref_sum = 0.0f64;
        for n in 0..3 {
            for k in 0..4 {
                ref_sum += x_3_4[n * 32 + c * 4 + k] as f64;
            }
        }
        assert!(
            (got_val as f64 - ref_sum).abs() < 1e-5,
            "launch [8,3,4] row {c}: got {got_val} ref {ref_sum}"
        );
    }

    // 2. Launch the SAME width-4 prepared launcher at equal-total-extent [8, 2, 6]
    //    (total reduction extent still 12, rows still 8, but inner segment 6 only admits width 2!).
    //    Must fail BEFORE GPU submission, leaving sentinel output completely untouched!
    let x_2_6: Vec<f32> = (0..(2 * 8 * 6)).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let x_2_6_h = client.create_from_slice(f32::as_bytes(&x_2_6));
    let sentinel_init = vec![SENTINEL; 8];
    let out_2_6_h = client.create_from_slice(f32::as_bytes(&sentinel_init));
    let bufs_2_6 = vec![
        (x_2_6_h, ElemType::Float(FloatKind::F32), x_2_6.len()),
        (out_2_6_h.clone(), ElemType::Float(FloatKind::F32), 8),
    ];
    let err = prepared
        .launch(&client, &bufs_2_6, &[16, 16], &[8, 2, 6])
        .expect_err("width-4 prepared launcher MUST refuse equal-extent width-2 geometry");
    assert!(
        err.contains("incompatible with compiled")
            && err.contains("SegmentedVector { width: 2 }")
            && err.contains("SegmentedVector { width: 4 }"),
        "unexpected refusal message: {err}"
    );
    let after_refusal = f32::from_bytes(&client.read_one(out_2_6_h).unwrap()).to_vec();
    assert!(
        after_refusal
            .iter()
            .all(|v| v.to_bits() == SENTINEL.to_bits()),
        "refused launch modified output buffer before rejection: {after_refusal:?}"
    );

    // 3. Compatible dynamic outer-row change [12, 3, 4] (same extent 12, width 4) still succeeds!
    let x_12: Vec<f32> = (0..(3 * 12 * 4)).map(|i| (i as f32) * 0.1 - 3.0).collect();
    let x_12_h = client.create_from_slice(f32::as_bytes(&x_12));
    let out_12_h = client.empty(12 * 4);
    let bufs_12 = vec![
        (x_12_h, ElemType::Float(FloatKind::F32), x_12.len()),
        (out_12_h.clone(), ElemType::Float(FloatKind::F32), 12),
    ];
    prepared
        .launch(&client, &bufs_12, &[16, 16], &[12, 3, 4])
        .expect("compatible dynamic [12, 3, 4] launch");
    let got_12 = f32::from_bytes(&client.read_one(out_12_h).unwrap()).to_vec();
    for (c, &got_val) in got_12.iter().enumerate() {
        let mut ref_sum = 0.0f64;
        for n in 0..3 {
            for k in 0..4 {
                ref_sum += x_12[n * 48 + c * 4 + k] as f64;
            }
        }
        assert!(
            (got_val as f64 - ref_sum).abs() < 1e-5,
            "launch [12,3,4] row {c}: got {got_val} ref {ref_sum}"
        );
    }
}
