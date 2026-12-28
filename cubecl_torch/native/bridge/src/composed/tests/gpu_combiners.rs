//! GPU integration tests for composed Welford, float64, integer/bool, and arg-reduction combiners.

use super::{
    bf16_to_f32, buf_1d, buf_2d, f32_to_bf16, first_fixture_layout, idx_2d, layout_2d,
    load_captured_fixtures, test_cuda_client,
};
use crate::composed::launch::*;
use crate::composed::semantic::*;
use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::prelude::*;
use cubek_reduce::compose::{ComposeCandidate, ComposeRoutineProblem};
use serde_json::json;

#[test]
fn gpu_launches_welford_vertical_slice() {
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

    // 1. layernorm_fwd_welford_train_f32 (64x1280, dual-scope mean/rstd/y + special rows)
    {
        let fx = &fixtures["layernorm_fwd_welford_train_f32"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, cols) = (64usize, 1280usize);
        let mut x: Vec<f32> = (0..rows * cols)
            .map(|i| 100.0 + (((i * 19 + 7) % 31) as f32 - 15.0) * 0.25)
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|c| 0.5 + ((c * 11 + 3) % 17) as f32 * 0.1)
            .collect();
        let b: Vec<f32> = (0..cols)
            .map(|c| (((c * 7 + 5) % 13) as f32 - 6.0) * 0.1)
            .collect();
        // Special rows:
        // row 0: constant 0.375
        x[0..cols].fill(0.375);
        // row 1: huge constant 3e19
        x[cols..2 * cols].fill(3e19);
        // row 2..4: NaN at first, mid, last
        x[2 * cols] = f32::NAN;
        x[3 * cols + cols / 2] = f32::NAN;
        x[4 * cols + cols - 1] = f32::NAN;
        // row 5..6: +inf and -inf
        x[5 * cols + 17] = f32::INFINITY;
        x[6 * cols + 19] = f32::NEG_INFINITY;

        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let w_h = client.create_from_slice(f32::as_bytes(&w));
        let b_h = client.create_from_slice(f32::as_bytes(&b));
        for cand in cube_pair(&body.problem(), "layernorm_fwd_welford_train_f32") {
            let m_h = client.empty(rows * 4);
            let r_h = client.empty(rows * 4);
            let y_h = client.empty(rows * cols * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (w_h.clone(), ElemType::Float(FloatKind::F32), cols),
                (b_h.clone(), ElemType::Float(FloatKind::F32), cols),
                (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (r_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
            let rstd = f32::from_bytes(&client.read_one(r_h).unwrap()).to_vec();
            let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();

            // Constant row 0: exact mean, rstd == rsqrt(1e-5)
            assert_eq!(mean[0], 0.375, "{} const row mean", cand.name());
            let want_rstd0 = (1e-5f64).sqrt().recip() as f32;
            assert!((rstd[0] - want_rstd0).abs() / want_rstd0 < 1e-5);
            // Huge constant row 1: exact mean 3e19, exact m2 == 0 -> same rstd
            assert_eq!(mean[1], 3e19, "{} huge const row mean", cand.name());
            assert!((rstd[1] - want_rstd0).abs() / want_rstd0 < 1e-5);
            // NaN rows 2..4 -> both mean and rstd are NaN
            for r in 2..=4 {
                assert!(
                    mean[r].is_nan() && rstd[r].is_nan(),
                    "{} nan row {r}: mean={} rstd={}",
                    cand.name(),
                    mean[r],
                    rstd[r]
                );
            }
            // ±inf rows 5..6 -> never both finite
            for r in 5..=6 {
                assert!(
                    !(mean[r].is_finite() && rstd[r].is_finite()),
                    "{} inf row {r}: mean={} rstd={}",
                    cand.name(),
                    mean[r],
                    rstd[r]
                );
            }
            // Finite rows 7..rows: match fp64
            for r in 7..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let ref_m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let ref_v: f64 =
                    row.iter().map(|&v| (v as f64 - ref_m).powi(2)).sum::<f64>() / cols as f64;
                let ref_r = (ref_v + 1e-5).sqrt().recip();
                assert!(
                    (mean[r] as f64 - ref_m).abs() < 1e-4,
                    "{} row {r}",
                    cand.name()
                );
                assert!(
                    (rstd[r] as f64 - ref_r).abs() < 1e-4,
                    "{} row {r}",
                    cand.name()
                );
                for c in [0usize, 1, cols / 2, cols - 1] {
                    let ref_y = (row[c] as f64 - ref_m) * ref_r * w[c] as f64 + b[c] as f64;
                    assert!(
                        (y[r * cols + c] as f64 - ref_y).abs() < 1e-3,
                        "{} y[{r},{c}] got {} want {ref_y}",
                        cand.name(),
                        y[r * cols + c]
                    );
                }
            }
        }
    }

    // 2. var_mean_welford (300x4096, outer-only) & welford_plus_sum (300x4096, mixed sum + welford)
    {
        let (rows, cols) = (300usize, 4096usize);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| 50.0 + (((i * 23 + 11) % 37) as f32 - 18.0) * 0.25)
            .collect();
        let x_h = client.create_from_slice(f32::as_bytes(&x));

        let fx_vm = &fixtures["var_mean_welford"];
        let body_vm =
            ComposedBody::new(&fx_vm["descriptor"], &first_fixture_layout(fx_vm)).unwrap();
        for cand in cube_pair(&body_vm.problem(), "var_mean_welford") {
            let m_h = client.empty(rows * 4);
            let v_h = client.empty(rows * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (v_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, cand, &body_vm, &bufs, &[]).unwrap();
            let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
            let var = f32::from_bytes(&client.read_one(v_h).unwrap()).to_vec();
            for r in [0usize, 1, 149, 299] {
                let row = &x[r * cols..(r + 1) * cols];
                let ref_m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let ref_v: f64 =
                    row.iter().map(|&v| (v as f64 - ref_m).powi(2)).sum::<f64>() / cols as f64;
                assert!(
                    (mean[r] as f64 - ref_m).abs() < 1e-4,
                    "{} row {r}",
                    cand.name()
                );
                assert!(
                    (var[r] as f64 - ref_v).abs() < 1e-3,
                    "{} row {r}",
                    cand.name()
                );
            }
        }

        let fx_mix = &fixtures["welford_plus_sum"];
        let body_mix =
            ComposedBody::new(&fx_mix["descriptor"], &first_fixture_layout(fx_mix)).unwrap();
        for cand in cube_pair(&body_mix.problem(), "welford_plus_sum") {
            let s_h = client.empty(rows * 4);
            let y_h = client.empty(rows * cols * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (s_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body_mix, &bufs, &[]).unwrap();
            let sum = f32::from_bytes(&client.read_one(s_h).unwrap()).to_vec();
            let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
            for r in [0usize, 1, 149, 299] {
                let row = &x[r * cols..(r + 1) * cols];
                let ref_s: f64 = row.iter().map(|&v| v as f64).sum();
                let ref_m = ref_s / cols as f64;
                let ref_v: f64 =
                    row.iter().map(|&v| (v as f64 - ref_m).powi(2)).sum::<f64>() / cols as f64;
                assert!(
                    (sum[r] as f64 - ref_s).abs() / ref_s.abs().max(1.0) < 1e-5,
                    "{} sum[{r}] got {} want {ref_s}",
                    cand.name(),
                    sum[r]
                );
                let ref_y0 = (row[0] as f64 - ref_m) / (ref_v.sqrt() + 1e-5);
                assert!(
                    (y[r * cols] as f64 - ref_y0).abs() < 1e-3,
                    "{} y[{r},0] got {} want {ref_y0}",
                    cand.name(),
                    y[r * cols]
                );
            }
        }
    }

    // 3. Split welford_combine (var_mean_stage1, 8x37) with dirty zero-weight partials in both
    //    positions, singleton NaN partial (NaN, 0.0, 1.0), singleton +inf partial, constant row,
    //    and general finite partials!
    {
        let fx = &fixtures["var_mean_stage1"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let (rows, splits) = (8usize, 37usize);
        let mut pm = vec![0.0f32; rows * splits];
        let mut pq = vec![0.0f32; rows * splits];
        let mut pw = vec![0.0f32; rows * splits];

        // Row 0: normal split totaling 300000 with last split weight == 0 (dirty payload!)
        for s in 0..35 {
            pm[s] = 10.0 + (s as f32) * 0.5;
            pq[s] = 200.0 + (s as f32) * 3.0;
            pw[s] = 8571.0;
        }
        pm[35] = -5.0;
        pq[35] = 42.0;
        pw[35] = 300_000.0 - 35.0 * 8571.0;
        pm[36] = f32::NAN;
        pq[36] = f32::INFINITY;
        pw[36] = 0.0;

        // Row 1: dirty zero-weight lhs slots (0..10) + valid constant splits (10..37)
        for s in 0..10 {
            pm[splits + s] = 1e38;
            pq[splits + s] = f32::NAN;
            pw[splits + s] = 0.0;
        }
        for s in 10..37 {
            pm[splits + s] = 0.375;
            pq[splits + s] = 0.0;
            pw[splits + s] = 100.0;
        }

        // Row 2: singleton nonempty NaN partial (NaN, 0.0, 1.0) at split 5 + 36 empty splits
        //        -> MUST reconcile to NaN in BOTH mean and var!
        pm[2 * splits + 5] = f32::NAN;
        pq[2 * splits + 5] = 0.0;
        pw[2 * splits + 5] = 1.0;

        // Row 3: singleton +inf partial at split 0 + 36 dirty empty splits -> mean == +inf (NOT NaN!)
        pm[3 * splits] = f32::INFINITY;
        pq[3 * splits] = 0.0;
        pw[3 * splits] = 1.0;
        for s in 1..splits {
            pm[3 * splits + s] = f32::NAN;
            pq[3 * splits + s] = f32::NEG_INFINITY;
            pw[3 * splits + s] = 0.0;
        }

        // Rows 4..8: general finite splits
        for r in 4..rows {
            for s in 0..splits {
                pm[r * splits + s] = ((r * 7 + s * 3) % 19) as f32 - 9.0;
                pq[r * splits + s] = ((r + s) % 11) as f32 * 50.0;
                pw[r * splits + s] = if s == splits - 1 {
                    300_000.0 - 36.0 * 8109.0
                } else {
                    8109.0
                };
            }
        }

        let pm_h = client.create_from_slice(f32::as_bytes(&pm));
        let pq_h = client.create_from_slice(f32::as_bytes(&pq));
        let pw_h = client.create_from_slice(f32::as_bytes(&pw));
        for cand in cube_pair(&body.problem(), "var_mean_stage1") {
            let m_h = client.empty(rows * 4);
            let v_h = client.empty(rows * 4);
            let bufs = vec![
                (pm_h.clone(), ElemType::Float(FloatKind::F32), rows * splits),
                (pq_h.clone(), ElemType::Float(FloatKind::F32), rows * splits),
                (pw_h.clone(), ElemType::Float(FloatKind::F32), rows * splits),
                (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (v_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
            let var = f32::from_bytes(&client.read_one(v_h).unwrap()).to_vec();

            // Row 0: matches fp64 (ignoring dirty empty split 36)
            let w0: f64 = pw[0..36].iter().map(|&v| v as f64).sum();
            let m0: f64 = (0..36).map(|s| pw[s] as f64 * pm[s] as f64).sum::<f64>() / w0;
            let v0: f64 = ((0..36).map(|s| pq[s] as f64).sum::<f64>()
                + (0..36)
                    .map(|s| pw[s] as f64 * (pm[s] as f64 - m0).powi(2))
                    .sum::<f64>())
                / 300_000.0;
            assert!(
                (mean[0] as f64 - m0).abs() < 1e-4,
                "{} row 0 mean",
                cand.name()
            );
            assert!(
                (var[0] as f64 - v0).abs() < 1e-3,
                "{} row 0 var",
                cand.name()
            );

            // Row 1: exact constant 0.375, m2 == 0.0 -> var == 0.0
            assert_eq!(mean[1], 0.375, "{} row 1 const mean", cand.name());
            assert_eq!(var[1], 0.0, "{} row 1 const var", cand.name());

            // Row 2: singleton nonempty NaN partial -> BOTH mean and var are NaN!
            assert!(
                mean[2].is_nan() && var[2].is_nan(),
                "{} row 2 singleton NaN: mean={} var={}",
                cand.name(),
                mean[2],
                var[2]
            );

            // Row 3: singleton +inf + 36 dirty empty -> mean == +inf (NOT NaN!)
            assert!(
                mean[3].is_infinite() && mean[3].is_sign_positive() && var[3] == 0.0,
                "{} row 3 singleton +inf: mean={} var={}",
                cand.name(),
                mean[3],
                var[3]
            );

            // Rows 4..8: match fp64
            for r in 4..rows {
                let base = r * splits;
                let wr: f64 = pw[base..base + splits].iter().map(|&v| v as f64).sum();
                let mr: f64 = (0..splits)
                    .map(|s| pw[base + s] as f64 * pm[base + s] as f64)
                    .sum::<f64>()
                    / wr;
                let vr: f64 = ((0..splits).map(|s| pq[base + s] as f64).sum::<f64>()
                    + (0..splits)
                        .map(|s| pw[base + s] as f64 * (pm[base + s] as f64 - mr).powi(2))
                        .sum::<f64>())
                    / 300_000.0;
                assert!(
                    (mean[r] as f64 - mr).abs() < 1e-4,
                    "{} row {r}",
                    cand.name()
                );
                assert!((var[r] as f64 - vr).abs() < 1e-3, "{} row {r}", cand.name());
            }
        }
    }
}

#[test]
fn gpu_launches_welford_all_topologies_and_split_stages() {
    use cubek_std::Hardware;

    let fixtures = load_captured_fixtures();
    let client = test_cuda_client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // 1. layernorm_fwd_welford_train_bf16 (64x1280 bf16, dual-scope stores, select_by_rule).
    {
        let fx = &fixtures["layernorm_fwd_welford_train_bf16"];
        let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
        let prob = body.problem();
        let (rows, cols) = (64usize, 1280usize);
        let mut x_f32: Vec<f32> = (0..rows * cols)
            .map(|i| 12.0 + (((i * 17 + 5) % 29) as f32 - 14.0) * 0.25)
            .collect();
        x_f32[..cols].fill(0.5);
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let w_bf16: Vec<u16> = (0..cols)
            .map(|c| f32_to_bf16(0.5 + (c % 7) as f32 * 0.125))
            .collect();
        let b_bf16: Vec<u16> = (0..cols)
            .map(|c| f32_to_bf16(((c % 5) as f32 - 2.0) * 0.125))
            .collect();
        let x_h = client.create_from_slice(u16::as_bytes(&x_bf16));
        let w_h = client.create_from_slice(u16::as_bytes(&w_bf16));
        let b_h = client.create_from_slice(u16::as_bytes(&b_bf16));

        let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
        let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
        let stream = candidates
            .iter()
            .find(|c| {
                c.name().starts_with("cube-streaming") && c.try_prepare_problem(&prob).is_ok()
            })
            .unwrap();

        for cand in [sel, stream] {
            let m_h = client.empty(rows * 4);
            let r_h = client.empty(rows * 4);
            let y_h = client.empty(rows * cols * 2);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
                (w_h.clone(), ElemType::Float(FloatKind::BF16), cols),
                (b_h.clone(), ElemType::Float(FloatKind::BF16), cols),
                (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (r_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (y_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
            let rstd = f32::from_bytes(&client.read_one(r_h).unwrap()).to_vec();
            let y: Vec<f32> = u16::from_bytes(&client.read_one(y_h).unwrap())
                .iter()
                .map(|&b| bf16_to_f32(b))
                .collect();
            assert_eq!(mean[0], 0.5, "{} bf16 const mean", cand.name());
            let want_rstd0 = (1e-5f64).sqrt().recip();
            assert!((rstd[0] as f64 - want_rstd0).abs() / want_rstd0 < 1e-2);
            for r in [1usize, 17, rows - 1] {
                let row: Vec<f64> = x_bf16[r * cols..(r + 1) * cols]
                    .iter()
                    .map(|&b| bf16_to_f32(b) as f64)
                    .collect();
                let rm: f64 = row.iter().sum::<f64>() / cols as f64;
                let rv: f64 = row.iter().map(|&v| (v - rm).powi(2)).sum::<f64>() / cols as f64;
                let rr = (rv + 1e-5).sqrt().recip();
                assert!(
                    (mean[r] as f64 - rm).abs() < 0.1,
                    "{} bf16 row {r}",
                    cand.name()
                );
                assert!(
                    (rstd[r] as f64 - rr).abs() < 0.05,
                    "{} bf16 row {r}",
                    cand.name()
                );
                let ry0 = (row[0] - rm) * rr * (bf16_to_f32(w_bf16[0]) as f64)
                    + (bf16_to_f32(b_bf16[0]) as f64);
                assert!(
                    (y[r * cols] as f64 - ry0).abs() < 0.1,
                    "{} bf16 y[{r},0]",
                    cand.name()
                );
            }
        }
    }

    // 2. End-to-end 2-stage unmasked GroupNorm: group_norm_stage0 (160x8192) -> group_norm_stage1 (32x5).
    {
        let fx0 = &fixtures["group_norm_stage0"];
        let body0 = ComposedBody::new(&fx0["descriptor"], &first_fixture_layout(fx0)).unwrap();
        let prob0 = body0.problem();
        let (rows0, cols0) = (160usize, 8192usize);
        let x: Vec<f32> = (0..rows0 * cols0)
            .map(|i| 5.0 + (((i * 29 + 13) % 41) as f32 - 20.0) * 0.125)
            .collect();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let pm_h = client.empty(rows0 * 4);
        let pq_h = client.empty(rows0 * 4);
        let pw_h = client.empty(rows0 * 4);
        let sel0_name = ComposeCandidate::select_by_rule(&hw, &prob0).unwrap();
        let sel0 = candidates.iter().find(|c| c.name() == sel0_name).unwrap();
        let bufs0 = vec![
            (x_h.clone(), ElemType::Float(FloatKind::F32), rows0 * cols0),
            (pm_h.clone(), ElemType::Float(FloatKind::F32), rows0),
            (pq_h.clone(), ElemType::Float(FloatKind::F32), rows0),
            (pw_h.clone(), ElemType::Float(FloatKind::F32), rows0),
        ];
        launch(&client, sel0, &body0, &bufs0, &[]).unwrap();

        // Stage 1: 32x5 welford_combine -> outputs (mean, m2) across select_by_rule AND every applicable topology!
        let fx1 = &fixtures["group_norm_stage1"];
        let body1 = ComposedBody::new(&fx1["descriptor"], &first_fixture_layout(fx1)).unwrap();
        let prob1 = body1.problem();
        let (groups, splits) = (32usize, 5usize);
        let sel1_name = ComposeCandidate::select_by_rule(&hw, &prob1).unwrap();
        let mut ran_prefixes: Vec<String> = Vec::new();
        for cand in &candidates {
            if cand.try_prepare_problem(&prob1).is_err() {
                continue;
            }
            let mean_h = client.empty(groups * 4);
            let m2_h = client.empty(groups * 4);
            let bufs1 = vec![
                (pm_h.clone(), ElemType::Float(FloatKind::F32), rows0),
                (pq_h.clone(), ElemType::Float(FloatKind::F32), rows0),
                (pw_h.clone(), ElemType::Float(FloatKind::F32), rows0),
                (mean_h.clone(), ElemType::Float(FloatKind::F32), groups),
                (m2_h.clone(), ElemType::Float(FloatKind::F32), groups),
            ];
            launch(&client, cand, &body1, &bufs1, &[]).unwrap();
            let mean = f32::from_bytes(&client.read_one(mean_h).unwrap()).to_vec();
            let m2 = f32::from_bytes(&client.read_one(m2_h).unwrap()).to_vec();
            let group_len = splits * cols0;
            for g in [0usize, 1, 15, groups - 1] {
                let slice = &x[g * group_len..(g + 1) * group_len];
                let ref_m: f64 = slice.iter().map(|&v| v as f64).sum::<f64>() / group_len as f64;
                let ref_q: f64 = slice.iter().map(|&v| (v as f64 - ref_m).powi(2)).sum();
                assert!(
                    (mean[g] as f64 - ref_m).abs() < 1e-4,
                    "{} group_norm[{g}] mean got {} want {ref_m}",
                    cand.name(),
                    mean[g]
                );
                assert!(
                    (m2[g] as f64 - ref_q).abs() / ref_q.max(1.0) < 1e-4,
                    "{} group_norm[{g}] m2 got {} want {ref_q}",
                    cand.name(),
                    m2[g]
                );
            }
            ran_prefixes.push(cand.name().to_string());
        }
        assert!(
            ran_prefixes.iter().any(|n| n == &sel1_name),
            "select_by_rule {sel1_name} did not run"
        );
        for prefix in [
            "unit-held",
            "unit-streaming",
            "cube-groups-held",
            "cube-groups-streaming",
            "plane-held",
            "plane-streaming",
            "cube-held",
            "cube-streaming",
        ] {
            assert!(
                ran_prefixes.iter().any(|n| n.starts_with(prefix)),
                "group_norm_stage1 (32x5) missing {prefix}; ran: {ran_prefixes:?}"
            );
        }
    }

    // 3. Short rows (D = 1, 5, 31, 33) via select_by_rule confirming Unit/CubeGroups/Plane
    //    topologies replay Welford descriptors cleanly through the bridge.
    for cols in [1usize, 5, 31, 33] {
        let rows = 32usize;
        let desc = json!({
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
                {"id": "w", "op": "reduction", "reduction_type": "welford_reduce", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "m", "op": "reduction_component", "args": ["w"], "index": 0, "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "q", "op": "reduction_component", "args": ["w"], "index": 1, "dtype": "float32", "semantic_dtype": "float32"},
                {"op": "store", "buffer": 1, "args": ["m"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "buffer": 2, "args": ["q"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
        let prob = body.problem();
        let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
        let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
        let mut x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();
        x[0] = f32::NAN;
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let m_h = client.empty(rows * 4);
        let q_h = client.empty(rows * 4);
        let bufs = vec![
            (x_h, ElemType::Float(FloatKind::F32), rows * cols),
            (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
            (q_h.clone(), ElemType::Float(FloatKind::F32), rows),
        ];
        launch(&client, sel, &body, &bufs, &[]).unwrap();
        let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
        let m2 = f32::from_bytes(&client.read_one(q_h).unwrap()).to_vec();
        assert!(
            mean[0].is_nan() && m2[0].is_nan(),
            "{sel_name} D={cols} NaN row: mean={} m2={}",
            mean[0],
            m2[0]
        );
        for r in 1..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let rm: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
            let rq: f64 = row.iter().map(|&v| (v as f64 - rm).powi(2)).sum();
            assert!(
                (mean[r] as f64 - rm).abs() < 1e-4,
                "{sel_name} D={cols} row {r}"
            );
            assert!(
                (m2[r] as f64 - rq).abs() < 1e-3,
                "{sel_name} D={cols} row {r}"
            );
        }
    }
}

#[test]
fn composed_float64_uniform_admitted_and_mixed_f32_f64_refused() {
    let rows = 8usize;
    let cols = 64usize;
    for rtype in ["sum", "max", "min"] {
        let desc = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float64", "read"),
                buf_1d(rows, "float64", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float64", "semantic_dtype": "float64", "index": idx_2d(cols)},
                {"id": "r", "op": "reduction", "reduction_type": rtype, "args": ["x"], "dtype": "float64", "semantic_dtype": "float64", "source_dtype": "float64", "accumulator_dtype": "float64"},
                {"op": "store", "buffer": 1, "args": ["r"], "dtype": "float64", "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
        assert_eq!(body.accumulator_elem, ElemType::Float(FloatKind::F64));
        assert_eq!(body.storage_elem, ElemType::Float(FloatKind::F64));
    }

    // Uniform float64 Welford builds cleanly with F64 accumulator.
    let welf = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": cols},
        "buffers": [
            buf_2d(rows, cols, "float64", "read"),
            buf_1d(rows, "float64", "write"),
            buf_1d(rows, "float64", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float64", "semantic_dtype": "float64", "index": idx_2d(cols)},
            {"id": "w", "op": "reduction", "reduction_type": "welford_reduce", "args": ["x"], "dtype": "float64", "semantic_dtype": "float64", "source_dtype": "float64", "accumulator_dtype": "float64"},
            {"id": "m", "op": "reduction_component", "args": ["w"], "index": 0, "dtype": "float64", "semantic_dtype": "float64"},
            {"id": "q", "op": "reduction_component", "args": ["w"], "index": 1, "dtype": "float64", "semantic_dtype": "float64"},
            {"op": "store", "buffer": 1, "args": ["m"], "dtype": "float64", "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"},
            {"op": "store", "buffer": 2, "args": ["q"], "dtype": "float64", "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"}
        ]
    });
    let wbody = ComposedBody::new(&welf, &layout_2d(rows, cols)).unwrap();
    assert_eq!(wbody.accumulator_elem, ElemType::Float(FloatKind::F64));

    // Mixed float32 + float64 accumulators in one composed kernel must be refused cleanly.
    let mixed = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": rows},
        "outer": {"op": "constant", "value": rows},
        "reduction_extent": {"op": "constant", "value": cols},
        "buffers": [
            buf_2d(rows, cols, "float32", "read"),
            buf_2d(rows, cols, "float64", "read"),
            buf_1d(rows, "float32", "write"),
            buf_1d(rows, "float64", "write"),
        ],
        "scalars": [],
        "ops": [
            {"id": "a", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
            {"id": "b", "op": "load", "args": [], "buffer": 1, "dtype": "float64", "semantic_dtype": "float64", "index": idx_2d(cols)},
            {"id": "ra", "op": "reduction", "reduction_type": "sum", "args": ["a"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
            {"id": "rb", "op": "reduction", "reduction_type": "sum", "args": ["b"], "dtype": "float64", "semantic_dtype": "float64", "source_dtype": "float64", "accumulator_dtype": "float64"},
            {"op": "store", "buffer": 2, "args": ["ra"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
            {"op": "store", "buffer": 3, "args": ["rb"], "dtype": "float64", "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"}
        ]
    });
    let err = ComposedBody::new(&mixed, &layout_2d(rows, cols))
        .unwrap_err()
        .to_string();
    assert!(err.contains("uniform accumulator dtype"), "{err}");
}

#[test]
fn composed_integer_bool_prod_any_xor_gpu_and_mixed_refusals() {
    let client = test_cuda_client();
    let hw = cubek_std::Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    let make_simple = |rows: usize, cols: usize, rtype: &str, ty: &str| {
        json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, ty, "read"),
                buf_1d(rows, ty, "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": ty, "semantic_dtype": ty, "index": idx_2d(cols)},
                {"id": "r", "op": "reduction", "reduction_type": rtype, "args": ["x"], "dtype": ty, "semantic_dtype": ty, "source_dtype": ty, "accumulator_dtype": ty},
                {"op": "store", "buffer": 1, "args": ["r"], "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        })
    };

    // 1. Signed overflowing int8 sum & prod on ragged extent (D = 37) and aligned (D = 128).
    for cols in [37usize, 128] {
        let rows = 6usize;
        let x: Vec<i8> = (0..rows * cols)
            .map(|i| match i % 5 {
                0 => 100i8,
                1 => -110i8,
                2 => 73i8,
                3 => -3i8,
                _ => 5i8,
            })
            .collect();
        for rtype in ["sum", "prod", "max", "min", "xor_sum"] {
            let desc = make_simple(rows, cols, rtype, "int8");
            let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
            let prob = body.problem();
            let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
            let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
            let x_h = client.create_from_slice(i8::as_bytes(&x));
            let y_h = client.empty(rows);
            let bufs = vec![
                (x_h, ElemType::Int(IntKind::I8), rows * cols),
                (y_h.clone(), ElemType::Int(IntKind::I8), rows),
            ];
            launch(&client, sel, &body, &bufs, &[]).unwrap();
            let got = i8::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let expected = match rtype {
                    "sum" => row.iter().copied().fold(0i8, i8::wrapping_add),
                    "prod" => row.iter().copied().fold(1i8, i8::wrapping_mul),
                    "max" => row.iter().copied().max().unwrap(),
                    "min" => row.iter().copied().min().unwrap(),
                    "xor_sum" => row.iter().copied().fold(0i8, |a, b| a ^ b),
                    _ => unreachable!(),
                };
                assert_eq!(got[r], expected, "i8 {rtype} D={cols} row {r} ({sel_name})");
            }
        }
    }

    // 2. Signed overflowing int64 sum & prod on ragged extent (D = 67).
    {
        let (rows, cols) = (4usize, 67usize);
        let x: Vec<i64> = (0..rows * cols)
            .map(|i| {
                if i % 3 == 0 {
                    i64::MAX - (i as i64 % 7)
                } else if i % 3 == 1 {
                    i64::MIN + (i as i64 % 5)
                } else {
                    (i as i64 * 17) | 1
                }
            })
            .collect();
        for rtype in ["sum", "prod", "max", "min", "xor_sum"] {
            let desc = make_simple(rows, cols, rtype, "int64");
            let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
            let prob = body.problem();
            let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
            let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
            let x_h = client.create_from_slice(i64::as_bytes(&x));
            let y_h = client.empty(rows * 8);
            let bufs = vec![
                (x_h, ElemType::Int(IntKind::I64), rows * cols),
                (y_h.clone(), ElemType::Int(IntKind::I64), rows),
            ];
            launch(&client, sel, &body, &bufs, &[]).unwrap();
            let got = i64::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let expected = match rtype {
                    "sum" => row.iter().copied().fold(0i64, i64::wrapping_add),
                    "prod" => row.iter().copied().fold(1i64, i64::wrapping_mul),
                    "max" => row.iter().copied().max().unwrap(),
                    "min" => row.iter().copied().min().unwrap(),
                    "xor_sum" => row.iter().copied().fold(0i64, |a, b| a ^ b),
                    _ => unreachable!(),
                };
                assert_eq!(got[r], expected, "i64 {rtype} row {r} ({sel_name})");
            }
        }
    }

    // 3. Ragged bool any / prod (All padding with 1!) / min / max / xor_sum + fused HeldRow bool slot.
    {
        let (rows, cols) = (6usize, 37usize);
        let mut x = vec![0u8; rows * cols];
        // row 0: all false
        // row 1: all true (tests ragged All padding == 1!)
        for c in 0..cols {
            x[cols + c] = 1;
        }
        // row 2: single true at last element
        x[2 * cols + cols - 1] = 1;
        // row 3: all true except one false in middle
        for c in 0..cols {
            x[3 * cols + c] = 1;
        }
        x[3 * cols + 19] = 0;
        // row 4: even number of trues (2) -> xor_sum == false
        x[4 * cols + 1] = 1;
        x[4 * cols + 33] = 1;
        // row 5: odd number of trues (3) -> xor_sum == true
        x[5 * cols] = 1;
        x[5 * cols + 11] = 1;
        x[5 * cols + 36] = 1;

        for rtype in ["any", "prod", "max", "min", "xor_sum"] {
            let desc = make_simple(rows, cols, rtype, "bool");
            let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
            assert_eq!(body.accumulator_elem, ElemType::UInt(UIntKind::U32));
            let prob = body.problem();
            let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
            let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
            let x_h = client.create_from_slice(&x);
            let y_h = client.empty(rows);
            let bufs = vec![
                (x_h, ElemType::Bool, rows * cols),
                (y_h.clone(), ElemType::Bool, rows),
            ];
            launch(&client, sel, &body, &bufs, &[]).unwrap();
            let got = client.read_one(y_h).unwrap();
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let expected: u8 = match rtype {
                    "any" | "max" => u8::from(row.iter().any(|&v| v != 0)),
                    "prod" | "min" => u8::from(row.iter().all(|&v| v != 0)),
                    "xor_sum" => row.iter().fold(0u8, |a, &b| a ^ b),
                    _ => unreachable!(),
                };
                assert_eq!(got[r], expected, "bool {rtype} row {r} ({sel_name})");
            }
        }

        // Fused bool reduction + elementwise output retaining a bool slot in HeldRow.
        let fused_bool = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "bool", "read"),
                buf_2d(rows, cols, "bool", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "bool", "semantic_dtype": "bool", "index": idx_2d(cols)},
                {"id": "a", "op": "reduction", "reduction_type": "any", "args": ["x"], "dtype": "bool", "semantic_dtype": "bool", "source_dtype": "bool", "accumulator_dtype": "bool"},
                {"id": "y", "op": "bitwise_xor", "args": ["x", "a"], "dtype": "bool", "semantic_dtype": "bool"},
                {"op": "store", "buffer": 1, "args": ["y"], "dtype": "bool", "semantic_dtype": "bool", "index": idx_2d(cols), "iteration_scope": "reduction"}
            ]
        });
        let body = ComposedBody::new(&fused_bool, &layout_2d(rows, cols)).unwrap();
        let held_cand = candidates
            .iter()
            .find(|c| c.name().starts_with("plane-held"))
            .unwrap();
        let x_h = client.create_from_slice(&x);
        let y_h = client.empty(rows * cols);
        let bufs = vec![
            (x_h, ElemType::Bool, rows * cols),
            (y_h.clone(), ElemType::Bool, rows * cols),
        ];
        launch(&client, held_cand, &body, &bufs, &[]).unwrap();
        let got = client.read_one(y_h).unwrap();
        for r in 0..rows {
            let row_any = u8::from(x[r * cols..(r + 1) * cols].iter().any(|&v| v != 0));
            for c in 0..cols {
                assert_eq!(got[r * cols + c], x[r * cols + c] ^ row_any);
            }
        }
    }

    // 4. Floating prod (f32 and f64).
    {
        let (rows, cols) = (4usize, 17usize);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| 1.0 + ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        let desc = make_simple(rows, cols, "prod", "float32");
        let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
        let prob = body.problem();
        let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
        let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let y_h = client.empty(rows * 4);
        let bufs = vec![
            (x_h, ElemType::Float(FloatKind::F32), rows * cols),
            (y_h.clone(), ElemType::Float(FloatKind::F32), rows),
        ];
        launch(&client, sel, &body, &bufs, &[]).unwrap();
        let got = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
        for r in 0..rows {
            let ref_prod: f64 = x[r * cols..(r + 1) * cols]
                .iter()
                .map(|&v| v as f64)
                .product();
            assert!(((got[r] as f64) - ref_prod).abs() / ref_prod.abs().max(1e-12) < 1e-5);
        }
    }

    // 5. Mixed-accumulator refusals (`int64 + float32`, `bool + int32`).
    for (ty_a, r_a, ty_b, r_b) in [
        ("int64", "sum", "float32", "sum"),
        ("bool", "any", "int32", "sum"),
        ("int8", "sum", "int64", "sum"),
    ] {
        let mixed = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": 8},
            "outer": {"op": "constant", "value": 8},
            "reduction_extent": {"op": "constant", "value": 32},
            "buffers": [
                buf_2d(8, 32, ty_a, "read"),
                buf_2d(8, 32, ty_b, "read"),
                buf_1d(8, ty_a, "write"),
                buf_1d(8, ty_b, "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "a", "op": "load", "args": [], "buffer": 0, "dtype": ty_a, "semantic_dtype": ty_a, "index": idx_2d(32)},
                {"id": "b", "op": "load", "args": [], "buffer": 1, "dtype": ty_b, "semantic_dtype": ty_b, "index": idx_2d(32)},
                {"id": "ra", "op": "reduction", "reduction_type": r_a, "args": ["a"], "dtype": ty_a, "semantic_dtype": ty_a, "source_dtype": ty_a, "accumulator_dtype": ty_a},
                {"id": "rb", "op": "reduction", "reduction_type": r_b, "args": ["b"], "dtype": ty_b, "semantic_dtype": ty_b, "source_dtype": ty_b, "accumulator_dtype": ty_b},
                {"op": "store", "buffer": 2, "args": ["ra"], "dtype": ty_a, "semantic_dtype": ty_a, "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "buffer": 3, "args": ["rb"], "dtype": ty_b, "semantic_dtype": ty_b, "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let err = ComposedBody::new(&mixed, &layout_2d(8, 32))
            .unwrap_err()
            .to_string();
        assert!(err.contains("uniform accumulator dtype"), "{err}");
    }
}

#[test]
fn composed_arg_reductions_gpu_ragged_signed_zero_nan_and_mixed_barrier() {
    let client = test_cuda_client();
    let hw = cubek_std::Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // 1. Float32 argmax_with_value & argmin_with_value on ragged extent (D = 37):
    //    - row 0: all-negative values (tests ragged padding never wins!)
    //    - row 1: all-positive values (tests argmin ragged padding never wins!)
    //    - row 2: [-0.0, +0.0, -5.0, ...] -> argmax must pick (-0.0, 0) with exact sign bit!
    //    - row 3: [+0.0, -0.0, -5.0, ...] -> argmax must pick (+0.0, 0) with exact sign bit!
    //    - row 4: multiple NaNs at indices 5 and 29 -> both argmax & argmin pick index 5!
    //    - row 5: ties at indices 7 and 36 -> lowest index 7 wins!
    let (rows, cols) = (6usize, 37usize);
    let mut x = vec![0.0f32; rows * cols];
    for c in 0..cols {
        x[c] = -100.0 - (c as f32); // max at 0 (-100.0), min at 36 (-136.0)
        x[cols + c] = 100.0 + (c as f32); // max at 36 (136.0), min at 0 (100.0)
        x[2 * cols + c] = -5.0;
        x[3 * cols + c] = -5.0;
        x[4 * cols + c] = (c as f32) - 10.0;
        x[5 * cols + c] = 1.0;
    }
    x[2 * cols] = -0.0f32;
    x[2 * cols + 1] = 0.0f32;
    x[3 * cols] = 0.0f32;
    x[3 * cols + 1] = -0.0f32;
    x[4 * cols + 5] = f32::NAN;
    x[4 * cols + 29] = f32::NAN;
    x[5 * cols + 7] = 42.0;
    x[5 * cols + 36] = 42.0;
    x[5 * cols + 11] = -42.0;
    x[5 * cols + 35] = -42.0;

    for (rtype, expected_idx, expected_bits) in [
        (
            "argmax_with_value",
            [0i64, 36, 0, 0, 5, 7],
            [
                (-100.0f32).to_bits(),
                (136.0f32).to_bits(),
                (-0.0f32).to_bits(),
                (0.0f32).to_bits(),
                0, // NaN
                (42.0f32).to_bits(),
            ],
        ),
        (
            "argmin_with_value",
            [36i64, 0, 2, 2, 5, 11],
            [
                (-136.0f32).to_bits(),
                (100.0f32).to_bits(),
                (-5.0f32).to_bits(),
                (-5.0f32).to_bits(),
                0, // NaN
                (-42.0f32).to_bits(),
            ],
        ),
    ] {
        let desc = json!({
            "schema": 3, "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_1d(rows, "float32", "write"),
                buf_1d(rows, "int64", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "r", "op": "reduction", "reduction_type": rtype, "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "v", "op": "reduction_component", "args": ["r"], "index": 0, "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "idx", "op": "reduction_component", "args": ["r"], "index": 1, "dtype": "int64", "semantic_dtype": "int64"},
                {"op": "store", "buffer": 1, "args": ["v"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "buffer": 2, "args": ["idx"], "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
        let prob = body.problem();
        let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
        let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let v_h = client.empty(rows * 4);
        let i_h = client.empty(rows * 8);
        let bufs = vec![
            (x_h, ElemType::Float(FloatKind::F32), rows * cols),
            (v_h.clone(), ElemType::Float(FloatKind::F32), rows),
            (i_h.clone(), ElemType::Int(IntKind::I64), rows),
        ];
        launch(&client, sel, &body, &bufs, &[]).unwrap();
        let got_v = f32::from_bytes(&client.read_one(v_h).unwrap()).to_vec();
        let got_i = i64::from_bytes(&client.read_one(i_h).unwrap()).to_vec();
        for r in 0..rows {
            assert_eq!(
                got_i[r], expected_idx[r],
                "{rtype} row {r} idx ({sel_name})"
            );
            if r == 4 {
                assert!(got_v[r].is_nan(), "{rtype} row 4 must be NaN");
            } else {
                assert_eq!(
                    got_v[r].to_bits(),
                    expected_bits[r],
                    "{rtype} row {r} bits ({sel_name})"
                );
            }
        }
    }

    // 2. Type-bound i8 argmax (all i8::MIN!) & argmin (all i8::MAX!) on ragged D = 37.
    {
        let mut xi8 = vec![i8::MIN; 2 * cols];
        for c in 0..cols {
            xi8[cols + c] = i8::MAX;
        }
        for (rtype, expected_idx) in [("argmax", [0i64, 0]), ("argmin", [0i64, 0])] {
            let desc = json!({
                "schema": 3, "index_dtype": "int64",
                "numel": {"op": "constant", "value": 2},
                "outer": {"op": "constant", "value": 2},
                "reduction_extent": {"op": "constant", "value": cols},
                "buffers": [
                    buf_2d(2, cols, "int8", "read"),
                    buf_1d(2, "int64", "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "int8", "semantic_dtype": "int8", "index": idx_2d(cols)},
                    {"id": "r", "op": "reduction", "reduction_type": rtype, "args": ["x"], "dtype": "int64", "semantic_dtype": "int64", "source_dtype": "int8", "accumulator_dtype": "int8"},
                    {"op": "store", "buffer": 1, "args": ["r"], "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}, "iteration_scope": "outer"}
                ]
            });
            let body = ComposedBody::new(&desc, &layout_2d(2, cols)).unwrap();
            let prob = body.problem();
            let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
            let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
            let x_h = client.create_from_slice(i8::as_bytes(&xi8));
            let i_h = client.empty(2 * 8);
            let bufs = vec![
                (x_h, ElemType::Int(IntKind::I8), 2 * cols),
                (i_h.clone(), ElemType::Int(IntKind::I64), 2),
            ];
            launch(&client, sel, &body, &bufs, &[]).unwrap();
            let got_i = i64::from_bytes(&client.read_one(i_h).unwrap()).to_vec();
            assert_eq!(got_i, expected_idx, "i8 {rtype} ({sel_name})");
        }
    }

    // 3. Mixed uniform-value barrier: sum(f32) + argmax(f32) in one composed kernel.
    {
        let desc = json!({
            "schema": 3, "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_1d(rows, "float32", "write"),
                buf_1d(rows, "int64", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "a", "op": "reduction", "reduction_type": "argmax", "args": ["x"], "dtype": "int64", "semantic_dtype": "int64", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"op": "store", "buffer": 1, "args": ["s"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "buffer": 2, "args": ["a"], "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
        let prob = body.problem();
        let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
        let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let s_h = client.empty(rows * 4);
        let a_h = client.empty(rows * 8);
        let bufs = vec![
            (x_h, ElemType::Float(FloatKind::F32), rows * cols),
            (s_h.clone(), ElemType::Float(FloatKind::F32), rows),
            (a_h.clone(), ElemType::Int(IntKind::I64), rows),
        ];
        launch(&client, sel, &body, &bufs, &[]).unwrap();
        let got_s = f32::from_bytes(&client.read_one(s_h).unwrap()).to_vec();
        let got_a = i64::from_bytes(&client.read_one(a_h).unwrap()).to_vec();
        assert_eq!(got_a, [0, 36, 0, 0, 5, 7], "mixed sum+argmax ({sel_name})");
        assert!((got_s[0] - x[..cols].iter().sum::<f32>()).abs() < 1e-2);
        assert!(got_s[4].is_nan());
    }
}

#[test]
fn gpu_launches_fmax_and_online_softmax_truth_table() {
    use cubek_std::Hardware;

    let client = test_cuda_client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // 1. Composed `fmax` on ragged D = 37 covering all-NaN, single-NaN + finite,
    //    all -inf, all -0.0 (bit-exact!), mixed -0.0/+0.0, and finite.
    {
        let (rows, cols) = (6usize, 37usize);
        let mut x = vec![0.0f32; rows * cols];
        // row 0: all NaN -> NaN (never -inf!)
        x[..cols].fill(f32::NAN);
        // row 1: single NaN + finite 2.5 -> 2.5
        x[cols..2 * cols].fill(2.5);
        x[cols + 7] = f32::NAN;
        // row 2: all -inf -> -inf
        x[2 * cols..3 * cols].fill(f32::NEG_INFINITY);
        // row 3: all -0.0 -> -0.0 bit-exact
        x[3 * cols..4 * cols].fill(-0.0);
        // row 4: -0.0 and +0.0 -> +0.0 bit-exact
        x[4 * cols..5 * cols].fill(-0.0);
        x[4 * cols + 19] = 0.0;
        // row 5: finite ramp
        for c in 0..cols {
            x[5 * cols + c] = (c as f32) - 12.5;
        }

        let desc = json!({
            "schema": 3, "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_1d(rows, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "m", "op": "reduction", "reduction_type": "fmax", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"op": "store", "buffer": 1, "args": ["m"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
        let prob = body.problem();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for prefix in ["plane-held", "cube-streaming"] {
            let cand = candidates
                .iter()
                .find(|c| c.name().starts_with(prefix) && c.try_prepare_problem(&prob).is_ok())
                .unwrap_or_else(|| panic!("missing {prefix} for fmax"));
            let out_h = client.empty(rows * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (out_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let got = f32::from_bytes(&client.read_one(out_h).unwrap()).to_vec();
            assert!(
                got[0].is_nan(),
                "{} all-NaN fmax got {}",
                cand.name(),
                got[0]
            );
            assert_eq!(got[1], 2.5, "{} one-NaN fmax", cand.name());
            assert_eq!(got[2], f32::NEG_INFINITY, "{} all -inf fmax", cand.name());
            assert_eq!(
                got[3].to_bits(),
                (-0.0f32).to_bits(),
                "{} all -0.0 fmax",
                cand.name()
            );
            assert_eq!(
                got[4].to_bits(),
                (0.0f32).to_bits(),
                "{} mixed +-0.0 fmax",
                cand.name()
            );
            assert_eq!(
                got[5],
                (cols as f32) - 1.0 - 12.5,
                "{} finite fmax",
                cand.name()
            );
        }
    }

    // 2. 1-operand `online_softmax_reduce` (streaming & held) across the full raw `(max, sum)` truth table
    //    on singleton D = 1, ragged D = 137 (f32), and D = 37 (f64), including softmax epilogue `exp(x - m) / s`.
    for (cols, is_f64) in [(1usize, false), (137usize, false), (37usize, true)] {
        let rows = 9usize;
        let ty = if is_f64 { "float64" } else { "float32" };
        let desc = json!({
            "schema": 3, "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, ty, "read"),
                buf_1d(rows, ty, "write"),
                buf_1d(rows, ty, "write"),
                buf_2d(rows, cols, ty, "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": ty, "semantic_dtype": ty, "index": idx_2d(cols)},
                {"id": "os", "op": "reduction", "reduction_type": "online_softmax_reduce", "args": ["x"], "dtype": ty, "semantic_dtype": ty, "source_dtype": ty, "accumulator_dtype": ty},
                {"id": "om", "op": "reduction_component", "args": ["os"], "index": 0, "dtype": ty, "semantic_dtype": ty},
                {"id": "osum", "op": "reduction_component", "args": ["os"], "index": 1, "dtype": ty, "semantic_dtype": ty},
                {"op": "store", "buffer": 1, "args": ["om"], "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "buffer": 2, "args": ["osum"], "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"id": "d", "op": "sub", "args": ["x", "om"], "dtype": ty, "semantic_dtype": ty},
                {"id": "e", "op": "exp", "args": ["d"], "dtype": ty, "semantic_dtype": ty},
                {"id": "p", "op": "truediv", "args": ["e", "osum"], "dtype": ty, "semantic_dtype": ty},
                {"op": "store", "buffer": 3, "args": ["p"], "dtype": ty, "semantic_dtype": ty, "index": idx_2d(cols), "iteration_scope": "reduction"}
            ]
        });
        let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
        let prob = body.problem();

        let make_row = |r: usize, c: usize| -> f64 {
            match r {
                0 => 1.5,      // constant finite -> (1.5, cols)
                1 => f64::NAN, // all NaN -> (NaN, NaN)
                2 => {
                    if c == (11 % cols) {
                        f64::NAN
                    } else {
                        1.0
                    }
                } // one NaN -> (NaN, NaN)
                3 => {
                    if c == (5 % cols) {
                        f64::INFINITY
                    } else {
                        -1.0
                    }
                } // +inf -> (+inf, NaN)
                4 => f64::NEG_INFINITY, // all -inf -> (-inf, cols)
                5 => {
                    if c.is_multiple_of(3) {
                        2.0
                    } else {
                        f64::NEG_INFINITY
                    }
                } // causal -inf + finite
                6 => -0.0,     // all -0.0 -> (-0.0, cols)
                7 => {
                    if c == 0 {
                        0.0
                    } else {
                        -0.0
                    }
                } // mixed +-0.0 -> (+0.0, cols)
                8 => {
                    if c == 0 {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    }
                } // +inf and -inf -> (+inf, NaN)
                _ => unreachable!(),
            }
        };
        let causal_count = (0..cols).filter(|c| c.is_multiple_of(3)).count() as f64;

        let mut cands = Vec::new();
        for prefix in ["cube-held", "cube-streaming"] {
            if let Some(c) = candidates
                .iter()
                .find(|c| c.name().starts_with(prefix) && c.try_prepare_problem(&prob).is_ok())
            {
                cands.push(c);
            }
        }
        assert!(
            cands.len() == 2,
            "expected both cube-held and cube-streaming for online_softmax {ty} D={cols}"
        );

        if is_f64 {
            let x: Vec<f64> = (0..rows)
                .flat_map(|r| (0..cols).map(move |c| make_row(r, c)))
                .collect();
            let x_h = client.create_from_slice(f64::as_bytes(&x));
            for cand in &cands {
                let m_h = client.empty(rows * 8);
                let s_h = client.empty(rows * 8);
                let y_h = client.empty(rows * cols * 8);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F64), rows * cols),
                    (m_h.clone(), ElemType::Float(FloatKind::F64), rows),
                    (s_h.clone(), ElemType::Float(FloatKind::F64), rows),
                    (y_h.clone(), ElemType::Float(FloatKind::F64), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let m = f64::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
                let s = f64::from_bytes(&client.read_one(s_h).unwrap()).to_vec();
                let y = f64::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                assert_eq!(m[0], 1.5);
                assert!((s[0] - cols as f64).abs() < 1e-12);
                assert!((y[0] - 1.0 / cols as f64).abs() < 1e-12);
                assert!(m[1].is_nan() && s[1].is_nan());
                assert!(m[2].is_nan() && s[2].is_nan());
                assert!(m[3] == f64::INFINITY && s[3].is_nan());
                assert_eq!(m[4], f64::NEG_INFINITY);
                assert_eq!(s[4], cols as f64);
                assert_eq!(m[5], 2.0);
                assert!((s[5] - causal_count).abs() < 1e-12);
                if cols > 1 {
                    assert_eq!(y[5 * cols + 1], 0.0);
                }
                assert!(y[3 * cols].is_nan());
                assert_eq!(m[6].to_bits(), (-0.0f64).to_bits());
                assert_eq!(s[6], cols as f64);
                assert_eq!(m[7].to_bits(), (0.0f64).to_bits());
                assert_eq!(s[7], cols as f64);
                assert!(m[8] == f64::INFINITY && s[8].is_nan());
            }
        } else {
            let x: Vec<f32> = (0..rows)
                .flat_map(|r| (0..cols).map(move |c| make_row(r, c) as f32))
                .collect();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            for cand in &cands {
                let m_h = client.empty(rows * 4);
                let s_h = client.empty(rows * 4);
                let y_h = client.empty(rows * cols * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (s_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let m = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
                let s = f32::from_bytes(&client.read_one(s_h).unwrap()).to_vec();
                let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                assert_eq!(m[0], 1.5, "{} f32 row 0 max", cand.name());
                assert!(
                    (s[0] - cols as f32).abs() < 1e-4,
                    "{} f32 row 0 sum",
                    cand.name()
                );
                assert!(
                    (y[0] - 1.0 / cols as f32).abs() < 1e-5,
                    "{} f32 row 0 y",
                    cand.name()
                );
                assert!(m[1].is_nan() && s[1].is_nan(), "{} all NaN", cand.name());
                assert!(m[2].is_nan() && s[2].is_nan(), "{} one NaN", cand.name());
                assert!(
                    m[3] == f32::INFINITY && s[3].is_nan(),
                    "{} +inf",
                    cand.name()
                );
                assert_eq!(m[4], f32::NEG_INFINITY, "{} all -inf max", cand.name());
                assert_eq!(s[4], cols as f32, "{} all -inf sum", cand.name());
                assert_eq!(m[5], 2.0, "{} causal max", cand.name());
                assert!(
                    (s[5] - causal_count as f32).abs() < 1e-4,
                    "{} causal sum",
                    cand.name()
                );
                if cols > 1 {
                    assert_eq!(y[5 * cols + 1], 0.0, "{} causal -inf prob", cand.name());
                }
                assert!(y[3 * cols].is_nan(), "{} +inf prob NaN", cand.name());
                assert_eq!(
                    m[6].to_bits(),
                    (-0.0f32).to_bits(),
                    "{} all -0.0 max",
                    cand.name()
                );
                assert_eq!(s[6], cols as f32, "{} all -0.0 sum", cand.name());
                assert_eq!(
                    m[7].to_bits(),
                    (0.0f32).to_bits(),
                    "{} mixed +-0.0 max",
                    cand.name()
                );
                assert_eq!(s[7], cols as f32, "{} mixed +-0.0 sum", cand.name());
                assert!(
                    m[8] == f32::INFINITY && s[8].is_nan(),
                    "{} +inf/-inf",
                    cand.name()
                );
            }
        }
    }

    // 3. 2-operand split `online_softmax_reduce` (Stage-1 combine, 9x37) with empty `(-inf, 0.0)`
    //    partials, all-empty row, dirty `(+inf, 0.0)` / `(NaN, 0.0)` / `(+inf, 2.0)` / `(NaN, 1.0)`
    //    partials, all-`-inf`, signed zeros, and finite splits.
    {
        let (rows, splits) = (9usize, 37usize);
        let mut pm = vec![f32::NEG_INFINITY; rows * splits];
        let mut ps = vec![0.0f32; rows * splits];

        // row 0: one finite partial (3.0, 4.0) + 36 empty (-inf, 0.0) partials -> (3.0, 4.0)
        pm[5] = 3.0;
        ps[5] = 4.0;
        // row 1: one dirty (+inf, 0.0) partial + 36 empty (-inf, 0.0) -> (+inf, NaN)
        pm[splits + 3] = f32::INFINITY;
        ps[splits + 3] = 0.0;
        // row 2: one dirty (NaN, 0.0) partial + 36 empty (-inf, 0.0) -> (NaN, NaN)
        pm[2 * splits + 17] = f32::NAN;
        ps[2 * splits + 17] = 0.0;
        // row 3: 3 valid (-inf, 2.0) partials + 34 empty (-inf, 0.0) -> (-inf, 6.0)
        for s in [0usize, 10, 36] {
            pm[3 * splits + s] = f32::NEG_INFINITY;
            ps[3 * splits + s] = 2.0;
        }
        // row 4: one (-0.0, 2.5) partial + 36 empty (-inf, 0.0) -> (-0.0, 2.5) bit-exact
        pm[4 * splits + 2] = -0.0;
        ps[4 * splits + 2] = 2.5;
        // row 5: two finite partials (1.0, 2.0) and (2.0, 3.0) + 35 empty -> (2.0, 2*exp(-1) + 3)
        pm[5 * splits + 1] = 1.0;
        ps[5 * splits + 1] = 2.0;
        pm[5 * splits + 30] = 2.0;
        ps[5 * splits + 30] = 3.0;
        // row 6: all-empty row (all (-inf, 0.0)) -> (-inf, 0.0)
        // row 7: dirty (+inf, 2.0) + (NaN, 1.0) -> (NaN, NaN)
        pm[7 * splits + 1] = f32::INFINITY;
        ps[7 * splits + 1] = 2.0;
        pm[7 * splits + 2] = f32::NAN;
        ps[7 * splits + 2] = 1.0;
        // row 8: (-0.0, 1.5) + (+0.0, 2.5) -> (+0.0, 4.0) bit-exact
        pm[8 * splits] = -0.0;
        ps[8 * splits] = 1.5;
        pm[8 * splits + 19] = 0.0;
        ps[8 * splits + 19] = 2.5;

        let desc = json!({
            "schema": 3, "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": splits},
            "buffers": [
                buf_2d(rows, splits, "float32", "read"),
                buf_2d(rows, splits, "float32", "read"),
                buf_1d(rows, "float32", "write"),
                buf_1d(rows, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "pm", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(splits)},
                {"id": "ps", "op": "load", "args": [], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(splits)},
                {"id": "os", "op": "reduction", "reduction_type": "online_softmax_reduce", "args": ["pm", "ps"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "om", "op": "reduction_component", "args": ["os"], "index": 0, "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "osum", "op": "reduction_component", "args": ["os"], "index": 1, "dtype": "float32", "semantic_dtype": "float32"},
                {"op": "store", "buffer": 2, "args": ["om"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "buffer": 3, "args": ["osum"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let body = ComposedBody::new(&desc, &layout_2d(rows, splits)).unwrap();
        let prob = body.problem();
        let pm_h = client.create_from_slice(f32::as_bytes(&pm));
        let ps_h = client.create_from_slice(f32::as_bytes(&ps));
        for prefix in ["plane-held", "cube-streaming"] {
            let cand = candidates
                .iter()
                .find(|c| c.name().starts_with(prefix) && c.try_prepare_problem(&prob).is_ok())
                .unwrap_or_else(|| panic!("missing {prefix} for 2-arg online_softmax"));
            let m_h = client.empty(rows * 4);
            let s_h = client.empty(rows * 4);
            let bufs = vec![
                (pm_h.clone(), ElemType::Float(FloatKind::F32), rows * splits),
                (ps_h.clone(), ElemType::Float(FloatKind::F32), rows * splits),
                (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (s_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, cand, &body, &bufs, &[]).unwrap();
            let m = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
            let s = f32::from_bytes(&client.read_one(s_h).unwrap()).to_vec();
            assert_eq!(m[0], 3.0, "{} split row 0", cand.name());
            assert_eq!(s[0], 4.0, "{} split row 0", cand.name());
            assert!(
                m[1] == f32::INFINITY && s[1].is_nan(),
                "{} dirty +inf",
                cand.name()
            );
            assert!(m[2].is_nan() && s[2].is_nan(), "{} dirty NaN", cand.name());
            assert_eq!(m[3], f32::NEG_INFINITY, "{} split all -inf", cand.name());
            assert_eq!(s[3], 6.0, "{} split all -inf sum", cand.name());
            assert_eq!(
                m[4].to_bits(),
                (-0.0f32).to_bits(),
                "{} split -0.0 max",
                cand.name()
            );
            assert_eq!(s[4], 2.5, "{} split -0.0 sum", cand.name());
            assert_eq!(m[5], 2.0, "{} split finite max", cand.name());
            let want_s5 = 2.0f64 * (-1.0f64).exp() + 3.0;
            assert!(
                (s[5] as f64 - want_s5).abs() < 1e-5,
                "{} split finite sum",
                cand.name()
            );
            assert_eq!(m[6], f32::NEG_INFINITY, "{} all-empty max", cand.name());
            assert_eq!(
                s[6].to_bits(),
                0.0f32.to_bits(),
                "{} all-empty sum",
                cand.name()
            );
            assert!(
                m[7].is_nan() && s[7].is_nan(),
                "{} dirty +inf+NaN",
                cand.name()
            );
            assert_eq!(
                m[8].to_bits(),
                0.0f32.to_bits(),
                "{} split +-0.0 max",
                cand.name()
            );
            assert_eq!(s[8], 4.0, "{} split +-0.0 sum", cand.name());
        }
    }
}
