//! Offline analytical-selector qualification against the preserved 59-candidate exhaustive
//! RTX 3080 / RTX 3090 datasets (`rtx3080-cubek-deep.json`, `rtx3090-cubek-deep.json`) and
//! held-out scoreboard geometries (`rtx3080-cubek-matmul.json`: `anima_mlp_fwd_bf16`,
//! `sdxl_l2_geglu_fwd_bf16`, `moss_dw_splitk_tn_bf16`, `sdxl_l2_tt_bf16`, and other shapes).
//!
//! Measures and verifies:
//! - Top-1 regret (`gpu(top1) / gpu(best) - 1`) before vs after resource-aware occupancy/wave model
//! - Top-K recall (`K = 1, 3, 4, 6`, fraction of shapes with a candidate within 10% of best in top-K)
//! - Shortlist regret (`min_{c in top_K} gpu(c) / gpu(best) - 1` for `K = 1, 3, 4, 6`)
//! - Pure CPU candidate preparation + estimation + ranking overhead (`ms`)

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cubecl::ir::{ElemType, FloatKind};
use cubecl_ir::devices::Codegen;
use cubecl_ir::devices::cuda::CudaDeviceReport;
use cubecl_ir::nvidia::CudaToolkitVersion;
use cubek_compose::{CostModelCoefficients, HardwareRates, TimePredictor};
use cubek_matmul::elements::MatmulElements;
use cubek_matmul::kernels::{
    MatmulBatching, MatmulCandidate, MatmulKey, MatmulRace, MatmulReading, OperandKey, OperandKind,
    OperandLayout,
};
use cubek_microkernel::matmul::MatmulDestination;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::tune_key::LineAlignment;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct ProbeFile {
    deep_matmul: Option<Vec<DeepCase>>,
    matmul: Option<Vec<MatmulCase>>,
}

#[derive(Deserialize)]
struct DeepCase {
    name: String,
    shape: [usize; 3],
    rows: Vec<DeepRow>,
}

#[derive(Deserialize)]
struct DeepRow {
    name: String,
    gpu_median_us: f64,
    status: String,
}

#[derive(Deserialize)]
struct MatmulCase {
    name: String,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    layout: String,
    dtype: String,
    candidate_runs: Vec<MatmulCandRow>,
}

#[derive(Deserialize)]
struct MatmulCandRow {
    name: String,
    gpu_median_us: f64,
    status: String,
}

#[derive(Clone, Serialize)]
struct CaseMetrics {
    dataset: String,
    name: String,
    gpu: String,
    shape: [usize; 4],
    layout: String,
    dtype: String,
    measured_candidates: usize,
    deduped_candidates: usize,
    cpu_select_ms: f64,
    empirical_best_us: f64,
    empirical_best_name: String,
    old_top1_name: String,
    old_top1_us: f64,
    old_top1_regret: f64,
    new_top1_name: String,
    new_top1_us: f64,
    new_top1_regret: f64,
    shortlist_regret_k1: f64,
    shortlist_regret_k3: f64,
    shortlist_regret_k4: f64,
    shortlist_regret_k6: f64,
    new_top6_names: Vec<String>,
}

#[derive(Serialize)]
struct QualificationReport {
    shortlist_budget: usize,
    exhaustive_deep: Vec<CaseMetrics>,
    held_out_primary: Vec<CaseMetrics>,
    held_out_all_scoreboard: Vec<CaseMetrics>,
}

fn ampere_hardware(name: &str, sm_count: u32, l2_bytes: usize) -> Hardware {
    let report = CudaDeviceReport {
        name: name.to_string(),
        compute_capability: 86,
        memory_bytes: 10 << 30,
        plane_lane_count: 32,
        max_shared_memory_bytes: 99 << 10,
        max_cube_unit_count: 1024,
        max_cube_dim: (1024, 1024, 64),
        max_cube_count: (2_147_483_647, 65535, 65535),
        multiprocessor_count: Some(sm_count),
        last_level_cache_bytes: Some(l2_bytes),
        max_registers_per_sm: Some(65_536),
        max_registers_per_cube: Some(65_536),
        max_shared_memory_per_sm_bytes: Some(100 << 10),
        max_cubes_per_sm: Some(16),
        max_units_per_sm: Some(1536),
        host_memory_import: true,
        physical: None,
    };
    let props = report.device_properties(Codegen::Cpp, CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1);
    Hardware::new(Arc::new(props), &CudaDeviceReport::target_properties())
}

fn rates_for(dtype: &str, sm_count: u32) -> HardwareRates {
    // Scale approximate peak rates linearly with SM count (68 for 3080, 82 for 3090).
    let scale = sm_count as f64 / 68.0;
    let matrix_ops = match dtype {
        "bf16" | "f16" => 119.0e12 * scale,
        "f32_tf32" => 59.5e12 * scale,
        "f32_ieee" => 29.8e12 * scale,
        _ => 119.0e12 * scale,
    };
    let mem_bw = if sm_count >= 80 { 936.0e9 } else { 760.0e9 };
    HardwareRates {
        vector_ops_per_s: Some(29.8e12 * scale),
        packed_dot_ops_per_s: Some(59.5e12 * scale),
        matrix_ops_per_s: Some(matrix_ops),
        memory_bytes_per_s: Some(mem_bw),
        shared_memory_bytes_per_s: Some(14.0e12 * scale),
    }
}

fn make_key(batch: usize, m: usize, n: usize, k: usize, layout: &str, dtype: &str) -> MatmulKey {
    let elem = match dtype {
        "bf16" => ElemType::Float(FloatKind::BF16),
        "f16" => ElemType::Float(FloatKind::F16),
        "f32_tf32" | "f32_ieee" => ElemType::Float(FloatKind::F32),
        other => panic!("unsupported dtype {other}"),
    };
    let reading = match dtype {
        "f32_tf32" => MatmulReading::RoundedTf32,
        _ => MatmulReading::AsStored,
    };
    let (lhs_layout, rhs_layout) = match layout {
        "NT" | "BATCHEDNT" | "BROADCASTRHSNT" => (OperandLayout::Along(K), OperandLayout::Along(K)),
        "NN" => (OperandLayout::Along(K), OperandLayout::Along(N)),
        "TN" => (OperandLayout::Along(M), OperandLayout::Along(N)),
        "TT" => (OperandLayout::Along(M), OperandLayout::Along(K)),
        other => panic!("unsupported layout {other}"),
    };
    let (lhs_batch, rhs_batch) = match layout {
        "BATCHEDNT" if batch > 1 => (MatmulBatching::Batched, MatmulBatching::Batched),
        "BROADCASTRHSNT" if batch > 1 => (MatmulBatching::Batched, MatmulBatching::Shared),
        _ => (MatmulBatching::Shared, MatmulBatching::Shared),
    };
    let op = |layout, batching| OperandKey {
        kind: OperandKind::Float,
        layout,
        batching,
        roles: ColumnRoles::Single,
        line_alignment: LineAlignment::MAX,
        start_alignment: Default::default(),
    };
    MatmulKey {
        elements: MatmulElements::uniform(elem),
        m_count: m,
        n_count: n,
        k_count: k,
        batch_count: batch,
        lhs: op(lhs_layout, lhs_batch),
        rhs: op(rhs_layout, rhs_batch),
        out_layout: OperandLayout::Along(N),
        out_alignment: LineAlignment::MAX,
        out_start_alignment: Default::default(),
        destination: MatmulDestination::Buffer,
        reading,
        has_workspace: true,
        index: None,
    }
}

/// Faithful pre-Checkpoint-1 `TimePredictor` baseline: no SM occupancy/spilling/wave model,
/// no stage-barrier or atomic-drain penalties, and original `overlap_ratio` where async copy
/// always received `engine_overlap_ratio` regardless of stage count.
fn predict_upstream_baseline(
    est: &cubek_std::microkernel::KernelEstimate,
    rates: &HardwareRates,
    coeffs: &CostModelCoefficients,
) -> Option<f64> {
    use cubecl::tile::launch::MoveFill;
    use cubek_std::microkernel::ArithmeticInstruction;
    let cubes = est.cubes? as f64;
    let staging = est.staging.as_ref()?;
    let work = est.work.as_ref()?;
    let compute_rate = match work.instruction {
        ArithmeticInstruction::Vector => rates.vector_ops_per_s?,
        ArithmeticInstruction::PackedDot => rates.packed_dot_ops_per_s.or(rates.vector_ops_per_s)?,
        ArithmeticInstruction::Matrix => rates.matrix_ops_per_s?,
    };
    let memory_rate = rates.memory_bytes_per_s?;
    let compute_ns = (staging.operations * cubes) / compute_rate * 1.0e9;
    let mem_bytes: u64 = staging
        .reads
        .iter()
        .chain(staging.writes.iter())
        .fold(0u64, |acc, s| acc.saturating_add(s.bytes));
    let memory_ns = (mem_bytes as f64 * cubes) / memory_rate * 1.0e9;
    let shared_bytes = staging.shared_reads.saturating_add(staging.shared_writes);
    let shared_ns = if shared_bytes == 0 {
        0.0
    } else {
        (shared_bytes as f64 * cubes) / rates.shared_memory_bytes_per_s? * 1.0e9
    };
    let overlap = match (
        staging.filled_by_units(),
        staging.fill,
        staging.pipelining.stage_count(),
    ) {
        (false, _, _) => coeffs.engine_overlap_ratio,
        (true, MoveFill::Decoded { .. }, _) => coeffs.unit_decoded_overlap_ratio,
        (true, _, 1) => coeffs.unit_single_stage_overlap_ratio,
        (true, _, _) => coeffs.unit_multi_stage_overlap_ratio,
    }
    .clamp(0.0, 1.0);
    let peak = compute_ns.max(memory_ns).max(shared_ns);
    let serial = compute_ns + memory_ns + shared_ns;
    Some(serial - overlap * (serial - peak))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_case(
    dataset: &str,
    gpu: &str,
    hw: &Hardware,
    sm_count: u32,
    name: &str,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    layout: &str,
    dtype: &str,
    measured: &HashMap<String, f64>,
) -> Option<CaseMetrics> {
    if measured.len() < 3 {
        return None;
    }
    let key = make_key(batch, m, n, k, layout, dtype);
    let race = MatmulRace::from_key(hw, &key).unwrap_or(MatmulRace::ManyRows);
    let coeffs = CostModelCoefficients {
        unit_single_stage_overlap_ratio: 0.3,
        unit_multi_stage_overlap_ratio: 0.9,
        unit_decoded_overlap_ratio: 0.3,
        engine_overlap_ratio: 1.0,
    };
    let predictor = TimePredictor::new(coeffs);
    let rates = rates_for(dtype, sm_count);

    let dump = std::env::var("CUBECL_DUMP_QUAL").ok().as_deref() == Some("1");
    let t0 = Instant::now();
    let candidates = MatmulCandidate::list_for(hw, race);
    let mut deduped: Vec<(String, f64, f64, cubek_std::microkernel::KernelEstimate)> = Vec::new();
    let mut seen_prepared = Vec::new();
    for cand in candidates {
        let Some(prep) = cand.prepare(&key) else {
            continue;
        };
        let pl = prep.prepared_launch().clone();
        if seen_prepared
            .iter()
            .any(|prev: &cubek_compose::PreparedLaunch| prev.ptr_eq(&pl))
        {
            continue;
        }
        seen_prepared.push(pl);
        let Some(est) = cand.estimate(&key) else {
            continue;
        };
        let old_ns = predict_upstream_baseline(&est, &rates, &coeffs).unwrap_or(f64::INFINITY);
        let new_ns = predictor
            .predict_with_hardware_and_rates(hw, &est, &rates)
            .map_or(f64::INFINITY, |p| p.total_ns);
        deduped.push((cand.name(), old_ns, new_ns, est));
    }
    let cpu_select_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Filter to candidates that have empirical measurements in this dataset.
    let matched: Vec<(
        String,
        f64,
        f64,
        f64,
        cubek_std::microkernel::KernelEstimate,
    )> = deduped
        .iter()
        .filter_map(|(cname, old_ns, new_ns, est)| {
            measured
                .get(cname)
                .map(|&gpu_us| (cname.clone(), *old_ns, *new_ns, gpu_us, est.clone()))
        })
        .collect();
    if matched.len() < 3 {
        return None;
    }

    let (best_name, _, _, best_us, _) = matched
        .iter()
        .min_by(|a, b| a.3.total_cmp(&b.3))
        .expect("non-empty matched")
        .clone();

    let mut by_old = matched.clone();
    by_old.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (old_top1_name, _, _, old_top1_us, _) = by_old[0].clone();

    let mut by_new = matched.clone();
    by_new.sort_by(|a, b| a.2.total_cmp(&b.2));
    let (new_top1_name, _, _, new_top1_us, _) = by_new[0].clone();

    let ranked_refs: Vec<(usize, f64, &cubek_std::microkernel::KernelEstimate)> = matched
        .iter()
        .enumerate()
        .map(|(i, row)| (i, row.2, &row.4))
        .collect();
    let shortlist_6 = TimePredictor::shortlist_indices(&ranked_refs, 6);

    if dump && dataset.contains("3080-cubek-deep") {
        let mut by_gpu = matched.clone();
        by_gpu.sort_by(|a, b| a.3.total_cmp(&b.3));
        let fmt_row = |tag: &str,
                       rank: usize,
                       row: &(
            String,
            f64,
            f64,
            f64,
            cubek_std::microkernel::KernelEstimate,
        )| {
            let occ = TimePredictor::analyze_occupancy(&hw.properties.hardware, &row.4).unwrap();
            let pred = predictor
                .predict_with_hardware_and_rates(hw, &row.4, &rates)
                .unwrap();
            let st = row.4.staging.as_ref().unwrap();
            let work = row.4.work.as_ref().unwrap();
            let gbytes: u64 = st
                .reads
                .iter()
                .chain(st.writes.iter())
                .map(|s| s.bytes)
                .sum();
            eprintln!(
                "    {tag}#{rank:<2} gpu={:7.1}us new={:7.1}us (c={:6.1} m={:6.1} s={:5.1}) cubes={:<5} u={:<3} smem={:<6} reg={:<3} spill={:<3} res={:<2} wv={:.2} eff={:.2} stg={:<3} pipe={} eng={:?} da={:<2} ops={:.2e} gb={:<7} | {}",
                row.3,
                pred.total_ns / 1e3,
                pred.compute_ns / 1e3,
                pred.memory_ns / 1e3,
                pred.shared_memory_ns / 1e3,
                row.4.cubes.unwrap_or(0),
                row.4.cube.units,
                row.4.cube.shared_memory,
                work.registers,
                occ.spilled_registers_per_unit,
                occ.resident_cubes_per_sm,
                occ.wave_utilization_penalty,
                occ.sm_efficiency,
                st.stages,
                st.pipelining.stage_count(),
                st.engine,
                st.drain_atomics,
                st.operations,
                gbytes,
                row.0,
            );
        };
        eprintln!("\n--- DUMP {name} [{gpu}] ---");
        eprintln!("  Actual top 6:");
        for (i, r) in by_gpu.iter().take(6).enumerate() {
            fmt_row("ACT", i + 1, r);
        }
        eprintln!("  Shortlist top 6:");
        for (i, &idx) in shortlist_6.iter().enumerate() {
            fmt_row("SHL", i + 1, &matched[idx]);
        }
    }

    let shortlist_regret = |k_budget: usize| -> f64 {
        let best_in_k = shortlist_6
            .iter()
            .take(k_budget)
            .map(|&idx| matched[idx].3)
            .fold(f64::INFINITY, f64::min);
        best_in_k / best_us - 1.0
    };

    Some(CaseMetrics {
        dataset: dataset.to_string(),
        name: name.to_string(),
        gpu: gpu.to_string(),
        shape: [batch, m, n, k],
        layout: layout.to_string(),
        dtype: dtype.to_string(),
        measured_candidates: matched.len(),
        deduped_candidates: deduped.len(),
        cpu_select_ms,
        empirical_best_us: best_us,
        empirical_best_name: best_name,
        old_top1_name,
        old_top1_us,
        old_top1_regret: old_top1_us / best_us - 1.0,
        new_top1_name,
        new_top1_us,
        new_top1_regret: new_top1_us / best_us - 1.0,
        shortlist_regret_k1: shortlist_regret(1),
        shortlist_regret_k3: shortlist_regret(3),
        shortlist_regret_k4: shortlist_regret(4),
        shortlist_regret_k6: shortlist_regret(6),
        new_top6_names: shortlist_6
            .iter()
            .map(|&idx| matched[idx].0.clone())
            .collect(),
    })
}

fn layout_for_deep_case(name: &str) -> &'static str {
    if name.contains("_tn_") {
        "TN"
    } else if name.contains("_tt_") {
        "TT"
    } else if name.contains("_nn_") {
        "NN"
    } else {
        "NT"
    }
}

fn print_summary(label: &str, rows: &[CaseMetrics]) {
    eprintln!("\n=== {label} (n={}) ===", rows.len());
    for r in rows {
        eprintln!(
            "  {:30} [{}] best={:7.1}us | old_top1={:7.1}us (regret={:6.1}%) | new_top1={:7.1}us (regret={:5.1}%) | K3={:5.1}% K4={:5.1}% K6={:5.1}% | cpu={:.2}ms",
            r.name,
            r.gpu,
            r.empirical_best_us,
            r.old_top1_us,
            r.old_top1_regret * 100.0,
            r.new_top1_us,
            r.new_top1_regret * 100.0,
            r.shortlist_regret_k3 * 100.0,
            r.shortlist_regret_k4 * 100.0,
            r.shortlist_regret_k6 * 100.0,
            r.cpu_select_ms,
        );
    }
    if !rows.is_empty() {
        let n = rows.len() as f64;
        let recall = |f: fn(&CaseMetrics) -> f64, tol: f64| -> f64 {
            rows.iter().filter(|r| f(r) <= tol).count() as f64 / n * 100.0
        };
        let mean = |f: fn(&CaseMetrics) -> f64| -> f64 { rows.iter().map(f).sum::<f64>() / n };
        let max = |f: fn(&CaseMetrics) -> f64| -> f64 { rows.iter().map(f).fold(0.0f64, f64::max) };
        eprintln!(
            "  SUMMARY: old_top1 mean={:.1}% max={:.1}% | new_top1 mean={:.1}% max={:.1}% | K4 mean={:.1}% max={:.1}% (recall@15%={:.0}%) | K6 mean={:.1}% max={:.1}% (recall@15%={:.0}%) | mean_cpu={:.2}ms",
            mean(|r| r.old_top1_regret) * 100.0,
            max(|r| r.old_top1_regret) * 100.0,
            mean(|r| r.new_top1_regret) * 100.0,
            max(|r| r.new_top1_regret) * 100.0,
            mean(|r| r.shortlist_regret_k4) * 100.0,
            max(|r| r.shortlist_regret_k4) * 100.0,
            recall(|r| r.shortlist_regret_k4, 0.15),
            mean(|r| r.shortlist_regret_k6) * 100.0,
            max(|r| r.shortlist_regret_k6) * 100.0,
            recall(|r| r.shortlist_regret_k6, 0.15),
            mean(|r| r.cpu_select_ms),
        );
    }
}

#[test]
#[ignore = "repository-level qualification harness requiring matmul-conv-probe fixtures; run with -- --ignored or set CUBECL_TORCH_PROBE_DIR"]
fn qualify_analytical_selector_on_59_candidate_and_held_out_datasets() {
    let default_repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    let probe_dir = if let Some(dir) = std::env::var_os("CUBECL_TORCH_PROBE_DIR") {
        PathBuf::from(dir)
    } else {
        default_repo_root.join("cubecl_torch/testing/results/research/matmul-conv-probe")
    };
    assert!(
        probe_dir.is_dir(),
        "analytical selector qualification fixtures not found at {}; \
         set CUBECL_TORCH_PROBE_DIR to the matmul-conv-probe directory",
        probe_dir.display()
    );

    let hw_3080 = ampere_hardware("NVIDIA GeForce RTX 3080", 68, 5 << 20);
    let hw_3090 = ampere_hardware("NVIDIA GeForce RTX 3090", 82, 6 << 20);

    let mut exhaustive_deep = Vec::new();
    for (fname, gpu, hw, sms) in [
        ("rtx3080-cubek-deep.json", "RTX3080", &hw_3080, 68),
        ("rtx3090-cubek-deep.json", "RTX3090", &hw_3090, 82),
    ] {
        let raw = std::fs::read_to_string(probe_dir.join(fname))
            .unwrap_or_else(|e| panic!("failed to read {fname}: {e}"));
        let parsed: ProbeFile = serde_json::from_str(&raw).expect("parse deep json");
        for case in parsed.deep_matmul.unwrap_or_default() {
            let measured: HashMap<String, f64> = case
                .rows
                .into_iter()
                .filter(|r| r.status == "ok")
                .map(|r| (r.name, r.gpu_median_us))
                .collect();
            let [m, n, k] = case.shape;
            let layout = layout_for_deep_case(&case.name);
            if let Some(metrics) = evaluate_case(
                fname, gpu, hw, sms, &case.name, 1, m, n, k, layout, "bf16", &measured,
            ) {
                exhaustive_deep.push(metrics);
            }
        }
    }

    let matmul_raw = std::fs::read_to_string(probe_dir.join("rtx3080-cubek-matmul.json"))
        .expect("read rtx3080-cubek-matmul.json");
    let matmul_parsed: ProbeFile = serde_json::from_str(&matmul_raw).expect("parse matmul json");
    let held_out_names = [
        "anima_mlp_fwd_bf16",
        "sdxl_l2_geglu_fwd_bf16",
        "moss_dw_splitk_tn_bf16",
        "sdxl_l2_tt_bf16",
    ];
    let mut held_out_primary = Vec::new();
    let mut held_out_all_scoreboard = Vec::new();

    for case in matmul_parsed.matmul.unwrap_or_default() {
        let measured: HashMap<String, f64> = case
            .candidate_runs
            .into_iter()
            .filter(|r| r.status == "ok")
            .map(|r| (r.name, r.gpu_median_us))
            .collect();
        if let Some(metrics) = evaluate_case(
            "rtx3080-cubek-matmul.json",
            "RTX3080",
            &hw_3080,
            68,
            &case.name,
            case.batch,
            case.m,
            case.n,
            case.k,
            &case.layout,
            &case.dtype,
            &measured,
        ) {
            if held_out_names.contains(&case.name.as_str()) {
                held_out_primary.push(metrics);
            } else {
                held_out_all_scoreboard.push(metrics);
            }
        }
    }

    print_summary(
        "Exhaustive 59-Candidate Deep Dataset (3080 + 3090)",
        &exhaustive_deep,
    );
    print_summary(
        "Primary Held-Out Scoreboard Shapes (3080)",
        &held_out_primary,
    );
    print_summary(
        "All Other Scoreboard Shapes (3080)",
        &held_out_all_scoreboard,
    );

    if std::env::var("CUBECL_WRITE_QUAL_REPORT").ok().as_deref() == Some("1") {
        let out_dir = if let Some(dir) = std::env::var_os("CUBECL_QUAL_REPORT_OUT") {
            PathBuf::from(dir)
        } else {
            default_repo_root.join("cubecl_torch/testing/results/matmul-conv-templates")
        };
        std::fs::create_dir_all(&out_dir).expect("create results dir");
        let report = QualificationReport {
            shortlist_budget: 6,
            exhaustive_deep: exhaustive_deep.clone(),
            held_out_primary: held_out_primary.clone(),
            held_out_all_scoreboard: held_out_all_scoreboard.clone(),
        };
        std::fs::write(
            out_dir.join("analytical-selector-qualification.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .expect("write json report");
    }

    assert_eq!(exhaustive_deep.len(), 8, "all 8 deep cases must evaluate");
    assert_eq!(
        held_out_primary.len(),
        4,
        "all 4 primary held-out cases must evaluate"
    );

    let mean = |rows: &[CaseMetrics], f: fn(&CaseMetrics) -> f64| -> f64 {
        rows.iter().map(f).sum::<f64>() / (rows.len() as f64)
    };

    // Massive top-1 regret reduction vs upstream baseline (>6x improvement on both datasets).
    let old_deep_mean = mean(&exhaustive_deep, |r| r.old_top1_regret);
    let new_deep_mean = mean(&exhaustive_deep, |r| r.new_top1_regret);
    assert!(
        new_deep_mean * 6.0 < old_deep_mean,
        "expected >6x top-1 regret reduction on exhaustive deep: old={:.1}% new={:.1}%",
        old_deep_mean * 100.0,
        new_deep_mean * 100.0
    );

    let old_held_mean = mean(&held_out_primary, |r| r.old_top1_regret);
    let new_held_mean = mean(&held_out_primary, |r| r.new_top1_regret);
    assert!(
        new_held_mean * 10.0 < old_held_mean,
        "expected >10x top-1 regret reduction on primary held-out: old={:.1}% new={:.1}%",
        old_held_mean * 100.0,
        new_held_mean * 100.0
    );

    // Diversity-aware K=6 shortlist must preserve competitive candidates on every deep & held-out
    // shape, with bounded CPU selection latency.
    for r in &exhaustive_deep {
        assert!(
            r.shortlist_regret_k6 <= 0.20,
            "K=6 shortlist regret too high on {} ({}): {:.1}% (top6={:?})",
            r.name,
            r.gpu,
            r.shortlist_regret_k6 * 100.0,
            r.new_top6_names
        );
        assert!(
            r.cpu_select_ms < 250.0,
            "CPU selection latency too high on {}: {:.2}ms",
            r.name,
            r.cpu_select_ms
        );
    }
    for r in &held_out_primary {
        assert!(
            r.shortlist_regret_k6 <= 0.15,
            "held-out K=6 shortlist regret too high on {}: {:.1}% (top6={:?})",
            r.name,
            r.shortlist_regret_k6 * 100.0,
            r.new_top6_names
        );
    }
    let other_k6_mean = mean(&held_out_all_scoreboard, |r| r.shortlist_regret_k6);
    assert!(
        other_k6_mean <= 0.15,
        "all-scoreboard K=6 mean regret too high: {:.1}%",
        other_k6_mean * 100.0
    );
}
