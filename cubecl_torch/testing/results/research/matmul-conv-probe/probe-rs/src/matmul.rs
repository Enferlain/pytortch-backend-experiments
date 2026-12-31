//! Scoreboard matmul empirical probe:
//! - Heuristic (`MatmulStrategy::Heuristic`)
//! - Candidate enumeration (`MatmulCandidate::list_for` deduplicated by `MatmulPrepared`)
//! - Analytical `KernelEstimate` + `TimePredictor` ranking quality (top-1 & top-3 vs empirical best)
//! - Workspace sizing & split-K (`HypercubeLastArrival`)
//! - Cold compile time, selection overhead, GPU duration, wall latency, FP64 sampled accuracy

use std::time::Instant;

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::{Shape, Strides, metadata::Metadata};
use cubek_compose::{CostModelCoefficients, HardwareRates};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    MatmulCandidate, MatmulKey, MatmulPrepared, MatmulRace, MatmulReading, MatmulRoutineSettings,
    MatmulTensors, MatmulWorkspace,
};
use cubek_matmul::{Matmul, MatmulStrategy};
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_std::Hardware;
use cubek_std::microkernel::{ArithmeticInstruction, KernelEstimate};
use serde::Serialize;

use crate::util::{
    AccuracySummary, DtypeSpec, TimingStats, benchmark_op, check_accuracy_against_samples,
    current_stream_allocated_bytes, decode_bytes_f64, det_stored_f64, empty_contiguous_handle,
    sync_client, upload_contiguous, upload_transposed_2d, upload_transposed_batched,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum LayoutKind {
    NT,
    NN,
    TN,
    TT,
    BatchedNT,
    BroadcastRhsNT,
}

#[derive(Debug, Clone)]
pub struct MatmulCaseSpec {
    pub name: &'static str,
    pub batch: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub layout: LayoutKind,
    pub dtype: DtypeSpec,
    pub source_note: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct CandidateRunSummary {
    pub name: String,
    pub uses_workspace: bool,
    pub predicted_ns: Option<f64>,
    pub cold_compile_ms: f64,
    pub gpu_median_us: f64,
    pub gpu_min_us: f64,
    pub wall_median_us: f64,
    pub status: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MatmulCaseResult {
    pub name: String,
    pub source_note: String,
    pub batch: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub layout: LayoutKind,
    pub dtype: DtypeSpec,
    pub race: String,
    pub workspace_partials_bytes: u64,
    pub workspace_arrivals_bytes: u64,
    pub heuristic_status: String,
    pub heuristic_cold_compile_ms: f64,
    pub heuristic_timing: Option<TimingStats>,
    pub heuristic_accuracy: Option<AccuracySummary>,
    pub candidates_listed: usize,
    pub candidates_admitted: usize,
    pub candidates_deduped: usize,
    pub prep_and_estimate_total_us: f64,
    pub best_candidate_name: Option<String>,
    pub best_candidate_timing: Option<TimingStats>,
    pub best_candidate_accuracy: Option<AccuracySummary>,
    pub best_splitk_name: Option<String>,
    pub best_splitk_gpu_median_us: Option<f64>,
    pub estimate_top1_name: Option<String>,
    pub estimate_top1_gpu_median_us: Option<f64>,
    pub estimate_top1_vs_best_ratio: Option<f64>,
    pub estimate_top3_best_name: Option<String>,
    pub estimate_top3_best_gpu_median_us: Option<f64>,
    pub estimate_top3_vs_best_ratio: Option<f64>,
    pub heuristic_vs_best_ratio: Option<f64>,
    pub peak_extra_alloc_bytes: i64,
    pub candidate_runs: Vec<CandidateRunSummary>,
}

fn ampere_rates_for_dtype(dtype: DtypeSpec) -> HardwareRates {
    // Approximate Ampere GA102 (RTX 3080/3090) peak rates for analytical TimePredictor ranking.
    // Exact absolute scaling doesn't change relative candidate ordering except compute-vs-memory
    // balance, which matches GA102 ratios (~120 TFLOPS BF16/F16, ~60 TFLOPS TF32, ~30 TFLOPS F32,
    // ~760-936 GB/s global, ~14 TB/s shared).
    let matrix_ops = match dtype {
        DtypeSpec::Bf16 | DtypeSpec::F16 => 119.0e12,
        DtypeSpec::F32Tf32 => 59.5e12,
        DtypeSpec::F32Ieee => 29.8e12,
    };
    HardwareRates {
        vector_ops_per_s: Some(29.8e12),
        packed_dot_ops_per_s: Some(59.5e12),
        matrix_ops_per_s: Some(matrix_ops),
        memory_bytes_per_s: Some(760.0e9),
        shared_memory_bytes_per_s: Some(14.0e12),
    }
}

fn predict_ns(est: &KernelEstimate, rates: &HardwareRates) -> Option<f64> {
    let coeffs = CostModelCoefficients {
        unit_single_stage_overlap_ratio: 0.3,
        unit_multi_stage_overlap_ratio: 0.9,
        unit_decoded_overlap_ratio: 0.3,
        engine_overlap_ratio: 1.0,
    };
    // Match cubek_compose::select::TimePredictor directly (it's private in cubek-compose,
    // so replicate the exact 10-line formula from predictor.rs using KernelEstimate).
    let cubes = est.cubes? as f64;
    let staging = est.staging.as_ref()?;
    let work = est.work.as_ref()?;
    let compute_rate = match work.instruction {
        ArithmeticInstruction::Vector => rates.vector_ops_per_s?,
        ArithmeticInstruction::PackedDot => rates.packed_dot_ops_per_s.or(rates.vector_ops_per_s)?,
        ArithmeticInstruction::Matrix => rates.matrix_ops_per_s?,
    };
    let mem_rate = rates.memory_bytes_per_s?;
    let compute_ns = (staging.operations * cubes) / compute_rate * 1e9;
    let mem_bytes: u64 = staging
        .reads
        .iter()
        .chain(staging.writes.iter())
        .fold(0u64, |acc, s| acc.saturating_add(s.bytes));
    let memory_ns = (mem_bytes as f64 * cubes) / mem_rate * 1e9;
    let shared_bytes = staging.shared_reads.saturating_add(staging.shared_writes);
    let shared_ns = if shared_bytes == 0 {
        0.0
    } else {
        (shared_bytes as f64 * cubes) / rates.shared_memory_bytes_per_s? * 1e9
    };
    let overlap = if !staging.filled_by_units() {
        coeffs.engine_overlap_ratio
    } else if staging.pipelining.stage_count() <= 1 {
        coeffs.unit_single_stage_overlap_ratio
    } else {
        coeffs.unit_multi_stage_overlap_ratio
    };
    let peak = compute_ns.max(memory_ns).max(shared_ns);
    let serial = compute_ns + memory_ns + shared_ns;
    Some(serial - overlap * (serial - peak))
}

fn build_inputs(
    client: &Client,
    spec: &MatmulCaseSpec,
) -> (TensorHandle, TensorHandle, TensorHandle, Vec<(usize, f64)>) {
    let elem = spec.dtype.elem();
    let (b, m, n, k) = (spec.batch, spec.m, spec.n, spec.k);
    let (lhs, rhs, out) = match spec.layout {
        LayoutKind::NT => (
            upload_contiguous(client, &[m, k], elem, 1001),
            upload_transposed_2d(client, k, n, elem, 2002),
            empty_contiguous_handle(client, &[m, n], elem),
        ),
        LayoutKind::NN => (
            upload_contiguous(client, &[m, k], elem, 1001),
            upload_contiguous(client, &[k, n], elem, 2002),
            empty_contiguous_handle(client, &[m, n], elem),
        ),
        LayoutKind::TN => (
            upload_transposed_2d(client, m, k, elem, 1001),
            upload_contiguous(client, &[k, n], elem, 2002),
            empty_contiguous_handle(client, &[m, n], elem),
        ),
        LayoutKind::TT => (
            upload_transposed_2d(client, m, k, elem, 1001),
            upload_transposed_2d(client, k, n, elem, 2002),
            empty_contiguous_handle(client, &[m, n], elem),
        ),
        LayoutKind::BatchedNT => (
            upload_contiguous(client, &[b, m, k], elem, 1001),
            upload_transposed_batched(client, b, k, n, elem, 2002),
            empty_contiguous_handle(client, &[b, m, n], elem),
        ),
        LayoutKind::BroadcastRhsNT => {
            let lhs_h = upload_contiguous(client, &[b, m, k], elem, 1001);
            // Backing [1, n, k] viewed as [1, k, n] with strides [k*n, 1, k]
            let rhs_bytes = crate::util::make_host_bytes(k * n, elem, 2002);
            let rhs_raw = client.create_from_slice(&rhs_bytes);
            let meta = Metadata::new(
                Shape::from(vec![1usize, k, n]),
                Strides::from(vec![k * n, 1usize, k]),
            );
            let rhs_h = TensorHandle::from_metadata(rhs_raw, meta, elem);
            let out_h = empty_contiguous_handle(client, &[b, m, n], elem);
            (lhs_h, rhs_h, out_h)
        }
    };

    // Compute exact FP64 reference on 128 deterministic sample coordinates.
    let num_samples = 128usize.min(b * m * n);
    let mut samples = Vec::with_capacity(num_samples);
    for s in 0..num_samples {
        let bb = if b > 1 { (s * 7 + 3) % b } else { 0 };
        let row = (s * 97 + 13) % m;
        let col = (s * 131 + 7) % n;
        let out_idx = (bb * m + row) * n + col;
        let mut acc = 0.0f64;
        for kk in 0..k {
            let a_idx = match spec.layout {
                LayoutKind::NT | LayoutKind::NN => row * k + kk,
                LayoutKind::TN | LayoutKind::TT => kk * m + row,
                LayoutKind::BatchedNT | LayoutKind::BroadcastRhsNT => (bb * m + row) * k + kk,
            };
            let b_idx = match spec.layout {
                LayoutKind::NT | LayoutKind::TT => col * k + kk,
                LayoutKind::NN | LayoutKind::TN => kk * n + col,
                LayoutKind::BatchedNT => (bb * n + col) * k + kk,
                LayoutKind::BroadcastRhsNT => col * k + kk,
            };
            let av = det_stored_f64(1001, a_idx, elem);
            let bv = det_stored_f64(2002, b_idx, elem);
            acc += av * bv;
        }
        samples.push((out_idx, acc));
    }

    (lhs, rhs, out, samples)
}

pub fn scoreboard_matmul_specs() -> Vec<MatmulCaseSpec> {
    vec![
        // 1. SDXL L1 attn fwd across all 4 precision modes
        MatmulCaseSpec {
            name: "sdxl_l1_attn_fwd_bf16",
            batch: 1,
            m: 4096,
            n: 640,
            k: 640,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::Bf16,
            source_note: "SDXL L1 self-attn to_q/out",
        },
        MatmulCaseSpec {
            name: "sdxl_l1_attn_fwd_f16",
            batch: 1,
            m: 4096,
            n: 640,
            k: 640,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::F16,
            source_note: "SDXL L1 self-attn to_q/out (FP16)",
        },
        MatmulCaseSpec {
            name: "sdxl_l1_attn_fwd_f32_ieee",
            batch: 1,
            m: 4096,
            n: 640,
            k: 640,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::F32Ieee,
            source_note: "SDXL L1 self-attn to_q/out (FP32 IEEE)",
        },
        MatmulCaseSpec {
            name: "sdxl_l1_attn_fwd_f32_tf32",
            batch: 1,
            m: 4096,
            n: 640,
            k: 640,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::F32Tf32,
            source_note: "SDXL L1 self-attn to_q/out (FP32 TF32)",
        },
        // 2. SDXL L2 GEGLU wide-N
        MatmulCaseSpec {
            name: "sdxl_l2_geglu_fwd_bf16",
            batch: 1,
            m: 1024,
            n: 10240,
            k: 1280,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::Bf16,
            source_note: "SDXL L2 GEGLU proj",
        },
        // 3. SDXL cross-attn short odd M=77
        MatmulCaseSpec {
            name: "sdxl_cross_m77_bf16",
            batch: 1,
            m: 77,
            n: 1280,
            k: 2048,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::Bf16,
            source_note: "SDXL cross-attn to_k/v (odd M=77)",
        },
        // 4. Anima MLP fwd
        MatmulCaseSpec {
            name: "anima_mlp_fwd_bf16",
            batch: 1,
            m: 2304,
            n: 8192,
            k: 2048,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::Bf16,
            source_note: "Anima DiT MLP layer1",
        },
        // 5. MOSS-Image fused QKV (BF16, FP16, FP32-TF32)
        MatmulCaseSpec {
            name: "moss_qkv_fwd_bf16",
            batch: 1,
            m: 4352,
            n: 9216,
            k: 3072,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::Bf16,
            source_note: "MOSS-Image fused QKV",
        },
        MatmulCaseSpec {
            name: "moss_qkv_fwd_f16",
            batch: 1,
            m: 4352,
            n: 9216,
            k: 3072,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::F16,
            source_note: "MOSS-Image fused QKV (FP16)",
        },
        MatmulCaseSpec {
            name: "moss_qkv_fwd_f32_tf32",
            batch: 1,
            m: 4352,
            n: 9216,
            k: 3072,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::F32Tf32,
            source_note: "MOSS-Image fused QKV (TF32)",
        },
        // 6. MiniMax-H3 non-pow2 SwiGLU
        MatmulCaseSpec {
            name: "minimax_swiglu_fwd_bf16",
            batch: 1,
            m: 3060,
            n: 14336,
            k: 5376,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::Bf16,
            source_note: "MiniMax-H3 non-pow2 SwiGLU",
        },
        // 7-8. Tiny-M / GEMV modulation (FewRows race!)
        MatmulCaseSpec {
            name: "krea2_tproj_m1_bf16",
            batch: 1,
            m: 1,
            n: 36864,
            k: 6144,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::Bf16,
            source_note: "Krea2 tproj M=1 (FewRows)",
        },
        MatmulCaseSpec {
            name: "minimax_adaln_m2_bf16",
            batch: 1,
            m: 2,
            n: 16384,
            k: 4096,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::Bf16,
            source_note: "Qwen/MiniMax AdaLN M=2 (FewRows)",
        },
        // 9. CosyVoice3 prime/odd N=6761
        MatmulCaseSpec {
            name: "cosyvoice_decoder_n6761_bf16",
            batch: 1,
            m: 300,
            n: 6761,
            k: 896,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::Bf16,
            source_note: "CosyVoice3 Qwen2 llm_decoder (prime N=6761)",
        },
        // 10. Backward dX (NN)
        MatmulCaseSpec {
            name: "moss_dx_nn_bf16",
            batch: 1,
            m: 4352,
            n: 3072,
            k: 9216,
            layout: LayoutKind::NN,
            dtype: DtypeSpec::Bf16,
            source_note: "MOSS-Image backward dX (NN)",
        },
        // 11. Backward dW high-K split-K (TN) across BF16 / FP32-IEEE / FP32-TF32
        MatmulCaseSpec {
            name: "sdxl_l1_dw_splitk_tn_bf16",
            batch: 1,
            m: 640,
            n: 640,
            k: 4096,
            layout: LayoutKind::TN,
            dtype: DtypeSpec::Bf16,
            source_note: "SDXL L1 backward dW high-K (TN, split-K)",
        },
        MatmulCaseSpec {
            name: "sdxl_l1_dw_splitk_tn_f32_ieee",
            batch: 1,
            m: 640,
            n: 640,
            k: 4096,
            layout: LayoutKind::TN,
            dtype: DtypeSpec::F32Ieee,
            source_note: "SDXL L1 backward dW high-K (TN, FP32 IEEE)",
        },
        MatmulCaseSpec {
            name: "sdxl_l1_dw_splitk_tn_f32_tf32",
            batch: 1,
            m: 640,
            n: 640,
            k: 4096,
            layout: LayoutKind::TN,
            dtype: DtypeSpec::F32Tf32,
            source_note: "SDXL L1 backward dW high-K (TN, FP32 TF32)",
        },
        // 12. KohakuMoss backward dW non-pow2 high-K
        MatmulCaseSpec {
            name: "moss_dw_splitk_tn_bf16",
            batch: 1,
            m: 3072,
            n: 3072,
            k: 8612,
            layout: LayoutKind::TN,
            dtype: DtypeSpec::Bf16,
            source_note: "KohakuMoss backward dW non-pow2 K=8612 (TN)",
        },
        // 13. Qwen-Image skinny-M high-K dW
        MatmulCaseSpec {
            name: "qwen_patch_dw_skinny_tn_bf16",
            batch: 1,
            m: 64,
            n: 4096,
            k: 4096,
            layout: LayoutKind::TN,
            dtype: DtypeSpec::Bf16,
            source_note: "Qwen-Image proj_out dW (skinny M=64, K=4096)",
        },
        // 14. TT layout probe
        MatmulCaseSpec {
            name: "sdxl_l2_tt_bf16",
            batch: 1,
            m: 1024,
            n: 1280,
            k: 1280,
            layout: LayoutKind::TT,
            dtype: DtypeSpec::Bf16,
            source_note: "TT transposed-both layout probe",
        },
        // 15-16. Optimizer newton_schulz_6 (FP32 IEEE & TF32)
        MatmulCaseSpec {
            name: "ns6_gram_nt_f32_ieee",
            batch: 1,
            m: 1280,
            n: 1280,
            k: 5120,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::F32Ieee,
            source_note: "Optimizer newton_schulz_6 A=X@X^T (FP32 IEEE)",
        },
        MatmulCaseSpec {
            name: "ns6_gram_nt_f32_tf32",
            batch: 1,
            m: 1280,
            n: 1280,
            k: 5120,
            layout: LayoutKind::NT,
            dtype: DtypeSpec::F32Tf32,
            source_note: "Optimizer newton_schulz_6 A=X@X^T (FP32 TF32)",
        },
        MatmulCaseSpec {
            name: "ns6_square_nn_f32_ieee",
            batch: 1,
            m: 1280,
            n: 1280,
            k: 1280,
            layout: LayoutKind::NN,
            dtype: DtypeSpec::F32Ieee,
            source_note: "Optimizer newton_schulz_6 A@A (FP32 IEEE)",
        },
        MatmulCaseSpec {
            name: "ns6_square_nn_f32_tf32",
            batch: 1,
            m: 1280,
            n: 1280,
            k: 1280,
            layout: LayoutKind::NN,
            dtype: DtypeSpec::F32Tf32,
            source_note: "Optimizer newton_schulz_6 A@A (FP32 TF32)",
        },
        // 17. Batched 3D/4D attention Q@K^T
        MatmulCaseSpec {
            name: "attn_qk_b16_bf16",
            batch: 16,
            m: 1024,
            n: 1024,
            k: 128,
            layout: LayoutKind::BatchedNT,
            dtype: DtypeSpec::Bf16,
            source_note: "Batched attention Q@K^T (B=16, BF16)",
        },
        MatmulCaseSpec {
            name: "attn_qk_b16_f16",
            batch: 16,
            m: 1024,
            n: 1024,
            k: 128,
            layout: LayoutKind::BatchedNT,
            dtype: DtypeSpec::F16,
            source_note: "Batched attention Q@K^T (B=16, FP16)",
        },
        // 18. Broadcast batch RHS
        MatmulCaseSpec {
            name: "bmm_broadcast_rhs_bf16",
            batch: 8,
            m: 512,
            n: 2048,
            k: 1024,
            layout: LayoutKind::BroadcastRhsNT,
            dtype: DtypeSpec::Bf16,
            source_note: "Batched LHS [8,512,1024] @ broadcast RHS [1,1024,2048]",
        },
    ]
}

#[derive(Debug, Clone, Serialize)]
pub struct DeepCandidateRow {
    pub name: String,
    pub uses_workspace: bool,
    pub registers: Option<u32>,
    pub spills: bool,
    pub shared_memory: usize,
    pub units_per_cube: u32,
    pub cubes: Option<u64>,
    pub predicted_ns: Option<f64>,
    pub cold_compile_ms: f64,
    pub gpu_median_us: f64,
    pub status: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeepCaseResult {
    pub name: String,
    pub shape: [usize; 3],
    pub total_deduped: usize,
    pub rows: Vec<DeepCandidateRow>,
}

/// Exhaustively benchmarks EVERY deduplicated candidate on 4 key scoreboard shapes to find CubeK's
/// true performance ceiling and diagnose why `TimePredictor` picked spilling `planes=4x4` configs.
pub fn run_deep_matmul_probe(client: &Client, hw: &Hardware) -> Vec<DeepCaseResult> {
    let target_names = [
        "sdxl_l1_attn_fwd_bf16",
        "moss_qkv_fwd_bf16",
        "sdxl_l1_dw_splitk_tn_bf16",
        "qwen_patch_dw_skinny_tn_bf16",
    ];
    let specs: Vec<_> = scoreboard_matmul_specs()
        .into_iter()
        .filter(|s| target_names.contains(&s.name))
        .collect();
    let mut out = Vec::new();
    for spec in &specs {
        eprintln!("[deep] {} ({}x{}x{})", spec.name, spec.m, spec.n, spec.k);
        let (lhs_h, rhs_h, out_h, _) = build_inputs(client, spec);
        let lhs = StoredTensor::plain(PlainTensor::from_handle(lhs_h));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(rhs_h));
        let base_t = MatmulTensors::writing_into(
            client,
            lhs,
            rhs,
            PlainTensor::from_handle(out_h),
            MatmulRowsKind::Tiled,
        )
        .expect("deep admit");
        let ws_t = match Matmul::workspace_bytes_for_problem(hw, &base_t.problem()) {
            Some(wb) => base_t
                .clone()
                .with_workspace(MatmulWorkspace::allocate(client, wb)),
            None => base_t.clone(),
        };
        let key = MatmulKey::from_tensors(&ws_t);
        let race = MatmulRace::from_key(hw, &key).unwrap_or(MatmulRace::ManyRows);
        let rates = ampere_rates_for_dtype(spec.dtype);

        let mut unique: Vec<(MatmulCandidate, MatmulPrepared, Option<KernelEstimate>)> = Vec::new();
        for c in MatmulCandidate::list_for(hw, race) {
            if let Some(p) = c.prepare(&key) {
                if unique.iter().any(|(_, ex, _)| ex == &p) {
                    continue;
                }
                let est = c.estimate(&key);
                unique.push((c, p, est));
            }
        }
        let total_deduped = unique.len();
        let mut rows = Vec::with_capacity(total_deduped);
        for (c, _, est) in &unique {
            let uses_ws = c.settings().uses_workspace();
            let t = if uses_ws { &ws_t } else { &base_t };
            let regs = est
                .as_ref()
                .and_then(|e| e.work.as_ref())
                .map(|w| w.registers);
            let spills = est
                .as_ref()
                .and_then(|e| e.work.as_ref())
                .is_some_and(|w| w.spills());
            let smem = est.as_ref().map_or(0, |e| e.cube.shared_memory);
            let units = est.as_ref().map_or(0, |e| e.cube.units);
            let cubes = est.as_ref().and_then(|e| e.cubes);
            let pred = est.as_ref().and_then(|e| predict_ns(e, &rates));

            sync_client(client);
            let tc = Instant::now();
            let res = c.launch(t);
            sync_client(client);
            let cold_ms = tc.elapsed().as_secs_f64() * 1e3;
            match res {
                Ok(()) => {
                    let st = benchmark_op(client, 2, 5, 0, || {
                        c.launch(t).expect("deep bench");
                    });
                    rows.push(DeepCandidateRow {
                        name: c.name(),
                        uses_workspace: uses_ws,
                        registers: regs,
                        spills,
                        shared_memory: smem,
                        units_per_cube: units,
                        cubes,
                        predicted_ns: pred,
                        cold_compile_ms: cold_ms,
                        gpu_median_us: st.gpu_median_us,
                        status: "ok".into(),
                    });
                }
                Err(e) => {
                    rows.push(DeepCandidateRow {
                        name: c.name(),
                        uses_workspace: uses_ws,
                        registers: regs,
                        spills,
                        shared_memory: smem,
                        units_per_cube: units,
                        cubes,
                        predicted_ns: pred,
                        cold_compile_ms: cold_ms,
                        gpu_median_us: 0.0,
                        status: format!("declined: {e}"),
                    });
                }
            }
        }
        rows.sort_by(|a, b| {
            let ta = if a.status == "ok" {
                a.gpu_median_us
            } else {
                f64::INFINITY
            };
            let tb = if b.status == "ok" {
                b.gpu_median_us
            } else {
                f64::INFINITY
            };
            ta.total_cmp(&tb)
        });
        out.push(DeepCaseResult {
            name: spec.name.into(),
            shape: [spec.m, spec.n, spec.k],
            total_deduped,
            rows,
        });
    }
    out
}

pub fn run_matmul_suite(client: &Client, hw: &Hardware) -> Vec<MatmulCaseResult> {
    let specs = scoreboard_matmul_specs();
    let mut results = Vec::with_capacity(specs.len());

    for spec in &specs {
        eprintln!(
            "[matmul] {} ({}x{}x{}x{} {:?} {:?})",
            spec.name, spec.batch, spec.m, spec.n, spec.k, spec.layout, spec.dtype
        );
        let elem: ElemType = spec.dtype.elem();
        let reading = if spec.dtype.is_tf32() {
            MatmulReading::RoundedTf32
        } else {
            MatmulReading::AsStored
        };

        let (lhs_h, rhs_h, out_h, samples) = build_inputs(client, spec);
        let lhs = StoredTensor::plain(PlainTensor::from_handle(lhs_h));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(rhs_h));

        let mem_before = current_stream_allocated_bytes(client);
        let base_tensors = MatmulTensors::writing_into(
            client,
            lhs.clone(),
            rhs.clone(),
            PlainTensor::from_handle(out_h.clone()),
            MatmulRowsKind::Tiled,
        )
        .expect("admit writing_into")
        .with_reading(reading);

        let ws_bytes_opt = Matmul::workspace_bytes_for_problem(hw, &base_tensors.problem());
        let (ws_partials, ws_arrivals, tensors_with_ws) = match ws_bytes_opt {
            Some(wb) => {
                let ws = MatmulWorkspace::allocate(client, wb);
                (
                    wb.partials_bytes,
                    wb.arrivals_bytes,
                    base_tensors.clone().with_workspace(ws),
                )
            }
            None => (0, 0, base_tensors.clone()),
        };

        // 1. Heuristic run
        let heur = Matmul::new(MatmulStrategy::Heuristic).with_reading(reading);
        sync_client(client);
        let t_h = Instant::now();
        let heur_res = heur.execute_tensors(&base_tensors);
        sync_client(client);
        let heuristic_cold_compile_ms = t_h.elapsed().as_secs_f64() * 1e3;

        let (heuristic_status, heuristic_timing, heuristic_accuracy) = match heur_res {
            Ok(()) => {
                let raw = client.read_one(out_h.handle.clone()).expect("read heur");
                let got = decode_bytes_f64(&raw, elem);
                let acc = check_accuracy_against_samples(&got, &samples);
                let timing = benchmark_op(client, 2, 7, 0, || {
                    heur.execute_tensors(&base_tensors).expect("heur");
                });
                ("ok".to_string(), Some(timing), Some(acc))
            }
            Err(e) => (format!("err: {e}"), None, None),
        };

        // 2. Candidate enumeration + deduplication + KernelEstimate
        let key = MatmulKey::from_tensors(&tensors_with_ws);
        let race_opt = MatmulRace::from_key(hw, &key);
        let race_str = format!("{race_opt:?}");
        let listed = match race_opt {
            Some(race) => MatmulCandidate::list_for(hw, race),
            None => MatmulCandidate::list(hw),
        };
        let candidates_listed = listed.len();

        let rates = ampere_rates_for_dtype(spec.dtype);
        let t_prep = Instant::now();
        let mut admitted_count = 0usize;
        let mut unique: Vec<(MatmulCandidate, MatmulPrepared, Option<f64>)> = Vec::new();
        for cand in listed {
            if let Some(prep) = cand.prepare(&key) {
                admitted_count += 1;
                if unique.iter().any(|(_, existing, _)| existing == &prep) {
                    continue;
                }
                let pred = cand.estimate(&key).and_then(|est| predict_ns(&est, &rates));
                unique.push((cand, prep, pred));
            }
        }
        let prep_and_estimate_total_us = t_prep.elapsed().as_secs_f64() * 1e6;
        let candidates_deduped = unique.len();

        // Sort copy by predicted_ns to identify analytical top-1 and top-3
        let mut ranked_indices: Vec<usize> = (0..unique.len()).collect();
        ranked_indices.sort_by(|&a, &b| {
            let pa = unique[a].2.unwrap_or(f64::INFINITY);
            let pb = unique[b].2.unwrap_or(f64::INFINITY);
            pa.total_cmp(&pb)
        });

        // Cap sweep to top 10 predicted candidates + default + split-K/plane-shuffle
        // so cold NVRTC compilation stays fast while thoroughly covering all families.
        let mut to_bench: Vec<usize> = Vec::new();
        for &idx in ranked_indices.iter().take(10) {
            to_bench.push(idx);
        }
        let mut extra_hc = 0usize;
        for (idx, (c, _, _)) in unique.iter().enumerate() {
            let is_hc = matches!(c.settings(), MatmulRoutineSettings::HypercubeLastArrival(_));
            let is_ps = matches!(c.settings(), MatmulRoutineSettings::PlaneShuffle(_));
            if ((is_hc && extra_hc < 2) || is_ps || c.name().contains("default"))
                && !to_bench.contains(&idx)
                && to_bench.len() < 14
            {
                if is_hc {
                    extra_hc += 1;
                }
                to_bench.push(idx);
            }
        }

        let mut candidate_runs = Vec::with_capacity(to_bench.len());
        let mut best_idx: Option<usize> = None;
        let mut best_timing: Option<TimingStats> = None;
        let mut best_splitk: Option<(String, f64)> = None;

        for &idx in &to_bench {
            let (ref cand, _, pred) = unique[idx];
            let uses_ws = cand.settings().uses_workspace();
            let t_target = if uses_ws {
                &tensors_with_ws
            } else {
                &base_tensors
            };
            sync_client(client);
            let t_c = Instant::now();
            let launch_res = cand.launch(t_target);
            sync_client(client);
            let cold_ms = t_c.elapsed().as_secs_f64() * 1e3;

            match launch_res {
                Ok(()) => {
                    let st = benchmark_op(client, 2, 5, 0, || {
                        cand.launch(t_target).expect("cand bench");
                    });
                    if best_timing
                        .as_ref()
                        .is_none_or(|bt| st.gpu_median_us < bt.gpu_median_us)
                    {
                        best_idx = Some(idx);
                        best_timing = Some(st.clone());
                    }
                    if uses_ws
                        && best_splitk
                            .as_ref()
                            .is_none_or(|(_, t)| st.gpu_median_us < *t)
                    {
                        best_splitk = Some((cand.name(), st.gpu_median_us));
                    }
                    candidate_runs.push(CandidateRunSummary {
                        name: cand.name(),
                        uses_workspace: uses_ws,
                        predicted_ns: pred,
                        cold_compile_ms: cold_ms,
                        gpu_median_us: st.gpu_median_us,
                        gpu_min_us: st.gpu_min_us,
                        wall_median_us: st.wall_median_us,
                        status: "ok".into(),
                    });
                }
                Err(e) => {
                    candidate_runs.push(CandidateRunSummary {
                        name: cand.name(),
                        uses_workspace: uses_ws,
                        predicted_ns: pred,
                        cold_compile_ms: cold_ms,
                        gpu_median_us: 0.0,
                        gpu_min_us: 0.0,
                        wall_median_us: 0.0,
                        status: format!("declined: {e}"),
                    });
                }
            }
        }

        // Re-benchmark best candidate with full 11 rounds + verify accuracy vs FP64
        let (best_candidate_name, best_candidate_timing, best_candidate_accuracy) =
            if let Some(b_idx) = best_idx {
                let (ref cand, _, _) = unique[b_idx];
                let t_target = if cand.settings().uses_workspace() {
                    &tensors_with_ws
                } else {
                    &base_tensors
                };
                cand.launch(t_target).expect("best launch");
                sync_client(client);
                let raw = client.read_one(out_h.handle.clone()).expect("read best");
                let got = decode_bytes_f64(&raw, elem);
                let acc = check_accuracy_against_samples(&got, &samples);
                let full_st = benchmark_op(client, 2, 7, 0, || {
                    cand.launch(t_target).expect("best bench");
                });
                (Some(cand.name()), Some(full_st), Some(acc))
            } else {
                (None, None, None)
            };

        // Compute estimate top-1 & top-3 ratios vs best
        let best_med = best_candidate_timing.as_ref().map(|t| t.gpu_median_us);
        let top1_name = ranked_indices.first().map(|&i| unique[i].0.name());
        let top1_med = top1_name.as_ref().and_then(|nm| {
            candidate_runs
                .iter()
                .find(|r| &r.name == nm && r.status == "ok")
                .map(|r| r.gpu_median_us)
        });
        let top1_ratio = match (top1_med, best_med) {
            (Some(t1), Some(b)) if b > 0.0 => Some(t1 / b),
            _ => None,
        };

        let top3_best = ranked_indices
            .iter()
            .take(3)
            .filter_map(|&i| {
                let nm = unique[i].0.name();
                candidate_runs
                    .iter()
                    .find(|r| r.name == nm && r.status == "ok")
                    .map(|r| (nm, r.gpu_median_us))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let (top3_name, top3_med, top3_ratio) = match (top3_best, best_med) {
            (Some((nm, t)), Some(b)) if b > 0.0 => (Some(nm), Some(t), Some(t / b)),
            _ => (None, None, None),
        };

        let heur_ratio = match (heuristic_timing.as_ref().map(|t| t.gpu_median_us), best_med) {
            (Some(h), Some(b)) if b > 0.0 => Some(h / b),
            _ => None,
        };

        let mem_after = current_stream_allocated_bytes(client);
        let peak_extra_alloc_bytes = (mem_after as i64) - (mem_before as i64);

        results.push(MatmulCaseResult {
            name: spec.name.to_string(),
            source_note: spec.source_note.to_string(),
            batch: spec.batch,
            m: spec.m,
            n: spec.n,
            k: spec.k,
            layout: spec.layout,
            dtype: spec.dtype,
            race: race_str,
            workspace_partials_bytes: ws_partials,
            workspace_arrivals_bytes: ws_arrivals,
            heuristic_status,
            heuristic_cold_compile_ms,
            heuristic_timing,
            heuristic_accuracy,
            candidates_listed,
            candidates_admitted: admitted_count,
            candidates_deduped,
            prep_and_estimate_total_us,
            best_candidate_name,
            best_candidate_timing,
            best_candidate_accuracy,
            best_splitk_name: best_splitk.as_ref().map(|(n, _)| n.clone()),
            best_splitk_gpu_median_us: best_splitk.map(|(_, t)| t),
            estimate_top1_name: top1_name,
            estimate_top1_gpu_median_us: top1_med,
            estimate_top1_vs_best_ratio: top1_ratio,
            estimate_top3_best_name: top3_name,
            estimate_top3_best_gpu_median_us: top3_med,
            estimate_top3_vs_best_ratio: top3_ratio,
            heuristic_vs_best_ratio: heur_ratio,
            peak_extra_alloc_bytes,
            candidate_runs,
        });
    }

    results
}
