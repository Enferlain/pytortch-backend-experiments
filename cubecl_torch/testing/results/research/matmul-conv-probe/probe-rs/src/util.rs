use std::time::Instant;

use cubecl::client::Client;
use cubecl::future::block_on;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::{Shape, Strides, metadata::Metadata};
use cubecl_runtime::memory_management::MemoryScope;
use cubek_matmul::kernels::tensor::PlainTensor;
use half::{bf16, f16};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DtypeSpec {
    Bf16,
    F16,
    F32Ieee,
    F32Tf32,
}

impl DtypeSpec {
    pub fn elem(self) -> ElemType {
        match self {
            Self::Bf16 => ElemType::Float(FloatKind::BF16),
            Self::F16 => ElemType::Float(FloatKind::F16),
            Self::F32Ieee | Self::F32Tf32 => ElemType::Float(FloatKind::F32),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32Ieee => "f32_ieee",
            Self::F32Tf32 => "f32_tf32",
        }
    }

    pub fn is_tf32(self) -> bool {
        matches!(self, Self::F32Tf32)
    }

    pub fn elem_bytes(self) -> usize {
        self.elem().size()
    }
}

/// Deterministic, bounded value in `[-0.5, 0.5]` from linear index and seed.
/// Avoids overflow in F16 while exercising non-trivial mantissa bits.
#[inline]
pub fn det_val_f32(seed: u64, idx: usize) -> f32 {
    let mut x = (idx as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(seed);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let u = ((x >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
    (u - 0.5) * 0.5
}

/// Exact value actually stored in memory after rounding to `elem`.
#[inline]
pub fn det_stored_f64(seed: u64, idx: usize, elem: ElemType) -> f64 {
    let v = det_val_f32(seed, idx);
    match elem {
        ElemType::Float(FloatKind::BF16) => bf16::from_f32(v).to_f64(),
        ElemType::Float(FloatKind::F16) => f16::from_f32(v).to_f64(),
        ElemType::Float(FloatKind::F32) => v as f64,
        _ => v as f64,
    }
}

/// Generates host bytes for `count` elements in `elem`.
pub fn make_host_bytes(count: usize, elem: ElemType, seed: u64) -> Vec<u8> {
    match elem {
        ElemType::Float(FloatKind::BF16) => {
            let mut out = Vec::with_capacity(count * 2);
            for i in 0..count {
                out.extend_from_slice(&bf16::from_f32(det_val_f32(seed, i)).to_le_bytes());
            }
            out
        }
        ElemType::Float(FloatKind::F16) => {
            let mut out = Vec::with_capacity(count * 2);
            for i in 0..count {
                out.extend_from_slice(&f16::from_f32(det_val_f32(seed, i)).to_le_bytes());
            }
            out
        }
        ElemType::Float(FloatKind::F32) => {
            let mut out = Vec::with_capacity(count * 4);
            for i in 0..count {
                out.extend_from_slice(&det_val_f32(seed, i).to_le_bytes());
            }
            out
        }
        other => panic!("unsupported probe elem {other:?}"),
    }
}

/// Decodes GPU output bytes into `Vec<f64>`.
pub fn decode_bytes_f64(bytes: &[u8], elem: ElemType) -> Vec<f64> {
    match elem {
        ElemType::Float(FloatKind::BF16) => bytes
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f64())
            .collect(),
        ElemType::Float(FloatKind::F16) => bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f64())
            .collect(),
        ElemType::Float(FloatKind::F32) => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect(),
        other => panic!("unsupported decode elem {other:?}"),
    }
}

pub fn upload_contiguous(
    client: &Client,
    shape: &[usize],
    elem: ElemType,
    seed: u64,
) -> TensorHandle {
    let count: usize = shape.iter().product();
    let bytes = make_host_bytes(count, elem, seed);
    let handle = client.create_from_slice(&bytes);
    TensorHandle::new_contiguous(Shape::from(shape.to_vec()), handle, elem)
}

pub fn upload_transposed_2d(
    client: &Client,
    logical_rows: usize,
    logical_cols: usize,
    elem: ElemType,
    seed: u64,
) -> TensorHandle {
    // Store backing buffer as `[logical_cols, logical_rows]` contiguous, then view as
    // `[logical_rows, logical_cols]` with strides `[1, logical_rows]`.
    let count = logical_rows * logical_cols;
    let bytes = make_host_bytes(count, elem, seed);
    let handle = client.create_from_slice(&bytes);
    let meta = Metadata::new(
        Shape::from(vec![logical_rows, logical_cols]),
        Strides::from(vec![1usize, logical_rows]),
    );
    TensorHandle::from_metadata(handle, meta, elem)
}

pub fn upload_transposed_batched(
    client: &Client,
    batch: usize,
    logical_rows: usize,
    logical_cols: usize,
    elem: ElemType,
    seed: u64,
) -> TensorHandle {
    let count = batch * logical_rows * logical_cols;
    let bytes = make_host_bytes(count, elem, seed);
    let handle = client.create_from_slice(&bytes);
    let meta = Metadata::new(
        Shape::from(vec![batch, logical_rows, logical_cols]),
        Strides::from(vec![logical_rows * logical_cols, 1usize, logical_rows]),
    );
    TensorHandle::from_metadata(handle, meta, elem)
}

pub fn empty_contiguous_handle(client: &Client, shape: &[usize], elem: ElemType) -> TensorHandle {
    let count: usize = shape.iter().product();
    let bytes = count.max(1) * elem.size();
    let handle = client.empty(bytes);
    TensorHandle::new_contiguous(Shape::from(shape.to_vec()), handle, elem)
}

pub fn sync_client(client: &Client) {
    block_on(client.sync()).expect("client sync failed");
}

#[derive(Debug, Clone, Serialize)]
pub struct TimingStats {
    pub warmup_iters: usize,
    pub timed_iters: usize,
    pub gpu_median_us: f64,
    pub gpu_min_us: f64,
    pub gpu_p90_us: f64,
    pub wall_median_us: f64,
    pub wall_min_us: f64,
    pub raw_gpu_us: Vec<f64>,
    pub raw_wall_us: Vec<f64>,
}

pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Measures both device GPU duration (`client.profile_start/end`) and wall-clock launch+sync
/// latency across `rounds` timed iterations.
///
/// Crucially:
/// - Fires a ~30ms GPU boost-clock pulse immediately before timing so NVRTC compilation idle
///   gaps cannot leave the GPU stuck in 210 MHz P8 idle clocks.
/// - Automatically scales `inner_reps` when `inner_reps == 0` so each timed window spans at least
///   ~4 ms of continuous GPU execution at steady P0 boost clock.
pub fn benchmark_op<F>(
    client: &Client,
    warmup: usize,
    rounds: usize,
    inner_reps: usize,
    mut f: F,
) -> TimingStats
where
    F: FnMut(),
{
    pulse_gpu_clocks(client);
    for _ in 0..warmup {
        f();
    }
    sync_client(client);

    let reps = if inner_reps > 0 {
        inner_reps
    } else {
        // Quick single-launch probe at boost clock to choose adaptive inner_reps (~4 ms window)
        let w = client.profile_start().expect("profile_start");
        f();
        let p = client.profile_end(w).expect("profile_end");
        let probe_us = block_on(p.resolve())
            .expect("probe ticks")
            .duration()
            .as_secs_f64()
            * 1e6;
        ((4000.0 / probe_us.max(5.0)).ceil() as usize).clamp(1, 64)
    };

    // Extra brief pulse + warmup at chosen reps so clocks stay pinned at P0
    pulse_gpu_clocks(client);
    for _ in 0..2 {
        f();
    }
    sync_client(client);

    let mut raw_gpu = Vec::with_capacity(rounds);
    let mut raw_wall = Vec::with_capacity(rounds);

    for _ in 0..rounds {
        let t0 = Instant::now();
        let win = client.profile_start().expect("profile_start");
        for _ in 0..reps {
            f();
        }
        let prof = client.profile_end(win).expect("profile_end");
        let ticks = block_on(prof.resolve()).expect("profile ticks");
        let wall_us = t0.elapsed().as_secs_f64() * 1e6 / (reps as f64);
        let gpu_us = ticks.duration().as_secs_f64() * 1e6 / (reps as f64);
        raw_gpu.push(gpu_us);
        raw_wall.push(wall_us);
    }

    let mut sg = raw_gpu.clone();
    sg.sort_by(|a, b| a.total_cmp(b));
    let mut sw = raw_wall.clone();
    sw.sort_by(|a, b| a.total_cmp(b));

    TimingStats {
        warmup_iters: warmup,
        timed_iters: rounds,
        gpu_median_us: percentile(&sg, 0.5),
        gpu_min_us: sg.first().copied().unwrap_or(0.0),
        gpu_p90_us: percentile(&sg, 0.9),
        wall_median_us: percentile(&sw, 0.5),
        wall_min_us: sw.first().copied().unwrap_or(0.0),
        raw_gpu_us: raw_gpu,
        raw_wall_us: raw_wall,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AccuracySummary {
    pub samples_checked: usize,
    pub total_elements: usize,
    pub nan_count: usize,
    pub inf_count: usize,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub rmse: f64,
}

pub fn check_accuracy_against_samples(got: &[f64], samples: &[(usize, f64)]) -> AccuracySummary {
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    for &v in got {
        if v.is_nan() {
            nan_count += 1;
        } else if v.is_infinite() {
            inf_count += 1;
        }
    }
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &(idx, expected) in samples {
        let g = got[idx];
        let diff = (g - expected).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        let rel = diff / expected.abs().max(1e-6);
        if rel > max_rel {
            max_rel = rel;
        }
        sum_sq += diff * diff;
    }
    let rmse = if samples.is_empty() {
        0.0
    } else {
        (sum_sq / (samples.len() as f64)).sqrt()
    };
    AccuracySummary {
        samples_checked: samples.len(),
        total_elements: got.len(),
        nan_count,
        inf_count,
        max_abs_err: max_abs,
        max_rel_err: max_rel,
        rmse,
    }
}

pub fn current_stream_allocated_bytes(client: &Client) -> u64 {
    let report = client.memory_report(MemoryScope::CurrentStream);
    report
        .streams
        .iter()
        .map(|s| s.pools.usage().in_use_bytes)
        .sum()
}

struct ClockWarmer {
    tensors: cubek_matmul::kernels::MatmulTensors,
    prepared: cubek_matmul::kernels::MatmulPrepared,
}

static WARMER: std::sync::OnceLock<std::sync::Mutex<ClockWarmer>> = std::sync::OnceLock::new();

/// GPU clock warm-up: initializes a reusable pre-compiled 2048x2048x2048 BF16 matmul and runs a
/// sustained pulse (~40 ms) to bring RTX 3080/3090 out of P8 idle clocks into P0 boost clocks.
pub fn warmup_gpu_clocks(client: &Client) {
    use cubek_matmul::kernels::tensor::StoredTensor;
    use cubek_matmul::kernels::{
        CubeStagedMatmulRoutineSettings, MatmulPrepared, MatmulRoutineSettings, MatmulTensors,
    };
    use cubek_microkernel::matmul::MatmulRowsKind;
    use cubek_std::Hardware;

    let _ = WARMER.get_or_init(|| {
        let elem = ElemType::Float(FloatKind::BF16);
        let a = upload_contiguous(client, &[2048, 2048], elem, 1);
        let b = upload_contiguous(client, &[2048, 2048], elem, 2);
        let out = empty_contiguous_handle(client, &[2048, 2048], elem);
        let tensors = MatmulTensors::writing_into(
            client,
            StoredTensor::plain(PlainTensor::from_handle(a)),
            StoredTensor::plain(PlainTensor::from_handle(b)),
            PlainTensor::from_handle(out),
            MatmulRowsKind::Tiled,
        )
        .expect("warmer tensors");
        let hw = Hardware::from_client(client);
        let prepared = MatmulPrepared::prepare(
            &hw,
            &tensors.problem(),
            MatmulRoutineSettings::CubeStaged(CubeStagedMatmulRoutineSettings::DEFAULT),
        )
        .expect("warmer prepare");
        // Compile once
        prepared.clone().launch(&tensors).expect("warmer compile");
        sync_client(client);
        std::sync::Mutex::new(ClockWarmer { tensors, prepared })
    });
    pulse_gpu_clocks(client);
}

/// Fires a brief (~25-40 ms) GPU compute pulse with zero allocations so P-state clocks stay in P0
/// right after CPU-bound NVRTC compilations.
pub fn pulse_gpu_clocks(client: &Client) {
    if let Some(m) = WARMER.get() {
        let w = m.lock().expect("warmer lock");
        for _ in 0..16 {
            w.prepared.clone().launch(&w.tensors).expect("warmer pulse");
        }
        sync_client(client);
    }
}
