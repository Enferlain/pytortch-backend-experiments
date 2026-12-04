//! Unit and CUDA integration tests for `cubek_reduce::compose`:
//! - All 4 cooperative ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`) in both
//!   `HeldRow` and `Streaming` modes
//! - Dual-scope stores (row-centering + outer mean) and dual-slot multi-input bodies (`rmsnorm_dx`
//!   shape with 2 held slots and 2 broadcast outer words)
//! - Uneven extents (`D ∈ {37, 64, 773, 1024, 4096, 8192}`) and uneven row counts (`B ∈ {5, 33}`)
//!   with canary bounds checks
//! - Candidate enumeration, `prepared_group` deduplication, `KernelEstimate`, register/line budget
//!   declines, non-contiguous axis declines, and `select_by_rule` transitions.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::Geometry;
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube};
use cubek_reduce::ReduceOperation;
use cubek_reduce::compose::{
    ComposeCandidate, ComposeOuterStage, ComposePrepared, ComposeRoutineProblem, ComposeStage0,
    ComposeStage1, HeldPair, Stage0Output, VectorHeldFamily, VectorPairHeldFamily,
};
use cubek_std::{Hardware, devices};

const F32: ElemType = ElemType::Float(FloatKind::F32);

// ===========================================================================
// Test workload 1: Row-centering with dual-scope stores
//   mean[r] = sum_c(x[r, c]) / D   (outer store)
//   out[r, c] = x[r, c] - mean[r]  (reduction-scope store)
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct RowCenterStage0Arg {
    x: &'static [f32],
    lines_per_row: usize,
}

struct RowCenterStage0;

#[cube]
impl ComposeStage0 for RowCenterStage0 {
    type Arg = RowCenterStage0Arg;
    type Held = VectorHeldFamily<f32>;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> Vector<f32, N> {
        Vector::new(0.0f32)
    }

    fn eval_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
    ) -> Stage0Output<Acc, N, Vector<f32, N>> {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        Stage0Output::new(Vector::<Acc, N>::cast_from(x), x)
    }

    fn eval_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
    ) -> Vector<Acc, N> {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        Vector::<Acc, N>::cast_from(x)
    }
}

#[derive(CubeType, CubeLaunch)]
struct RowCenterOuterArg {
    mean_out: &'static mut [f32],
    inv_d: f32,
}

struct RowCenterOuter;

#[cube]
impl ComposeOuterStage for RowCenterOuter {
    type Arg = RowCenterOuterArg;

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced: Acc,
        outer_live: &mut Sequence<u32>,
    ) {
        let mean = f32::cast_from(reduced) * arg.inv_d;
        arg.mean_out[row] = mean;
        *outer_live.index_mut(0usize) = u32::reinterpret(mean);
    }
}

#[derive(CubeType, CubeLaunch)]
struct RowCenterStage1Arg {
    x: &'static [f32],
    out: &'static mut [f32],
    lines_per_row: usize,
}

struct RowCenterStage1;

#[cube]
impl ComposeStage1 for RowCenterStage1 {
    type Arg = RowCenterStage1Arg;
    type Held = VectorHeldFamily<f32>;

    fn eval_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &Vector<f32, N>,
        outer_live: &Sequence<u32>,
    ) {
        let mean = f32::reinterpret(*outer_live.index(0usize));
        let idx = row * arg.lines_per_row + line;
        let centered = *held - Vector::<f32, N>::new(mean);
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = centered;
    }

    fn eval_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_live: &Sequence<u32>,
    ) {
        let mean = f32::reinterpret(*outer_live.index(0usize));
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let centered = x - Vector::<f32, N>::new(mean);
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = centered;
    }
}

// ===========================================================================
// Test workload 2: RMSNorm dx shape (2 held slots, 2 broadcast outer words,
//   outer-domain rstd[r] load, outer-broadcast w[c] load)
//   tmp2 = dy * w
//   s = sum_c(tmp2 * x)
//   c = s * rstd[r]^2 / D
//   dx = rstd[r] * (tmp2 - x * c)
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct RmsDxStage0Arg {
    dy: &'static [f32],
    w: &'static [f32],
    x: &'static [f32],
    lines_per_row: usize,
}

struct RmsDxStage0;

#[cube]
impl ComposeStage0 for RmsDxStage0 {
    type Arg = RmsDxStage0Arg;
    type Held = VectorPairHeldFamily<f32, f32>;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> HeldPair<f32, f32, N> {
        HeldPair::new(Vector::new(0.0f32), Vector::new(0.0f32))
    }

    fn eval_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
    ) -> Stage0Output<Acc, N, HeldPair<f32, f32, N>> {
        let idx = row * arg.lines_per_row + line;
        let dy = arg.dy.as_vectorized().with_vector_size::<N>()[idx];
        let w = arg.w.as_vectorized().with_vector_size::<N>()[line];
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let tmp2 = dy * w;
        let prod = tmp2 * x;
        Stage0Output::new(Vector::<Acc, N>::cast_from(prod), HeldPair::new(tmp2, x))
    }

    fn eval_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
    ) -> Vector<Acc, N> {
        let idx = row * arg.lines_per_row + line;
        let dy = arg.dy.as_vectorized().with_vector_size::<N>()[idx];
        let w = arg.w.as_vectorized().with_vector_size::<N>()[line];
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        Vector::<Acc, N>::cast_from((dy * w) * x)
    }
}

#[derive(CubeType, CubeLaunch)]
struct RmsDxOuterArg {
    rstd: &'static [f32],
    inv_d: f32,
}

struct RmsDxOuter;

#[cube]
impl ComposeOuterStage for RmsDxOuter {
    type Arg = RmsDxOuterArg;

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced: Acc,
        outer_live: &mut Sequence<u32>,
    ) {
        let r = arg.rstd[row];
        let s = f32::cast_from(reduced);
        let c = s * (r * r) * arg.inv_d;
        *outer_live.index_mut(0usize) = u32::reinterpret(r);
        *outer_live.index_mut(1usize) = u32::reinterpret(c);
    }
}

#[derive(CubeType, CubeLaunch)]
struct RmsDxStage1Arg {
    dy: &'static [f32],
    w: &'static [f32],
    x: &'static [f32],
    dx: &'static mut [f32],
    lines_per_row: usize,
}

struct RmsDxStage1;

#[cube]
impl ComposeStage1 for RmsDxStage1 {
    type Arg = RmsDxStage1Arg;
    type Held = VectorPairHeldFamily<f32, f32>;

    fn eval_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &HeldPair<f32, f32, N>,
        outer_live: &Sequence<u32>,
    ) {
        let r = f32::reinterpret(*outer_live.index(0usize));
        let c = f32::reinterpret(*outer_live.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let dx = Vector::<f32, N>::new(r) * (held.first - held.second * Vector::<f32, N>::new(c));
        arg.dx.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = dx;
    }

    fn eval_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_live: &Sequence<u32>,
    ) {
        let r = f32::reinterpret(*outer_live.index(0usize));
        let c = f32::reinterpret(*outer_live.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let dy = arg.dy.as_vectorized().with_vector_size::<N>()[idx];
        let w = arg.w.as_vectorized().with_vector_size::<N>()[line];
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let tmp2 = dy * w;
        let dx = Vector::<f32, N>::new(r) * (tmp2 - x * Vector::<f32, N>::new(c));
        arg.dx.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = dx;
    }
}

// ===========================================================================
// Helpers for CUDA execution & reference verification
// ===========================================================================

fn upload_f32(client: &Client, data: &[f32]) -> TensorHandle {
    let bytes = f32::as_bytes(data);
    let handle = client.create_from_slice(bytes);
    TensorHandle::new(handle, vec![data.len()], vec![1], F32)
}

fn read_f32(client: &Client, tensor: &TensorHandle) -> Vec<f32> {
    let bytes = client.read_one(tensor.handle.clone()).unwrap();
    f32::from_bytes(&bytes).to_vec()
}

fn run_row_center_candidate(
    client: &Client,
    candidate: &ComposeCandidate,
    rows: usize,
    cols: usize,
    data: &[f32],
    tol: f64,
) {
    let problem =
        ComposeRoutineProblem::dense(&[rows, cols], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    let canary = -987654.25f32;
    let pad = 64usize;
    let mut out_init = vec![canary; rows * cols + pad];
    let mut mean_init = vec![canary; rows + pad];
    for v in &mut out_init[..rows * cols] {
        *v = 0.0;
    }
    for v in &mut mean_init[..rows] {
        *v = 0.0;
    }

    let x_gpu = upload_f32(client, data);
    let out_gpu = upload_f32(client, &out_init);
    let mean_gpu = upload_f32(client, &mean_init);
    let inv_d = 1.0f32 / cols as f32;
    let total_elems = rows * cols;

    candidate
        .launch::<RowCenterStage0, RowCenterOuter, RowCenterStage1>(
            client,
            &problem,
            |prep: &ComposePrepared| {
                let lines = problem.lines_per_row(prep.lane_count());
                RowCenterStage0ArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), total_elems) },
                    lines,
                )
            },
            |_prep| {
                RowCenterOuterArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(mean_gpu.handle.clone(), rows) },
                    inv_d,
                )
            },
            |prep| {
                let lines = problem.lines_per_row(prep.lane_count());
                RowCenterStage1ArgLaunch::new(
                    BufferArg::alias(0, total_elems),
                    unsafe { BufferArg::from_raw_parts(out_gpu.handle.clone(), total_elems) },
                    lines,
                )
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "launch {} on ({rows}, {cols}) failed: {e}",
                candidate.name()
            )
        });

    let out_got = read_f32(client, &out_gpu);
    let mean_got = read_f32(client, &mean_gpu);

    for (i, &v) in out_got[rows * cols..].iter().enumerate() {
        assert_eq!(
            v,
            canary,
            "{} corrupted output canary at +{i} for ({rows}, {cols})",
            candidate.name()
        );
    }
    for (i, &v) in mean_got[rows..].iter().enumerate() {
        assert_eq!(
            v,
            canary,
            "{} corrupted mean canary at +{i} for ({rows}, {cols})",
            candidate.name()
        );
    }

    for r in 0..rows {
        let row_slice = &data[r * cols..(r + 1) * cols];
        let ref_mean: f64 = row_slice.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
        let mean_err = (mean_got[r] as f64 - ref_mean).abs();
        assert!(
            mean_err <= tol,
            "{} ({rows}x{cols}) row {r} mean mismatch: got {} ref {} err {}",
            candidate.name(),
            mean_got[r],
            ref_mean,
            mean_err
        );
        for c in 0..cols {
            let ref_out = row_slice[c] as f64 - ref_mean;
            let got = out_got[r * cols + c] as f64;
            let err = (got - ref_out).abs();
            assert!(
                err <= tol,
                "{} ({rows}x{cols}) [{r},{c}] mismatch: got {got} ref {ref_out} err {err}",
                candidate.name()
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rms_dx_candidate(
    client: &Client,
    candidate: &ComposeCandidate,
    rows: usize,
    cols: usize,
    dy: &[f32],
    w: &[f32],
    x: &[f32],
    rstd: &[f32],
    tol: f64,
) {
    let problem =
        ComposeRoutineProblem::dense(&[rows, cols], 1, ReduceOperation::Sum, F32, F32, 8, 2)
            .with_io_bytes(8, 4);
    let canary = -123456.5f32;
    let pad = 64usize;
    let mut dx_init = vec![canary; rows * cols + pad];
    for v in &mut dx_init[..rows * cols] {
        *v = 0.0;
    }

    let dy_gpu = upload_f32(client, dy);
    let w_gpu = upload_f32(client, w);
    let x_gpu = upload_f32(client, x);
    let rstd_gpu = upload_f32(client, rstd);
    let dx_gpu = upload_f32(client, &dx_init);
    let inv_d = 1.0f32 / cols as f32;
    let total_elems = rows * cols;

    candidate
        .launch::<RmsDxStage0, RmsDxOuter, RmsDxStage1>(
            client,
            &problem,
            |prep| {
                let lines = problem.lines_per_row(prep.lane_count());
                RmsDxStage0ArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(dy_gpu.handle.clone(), total_elems) },
                    unsafe { BufferArg::from_raw_parts(w_gpu.handle.clone(), cols) },
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), total_elems) },
                    lines,
                )
            },
            |_prep| {
                RmsDxOuterArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(rstd_gpu.handle.clone(), rows) },
                    inv_d,
                )
            },
            |prep| {
                let lines = problem.lines_per_row(prep.lane_count());
                RmsDxStage1ArgLaunch::new(
                    BufferArg::alias(0, total_elems),
                    BufferArg::alias(1, cols),
                    BufferArg::alias(2, total_elems),
                    unsafe { BufferArg::from_raw_parts(dx_gpu.handle.clone(), total_elems) },
                    lines,
                )
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "launch {} on ({rows}, {cols}) failed: {e}",
                candidate.name()
            )
        });

    let dx_got = read_f32(client, &dx_gpu);
    for (i, &v) in dx_got[rows * cols..].iter().enumerate() {
        assert_eq!(
            v,
            canary,
            "{} corrupted dx canary at +{i} for ({rows}, {cols})",
            candidate.name()
        );
    }

    for (r, &rstd_val) in rstd.iter().enumerate().take(rows) {
        let mut s = 0.0f64;
        for (c, &w_val) in w.iter().enumerate().take(cols) {
            let idx = r * cols + c;
            s += (dy[idx] as f64) * (w_val as f64) * (x[idx] as f64);
        }
        let rr = rstd_val as f64;
        let coeff = s * rr * rr / cols as f64;
        for (c, &w_val) in w.iter().enumerate().take(cols) {
            let idx = r * cols + c;
            let ref_dx = rr * ((dy[idx] as f64) * (w_val as f64) - (x[idx] as f64) * coeff);
            let got = dx_got[idx] as f64;
            let err = (got - ref_dx).abs();
            assert!(
                err <= tol,
                "{} rms_dx ({rows}x{cols}) [{r},{c}] mismatch: got {got} ref {ref_dx} err {err}",
                candidate.name()
            );
        }
    }
}

// ===========================================================================
// GPU correctness & uneven-extent bounds tests (Task 1.2)
// ===========================================================================

#[test]
fn compose_exact_small_integers_all_applicable_candidates() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);
    assert!(!candidates.is_empty());

    // Exact integer inputs where every summation order is exact in f32 (power-of-two D=64).
    let rows = 33usize;
    let cols = 64usize;
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 7 + 3) % 9) as i32 - 4) as f32)
        .collect();

    let problem =
        ComposeRoutineProblem::dense(&[rows, cols], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    let mut ran_families: Vec<String> = Vec::new();
    for c in &candidates {
        if c.try_prepare_problem(&problem).is_ok() {
            run_row_center_candidate(&client, c, rows, cols, &data, 0.0);
            ran_families.push(c.name().to_string());
        }
    }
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
            ran_families.iter().any(|n| n.starts_with(prefix)),
            "expected family {prefix} to prepare and pass on ({rows}, {cols}); ran: {ran_families:?}"
        );
    }
}

#[test]
fn compose_halving_group_reduce_runs_exact_on_gpu() {
    let client = cubecl::test_device().client();
    // Strip plane features from Hardware so CubeGroups prepares GroupReduce::Halving,
    // verifying the portable shared-memory halving path on real GPU hardware.
    let no_plane_hw = devices::lacking_every_feature(Hardware::from_client(&client));
    let candidates = ComposeCandidate::list(&no_plane_hw);
    let rows = 19usize;
    let cols = 64usize;
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 5 + 1) % 7) as i32 - 3) as f32)
        .collect();
    let mut ran_held = false;
    let mut ran_stream = false;
    for c in &candidates {
        if c.name() == "cube-groups-held units=16" {
            run_row_center_candidate(&client, c, rows, cols, &data, 0.0);
            ran_held = true;
        } else if c.name() == "cube-groups-streaming units=16" {
            run_row_center_candidate(&client, c, rows, cols, &data, 0.0);
            ran_stream = true;
        }
    }
    assert!(
        ran_held && ran_stream,
        "both Halving HeldRow and Streaming must run"
    );
}

#[test]
fn compose_uneven_and_long_extents_row_center_and_rms_dx() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    let shapes: &[(usize, usize)] = &[
        (5, 37),
        (33, 64),
        (7, 773),
        (17, 1024),
        (9, 4096),
        (5, 8192),
    ];

    for &(rows, cols) in shapes {
        let mut x = Vec::with_capacity(rows * cols);
        let mut dy = Vec::with_capacity(rows * cols);
        let mut state: u64 = (rows as u64 * 100_003) ^ (cols as u64 * 919);
        let mut next_f32 = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            bits * 2.0 - 1.0
        };
        for _ in 0..rows * cols {
            x.push(next_f32());
            dy.push(next_f32());
        }
        let w: Vec<f32> = (0..cols).map(|_| next_f32() * 0.5 + 1.0).collect();
        let rstd: Vec<f32> = (0..rows).map(|_| next_f32().abs() * 0.5 + 0.5).collect();

        let prob_rc =
            ComposeRoutineProblem::dense(&[rows, cols], 1, ReduceOperation::Sum, F32, F32, 4, 1);
        let sel_rc = ComposeCandidate::select_by_rule(&hw, &prob_rc)
            .unwrap_or_else(|| panic!("no candidate selected for row_center ({rows}, {cols})"));
        let sel_cand = candidates
            .iter()
            .find(|c| c.name() == sel_rc)
            .expect("selected candidate is in list");
        run_row_center_candidate(&client, sel_cand, rows, cols, &x, 1e-5);

        if let Some(alt) = candidates
            .iter()
            .find(|c| c.is_held() != sel_cand.is_held() && c.try_prepare_problem(&prob_rc).is_ok())
        {
            run_row_center_candidate(&client, alt, rows, cols, &x, 1e-5);
        }

        let prob_dx =
            ComposeRoutineProblem::dense(&[rows, cols], 1, ReduceOperation::Sum, F32, F32, 8, 2);
        let sel_dx = ComposeCandidate::select_by_rule(&hw, &prob_dx)
            .unwrap_or_else(|| panic!("no candidate selected for rms_dx ({rows}, {cols})"));
        let dx_cand = candidates
            .iter()
            .find(|c| c.name() == sel_dx)
            .expect("selected dx candidate is in list");
        run_rms_dx_candidate(&client, dx_cand, rows, cols, &dy, &w, &x, &rstd, 2e-5);

        if let Some(alt) = candidates
            .iter()
            .find(|c| c.is_held() != dx_cand.is_held() && c.try_prepare_problem(&prob_dx).is_ok())
        {
            run_rms_dx_candidate(&client, alt, rows, cols, &dy, &w, &x, &rstd, 2e-5);
        }
    }
}

// ===========================================================================
// Host-side candidate enumeration, prepared_group, estimates, & selection rule (Task 1.3)
// ===========================================================================

#[test]
fn compose_selection_transitions_across_topologies_and_held_to_streaming() {
    let hw = devices::m2_pro();

    let short = ComposeRoutineProblem::dense(&[8192, 32], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    let sel_short = ComposeCandidate::select_by_rule(&hw, &short).unwrap();
    assert!(sel_short.starts_with("unit-held"), "got {sel_short}");

    let sub_plane =
        ComposeRoutineProblem::dense(&[8192, 64], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    let sel_sub = ComposeCandidate::select_by_rule(&hw, &sub_plane).unwrap();
    assert!(sel_sub.starts_with("cube-groups-held"), "got {sel_sub}");

    let plane = ComposeRoutineProblem::dense(&[8192, 256], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    let sel_plane = ComposeCandidate::select_by_rule(&hw, &plane).unwrap();
    assert!(sel_plane.starts_with("plane-held"), "got {sel_plane}");

    let cube_held =
        ComposeRoutineProblem::dense(&[2048, 4096], 1, ReduceOperation::Sum, F32, F32, 8, 2);
    let sel_cube = ComposeCandidate::select_by_rule(&hw, &cube_held).unwrap();
    assert!(sel_cube.starts_with("cube-held"), "got {sel_cube}");

    // 16K with live=8B exceeds spill-free MAX_HELD_REGISTERS=32 -> CubeStreaming.
    let cube_stream =
        ComposeRoutineProblem::dense(&[512, 16384], 1, ReduceOperation::Sum, F32, F32, 8, 2);
    let sel_stream = ComposeCandidate::select_by_rule(&hw, &cube_stream).unwrap();
    assert!(sel_stream.starts_with("cube-streaming"), "got {sel_stream}");

    let wgpu = devices::wgpu_no_subgroups();
    let sel_wgpu = ComposeCandidate::select_by_rule(&wgpu, &cube_held).unwrap();
    assert!(
        sel_wgpu.starts_with("cube-groups-") || sel_wgpu.starts_with("unit-"),
        "expected portable fallback on wgpu, got {sel_wgpu}"
    );
}

#[test]
fn compose_prepared_group_dedup_estimates_and_declines() {
    let hw = devices::m2_pro();
    let candidates = ComposeCandidate::list(&hw);

    let col_geom = Geometry::row_major(&[256, 512]);
    let col_prob =
        ComposeRoutineProblem::stated(&col_geom, 0, ReduceOperation::Sum, F32, F32, 4, 1);
    assert!(
        candidates
            .iter()
            .all(|c| c.try_prepare_problem(&col_prob).is_err())
    );
    assert_eq!(ComposeCandidate::select_by_rule(&hw, &col_prob), None);

    let p_a = ComposeRoutineProblem::dense(&[128, 4096], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    let p_b = ComposeRoutineProblem::dense(&[512, 4096], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    let cube_held = candidates
        .iter()
        .find(|c| c.name() == "cube-held planes=16")
        .expect("cube-held planes=16 listed");
    let cube_stream = candidates
        .iter()
        .find(|c| c.name() == "cube-streaming planes=16")
        .expect("cube-streaming planes=16 listed");
    assert_eq!(
        cube_held.try_prepare_problem(&p_a).unwrap(),
        cube_held.try_prepare_problem(&p_b).unwrap()
    );
    assert_ne!(
        cube_held.try_prepare_problem(&p_a).unwrap(),
        cube_stream.try_prepare_problem(&p_a).unwrap()
    );

    let est_held = cube_held.estimate_problem(&p_a).unwrap();
    let est_stream = cube_stream.estimate_problem(&p_a).unwrap();
    assert!(
        est_held.staging.as_ref().unwrap().reads[0].bytes
            < est_stream.staging.as_ref().unwrap().reads[0].bytes
    );

    let huge = ComposeRoutineProblem::dense(&[64, 65536], 1, ReduceOperation::Sum, F32, F32, 8, 2);
    for c in &candidates {
        if c.is_held() {
            assert!(
                c.try_prepare_problem(&huge).is_err(),
                "{} should decline 65536x8B HeldRow",
                c.name()
            );
        } else if c.name().starts_with("cube-streaming") {
            assert!(
                c.try_prepare_problem(&huge).is_ok(),
                "{} should serve 65536 Streaming",
                c.name()
            );
        }
    }

    // Distinct accumulator dtypes produce distinct ComposePrepared blueprints (prepared_group).
    let f16 = ElemType::Float(FloatKind::F16);
    let p_f32_acc =
        ComposeRoutineProblem::dense(&[128, 4096], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    let p_f16_acc =
        ComposeRoutineProblem::dense(&[128, 4096], 1, ReduceOperation::Sum, F32, f16, 4, 1);
    assert_ne!(
        cube_held.try_prepare_problem(&p_f32_acc).unwrap(),
        cube_held.try_prepare_problem(&p_f16_acc).unwrap(),
        "different accumulator dtypes must not share a prepared_group"
    );

    // D = 1 rows never vectorize across adjacent rows (regression for ElemAlignment unit-axis skip).
    let d1 = ComposeRoutineProblem::dense(&[128, 1], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    assert_eq!(d1.vector_size(&hw), 1);
    let d1_col = ComposeRoutineProblem::stated(
        &Geometry::row_major(&[1, 128]),
        0,
        ReduceOperation::Sum,
        F32,
        F32,
        4,
        1,
    );
    assert_eq!(d1_col.vector_size(&hw), 1);
}

#[test]
fn compose_select_by_rule_always_returns_listed_candidate_across_devices() {
    use std::sync::Arc;

    let mut lanes_4 = devices::m2_pro();
    {
        let hw = &mut Arc::make_mut(&mut lanes_4.properties).hardware;
        hw.plane_size_min = 4;
        hw.plane_size_max = 4;
    }
    let mut lanes_128 = devices::m2_pro();
    {
        let hw = &mut Arc::make_mut(&mut lanes_128.properties).hardware;
        hw.plane_size_min = 128;
        hw.plane_size_max = 128;
    }

    let hw_list = [
        devices::m2_pro(),
        devices::wgpu_no_subgroups(),
        devices::rdna_range(),
        devices::cpu_12(),
        lanes_4,
        lanes_128,
    ];
    let shapes: &[(usize, usize, usize)] = &[
        (33, 1, 4),
        (8192, 16, 4),
        (8192, 64, 4),
        (8192, 320, 4),
        (8192, 512, 4),
        (2048, 4096, 8),
        (512, 32768, 8),
    ];

    for hw in &hw_list {
        let listed = ComposeCandidate::list(hw);
        let names: Vec<&str> = listed.iter().map(ComposeCandidate::name).collect();
        for &(rows, cols, live_bytes) in shapes {
            let prob = ComposeRoutineProblem::dense(
                &[rows, cols],
                1,
                ReduceOperation::Sum,
                F32,
                F32,
                live_bytes,
                1,
            );
            let sel = ComposeCandidate::select_by_rule(hw, &prob)
                .unwrap_or_else(|| panic!("no candidate selected for ({rows}, {cols})"));
            assert!(
                names.contains(&sel.as_str()),
                "select_by_rule returned unlisted candidate {sel:?}; listed: {names:?}"
            );
            let cand = listed.iter().find(|c| c.name() == sel).unwrap();
            cand.try_prepare_problem(&prob)
                .unwrap_or_else(|e| panic!("selected {sel} declined ({rows}, {cols}): {e}"));
        }
    }
}

#[test]
fn compose_d1_and_max_abs_on_gpu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // D = 1 with canary padding: verifies vector_size == 1 and zero cross-row / OOB corruption.
    let rows = 33usize;
    let cols = 1usize;
    let data: Vec<f32> = (0..rows).map(|r| (r as f32) * 0.5 - 8.0).collect();
    let prob_d1 =
        ComposeRoutineProblem::dense(&[rows, cols], 1, ReduceOperation::Sum, F32, F32, 4, 1);
    assert_eq!(prob_d1.vector_size(&hw), 1);
    for c in &candidates {
        if c.try_prepare_problem(&prob_d1).is_ok() {
            run_row_center_candidate(&client, c, rows, cols, &data, 0.0);
        }
    }

    // MaxAbs verifies operation.read_map() is applied in both HeldRow and Streaming.
    let cols_abs = 64usize;
    let data_abs: Vec<f32> = (0..rows * cols_abs)
        .map(|i| {
            let v = ((i % cols_abs) as f32) + 1.0;
            if i % cols_abs == cols_abs - 1 {
                -(v * 2.0) // largest magnitude is negative!
            } else {
                v
            }
        })
        .collect();
    let prob_abs = ComposeRoutineProblem::dense(
        &[rows, cols_abs],
        1,
        ReduceOperation::MaxAbs,
        F32,
        F32,
        4,
        1,
    );
    let x_gpu = upload_f32(&client, &data_abs);
    let mut tested_held = false;
    let mut tested_stream = false;
    for c in &candidates {
        if c.try_prepare_problem(&prob_abs).is_err() {
            continue;
        }
        if c.is_held() && tested_held {
            continue;
        }
        if !c.is_held() && tested_stream {
            continue;
        }
        let out_gpu = upload_f32(&client, &vec![0.0f32; rows * cols_abs]);
        let max_gpu = upload_f32(&client, &vec![0.0f32; rows]);
        let total = rows * cols_abs;
        c.launch::<RowCenterStage0, RowCenterOuter, RowCenterStage1>(
            &client,
            &prob_abs,
            |prep| {
                let lines = prob_abs.lines_per_row(prep.lane_count());
                RowCenterStage0ArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), total) },
                    lines,
                )
            },
            |_prep| {
                RowCenterOuterArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(max_gpu.handle.clone(), rows) },
                    1.0f32, // inv_d = 1 -> stores raw MaxAbs
                )
            },
            |prep| {
                let lines = prob_abs.lines_per_row(prep.lane_count());
                RowCenterStage1ArgLaunch::new(
                    BufferArg::alias(0, total),
                    unsafe { BufferArg::from_raw_parts(out_gpu.handle.clone(), total) },
                    lines,
                )
            },
        )
        .unwrap();
        let max_got = read_f32(&client, &max_gpu);
        let expected_max = (cols_abs as f32) * 2.0;
        for (r, &got) in max_got.iter().enumerate() {
            assert_eq!(
                got,
                expected_max,
                "{} MaxAbs row {r}: got {got}, expected {expected_max}",
                c.name()
            );
        }
        if c.is_held() {
            tested_held = true;
        } else {
            tested_stream = true;
        }
    }
    assert!(tested_held && tested_stream);
}
