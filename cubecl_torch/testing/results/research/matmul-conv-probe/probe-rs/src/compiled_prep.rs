//! Empirical warm-dispatch probe for generalizing compiled `PreparedKernel`
//! across `cubek-compose`'s canonical scope kernels (`cube_composition_kernel`,
//! `plane_composition_kernel`, `hypercube_composition_kernel`).
//!
//! Compares on identical shapes:
//! 1. `Matmul::execute` (high-level facade)
//! 2. `MatmulPrepared::launch` (upstream structural `cubek-compose::PreparedLaunch::execute`)
//! 3. Compiled `PreparedKernel` (`*_composition_kernel::launch_prepared_unchecked`)
//! 4. Split-K `HypercubeLastArrival`: upstream `MatmulPrepared::launch` (which runs
//!    `into_zeroed_arg` -> extra GPU zero kernel every call!) vs compiled
//!    `hypercube_composition_kernel::launch_prepared_unchecked` with pre-zeroed
//!    `ArrivalCounters::into_arg()`!

use std::time::Instant;

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, DestinationLaunch, StoredTileOperand};
use cubek_compose::{
    KernelOperandsLaunch, cube_composition_kernel, hypercube_composition_kernel,
    plane_composition_kernel,
};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeStagedMatmulRoutineSettings, HypercubeLastArrivalMatmulRoutineSettings, MatmulCandidate,
    MatmulKey, MatmulPrepared, MatmulRoutineSettings, MatmulTensors, MatmulWorkspace,
    PlaneShuffleMatmulRoutineSettings,
};
use cubek_matmul::{Matmul, MatmulStrategy};
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_std::Hardware;
use serde::Serialize;

use crate::util::{
    empty_contiguous_handle, percentile, sync_client, upload_contiguous, upload_transposed_2d,
};

#[derive(Debug, Clone, Serialize)]
pub struct DispatchComparison {
    pub label: String,
    pub scope: String,
    pub shape: [usize; 3],
    pub launches_per_round: usize,
    pub host_submit_median_us: f64,
    pub host_submit_min_us: f64,
    pub gpu_per_launch_median_us: f64,
    pub notes: String,
}

fn time_dispatch_loop<F>(
    client: &Client,
    warmup: usize,
    rounds: usize,
    batch_launches: usize,
    mut f: F,
) -> (f64, f64, f64)
where
    F: FnMut(),
{
    for _ in 0..warmup {
        f();
    }
    sync_client(client);

    let mut host_us = Vec::with_capacity(rounds);
    let mut gpu_us = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let win = client.profile_start().expect("profile_start");
        let t0 = Instant::now();
        for _ in 0..batch_launches {
            f();
        }
        let h_us = t0.elapsed().as_secs_f64() * 1e6 / (batch_launches as f64);
        let prof = client.profile_end(win).expect("profile_end");
        let ticks = cubecl::future::block_on(prof.resolve()).expect("ticks");
        let g_us = ticks.duration().as_secs_f64() * 1e6 / (batch_launches as f64);
        host_us.push(h_us);
        gpu_us.push(g_us);
    }
    host_us.sort_by(|a, b| a.total_cmp(b));
    gpu_us.sort_by(|a, b| a.total_cmp(b));
    (
        percentile(&host_us, 0.5),
        host_us[0],
        percentile(&gpu_us, 0.5),
    )
}

pub fn run_compiled_prep_suite(client: &Client, hw: &Hardware) -> Vec<DispatchComparison> {
    let mut out = Vec::new();
    let bf16 = ElemType::Float(FloatKind::BF16);

    // -----------------------------------------------------------------------
    // 1. CubeStaged (smallish matmul [256, 256, 256] so host dispatch dominates)
    // -----------------------------------------------------------------------
    {
        let (m, n, k) = (256, 256, 256);
        let a = upload_contiguous(client, &[m, k], bf16, 11);
        let b = upload_transposed_2d(client, k, n, bf16, 12);
        let c = empty_contiguous_handle(client, &[m, n], bf16);
        let lhs = StoredTensor::plain(PlainTensor::from_handle(a));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(b));
        let tensors = MatmulTensors::writing_into(
            client,
            lhs.clone(),
            rhs.clone(),
            PlainTensor::from_handle(c.clone()),
            MatmulRowsKind::Tiled,
        )
        .expect("cube staged tensors");
        let settings = MatmulRoutineSettings::CubeStaged(CubeStagedMatmulRoutineSettings::DEFAULT);
        let mm_facade = Matmul::new(MatmulStrategy::Configured(settings));
        let mp = MatmulPrepared::prepare(hw, &tensors.problem(), settings).expect("prepare cube");
        let pl = mp.prepared_launch().clone();
        let meta = pl.contract_meta().expect("contract_meta");
        let elements = meta.kernel_elements;
        let width = pl.width();
        let grid = pl.grid().launch.clone();
        let blueprint = pl.blueprint().clone();

        // Prepare compiled PreparedKernel ONCE using cube_composition_kernel::prepare_unchecked
        let binding0 = tensors.bind_prepared(&pl).expect("bind0");
        let part0 = binding0.launcher.partitioning_arg();
        let compiled = cube_composition_kernel::prepare_unchecked::<Buffered, StoredTileOperand>(
            client,
            grid.cube_dim,
            width,
            KernelOperandsLaunch::two_inputs(binding0.lhs, binding0.rhs),
            ComptimeOptionArgs::None,
            Buffered::arg::<cube_composition_kernel::E>((binding0.out, Write::Replace)),
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            part0,
            blueprint,
            elements,
        )
        .expect("prepare_unchecked cube");

        let batch = 200;
        let (h_med, h_min, g_med) = time_dispatch_loop(client, 10, 15, batch, || {
            mm_facade
                .execute(
                    client,
                    lhs.clone(),
                    rhs.clone(),
                    PlainTensor::from_handle(c.clone()),
                )
                .expect("facade");
        });
        out.push(DispatchComparison {
            label: "cube_staged_facade_execute".into(),
            scope: "Cube".into(),
            shape: [m, n, k],
            launches_per_round: batch,
            host_submit_median_us: h_med,
            host_submit_min_us: h_min,
            gpu_per_launch_median_us: g_med,
            notes: "Matmul::execute (admits tensors + StageCacheResolver + launch_unchecked)"
                .into(),
        });

        let (h_med, h_min, g_med) = time_dispatch_loop(client, 10, 15, batch, || {
            mp.clone().launch(&tensors).expect("prepared launch");
        });
        out.push(DispatchComparison {
            label: "cube_staged_prepared_launch_uncompiled".into(),
            scope: "Cube".into(),
            shape: [m, n, k],
            launches_per_round: batch,
            host_submit_median_us: h_med,
            host_submit_min_us: h_min,
            gpu_per_launch_median_us: g_med,
            notes: "MatmulPrepared::launch (structural PreparedLaunch -> launch_unchecked)".into(),
        });

        let (h_med, h_min, g_med) = time_dispatch_loop(client, 10, 15, batch, || {
            let bnd = tensors.bind_prepared(&pl).expect("bind");
            let part = bnd.launcher.partitioning_arg();
            unsafe {
                cube_composition_kernel::launch_prepared_unchecked::<Buffered, StoredTileOperand>(
                    client,
                    &compiled,
                    grid.cube_count.clone(),
                    width,
                    KernelOperandsLaunch::two_inputs(bnd.lhs, bnd.rhs),
                    ComptimeOptionArgs::None,
                    Buffered::arg::<cube_composition_kernel::E>((bnd.out, Write::Replace)),
                    ComptimeOptionArgs::None,
                    ComptimeOptionArgs::None,
                    part,
                    elements,
                );
            }
        });
        out.push(DispatchComparison {
            label: "cube_staged_compiled_prepared_kernel_with_rebind".into(),
            scope: "Cube".into(),
            shape: [m, n, k],
            launches_per_round: batch,
            host_submit_median_us: h_med,
            host_submit_min_us: h_min,
            gpu_per_launch_median_us: g_med,
            notes: "cube_composition_kernel::launch_prepared_unchecked (rebinding via bind_prepared each call)".into(),
        });
    }

    // -----------------------------------------------------------------------
    // 2. PlaneShuffle (FewRows M=1, N=4096, K=2048)
    // -----------------------------------------------------------------------
    {
        let (m, n, k) = (1, 4096, 2048);
        let a = upload_contiguous(client, &[m, k], bf16, 21);
        let b = upload_transposed_2d(client, k, n, bf16, 22);
        let c = empty_contiguous_handle(client, &[m, n], bf16);
        let lhs = StoredTensor::plain(PlainTensor::from_handle(a));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(b));
        let tensors = MatmulTensors::writing_into(
            client,
            lhs.clone(),
            rhs.clone(),
            PlainTensor::from_handle(c.clone()),
            MatmulRowsKind::Whole,
        )
        .expect("plane shuffle tensors");
        let settings =
            MatmulRoutineSettings::PlaneShuffle(PlaneShuffleMatmulRoutineSettings::DEFAULT);
        if let Ok(mp) = MatmulPrepared::prepare(hw, &tensors.problem(), settings) {
            let pl = mp.prepared_launch().clone();
            let meta = pl.contract_meta().expect("contract_meta");
            let grid = pl.grid().launch.clone();
            let width = pl.width();
            let elements = meta.kernel_elements;
            let b0 = tensors.bind_prepared(&pl).expect("bind0");
            let part0 = b0.launcher.partitioning_arg();
            let compiled =
                plane_composition_kernel::prepare_unchecked::<Buffered, StoredTileOperand>(
                    client,
                    grid.cube_dim,
                    width,
                    KernelOperandsLaunch::two_inputs(b0.lhs, b0.rhs),
                    ComptimeOptionArgs::None,
                    Buffered::arg::<plane_composition_kernel::E>((b0.out, Write::Replace)),
                    ComptimeOptionArgs::None,
                    ComptimeOptionArgs::None,
                    part0,
                    pl.blueprint().clone(),
                    elements,
                )
                .expect("prepare_unchecked plane");

            let batch = 200;
            let (h_med, h_min, g_med) = time_dispatch_loop(client, 10, 15, batch, || {
                mp.clone().launch(&tensors).expect("plane prepared");
            });
            out.push(DispatchComparison {
                label: "plane_shuffle_prepared_launch_uncompiled".into(),
                scope: "Plane".into(),
                shape: [m, n, k],
                launches_per_round: batch,
                host_submit_median_us: h_med,
                host_submit_min_us: h_min,
                gpu_per_launch_median_us: g_med,
                notes: "PlaneShuffle MatmulPrepared::launch (structural)".into(),
            });

            let (h_med, h_min, g_med) = time_dispatch_loop(client, 10, 15, batch, || {
                let bnd = tensors.bind_prepared(&pl).expect("bind");
                let part = bnd.launcher.partitioning_arg();
                unsafe {
                    plane_composition_kernel::launch_prepared_unchecked::<
                        Buffered,
                        StoredTileOperand,
                    >(
                        client,
                        &compiled,
                        grid.cube_count.clone(),
                        width,
                        KernelOperandsLaunch::two_inputs(bnd.lhs, bnd.rhs),
                        ComptimeOptionArgs::None,
                        Buffered::arg::<plane_composition_kernel::E>((bnd.out, Write::Replace)),
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        part,
                        elements,
                    );
                }
            });
            out.push(DispatchComparison {
                label: "plane_shuffle_compiled_prepared_kernel".into(),
                scope: "Plane".into(),
                shape: [m, n, k],
                launches_per_round: batch,
                host_submit_median_us: h_med,
                host_submit_min_us: h_min,
                gpu_per_launch_median_us: g_med,
                notes: "plane_composition_kernel::launch_prepared_unchecked".into(),
            });
        }
    }

    // -----------------------------------------------------------------------
    // 3. HypercubeLastArrival split-K (M=640, N=640, K=4096)
    //    Measures BOTH compiled dispatch AND eliminating the extra `into_zeroed_arg` kernel!
    // -----------------------------------------------------------------------
    {
        let (m, n, k) = (640, 640, 4096);
        let a = upload_transposed_2d(client, m, k, bf16, 31);
        let b = upload_contiguous(client, &[k, n], bf16, 32);
        let c = empty_contiguous_handle(client, &[m, n], bf16);
        let lhs = StoredTensor::plain(PlainTensor::from_handle(a));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(b));
        let base_tensors = MatmulTensors::writing_into(
            client,
            lhs.clone(),
            rhs.clone(),
            PlainTensor::from_handle(c.clone()),
            MatmulRowsKind::Tiled,
        )
        .expect("hc tensors");
        if let Some(ws_bytes) = Matmul::workspace_bytes_for_problem(hw, &base_tensors.problem()) {
            let ws = MatmulWorkspace::allocate(client, ws_bytes);
            let tensors = base_tensors.with_workspace(ws);
            let key = MatmulKey::from_tensors(&tensors);
            let hc_cand = MatmulCandidate::list(hw).into_iter().find(|cand| {
                matches!(
                    cand.settings(),
                    MatmulRoutineSettings::HypercubeLastArrival(_)
                ) && cand.prepare(&key).is_some()
            });
            if let Some(cand) = hc_cand {
                let mp = MatmulPrepared::prepare(hw, &tensors.problem(), cand.settings())
                    .expect("prepare hc");
                let pl = mp.prepared_launch().clone();
                let meta = pl.contract_meta().expect("meta");
                let grid = pl.grid().launch.clone();
                let width = pl.width();
                let elements = meta.kernel_elements;
                let b0 = tensors.bind_prepared(&pl).expect("bind0");
                let merge0 = tensors
                    .bind_last_arrival_prepared(&pl, &b0.launcher)
                    .expect("merge0");
                let part0 = b0.launcher.partitioning_arg();
                let compiled =
                    hypercube_composition_kernel::prepare_unchecked::<Buffered, StoredTileOperand>(
                        client,
                        grid.cube_dim,
                        width,
                        KernelOperandsLaunch::two_inputs(b0.lhs, b0.rhs),
                        ComptimeOptionArgs::None,
                        Buffered::arg::<hypercube_composition_kernel::E>((b0.out, Write::Replace)),
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::Some(merge0.slots.arg()),
                        ComptimeOptionArgs::Some(merge0.arrivals.into_arg()),
                        part0,
                        pl.blueprint().clone(),
                        elements,
                    )
                    .expect("prepare_unchecked hc");

                let batch = 100;
                let (h_med, h_min, g_med) = time_dispatch_loop(client, 5, 15, batch, || {
                    mp.clone().launch(&tensors).expect("hc prepared launch");
                });
                out.push(DispatchComparison {
                    label: "hypercube_splitk_prepared_launch_with_zero_kernel".into(),
                    scope: "Hypercube".into(),
                    shape: [m, n, k],
                    launches_per_round: batch,
                    host_submit_median_us: h_med,
                    host_submit_min_us: h_min,
                    gpu_per_launch_median_us: g_med,
                    notes: format!(
                        "{}: upstream MatmulPrepared::launch calls into_zeroed_arg() -> extra zero_counters kernel every call",
                        cand.name()
                    ),
                });

                // Ensure counters are zeroed once before steady-state self-resetting replay
                let _ = mp.clone().launch(&tensors);
                sync_client(client);

                let (h_med, h_min, g_med) = time_dispatch_loop(client, 5, 15, batch, || {
                    let bnd = tensors.bind_prepared(&pl).expect("bind");
                    let merge = tensors
                        .bind_last_arrival_prepared(&pl, &bnd.launcher)
                        .expect("merge");
                    let part = bnd.launcher.partitioning_arg();
                    unsafe {
                        hypercube_composition_kernel::launch_prepared_unchecked::<
                            Buffered,
                            StoredTileOperand,
                        >(
                            client,
                            &compiled,
                            grid.cube_count.clone(),
                            width,
                            KernelOperandsLaunch::two_inputs(bnd.lhs, bnd.rhs),
                            ComptimeOptionArgs::None,
                            Buffered::arg::<hypercube_composition_kernel::E>((
                                bnd.out,
                                Write::Replace,
                            )),
                            ComptimeOptionArgs::None,
                            ComptimeOptionArgs::None,
                            ComptimeOptionArgs::None,
                            ComptimeOptionArgs::Some(merge.slots.arg()),
                            ComptimeOptionArgs::Some(merge.arrivals.into_arg()),
                            part,
                            elements,
                        );
                    }
                });
                out.push(DispatchComparison {
                    label: "hypercube_splitk_compiled_prezeroed_into_arg".into(),
                    scope: "Hypercube".into(),
                    shape: [m, n, k],
                    launches_per_round: batch,
                    host_submit_median_us: h_med,
                    host_submit_min_us: h_min,
                    gpu_per_launch_median_us: g_med,
                    notes: format!(
                        "{}: compiled PreparedKernel + ArrivalCounters::into_arg() (relies on kernel self-reset; eliminates extra zeroing launch)",
                        cand.name()
                    ),
                });
            }
        }
    }

    let _ = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
    out
}
