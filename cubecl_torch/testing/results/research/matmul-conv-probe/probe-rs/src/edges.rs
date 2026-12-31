//! Edge-case & CUDA graph compatibility probe for CubeK matmul & convolution:
//! 1. Zero-sized dimensions (`M=0`, `N=0`, `K=0`, `B=0` on matmul; `N=0`, `C_in=0`, `C_out=0` on conv)
//! 2. Odd/prime shapes and misaligned buffer byte offsets (`+2` bytes BF16, `+4` bytes F32)
//! 3. Aliasing & overlapping strides (stride-0 broadcast along M/N/K, verifying `make_addressable` allocs)
//! 4. CUDA graph capture & multi-replay (`client.capture` + 5 replays with output cleared between
//!    replays) for `CubeStaged`, `PlaneShuffle`, `UnitRegisters`, `HypercubeLastArrival` (both
//!    default `into_zeroed_arg` AND compiled pre-zeroed `ArrivalCounters::into_arg`), `MatmulSink`,
//!    and `CubeStagedConvCandidate`.

use std::time::Instant;

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, DestinationLaunch, SinkLaunch, StoredTileOperand, Unbound};
use cubecl::zspace::{Shape, Strides, metadata::Metadata};
use cubek_compose::{KernelOperandsLaunch, hypercube_composition_kernel};
use cubek_convolution::kernels::tiled::{ConvTensors, CubeStagedConvCandidate};
use cubek_convolution::launch::ConvolutionArgs;
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeStagedMatmulRoutineSettings, MatmulCandidate, MatmulKey, MatmulPrepared,
    MatmulRoutineSettings, MatmulTensors, MatmulWorkspace, PlaneShuffleMatmulRoutineSettings,
    UnitRegistersMatmulRoutineSettings,
};
use cubek_matmul::{Matmul, MatmulKernel, MatmulStrategy};
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_std::{Hardware, InputBinding};
use serde::Serialize;

use crate::epilogue::{EpilogueMode, FusedEpilogueDestination, FusedEpilogueOperand};
use crate::util::{
    current_stream_allocated_bytes, decode_bytes_f64, empty_contiguous_handle, sync_client,
    upload_contiguous, upload_transposed_2d,
};

#[derive(Debug, Clone, Serialize)]
pub struct EdgeProbeRecord {
    pub category: String,
    pub name: String,
    pub status: String,
    pub extra_alloc_bytes: i64,
    pub details: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CudaGraphRecord {
    pub name: String,
    pub capture_status: String,
    pub capture_ms: f64,
    pub replay_median_us: f64,
    pub replays_verified: usize,
    pub exact_match_all_replays: bool,
    pub mem_delta_bytes: i64,
    pub details: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EdgeAndGraphSuite {
    pub edge_cases: Vec<EdgeProbeRecord>,
    pub cuda_graphs: Vec<CudaGraphRecord>,
}

fn zero_handle(client: &Client, handle: &TensorHandle) {
    let nbytes = handle.shape().num_elements() * handle.dtype.size();
    let zeros = vec![0u8; nbytes];
    client.write(&handle.handle, cubecl::bytes::Bytes::from_bytes_vec(zeros));
}

pub fn run_edge_and_graph_suite(client: &Client, hw: &Hardware) -> EdgeAndGraphSuite {
    let bf16 = ElemType::Float(FloatKind::BF16);
    let f32_e = ElemType::Float(FloatKind::F32);
    let mut edges = Vec::new();
    let mut graphs = Vec::new();

    // =========================================================================
    // 1. Zero-sized dimensions (Matmul & Conv)
    // =========================================================================
    let zero_mm_cases: Vec<(&str, Vec<usize>, Vec<usize>, Vec<usize>)> = vec![
        ("mm_m0", vec![0, 64], vec![64, 64], vec![0, 64]),
        ("mm_n0", vec![64, 64], vec![64, 0], vec![64, 0]),
        ("mm_k0", vec![64, 0], vec![0, 64], vec![64, 64]),
        ("mm_b0", vec![0, 64, 64], vec![0, 64, 64], vec![0, 64, 64]),
    ];
    for (name, sa, sb, sc) in zero_mm_cases {
        eprintln!("[edge] zero_mm {name} (alloc)");
        let a_h = empty_contiguous_handle(client, &sa, bf16);
        let b_h = empty_contiguous_handle(client, &sb, bf16);
        let a = PlainTensor::from_handle(a_h);
        let b = PlainTensor::from_handle(b_h);
        // Pre-fill output with non-zero bytes (0x3f80 -> ~1.0 in bf16) to check if K=0 writes zeros!
        let out_n: usize = sc.iter().product();
        let out_h = if out_n > 0 {
            let init = vec![0x80u8, 0x3fu8].repeat(out_n);
            let h = client.create_from_slice(&init);
            TensorHandle::new_contiguous(Shape::from(sc.clone()), h, bf16)
        } else {
            empty_contiguous_handle(client, &sc, bf16)
        };
        let mm = Matmul::new(MatmulStrategy::Heuristic);
        eprintln!("[edge] zero_mm {name} (exec)");
        let res = mm.execute(
            client,
            StoredTensor::plain(a),
            StoredTensor::plain(b),
            PlainTensor::from_handle(out_h.clone()),
        );
        eprintln!("[edge] zero_mm {name} (sync) res={res:?}");
        sync_client(client);
        let (status, details) = match res {
            Ok(()) => {
                if out_n > 0 {
                    let bytes = client.read_one(out_h.handle.clone()).expect("read k0");
                    let vals = decode_bytes_f64(&bytes, bf16);
                    let all_zero = vals.iter().all(|&v| v == 0.0);
                    (
                        "ok".into(),
                        format!("launched Ok; all_zero={all_zero} sample0={}", vals[0]),
                    )
                } else {
                    ("ok".into(), "empty output Ok".into())
                }
            }
            Err(e) => ("declined".into(), format!("{e}")),
        };
        edges.push(EdgeProbeRecord {
            category: "zero_sized_matmul".into(),
            name: name.into(),
            status,
            extra_alloc_bytes: 0,
            details,
        });
    }

    // Zero-sized conv cases
    let zero_conv_cases: Vec<(&str, usize, usize, usize)> = vec![
        ("conv_n0", 0, 16, 16),
        ("conv_cin0", 1, 0, 16),
        ("conv_cout0", 1, 16, 0),
    ];
    let dtypes_bf16 = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: bf16,
        rhs: bf16,
        out: bf16,
    });
    let conv_args = ConvolutionArgs {
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
    };
    let conv_cands = CubeStagedConvCandidate::list(hw);
    for (name, nn, ci, co) in zero_conv_cases {
        eprintln!("[edge] zero_conv {name}");
        let x = empty_contiguous_handle(client, &[nn, 8, 8, ci], bf16);
        let w = empty_contiguous_handle(client, &[co, 3, 3, ci], bf16);
        let o = empty_contiguous_handle(client, &[nn, 8, 8, co], bf16);
        let admit = ConvTensors::forward(
            client,
            InputBinding::new(x.binding(), bf16),
            InputBinding::new(w.binding(), bf16),
            None,
            o.clone().binding(),
            &conv_args.windows(),
            dtypes_bf16.clone(),
        );
        let (status, details) = match admit {
            Ok(ct) => {
                let is_empty = ct.is_empty();
                let lr = conv_cands[0].launch(ct);
                (
                    if lr.is_ok() { "ok" } else { "declined" }.into(),
                    format!("is_empty={is_empty}, launch={lr:?}"),
                )
            }
            Err(e) => ("admit_declined".into(), format!("{e}")),
        };
        edges.push(EdgeProbeRecord {
            category: "zero_sized_conv".into(),
            name: name.into(),
            status,
            extra_alloc_bytes: 0,
            details,
        });
    }

    // =========================================================================
    // 2. Odd/prime shapes & misaligned buffer byte offsets
    // =========================================================================
    {
        let (m, n, k) = (13, 19, 37);
        let a = upload_contiguous(client, &[m, k], bf16, 701);
        let b = upload_contiguous(client, &[k, n], bf16, 702);
        let c = empty_contiguous_handle(client, &[m, n], bf16);
        let res = Matmul::new(MatmulStrategy::Heuristic).execute(
            client,
            StoredTensor::plain(PlainTensor::from_handle(a)),
            StoredTensor::plain(PlainTensor::from_handle(b)),
            PlainTensor::from_handle(c.clone()),
        );
        sync_client(client);
        let details = match &res {
            Ok(()) => {
                let bytes = client.read_one(c.handle.clone()).expect("read prime");
                let got = decode_bytes_f64(&bytes, bf16);
                let mut max_err = 0.0f64;
                for r in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0f64;
                        for kk in 0..k {
                            acc += crate::util::det_stored_f64(701, r * k + kk, bf16)
                                * crate::util::det_stored_f64(702, kk * n + col, bf16);
                        }
                        max_err = max_err.max((got[r * n + col] - acc).abs());
                    }
                }
                format!("prime (13,19,37) bf16 max_abs_err={max_err:.6}")
            }
            Err(e) => format!("{e}"),
        };
        edges.push(EdgeProbeRecord {
            category: "alignment_and_odd".into(),
            name: "prime_13x19x37_bf16".into(),
            status: if res.is_ok() { "ok" } else { "err" }.into(),
            extra_alloc_bytes: 0,
            details,
        });
    }

    // Misaligned buffer start offset (+2 bytes for BF16 = 1 element offset, +4 bytes for F32)
    for (name, elem, offset_bytes) in [
        ("misaligned_offset_2b_bf16", bf16, 2u64),
        ("misaligned_offset_4b_f32", f32_e, 4u64),
    ] {
        let (m, n, k) = (128, 128, 128);
        let total = m * k + 8;
        let raw_a = client.create_from_slice(&crate::util::make_host_bytes(total, elem, 711));
        let shifted_a = raw_a.offset_start(offset_bytes);
        let a_h = TensorHandle::new_contiguous(Shape::from(vec![m, k]), shifted_a, elem);
        let b_h = upload_contiguous(client, &[k, n], elem, 712);
        let c_h = empty_contiguous_handle(client, &[m, n], elem);
        let mem0 = current_stream_allocated_bytes(client);
        let res = Matmul::new(MatmulStrategy::Specific(MatmulKernel::CubeStaged)).execute(
            client,
            StoredTensor::plain(PlainTensor::from_handle(a_h)),
            StoredTensor::plain(PlainTensor::from_handle(b_h)),
            PlainTensor::from_handle(c_h),
        );
        sync_client(client);
        let mem1 = current_stream_allocated_bytes(client);
        edges.push(EdgeProbeRecord {
            category: "alignment_and_odd".into(),
            name: name.into(),
            status: if res.is_ok() { "ok" } else { "declined" }.into(),
            extra_alloc_bytes: (mem1 as i64) - (mem0 as i64),
            details: format!("CubeStaged result={res:?}"),
        });
    }

    // =========================================================================
    // 3. Aliasing & overlapping strides (stride-0 broadcast along M/K)
    // =========================================================================
    {
        let (m, n, k) = (128, 128, 128);
        // Stride-0 broadcast along M: backing [1, k], viewed as [m, k] with strides [0, 1]
        let raw_row = client.create_from_slice(&crate::util::make_host_bytes(k, bf16, 721));
        let a_bcast_m = TensorHandle::from_metadata(
            raw_row,
            Metadata::new(Shape::from(vec![m, k]), Strides::from(vec![0, 1])),
            bf16,
        );
        let b_h = upload_contiguous(client, &[k, n], bf16, 722);
        let c_h = empty_contiguous_handle(client, &[m, n], bf16);
        let mem0 = current_stream_allocated_bytes(client);
        let tensors_res = MatmulTensors::writing_into(
            client,
            StoredTensor::plain(PlainTensor::from_handle(a_bcast_m)),
            StoredTensor::plain(PlainTensor::from_handle(b_h)),
            PlainTensor::from_handle(c_h.clone()),
            MatmulRowsKind::Tiled,
        );
        let mem1 = current_stream_allocated_bytes(client);
        let exec_res = tensors_res
            .as_ref()
            .map_err(|e| format!("admit: {e}"))
            .and_then(|t| {
                Matmul::new(MatmulStrategy::Heuristic)
                    .execute_tensors(t)
                    .map_err(|e| format!("exec: {e}"))
            });
        sync_client(client);
        edges.push(EdgeProbeRecord {
            category: "aliasing_and_strides".into(),
            name: "stride0_broadcast_along_m".into(),
            status: if exec_res.is_ok() { "ok" } else { "err" }.into(),
            extra_alloc_bytes: (mem1 as i64) - (mem0 as i64),
            details: format!(
                "admit_alloc={}B (expected ~{}B if make_addressable copied), exec={exec_res:?}",
                (mem1 as i64) - (mem0 as i64),
                m * k * 2
            ),
        });
    }

    // Non-overlapping strided view (stride 2 on cols) — should NOT allocate copy!
    {
        let (m, n, k) = (64, 64, 64);
        let raw_a = client.create_from_slice(&crate::util::make_host_bytes(m * k * 2, bf16, 731));
        let a_strided = TensorHandle::from_metadata(
            raw_a,
            Metadata::new(Shape::from(vec![m, k]), Strides::from(vec![k * 2, 2])),
            bf16,
        );
        let b_h = upload_contiguous(client, &[k, n], bf16, 732);
        let c_h = empty_contiguous_handle(client, &[m, n], bf16);
        let mem0 = current_stream_allocated_bytes(client);
        let tensors_res = MatmulTensors::writing_into(
            client,
            StoredTensor::plain(PlainTensor::from_handle(a_strided)),
            StoredTensor::plain(PlainTensor::from_handle(b_h)),
            PlainTensor::from_handle(c_h),
            MatmulRowsKind::Tiled,
        );
        let mem1 = current_stream_allocated_bytes(client);
        let exec_res = tensors_res
            .as_ref()
            .map_err(|e| format!("admit: {e}"))
            .and_then(|t| {
                Matmul::new(MatmulStrategy::Heuristic)
                    .execute_tensors(t)
                    .map_err(|e| format!("exec: {e}"))
            });
        sync_client(client);
        edges.push(EdgeProbeRecord {
            category: "aliasing_and_strides".into(),
            name: "nonoverlapping_stride2_view".into(),
            status: if exec_res.is_ok() { "ok" } else { "err" }.into(),
            extra_alloc_bytes: (mem1 as i64) - (mem0 as i64),
            details: format!(
                "admit_alloc={}B (0B means zero-copy), exec={exec_res:?}",
                (mem1 as i64) - (mem0 as i64)
            ),
        });
    }

    // =========================================================================
    // 4. CUDA Graph capture & multi-replay verification
    // =========================================================================
    let test_graph = |name: &str,
                      out_h: &TensorHandle,
                      mut run_fn: Box<dyn FnMut()>,
                      details: String|
     -> CudaGraphRecord {
        eprintln!("[graph] starting {name} ...");
        // Warmup outside capture so compilation/caches are populated
        run_fn();
        sync_client(client);
        let expected_bytes = client
            .read_one(out_h.handle.clone())
            .expect("read expected");

        zero_handle(client, out_h);
        sync_client(client);
        let mem0 = current_stream_allocated_bytes(client);
        let t_cap = Instant::now();
        eprintln!("[graph] capturing {name} ...");
        let cap_res = client.capture(|| {
            run_fn();
        });
        eprintln!("[graph] captured {name} ok={}", cap_res.is_ok());
        let capture_ms = t_cap.elapsed().as_secs_f64() * 1e3;
        let mem1 = current_stream_allocated_bytes(client);

        match cap_res {
            Ok((graph, ())) => {
                let mut exact_all = true;
                let mut replay_us_list = Vec::new();
                for _ in 0..5 {
                    zero_handle(client, out_h);
                    sync_client(client);
                    let win = client.profile_start().expect("profile_start");
                    unsafe { graph.replay() }.expect("graph replay");
                    let prof = client.profile_end(win).expect("profile_end");
                    let ticks = cubecl::future::block_on(prof.resolve()).expect("ticks");
                    replay_us_list.push(ticks.duration().as_secs_f64() * 1e6);
                    let got_bytes = client.read_one(out_h.handle.clone()).expect("read replay");
                    if &*got_bytes != &*expected_bytes {
                        exact_all = false;
                    }
                }
                drop(graph);
                replay_us_list.sort_by(|a, b| a.total_cmp(b));
                CudaGraphRecord {
                    name: name.into(),
                    capture_status: "ok".into(),
                    capture_ms,
                    replay_median_us: replay_us_list[replay_us_list.len() / 2],
                    replays_verified: 5,
                    exact_match_all_replays: exact_all,
                    mem_delta_bytes: (mem1 as i64) - (mem0 as i64),
                    details,
                }
            }
            Err(e) => CudaGraphRecord {
                name: name.into(),
                capture_status: format!("capture_err: {e:?}"),
                capture_ms,
                replay_median_us: 0.0,
                replays_verified: 0,
                exact_match_all_replays: false,
                mem_delta_bytes: (mem1 as i64) - (mem0 as i64),
                details,
            },
        }
    };

    // 4a. CubeStaged
    {
        let (m, n, k) = (512, 512, 512);
        let a = upload_contiguous(client, &[m, k], bf16, 801);
        let b = upload_transposed_2d(client, k, n, bf16, 802);
        let c = empty_contiguous_handle(client, &[m, n], bf16);
        let tensors = MatmulTensors::writing_into(
            client,
            StoredTensor::plain(PlainTensor::from_handle(a)),
            StoredTensor::plain(PlainTensor::from_handle(b)),
            PlainTensor::from_handle(c.clone()),
            MatmulRowsKind::Tiled,
        )
        .expect("cs tensors");
        let mp = MatmulPrepared::prepare(
            hw,
            &tensors.problem(),
            MatmulRoutineSettings::CubeStaged(CubeStagedMatmulRoutineSettings::DEFAULT),
        )
        .expect("cs prep");
        graphs.push(test_graph(
            "matmul_cube_staged",
            &c,
            Box::new(move || mp.clone().launch(&tensors).expect("cs")),
            "CubeStagedMatmulRoutineSettings::DEFAULT".into(),
        ));
    }

    // 4b. PlaneShuffle (FewRows)
    {
        let (m, n, k) = (1, 2048, 1024);
        let a = upload_contiguous(client, &[m, k], bf16, 811);
        let b = upload_transposed_2d(client, k, n, bf16, 812);
        let c = empty_contiguous_handle(client, &[m, n], bf16);
        let tensors = MatmulTensors::writing_into(
            client,
            StoredTensor::plain(PlainTensor::from_handle(a)),
            StoredTensor::plain(PlainTensor::from_handle(b)),
            PlainTensor::from_handle(c.clone()),
            MatmulRowsKind::Whole,
        )
        .expect("ps tensors");
        let mp = MatmulPrepared::prepare(
            hw,
            &tensors.problem(),
            MatmulRoutineSettings::PlaneShuffle(PlaneShuffleMatmulRoutineSettings::DEFAULT),
        )
        .expect("ps prep");
        graphs.push(test_graph(
            "matmul_plane_shuffle",
            &c,
            Box::new(move || mp.clone().launch(&tensors).expect("ps")),
            "PlaneShuffleMatmulRoutineSettings::default()".into(),
        ));
    }

    // 4c. UnitRegisters
    {
        let (m, n, k) = (128, 128, 128);
        let a = upload_contiguous(client, &[m, k], bf16, 821);
        let b = upload_contiguous(client, &[k, n], bf16, 822);
        let c = empty_contiguous_handle(client, &[m, n], bf16);
        let tensors = MatmulTensors::writing_into(
            client,
            StoredTensor::plain(PlainTensor::from_handle(a)),
            StoredTensor::plain(PlainTensor::from_handle(b)),
            PlainTensor::from_handle(c.clone()),
            MatmulRowsKind::Tiled,
        )
        .expect("ur tensors");
        let mp = MatmulPrepared::prepare(
            hw,
            &tensors.problem(),
            MatmulRoutineSettings::UnitRegisters(UnitRegistersMatmulRoutineSettings::DEFAULT),
        )
        .expect("ur prep");
        graphs.push(test_graph(
            "matmul_unit_registers",
            &c,
            Box::new(move || mp.clone().launch(&tensors).expect("ur")),
            "UnitRegistersMatmulRoutineSettings::DEFAULT".into(),
        ));
    }

    // 4d. HypercubeLastArrival (split-K): both default into_zeroed_arg AND compiled self-resetting into_arg!
    {
        let (m, n, k) = (640, 640, 4096);
        let a = upload_transposed_2d(client, m, k, bf16, 831);
        let b = upload_contiguous(client, &[k, n], bf16, 832);
        let c = empty_contiguous_handle(client, &[m, n], bf16);
        let base_t = MatmulTensors::writing_into(
            client,
            StoredTensor::plain(PlainTensor::from_handle(a)),
            StoredTensor::plain(PlainTensor::from_handle(b)),
            PlainTensor::from_handle(c.clone()),
            MatmulRowsKind::Tiled,
        )
        .expect("hc tensors");
        if let Some(wb) = Matmul::workspace_bytes_for_problem(hw, &base_t.problem()) {
            let ws = MatmulWorkspace::allocate(client, wb);
            let tensors = base_t.with_workspace(ws);
            let key = MatmulKey::from_tensors(&tensors);
            if let Some(cand) = MatmulCandidate::list(hw).into_iter().find(|cand| {
                matches!(
                    cand.settings(),
                    MatmulRoutineSettings::HypercubeLastArrival(_)
                ) && cand.prepare(&key).is_some()
            }) {
                let mp = MatmulPrepared::prepare(hw, &tensors.problem(), cand.settings())
                    .expect("hc prep");
                let tensors_clone = tensors.clone();
                let mp_clone = mp.clone();
                graphs.push(test_graph(
                    "matmul_hypercube_splitk_default",
                    &c,
                    Box::new(move || mp_clone.clone().launch(&tensors_clone).expect("hc")),
                    format!("{} (default into_zeroed_arg)", cand.name()),
                ));

                // Now test compiled PreparedKernel with ArrivalCounters::into_arg() (self-resetting!)
                let pl = mp.prepared_launch().clone();
                let meta = pl.contract_meta().expect("meta");
                let grid = pl.grid().launch.clone();
                let width = pl.width();
                let elements = meta.kernel_elements;
                let b0 = tensors.bind_prepared(&pl).expect("b0");
                let m0 = tensors
                    .bind_last_arrival_prepared(&pl, &b0.launcher)
                    .expect("m0");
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
                        ComptimeOptionArgs::Some(m0.slots.arg()),
                        ComptimeOptionArgs::Some(m0.arrivals.into_arg()),
                        b0.launcher.partitioning_arg(),
                        pl.blueprint().clone(),
                        elements,
                    )
                    .expect("hc compile");
                // Ensure counters zeroed before capture
                mp.launch(&tensors).expect("zero once");
                sync_client(client);
                let client_c = client.clone();
                let cand_nm = cand.name();
                graphs.push(test_graph(
                    "matmul_hypercube_splitk_compiled_selfreset",
                    &c,
                    Box::new(move || {
                        let bnd = tensors.bind_prepared(&pl).expect("bnd");
                        let mrg = tensors
                            .bind_last_arrival_prepared(&pl, &bnd.launcher)
                            .expect("mrg");
                        unsafe {
                            hypercube_composition_kernel::launch_prepared_unchecked::<
                                Buffered,
                                StoredTileOperand,
                            >(
                                &client_c,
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
                                ComptimeOptionArgs::Some(mrg.slots.arg()),
                                ComptimeOptionArgs::Some(mrg.arrivals.into_arg()),
                                bnd.launcher.partitioning_arg(),
                                elements,
                            );
                        }
                    }),
                    format!(
                        "{cand_nm} (compiled PreparedKernel + ArrivalCounters::into_arg self-reset)"
                    ),
                ));
            }
        }
    }

    // 4e. MatmulSink fused epilogue (`bias_silu`)
    {
        let (m, n, k) = (512, 640, 640);
        let a = upload_contiguous(client, &[m, k], bf16, 841);
        let b = upload_transposed_2d(client, k, n, bf16, 842);
        let bias = upload_contiguous(client, &[n], bf16, 843);
        let res_t = upload_contiguous(client, &[m, n], bf16, 844);
        let out = empty_contiguous_handle(client, &[m, n], bf16);
        let lhs = StoredTensor::plain(PlainTensor::from_handle(a));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(b));
        let cand = MatmulCandidate::list(hw)
            .into_iter()
            .find(|c| c.name().starts_with("cube-staged") && !c.settings().uses_workspace())
            .expect("cube-staged cand");
        let client_c = client.clone();
        let out_c = out.clone();
        graphs.push(test_graph(
            "matmul_sink_fused_bias_silu",
            &out,
            Box::new(move || {
                let st = MatmulTensors::sink_written_in(
                    &client_c,
                    lhs.clone(),
                    rhs.clone(),
                    bf16,
                    MatmulRowsKind::Tiled,
                )
                .expect("sink tensors");
                let sink = cand.prepare_sink(st).expect("prep sink");
                sink.launch::<FusedEpilogueDestination>(|unbound: Unbound| {
                    let shape = unbound.geometry.shape().iter().map(|&v| v as u32).collect();
                    let strides = unbound
                        .geometry
                        .strides()
                        .iter()
                        .map(|&v| v as u32)
                        .collect();
                    FusedEpilogueOperand {
                        out: unsafe {
                            TensorArg::from_raw_parts(
                                out_c.handle.clone(),
                                Strides::from(vec![n, 1]),
                                Shape::from(vec![m, n]),
                            )
                        },
                        bias: unsafe {
                            TensorArg::from_raw_parts(
                                bias.handle.clone(),
                                Strides::from(vec![1]),
                                Shape::from(vec![n]),
                            )
                        },
                        residual: unsafe {
                            TensorArg::from_raw_parts(
                                res_t.handle.clone(),
                                Strides::from(vec![n, 1]),
                                Shape::from(vec![m, n]),
                            )
                        },
                        cols: n as u32,
                        shape,
                        strides,
                        spec: unbound.spec,
                        mode: EpilogueMode::BiasSilu.as_u32(),
                        out_is_bf16_round: true,
                    }
                });
            }),
            "MatmulSink with FusedEpilogueDestination (bias_silu)".into(),
        ));
    }

    // 4f. CubeStagedConvCandidate
    {
        let x = upload_contiguous(client, &[1, 32, 32, 128], bf16, 851);
        let w = upload_contiguous(client, &[128, 3, 3, 128], bf16, 852);
        let b = upload_contiguous(client, &[128], bf16, 853);
        let o = empty_contiguous_handle(client, &[1, 32, 32, 128], bf16);
        let ct = ConvTensors::forward(
            client,
            InputBinding::new(x.binding(), bf16),
            InputBinding::new(w.binding(), bf16),
            Some(InputBinding::new(b.binding(), bf16)),
            o.clone().binding(),
            &conv_args.windows(),
            dtypes_bf16.clone(),
        )
        .expect("conv graph tensors");
        let cand = conv_cands[0].clone();
        let nm = format!("{}", cand.settings());
        graphs.push(test_graph(
            "conv_cube_staged_nhwc",
            &o,
            Box::new(move || cand.launch(ct.clone()).expect("conv")),
            format!("CubeStagedConvCandidate ({nm}) with bias"),
        ));
    }

    EdgeAndGraphSuite {
        edge_cases: edges,
        cuda_graphs: graphs,
    }
}

fn row_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1].max(1);
    }
    s
}
