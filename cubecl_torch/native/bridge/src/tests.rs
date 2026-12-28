//! Unit and GPU tests for the bridge prepared-handle table and ABI enforcement.

use crate::cache::{PreparedEntry, PreparedReduceEntry, PreparedTable};
use crate::composed;
use crate::composed_ffi::parsed_composed;
use crate::device::{bridge_init, device};
use crate::ffi::{BRIDGE_ERR_STALE_HANDLE, bridge_last_error};
use crate::fused;
use crate::prepared_ffi::{bridge_launch_prepared, bridge_release_prepared};
use cubecl::FpCompilation;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubek_reduce::ReduceOperation;
use cubek_reduce::compose::ComposeCandidate;
use cubek_reduce::kernels::{ReduceCandidate, ReduceElements, ReduceTensors};
use cubek_std::Hardware;
use serde_json::json;
use std::collections::HashSet;
use std::ffi::CStr;
use std::sync::{Arc, Barrier};

fn test_client() -> Client {
    assert_eq!(bridge_init(0), 0);
    device(0).expect("bridged device 0").client.clone()
}

fn dummy_reduce_entry(client: &Client) -> PreparedEntry {
    let hw = Hardware::from_client(client);
    let shape = [4usize, 64];
    let out_shape = [4usize, 1];
    let f32_e = ElemType::Float(FloatKind::F32);
    let elements = ReduceElements {
        input: f32_e,
        accumulator: f32_e,
        out: f32_e,
    };
    let cand = ReduceCandidate::list(&hw)
        .into_iter()
        .find(|c| c.name().starts_with("unit-direct-reduce"))
        .expect("unit-direct-reduce candidate");
    let x = client.empty(4 * 64 * 4);
    let y = client.empty(4 * 4);
    let tensors = ReduceTensors::new(
        client,
        unsafe { TensorBinding::from_raw_parts(x, [64, 1].into(), shape.into()) },
        unsafe { TensorBinding::from_raw_parts(y, [1, 1].into(), out_shape.into()) },
        1,
        ReduceOperation::Sum,
        elements,
    )
    .expect("ReduceTensors::new");
    let launcher = cand.prepare_launch(&tensors).expect("prepare_launch");
    PreparedEntry::Reduce(PreparedReduceEntry {
        launcher,
        fp: FpCompilation::default(),
        min_input_bytes: 4 * 64 * 4,
        min_out_bytes: 4 * 4,
        requires_workspace: false,
    })
}

#[test]
fn prepared_table_fifo_eviction_monotonic_ids_and_active_arc_survival() {
    let client = test_client();
    let cap = 4usize;
    let table = PreparedTable::new(cap);
    assert_eq!(table.len(), 0);
    assert!(table.get(0).is_none());

    let mut ids = Vec::new();
    for _ in 0..cap {
        ids.push(table.insert(dummy_reduce_entry(&client)));
    }
    assert_eq!(table.len(), cap);
    // Strictly monotonic, non-zero, unique IDs.
    let unique: HashSet<u64> = ids.iter().copied().collect();
    assert_eq!(unique.len(), cap);
    assert!(ids.windows(2).all(|w| w[0] > 0 && w[1] > w[0]));

    // Hold an Arc simulating an in-flight launch on the oldest handle.
    let inflight = table.get(ids[0]).expect("oldest handle present");
    let evicted_id = ids[0];

    // Inserting a 5th entry must evict the oldest handle from the table,
    // while `inflight` stays valid and keeps its Arc alive.
    let id5 = table.insert(dummy_reduce_entry(&client));
    assert_eq!(table.len(), cap);
    assert!(id5 > *ids.last().unwrap());
    assert!(table.get(evicted_id).is_none(), "oldest handle evicted");
    assert!(table.get(id5).is_some());
    assert_eq!(Arc::strong_count(&inflight), 1);
    drop(inflight);

    // Explicit release is idempotent and never reuses released IDs.
    assert!(table.remove(ids[1]));
    assert!(!table.remove(ids[1]));
    assert!(table.get(ids[1]).is_none());
    let id6 = table.insert(dummy_reduce_entry(&client));
    assert!(id6 > id5);
}

#[test]
fn prepared_table_concurrent_eviction_during_active_reads() {
    let client = test_client();
    let table = Arc::new(PreparedTable::new(8));
    let initial: Vec<u64> = (0..8)
        .map(|_| table.insert(dummy_reduce_entry(&client)))
        .collect();
    let start = Arc::new(Barrier::new(5));

    let mut threads = Vec::new();
    // 4 concurrent readers resolving & holding Arcs while a writer churns/evicts.
    for t in 0..4 {
        let table = Arc::clone(&table);
        let start = Arc::clone(&start);
        let initial = initial.clone();
        threads.push(std::thread::spawn(move || {
            start.wait();
            let mut hits = 0usize;
            for iter in 0..200 {
                let id = initial[(iter + t) % initial.len()];
                if let Some(arc) = table.get(id) {
                    hits += 1;
                    // Simulate holding entry across launch.
                    std::hint::black_box(&*arc);
                }
            }
            hits
        }));
    }
    // 1 writer evicting and releasing concurrently.
    let writer = {
        let table = Arc::clone(&table);
        let start = Arc::clone(&start);
        std::thread::spawn(move || {
            start.wait();
            for _ in 0..24 {
                let id = table.insert(dummy_reduce_entry(&client));
                if id.is_multiple_of(3) {
                    let _ = table.remove(id);
                }
            }
        })
    };
    writer.join().expect("writer thread");
    for th in threads {
        let _ = th.join().expect("reader thread");
    }
    assert!(table.len() <= 8);
}

#[test]
fn bridge_launch_prepared_returns_stale_handle_pre_enqueue() {
    // Initialize device 0 without installing allocator/stream: stale handle
    // check MUST fire before stream binding or allocator access.
    assert_eq!(bridge_init(0), 0);
    let code = unsafe {
        bridge_launch_prepared(
            0,
            0,
            999_999_999,
            std::ptr::null(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(code, BRIDGE_ERR_STALE_HANDLE);
    let msg = unsafe { CStr::from_ptr(bridge_last_error()) }
        .to_str()
        .unwrap_or("");
    assert!(msg.contains("not present"), "unexpected error: {msg}");
    // Releasing an unknown handle is idempotent.
    assert_eq!(bridge_release_prepared(0, 999_999_999), 0);
}

#[test]
fn prepared_composed_welford_and_fused_match_unprepared_and_enforce_abi() {
    let client = test_client();
    let hw = Hardware::from_client(&client);
    let f32_e = ElemType::Float(FloatKind::F32);

    // 1. Real recorded dynamic-M Welford LayerNorm descriptor (with eps scalar slot 1).
    let welford_desc = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "scalar", "slot": 0},
        "outer": {"op": "scalar", "slot": 0},
        "reduction_extent": {"op": "constant", "value": 256},
        "scalars": [
            {"id": 0, "name": "s0", "dtype": "int64", "positive": true},
            {"id": 1, "name": "eps", "dtype": "float64", "positive": false}
        ],
        "buffers": [
            {
                "dtype": "float32", "access": "read",
                "size": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 256}],
                "stride": [{"op": "constant", "value": 256}, {"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            },
            {
                "dtype": "float32", "access": "write",
                "size": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 256}],
                "stride": [{"op": "constant", "value": 256}, {"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            },
            {
                "dtype": "float32", "access": "write",
                "size": [{"op": "scalar", "slot": 0}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            }
        ],
        "ops": [
            {
                "id": "x", "op": "load", "args": [], "buffer": 0,
                "dtype": "float32", "semantic_dtype": "float32",
                "index": {
                    "op": "add",
                    "args": [
                        {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 256}]},
                        {"op": "reduction"}
                    ]
                }
            },
            {
                "id": "w", "op": "reduction", "reduction_type": "welford_reduce",
                "dtype": "float32", "semantic_dtype": "float32",
                "source_dtype": "float32", "accumulator_dtype": "float32",
                "args": ["x"]
            },
            {"id": "mean", "op": "reduction_component", "index": 0, "dtype": "float32", "semantic_dtype": "float32", "args": ["w"]},
            {"id": "m2", "op": "reduction_component", "index": 1, "dtype": "float32", "semantic_dtype": "float32", "args": ["w"]},
            {"id": "inv_n", "op": "constant", "value": 1.0 / 256.0, "dtype": "float32", "semantic_dtype": "float32", "args": []},
            {"id": "var", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["m2", "inv_n"]},
            {"id": "eps64", "op": "scalar_value", "slot": 1, "dtype": "float64", "semantic_dtype": "float64", "args": []},
            {"id": "eps32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["eps64"]},
            {"id": "var_eps", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["var", "eps32"]},
            {"id": "rstd", "op": "rsqrt", "dtype": "float32", "semantic_dtype": "float32", "args": ["var_eps"]},
            {
                "id": "st_mean", "op": "store", "buffer": 2, "iteration_scope": "outer",
                "dtype": "float32", "semantic_dtype": "float32",
                "index": {"op": "linear"}, "args": ["mean"]
            },
            {"id": "centered", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "mean"]},
            {"id": "y", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["centered", "rstd"]},
            {
                "id": "st_y", "op": "store", "buffer": 1, "iteration_scope": "reduction",
                "dtype": "float32", "semantic_dtype": "float32",
                "index": {
                    "op": "add",
                    "args": [
                        {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 256}]},
                        {"op": "reduction"}
                    ]
                },
                "args": ["y"]
            }
        ]
    });

    let layout_for = |m: usize| {
        json!({
            "outer": {"dims": [m], "strides": [256]},
            "reduction": {"dims": [256], "strides": [1]}
        })
    };
    let desc_str = welford_desc.to_string();
    let parsed16 = parsed_composed(&desc_str, &layout_for(16).to_string()).unwrap();
    let parsed37 = parsed_composed(&desc_str, &layout_for(37).to_string()).unwrap();
    // Verify semantic Arc reuse across unseen dynamic M layouts!
    assert!(
        Arc::ptr_eq(&parsed16.body.semantic, &parsed37.body.semantic),
        "different dynamic M layouts must share immutable ComposedSemantic Arc"
    );

    let selected = ComposeCandidate::select_by_rule(&hw, &parsed16.body.problem())
        .expect("selected candidate");
    let cand = ComposeCandidate::list(&hw)
        .into_iter()
        .find(|c| c.name() == selected)
        .expect("candidate exists");

    let init_x = client.empty(16 * 256 * 4);
    let init_y = client.empty(16 * 256 * 4);
    let init_m = client.empty(16 * 4);
    let init_bufs = vec![
        (init_x, f32_e, 16 * 256),
        (init_y, f32_e, 16 * 256),
        (init_m, f32_e, 16),
    ];
    let eps_bits = (1e-5_f64).to_bits() as i64;
    let prepared = composed::prepare_with_aligns(
        &client,
        &cand,
        &parsed16.body,
        &init_bufs,
        &[16, 16, 16],
        &[16, eps_bits],
        false,
    )
    .expect("prepare_with_aligns succeeds");

    // Launch across varying rows AND varying runtime eps scalar; verify bit-for-bit match!
    for (rows, eps) in [(16usize, 1e-5_f64), (37usize, 1e-3_f64)] {
        let eps_i64 = eps.to_bits() as i64;
        let data: Vec<f32> = (0..rows * 256)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.25)
            .collect();
        let x_prep = client.create_from_slice(f32::as_bytes(&data));
        let y_prep = client.empty(rows * 256 * 4);
        let m_prep = client.empty(rows * 4);
        let prep_bufs = vec![
            (x_prep, f32_e, rows * 256),
            (y_prep.clone(), f32_e, rows * 256),
            (m_prep.clone(), f32_e, rows),
        ];
        prepared
            .launch(&client, &prep_bufs, &[16, 16, 16], &[rows as i64, eps_i64])
            .expect("prepared launch succeeds");
        let got_y = f32::from_bytes(&client.read_one(y_prep).unwrap()).to_vec();
        let got_m = f32::from_bytes(&client.read_one(m_prep).unwrap()).to_vec();

        let parsed_ref = parsed_composed(&desc_str, &layout_for(rows).to_string()).unwrap();
        let x_ref = client.create_from_slice(f32::as_bytes(&data));
        let y_ref = client.empty(rows * 256 * 4);
        let m_ref = client.empty(rows * 4);
        let ref_bufs = vec![
            (x_ref, f32_e, rows * 256),
            (y_ref.clone(), f32_e, rows * 256),
            (m_ref.clone(), f32_e, rows),
        ];
        composed::launch_with_aligns(
            &client,
            &cand,
            &parsed_ref.body,
            &ref_bufs,
            &[16, 16, 16],
            &[rows as i64, eps_i64],
        )
        .expect("unprepared launch succeeds");
        let ref_y = f32::from_bytes(&client.read_one(y_ref).unwrap()).to_vec();
        let ref_m = f32::from_bytes(&client.read_one(m_ref).unwrap()).to_vec();
        assert_eq!(
            got_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Welford composed y mismatch for rows={rows}, eps={eps}"
        );
        assert_eq!(
            got_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Welford composed mean mismatch for rows={rows}, eps={eps}"
        );
    }

    // ABI enforcement: lowered pointer alignment (4 B into 16 B vec4 prepared entry),
    // `has_outer_rows` flip (M=1 into M>1 prepared entry), and `static_sizes=true`
    // changed rows must all be refused pre-enqueue.
    let bad_bufs = vec![
        (client.empty(16 * 256 * 4), f32_e, 16 * 256),
        (client.empty(16 * 256 * 4), f32_e, 16 * 256),
        (client.empty(16 * 4), f32_e, 16),
    ];
    let err = prepared
        .launch(&client, &bad_bufs, &[4, 16, 16], &[16, eps_bits])
        .expect_err("misaligned buffer into vec4 prepared entry must be refused");
    assert!(err.contains("alignment"), "unexpected error: {err}");

    let err_m1 = prepared
        .launch(&client, &bad_bufs, &[16, 16, 16], &[1, eps_bits])
        .expect_err("has_outer_rows flip (M=1 into M>1) must be refused");
    assert!(
        err_m1.contains("has_outer_rows"),
        "unexpected error: {err_m1}"
    );

    let undersized_bufs = vec![
        (bad_bufs[0].0.clone(), ElemType::Float(FloatKind::F32), 512),
        bad_bufs[1].clone(),
        bad_bufs[2].clone(),
    ];
    let err_small = prepared
        .launch(&client, &undersized_bufs, &[16, 16, 16], &[16, eps_bits])
        .expect_err("undersized buffer at prepared rows must be refused");
    assert!(
        err_small.contains("too small"),
        "unexpected error: {err_small}"
    );

    let err_small_dyn = prepared
        .launch(&client, &bad_bufs, &[16, 16, 16], &[37, eps_bits])
        .expect_err("undersized buffer at larger dynamic rows must be refused");
    assert!(
        err_small_dyn.contains("too small"),
        "unexpected error: {err_small_dyn}"
    );

    let prepared_static = composed::prepare_with_aligns(
        &client,
        &cand,
        &parsed16.body,
        &bad_bufs,
        &[16, 16, 16],
        &[16, eps_bits],
        true,
    )
    .expect("static prepare_with_aligns succeeds");
    let err_static = prepared_static
        .launch(&client, &bad_bufs, &[16, 16, 16], &[32, eps_bits])
        .expect_err("static_sizes prepared entry must refuse changed rows");
    assert!(
        err_static.contains("static_sizes"),
        "unexpected error: {err_static}"
    );

    // 2. Recorded fused prologue+epilogue reduction with an aliased buffer
    //    (buffer 2 read in prologue AND read in epilogue -> BufferArg::alias)
    //    matches unprepared bit-for-bit and refuses undersized buffers.
    let fused_desc = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": 8},
        "outer": {"op": "constant", "value": 8},
        "reduction_extent": {"op": "constant", "value": 128},
        "scalars": [],
        "buffers": [
            {
                "dtype": "float32", "access": "read",
                "size": [{"op": "constant", "value": 8}, {"op": "constant", "value": 128}],
                "stride": [{"op": "constant", "value": 128}, {"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            },
            {
                "dtype": "float32", "access": "read",
                "size": [{"op": "constant", "value": 8}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            },
            {
                "dtype": "float32", "access": "write",
                "size": [{"op": "constant", "value": 8}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            }
        ],
        "ops": [
            {
                "id": "x", "op": "load", "args": [], "buffer": 0,
                "dtype": "float32", "semantic_dtype": "float32",
                "index": {
                    "op": "add",
                    "args": [
                        {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 128}]},
                        {"op": "reduction"}
                    ]
                }
            },
            {
                "id": "b", "op": "load", "args": [], "buffer": 1,
                "dtype": "float32", "semantic_dtype": "float32",
                "index": {"op": "linear"}
            },
            {"id": "xb", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "b"]},
            {
                "id": "s", "op": "reduction", "reduction_type": "sum",
                "dtype": "float32", "semantic_dtype": "float32",
                "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["xb"]
            },
            {"id": "y", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "b"]},
            {
                "id": "st", "op": "store", "buffer": 2, "iteration_scope": "outer",
                "dtype": "float32", "semantic_dtype": "float32",
                "index": {"op": "linear"}, "args": ["y"]
            }
        ]
    });
    let fused_layout = json!({
        "outer": {"dims": [8], "strides": [128]},
        "reduction": {"dims": [128], "strides": [1]}
    });
    let f_body = fused::FusedBody::new(&fused_desc, &fused_layout).unwrap();
    let f_elems = fused::elements(&fused_desc, &f_body).unwrap();
    let f_cand = ReduceCandidate::list(&hw)
        .into_iter()
        .find(|c| c.name().starts_with("plane-shuffle-reduce") && !c.is_atomic())
        .expect("plane-shuffle candidate");
    let f_init = vec![
        (client.empty(8 * 128 * 4), f32_e, 8 * 128),
        (client.empty(8 * 4), f32_e, 8),
        (client.empty(8 * 4), f32_e, 8),
    ];
    let f_prep = fused::prepare(
        &client,
        &f_cand,
        &f_body,
        f_elems,
        vec![f32_e, f32_e, f32_e],
        &f_init,
        None,
    )
    .expect("fused prepare succeeds");

    let f_data: Vec<f32> = (0..8 * 128)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.3)
        .collect();
    let f_bias: Vec<f32> = (0..8).map(|i| (i as f32) * 0.25 - 0.5).collect();
    let fx_p = client.create_from_slice(f32::as_bytes(&f_data));
    let fb_p = client.create_from_slice(f32::as_bytes(&f_bias));
    let fy_p = client.empty(8 * 4);
    f_prep
        .launch(
            &client,
            &[
                (fx_p, f32_e, 8 * 128),
                (fb_p.clone(), f32_e, 8),
                (fy_p.clone(), f32_e, 8),
            ],
            None,
        )
        .expect("fused prepared launch succeeds");
    let got_f = f32::from_bytes(&client.read_one(fy_p).unwrap()).to_vec();

    // Undersized buffer must be refused cleanly by PreparedFusedReduce::launch.
    let err_small = f_prep
        .launch(
            &client,
            &[
                (client.empty(16), f32_e, 4),
                (fb_p, f32_e, 8),
                (client.empty(8 * 4), f32_e, 8),
            ],
            None,
        )
        .expect_err("undersized fused buffer must be refused");
    assert!(
        err_small.contains("prepared minimum"),
        "unexpected error: {err_small}"
    );

    let fx_r = client.create_from_slice(f32::as_bytes(&f_data));
    let fb_r = client.create_from_slice(f32::as_bytes(&f_bias));
    let fy_r = client.empty(8 * 4);
    fused::launch(
        &client,
        &f_cand,
        f_body,
        f_elems,
        &[
            (fx_r, f32_e, 8 * 128),
            (fb_r, f32_e, 8),
            (fy_r.clone(), f32_e, 8),
        ],
        None,
    )
    .expect("fused unprepared launch succeeds");
    let ref_f = f32::from_bytes(&client.read_one(fy_r).unwrap()).to_vec();
    assert_eq!(
        got_f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ref_f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "fused prepared launch mismatch vs unprepared"
    );
}

#[test]
fn bridge_refuses_read_write_and_partial_write_buffers() {
    let layout = json!({
        "outer": {"dims": [8], "strides": [64]},
        "reduction": {"dims": [64], "strides": [1]}
    });
    let r_idx = json!({
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 64}]},
            {"op": "reduction"}
        ]
    });
    let rw_desc = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": 8},
        "outer": {"op": "constant", "value": 8},
        "reduction_extent": {"op": "constant", "value": 64},
        "scalars": [],
        "buffers": [{
            "dtype": "float32", "access": "read_write",
            "size": [{"op": "constant", "value": 8}, {"op": "constant", "value": 64}],
            "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}],
            "offset": {"op": "constant", "value": 0}
        }],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": r_idx.clone()},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
            {"id": "y", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "s"]},
            {"op": "store", "buffer": 0, "iteration_scope": "reduction", "dtype": "float32", "semantic_dtype": "float32", "index": r_idx.clone(), "args": ["y"]}
        ]
    });
    let pw_desc = json!({
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": 8},
        "outer": {"op": "constant", "value": 8},
        "reduction_extent": {"op": "constant", "value": 64},
        "scalars": [],
        "buffers": [
            {
                "dtype": "float32", "access": "read",
                "size": [{"op": "constant", "value": 8}, {"op": "constant", "value": 64}],
                "stride": [{"op": "constant", "value": 64}, {"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            },
            {
                "dtype": "float32", "access": "write", "partial_write": true,
                "size": [{"op": "constant", "value": 16}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            }
        ],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": r_idx},
            {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
            {"op": "store", "buffer": 1, "iteration_scope": "outer", "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "args": ["s"]}
        ]
    });
    for desc in [&rw_desc, &pw_desc] {
        let err_fused = fused::FusedBody::new(desc, &layout)
            .unwrap_err()
            .to_string();
        assert!(err_fused.contains("read_write"), "{err_fused}");
        let err_comp = composed::ComposedSemantic::new(desc, true)
            .unwrap_err()
            .to_string();
        assert!(err_comp.contains("read_write"), "{err_comp}");
    }
}
