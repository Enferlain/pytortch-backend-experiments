//! Prepared kernel launch on CUDA: compiles and loads once via
//! `Server::prepare_kernel`, then dispatches repeatedly via
//! `Server::launch_prepared` through `CudaServer`'s shared `launch_checked`
//! pipeline with fresh buffers, runtime scalars, `FpCompilation` preservation,
//! zero-dim grids, graph capture, and safety checks.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::{CompilationObserver, FpCompilation, server::PreparedKernel};
use cubecl_cuda::CudaRuntime;
use cubecl_server::runtime::Runtime;
use std::sync::{Arc, Mutex};

/// Serializes tests that install the process-shared `CompilationObserver` on
/// the default CUDA client so parallel `cargo test` threads cannot race.
static OBSERVER_LOCK: Mutex<()> = Mutex::new(());

#[derive(Default)]
struct CompileRecorder(Mutex<Vec<KernelId>>);

impl CompileRecorder {
    fn count_for(&self, id: &KernelId) -> usize {
        self.0.lock().unwrap().iter().filter(|k| *k == id).count()
    }
}

impl CompilationObserver for CompileRecorder {
    fn compiled(&self, kernel: &KernelId, _source: Option<&str>, _binary: &[u8]) {
        self.0.lock().unwrap().push(kernel.clone());
    }
}

struct ObserverGuard<'a>(&'a Client);

impl<'a> ObserverGuard<'a> {
    fn install(client: &'a Client, recorder: Arc<CompileRecorder>) -> Self {
        client.set_compilation_observer(Some(recorder)).unwrap();
        Self(client)
    }
}

impl Drop for ObserverGuard<'_> {
    fn drop(&mut self) {
        let _ = self.0.set_compilation_observer(None);
    }
}

#[cube(launch_unchecked)]
fn affine_scale(input: &[f32], out: &mut [f32], scale: f32, bias: f32, #[comptime] tag: u32) {
    let _ = tag;
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = input[ABSOLUTE_POS] * scale + bias;
    }
}

#[cube(launch, launch_unchecked)]
fn checked_add_bias(input: &[f32], out: &mut [f32], bias: f32) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = input[ABSOLUTE_POS] + bias;
    }
}

#[cube(launch_unchecked)]
fn copy_tensor_static(input: &Tensor<f32>, out: &mut Tensor<f32>) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 2.0;
    }
}

#[cfg(feature = "cpp")]
#[cube(launch_unchecked)]
fn divide_prepared(a: &[f32], b: &[f32], out: &mut [f32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = a[ABSOLUTE_POS] / b[ABSOLUTE_POS];
    }
}

#[test]
fn prepared_kernel_compiles_once_and_rebinds_buffers_and_scalars() {
    let _lock = OBSERVER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CudaRuntime::client(&Default::default());
    let recorder = Arc::new(CompileRecorder::default());
    let _guard = ObserverGuard::install(&client, recorder.clone());

    let n = 128usize;
    let dummy_in = client.empty(n * 4);
    let dummy_out = client.empty(n * 4);

    let prepared = affine_scale::prepare_unchecked(
        &client,
        CubeDim::new_1d(128),
        unsafe { BufferArg::from_raw_parts(dummy_in.clone(), n) },
        unsafe { BufferArg::from_raw_parts(dummy_out.clone(), n) },
        1.0f32,
        0.0f32,
        77u32,
    )
    .expect("prepare_unchecked succeeds on CUDA");

    assert!(prepared.is_backend(), "CUDA must return Backend variant");
    let compiles_after_prepare = recorder.count_for(prepared.kernel_id());
    assert!(
        compiles_after_prepare <= 1,
        "prepare_unchecked should compile at most once (0 if disk-cached), got {compiles_after_prepare}"
    );

    // Launch repeatedly with distinct buffers and varying runtime scalars.
    for (step, (scale, bias)) in [(2.0f32, 3.0f32), (-0.5f32, 10.25f32), (4.0f32, -1.0f32)]
        .into_iter()
        .enumerate()
    {
        let input_data: Vec<f32> = (0..n).map(|i| (i + step * 3) as f32).collect();
        let in_buf = client.create_from_slice(bytemuck::cast_slice(&input_data));
        let out_buf = client.empty(n * 4);

        unsafe {
            affine_scale::launch_prepared_unchecked(
                &client,
                &prepared,
                CubeCount::new_1d(1),
                BufferArg::from_raw_parts(in_buf, n),
                BufferArg::from_raw_parts(out_buf.clone(), n),
                scale,
                bias,
            );
        }

        let got_bytes = client.read_one(out_buf).expect("prepared launch succeeds");
        let got: &[f32] = bytemuck::cast_slice(&got_bytes);
        let expected: Vec<f32> = input_data.iter().map(|&x| x * scale + bias).collect();
        assert_eq!(got, expected.as_slice(), "mismatch on step {step}");
    }

    assert_eq!(
        recorder.count_for(prepared.kernel_id()),
        compiles_after_prepare,
        "repeated prepared launches must not recompile"
    );
}

#[test]
fn prepared_kernel_checked_launch_and_zero_grid() {
    let client = CudaRuntime::client(&Default::default());
    let n = 64usize;
    let in_data: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let in_buf = client.create_from_slice(bytemuck::cast_slice(&in_data));
    let out_buf = client.create_from_slice(bytemuck::cast_slice(&vec![42.0f32; n]));

    let prepared = checked_add_bias::prepare(
        &client,
        CubeDim::new_1d(64),
        unsafe { BufferArg::from_raw_parts(in_buf.clone(), n) },
        unsafe { BufferArg::from_raw_parts(out_buf.clone(), n) },
        0.0f32,
    )
    .expect("checked prepare succeeds");
    assert_eq!(prepared.kernel_id().mode(), ExecutionMode::Checked);

    // Zero-dimension grid must be a no-op leaving `out_buf` untouched.
    unsafe {
        checked_add_bias::launch_prepared(
            &client,
            &prepared,
            CubeCount::Static(0, 1, 1),
            BufferArg::from_raw_parts(in_buf.clone(), n),
            BufferArg::from_raw_parts(out_buf.clone(), n),
            5.0f32,
        );
    }
    let untouched_bytes = client.read_one(out_buf.clone()).unwrap();
    let untouched: &[f32] = bytemuck::cast_slice(&untouched_bytes);
    assert!(untouched.iter().all(|&v| v == 42.0f32));

    // Normal checked prepared launch writes expected values.
    unsafe {
        checked_add_bias::launch_prepared(
            &client,
            &prepared,
            CubeCount::new_1d(1),
            BufferArg::from_raw_parts(in_buf, n),
            BufferArg::from_raw_parts(out_buf.clone(), n),
            7.5f32,
        );
    }
    let got_bytes = client.read_one(out_buf).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&got_bytes);
    let expected: Vec<f32> = in_data.iter().map(|&x| x + 7.5f32).collect();
    assert_eq!(got, expected.as_slice());
}

#[test]
fn prepared_kernel_refuses_wrong_kernel_type_and_execution_mode() {
    let client = CudaRuntime::client(&Default::default());
    let n = 64usize;
    let in_buf = client.create_from_slice(bytemuck::cast_slice(&vec![1.0f32; n]));
    let out_buf = client.empty(n * 4);

    let unchecked_affine = affine_scale::prepare_unchecked(
        &client,
        CubeDim::new_1d(64),
        unsafe { BufferArg::from_raw_parts(in_buf.clone(), n) },
        unsafe { BufferArg::from_raw_parts(out_buf.clone(), n) },
        1.0f32,
        0.0f32,
        123u32,
    )
    .expect("prepare_unchecked succeeds");

    // 1. Passing affine_scale's PreparedKernel to checked_add_bias must be refused.
    let out_wrong_type = client.empty(n * 4);
    unsafe {
        checked_add_bias::launch_prepared(
            &client,
            &unchecked_affine,
            CubeCount::new_1d(1),
            BufferArg::from_raw_parts(in_buf.clone(), n),
            BufferArg::from_raw_parts(out_wrong_type.clone(), n),
            1.0f32,
        );
    }
    let err = client
        .check([&out_wrong_type])
        .expect_err("wrong kernel type must be refused");
    assert!(
        err.to_string()
            .contains("does not match target kernel type"),
        "unexpected error: {err}"
    );

    // 2. Passing a real PreparedKernel with mismatched ExecutionMode must be refused.
    let unchecked_add = checked_add_bias::prepare_unchecked(
        &client,
        CubeDim::new_1d(64),
        unsafe { BufferArg::from_raw_parts(in_buf.clone(), n) },
        unsafe { BufferArg::from_raw_parts(out_buf.clone(), n) },
        0.0f32,
    )
    .expect("prepare_unchecked succeeds");
    assert_eq!(unchecked_add.kernel_id().mode(), ExecutionMode::Unchecked);
    let out_wrong_mode = client.empty(n * 4);
    unsafe {
        checked_add_bias::launch_prepared(
            &client,
            &unchecked_add,
            CubeCount::new_1d(1),
            BufferArg::from_raw_parts(in_buf, n),
            BufferArg::from_raw_parts(out_wrong_mode.clone(), n),
            1.0f32,
        );
    }
    let err = client
        .check([&out_wrong_mode])
        .expect_err("wrong ExecutionMode must be refused");
    assert!(
        err.to_string().contains("cannot launch as Checked"),
        "unexpected error: {err}"
    );
}

#[cfg(feature = "cpp")]
#[test]
fn prepared_kernel_preserves_fp_compilation() {
    let client = CudaRuntime::client(&Default::default());
    let n = 64usize;
    let a = client.create_from_slice(bytemuck::cast_slice(&vec![1.0f32; n]));
    let b = client.create_from_slice(bytemuck::cast_slice(&vec![3.0f32; n]));
    let out_precise = client.empty(n * 4);
    let out_fast = client.empty(n * 4);

    let precise = FpCompilation {
        contraction: Some(false),
        precise_division: Some(true),
    };
    let fast = FpCompilation {
        contraction: Some(true),
        precise_division: Some(false),
    };

    let prep_precise = with_fp_compilation(precise, || {
        divide_prepared::prepare_unchecked(
            &client,
            CubeDim::new_1d(64),
            unsafe { BufferArg::from_raw_parts(a.clone(), n) },
            unsafe { BufferArg::from_raw_parts(b.clone(), n) },
            unsafe { BufferArg::from_raw_parts(out_precise.clone(), n) },
        )
    })
    .expect("precise prepare succeeds");
    let prep_fast = with_fp_compilation(fast, || {
        divide_prepared::prepare_unchecked(
            &client,
            CubeDim::new_1d(64),
            unsafe { BufferArg::from_raw_parts(a.clone(), n) },
            unsafe { BufferArg::from_raw_parts(b.clone(), n) },
            unsafe { BufferArg::from_raw_parts(out_fast.clone(), n) },
        )
    })
    .expect("fast prepare succeeds");

    assert_eq!(
        prep_precise.kernel_id().float_contraction(),
        FloatContraction::Off
    );
    assert_eq!(prep_precise.kernel_id().precise_division(), Some(true));
    assert_eq!(
        prep_fast.kernel_id().float_contraction(),
        FloatContraction::Allowed
    );
    assert_eq!(prep_fast.kernel_id().precise_division(), Some(false));
    assert_ne!(prep_precise.kernel_id(), prep_fast.kernel_id());

    // Launch both outside `with_fp_compilation` and confirm execution succeeds.
    unsafe {
        divide_prepared::launch_prepared_unchecked(
            &client,
            &prep_precise,
            CubeCount::new_1d(1),
            BufferArg::from_raw_parts(a.clone(), n),
            BufferArg::from_raw_parts(b.clone(), n),
            BufferArg::from_raw_parts(out_precise.clone(), n),
        );
        divide_prepared::launch_prepared_unchecked(
            &client,
            &prep_fast,
            CubeCount::new_1d(1),
            BufferArg::from_raw_parts(a, n),
            BufferArg::from_raw_parts(b, n),
            BufferArg::from_raw_parts(out_fast.clone(), n),
        );
    }
    let got_p_bytes = client.read_one(out_precise).unwrap();
    let got_p: &[f32] = bytemuck::cast_slice(&got_p_bytes);
    assert!(got_p.iter().all(|&v| v == 1.0f32 / 3.0f32));
    client.read_one(out_fast).unwrap();
}

#[test]
fn prepared_kernel_static_sizes_matches_and_refuses_mismatched_shape() {
    let client = CudaRuntime::client(&Default::default());
    let n = 64usize;
    let in_data: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let in_buf = client.create_from_slice(bytemuck::cast_slice(&in_data));
    let out_buf = client.empty(n * 4);

    let prepared = with_static_sizes(|| {
        copy_tensor_static::prepare_unchecked(
            &client,
            CubeDim::new_1d(64),
            unsafe { TensorArg::from_raw_parts(in_buf.clone(), [1].into(), [n].into()) },
            unsafe { TensorArg::from_raw_parts(out_buf.clone(), [1].into(), [n].into()) },
        )
    })
    .expect("static_sizes prepare succeeds");

    assert!(prepared.kernel_id().static_sizes().is_some());

    // Matching shape runs cleanly even outside `with_static_sizes`.
    unsafe {
        copy_tensor_static::launch_prepared_unchecked(
            &client,
            &prepared,
            CubeCount::new_1d(1),
            TensorArg::from_raw_parts(in_buf, [1].into(), [n].into()),
            TensorArg::from_raw_parts(out_buf.clone(), [1].into(), [n].into()),
        );
    }
    let got_bytes = client.read_one(out_buf).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&got_bytes);
    let expected: Vec<f32> = in_data.iter().map(|&x| x + 2.0).collect();
    assert_eq!(got, expected.as_slice());

    // Mismatched shape must be refused cleanly via output tainting.
    let n_bad = 32usize;
    let bad_in = client.create_from_slice(bytemuck::cast_slice(&vec![1.0f32; n_bad]));
    let bad_out = client.empty(n_bad * 4);
    unsafe {
        copy_tensor_static::launch_prepared_unchecked(
            &client,
            &prepared,
            CubeCount::new_1d(1),
            TensorArg::from_raw_parts(bad_in, [1].into(), [n_bad].into()),
            TensorArg::from_raw_parts(bad_out.clone(), [1].into(), [n_bad].into()),
        );
    }
    let err = client
        .check([&bad_out])
        .expect_err("static_sizes mismatch must be refused");
    assert!(
        err.to_string().contains("static_sizes"),
        "expected static_sizes error, got: {err}"
    );
}

#[test]
fn prepared_kernel_captured_graph_survives_prepared_drop() {
    let client = CudaRuntime::client(&Default::default());
    let n = 64usize;
    let in_buf = client.create_from_slice(bytemuck::cast_slice(&vec![1.0f32; n]));
    let out_buf = client.empty(n * 4);

    let prepared = affine_scale::prepare_unchecked(
        &client,
        CubeDim::new_1d(64),
        unsafe { BufferArg::from_raw_parts(in_buf.clone(), n) },
        unsafe { BufferArg::from_raw_parts(out_buf.clone(), n) },
        3.0f32,
        1.0f32,
        99u32,
    )
    .expect("prepare succeeds");

    let (graph, ()) = client
        .capture(|| unsafe {
            affine_scale::launch_prepared_unchecked(
                &client,
                &prepared,
                CubeCount::new_1d(1),
                BufferArg::from_raw_parts(in_buf.clone(), n),
                BufferArg::from_raw_parts(out_buf.clone(), n),
                3.0f32,
                1.0f32,
            );
        })
        .expect("graph capture succeeds");

    // Drop the prepared kernel before replaying the captured graph.
    drop(prepared);

    let updated: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5).collect();
    client.write(
        &in_buf,
        cubecl_common::bytes::Bytes::from_elems(updated.clone()),
    );
    unsafe { graph.replay() }.expect("graph replay after prepared drop succeeds");

    let got_bytes = client.read_one(out_buf).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&got_bytes);
    let expected: Vec<f32> = updated.iter().map(|&x| x * 3.0 + 1.0).collect();
    assert_eq!(got, expected.as_slice());
}

#[test]
fn prepared_kernel_wrong_device_is_refused_cleanly() {
    let client = CudaRuntime::client(&Default::default());
    let n = 32usize;
    let in_buf = client.create_from_slice(bytemuck::cast_slice(&vec![1.0f32; n]));
    let out_buf = client.empty(n * 4);

    let bogus_device = cubecl_common::device::DeviceId::new(99, 99);
    // Match target kernel type & mode so this specifically exercises
    // `CudaServer::launch_prepared`'s device_id mismatch guard.
    let foreign = PreparedKernel::backend(
        bogus_device,
        KernelId::new::<affine_scale::AffineScale>().with_mode(ExecutionMode::Unchecked),
        "foreign_kernel",
        (),
    );

    unsafe {
        affine_scale::launch_prepared_unchecked(
            &client,
            &foreign,
            CubeCount::new_1d(1),
            BufferArg::from_raw_parts(in_buf, n),
            BufferArg::from_raw_parts(out_buf.clone(), n),
            1.0f32,
            0.0f32,
        );
    }

    let err = client
        .check([&out_buf])
        .expect_err("wrong-device prepared kernel must taint outputs");
    assert!(
        err.to_string().contains("cannot launch on"),
        "unexpected error: {err}"
    );
}
