//! Integration tests for reusable prepared launchers in `cubek-reduce`:
//! - [`PreparedReduceLaunch`] across all 5 reduce routines (`Unit`, `PlaneShuffle`,
//!   `CubeStaged`, `HypercubeLastArrival` with fresh workspace rebinding, and
//!   `HypercubeAtomic` with zeroing) under both static and dynamic sizes.
//! - [`PreparedReduceUnboundLaunch`] with varying runtime computation operand
//!   scalars.
//! - [`PreparedComposeLaunch`] under static sizes, dynamic sizes (varying rows
//!   via `launch_with_rows`, varying `(rows, reduced_extent)` via `launch_dynamic`),
//!   and varying runtime computation operand scalars, plus exact bit-for-bit
//!   equivalence against unprepared launches and compile-once verification.

use cubecl::CompilationObserver;
use cubecl::ir::{ElemType, ExpandValue, FloatKind, VectorSize};
use cubecl::prelude::*;
use cubecl::std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{Destination, DestinationLaunch, StoredTileOperand, Unbound};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::tile::{Geometry, Partitioning, Tile, TileSpec, TileTensorLaunch};
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube, unexpanded};
use cubek_reduce::ReduceOperation;
use cubek_reduce::compose::{
    ComposeCandidate, ComposeMode, ComposeProgram, ComposeRoutineProblem, VectorHeldFamily,
};
use cubek_reduce::kernels::{ReduceCandidate, ReduceElements, ReduceTensors, ReduceWorkspace};
use cubek_std::Hardware;
use std::sync::{Arc, Mutex};

const F32: ElemType = ElemType::Float(FloatKind::F32);

/// Serializes tests that install the process-shared `CompilationObserver` on
/// the test device client so parallel `cargo test` threads cannot race.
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

fn make_data(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let v = ((i.wrapping_mul(37).wrapping_add(seed * 13 + 5)) % 97) as f32;
            (v - 48.0) * 0.125
        })
        .collect()
}

fn read_f32(client: &Client, handle: cubecl::server::Handle) -> Vec<f32> {
    let bytes = client.read_one(handle).expect("read_one succeeds");
    f32::from_bytes(&bytes).to_vec()
}

fn alloc_workspace(
    client: &Client,
    shape: &[usize],
    axis: usize,
    operation: ReduceOperation,
    elements: ReduceElements,
) -> ReduceWorkspace {
    let bytes = ReduceWorkspace::bytes_for(
        client,
        shape,
        axis,
        operation,
        elements,
        cubek_reduce::ReduceOutputMode::Single,
    );
    let partials = client.empty(bytes.partials_bytes.max(4) as usize);
    let partial_indices = client.empty(bytes.partial_indices_bytes.max(4) as usize);
    let arrivals = client.create_from_slice(&vec![0u8; bytes.arrivals_bytes.max(4) as usize]);
    ReduceWorkspace {
        partials,
        partial_indices,
        arrivals,
    }
}

// ===========================================================================
// 1. PreparedReduceLaunch: static + dynamic, all 5 routine families
// ===========================================================================

fn check_prepared_reduce_prefix(prefix: &str, shape: &[usize], axis: usize, static_sizes: bool) {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let elements = ReduceElements {
        input: F32,
        accumulator: F32,
        out: F32,
    };
    let mut out_shape = shape.to_vec();
    out_shape[axis] = 1;
    let in_len: usize = shape.iter().product();
    let out_len: usize = out_shape.iter().product();

    let in_strides = Geometry::row_major(shape).strides().to_vec();
    let out_strides = Geometry::row_major(&out_shape).strides().to_vec();

    let dummy_in = client.empty(in_len * 4);
    let dummy_out = client.empty(out_len * 4);
    let mut base_tensors = ReduceTensors::new(
        &client,
        unsafe { TensorBinding::from_raw_parts(dummy_in, in_strides.clone().into(), shape.into()) },
        unsafe {
            TensorBinding::from_raw_parts(
                dummy_out,
                out_strides.clone().into(),
                out_shape.as_slice().into(),
            )
        },
        axis,
        ReduceOperation::Sum,
        elements,
    )
    .expect("base_tensors");
    let prep_ws = alloc_workspace(&client, shape, axis, ReduceOperation::Sum, elements);
    base_tensors = base_tensors.with_workspace(prep_ws);

    let candidate = ReduceCandidate::list(&hw)
        .into_iter()
        .find(|c| {
            c.name().starts_with(prefix) && c.try_prepare_problem(base_tensors.problem()).is_ok()
        })
        .unwrap_or_else(|| panic!("expected applicable candidate with prefix {prefix:?}"));

    let prepared = if static_sizes {
        with_static_sizes(|| candidate.prepare_launch(&base_tensors))
    } else {
        candidate.prepare_launch(&base_tensors)
    }
    .unwrap_or_else(|e| panic!("prepare_launch failed for {}: {e}", candidate.name()));

    assert_eq!(prepared.is_static_sizes(), static_sizes);
    assert_eq!(prepared.requires_workspace(), candidate.takes_workspace());
    assert_eq!(prepared.is_atomic(), candidate.is_atomic());
    assert_eq!(prepared.zero_kernel().is_some(), candidate.is_atomic());

    // Launch twice with fresh buffers (and fresh workspace for last-arrival),
    // comparing bit-for-bit against unprepared `candidate.launch`.
    for step in 0..2 {
        let data = make_data(in_len, step + 1);
        let in_ref = client.create_from_slice(f32::as_bytes(&data));
        let out_ref = client.empty(out_len * 4);
        let mut ref_tensors = ReduceTensors::new(
            &client,
            unsafe {
                TensorBinding::from_raw_parts(in_ref, in_strides.clone().into(), shape.into())
            },
            unsafe {
                TensorBinding::from_raw_parts(
                    out_ref.clone(),
                    out_strides.clone().into(),
                    out_shape.as_slice().into(),
                )
            },
            axis,
            ReduceOperation::Sum,
            elements,
        )
        .expect("ref_tensors");
        if candidate.takes_workspace() {
            ref_tensors = ref_tensors.with_workspace(alloc_workspace(
                &client,
                shape,
                axis,
                ReduceOperation::Sum,
                elements,
            ));
        }
        if static_sizes {
            with_static_sizes(|| candidate.launch(&ref_tensors)).expect("unprepared launch");
        } else {
            candidate.launch(&ref_tensors).expect("unprepared launch");
        }
        let expected = read_f32(&client, out_ref);

        let in_prep = client.create_from_slice(f32::as_bytes(&data));
        let out_prep = client.empty(out_len * 4);
        let ws = candidate
            .takes_workspace()
            .then(|| alloc_workspace(&client, shape, axis, ReduceOperation::Sum, elements));
        prepared
            .launch(&client, in_prep, out_prep.clone(), None, ws.as_ref())
            .expect("prepared launch succeeds");
        let got = read_f32(&client, out_prep);

        if candidate.is_atomic() {
            // Atomic float adds are non-associative across thread blocks; verify close match.
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(&expected) {
                assert!(
                    (g - e).abs() <= 1e-3,
                    "{} step {step}: got {g}, expected {e}",
                    candidate.name()
                );
            }
        } else {
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{} (static_sizes={static_sizes}) step {step} diverged from unprepared launch",
                candidate.name()
            );
        }
    }

    if prepared.requires_workspace() {
        let in_h = client.empty(in_len * 4);
        let out_h = client.empty(out_len * 4);
        assert!(
            prepared.launch(&client, in_h, out_h, None, None).is_err(),
            "missing workspace must be declined"
        );
        // Undersized workspace must be declined before kernel dispatch.
        let tiny_ws = ReduceWorkspace {
            partials: client.empty(4),
            partial_indices: client.empty(4),
            arrivals: client.create_from_slice(&[0u8; 4]),
        };
        let in_h = client.empty(in_len * 4);
        let out_h = client.empty(out_len * 4);
        assert!(
            prepared
                .launch(&client, in_h, out_h, None, Some(&tiny_ws))
                .is_err(),
            "undersized workspace must be declined"
        );
    }

    // Undersized input / output buffers must be declined before kernel dispatch.
    let tiny_in = client.empty(4);
    let ok_out = client.empty(out_len * 4);
    let ws = prepared
        .requires_workspace()
        .then(|| alloc_workspace(&client, shape, axis, ReduceOperation::Sum, elements));
    assert!(
        prepared
            .launch(&client, tiny_in, ok_out, None, ws.as_ref())
            .is_err(),
        "undersized input buffer must be declined"
    );
    if out_len > 1 {
        let ok_in = client.empty(in_len * 4);
        let tiny_out = client.empty(4);
        assert!(
            prepared
                .launch(&client, ok_in, tiny_out, None, ws.as_ref())
                .is_err(),
            "undersized output buffer must be declined"
        );
    }
    // Misaligned sub-slice offset (1 byte into a 4-byte f32 element) must be declined.
    let padded_in = client.empty(in_len * 4 + 16).offset_start(1);
    let ok_out2 = client.empty(out_len * 4);
    assert!(
        prepared
            .launch(&client, padded_in, ok_out2, None, ws.as_ref())
            .is_err(),
        "misaligned input sub-slice offset must be declined"
    );
}

#[test]
fn prepared_reduce_matches_unprepared_across_all_five_routines_static_and_dynamic() {
    for static_sizes in [false, true] {
        check_prepared_reduce_prefix("unit-direct-reduce", &[8, 64], 1, static_sizes);
        check_prepared_reduce_prefix("plane-shuffle-reduce", &[8, 256], 1, static_sizes);
        check_prepared_reduce_prefix("cube-staged-reduce", &[4, 1024], 1, static_sizes);
        check_prepared_reduce_prefix("hypercube-last-arrival-reduce", &[2, 4096], 1, static_sizes);
        check_prepared_reduce_prefix("hypercube-atomic-reduce", &[2, 4096], 1, static_sizes);
    }
}

// ===========================================================================
// 2. PreparedReduceUnboundLaunch: varying runtime computation scalar
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct ScaledSinkArg<'a, E: Numeric> {
    values: &'a Tensor<E>,
    scale: f32,
    shape: Sequence<u32>,
    strides: Sequence<u32>,
    #[cube(comptime)]
    rank: usize,
    #[cube(comptime)]
    spec: TileSpec,
    #[cube(comptime)]
    vector_size: usize,
}

struct ScaledSinkOperand {
    values: TensorArg,
    scale: f32,
    shape: Vec<u32>,
    strides: Vec<u32>,
    spec: TileSpec,
    vector_size: usize,
}

struct ScaledSinkDestination;

#[cube]
impl Destination for ScaledSinkDestination {
    type Arg<E: Numeric> = ScaledSinkArg<'static, E>;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for dimension in 0..comptime!(arg.rank) {
            geometry.push(*arg.shape.index(dimension), *arg.strides.index(dimension));
        }
        let width = comptime!(arg.vector_size);
        let sink = scaled_sink::<E>(arg.values, arg.scale, width);
        GlobalOperand::sink::<E>(
            sink,
            geometry,
            width,
            comptime!(partitioning.space().clone()),
            comptime!(arg.spec.clone()),
            Write::Replace,
        )
        .tile::<E>(comptime!(partitioning.levels().to_vec()))
    }
}

impl DestinationLaunch for ScaledSinkDestination {
    type Operand = ScaledSinkOperand;

    fn arg<E: Numeric>(operand: ScaledSinkOperand) -> ScaledSinkArgLaunch<'static, E> {
        let rank = operand.shape.len();
        ScaledSinkArgLaunch::new(
            operand.values,
            operand.scale,
            operand.shape.into_iter().collect(),
            operand.strides.into_iter().collect(),
            rank,
            operand.spec,
            operand.vector_size,
        )
    }
}

#[allow(clippy::extra_unused_type_parameters)]
fn scaled_sink<E: Numeric>(
    _values: &Tensor<E>,
    _scale: f32,
    _width: usize,
) -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

mod scaled_sink {
    use super::*;

    pub fn expand<E: Numeric>(
        _scope: &Scope,
        values: &<Tensor<E> as CubeType>::ExpandType,
        scale: NativeExpand<f32>,
        width: usize,
    ) -> ErasedTensorExpand<E, WriteOnly> {
        ErasedTensorExpand::new(Scaling::<E> {
            values: ExpandTypeClone::clone_unchecked(values),
            scale,
            width,
        })
    }
}

struct Scaling<E: Numeric> {
    values: <Tensor<E> as CubeType>::ExpandType,
    scale: NativeExpand<f32>,
    width: usize,
}

impl<E: Numeric> ErasedTensorOperationsExpand<E> for Scaling<E> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.width
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        let scalars = self.values.__expand_len_method(scope);
        let width = self.width.__expand_runtime_method(scope);
        scalars.__expand_div_method(scope, width)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        match self.width {
            1 => store_scaled::expand::<E, Const<1>>(
                scope,
                &mut self.values,
                self.scale,
                index,
                value.into(),
            ),
            2 => store_scaled::expand::<E, Const<2>>(
                scope,
                &mut self.values,
                self.scale,
                index,
                value.into(),
            ),
            4 => store_scaled::expand::<E, Const<4>>(
                scope,
                &mut self.values,
                self.scale,
                index,
                value.into(),
            ),
            other => panic!("unsupported test ScaledSink width {other}"),
        }
    }
}

impl<E: Numeric> WritesLines<E> for Scaling<E> {}

#[cube]
fn store_scaled<E: Numeric, N: Size>(
    values: &mut Tensor<E>,
    scale: f32,
    index: usize,
    value: Vector<E, N>,
) {
    let scaled = value * Vector::<E, N>::cast_from(E::cast_from(scale));
    let base = index * N::value();
    #[unroll]
    for lane in 0..N::value() {
        values[base + lane] = scaled.extract(lane);
    }
}

#[test]
fn prepared_reduce_unbound_launch_scales_and_matches_unprepared() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let shape = [8usize, 256];
    let out_shape = [8usize, 1];
    let elements = ReduceElements {
        input: F32,
        accumulator: F32,
        out: F32,
    };
    let in_geom = Geometry::row_major(&shape);
    let out_geom = Geometry::row_major(&out_shape);
    let tensors = ReduceTensors::unbound_io(
        &client,
        in_geom.clone(),
        out_geom.clone(),
        1,
        ReduceOperation::Sum,
        elements,
    );

    let candidate = ReduceCandidate::list(&hw)
        .into_iter()
        .find(|c| {
            c.name().starts_with("plane-shuffle-reduce")
                && c.try_prepare_problem(tensors.problem()).is_ok()
        })
        .expect("applicable plane-shuffle candidate");

    let dummy_in = client.empty(8 * 256 * 4);
    let dummy_out = client.empty(8 * 4);

    let prepared = candidate
        .prepare_launch_unbound_to::<StoredTileOperand, ScaledSinkDestination>(
            &tensors,
            |in_u: Unbound| {
                let b = unsafe {
                    TensorBinding::from_raw_parts(
                        dummy_in.clone(),
                        in_u.geometry.strides().into(),
                        in_u.geometry.shape().into(),
                    )
                };
                TileTensorLaunch::new(b.into_tensor_arg(), F32, in_u.vector_value_count, in_u.spec)
            },
            |out_u: Unbound| {
                let b = unsafe {
                    TensorBinding::from_raw_parts(
                        dummy_out.clone(),
                        out_u.geometry.strides().into(),
                        out_u.geometry.shape().into(),
                    )
                };
                ScaledSinkOperand {
                    values: b.into_tensor_arg(),
                    scale: 1.0f32,
                    shape: out_u.geometry.shape().iter().map(|&e| e as u32).collect(),
                    strides: out_u.geometry.strides().iter().map(|&s| s as u32).collect(),
                    spec: out_u.spec,
                    vector_size: out_u.vector_value_count,
                }
            },
        )
        .expect("prepare_launch_unbound_to succeeds");

    let in_u = prepared.input_unbound();
    let out_u = prepared.output_unbound();
    let in_spec = prepared.input_spec();
    let out_spec = prepared.output_spec();

    // Verify varying runtime computation scalars rebind through `input_spec()` /
    // `output_spec()` without re-preparing and match unprepared scaled output.
    for (step, scale) in [2.0f32, -0.5f32, 0.25f32].into_iter().enumerate() {
        let data = make_data(8 * 256, 7 + step);
        let in_ref = client.create_from_slice(f32::as_bytes(&data));
        let out_ref = client.empty(8 * 4);
        let ref_tensors = ReduceTensors::new(
            &client,
            unsafe { TensorBinding::from_raw_parts(in_ref, [256, 1].into(), [8, 256].into()) },
            unsafe { TensorBinding::from_raw_parts(out_ref.clone(), [1, 1].into(), [8, 1].into()) },
            1,
            ReduceOperation::Sum,
            elements,
        )
        .expect("ref_tensors");
        candidate.launch(&ref_tensors).expect("reference launch");
        let expected: Vec<f32> = read_f32(&client, out_ref)
            .into_iter()
            .map(|v| v * scale)
            .collect();

        let in_buf = client.create_from_slice(f32::as_bytes(&data));
        let out_buf = client.empty(8 * 4);
        let in_arg = {
            let b = unsafe {
                TensorBinding::from_raw_parts(
                    in_buf,
                    in_u.geometry.strides().into(),
                    in_u.geometry.shape().into(),
                )
            };
            TileTensorLaunch::new_shared(
                b.into_tensor_arg(),
                F32,
                in_u.vector_value_count,
                Arc::clone(in_spec),
            )
        };
        let out_arg = {
            let b = unsafe {
                TensorBinding::from_raw_parts(
                    out_buf.clone(),
                    out_u.geometry.strides().into(),
                    out_u.geometry.shape().into(),
                )
            };
            ScaledSinkOperand {
                values: b.into_tensor_arg(),
                scale,
                shape: out_u.geometry.shape().iter().map(|&e| e as u32).collect(),
                strides: out_u.geometry.strides().iter().map(|&s| s as u32).collect(),
                spec: (**out_spec).clone(),
                vector_size: out_u.vector_value_count,
            }
        };
        // SAFETY: `in_arg` and `out_arg` reuse the exact prepared specs,
        // shapes, strides, vector widths, and valid buffer spans.
        unsafe { prepared.launch(&client, in_arg, out_arg, None) }
            .expect("prepared unbound launch succeeds");
        let got = read_f32(&client, out_buf);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "unbound prepared reduce mismatch at step {step} (scale={scale})"
        );
    }
}

// ===========================================================================
// 3. PreparedComposeLaunch: static, dynamic rows, dynamic extent, varying
//    runtime computation operand scalars, compile-once observer check
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct AffineCenterArg {
    x: &'static [f32],
    out: &'static mut [f32],
    lines_per_row: usize,
    inv_d: f32,
    scale: f32,
    bias: f32,
}

struct AffineCenterProgram;

#[cube]
impl ComposeProgram for AffineCenterProgram {
    type Arg = AffineCenterArg;
    type Held = VectorHeldFamily<f32>;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> Vector<f32, N> {
        Vector::new(0.0f32)
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut Vector<f32, N>,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        *held = x;
        reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
    }

    fn eval_barrier_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        _row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        let mean = f32::cast_from(*reduced_results.index(0usize)) * arg.inv_d;
        *outer_words.index_mut(0usize) = u32::reinterpret(mean);
    }

    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &Vector<f32, N>,
        outer_words: &Sequence<u32>,
    ) {
        let mean = f32::reinterpret(*outer_words.index(0usize));
        let idx = row * arg.lines_per_row + line;
        let centered = *held - Vector::new(mean);
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] =
            centered * Vector::new(arg.scale) + Vector::new(arg.bias);
    }

    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    ) {
        let mean = f32::reinterpret(*outer_words.index(0usize));
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let centered = x - Vector::new(mean);
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] =
            centered * Vector::new(arg.scale) + Vector::new(arg.bias);
    }
}

fn build_compose_arg(
    x: cubecl::server::Handle,
    out: cubecl::server::Handle,
    rows: usize,
    reduced_extent: usize,
    lane_count: usize,
    scale: f32,
    bias: f32,
) -> AffineCenterArgLaunch {
    let lines_per_row = reduced_extent.div_ceil(lane_count.max(1));
    let total_elems = rows * reduced_extent;
    AffineCenterArgLaunch::new(
        unsafe { BufferArg::from_raw_parts(x, total_elems) },
        unsafe { BufferArg::from_raw_parts(out, total_elems) },
        lines_per_row,
        1.0 / (reduced_extent as f32),
        scale,
        bias,
    )
}

#[test]
fn prepared_compose_static_and_varying_operand_scalars_match_unprepared() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let rows = 16usize;
    let d = 256usize;
    let problem = ComposeRoutineProblem::dense(&[rows, d], 1, ReduceOperation::Sum, F32, F32, 4, 1);

    let candidate = ComposeCandidate::list(&hw)
        .into_iter()
        .find(|c| c.name().starts_with("plane-held") && c.try_prepare_problem(&problem).is_ok())
        .expect("applicable plane-held candidate");

    let dummy_x = client.empty(rows * d * 4);
    let dummy_out = client.empty(rows * d * 4);
    let prepared = with_static_sizes(|| {
        candidate.prepare_launch::<AffineCenterProgram>(&client, &problem, |prep| {
            build_compose_arg(
                dummy_x.clone(),
                dummy_out.clone(),
                rows,
                d,
                prep.lane_count(),
                1.0,
                0.0,
            )
        })
    })
    .expect("static prepare_launch succeeds");

    assert!(prepared.is_static_sizes());
    let lane_count = prepared.prepared().lane_count();

    // Varying runtime computation operand scalars (scale, bias) must reuse the
    // exact same static_sizes prepared launch and match unprepared bit-for-bit.
    for (step, (scale, bias)) in [(2.5f32, -1.25f32), (-0.75f32, 4.0f32)]
        .into_iter()
        .enumerate()
    {
        let data = make_data(rows * d, step + 10);
        let x_ref = client.create_from_slice(f32::as_bytes(&data));
        let out_ref = client.empty(rows * d * 4);
        with_static_sizes(|| {
            candidate.launch::<AffineCenterProgram>(&client, &problem, |prep| {
                build_compose_arg(
                    x_ref.clone(),
                    out_ref.clone(),
                    rows,
                    d,
                    prep.lane_count(),
                    scale,
                    bias,
                )
            })
        })
        .expect("unprepared launch");
        let expected = read_f32(&client, out_ref);

        let x_prep = client.create_from_slice(f32::as_bytes(&data));
        let out_prep = client.empty(rows * d * 4);
        // SAFETY: `build_compose_arg` matches the prepared ABI and buffer spans.
        unsafe {
            prepared.launch(
                &client,
                build_compose_arg(x_prep, out_prep.clone(), rows, d, lane_count, scale, bias),
            );
        }
        let got = read_f32(&client, out_prep);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "static prepared compose mismatch at step {step}"
        );
    }

    // Static-sizes prepared compose launch must refuse row count changes.
    let x_bad = client.empty(8 * d * 4);
    let out_bad = client.empty(8 * d * 4);
    assert!(
        // SAFETY: `build_compose_arg` matches the prepared ABI; static_sizes declines before launch.
        unsafe {
            prepared.launch_with_rows(
                &client,
                8,
                build_compose_arg(x_bad, out_bad, 8, d, lane_count, 1.0, 0.0),
            )
        }
        .is_err(),
        "static_sizes prepared compose launch must decline changed rows"
    );
}

#[test]
fn prepared_compose_dynamic_rows_and_extents_compile_once_and_match_unprepared() {
    let _lock = OBSERVER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let init_rows = 16usize;
    let init_d = 512usize;
    let init_problem = ComposeRoutineProblem::dense(
        &[init_rows, init_d],
        1,
        ReduceOperation::Sum,
        F32,
        F32,
        4,
        1,
    );

    // Pick both a HeldRow (cube-held) and a Streaming (cube-streaming) candidate.
    for prefix in ["cube-held", "cube-streaming"] {
        let candidate = ComposeCandidate::list(&hw)
            .into_iter()
            .find(|c| c.name().starts_with(prefix) && c.try_prepare_problem(&init_problem).is_ok())
            .unwrap_or_else(|| panic!("expected applicable candidate {prefix}"));

        let dummy_x = client.empty(init_rows * init_d * 4);
        let dummy_out = client.empty(init_rows * init_d * 4);

        let recorder = Arc::new(CompileRecorder::default());
        let _guard = ObserverGuard::install(&client, recorder.clone());
        let prepared = candidate
            .prepare_launch::<AffineCenterProgram>(&client, &init_problem, |prep| {
                build_compose_arg(
                    dummy_x.clone(),
                    dummy_out.clone(),
                    init_rows,
                    init_d,
                    prep.lane_count(),
                    1.0,
                    0.0,
                )
            })
            .expect("dynamic prepare_launch succeeds");
        let compiles_after_prepare = recorder.count_for(prepared.kernel().kernel_id());

        assert!(!prepared.is_static_sizes());
        let lane_count = prepared.prepared().lane_count();

        // Varying dynamic rows + varying operand scalars via `launch_with_rows`.
        for (step, (rows, scale, bias)) in [
            (1usize, 1.5f32, -0.5f32),
            (17usize, -2.0f32, 3.25f32),
            (64usize, 0.25f32, 1.0f32),
        ]
        .into_iter()
        .enumerate()
        {
            let data = make_data(rows * init_d, step + 30);
            let x_prep = client.create_from_slice(f32::as_bytes(&data));
            let out_prep = client.empty(rows * init_d * 4);
            // SAFETY: `build_compose_arg` matches the prepared ABI and covers `(rows, init_d)`.
            unsafe {
                prepared.launch_with_rows(
                    &client,
                    rows,
                    build_compose_arg(
                        x_prep,
                        out_prep.clone(),
                        rows,
                        init_d,
                        lane_count,
                        scale,
                        bias,
                    ),
                )
            }
            .expect("launch_with_rows succeeds");
            let got = read_f32(&client, out_prep);

            assert_eq!(
                recorder.count_for(prepared.kernel().kernel_id()),
                compiles_after_prepare,
                "{prefix} launch_with_rows(rows={rows}) must not recompile"
            );

            // Compare bit-for-bit against unprepared launch at the same rows.
            let dyn_problem = ComposeRoutineProblem::dense(
                &[rows, init_d],
                1,
                ReduceOperation::Sum,
                F32,
                F32,
                4,
                1,
            );
            let x_ref = client.create_from_slice(f32::as_bytes(&data));
            let out_ref = client.empty(rows * init_d * 4);
            candidate
                .launch::<AffineCenterProgram>(&client, &dyn_problem, |prep| {
                    build_compose_arg(
                        x_ref.clone(),
                        out_ref.clone(),
                        rows,
                        init_d,
                        prep.lane_count(),
                        scale,
                        bias,
                    )
                })
                .expect("unprepared dynamic launch");
            let expected = read_f32(&client, out_ref);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{prefix} dynamic rows={rows} mismatch vs unprepared"
            );
        }

        // For Streaming, also test varying `reduced_extent` via `launch_dynamic`.
        if !prepared.prepared().is_held() {
            for (rows, d) in [(9usize, 1024usize), (23usize, 128usize)] {
                let data = make_data(rows * d, rows + d);
                let x_prep = client.create_from_slice(f32::as_bytes(&data));
                let out_prep = client.empty(rows * d * 4);
                // SAFETY: `build_compose_arg` matches the prepared ABI and covers `(rows, d)`.
                unsafe {
                    prepared.launch_dynamic(
                        &client,
                        rows,
                        d,
                        build_compose_arg(x_prep, out_prep.clone(), rows, d, lane_count, 3.0, -2.0),
                    )
                }
                .expect("streaming launch_dynamic succeeds");
                let got = read_f32(&client, out_prep);

                assert_eq!(
                    recorder.count_for(prepared.kernel().kernel_id()),
                    compiles_after_prepare,
                    "streaming launch_dynamic must not recompile"
                );

                let dyn_problem = ComposeRoutineProblem::dense(
                    &[rows, d],
                    1,
                    ReduceOperation::Sum,
                    F32,
                    F32,
                    4,
                    1,
                );
                let x_ref = client.create_from_slice(f32::as_bytes(&data));
                let out_ref = client.empty(rows * d * 4);
                candidate
                    .launch::<AffineCenterProgram>(&client, &dyn_problem, |prep| {
                        build_compose_arg(
                            x_ref.clone(),
                            out_ref.clone(),
                            rows,
                            d,
                            prep.lane_count(),
                            3.0,
                            -2.0,
                        )
                    })
                    .expect("unprepared streaming dynamic launch");
                let expected = read_f32(&client, out_ref);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "streaming launch_dynamic ({rows}x{d}) mismatch"
                );
            }

            // Misaligned reduced_extent when lane_count > 1 must be declined.
            if lane_count > 1 {
                let bad_d = init_d + 1;
                let x_bad = client.empty(4 * bad_d * 4);
                let out_bad = client.empty(4 * bad_d * 4);
                assert!(
                    // SAFETY: declined pre-launch due to misaligned `bad_d`.
                    unsafe {
                        prepared.launch_dynamic(
                            &client,
                            4,
                            bad_d,
                            build_compose_arg(x_bad, out_bad, 4, bad_d, lane_count, 1.0, 0.0),
                        )
                    }
                    .is_err(),
                    "misaligned dynamic reduced_extent must be declined"
                );
            }
        }
    }
}

#[test]
fn prepared_reduce_indexed_carrier_rebinds_indices_and_workspace() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let shape = [2usize, 4096];
    let out_shape = [2usize, 1];
    let axis = 1usize;
    let elements = ReduceElements {
        input: F32,
        accumulator: F32,
        out: F32,
    };
    let index_elem = ElemType::Int(cubecl::ir::IntKind::I32);
    let in_len = shape[0] * shape[1];
    let out_len = out_shape[0];
    let in_strides = Geometry::row_major(&shape).strides().to_vec();
    let out_strides = Geometry::row_major(&out_shape).strides().to_vec();

    let dummy_in = client.empty(in_len * 4);
    let dummy_val = client.empty(out_len * 4);
    let dummy_idx = client.empty(out_len * 4);
    let base_tensors = ReduceTensors::with_indices(
        &client,
        unsafe { TensorBinding::from_raw_parts(dummy_in, in_strides.clone().into(), shape.into()) },
        unsafe {
            TensorBinding::from_raw_parts(dummy_val, out_strides.clone().into(), out_shape.into())
        },
        unsafe {
            TensorBinding::from_raw_parts(dummy_idx, out_strides.clone().into(), out_shape.into())
        },
        axis,
        ReduceOperation::ArgMax,
        elements,
        index_elem,
    )
    .expect("indexed tensors")
    .with_workspace(alloc_workspace(
        &client,
        &shape,
        axis,
        ReduceOperation::ArgMax,
        elements,
    ));

    let candidate = ReduceCandidate::list(&hw)
        .into_iter()
        .find(|c| {
            c.name().starts_with("hypercube-last-arrival-reduce")
                && c.try_prepare_problem(base_tensors.problem()).is_ok()
        })
        .expect("applicable last-arrival candidate for ArgMax");

    let prepared = candidate
        .prepare_launch(&base_tensors)
        .expect("prepare_launch for indexed ArgMax succeeds");

    let data = make_data(in_len, 99);
    let in_ref = client.create_from_slice(f32::as_bytes(&data));
    let val_ref = client.empty(out_len * 4);
    let idx_ref = client.empty(out_len * 4);
    let ref_tensors = ReduceTensors::with_indices(
        &client,
        unsafe { TensorBinding::from_raw_parts(in_ref, in_strides.clone().into(), shape.into()) },
        unsafe {
            TensorBinding::from_raw_parts(
                val_ref.clone(),
                out_strides.clone().into(),
                out_shape.into(),
            )
        },
        unsafe {
            TensorBinding::from_raw_parts(
                idx_ref.clone(),
                out_strides.clone().into(),
                out_shape.into(),
            )
        },
        axis,
        ReduceOperation::ArgMax,
        elements,
        index_elem,
    )
    .expect("indexed tensors")
    .with_workspace(alloc_workspace(
        &client,
        &shape,
        axis,
        ReduceOperation::ArgMax,
        elements,
    ));
    candidate.launch(&ref_tensors).expect("unprepared ArgMax");
    let expected_vals = read_f32(&client, val_ref);
    let expected_idx = i32::from_bytes(&client.read_one(idx_ref).unwrap()).to_vec();

    let in_prep = client.create_from_slice(f32::as_bytes(&data));
    let val_prep = client.empty(out_len * 4);
    let idx_prep = client.empty(out_len * 4);
    let ws = alloc_workspace(&client, &shape, axis, ReduceOperation::ArgMax, elements);
    prepared
        .launch(
            &client,
            in_prep,
            val_prep.clone(),
            Some(idx_prep.clone()),
            Some(&ws),
        )
        .expect("prepared indexed ArgMax succeeds");
    let got_vals = read_f32(&client, val_prep);
    let got_idx = i32::from_bytes(&client.read_one(idx_prep).unwrap()).to_vec();
    assert_eq!(
        got_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected_vals
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
    assert_eq!(got_idx, expected_idx);

    // Omitting indices when prepared with indices must decline cleanly.
    let in_bad = client.empty(in_len * 4);
    let val_bad = client.empty(out_len * 4);
    assert!(
        prepared
            .launch(&client, in_bad, val_bad, None, Some(&ws))
            .is_err(),
        "missing indices handle must be declined"
    );
}

#[test]
fn prepared_compose_held_exact_multiple_declines_changed_reduced_extent() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    // 512 f32 elems = 128 vec4 lines, exact multiple of plane_dim (32).
    let rows = 8usize;
    let d = 512usize;
    let problem = ComposeRoutineProblem::dense(&[rows, d], 1, ReduceOperation::Sum, F32, F32, 4, 1);

    let candidate = ComposeCandidate::list(&hw)
        .into_iter()
        .find(|c| c.name().starts_with("plane-held") && c.try_prepare_problem(&problem).is_ok())
        .expect("applicable plane-held candidate");

    let dummy_x = client.empty(rows * d * 4);
    let dummy_out = client.empty(rows * d * 4);
    let prepared = candidate
        .prepare_launch::<AffineCenterProgram>(&client, &problem, |prep| {
            build_compose_arg(
                dummy_x.clone(),
                dummy_out.clone(),
                rows,
                d,
                prep.lane_count(),
                1.0,
                0.0,
            )
        })
        .expect("plane-held prepare succeeds");

    let lane_count = prepared.prepared().lane_count();
    let smaller_d = 256usize;
    let x_small = client.empty(rows * smaller_d * 4);
    let out_small = client.empty(rows * smaller_d * 4);
    assert!(
        // SAFETY: declined pre-launch due to exact_multiple mismatch.
        unsafe {
            prepared.launch_dynamic(
                &client,
                rows,
                smaller_d,
                build_compose_arg(x_small, out_small, rows, smaller_d, lane_count, 1.0, 0.0),
            )
        }
        .is_err(),
        "exact-multiple HeldRow prepared launch must decline changed reduced_extent"
    );

    // Zero rows / zero reduced_extent must always be declined.
    let z_x = client.empty(4);
    let z_out = client.empty(4);
    assert!(
        // SAFETY: declined pre-launch because rows == 0.
        unsafe {
            prepared.launch_with_rows(
                &client,
                0,
                build_compose_arg(z_x.clone(), z_out.clone(), 1, d, lane_count, 1.0, 0.0),
            )
        }
        .is_err(),
        "zero rows must be declined"
    );
    assert!(
        // SAFETY: declined pre-launch because reduced_extent == 0.
        unsafe {
            prepared.launch_dynamic(
                &client,
                rows,
                0,
                build_compose_arg(z_x, z_out, rows, 1, lane_count, 1.0, 0.0),
            )
        }
        .is_err(),
        "zero reduced_extent must be declined"
    );
}

#[test]
fn prepared_compose_non_exact_multiple_held_row_launch_dynamic_bounds() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    // 400 f32 elems = 100 vec4 lines, not a multiple of 32 -> non-exact-multiple HeldRow
    // with lines_per_unit = 4, capacity = 128 lines (512 f32 elems).
    let rows = 8usize;
    let d = 400usize;
    let problem = ComposeRoutineProblem::dense(&[rows, d], 1, ReduceOperation::Sum, F32, F32, 4, 1);

    let candidate = ComposeCandidate::list(&hw)
        .into_iter()
        .find(|c| c.name().starts_with("plane-held") && c.try_prepare_problem(&problem).is_ok())
        .expect("applicable plane-held candidate");

    let dummy_x = client.empty(rows * d * 4);
    let dummy_out = client.empty(rows * d * 4);
    let prepared = candidate
        .prepare_launch::<AffineCenterProgram>(&client, &problem, |prep| {
            build_compose_arg(
                dummy_x.clone(),
                dummy_out.clone(),
                rows,
                d,
                prep.lane_count(),
                1.0,
                0.0,
            )
        })
        .expect("non-exact-multiple plane-held prepare succeeds");

    let ComposeMode::Held(shape) = prepared.prepared().blueprint().mode else {
        panic!("expected Held mode");
    };
    assert!(
        !shape.exact_multiple,
        "test shape must exercise non-exact-multiple HeldRow"
    );
    let lane_count = prepared.prepared().lane_count();

    // Smaller aligned extent within capacity must succeed and match unprepared bit-for-bit.
    let small_d = 256usize;
    let small_rows = 5usize;
    let data = make_data(small_rows * small_d, 71);
    let x_prep = client.create_from_slice(f32::as_bytes(&data));
    let out_prep = client.empty(small_rows * small_d * 4);
    // SAFETY: `build_compose_arg` matches the prepared ABI and covers `(small_rows, small_d)`.
    unsafe {
        prepared.launch_dynamic(
            &client,
            small_rows,
            small_d,
            build_compose_arg(
                x_prep,
                out_prep.clone(),
                small_rows,
                small_d,
                lane_count,
                2.0,
                -1.0,
            ),
        )
    }
    .expect("non-exact-multiple HeldRow launch_dynamic within capacity succeeds");
    let got = read_f32(&client, out_prep);

    let ref_problem = ComposeRoutineProblem::dense(
        &[small_rows, small_d],
        1,
        ReduceOperation::Sum,
        F32,
        F32,
        4,
        1,
    );
    let x_ref = client.create_from_slice(f32::as_bytes(&data));
    let out_ref = client.empty(small_rows * small_d * 4);
    candidate
        .launch::<AffineCenterProgram>(&client, &ref_problem, |prep| {
            build_compose_arg(
                x_ref.clone(),
                out_ref.clone(),
                small_rows,
                small_d,
                prep.lane_count(),
                2.0,
                -1.0,
            )
        })
        .expect("unprepared reference launch");
    let expected = read_f32(&client, out_ref);
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );

    // Extent exceeding `lines_per_unit * units` capacity must be declined.
    let over_d = (shape.lines_per_unit * shape.units + 1) * lane_count;
    let x_over = client.empty(rows * over_d * 4);
    let out_over = client.empty(rows * over_d * 4);
    assert!(
        // SAFETY: declined pre-launch because `over_d` exceeds HeldRow capacity.
        unsafe {
            prepared.launch_dynamic(
                &client,
                rows,
                over_d,
                build_compose_arg(x_over, out_over, rows, over_d, lane_count, 1.0, 0.0),
            )
        }
        .is_err(),
        "HeldRow launch_dynamic past capacity must be declined"
    );
}
