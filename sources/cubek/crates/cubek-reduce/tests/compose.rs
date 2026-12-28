//! Unit and CUDA integration tests for `cubek_reduce::compose`:
//! - All 4 cooperative ownership topologies (`Unit`, `CubeGroups`, `Plane`, `Cube`) in both
//!   `HeldRow` and `Streaming` modes for Milestone 1 `K = 1` workloads
//! - Milestone 2A multi-reduction `ComposeProgram` workloads:
//!   - `K = 2` dependent Softmax with dead-slot reuse (`x` overwritten by `exp(x - m)`)
//!   - `K = 2` dependent exact small-integer two-pass variance (`sum -> sum`)
//!   - `K = 1, M = 2` parallel `[Min, Max]` with `NaN`/`±inf`/`-0.0` propagation
//!   - `K = 2` outer-only LogSumExp (`has_final_element_stage = false`, persistent `outer_words`)
//! - Candidate enumeration, `prepared_group` deduplication, `KernelEstimate`, register/line budget
//!   declines, non-contiguous axis declines, and `select_by_rule` transitions.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::Geometry;
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube};
use cubek_reduce::ReduceOperation;
use cubek_reduce::compose::{
    BarrierSpec, ComposeCandidate, ComposePrepared, ComposeProgram, ComposeRoutineProblem,
    ComposeSpec, HeldPair, HeldSlotSpec, NoHeldFamily, ReduceItemSpec, RetentionSummary,
    VectorHeldFamily, VectorPairHeldFamily,
};
use cubek_std::{Hardware, devices};

const F32: ElemType = ElemType::Float(FloatKind::F32);
const F64: ElemType = ElemType::Float(FloatKind::F64);

// ===========================================================================
// Test workload 1: Row-centering with dual-scope stores (K = 1, M = 1)
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct RowCenterArg {
    x: &'static [f32],
    mean_out: &'static mut [f32],
    out: &'static mut [f32],
    lines_per_row: usize,
    inv_d: f32,
}

struct RowCenterProgram;

#[cube]
impl ComposeProgram for RowCenterProgram {
    type Arg = RowCenterArg;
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
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        let mean = f32::cast_from(*reduced_results.index(0usize)) * arg.inv_d;
        arg.mean_out[row] = mean;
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
        let centered = *held - Vector::<f32, N>::new(mean);
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = centered;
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
        let centered = x - Vector::<f32, N>::new(mean);
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = centered;
    }
}

// ===========================================================================
// Test workload 2: RMSNorm dx shape (K = 1, 2 held slots, 2 broadcast outer words)
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct RmsDxArg {
    dy: &'static [f32],
    w: &'static [f32],
    x: &'static [f32],
    rstd: &'static [f32],
    dx: &'static mut [f32],
    lines_per_row: usize,
    inv_d: f32,
}

struct RmsDxProgram;

#[cube]
impl ComposeProgram for RmsDxProgram {
    type Arg = RmsDxArg;
    type Held = VectorPairHeldFamily<f32, f32>;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> HeldPair<f32, f32, N> {
        HeldPair::new(Vector::new(0.0f32), Vector::new(0.0f32))
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut HeldPair<f32, f32, N>,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let dy = arg.dy.as_vectorized().with_vector_size::<N>()[idx];
        let w = arg.w.as_vectorized().with_vector_size::<N>()[line];
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let tmp2 = dy * w;
        *held = HeldPair::new(tmp2, x);
        reduced_inputs.push(Vector::<Acc, N>::cast_from(tmp2 * x));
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
        let dy = arg.dy.as_vectorized().with_vector_size::<N>()[idx];
        let w = arg.w.as_vectorized().with_vector_size::<N>()[line];
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        reduced_inputs.push(Vector::<Acc, N>::cast_from((dy * w) * x));
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        let r = arg.rstd[row];
        let s = f32::cast_from(*reduced_results.index(0usize));
        let c = s * (r * r) * arg.inv_d;
        *outer_words.index_mut(0usize) = u32::reinterpret(r);
        *outer_words.index_mut(1usize) = u32::reinterpret(c);
    }

    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &HeldPair<f32, f32, N>,
        outer_words: &Sequence<u32>,
    ) {
        let r = f32::reinterpret(*outer_words.index(0usize));
        let c = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let dx = Vector::<f32, N>::new(r) * (held.first - held.second * Vector::<f32, N>::new(c));
        arg.dx.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = dx;
    }

    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    ) {
        let r = f32::reinterpret(*outer_words.index(0usize));
        let c = f32::reinterpret(*outer_words.index(1usize));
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
// Test workload 3: K = 2 Softmax with dead-slot reuse (Max -> Sum -> Div)
//   B0: retain x in held; reduce Max(x) -> outer_words[0] = m
//   B1: read x from held, overwrite held = exp(x - m) (dead-slot reuse!);
//       reduce Sum(exp(x - m)) -> outer_words[1] = 1/s
//   Final: out = held * inv_s (no second exp() in HeldRow!)
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct SoftmaxArg {
    x: &'static [f32],
    out: &'static mut [f32],
    lines_per_row: usize,
}

struct SoftmaxProgram;

#[cube]
impl ComposeProgram for SoftmaxProgram {
    type Arg = SoftmaxArg;
    type Held = VectorHeldFamily<f32>;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> Vector<f32, N> {
        Vector::new(0.0f32)
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut Vector<f32, N>,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        if comptime!(barrier == 0usize) {
            let idx = row * arg.lines_per_row + line;
            let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
            *held = x;
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
        } else {
            let m = f32::reinterpret(*outer_words.index(0usize));
            let e = Vector::exp(*held - Vector::<f32, N>::new(m));
            // Dead-slot reuse: x dies here, e lives into eval_final_held in the same slot.
            *held = e;
            reduced_inputs.push(Vector::<Acc, N>::cast_from(e));
        }
    }

    fn eval_barrier_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        if comptime!(barrier == 0usize) {
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
        } else {
            let m = f32::reinterpret(*outer_words.index(0usize));
            let e = Vector::exp(x - Vector::<f32, N>::new(m));
            reduced_inputs.push(Vector::<Acc, N>::cast_from(e));
        }
    }

    fn eval_outer<Acc: Numeric>(
        _arg: &mut Self::Arg,
        _row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] barrier: usize,
    ) {
        let r = f32::cast_from(*reduced_results.index(0usize));
        if comptime!(barrier == 0usize) {
            *outer_words.index_mut(0usize) = u32::reinterpret(r);
        } else {
            *outer_words.index_mut(1usize) = u32::reinterpret(1.0f32 / r);
        }
    }

    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &Vector<f32, N>,
        outer_words: &Sequence<u32>,
    ) {
        let inv_s = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] =
            *held * Vector::<f32, N>::new(inv_s);
    }

    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    ) {
        let m = f32::reinterpret(*outer_words.index(0usize));
        let inv_s = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let e = Vector::exp(x - Vector::<f32, N>::new(m));
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] =
            e * Vector::<f32, N>::new(inv_s);
    }
}

// ===========================================================================
// Test workload 4: K = 2 Exact small-integer two-pass variance + centered out
//   B0: sum(x) -> mean = s0 * inv_d -> outer_words[0], mean_out[row]
//   B1: sum((x - mean)^2) -> var = s1 * inv_d -> outer_words[1], var_out[row]
//   Final: out[row, col] = (x - mean) + var
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct TwoPassVarArg {
    x: &'static [f32],
    mean_out: &'static mut [f32],
    var_out: &'static mut [f32],
    out: &'static mut [f32],
    lines_per_row: usize,
    inv_d: f32,
}

struct TwoPassVarProgram;

#[cube]
impl ComposeProgram for TwoPassVarProgram {
    type Arg = TwoPassVarArg;
    type Held = VectorHeldFamily<f32>;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> Vector<f32, N> {
        Vector::new(0.0f32)
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut Vector<f32, N>,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        if comptime!(barrier == 0usize) {
            let idx = row * arg.lines_per_row + line;
            let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
            *held = x;
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
        } else {
            let mean = f32::reinterpret(*outer_words.index(0usize));
            let d = *held - Vector::<f32, N>::new(mean);
            *held = d;
            reduced_inputs.push(Vector::<Acc, N>::cast_from(d * d));
        }
    }

    fn eval_barrier_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        if comptime!(barrier == 0usize) {
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
        } else {
            let mean = f32::reinterpret(*outer_words.index(0usize));
            let d = x - Vector::<f32, N>::new(mean);
            reduced_inputs.push(Vector::<Acc, N>::cast_from(d * d));
        }
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] barrier: usize,
    ) {
        let val = f32::cast_from(*reduced_results.index(0usize)) * arg.inv_d;
        if comptime!(barrier == 0usize) {
            arg.mean_out[row] = val;
            *outer_words.index_mut(0usize) = u32::reinterpret(val);
        } else {
            arg.var_out[row] = val;
            *outer_words.index_mut(1usize) = u32::reinterpret(val);
        }
    }

    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &Vector<f32, N>,
        outer_words: &Sequence<u32>,
    ) {
        let var = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] =
            *held + Vector::<f32, N>::new(var);
    }

    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    ) {
        let mean = f32::reinterpret(*outer_words.index(0usize));
        let var = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] =
            (x - Vector::<f32, N>::new(mean)) + Vector::<f32, N>::new(var);
    }
}

// ===========================================================================
// Test workload 5: K = 1, M = 2 Parallel [Min, Max] + NaN propagation
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct MinMaxArg {
    x: &'static [f32],
    min_out: &'static mut [f32],
    max_out: &'static mut [f32],
    out: &'static mut [f32],
    lines_per_row: usize,
}

struct MinMaxProgram;

#[cube]
impl ComposeProgram for MinMaxProgram {
    type Arg = MinMaxArg;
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
        let v = Vector::<Acc, N>::cast_from(x);
        reduced_inputs.push(v);
        reduced_inputs.push(v);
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
        let v = Vector::<Acc, N>::cast_from(x);
        reduced_inputs.push(v);
        reduced_inputs.push(v);
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        let lo = f32::cast_from(*reduced_results.index(0usize));
        let hi = f32::cast_from(*reduced_results.index(1usize));
        arg.min_out[row] = lo;
        arg.max_out[row] = hi;
        *outer_words.index_mut(0usize) = u32::reinterpret(lo);
        *outer_words.index_mut(1usize) = u32::reinterpret(hi - lo + 1.0f32);
    }

    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &Vector<f32, N>,
        outer_words: &Sequence<u32>,
    ) {
        let lo = f32::reinterpret(*outer_words.index(0usize));
        let denom = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] =
            (*held - Vector::<f32, N>::new(lo)) / Vector::<f32, N>::new(denom);
    }

    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    ) {
        let lo = f32::reinterpret(*outer_words.index(0usize));
        let denom = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        arg.out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] =
            (x - Vector::<f32, N>::new(lo)) / Vector::<f32, N>::new(denom);
    }
}

// ===========================================================================
// Test workload 6: K = 2 Outer-only LogSumExp (has_final_element_stage = false)
//   B0: Max(x) -> outer_words[0] = m
//   B1: Sum(exp(x - m)) -> PerOuter(1) reads outer_words[0], stores m + ln(s)
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct LogSumExpArg {
    x: &'static [f32],
    out: &'static mut [f32],
    lines_per_row: usize,
}

struct LogSumExpProgram;

#[cube]
impl ComposeProgram for LogSumExpProgram {
    type Arg = LogSumExpArg;
    type Held = VectorHeldFamily<f32>;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> Vector<f32, N> {
        Vector::new(0.0f32)
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut Vector<f32, N>,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        if comptime!(barrier == 0usize) {
            let idx = row * arg.lines_per_row + line;
            let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
            *held = x;
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
        } else {
            let m = f32::reinterpret(*outer_words.index(0usize));
            let e = Vector::exp(*held - Vector::<f32, N>::new(m));
            reduced_inputs.push(Vector::<Acc, N>::cast_from(e));
        }
    }

    fn eval_barrier_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        if comptime!(barrier == 0usize) {
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
        } else {
            let m = f32::reinterpret(*outer_words.index(0usize));
            let e = Vector::exp(x - Vector::<f32, N>::new(m));
            reduced_inputs.push(Vector::<Acc, N>::cast_from(e));
        }
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] barrier: usize,
    ) {
        let r = f32::cast_from(*reduced_results.index(0usize));
        if comptime!(barrier == 0usize) {
            *outer_words.index_mut(0usize) = u32::reinterpret(r);
        } else {
            let m = f32::reinterpret(*outer_words.index(0usize));
            arg.out[row] = m + f32::ln(r);
        }
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &Vector<f32, N>,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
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
        .launch::<RowCenterProgram>(client, &problem, |prep: &ComposePrepared| {
            let lines = problem.lines_per_row(prep.lane_count());
            RowCenterArgLaunch::new(
                unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), total_elems) },
                unsafe { BufferArg::from_raw_parts(mean_gpu.handle.clone(), rows) },
                unsafe { BufferArg::from_raw_parts(out_gpu.handle.clone(), total_elems) },
                lines,
                inv_d,
            )
        })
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
        .launch::<RmsDxProgram>(client, &problem, |prep| {
            let lines = problem.lines_per_row(prep.lane_count());
            RmsDxArgLaunch::new(
                unsafe { BufferArg::from_raw_parts(dy_gpu.handle.clone(), total_elems) },
                unsafe { BufferArg::from_raw_parts(w_gpu.handle.clone(), cols) },
                unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), total_elems) },
                unsafe { BufferArg::from_raw_parts(rstd_gpu.handle.clone(), rows) },
                unsafe { BufferArg::from_raw_parts(dx_gpu.handle.clone(), total_elems) },
                lines,
                inv_d,
            )
        })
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
// Milestone 1 K = 1 regression tests (all 4 topologies, HeldRow + Streaming)
// ===========================================================================

#[test]
fn compose_exact_small_integers_all_applicable_candidates() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);
    assert!(!candidates.is_empty());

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
// Milestone 2A GPU tests (Task 2.1 + 2.3: K = 2, M = 2, Max/Min NaN,
// dead-slot reuse, outer-only across ALL 4 topologies + Halving, HeldRow + Streaming)
// ===========================================================================

#[test]
fn compose_k2_softmax_dead_slot_reuse_on_gpu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);
    let no_plane_hw = devices::lacking_every_feature(hw.clone());
    let halving_cands: Vec<ComposeCandidate> = ComposeCandidate::list(&no_plane_hw)
        .into_iter()
        .filter(|c| {
            c.name() == "cube-groups-held units=16" || c.name() == "cube-groups-streaming units=16"
        })
        .collect();

    let spec = ComposeSpec {
        barriers: vec![
            BarrierSpec::with_outer_slice(vec![ReduceItemSpec::scalar(ReduceOperation::Max)], 0, 1),
            BarrierSpec::with_outer_slice(vec![ReduceItemSpec::scalar(ReduceOperation::Sum)], 1, 1),
        ],
        total_outer_live_words: 2,
        has_final_element_stage: true,
    };
    let retention = RetentionSummary {
        held_slots: vec![HeldSlotSpec { elem: F32 }],
        peak_held_bytes_per_elem: 4,
        held_read_bytes_per_elem: 4,
        streaming_read_bytes_per_elem: 12,
        write_bytes_per_elem: 4,
        streaming_recompute_ops_per_elem: 4,
    };

    // Short-medium shape (rows=17, cols=64) exercises all 4 topologies + Halving in Held & Streaming;
    // uneven shape (rows=5, cols=773) exercises tail guards across topologies.
    for &(rows, cols, check_all_families) in &[(17usize, 64usize, true), (5, 773, false)] {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.25)
            .collect();
        let problem = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            spec.clone(),
            F32,
            F32,
            retention.clone(),
        );
        let canary = -77777.5f32;
        let pad = 64usize;

        let mut ran_families: Vec<String> = Vec::new();
        let all_cands: Vec<&ComposeCandidate> =
            candidates.iter().chain(halving_cands.iter()).collect();
        for cand in all_cands {
            if cand.try_prepare_problem(&problem).is_err() {
                continue;
            }
            let name = cand.name();
            let mut out_init = vec![canary; rows * cols + pad];
            for v in &mut out_init[..rows * cols] {
                *v = 0.0;
            }
            let x_gpu = upload_f32(&client, &data);
            let out_gpu = upload_f32(&client, &out_init);
            let total = rows * cols;
            cand.launch::<SoftmaxProgram>(&client, &problem, |prep| {
                let lines = problem.lines_per_row(prep.lane_count());
                SoftmaxArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), total) },
                    unsafe { BufferArg::from_raw_parts(out_gpu.handle.clone(), total) },
                    lines,
                )
            })
            .unwrap_or_else(|e| panic!("{name} softmax ({rows}x{cols}) launch failed: {e}"));

            let got = read_f32(&client, &out_gpu);
            for &v in &got[total..] {
                assert_eq!(v, canary, "{name} corrupted canary");
            }
            for r in 0..rows {
                let row = &data[r * cols..(r + 1) * cols];
                let m = row
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, |a, b| a.max(b as f64));
                let exps: Vec<f64> = row.iter().map(|&v| ((v as f64) - m).exp()).collect();
                let s: f64 = exps.iter().sum();
                for c in 0..cols {
                    let want = exps[c] / s;
                    let err = (got[r * cols + c] as f64 - want).abs();
                    assert!(
                        err <= 1e-6,
                        "{name} softmax ({rows}x{cols}) [{r},{c}]: got {} want {want} err {err}",
                        got[r * cols + c]
                    );
                }
            }
            ran_families.push(name.to_string());
        }
        if check_all_families {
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
                    "missing {prefix} in softmax ({rows}x{cols}); ran: {ran_families:?}"
                );
            }
        }
    }
}

#[test]
fn compose_k2_exact_small_integers_on_gpu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);
    let no_plane_hw = devices::lacking_every_feature(hw.clone());
    let halving_cands: Vec<ComposeCandidate> = ComposeCandidate::list(&no_plane_hw)
        .into_iter()
        .filter(|c| {
            c.name() == "cube-groups-held units=16" || c.name() == "cube-groups-streaming units=16"
        })
        .collect();

    let rows = 19usize;
    let cols = 64usize;
    // Small integers in [-3, 3]: mean (div by 64) and (x - mean)^2 sum are exact in f32!
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 7 + 3) % 7) as i32 - 3) as f32)
        .collect();
    let spec = ComposeSpec {
        barriers: vec![
            BarrierSpec::with_outer_slice(vec![ReduceItemSpec::scalar(ReduceOperation::Sum)], 0, 1),
            BarrierSpec::with_outer_slice(vec![ReduceItemSpec::scalar(ReduceOperation::Sum)], 1, 1),
        ],
        total_outer_live_words: 2,
        has_final_element_stage: true,
    };
    let retention = RetentionSummary::simple(F32, 4, 4, 4);
    let problem =
        ComposeRoutineProblem::dense_composed(&[rows, cols], 1, spec, F32, F32, retention);

    let mut ran: Vec<String> = Vec::new();
    for cand in candidates.iter().chain(halving_cands.iter()) {
        if cand.try_prepare_problem(&problem).is_err() {
            continue;
        }
        let name = cand.name();
        let x_gpu = upload_f32(&client, &data);
        let mean_gpu = upload_f32(&client, &vec![0.0f32; rows]);
        let var_gpu = upload_f32(&client, &vec![0.0f32; rows]);
        let out_gpu = upload_f32(&client, &vec![0.0f32; rows * cols]);
        let total = rows * cols;
        cand.launch::<TwoPassVarProgram>(&client, &problem, |prep| {
            let lines = problem.lines_per_row(prep.lane_count());
            TwoPassVarArgLaunch::new(
                unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), total) },
                unsafe { BufferArg::from_raw_parts(mean_gpu.handle.clone(), rows) },
                unsafe { BufferArg::from_raw_parts(var_gpu.handle.clone(), rows) },
                unsafe { BufferArg::from_raw_parts(out_gpu.handle.clone(), total) },
                lines,
                1.0f32 / cols as f32,
            )
        })
        .unwrap();

        let mean_got = read_f32(&client, &mean_gpu);
        let var_got = read_f32(&client, &var_gpu);
        let out_got = read_f32(&client, &out_gpu);
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            let m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
            let v: f64 = row
                .iter()
                .map(|&x| (x as f64 - m) * (x as f64 - m))
                .sum::<f64>()
                / cols as f64;
            assert_eq!(mean_got[r] as f64, m, "{name} row {r} exact mean");
            assert_eq!(var_got[r] as f64, v, "{name} row {r} exact var");
            for c in 0..cols {
                let want = (row[c] as f64 - m) + v;
                assert_eq!(out_got[r * cols + c] as f64, want, "{name} [{r},{c}] exact");
            }
        }
        ran.push(name.to_string());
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
            ran.iter().any(|n| n.starts_with(prefix)),
            "missing {prefix}; ran: {ran:?}"
        );
    }
}

#[test]
fn compose_parallel_m2_minmax_and_nan_propagation_on_gpu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);
    let no_plane_hw = devices::lacking_every_feature(hw.clone());
    let halving_cands: Vec<ComposeCandidate> = ComposeCandidate::list(&no_plane_hw)
        .into_iter()
        .filter(|c| {
            c.name() == "cube-groups-held units=16" || c.name() == "cube-groups-streaming units=16"
        })
        .collect();

    // Test BOTH cols = 48 (vectorized N = 4 + unit-held within 64-reg budget across all 4
    // topologies & Halving) and cols = 131 (uneven scalar tail)!
    for &(rows, cols, expect_unit_held) in &[(8usize, 48usize, true), (8, 131, false)] {
        let mut data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 11 + 2) % 19) as f32) - 9.0)
            .collect();
        // Row 1: single NaN must propagate to both Min and Max!
        data[cols + (cols / 2 + 1)] = f32::NAN;
        // Row 2: -inf and +inf
        data[2 * cols + 5] = f32::NEG_INFINITY;
        data[2 * cols + cols - 3] = f32::INFINITY;
        // Row 3: all -inf (must stay -inf under Max, never replaced by finite min!)
        for c in 0..cols {
            data[3 * cols + c] = f32::NEG_INFINITY;
        }

        let spec = ComposeSpec {
            barriers: vec![BarrierSpec::with_outer_slice(
                vec![
                    ReduceItemSpec::scalar(ReduceOperation::Min),
                    ReduceItemSpec::scalar(ReduceOperation::Max),
                ],
                0,
                2,
            )],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        };
        let retention = RetentionSummary::simple(F32, 4, 4, 4);
        let problem =
            ComposeRoutineProblem::dense_composed(&[rows, cols], 1, spec, F32, F32, retention);

        let mut ran: Vec<String> = Vec::new();
        for cand in candidates.iter().chain(halving_cands.iter()) {
            if cand.try_prepare_problem(&problem).is_err() {
                continue;
            }
            let name = cand.name();
            let x_gpu = upload_f32(&client, &data);
            let min_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let max_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let out_gpu = upload_f32(&client, &vec![0.0f32; rows * cols]);
            let total = rows * cols;
            cand.launch::<MinMaxProgram>(&client, &problem, |prep| {
                let lines = problem.lines_per_row(prep.lane_count());
                MinMaxArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), total) },
                    unsafe { BufferArg::from_raw_parts(min_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(max_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(out_gpu.handle.clone(), total) },
                    lines,
                )
            })
            .unwrap();

            let mins = read_f32(&client, &min_gpu);
            let maxs = read_f32(&client, &max_gpu);
            let outs = read_f32(&client, &out_gpu);

            // Row 1: NaN propagated
            assert!(
                mins[1].is_nan(),
                "{name} ({cols}) Min dropped NaN: {}",
                mins[1]
            );
            assert!(
                maxs[1].is_nan(),
                "{name} ({cols}) Max dropped NaN: {}",
                maxs[1]
            );
            // Row 2: -inf / +inf
            assert!(
                mins[2].is_infinite() && mins[2].is_sign_negative(),
                "{name}"
            );
            assert!(
                maxs[2].is_infinite() && maxs[2].is_sign_positive(),
                "{name}"
            );
            // Row 3: all -inf stays -inf under Max
            assert!(
                maxs[3].is_infinite() && maxs[3].is_sign_negative(),
                "{name}"
            );
            assert!(
                mins[3].is_infinite() && mins[3].is_sign_negative(),
                "{name}"
            );
            // Finite rows (0, 4..8): exact min, max, and normalized output
            for r in [0, 4, 5, 6, 7] {
                let row = &data[r * cols..(r + 1) * cols];
                let lo = row.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(mins[r], lo, "{name} ({cols}) row {r} min");
                assert_eq!(maxs[r], hi, "{name} ({cols}) row {r} max");
                for c in 0..cols {
                    let want = (row[c] - lo) / (hi - lo + 1.0);
                    assert!(
                        (outs[r * cols + c] - want).abs() <= 1e-6,
                        "{name} [{r},{c}]"
                    );
                }
            }
            ran.push(name.to_string());
        }
        let mut expected_prefixes = vec![
            "unit-streaming",
            "cube-groups-held",
            "cube-groups-streaming",
            "plane-held",
            "plane-streaming",
            "cube-held",
            "cube-streaming",
        ];
        if expect_unit_held {
            expected_prefixes.push("unit-held");
        }
        for prefix in expected_prefixes {
            assert!(
                ran.iter().any(|n| n.starts_with(prefix)),
                "missing {prefix} at cols={cols}; ran: {ran:?}"
            );
        }
    }
}

// ===========================================================================
// Test workload 7: K = 2 varying M = [2, 1] with Mean + Prod -> Sum (outer-only)
//   B0: item 0 = Mean(x), item 1 = Prod(1 + x * 0.01) -> outer_words[0..2]
//   B1: item 0 = Sum((x - mean) * prod) -> outer_out[row]
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct MeanProdArg {
    x: &'static [f32],
    out: &'static mut [f32],
    lines_per_row: usize,
}

struct MeanProdProgram;

#[cube]
impl ComposeProgram for MeanProdProgram {
    type Arg = MeanProdArg;
    type Held = VectorHeldFamily<f32>;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> Vector<f32, N> {
        Vector::<f32, N>::new(0.0f32)
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut Vector<f32, N>,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        if comptime!(barrier == 0usize) {
            let idx = row * arg.lines_per_row + line;
            let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
            *held = x;
            let p = Vector::<f32, N>::new(1.0f32) + x * Vector::<f32, N>::new(0.01f32);
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
            reduced_inputs.push(Vector::<Acc, N>::cast_from(p));
        } else {
            let m = f32::reinterpret(*outer_words.index(0usize));
            let pr = f32::reinterpret(*outer_words.index(1usize));
            let val = (*held - Vector::<f32, N>::new(m)) * Vector::<f32, N>::new(pr);
            reduced_inputs.push(Vector::<Acc, N>::cast_from(val));
        }
    }

    fn eval_barrier_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        if comptime!(barrier == 0usize) {
            let p = Vector::<f32, N>::new(1.0f32) + x * Vector::<f32, N>::new(0.01f32);
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
            reduced_inputs.push(Vector::<Acc, N>::cast_from(p));
        } else {
            let m = f32::reinterpret(*outer_words.index(0usize));
            let pr = f32::reinterpret(*outer_words.index(1usize));
            let val = (x - Vector::<f32, N>::new(m)) * Vector::<f32, N>::new(pr);
            reduced_inputs.push(Vector::<Acc, N>::cast_from(val));
        }
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] barrier: usize,
    ) {
        if comptime!(barrier == 0usize) {
            let mean = f32::cast_from(*reduced_results.index(0usize));
            let prod = f32::cast_from(*reduced_results.index(1usize));
            *outer_words.index_mut(0usize) = u32::reinterpret(mean);
            *outer_words.index_mut(1usize) = u32::reinterpret(prod);
        } else {
            let s = f32::cast_from(*reduced_results.index(0usize));
            let prod = f32::reinterpret(*outer_words.index(1usize));
            arg.out[row] = s + prod;
        }
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &Vector<f32, N>,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
    }
}

#[test]
fn compose_mean_prod_and_varying_mk_across_barriers_on_gpu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);
    let no_plane_hw = devices::lacking_every_feature(hw.clone());
    let halving_cands: Vec<ComposeCandidate> = ComposeCandidate::list(&no_plane_hw)
        .into_iter()
        .filter(|c| {
            c.name() == "cube-groups-held units=16" || c.name() == "cube-groups-streaming units=16"
        })
        .collect();

    let rows = 13usize;
    let cols = 48usize;
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 7 + 1) % 9) as f32 - 4.0) * 0.25)
        .collect();
    let spec = ComposeSpec {
        barriers: vec![
            BarrierSpec::with_outer_slice(
                vec![
                    ReduceItemSpec::scalar(ReduceOperation::Mean),
                    ReduceItemSpec::scalar(ReduceOperation::Prod),
                ],
                0,
                2,
            ),
            BarrierSpec::with_outer_slice(vec![ReduceItemSpec::scalar(ReduceOperation::Sum)], 2, 0),
        ],
        total_outer_live_words: 2,
        has_final_element_stage: false,
    };
    let retention = RetentionSummary {
        held_slots: vec![HeldSlotSpec { elem: F32 }],
        peak_held_bytes_per_elem: 4,
        held_read_bytes_per_elem: 4,
        streaming_read_bytes_per_elem: 8,
        write_bytes_per_elem: 0,
        streaming_recompute_ops_per_elem: 0,
    };
    let problem =
        ComposeRoutineProblem::dense_composed(&[rows, cols], 1, spec, F32, F32, retention);

    // Also verify invalid scalar arity is declined cleanly by `prepare_setting`.
    let bad_spec = ComposeSpec {
        barriers: vec![BarrierSpec::new(
            vec![ReduceItemSpec {
                kind: cubek_microkernel::compose::ReduceItemKind::Scalar(ReduceOperation::Sum),
                input_arity: 1,
                accumulator_state_arity: 1,
                result_arity: 0,
            }],
            0,
        )],
        total_outer_live_words: 0,
        has_final_element_stage: false,
    };
    let bad_prob = ComposeRoutineProblem::dense_composed(
        &[rows, cols],
        1,
        bad_spec,
        F32,
        F32,
        RetentionSummary::simple(F32, 0, 4, 0),
    );
    assert!(
        candidates
            .iter()
            .all(|c| c.try_prepare_problem(&bad_prob).is_err())
    );

    let mut ran: Vec<String> = Vec::new();
    for cand in candidates.iter().chain(halving_cands.iter()) {
        if cand.try_prepare_problem(&problem).is_err() {
            continue;
        }
        let name = cand.name();
        let x_gpu = upload_f32(&client, &data);
        let out_gpu = upload_f32(&client, &vec![0.0f32; rows]);
        cand.launch::<MeanProdProgram>(&client, &problem, |prep| {
            let lines = problem.lines_per_row(prep.lane_count());
            MeanProdArgLaunch::new(
                unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows * cols) },
                unsafe { BufferArg::from_raw_parts(out_gpu.handle.clone(), rows) },
                lines,
            )
        })
        .unwrap();

        let got = read_f32(&client, &out_gpu);
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            let mean: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
            let prod: f64 = row.iter().map(|&v| 1.0 + (v as f64) * 0.01).product();
            let s: f64 = row.iter().map(|&v| ((v as f64) - mean) * prod).sum();
            let want = s + prod;
            assert!(
                (got[r] as f64 - want).abs() <= 1e-4,
                "{name} mean_prod row {r}: got {} want {want}",
                got[r]
            );
        }
        ran.push(name.to_string());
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
            ran.iter().any(|n| n.starts_with(prefix)),
            "missing {prefix} in mean_prod; ran: {ran:?}"
        );
    }
}

#[test]
fn compose_k2_outer_only_logsumexp_on_gpu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);
    let no_plane_hw = devices::lacking_every_feature(hw.clone());
    let halving_cands: Vec<ComposeCandidate> = ComposeCandidate::list(&no_plane_hw)
        .into_iter()
        .filter(|c| {
            c.name() == "cube-groups-held units=16" || c.name() == "cube-groups-streaming units=16"
        })
        .collect();

    let rows = 21usize;
    let cols = 64usize;
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 17 + 1) % 31) as f32 - 15.0) * 0.2)
        .collect();
    let spec = ComposeSpec {
        barriers: vec![
            BarrierSpec::with_outer_slice(vec![ReduceItemSpec::scalar(ReduceOperation::Max)], 0, 1),
            BarrierSpec::with_outer_slice(vec![ReduceItemSpec::scalar(ReduceOperation::Sum)], 1, 0),
        ],
        total_outer_live_words: 1,
        has_final_element_stage: false,
    };
    let retention = RetentionSummary {
        held_slots: vec![HeldSlotSpec { elem: F32 }],
        peak_held_bytes_per_elem: 4,
        held_read_bytes_per_elem: 4,
        streaming_read_bytes_per_elem: 8,
        write_bytes_per_elem: 0,
        streaming_recompute_ops_per_elem: 0,
    };
    let problem =
        ComposeRoutineProblem::dense_composed(&[rows, cols], 1, spec, F32, F32, retention);

    let canary = -55555.25f32;
    let pad = 32usize;
    let mut ran: Vec<String> = Vec::new();
    for cand in candidates.iter().chain(halving_cands.iter()) {
        if cand.try_prepare_problem(&problem).is_err() {
            continue;
        }
        let name = cand.name();
        let mut out_init = vec![canary; rows + pad];
        for v in &mut out_init[..rows] {
            *v = 0.0;
        }
        let x_gpu = upload_f32(&client, &data);
        let out_gpu = upload_f32(&client, &out_init);
        cand.launch::<LogSumExpProgram>(&client, &problem, |prep| {
            let lines = problem.lines_per_row(prep.lane_count());
            LogSumExpArgLaunch::new(
                unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows * cols) },
                unsafe { BufferArg::from_raw_parts(out_gpu.handle.clone(), rows) },
                lines,
            )
        })
        .unwrap();

        let got = read_f32(&client, &out_gpu);
        for &v in &got[rows..] {
            assert_eq!(v, canary, "{name} outer-only corrupted canary");
        }
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            let m = row
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |a, b| a.max(b as f64));
            let want = m + row
                .iter()
                .map(|&v| ((v as f64) - m).exp())
                .sum::<f64>()
                .ln();
            let err = (got[r] as f64 - want).abs();
            assert!(
                err <= 1e-5,
                "{name} logsumexp row {r}: got {} want {want} err {err}",
                got[r]
            );
        }
        ran.push(name.to_string());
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
            ran.iter().any(|n| n.starts_with(prefix)),
            "missing {prefix}; ran: {ran:?}"
        );
    }
}

// ===========================================================================
// Host-side candidate enumeration, prepared_group, estimates, & selection rule
// ===========================================================================

#[test]
fn compose_selection_transitions_across_topologies_and_held_to_streaming() {
    let hw = devices::m2_pro();

    let short = ComposeRoutineProblem::dense(&[8192, 8], 1, ReduceOperation::Sum, F32, F32, 4, 1);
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
fn compose_selection_f64_prefers_narrow_planes_when_filling_and_wide_when_few_rows() {
    let hw = devices::m2_pro();
    let listed: Vec<String> = ComposeCandidate::list(&hw)
        .into_iter()
        .map(|c| c.name().to_string())
        .collect();

    // Single-pass outer-only f64 (`amax`): 0 held live bytes -> PlaneHeld when fitting,
    // PlaneStreaming when exceeding MAX_LINES_PER_UNIT, and multi-plane CubeHeld when few rows
    // do not fill the device.
    let single_pass_spec = ComposeSpec::single_scalar(ReduceOperation::Max, 0, false);
    let zero_held = RetentionSummary::simple(F64, 0, 8, 0);

    let amax_short = ComposeRoutineProblem::dense_composed(
        &[4096, 256],
        1,
        single_pass_spec.clone(),
        F64,
        F64,
        zero_held.clone(),
    );
    let sel = ComposeCandidate::select_by_rule(&hw, &amax_short).unwrap();
    assert!(listed.contains(&sel), "unlisted {sel}");
    assert!(
        sel.starts_with("plane-held"),
        "4096x256 f64 amax: got {sel}"
    );

    let amax_med = ComposeRoutineProblem::dense_composed(
        &[2048, 1024],
        1,
        single_pass_spec.clone(),
        F64,
        F64,
        zero_held.clone(),
    );
    let sel = ComposeCandidate::select_by_rule(&hw, &amax_med).unwrap();
    assert!(listed.contains(&sel), "unlisted {sel}");
    assert!(
        sel.starts_with("plane-held"),
        "2048x1024 f64 amax: got {sel}"
    );

    let amax_long = ComposeRoutineProblem::dense_composed(
        &[1024, 2048],
        1,
        single_pass_spec.clone(),
        F64,
        F64,
        zero_held.clone(),
    );
    let sel = ComposeCandidate::select_by_rule(&hw, &amax_long).unwrap();
    assert!(listed.contains(&sel), "unlisted {sel}");
    assert!(
        sel.starts_with("plane-streaming"),
        "1024x2048 f64 amax: got {sel}"
    );

    let amax_few = ComposeRoutineProblem::dense_composed(
        &[16, 8192],
        1,
        single_pass_spec,
        F64,
        F64,
        zero_held,
    );
    let sel = ComposeCandidate::select_by_rule(&hw, &amax_few).unwrap();
    assert!(listed.contains(&sel), "unlisted {sel}");
    assert!(sel.starts_with("cube-held"), "16x8192 f64 amax: got {sel}");

    // Multi-stage f64 (`layer_norm` / `softmax`): PlaneHeld up to 4*lanes lines, then smallest
    // filling CubeHeld (`planes=2` on 2048x1024, `planes=4` on 256x4096), while few-row
    // launches (`4x1024`) keep wider multi-plane cubes (`planes=8`) to fill SMs.
    let ln_short =
        ComposeRoutineProblem::dense(&[4096, 256], 1, ReduceOperation::Sum, F64, F64, 8, 2);
    let sel = ComposeCandidate::select_by_rule(&hw, &ln_short).unwrap();
    assert!(sel.starts_with("plane-held"), "4096x256 f64 ln: got {sel}");

    let ln_med =
        ComposeRoutineProblem::dense(&[2048, 1024], 1, ReduceOperation::Sum, F64, F64, 8, 2);
    let sel = ComposeCandidate::select_by_rule(&hw, &ln_med).unwrap();
    assert_eq!(sel, "cube-held planes=2", "2048x1024 f64 ln: got {sel}");

    let ln_wide =
        ComposeRoutineProblem::dense(&[256, 4096], 1, ReduceOperation::Sum, F64, F64, 8, 2);
    let sel = ComposeCandidate::select_by_rule(&hw, &ln_wide).unwrap();
    assert_eq!(sel, "cube-held planes=4", "256x4096 f64 ln: got {sel}");

    let ln_few = ComposeRoutineProblem::dense(&[4, 1024], 1, ReduceOperation::Sum, F64, F64, 8, 2);
    let sel = ComposeCandidate::select_by_rule(&hw, &ln_few).unwrap();
    assert_eq!(sel, "cube-held planes=8", "4x1024 f64 ln: got {sel}");
}

#[test]
fn reduce_selection_lines_based_cube_staged_and_f64_plane_shuffle() {
    use cubek_reduce::kernels::{
        ReduceCandidate, ReduceElements, ReduceOutputMode, ReduceRoutineProblem,
    };

    let hw = devices::m2_pro();

    // f64 contiguous filling rows pick 1-plane PlaneShuffleReduceRoutine; few rows fall back
    // to CubeStaged capped at 8 planes.
    let f64_elems = ReduceElements {
        input: F64,
        accumulator: F64,
        out: F64,
    };
    let f64_med = ReduceRoutineProblem::of_shape(
        &[2048, 1024],
        1,
        ReduceOperation::Sum,
        f64_elems,
        ReduceOutputMode::Single,
    );
    let sel = ReduceCandidate::select_by_rule(&hw, &f64_med).unwrap();
    assert_eq!(sel, "plane-shuffle-reduce default planes=1");

    let f64_long = ReduceRoutineProblem::of_shape(
        &[1024, 2048],
        1,
        ReduceOperation::Sum,
        f64_elems,
        ReduceOutputMode::Single,
    );
    let sel = ReduceCandidate::select_by_rule(&hw, &f64_long).unwrap();
    assert_eq!(sel, "plane-shuffle-reduce default planes=1");

    let f64_few = ReduceRoutineProblem::of_shape(
        &[16, 8192],
        1,
        ReduceOperation::Sum,
        f64_elems,
        ReduceOutputMode::Single,
    );
    let sel = ReduceCandidate::select_by_rule(&hw, &f64_few).unwrap();
    assert_eq!(sel, "cube-staged-reduce planes=8", "16x8192 f64 sum");

    // f32 vectorized contiguous rows size CubeStaged by vectorized line count (`lines`), avoiding
    // 16-plane over-allocation on 4096-element rows (`lines = 1024` -> planes=8) and 1024-element
    // rows (`lines = 256` -> planes=4), while keeping planes=16 for `lines >= 2048` (e.g.
    // vectorized 8192 and unvectorized 4099) to preserve float32 accuracy bands.
    let f32_elems = ReduceElements {
        input: F32,
        accumulator: F32,
        out: F32,
    };
    let f32_1024 = ReduceRoutineProblem::of_shape(
        &[2048, 1024],
        1,
        ReduceOperation::Sum,
        f32_elems,
        ReduceOutputMode::Single,
    );
    let sel = ReduceCandidate::select_by_rule(&hw, &f32_1024).unwrap();
    assert_eq!(sel, "cube-staged-reduce planes=4", "2048x1024 f32 sum");

    let f32_4096 = ReduceRoutineProblem::of_shape(
        &[1024, 4096],
        1,
        ReduceOperation::Sum,
        f32_elems,
        ReduceOutputMode::Single,
    );
    let sel = ReduceCandidate::select_by_rule(&hw, &f32_4096).unwrap();
    assert_eq!(sel, "cube-staged-reduce planes=8", "1024x4096 f32 sum");

    let f32_8192 = ReduceRoutineProblem::of_shape(
        &[2048, 8192],
        1,
        ReduceOperation::Sum,
        f32_elems,
        ReduceOutputMode::Single,
    );
    let sel = ReduceCandidate::select_by_rule(&hw, &f32_8192).unwrap();
    assert_eq!(sel, "cube-staged-reduce planes=16", "2048x8192 f32 sum");

    let f32_4099 = ReduceRoutineProblem::of_shape(
        &[2048, 4099],
        1,
        ReduceOperation::Sum,
        f32_elems,
        ReduceOutputMode::Single,
    );
    let sel = ReduceCandidate::select_by_rule(&hw, &f32_4099).unwrap();
    assert_eq!(sel, "cube-staged-reduce planes=16", "2048x4099 f32 sum");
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

    // D = 1 rows never vectorize across adjacent rows.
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
        (32, 3, 4),
        (32, 5, 4),
        (33, 31, 4),
        (33, 33, 4),
        (8, 37, 4),
        (8192, 16, 4),
        (8192, 64, 4),
        (8192, 320, 4),
        (8192, 512, 4),
        (2048, 4096, 8),
        (512, 32768, 8),
    ];

    let specs = [
        ComposeSpec::single_scalar(ReduceOperation::Sum, 1, true),
        ComposeSpec {
            barriers: vec![
                BarrierSpec::with_outer_slice(
                    vec![ReduceItemSpec::scalar(ReduceOperation::Max)],
                    0,
                    1,
                ),
                BarrierSpec::with_outer_slice(
                    vec![ReduceItemSpec::scalar(ReduceOperation::Sum)],
                    1,
                    1,
                ),
            ],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        },
        ComposeSpec {
            barriers: vec![BarrierSpec::with_outer_slice(
                vec![
                    ReduceItemSpec::scalar(ReduceOperation::Min),
                    ReduceItemSpec::scalar(ReduceOperation::Max),
                ],
                0,
                2,
            )],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        },
        ComposeSpec {
            barriers: vec![
                BarrierSpec::with_outer_slice(
                    vec![
                        ReduceItemSpec::scalar(ReduceOperation::Sum),
                        ReduceItemSpec::scalar(ReduceOperation::Sum),
                    ],
                    0,
                    2,
                ),
                BarrierSpec::with_outer_slice(
                    vec![ReduceItemSpec::scalar(ReduceOperation::Sum)],
                    2,
                    0,
                ),
            ],
            total_outer_live_words: 2,
            has_final_element_stage: false,
        },
        // Coupled Welford specs (Milestone 2B): WelfordReduce + epilogue, WelfordCombine outer-only,
        // mixed [Sum, WelfordReduce], and K = 2 WelfordReduce -> Sum.
        ComposeSpec {
            barriers: vec![BarrierSpec::with_outer_slice(
                vec![ReduceItemSpec::welford_reduce()],
                0,
                2,
            )],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        },
        ComposeSpec {
            barriers: vec![BarrierSpec::with_outer_slice(
                vec![ReduceItemSpec::welford_combine()],
                0,
                0,
            )],
            total_outer_live_words: 0,
            has_final_element_stage: false,
        },
        ComposeSpec {
            barriers: vec![BarrierSpec::with_outer_slice(
                vec![
                    ReduceItemSpec::scalar(ReduceOperation::Sum),
                    ReduceItemSpec::welford_reduce(),
                ],
                0,
                2,
            )],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        },
        ComposeSpec {
            barriers: vec![
                BarrierSpec::with_outer_slice(vec![ReduceItemSpec::welford_reduce()], 0, 1),
                BarrierSpec::with_outer_slice(
                    vec![ReduceItemSpec::scalar(ReduceOperation::Sum)],
                    1,
                    0,
                ),
            ],
            total_outer_live_words: 1,
            has_final_element_stage: false,
        },
    ];

    for hw in &hw_list {
        let listed = ComposeCandidate::list(hw);
        let names: Vec<&str> = listed.iter().map(ComposeCandidate::name).collect();
        for elem in [F32, F64] {
            let elem_bytes = elem.size();
            for &(rows, cols, live_bytes) in shapes {
                let scaled_live = if elem == F64 {
                    live_bytes.saturating_mul(2)
                } else {
                    live_bytes
                };
                for spec in &specs {
                    let retention = RetentionSummary::simple(
                        elem,
                        if spec.has_final_element_stage || spec.barrier_count() > 1 {
                            scaled_live
                        } else {
                            0
                        },
                        elem_bytes,
                        if spec.has_final_element_stage {
                            elem_bytes
                        } else {
                            0
                        },
                    );
                    let prob = ComposeRoutineProblem::dense_composed(
                        &[rows, cols],
                        1,
                        spec.clone(),
                        elem,
                        elem,
                        retention,
                    );
                    let sel = ComposeCandidate::select_by_rule(hw, &prob).unwrap_or_else(|| {
                        panic!("no candidate selected for {elem:?} ({rows}, {cols})")
                    });
                    assert!(
                        names.contains(&sel.as_str()),
                        "select_by_rule returned unlisted candidate {sel:?} for {elem:?}; listed: {names:?}"
                    );
                    let cand = listed.iter().find(|c| c.name() == sel).unwrap();
                    cand.try_prepare_problem(&prob).unwrap_or_else(|e| {
                        panic!("selected {sel} declined {elem:?} ({rows}, {cols}): {e}")
                    });
                }
            }
        }
    }
}

#[test]
fn compose_d1_and_max_abs_on_gpu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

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

    let cols_abs = 64usize;
    let data_abs: Vec<f32> = (0..rows * cols_abs)
        .map(|i| {
            let v = ((i % cols_abs) as f32) + 1.0;
            if i % cols_abs == cols_abs - 1 {
                -(v * 2.0)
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
        c.launch::<RowCenterProgram>(&client, &prob_abs, |prep| {
            let lines = prob_abs.lines_per_row(prep.lane_count());
            RowCenterArgLaunch::new(
                unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), total) },
                unsafe { BufferArg::from_raw_parts(max_gpu.handle.clone(), rows) },
                unsafe { BufferArg::from_raw_parts(out_gpu.handle.clone(), total) },
                lines,
                1.0f32,
            )
        })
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

// ===========================================================================
// Milestone 2B: Coupled Welford ComposeProgram tests (WelfordReduce,
// WelfordCombine, mixed Scalar + WelfordReduce, and K = 2 multi-barrier)
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct WelfordNormArg {
    x: &'static [f32],
    mean_out: &'static mut [f32],
    m2_out: &'static mut [f32],
    weight_out: &'static mut [f32],
    norm_out: &'static mut [f32],
    lines_per_row: usize,
    eps: f32,
}

struct WelfordNormProgram;

#[cube]
impl ComposeProgram for WelfordNormProgram {
    type Arg = WelfordNormArg;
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
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        let mean = f32::cast_from(*reduced_results.index(0usize));
        let m2 = f32::cast_from(*reduced_results.index(1usize));
        let weight = f32::cast_from(*reduced_results.index(2usize));
        let rstd = (m2 / weight + arg.eps).sqrt().recip();
        arg.mean_out[row] = mean;
        arg.m2_out[row] = m2;
        arg.weight_out[row] = weight;
        *outer_words.index_mut(0usize) = u32::reinterpret(mean);
        *outer_words.index_mut(1usize) = u32::reinterpret(rstd);
    }

    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &Vector<f32, N>,
        outer_words: &Sequence<u32>,
    ) {
        let mean = f32::reinterpret(*outer_words.index(0usize));
        let rstd = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let y = (*held - Vector::<f32, N>::new(mean)) * Vector::<f32, N>::new(rstd);
        arg.norm_out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = y;
    }

    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    ) {
        let mean = f32::reinterpret(*outer_words.index(0usize));
        let rstd = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let y = (x - Vector::<f32, N>::new(mean)) * Vector::<f32, N>::new(rstd);
        arg.norm_out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = y;
    }
}

#[derive(CubeType, CubeLaunch)]
struct WelfordCombineArg {
    in_mean: &'static [f32],
    in_m2: &'static [f32],
    in_weight: &'static [f32],
    out_mean: &'static mut [f32],
    out_m2: &'static mut [f32],
    out_weight: &'static mut [f32],
    lines_per_row: usize,
}

struct WelfordCombineProgram;

#[cube]
impl ComposeProgram for WelfordCombineProgram {
    type Arg = WelfordCombineArg;
    type Held = cubek_reduce::compose::NoHeldFamily;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> u32 {
        0u32
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        _held: &mut u32,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let m = arg.in_mean.as_vectorized().with_vector_size::<N>()[idx];
        let q = arg.in_m2.as_vectorized().with_vector_size::<N>()[idx];
        let w = arg.in_weight.as_vectorized().with_vector_size::<N>()[idx];
        reduced_inputs.push(Vector::<Acc, N>::cast_from(m));
        reduced_inputs.push(Vector::<Acc, N>::cast_from(q));
        reduced_inputs.push(Vector::<Acc, N>::cast_from(w));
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
        let m = arg.in_mean.as_vectorized().with_vector_size::<N>()[idx];
        let q = arg.in_m2.as_vectorized().with_vector_size::<N>()[idx];
        let w = arg.in_weight.as_vectorized().with_vector_size::<N>()[idx];
        reduced_inputs.push(Vector::<Acc, N>::cast_from(m));
        reduced_inputs.push(Vector::<Acc, N>::cast_from(q));
        reduced_inputs.push(Vector::<Acc, N>::cast_from(w));
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        _outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        arg.out_mean[row] = f32::cast_from(*reduced_results.index(0usize));
        arg.out_m2[row] = f32::cast_from(*reduced_results.index(1usize));
        arg.out_weight[row] = f32::cast_from(*reduced_results.index(2usize));
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &u32,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
    }
}

#[derive(CubeType, CubeLaunch)]
struct WelfordPlusSumArg {
    x: &'static [f32],
    sum_out: &'static mut [f32],
    mean_out: &'static mut [f32],
    m2_out: &'static mut [f32],
    weight_out: &'static mut [f32],
    lines_per_row: usize,
}

struct WelfordPlusSumProgram;

#[cube]
impl ComposeProgram for WelfordPlusSumProgram {
    type Arg = WelfordPlusSumArg;
    type Held = cubek_reduce::compose::NoHeldFamily;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> u32 {
        0u32
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        _held: &mut u32,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let xv = Vector::<Acc, N>::cast_from(x);
        reduced_inputs.push(xv);
        reduced_inputs.push(xv);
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
        let xv = Vector::<Acc, N>::cast_from(x);
        reduced_inputs.push(xv);
        reduced_inputs.push(xv);
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        _outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        // Item 0: Scalar(Sum) at offset 0; Item 1: WelfordReduce at offsets 1..4.
        arg.sum_out[row] = f32::cast_from(*reduced_results.index(0usize));
        arg.mean_out[row] = f32::cast_from(*reduced_results.index(1usize));
        arg.m2_out[row] = f32::cast_from(*reduced_results.index(2usize));
        arg.weight_out[row] = f32::cast_from(*reduced_results.index(3usize));
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &u32,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
    }
}

#[derive(CubeType, CubeLaunch)]
struct WelfordTwoBarrierArg {
    x: &'static [f32],
    mean_out: &'static mut [f32],
    m2_out: &'static mut [f32],
    l1_out: &'static mut [f32],
    lines_per_row: usize,
}

struct WelfordTwoBarrierProgram;

#[cube]
impl ComposeProgram for WelfordTwoBarrierProgram {
    type Arg = WelfordTwoBarrierArg;
    type Held = VectorHeldFamily<f32>;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> Vector<f32, N> {
        Vector::new(0.0f32)
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut Vector<f32, N>,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        if comptime!(barrier == 0) {
            let idx = row * arg.lines_per_row + line;
            let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
            *held = x;
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
        } else {
            let mean = f32::reinterpret(*outer_words.index(0usize));
            let diff = (*held - Vector::<f32, N>::new(mean)).abs();
            reduced_inputs.push(Vector::<Acc, N>::cast_from(diff));
        }
    }

    fn eval_barrier_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        if comptime!(barrier == 0) {
            reduced_inputs.push(Vector::<Acc, N>::cast_from(x));
        } else {
            let mean = f32::reinterpret(*outer_words.index(0usize));
            let diff = (x - Vector::<f32, N>::new(mean)).abs();
            reduced_inputs.push(Vector::<Acc, N>::cast_from(diff));
        }
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] barrier: usize,
    ) {
        if comptime!(barrier == 0) {
            let mean = f32::cast_from(*reduced_results.index(0usize));
            let m2 = f32::cast_from(*reduced_results.index(1usize));
            arg.mean_out[row] = mean;
            arg.m2_out[row] = m2;
            *outer_words.index_mut(0usize) = u32::reinterpret(mean);
        } else {
            arg.l1_out[row] = f32::cast_from(*reduced_results.index(0usize));
        }
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &Vector<f32, N>,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
    }
}

#[test]
fn welford_reduce_combine_mixed_and_multi_barrier_candidates() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // 1. WelfordReduce + fused normalization epilogue (vectorized D = 1280 and scalar odd D = 129).
    for (rows, cols) in [(8usize, 1280usize), (8usize, 129usize)] {
        let mut x: Vec<f32> = (0..rows * cols)
            .map(|i| 25.0 + (((i * 17 + 5) % 29) as f32 - 14.0) * 0.25)
            .collect();
        x[0..cols].fill(0.375);
        x[cols] = f32::NAN;
        x[2 * cols + cols / 2] = f32::INFINITY;

        let spec = ComposeSpec {
            barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::welford_reduce()], 2)],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        };
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 4, 4, 4),
        );
        let x_gpu = upload_f32(&client, &x);
        let mut ran_held = 0usize;
        let mut ran_stream = 0usize;
        for cand in &candidates {
            if cand.try_prepare_problem(&prob).is_err() {
                continue;
            }
            let mean_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let m2_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let w_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let y_gpu = upload_f32(&client, &vec![0.0f32; rows * cols]);
            cand.launch::<WelfordNormProgram>(&client, &prob, |prep| {
                let lines = prob.lines_per_row(prep.lane_count());
                WelfordNormArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(mean_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(m2_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(w_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(y_gpu.handle.clone(), rows * cols) },
                    lines,
                    1e-5f32,
                )
            })
            .unwrap();
            let mean = read_f32(&client, &mean_gpu);
            let m2 = read_f32(&client, &m2_gpu);
            let w = read_f32(&client, &w_gpu);
            let y = read_f32(&client, &y_gpu);
            assert_eq!(w, vec![cols as f32; rows], "{} D={cols}", cand.name());
            assert_eq!(mean[0], 0.375, "{} D={cols} const mean", cand.name());
            assert_eq!(m2[0], 0.0, "{} D={cols} const m2", cand.name());
            assert!(
                mean[1].is_nan() && m2[1].is_nan(),
                "{} D={cols} nan",
                cand.name()
            );
            assert!(
                !(mean[2].is_finite() && m2[2].is_finite()),
                "{} D={cols} inf",
                cand.name()
            );
            for r in 3..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let rm: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let rq: f64 = row.iter().map(|&v| (v as f64 - rm).powi(2)).sum::<f64>();
                let rr = (rq / cols as f64 + 1e-5).sqrt().recip();
                assert!(
                    (mean[r] as f64 - rm).abs() < 1e-4,
                    "{} D={cols} r={r}",
                    cand.name()
                );
                assert!(
                    (m2[r] as f64 - rq).abs() < 1e-2,
                    "{} D={cols} r={r}",
                    cand.name()
                );
                for c in [0usize, cols / 2, cols - 1] {
                    let ry = (row[c] as f64 - rm) * rr;
                    assert!((y[r * cols + c] as f64 - ry).abs() < 1e-3);
                }
            }
            if cand.is_held() {
                ran_held += 1;
            } else {
                ran_stream += 1;
            }
        }
        assert!(
            ran_held > 0 && ran_stream > 0,
            "D={cols}: held={ran_held} stream={ran_stream}"
        );
    }

    // 2. WelfordCombine (rows=4, splits=37) with dirty empty partials, singleton NaN, and +inf.
    {
        let (rows, splits) = (4usize, 37usize);
        let mut pm = vec![0.0f32; rows * splits];
        let mut pq = vec![0.0f32; rows * splits];
        let mut pw = vec![0.0f32; rows * splits];
        // row 0: finite + dirty empty last
        for s in 0..36 {
            pm[s] = (s as f32) * 0.5 - 4.0;
            pq[s] = 10.0 + s as f32;
            pw[s] = 8.0;
        }
        pm[36] = f32::NAN;
        pq[36] = f32::INFINITY;
        pw[36] = 0.0;
        // row 1: singleton NaN partial (NaN, 0.0, 1.0) + 36 empty -> (NaN, NaN, 1.0)
        pm[splits + 3] = f32::NAN;
        pw[splits + 3] = 1.0;
        // row 2: singleton +inf + 36 dirty empty -> (+inf, 0.0, 1.0)
        pm[2 * splits] = f32::INFINITY;
        pw[2 * splits] = 1.0;
        for s in 1..splits {
            pm[2 * splits + s] = f32::NAN;
            pq[2 * splits + s] = 1e38;
            pw[2 * splits + s] = 0.0;
        }
        // row 3: constant 1.25 with empty prefix -> exact (1.25, 0.0, 270.0)
        for s in 0..10 {
            pm[3 * splits + s] = 1e38;
            pw[3 * splits + s] = 0.0;
        }
        for s in 10..splits {
            pm[3 * splits + s] = 1.25;
            pw[3 * splits + s] = 10.0;
        }

        let spec = ComposeSpec {
            barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::welford_combine()], 0)],
            total_outer_live_words: 0,
            has_final_element_stage: false,
        };
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, splits],
            1,
            spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 12, 0),
        );
        let pm_gpu = upload_f32(&client, &pm);
        let pq_gpu = upload_f32(&client, &pq);
        let pw_gpu = upload_f32(&client, &pw);
        let mut ran = 0usize;
        for cand in &candidates {
            if cand.try_prepare_problem(&prob).is_err() {
                continue;
            }
            let om_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let oq_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let ow_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            cand.launch::<WelfordCombineProgram>(&client, &prob, |prep| {
                let lines = prob.lines_per_row(prep.lane_count());
                WelfordCombineArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(pm_gpu.handle.clone(), rows * splits) },
                    unsafe { BufferArg::from_raw_parts(pq_gpu.handle.clone(), rows * splits) },
                    unsafe { BufferArg::from_raw_parts(pw_gpu.handle.clone(), rows * splits) },
                    unsafe { BufferArg::from_raw_parts(om_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(oq_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(ow_gpu.handle.clone(), rows) },
                    lines,
                )
            })
            .unwrap();
            let om = read_f32(&client, &om_gpu);
            let oq = read_f32(&client, &oq_gpu);
            let ow = read_f32(&client, &ow_gpu);
            assert_eq!(ow[0], 36.0 * 8.0, "{}", cand.name());
            assert!(
                om[1].is_nan() && oq[1].is_nan() && ow[1] == 1.0,
                "{}",
                cand.name()
            );
            assert!(
                om[2].is_infinite() && om[2].is_sign_positive() && oq[2] == 0.0 && ow[2] == 1.0,
                "{}",
                cand.name()
            );
            assert_eq!((om[3], oq[3], ow[3]), (1.25, 0.0, 270.0), "{}", cand.name());
            ran += 1;
        }
        assert!(ran > 0);
    }

    // 3. Mixed [Scalar(Sum), WelfordReduce] in one barrier + K = 2 Welford -> Sum multi-barrier.
    {
        let (rows, cols) = (8usize, 512usize);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.25)
            .collect();
        let x_gpu = upload_f32(&client, &x);

        let mix_spec = ComposeSpec {
            barriers: vec![BarrierSpec::new(
                vec![
                    ReduceItemSpec::scalar(ReduceOperation::Sum),
                    ReduceItemSpec::welford_reduce(),
                ],
                0,
            )],
            total_outer_live_words: 0,
            has_final_element_stage: false,
        };
        let mix_prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            mix_spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 4, 0),
        );
        let mut mix_ran = 0usize;
        for cand in &candidates {
            if cand.try_prepare_problem(&mix_prob).is_err() {
                continue;
            }
            let s_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let m_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let q_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let w_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            cand.launch::<WelfordPlusSumProgram>(&client, &mix_prob, |prep| {
                let lines = mix_prob.lines_per_row(prep.lane_count());
                WelfordPlusSumArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(s_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(m_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(q_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(w_gpu.handle.clone(), rows) },
                    lines,
                )
            })
            .unwrap();
            let s = read_f32(&client, &s_gpu);
            let m = read_f32(&client, &m_gpu);
            let q = read_f32(&client, &q_gpu);
            let w = read_f32(&client, &w_gpu);
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let rs: f64 = row.iter().map(|&v| v as f64).sum();
                let rm = rs / cols as f64;
                let rq: f64 = row.iter().map(|&v| (v as f64 - rm).powi(2)).sum();
                assert!((s[r] as f64 - rs).abs() < 1e-3);
                assert!((m[r] as f64 - rm).abs() < 1e-4);
                assert!((q[r] as f64 - rq).abs() < 1e-2);
                assert_eq!(w[r], cols as f32);
            }
            mix_ran += 1;
        }
        assert!(mix_ran > 0);

        // K = 2 multi-barrier: WelfordReduce (barrier 0) -> Sum(|x - mean|) (barrier 1)
        let k2_spec = ComposeSpec {
            barriers: vec![
                BarrierSpec::with_outer_slice(vec![ReduceItemSpec::welford_reduce()], 0, 1),
                BarrierSpec::with_outer_slice(
                    vec![ReduceItemSpec::scalar(ReduceOperation::Sum)],
                    1,
                    0,
                ),
            ],
            total_outer_live_words: 1,
            has_final_element_stage: false,
        };
        let k2_prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            k2_spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 4, 4, 0),
        );
        let mut k2_ran = 0usize;
        for cand in &candidates {
            if cand.try_prepare_problem(&k2_prob).is_err() {
                continue;
            }
            let m_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let q_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let l1_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            cand.launch::<WelfordTwoBarrierProgram>(&client, &k2_prob, |prep| {
                let lines = k2_prob.lines_per_row(prep.lane_count());
                WelfordTwoBarrierArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(m_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(q_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(l1_gpu.handle.clone(), rows) },
                    lines,
                )
            })
            .unwrap();
            let m = read_f32(&client, &m_gpu);
            let q = read_f32(&client, &q_gpu);
            let l1 = read_f32(&client, &l1_gpu);
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let rm: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let rq: f64 = row.iter().map(|&v| (v as f64 - rm).powi(2)).sum();
                let rl1: f64 = row.iter().map(|&v| (v as f64 - rm).abs()).sum();
                assert!((m[r] as f64 - rm).abs() < 1e-4);
                assert!((q[r] as f64 - rq).abs() < 1e-2);
                assert!((l1[r] as f64 - rl1).abs() < 1e-2);
            }
            k2_ran += 1;
        }
        assert!(k2_ran > 0);
    }
}

#[test]
fn welford_all_topologies_halving_d1_and_short_rows() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let candidates = ComposeCandidate::list(&hw);

    // 1. All 4 ownership topologies x HeldRow/Streaming (8 prefixes) on WelfordNormProgram (8x32),
    //    and verify coupled register accounting declines unit-held at 8x64 (16 held lines + Welford).
    {
        let (rows, cols) = (8usize, 32usize);
        let mut x: Vec<f32> = (0..rows * cols)
            .map(|i| 10.0 + (((i * 13 + 7) % 23) as f32 - 11.0) * 0.25)
            .collect();
        x[0..cols].fill(0.375);
        x[cols + 3] = f32::NAN;
        let spec = ComposeSpec {
            barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::welford_reduce()], 2)],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        };
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            spec.clone(),
            F32,
            F32,
            RetentionSummary::simple(F32, 4, 4, 4),
        );
        let prob_64 = ComposeRoutineProblem::dense_composed(
            &[rows, 64],
            1,
            spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 4, 4, 4),
        );
        assert!(
            candidates
                .iter()
                .filter(|c| c.name().starts_with("unit-held"))
                .all(|c| c.try_prepare_problem(&prob_64).is_err()),
            "coupled Welford accounting must decline unit-held on 8x64 (16 held lines + Welford)"
        );
        let x_gpu = upload_f32(&client, &x);
        let mut ran: Vec<String> = Vec::new();
        for cand in &candidates {
            if cand.try_prepare_problem(&prob).is_err() {
                continue;
            }
            let mean_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let m2_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let w_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let y_gpu = upload_f32(&client, &vec![0.0f32; rows * cols]);
            cand.launch::<WelfordNormProgram>(&client, &prob, |prep| {
                let lines = prob.lines_per_row(prep.lane_count());
                WelfordNormArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(mean_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(m2_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(w_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(y_gpu.handle.clone(), rows * cols) },
                    lines,
                    1e-5f32,
                )
            })
            .unwrap();
            let mean = read_f32(&client, &mean_gpu);
            let m2 = read_f32(&client, &m2_gpu);
            let w = read_f32(&client, &w_gpu);
            assert_eq!(w, vec![cols as f32; rows], "{}", cand.name());
            assert_eq!((mean[0], m2[0]), (0.375, 0.0), "{}", cand.name());
            assert!(mean[1].is_nan() && m2[1].is_nan(), "{}", cand.name());
            for r in 2..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let rm: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let rq: f64 = row.iter().map(|&v| (v as f64 - rm).powi(2)).sum::<f64>();
                assert!((mean[r] as f64 - rm).abs() < 1e-4, "{}", cand.name());
                assert!((m2[r] as f64 - rq).abs() < 1e-2, "{}", cand.name());
            }
            ran.push(cand.name().to_string());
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
                ran.iter().any(|n| n.starts_with(prefix)),
                "Welford missing {prefix} on 8x32; ran: {ran:?}"
            );
        }
    }

    // 2. D = 1 singleton Welford (finite, NaN, +inf, -inf) across all applicable candidates.
    {
        let rows = 33usize;
        let mut x: Vec<f32> = (0..rows).map(|r| (r as f32) * 0.5 - 8.0).collect();
        x[0] = f32::NAN;
        x[1] = f32::INFINITY;
        x[2] = f32::NEG_INFINITY;
        let spec = ComposeSpec {
            barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::welford_reduce()], 2)],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        };
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, 1],
            1,
            spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 4, 4, 4),
        );
        let x_gpu = upload_f32(&client, &x);
        let mut ran = 0usize;
        for cand in &candidates {
            if cand.try_prepare_problem(&prob).is_err() {
                continue;
            }
            let mean_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let m2_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let w_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let y_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            cand.launch::<WelfordNormProgram>(&client, &prob, |prep| {
                let lines = prob.lines_per_row(prep.lane_count());
                WelfordNormArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(mean_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(m2_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(w_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(y_gpu.handle.clone(), rows) },
                    lines,
                    1e-5f32,
                )
            })
            .unwrap();
            let mean = read_f32(&client, &mean_gpu);
            let m2 = read_f32(&client, &m2_gpu);
            let w = read_f32(&client, &w_gpu);
            assert_eq!(w, vec![1.0f32; rows], "{} D=1 weight", cand.name());
            assert!(
                mean[0].is_nan() && m2[0].is_nan(),
                "{} D=1 singleton NaN: mean={} m2={}",
                cand.name(),
                mean[0],
                m2[0]
            );
            assert!(
                mean[1].is_infinite() && mean[1].is_sign_positive() && m2[1].is_nan(),
                "{} D=1 +inf",
                cand.name()
            );
            assert!(
                mean[2].is_infinite() && mean[2].is_sign_negative() && m2[2].is_nan(),
                "{} D=1 -inf",
                cand.name()
            );
            for r in 3..rows {
                assert_eq!(mean[r], x[r], "{} D=1 mean[{r}]", cand.name());
                assert_eq!(m2[r], 0.0, "{} D=1 m2[{r}]", cand.name());
            }
            ran += 1;
        }
        assert!(ran >= 4, "expected multiple topologies on D=1, got {ran}");
    }

    // 3. Short & sub-plane WelfordCombine shapes (32x3, 32x5, 8x37) via select_by_rule.
    for (rows, splits) in [(32usize, 3usize), (32usize, 5usize), (8usize, 37usize)] {
        let mut pm = vec![0.0f32; rows * splits];
        let mut pq = vec![0.0f32; rows * splits];
        let mut pw = vec![0.0f32; rows * splits];
        for r in 0..rows {
            for s in 0..splits {
                pm[r * splits + s] = ((r * 5 + s * 7) % 19) as f32 - 9.0;
                pq[r * splits + s] = ((r + s) % 11) as f32 * 4.0;
                pw[r * splits + s] = if r == 0 && s == splits - 1 { 0.0 } else { 16.0 };
            }
        }
        // Row 0 last split is dirty zero-weight.
        pm[splits - 1] = f32::NAN;
        pq[splits - 1] = f32::INFINITY;

        let spec = ComposeSpec {
            barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::welford_combine()], 0)],
            total_outer_live_words: 0,
            has_final_element_stage: false,
        };
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, splits],
            1,
            spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 12, 0),
        );
        let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
        let cand = candidates.iter().find(|c| c.name() == sel_name).unwrap();
        let pm_gpu = upload_f32(&client, &pm);
        let pq_gpu = upload_f32(&client, &pq);
        let pw_gpu = upload_f32(&client, &pw);
        let om_gpu = upload_f32(&client, &vec![0.0f32; rows]);
        let oq_gpu = upload_f32(&client, &vec![0.0f32; rows]);
        let ow_gpu = upload_f32(&client, &vec![0.0f32; rows]);
        cand.launch::<WelfordCombineProgram>(&client, &prob, |prep| {
            let lines = prob.lines_per_row(prep.lane_count());
            WelfordCombineArgLaunch::new(
                unsafe { BufferArg::from_raw_parts(pm_gpu.handle.clone(), rows * splits) },
                unsafe { BufferArg::from_raw_parts(pq_gpu.handle.clone(), rows * splits) },
                unsafe { BufferArg::from_raw_parts(pw_gpu.handle.clone(), rows * splits) },
                unsafe { BufferArg::from_raw_parts(om_gpu.handle.clone(), rows) },
                unsafe { BufferArg::from_raw_parts(oq_gpu.handle.clone(), rows) },
                unsafe { BufferArg::from_raw_parts(ow_gpu.handle.clone(), rows) },
                lines,
            )
        })
        .unwrap();
        let om = read_f32(&client, &om_gpu);
        let oq = read_f32(&client, &oq_gpu);
        let ow = read_f32(&client, &ow_gpu);
        for r in 0..rows {
            let mut w_acc = 0.0f64;
            let mut m_acc = 0.0f64;
            let mut q_acc = 0.0f64;
            for s in 0..splits {
                let w = pw[r * splits + s] as f64;
                if w == 0.0 {
                    continue;
                }
                let m = pm[r * splits + s] as f64;
                let q = pq[r * splits + s] as f64;
                if w_acc == 0.0 {
                    w_acc = w;
                    m_acc = m;
                    q_acc = q;
                } else {
                    let nw = w_acc + w;
                    let delta = m - m_acc;
                    m_acc += delta * (w / nw);
                    q_acc += q + delta * delta * w_acc * (w / nw);
                    w_acc = nw;
                }
            }
            assert_eq!(
                ow[r], w_acc as f32,
                "{sel_name} ({rows}x{splits}) row {r} w"
            );
            assert!(
                (om[r] as f64 - m_acc).abs() < 1e-4,
                "{sel_name} ({rows}x{splits}) row {r} m"
            );
            assert!(
                (oq[r] as f64 - q_acc).abs() < 1e-2,
                "{sel_name} ({rows}x{splits}) row {r} q"
            );
        }
    }

    // 4. Portable GroupReduce::Halving (no plane ops) for WelfordReduce, WelfordCombine,
    //    mixed [Sum, WelfordReduce], and K = 2 Welford -> Sum.
    {
        let no_plane_hw = devices::lacking_every_feature(Hardware::from_client(&client));
        let halving_cands: Vec<ComposeCandidate> = ComposeCandidate::list(&no_plane_hw)
            .into_iter()
            .filter(|c| {
                c.name() == "cube-groups-held units=16"
                    || c.name() == "cube-groups-streaming units=16"
            })
            .collect();
        assert_eq!(halving_cands.len(), 2);

        let (rows, cols) = (16usize, 64usize);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 11 + 5) % 19) as f32 - 9.0) * 0.25)
            .collect();
        let x_gpu = upload_f32(&client, &x);

        let mix_spec = ComposeSpec {
            barriers: vec![BarrierSpec::new(
                vec![
                    ReduceItemSpec::scalar(ReduceOperation::Sum),
                    ReduceItemSpec::welford_reduce(),
                ],
                0,
            )],
            total_outer_live_words: 0,
            has_final_element_stage: false,
        };
        let mix_prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            mix_spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 4, 0),
        );
        let k2_spec = ComposeSpec {
            barriers: vec![
                BarrierSpec::with_outer_slice(vec![ReduceItemSpec::welford_reduce()], 0, 1),
                BarrierSpec::with_outer_slice(
                    vec![ReduceItemSpec::scalar(ReduceOperation::Sum)],
                    1,
                    0,
                ),
            ],
            total_outer_live_words: 1,
            has_final_element_stage: false,
        };
        let k2_prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            k2_spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 4, 4, 0),
        );
        let norm_spec = ComposeSpec {
            barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::welford_reduce()], 2)],
            total_outer_live_words: 2,
            has_final_element_stage: true,
        };
        let norm_prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            norm_spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 4, 4, 4),
        );
        let combine_splits = 17usize;
        let mut h_pm = vec![0.0f32; rows * combine_splits];
        let mut h_pq = vec![0.0f32; rows * combine_splits];
        let mut h_pw = vec![0.0f32; rows * combine_splits];
        for r in 0..rows {
            for s in 0..combine_splits {
                h_pm[r * combine_splits + s] = ((r * 3 + s * 5) % 17) as f32 - 8.0;
                h_pq[r * combine_splits + s] = ((r + s) % 9) as f32 * 3.0;
                h_pw[r * combine_splits + s] = if s == combine_splits - 1 { 0.0 } else { 8.0 };
            }
            // Dirty last split with weight == 0 must behave as exact identity.
            h_pm[r * combine_splits + combine_splits - 1] = f32::NAN;
            h_pq[r * combine_splits + combine_splits - 1] = f32::INFINITY;
        }
        let h_pm_gpu = upload_f32(&client, &h_pm);
        let h_pq_gpu = upload_f32(&client, &h_pq);
        let h_pw_gpu = upload_f32(&client, &h_pw);
        let combine_spec = ComposeSpec {
            barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::welford_combine()], 0)],
            total_outer_live_words: 0,
            has_final_element_stage: false,
        };
        let combine_prob = ComposeRoutineProblem::dense_composed(
            &[rows, combine_splits],
            1,
            combine_spec,
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 12, 0),
        );
        for cand in &halving_cands {
            // WelfordReduce + has_final_element_stage=true (bcast_words=2)
            let nm_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let nq_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let nw_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let ny_gpu = upload_f32(&client, &vec![0.0f32; rows * cols]);
            cand.launch::<WelfordNormProgram>(&client, &norm_prob, |prep| {
                let lines = norm_prob.lines_per_row(prep.lane_count());
                WelfordNormArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(nm_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(nq_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(nw_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(ny_gpu.handle.clone(), rows * cols) },
                    lines,
                    1e-5f32,
                )
            })
            .unwrap();
            let nm = read_f32(&client, &nm_gpu);
            let nq = read_f32(&client, &nq_gpu);
            let nw = read_f32(&client, &nw_gpu);
            let ny = read_f32(&client, &ny_gpu);
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let rm: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let rq: f64 = row.iter().map(|&v| (v as f64 - rm).powi(2)).sum();
                let rr = (rq / cols as f64 + 1e-5).sqrt().recip();
                assert!(
                    (nm[r] as f64 - rm).abs() < 1e-4,
                    "halving norm {}",
                    cand.name()
                );
                assert!(
                    (nq[r] as f64 - rq).abs() < 1e-2,
                    "halving norm {}",
                    cand.name()
                );
                assert_eq!(nw[r], cols as f32, "halving norm {}", cand.name());
                assert!(
                    (ny[r * cols] as f64 - (row[0] as f64 - rm) * rr).abs() < 1e-3,
                    "halving norm y {}",
                    cand.name()
                );
            }

            // WelfordCombine with dirty zero-weight partial
            let cm_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let cq_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let cw_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            cand.launch::<WelfordCombineProgram>(&client, &combine_prob, |prep| {
                let lines = combine_prob.lines_per_row(prep.lane_count());
                WelfordCombineArgLaunch::new(
                    unsafe {
                        BufferArg::from_raw_parts(h_pm_gpu.handle.clone(), rows * combine_splits)
                    },
                    unsafe {
                        BufferArg::from_raw_parts(h_pq_gpu.handle.clone(), rows * combine_splits)
                    },
                    unsafe {
                        BufferArg::from_raw_parts(h_pw_gpu.handle.clone(), rows * combine_splits)
                    },
                    unsafe { BufferArg::from_raw_parts(cm_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(cq_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(cw_gpu.handle.clone(), rows) },
                    lines,
                )
            })
            .unwrap();
            let cm = read_f32(&client, &cm_gpu);
            let cq = read_f32(&client, &cq_gpu);
            let cw = read_f32(&client, &cw_gpu);
            for r in 0..rows {
                let mut w_acc = 0.0f64;
                let mut m_acc = 0.0f64;
                let mut q_acc = 0.0f64;
                for s in 0..(combine_splits - 1) {
                    let w = h_pw[r * combine_splits + s] as f64;
                    let m = h_pm[r * combine_splits + s] as f64;
                    let q = h_pq[r * combine_splits + s] as f64;
                    if w_acc == 0.0 {
                        w_acc = w;
                        m_acc = m;
                        q_acc = q;
                    } else {
                        let nw = w_acc + w;
                        let delta = m - m_acc;
                        m_acc += delta * (w / nw);
                        q_acc += q + delta * delta * w_acc * (w / nw);
                        w_acc = nw;
                    }
                }
                assert_eq!(cw[r], w_acc as f32, "halving combine {}", cand.name());
                assert!(
                    (cm[r] as f64 - m_acc).abs() < 1e-4,
                    "halving combine {}",
                    cand.name()
                );
                assert!(
                    (cq[r] as f64 - q_acc).abs() < 1e-2,
                    "halving combine {}",
                    cand.name()
                );
            }

            let s_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let m_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let q_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let w_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            cand.launch::<WelfordPlusSumProgram>(&client, &mix_prob, |prep| {
                let lines = mix_prob.lines_per_row(prep.lane_count());
                WelfordPlusSumArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(s_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(m_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(q_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(w_gpu.handle.clone(), rows) },
                    lines,
                )
            })
            .unwrap();
            let s = read_f32(&client, &s_gpu);
            let m = read_f32(&client, &m_gpu);
            let q = read_f32(&client, &q_gpu);
            let w = read_f32(&client, &w_gpu);
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let rs: f64 = row.iter().map(|&v| v as f64).sum();
                let rm = rs / cols as f64;
                let rq: f64 = row.iter().map(|&v| (v as f64 - rm).powi(2)).sum();
                assert!((s[r] as f64 - rs).abs() < 1e-4, "halving {}", cand.name());
                assert!((m[r] as f64 - rm).abs() < 1e-4, "halving {}", cand.name());
                assert!((q[r] as f64 - rq).abs() < 1e-2, "halving {}", cand.name());
                assert_eq!(w[r], cols as f32, "halving {}", cand.name());
            }

            let m2_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let q2_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            let l1_gpu = upload_f32(&client, &vec![0.0f32; rows]);
            cand.launch::<WelfordTwoBarrierProgram>(&client, &k2_prob, |prep| {
                let lines = k2_prob.lines_per_row(prep.lane_count());
                WelfordTwoBarrierArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_gpu.handle.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(m2_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(q2_gpu.handle.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(l1_gpu.handle.clone(), rows) },
                    lines,
                )
            })
            .unwrap();
            let m2 = read_f32(&client, &m2_gpu);
            let q2 = read_f32(&client, &q2_gpu);
            let l1 = read_f32(&client, &l1_gpu);
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let rm: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let rq: f64 = row.iter().map(|&v| (v as f64 - rm).powi(2)).sum();
                let rl1: f64 = row.iter().map(|&v| (v as f64 - rm).abs()).sum();
                assert!(
                    (m2[r] as f64 - rm).abs() < 1e-4,
                    "halving k2 {}",
                    cand.name()
                );
                assert!(
                    (q2[r] as f64 - rq).abs() < 1e-2,
                    "halving k2 {}",
                    cand.name()
                );
                assert!(
                    (l1[r] as f64 - rl1).abs() < 1e-2,
                    "halving k2 {}",
                    cand.name()
                );
            }
        }
    }
}

// ===========================================================================
// Integer/Bool/BitXor/All/Any and Coupled ArgMax/ArgMin Composed GPU Tests
// ===========================================================================

#[derive(CubeLaunch, CubeType)]
struct ScalarOuterArg<T: Numeric> {
    x: &'static [T],
    out: &'static mut [T],
    lines_per_row: usize,
}

struct ScalarOuterProgram<T: Numeric>(core::marker::PhantomData<T>);

#[cube]
impl<T: Numeric> ComposeProgram for ScalarOuterProgram<T> {
    type Arg = ScalarOuterArg<T>;
    type Held = NoHeldFamily;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> u32 {
        0u32
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        _held: &mut u32,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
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
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        _outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        arg.out[row] = T::cast_from(*reduced_results.index(0usize));
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &u32,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
    }
}

#[derive(CubeLaunch, CubeType)]
struct IndexedOuterArg<T: Numeric> {
    x: &'static [T],
    out_val: &'static mut [T],
    out_idx: &'static mut [u32],
    lines_per_row: usize,
}

struct IndexedOuterProgram<T: Numeric>(core::marker::PhantomData<T>);

#[cube]
impl<T: Numeric> ComposeProgram for IndexedOuterProgram<T> {
    type Arg = IndexedOuterArg<T>;
    type Held = NoHeldFamily;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> u32 {
        0u32
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        _held: &mut u32,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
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
        row: usize,
        reduced_results: &Sequence<Acc>,
        reduced_indices: &Sequence<u32>,
        _outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        arg.out_val[row] = T::cast_from(*reduced_results.index(0usize));
        arg.out_idx[row] = *reduced_indices.index(0usize);
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &u32,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
    }
}

#[derive(CubeLaunch, CubeType)]
struct SumPlusArgMaxArg {
    x: &'static [f32],
    out_sum: &'static mut [f32],
    out_val: &'static mut [f32],
    out_idx: &'static mut [u32],
    lines_per_row: usize,
}

struct SumPlusArgMaxProgram;

#[cube]
impl ComposeProgram for SumPlusArgMaxProgram {
    type Arg = SumPlusArgMaxArg;
    type Held = NoHeldFamily;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> u32 {
        0u32
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        _held: &mut u32,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let v = Vector::<Acc, N>::cast_from(x);
        reduced_inputs.push(v);
        reduced_inputs.push(v);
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
        let v = Vector::<Acc, N>::cast_from(x);
        reduced_inputs.push(v);
        reduced_inputs.push(v);
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        reduced_indices: &Sequence<u32>,
        _outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        arg.out_sum[row] = f32::cast_from(*reduced_results.index(0usize));
        arg.out_val[row] = f32::cast_from(*reduced_results.index(1usize));
        arg.out_idx[row] = *reduced_indices.index(0usize);
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &u32,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
    }
}

fn representative_candidates(hw: &Hardware) -> Vec<ComposeCandidate> {
    let all = ComposeCandidate::list(hw);
    let prefixes = [
        "unit-held",
        "unit-streaming",
        "cube-groups-held units=4",
        "cube-groups-streaming units=4",
        "plane-held planes_per_cube=4",
        "plane-streaming planes_per_cube=4",
        "cube-held planes=4",
        "cube-streaming planes=4",
    ];
    prefixes
        .into_iter()
        .filter_map(|p| all.iter().find(|c| c.name().starts_with(p)).cloned())
        .collect()
}

fn topology_family_key(name: &str) -> &'static str {
    for key in [
        "unit-held",
        "unit-streaming",
        "cube-groups-held",
        "cube-groups-streaming",
        "plane-held",
        "plane-streaming",
        "cube-held",
        "cube-streaming",
    ] {
        if name.starts_with(key) {
            return key;
        }
    }
    panic!("unexpected compose candidate name: {name}");
}

fn assert_full_topology_coverage(
    executed: &std::collections::BTreeSet<&'static str>,
    context: &str,
) {
    for key in [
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
            executed.contains(key),
            "{context}: topology {key} never executed across corpus; executed={executed:?}"
        );
    }
}

#[test]
fn composed_integer_wrapping_bitxor_and_edge_monoid_all_any_across_all_topologies() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let cands = representative_candidates(&hw);
    let mut executed_integer = std::collections::BTreeSet::new();
    let mut executed_odd_prod = std::collections::BTreeSet::new();
    let mut executed_edge = std::collections::BTreeSet::new();

    const I8: ElemType = ElemType::Int(cubecl::ir::IntKind::I8);
    const I16: ElemType = ElemType::Int(cubecl::ir::IntKind::I16);
    const I32: ElemType = ElemType::Int(cubecl::ir::IntKind::I32);
    const I64: ElemType = ElemType::Int(cubecl::ir::IntKind::I64);
    const U8: ElemType = ElemType::UInt(cubecl::ir::UIntKind::U8);
    const U32: ElemType = ElemType::UInt(cubecl::ir::UIntKind::U32);

    // 1. Signed i8 overflowing Sum, Prod, Max, Min, BitXor on ragged (5x73) and vectorized (4x64)
    for &(rows, cols) in &[(5usize, 73usize), (4usize, 64usize)] {
        let data: Vec<i8> = (0..rows * cols)
            .map(|i| match i % 5 {
                0 => i8::MAX,
                1 => i8::MIN,
                2 => 97,
                3 => -73,
                _ => ((i as i32 * 31) as i8).wrapping_add(5),
            })
            .collect();
        let x_h = client.create_from_slice(i8::as_bytes(&data));
        for op in [
            ReduceOperation::Sum,
            ReduceOperation::Prod,
            ReduceOperation::Max,
            ReduceOperation::Min,
            ReduceOperation::BitXor,
        ] {
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(op, 0, false),
                I8,
                I8,
                RetentionSummary::simple(I8, 0, 1, 0),
            );
            let want: Vec<i8> = (0..rows)
                .map(|r| {
                    let row = &data[r * cols..(r + 1) * cols];
                    match op {
                        ReduceOperation::Sum => row.iter().copied().fold(0i8, i8::wrapping_add),
                        ReduceOperation::Prod => row.iter().copied().fold(1i8, i8::wrapping_mul),
                        ReduceOperation::Max => *row.iter().max().unwrap(),
                        ReduceOperation::Min => *row.iter().min().unwrap(),
                        ReduceOperation::BitXor => row.iter().copied().fold(0i8, |a, b| a ^ b),
                        _ => unreachable!(),
                    }
                })
                .collect();
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows);
                cand.launch::<ScalarOuterProgram<i8>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = i8::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "i8 {op:?} ({rows}x{cols}) {}", cand.name());
                executed_integer.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for i8 {op:?} {rows}x{cols}"
            );
        }
    }

    // 2. Signed i16, i32, i64 and unsigned u8 overflowing Sum/Prod/Max/Min/BitXor on ragged 4x73
    {
        let (rows, cols) = (4usize, 73usize);
        // i16
        let i16_data: Vec<i16> = (0..rows * cols)
            .map(|i| match i % 4 {
                0 => i16::MAX,
                1 => i16::MIN,
                2 => 23_451,
                _ => -19_123,
            })
            .collect();
        let x_h = client.create_from_slice(i16::as_bytes(&i16_data));
        for op in [
            ReduceOperation::Sum,
            ReduceOperation::Prod,
            ReduceOperation::Max,
            ReduceOperation::Min,
            ReduceOperation::BitXor,
        ] {
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(op, 0, false),
                I16,
                I16,
                RetentionSummary::simple(I16, 0, 2, 0),
            );
            let want: Vec<i16> = (0..rows)
                .map(|r| {
                    let row = &i16_data[r * cols..(r + 1) * cols];
                    match op {
                        ReduceOperation::Sum => row.iter().copied().fold(0i16, i16::wrapping_add),
                        ReduceOperation::Prod => row.iter().copied().fold(1i16, i16::wrapping_mul),
                        ReduceOperation::Max => *row.iter().max().unwrap(),
                        ReduceOperation::Min => *row.iter().min().unwrap(),
                        ReduceOperation::BitXor => row.iter().copied().fold(0i16, |a, b| a ^ b),
                        _ => unreachable!(),
                    }
                })
                .collect();
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows * 2);
                cand.launch::<ScalarOuterProgram<i16>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = i16::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "i16 {op:?} {}", cand.name());
                executed_integer.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for i16 {op:?} {rows}x{cols}, ran {ran}"
            );
        }

        // i32
        let i32_data: Vec<i32> = (0..rows * cols)
            .map(|i| match i % 4 {
                0 => i32::MAX,
                1 => i32::MIN,
                2 => 1_000_000_007,
                _ => -777_777_777,
            })
            .collect();
        let x_h = client.create_from_slice(i32::as_bytes(&i32_data));
        for op in [
            ReduceOperation::Sum,
            ReduceOperation::Prod,
            ReduceOperation::BitXor,
        ] {
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(op, 0, false),
                I32,
                I32,
                RetentionSummary::simple(I32, 0, 4, 0),
            );
            let want: Vec<i32> = (0..rows)
                .map(|r| {
                    let row = &i32_data[r * cols..(r + 1) * cols];
                    match op {
                        ReduceOperation::Sum => row.iter().copied().fold(0i32, i32::wrapping_add),
                        ReduceOperation::Prod => row.iter().copied().fold(1i32, i32::wrapping_mul),
                        ReduceOperation::BitXor => row.iter().copied().fold(0i32, |a, b| a ^ b),
                        _ => unreachable!(),
                    }
                })
                .collect();
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows * 4);
                cand.launch::<ScalarOuterProgram<i32>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = i32::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "i32 {op:?} {}", cand.name());
                executed_integer.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for i32 {op:?} {rows}x{cols}, ran {ran}"
            );
        }

        // i64 (also verify non-f64 selection on large 2048x1024 shape)
        let i64_data: Vec<i64> = (0..rows * cols)
            .map(|i| match i % 4 {
                0 => i64::MAX,
                1 => i64::MIN,
                2 => 3_000_000_000_000_000_019,
                _ => -5_000_000_000_000_000_023,
            })
            .collect();
        let x_h = client.create_from_slice(i64::as_bytes(&i64_data));
        for op in [
            ReduceOperation::Sum,
            ReduceOperation::Prod,
            ReduceOperation::Max,
            ReduceOperation::Min,
            ReduceOperation::BitXor,
        ] {
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(op, 0, false),
                I64,
                I64,
                RetentionSummary::simple(I64, 0, 8, 0),
            );
            let want: Vec<i64> = (0..rows)
                .map(|r| {
                    let row = &i64_data[r * cols..(r + 1) * cols];
                    match op {
                        ReduceOperation::Sum => row.iter().copied().fold(0i64, i64::wrapping_add),
                        ReduceOperation::Prod => row.iter().copied().fold(1i64, i64::wrapping_mul),
                        ReduceOperation::Max => *row.iter().max().unwrap(),
                        ReduceOperation::Min => *row.iter().min().unwrap(),
                        ReduceOperation::BitXor => row.iter().copied().fold(0i64, |a, b| a ^ b),
                        _ => unreachable!(),
                    }
                })
                .collect();
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows * 8);
                cand.launch::<ScalarOuterProgram<i64>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = i64::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "i64 {op:?} {}", cand.name());
                executed_integer.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for i64 {op:?} {rows}x{cols}, ran {ran}"
            );
        }

        // u8 unsigned bounds (0, 127, 128, 255)
        let u8_data: Vec<u8> = (0..rows * cols)
            .map(|i| match i % 4 {
                0 => 0u8,
                1 => 127,
                2 => 128,
                _ => 255,
            })
            .collect();
        let x_h = client.create_from_slice(u8::as_bytes(&u8_data));
        for op in [
            ReduceOperation::Sum,
            ReduceOperation::Prod,
            ReduceOperation::Max,
            ReduceOperation::Min,
            ReduceOperation::BitXor,
        ] {
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(op, 0, false),
                U8,
                U8,
                RetentionSummary::simple(U8, 0, 1, 0),
            );
            let want: Vec<u8> = (0..rows)
                .map(|r| {
                    let row = &u8_data[r * cols..(r + 1) * cols];
                    match op {
                        ReduceOperation::Sum => row.iter().copied().fold(0u8, u8::wrapping_add),
                        ReduceOperation::Prod => row.iter().copied().fold(1u8, u8::wrapping_mul),
                        ReduceOperation::Max => *row.iter().max().unwrap(),
                        ReduceOperation::Min => *row.iter().min().unwrap(),
                        ReduceOperation::BitXor => row.iter().copied().fold(0u8, |a, b| a ^ b),
                        _ => unreachable!(),
                    }
                })
                .collect();
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows);
                cand.launch::<ScalarOuterProgram<u8>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = u8::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "u8 {op:?} {}", cand.name());
                executed_integer.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for u8 {op:?} {rows}x{cols}, ran {ran}"
            );
        }
    }
    assert_full_topology_coverage(&executed_integer, "composed integer wrapping/BitXor corpus");

    // 2b. Odd-only, nonzero overflowing modular products across all 5 integer widths and both
    //     short vectorized (4x16) and ragged (4x73) shapes so every topology family exercises
    //     non-absorbing modular multiplication.
    for &(rows, cols) in &[(4usize, 16usize), (4usize, 73usize)] {
        // i8 odd nonzero Prod
        {
            let data: Vec<i8> = (0..rows * cols)
                .map(|i| {
                    let v = (((i * 37 + 13) & 0xff) as u8 | 1) as i8;
                    if i % 3 == 0 { v.wrapping_neg() } else { v }
                })
                .collect();
            let want: Vec<i8> = (0..rows)
                .map(|r| {
                    data[r * cols..(r + 1) * cols]
                        .iter()
                        .copied()
                        .fold(1i8, i8::wrapping_mul)
                })
                .collect();
            assert!(want.iter().all(|&v| v != 0), "odd i8 prod must be nonzero");
            let x_h = client.create_from_slice(i8::as_bytes(&data));
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(ReduceOperation::Prod, 0, false),
                I8,
                I8,
                RetentionSummary::simple(I8, 0, 1, 0),
            );
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows);
                cand.launch::<ScalarOuterProgram<i8>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = i8::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "i8 odd Prod ({rows}x{cols}) {}", cand.name());
                executed_odd_prod.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for i8 odd Prod {rows}x{cols}"
            );
        }

        // i16 odd nonzero Prod
        {
            let data: Vec<i16> = (0..rows * cols)
                .map(|i| {
                    let v = (((i * 19_123 + 7_331) & 0xffff) as u16 | 1) as i16;
                    if i % 3 == 1 { v.wrapping_neg() } else { v }
                })
                .collect();
            let want: Vec<i16> = (0..rows)
                .map(|r| {
                    data[r * cols..(r + 1) * cols]
                        .iter()
                        .copied()
                        .fold(1i16, i16::wrapping_mul)
                })
                .collect();
            assert!(want.iter().all(|&v| v != 0), "odd i16 prod must be nonzero");
            let x_h = client.create_from_slice(i16::as_bytes(&data));
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(ReduceOperation::Prod, 0, false),
                I16,
                I16,
                RetentionSummary::simple(I16, 0, 2, 0),
            );
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows * 2);
                cand.launch::<ScalarOuterProgram<i16>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = i16::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "i16 odd Prod ({rows}x{cols}) {}", cand.name());
                executed_odd_prod.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for i16 odd Prod {rows}x{cols}"
            );
        }

        // i32 odd nonzero Prod
        {
            let data: Vec<i32> = (0..rows * cols)
                .map(|i| {
                    let v =
                        (((i as u32).wrapping_mul(1_000_000_007).wrapping_add(777_777)) | 1) as i32;
                    if i % 2 == 1 { v.wrapping_neg() } else { v }
                })
                .collect();
            let want: Vec<i32> = (0..rows)
                .map(|r| {
                    data[r * cols..(r + 1) * cols]
                        .iter()
                        .copied()
                        .fold(1i32, i32::wrapping_mul)
                })
                .collect();
            assert!(want.iter().all(|&v| v != 0), "odd i32 prod must be nonzero");
            let x_h = client.create_from_slice(i32::as_bytes(&data));
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(ReduceOperation::Prod, 0, false),
                I32,
                I32,
                RetentionSummary::simple(I32, 0, 4, 0),
            );
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows * 4);
                cand.launch::<ScalarOuterProgram<i32>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = i32::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "i32 odd Prod ({rows}x{cols}) {}", cand.name());
                executed_odd_prod.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for i32 odd Prod {rows}x{cols}"
            );
        }

        // i64 odd nonzero Prod
        {
            let data: Vec<i64> = (0..rows * cols)
                .map(|i| {
                    let v = (((i as u64)
                        .wrapping_mul(3_000_000_000_000_000_019)
                        .wrapping_add(5_000_000_000_000_000_023))
                        | 1) as i64;
                    if i % 2 == 0 { v.wrapping_neg() } else { v }
                })
                .collect();
            let want: Vec<i64> = (0..rows)
                .map(|r| {
                    data[r * cols..(r + 1) * cols]
                        .iter()
                        .copied()
                        .fold(1i64, i64::wrapping_mul)
                })
                .collect();
            assert!(want.iter().all(|&v| v != 0), "odd i64 prod must be nonzero");
            let x_h = client.create_from_slice(i64::as_bytes(&data));
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(ReduceOperation::Prod, 0, false),
                I64,
                I64,
                RetentionSummary::simple(I64, 0, 8, 0),
            );
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows * 8);
                cand.launch::<ScalarOuterProgram<i64>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = i64::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "i64 odd Prod ({rows}x{cols}) {}", cand.name());
                executed_odd_prod.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for i64 odd Prod {rows}x{cols}"
            );
        }

        // u8 odd nonzero Prod
        {
            let data: Vec<u8> = (0..rows * cols)
                .map(|i| (((i * 53 + 17) & 0xff) as u8) | 1)
                .collect();
            let want: Vec<u8> = (0..rows)
                .map(|r| {
                    data[r * cols..(r + 1) * cols]
                        .iter()
                        .copied()
                        .fold(1u8, u8::wrapping_mul)
                })
                .collect();
            assert!(want.iter().all(|&v| v != 0), "odd u8 prod must be nonzero");
            let x_h = client.create_from_slice(u8::as_bytes(&data));
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(ReduceOperation::Prod, 0, false),
                U8,
                U8,
                RetentionSummary::simple(U8, 0, 1, 0),
            );
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows);
                cand.launch::<ScalarOuterProgram<u8>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = u8::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "u8 odd Prod ({rows}x{cols}) {}", cand.name());
                executed_odd_prod.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for u8 odd Prod {rows}x{cols}"
            );
        }
    }
    assert_full_topology_coverage(
        &executed_odd_prod,
        "composed odd-only nonzero wrapping Prod corpus",
    );

    // 3. Ragged All (must pad inactive units with 1) vs Any (must pad with 0) on u32 0/1 flags
    {
        let (rows, cols) = (4usize, 13usize); // < 32 lanes AND < 128 threads -> inactive lanes/planes!
        let mut flags = vec![0u32; rows * cols];
        // Row 0: all ones -> All=1, Any=1
        flags[0..cols].fill(1);
        // Row 1: all zeros -> All=0, Any=0
        // Row 2: single one at last index -> All=0, Any=1
        flags[2 * cols + cols - 1] = 1;
        // Row 3: all ones except single zero at last index -> All=0, Any=1
        flags[3 * cols..(3 * cols + cols - 1)].fill(1);
        let x_h = client.create_from_slice(u32::as_bytes(&flags));

        for (op, want) in [
            (ReduceOperation::All, vec![1u32, 0, 0, 0]),
            (ReduceOperation::Any, vec![1u32, 0, 1, 1]),
        ] {
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec::single_scalar(op, 0, false),
                U32,
                U32,
                RetentionSummary::simple(U32, 0, 4, 0),
            );
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let out_h = client.empty(rows * 4);
                cand.launch::<ScalarOuterProgram<u32>>(&client, &prob, |prep| {
                    ScalarOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let got = u32::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                assert_eq!(got, want, "ragged u32 {op:?} {}", cand.name());
                executed_edge.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert_eq!(
                ran,
                cands.len(),
                "all 8 representative topologies must run for ragged {op:?}"
            );
        }
    }
    assert_full_topology_coverage(&executed_edge, "composed ragged All/Any corpus");

    // 4. Selection check: i64 single-pass outer-only must NOT inherit f64's 1-warp throttling
    //    on long rows (2048x1024 -> 512 lines -> CubeHeld for i64 vs PlaneStreaming/PlaneHeld for f64).
    {
        let i64_prob = ComposeRoutineProblem::dense_composed(
            &[2048, 1024],
            1,
            ComposeSpec::single_scalar(ReduceOperation::Sum, 0, false),
            I64,
            I64,
            RetentionSummary::simple(I64, 0, 8, 0),
        );
        let f64_prob = ComposeRoutineProblem::dense_composed(
            &[2048, 1024],
            1,
            ComposeSpec::single_scalar(ReduceOperation::Sum, 0, false),
            ElemType::Float(cubecl::ir::FloatKind::F64),
            ElemType::Float(cubecl::ir::FloatKind::F64),
            RetentionSummary::simple(ElemType::Float(cubecl::ir::FloatKind::F64), 0, 8, 0),
        );
        let i64_sel = ComposeCandidate::select_by_rule(&hw, &i64_prob).unwrap();
        let f64_sel = ComposeCandidate::select_by_rule(&hw, &f64_prob).unwrap();
        assert!(
            i64_sel.starts_with("cube-"),
            "i64 2048x1024 should pick multi-plane cube, got {i64_sel}"
        );
        assert!(
            f64_sel.starts_with("plane-"),
            "f64 2048x1024 should keep 1-warp plane throttling, got {f64_sel}"
        );
    }
}

#[test]
fn composed_indexed_argmax_argmin_and_mixed_sum_across_all_topologies() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let cands = representative_candidates(&hw);
    let mut executed_f32_indexed = std::collections::BTreeSet::new();
    let mut executed_int_indexed = std::collections::BTreeSet::new();
    let mut executed_mixed = std::collections::BTreeSet::new();

    const F32: ElemType = ElemType::Float(cubecl::ir::FloatKind::F32);
    const I8: ElemType = ElemType::Int(cubecl::ir::IntKind::I8);
    const I64: ElemType = ElemType::Int(cubecl::ir::IntKind::I64);
    const U8: ElemType = ElemType::UInt(cubecl::ir::UIntKind::U8);

    // 0. Guard check: reduced_extent >= u32::MAX must decline for indexed items.
    {
        let huge = ComposeRoutineProblem::dense_composed(
            &[1, u32::MAX as usize],
            1,
            ComposeSpec {
                barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::arg_max()], 0)],
                total_outer_live_words: 0,
                has_final_element_stage: false,
            },
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 4, 0),
        );
        for cand in &cands {
            assert!(
                cand.try_prepare_problem(&huge).is_err(),
                "{} must refuse reduced_extent == u32::MAX",
                cand.name()
            );
        }
    }

    // 1. Float32 ragged (cols=37, cols=1 singleton, cols=2) & aligned (cols=64) across all 8
    //    topologies (plus portable Halving!) covering: negative-only, positive-only, [-0.0, +0.0],
    //    [+0.0, -0.0], multiple NaNs, all -inf, all +inf, ties.
    for &cols in &[1usize, 2, 13, 37, 64] {
        let rows = 8usize;
        let mut x = vec![0.0f32; rows * cols];
        // Row 0: negative-only (argmax padding must NEVER win)
        for (c, slot) in x[..cols].iter_mut().enumerate() {
            *slot = -100.0 + (c % 7) as f32 * 0.5;
        }
        // Row 1: positive-only (argmin padding must NEVER win)
        for c in 0..cols {
            x[cols + c] = 100.0 - (c % 7) as f32 * 0.5;
        }
        // Row 2: [-0.0, +0.0, ...] -> winner must be (-0.0, 0) for both ArgMax & ArgMin!
        for c in 0..cols {
            x[2 * cols + c] = if c % 2 == 0 { -0.0 } else { 0.0 };
        }
        // Row 3: [+0.0, -0.0, ...] -> winner must be (+0.0, 0) for both ArgMax & ArgMin!
        for c in 0..cols {
            x[3 * cols + c] = if c % 2 == 0 { 0.0 } else { -0.0 };
        }
        // Row 4: multiple NaNs -> first NaN index wins
        for c in 0..cols {
            x[4 * cols + c] = c as f32;
        }
        if cols >= 2 {
            x[4 * cols + cols / 2] = f32::NAN;
            x[4 * cols + cols - 1] = f32::NAN;
        } else {
            x[4 * cols] = f32::NAN;
        }
        // Row 5: all -inf
        x[5 * cols..6 * cols].fill(f32::NEG_INFINITY);
        // Row 6: all +inf
        x[6 * cols..7 * cols].fill(f32::INFINITY);
        // Row 7: ties at interior indices
        for c in 0..cols {
            x[7 * cols + c] = ((c * 5) % 9) as f32 - 4.0;
        }

        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for (item_spec, is_max) in [
            (ReduceItemSpec::arg_max(), true),
            (ReduceItemSpec::arg_min(), false),
        ] {
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec {
                    barriers: vec![BarrierSpec::new(vec![item_spec], 0)],
                    total_outer_live_words: 0,
                    has_final_element_stage: false,
                },
                F32,
                F32,
                RetentionSummary::simple(F32, 0, 4, 0),
            );
            let expected: Vec<(f32, u32)> = (0..rows)
                .map(|r| {
                    let row = &x[r * cols..(r + 1) * cols];
                    if let Some(pos) = row.iter().position(|v| v.is_nan()) {
                        return (row[pos], pos as u32);
                    }
                    let mut best = (row[0], 0u32);
                    for (c, &v) in row.iter().enumerate().skip(1) {
                        let wins = if is_max { v > best.0 } else { v < best.0 };
                        if wins {
                            best = (v, c as u32);
                        }
                    }
                    best
                })
                .collect();

            // Also test portable Halving device alongside live device candidates!
            let mut test_cands = cands.clone();
            if cols == 13 || cols == 37 {
                let halving_hw = devices::lacking_every_feature(hw.clone());
                for c in ComposeCandidate::list(&halving_hw) {
                    if c.name() == "cube-groups-held units=16"
                        || c.name() == "cube-groups-streaming units=16"
                    {
                        test_cands.push(c);
                    }
                }
            }

            let mut ran = 0usize;
            for cand in &test_cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let ov_h = client.empty(rows * 4);
                let oi_h = client.empty(rows * 4);
                cand.launch::<IndexedOuterProgram<f32>>(&client, &prob, |prep| {
                    IndexedOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(ov_h.clone(), rows) },
                        unsafe { BufferArg::from_raw_parts(oi_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let ov = f32::from_bytes(&client.read_one_unchecked(ov_h)).to_vec();
                let oi = u32::from_bytes(&client.read_one_unchecked(oi_h)).to_vec();
                for r in 0..rows {
                    let (wv, wi) = expected[r];
                    assert_eq!(
                        oi[r],
                        wi,
                        "f32 cols={cols} is_max={is_max} row={r} {} idx",
                        cand.name()
                    );
                    if wv.is_nan() {
                        assert!(
                            ov[r].is_nan(),
                            "f32 cols={cols} is_max={is_max} row={r} {} expected NaN, got {}",
                            cand.name(),
                            ov[r]
                        );
                    } else {
                        assert_eq!(
                            ov[r].to_bits(),
                            wv.to_bits(),
                            "f32 cols={cols} is_max={is_max} row={r} {} val bits (got {}, want {})",
                            cand.name(),
                            ov[r],
                            wv
                        );
                    }
                }
                executed_f32_indexed.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 6,
                "expected >=6 topologies for f32 indexed cols={cols} is_max={is_max}, ran {ran}"
            );
        }
    }
    assert_full_topology_coverage(
        &executed_f32_indexed,
        "composed f32 indexed ArgMax/ArgMin corpus",
    );

    // 2. Integer type-bound ragged rows: i8 (all i8::MIN / i8::MAX), u8 (all 0 / 255), i64
    //    Run across both short ragged (3x13, fits UnitHeld) and wider ragged (3x19).
    for &(rows, cols) in &[(3usize, 13usize), (3usize, 19usize)] {
        // i8
        let mut iv = vec![0i8; rows * cols];
        iv[0..cols].fill(i8::MIN);
        iv[cols..2 * cols].fill(i8::MAX);
        for c in 0..cols {
            iv[2 * cols + c] = ((c as i32 * 19) % 41 - 20) as i8;
        }
        let x_h = client.create_from_slice(i8::as_bytes(&iv));
        for (item_spec, is_max) in [
            (ReduceItemSpec::arg_max(), true),
            (ReduceItemSpec::arg_min(), false),
        ] {
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec {
                    barriers: vec![BarrierSpec::new(vec![item_spec], 0)],
                    total_outer_live_words: 0,
                    has_final_element_stage: false,
                },
                I8,
                I8,
                RetentionSummary::simple(I8, 0, 1, 0),
            );
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let ov_h = client.empty(rows);
                let oi_h = client.empty(rows * 4);
                cand.launch::<IndexedOuterProgram<i8>>(&client, &prob, |prep| {
                    IndexedOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(ov_h.clone(), rows) },
                        unsafe { BufferArg::from_raw_parts(oi_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let ov = i8::from_bytes(&client.read_one_unchecked(ov_h)).to_vec();
                let oi = u32::from_bytes(&client.read_one_unchecked(oi_h)).to_vec();
                assert_eq!((ov[0], oi[0]), (i8::MIN, 0), "i8 all-MIN {}", cand.name());
                assert_eq!((ov[1], oi[1]), (i8::MAX, 0), "i8 all-MAX {}", cand.name());
                let row2 = &iv[2 * cols..3 * cols];
                let (wv, wi) = row2
                    .iter()
                    .enumerate()
                    .fold((row2[0], 0u32), |best, (c, &v)| {
                        let wins = if is_max { v > best.0 } else { v < best.0 };
                        if wins { (v, c as u32) } else { best }
                    });
                assert_eq!((ov[2], oi[2]), (wv, wi), "i8 row2 {}", cand.name());
                executed_int_indexed.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for i8 indexed ({rows}x{cols}) is_max={is_max}, ran {ran}"
            );
        }

        // u8 (all 0 and all 255)
        let mut uv = vec![0u8; rows * cols];
        uv[0..cols].fill(0);
        uv[cols..2 * cols].fill(255);
        for c in 0..cols {
            uv[2 * cols + c] = if c == 11 { 200 } else { 100 };
        }
        let x_h = client.create_from_slice(u8::as_bytes(&uv));
        for (item_spec, want_v, want_i) in [
            (ReduceItemSpec::arg_max(), [0u8, 255, 200], [0u32, 0, 11]),
            (ReduceItemSpec::arg_min(), [0u8, 255, 100], [0u32, 0, 0]),
        ] {
            let prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec {
                    barriers: vec![BarrierSpec::new(vec![item_spec], 0)],
                    total_outer_live_words: 0,
                    has_final_element_stage: false,
                },
                U8,
                U8,
                RetentionSummary::simple(U8, 0, 1, 0),
            );
            let mut ran = 0usize;
            for cand in &cands {
                if cand.try_prepare_problem(&prob).is_err() {
                    continue;
                }
                let ov_h = client.empty(rows);
                let oi_h = client.empty(rows * 4);
                cand.launch::<IndexedOuterProgram<u8>>(&client, &prob, |prep| {
                    IndexedOuterArgLaunch::new(
                        unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                        unsafe { BufferArg::from_raw_parts(ov_h.clone(), rows) },
                        unsafe { BufferArg::from_raw_parts(oi_h.clone(), rows) },
                        prob.lines_per_row(prep.lane_count()),
                    )
                })
                .unwrap();
                let ov = u8::from_bytes(&client.read_one_unchecked(ov_h)).to_vec();
                let oi = u32::from_bytes(&client.read_one_unchecked(oi_h)).to_vec();
                assert_eq!(ov, want_v, "u8 val {}", cand.name());
                assert_eq!(oi, want_i, "u8 idx {}", cand.name());
                executed_int_indexed.insert(topology_family_key(cand.name()));
                ran += 1;
            }
            assert!(
                ran >= 4,
                "expected >=4 topologies for u8 indexed ({rows}x{cols}), ran {ran}"
            );
        }

        // i64 (64-bit value + lossless u32 index)
        let mut i64v = vec![0i64; rows * cols];
        i64v[0..cols].fill(i64::MIN);
        i64v[cols..2 * cols].fill(i64::MAX);
        let peak_col = cols - 3;
        for c in 0..cols {
            i64v[2 * cols + c] = if c == peak_col {
                i64::MAX - 1
            } else {
                -(c as i64) * 1_000_000_000_000
            };
        }
        let x_h = client.create_from_slice(i64::as_bytes(&i64v));
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            ComposeSpec {
                barriers: vec![BarrierSpec::new(vec![ReduceItemSpec::arg_max()], 0)],
                total_outer_live_words: 0,
                has_final_element_stage: false,
            },
            I64,
            I64,
            RetentionSummary::simple(I64, 0, 8, 0),
        );
        let mut ran = 0usize;
        for cand in &cands {
            if cand.try_prepare_problem(&prob).is_err() {
                continue;
            }
            let ov_h = client.empty(rows * 8);
            let oi_h = client.empty(rows * 4);
            cand.launch::<IndexedOuterProgram<i64>>(&client, &prob, |prep| {
                IndexedOuterArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(ov_h.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(oi_h.clone(), rows) },
                    prob.lines_per_row(prep.lane_count()),
                )
            })
            .unwrap();
            let ov = i64::from_bytes(&client.read_one_unchecked(ov_h)).to_vec();
            let oi = u32::from_bytes(&client.read_one_unchecked(oi_h)).to_vec();
            assert_eq!(
                ov,
                [i64::MIN, i64::MAX, i64::MAX - 1],
                "i64 val {}",
                cand.name()
            );
            assert_eq!(oi, [0u32, 0, peak_col as u32], "i64 idx {}", cand.name());
            executed_int_indexed.insert(topology_family_key(cand.name()));
            ran += 1;
        }
        assert!(
            ran >= 4,
            "expected >=4 topologies for i64 indexed ({rows}x{cols}), ran {ran}"
        );
    }
    assert_full_topology_coverage(
        &executed_int_indexed,
        "composed integer indexed ArgMax/ArgMin corpus",
    );

    // 3. Mixed barrier: Scalar(Sum) + ArgMax in one barrier across all topologies
    for &(rows, cols) in &[(4usize, 16usize), (4usize, 73usize)] {
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 11 + 3) % 23) as f32 - 25.0)
            .collect();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            ComposeSpec {
                barriers: vec![BarrierSpec::new(
                    vec![
                        ReduceItemSpec::scalar(ReduceOperation::Sum),
                        ReduceItemSpec::arg_max(),
                    ],
                    0,
                )],
                total_outer_live_words: 0,
                has_final_element_stage: false,
            },
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 4, 0),
        );
        let mut ran = 0usize;
        for cand in &cands {
            if cand.try_prepare_problem(&prob).is_err() {
                continue;
            }
            let os_h = client.empty(rows * 4);
            let ov_h = client.empty(rows * 4);
            let oi_h = client.empty(rows * 4);
            cand.launch::<SumPlusArgMaxProgram>(&client, &prob, |prep| {
                SumPlusArgMaxArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(os_h.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(ov_h.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(oi_h.clone(), rows) },
                    prob.lines_per_row(prep.lane_count()),
                )
            })
            .unwrap();
            let os = f32::from_bytes(&client.read_one_unchecked(os_h)).to_vec();
            let ov = f32::from_bytes(&client.read_one_unchecked(ov_h)).to_vec();
            let oi = u32::from_bytes(&client.read_one_unchecked(oi_h)).to_vec();
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let want_sum: f32 = row.iter().sum();
                let (want_val, want_idx) =
                    row.iter()
                        .enumerate()
                        .fold((row[0], 0u32), |best, (c, &v)| {
                            if v > best.0 { (v, c as u32) } else { best }
                        });
                assert!((os[r] - want_sum).abs() < 1e-3, "mixed sum {}", cand.name());
                assert_eq!(
                    ov[r].to_bits(),
                    want_val.to_bits(),
                    "mixed val {}",
                    cand.name()
                );
                assert_eq!(oi[r], want_idx, "mixed idx {}", cand.name());
            }
            executed_mixed.insert(topology_family_key(cand.name()));
            ran += 1;
        }
        assert!(
            ran >= 6,
            "expected >=6 topologies for mixed Sum+ArgMax ({rows}x{cols}), ran {ran}"
        );
    }
    assert_full_topology_coverage(&executed_mixed, "composed mixed Sum+ArgMax corpus");
}

// ===========================================================================
// Online softmax (OnlineSoftmaxReduce, OnlineSoftmaxCombine) & FMax compose tests
// ===========================================================================

#[derive(CubeType, CubeLaunch)]
struct OnlineSoftmaxArg {
    x: &'static [f32],
    max_out: &'static mut [f32],
    sum_out: &'static mut [f32],
    prob_out: &'static mut [f32],
    lines_per_row: usize,
}

struct OnlineSoftmaxProgram;

#[cube]
impl ComposeProgram for OnlineSoftmaxProgram {
    type Arg = OnlineSoftmaxArg;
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
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        let m = f32::cast_from(*reduced_results.index(0usize));
        let s = f32::cast_from(*reduced_results.index(1usize));
        arg.max_out[row] = m;
        arg.sum_out[row] = s;
        *outer_words.index_mut(0usize) = u32::reinterpret(m);
        *outer_words.index_mut(1usize) = u32::reinterpret(s);
    }

    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &Vector<f32, N>,
        outer_words: &Sequence<u32>,
    ) {
        let m = f32::reinterpret(*outer_words.index(0usize));
        let s = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let y = (*held - Vector::<f32, N>::new(m)).exp() / Vector::<f32, N>::new(s);
        arg.prob_out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = y;
    }

    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    ) {
        let m = f32::reinterpret(*outer_words.index(0usize));
        let s = f32::reinterpret(*outer_words.index(1usize));
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
        let y = (x - Vector::<f32, N>::new(m)).exp() / Vector::<f32, N>::new(s);
        arg.prob_out.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = y;
    }
}

#[derive(CubeType, CubeLaunch)]
struct OnlineSoftmaxCombineArg {
    in_max: &'static [f32],
    in_sum: &'static [f32],
    out_max: &'static mut [f32],
    out_sum: &'static mut [f32],
    lines_per_row: usize,
}

struct OnlineSoftmaxCombineProgram;

#[cube]
impl ComposeProgram for OnlineSoftmaxCombineProgram {
    type Arg = OnlineSoftmaxCombineArg;
    type Held = cubek_reduce::compose::NoHeldFamily;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> u32 {
        0u32
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        _held: &mut u32,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let m = arg.in_max.as_vectorized().with_vector_size::<N>()[idx];
        let s = arg.in_sum.as_vectorized().with_vector_size::<N>()[idx];
        reduced_inputs.push(Vector::<Acc, N>::cast_from(m));
        reduced_inputs.push(Vector::<Acc, N>::cast_from(s));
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
        let m = arg.in_max.as_vectorized().with_vector_size::<N>()[idx];
        let s = arg.in_sum.as_vectorized().with_vector_size::<N>()[idx];
        reduced_inputs.push(Vector::<Acc, N>::cast_from(m));
        reduced_inputs.push(Vector::<Acc, N>::cast_from(s));
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        _outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        arg.out_max[row] = f32::cast_from(*reduced_results.index(0usize));
        arg.out_sum[row] = f32::cast_from(*reduced_results.index(1usize));
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &u32,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
    }
}

#[derive(CubeType, CubeLaunch)]
struct ScalarOuterOnlyF32Arg {
    x: &'static [f32],
    out: &'static mut [f32],
    lines_per_row: usize,
}

struct ScalarOuterOnlyF32Program;

#[cube]
impl ComposeProgram for ScalarOuterOnlyF32Program {
    type Arg = ScalarOuterOnlyF32Arg;
    type Held = cubek_reduce::compose::NoHeldFamily;

    fn empty_held<N: Size>(_arg: &Self::Arg) -> u32 {
        0u32
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        _held: &mut u32,
        _outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] _barrier: usize,
    ) {
        let idx = row * arg.lines_per_row + line;
        let x = arg.x.as_vectorized().with_vector_size::<N>()[idx];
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
        row: usize,
        reduced_results: &Sequence<Acc>,
        _reduced_indices: &Sequence<u32>,
        _outer_words: &mut Sequence<u32>,
        #[comptime] _barrier: usize,
    ) {
        arg.out[row] = f32::cast_from(*reduced_results.index(0usize));
    }

    fn eval_final_held<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _held: &u32,
        _outer_words: &Sequence<u32>,
    ) {
    }

    fn eval_final_streaming<N: Size>(
        _arg: &mut Self::Arg,
        _row: usize,
        _line: usize,
        _outer_words: &Sequence<u32>,
    ) {
    }
}

#[test]
fn composed_fmax_and_online_softmax_truth_table_all_topologies() {
    use std::collections::BTreeSet;
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let cands = ComposeCandidate::list(&hw);

    // 1. ReduceOperation::FMax: NaN identity preserves all-NaN -> NaN across ragged & aligned rows
    let mut executed_fmax = BTreeSet::new();
    for &cols in &[1usize, 13, 128] {
        let rows = 5usize;
        let mut x = vec![0.0f32; rows * cols];
        // row 0: all NaN
        x[..cols].fill(f32::NAN);
        // row 1: single NaN at 0, finite elsewhere
        for c in 0..cols {
            x[cols + c] = if c == 0 {
                f32::NAN
            } else {
                -2.0 + c as f32 * 0.25
            };
        }
        // row 2: all -inf
        for c in 0..cols {
            x[2 * cols + c] = f32::NEG_INFINITY;
        }
        // row 3: all -0.0
        for c in 0..cols {
            x[3 * cols + c] = -0.0f32;
        }
        // row 4: -0.0 with one +0.0 at end
        for c in 0..cols {
            x[4 * cols + c] = if c + 1 == cols { 0.0f32 } else { -0.0f32 };
        }
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            ComposeSpec {
                barriers: vec![BarrierSpec::new(
                    vec![ReduceItemSpec::scalar(ReduceOperation::FMax)],
                    0,
                )],
                total_outer_live_words: 0,
                has_final_element_stage: false,
            },
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 4, 0),
        );
        for cand in &cands {
            if cand.try_prepare_problem(&prob).is_err() {
                continue;
            }
            let out_h = client.empty(rows * 4);
            cand.launch::<ScalarOuterOnlyF32Program>(&client, &prob, |prep| {
                ScalarOuterOnlyF32ArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                    prob.lines_per_row(prep.lane_count()),
                )
            })
            .unwrap();
            let got = f32::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert!(got[0].is_nan(), "fmax all-NaN cols={cols} {}", cand.name());
            if cols == 1 {
                assert!(got[1].is_nan(), "fmax single-NaN D=1 {}", cand.name());
            } else {
                let want = -2.0 + (cols - 1) as f32 * 0.25;
                assert_eq!(
                    got[1].to_bits(),
                    want.to_bits(),
                    "fmax one-NaN cols={cols} {}",
                    cand.name()
                );
            }
            assert_eq!(
                got[2].to_bits(),
                f32::NEG_INFINITY.to_bits(),
                "fmax all-ninf cols={cols} {}",
                cand.name()
            );
            assert_eq!(
                got[3].to_bits(),
                (-0.0f32).to_bits(),
                "fmax all-neg0 cols={cols} {}",
                cand.name()
            );
            assert_eq!(
                got[4].to_bits(),
                0.0f32.to_bits(),
                "fmax neg+pos0 cols={cols} {}",
                cand.name()
            );
            executed_fmax.insert(topology_family_key(cand.name()));
        }
    }
    assert_full_topology_coverage(&executed_fmax, "composed FMax corpus");

    // 2. OnlineSoftmaxReduce (1-operand) + fused softmax epilogue over truth table
    let mut executed_reduce = BTreeSet::new();
    for &cols in &[1usize, 13, 128, 256] {
        let rows = 9usize;
        let mut x = vec![0.0f32; rows * cols];
        // 0: finite constant 1.5
        x[..cols].fill(1.5);
        // 1: all NaN
        for c in 0..cols {
            x[cols + c] = f32::NAN;
        }
        // 2: one NaN at 0, finite elsewhere
        for c in 0..cols {
            x[2 * cols + c] = if c == 0 { f32::NAN } else { 1.0 };
        }
        // 3: all -inf
        for c in 0..cols {
            x[3 * cols + c] = f32::NEG_INFINITY;
        }
        // 4: causal -inf (first elem 2.0, rest -inf)
        for c in 0..cols {
            x[4 * cols + c] = if c == 0 { 2.0 } else { f32::NEG_INFINITY };
        }
        // 5: one +inf at 0, finite elsewhere
        for c in 0..cols {
            x[5 * cols + c] = if c == 0 { f32::INFINITY } else { 1.0 };
        }
        // 6: +inf and -inf
        for c in 0..cols {
            x[6 * cols + c] = if c == 0 {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            };
        }
        // 7: all -0.0
        for c in 0..cols {
            x[7 * cols + c] = -0.0f32;
        }
        // 8: mixed -0.0 / +0.0
        for c in 0..cols {
            x[8 * cols + c] = if c + 1 == cols { 0.0f32 } else { -0.0f32 };
        }
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            ComposeSpec {
                barriers: vec![BarrierSpec::new(
                    vec![ReduceItemSpec::online_softmax_reduce()],
                    2,
                )],
                total_outer_live_words: 2,
                has_final_element_stage: true,
            },
            F32,
            F32,
            RetentionSummary::simple(F32, 4, 4, 4),
        );
        for cand in &cands {
            if cand.try_prepare_problem(&prob).is_err() {
                continue;
            }
            let om_h = client.empty(rows * 4);
            let os_h = client.empty(rows * 4);
            let op_h = client.empty(rows * cols * 4);
            cand.launch::<OnlineSoftmaxProgram>(&client, &prob, |prep| {
                OnlineSoftmaxArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(om_h.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(os_h.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(op_h.clone(), rows * cols) },
                    prob.lines_per_row(prep.lane_count()),
                )
            })
            .unwrap();
            let om = f32::from_bytes(&client.read_one_unchecked(om_h)).to_vec();
            let os = f32::from_bytes(&client.read_one_unchecked(os_h)).to_vec();
            let op = f32::from_bytes(&client.read_one_unchecked(op_h)).to_vec();
            let tag = format!("cols={cols} {}", cand.name());
            // 0: finite
            assert_eq!(om[0].to_bits(), 1.5f32.to_bits(), "finite max {tag}");
            assert!((os[0] - cols as f32).abs() < 1e-3, "finite sum {tag}");
            assert!(
                (op[0] - 1.0 / cols as f32).abs() < 1e-5,
                "finite prob {tag}"
            );
            // 1 & 2: NaN
            assert!(om[1].is_nan() && os[1].is_nan(), "all_nan {tag}");
            assert!(om[2].is_nan() && os[2].is_nan(), "one_nan {tag}");
            assert!(op[2 * cols].is_nan(), "one_nan prob {tag}");
            // 3: all -inf -> (-inf, D), prob NaN
            assert_eq!(om[3].to_bits(), f32::NEG_INFINITY.to_bits(), "ninf m {tag}");
            assert_eq!(os[3].to_bits(), (cols as f32).to_bits(), "ninf s {tag}");
            assert!(op[3 * cols].is_nan(), "ninf prob {tag}");
            // 4: causal -inf -> (2.0, 1.0), prob [1.0, 0.0, ...]
            assert_eq!(om[4].to_bits(), 2.0f32.to_bits(), "causal m {tag}");
            assert_eq!(os[4].to_bits(), 1.0f32.to_bits(), "causal s {tag}");
            assert_eq!(op[4 * cols].to_bits(), 1.0f32.to_bits(), "causal p0 {tag}");
            if cols > 1 {
                assert_eq!(op[4 * cols + 1], 0.0f32, "causal p1 {tag}");
            }
            // 5 & 6: +inf -> (+inf, NaN), prob NaN
            assert_eq!(om[5].to_bits(), f32::INFINITY.to_bits(), "pinf m {tag}");
            assert!(os[5].is_nan(), "pinf s {tag}");
            assert!(op[5 * cols].is_nan(), "pinf prob {tag}");
            assert_eq!(
                om[6].to_bits(),
                f32::INFINITY.to_bits(),
                "pinf_ninf m {tag}"
            );
            assert!(os[6].is_nan(), "pinf_ninf s {tag}");
            // 7 & 8: signed zeros
            assert_eq!(om[7].to_bits(), (-0.0f32).to_bits(), "neg0 m {tag}");
            assert_eq!(os[7].to_bits(), (cols as f32).to_bits(), "neg0 s {tag}");
            assert_eq!(om[8].to_bits(), 0.0f32.to_bits(), "pos0 m {tag}");
            assert_eq!(os[8].to_bits(), (cols as f32).to_bits(), "pos0 s {tag}");

            executed_reduce.insert(topology_family_key(cand.name()));
        }
    }
    assert_full_topology_coverage(&executed_reduce, "composed OnlineSoftmaxReduce corpus");

    // 3. OnlineSoftmaxCombine (2-operand split combine with empty (-inf, 0.0) & dirty partials)
    let mut executed_combine = BTreeSet::new();
    for &splits in &[13usize, 64] {
        let rows = 7usize;
        let mut in_m = vec![f32::NEG_INFINITY; rows * splits];
        let mut in_s = vec![0.0f32; rows * splits];
        // row 0: two active finite partials + empty (-inf, 0) slots
        in_m[0] = 2.0;
        in_s[0] = 1.5;
        in_m[3] = 3.0;
        in_s[3] = 2.0;
        // row 1: one active (+inf, 1.0) partial + empty (-inf, 0) slots -> (+inf, NaN)
        in_m[splits + 2] = f32::INFINITY;
        in_s[splits + 2] = 1.0;
        // row 2: one active (NaN, 1.0) partial + empty (-inf, 0) slots -> (NaN, NaN)
        in_m[2 * splits + 1] = f32::NAN;
        in_s[2 * splits + 1] = 1.0;
        // row 3: three active (-inf, 2.0) partials + empty (-inf, 0) slots -> (-inf, 6.0)
        for k in [0, 4, 7] {
            in_m[3 * splits + k] = f32::NEG_INFINITY;
            in_s[3 * splits + k] = 2.0;
        }
        // row 4: single active (-0.0, 3.0) + empty (-inf, 0) slots -> (-0.0, 3.0)
        in_m[4 * splits + 5] = -0.0;
        in_s[4 * splits + 5] = 3.0;
        // row 5: dirty non-empty (+inf, 0.0) partial + empty (-inf, 0) slots -> (+inf, NaN)
        in_m[5 * splits + 3] = f32::INFINITY;
        in_s[5 * splits + 3] = 0.0;
        // row 6: dirty non-empty (NaN, 0.0) partial + empty (-inf, 0) slots -> (NaN, NaN)
        in_m[6 * splits + 2] = f32::NAN;
        in_s[6 * splits + 2] = 0.0;

        let im_h = client.create_from_slice(f32::as_bytes(&in_m));
        let is_h = client.create_from_slice(f32::as_bytes(&in_s));
        let prob = ComposeRoutineProblem::dense_composed(
            &[rows, splits],
            1,
            ComposeSpec {
                barriers: vec![BarrierSpec::new(
                    vec![ReduceItemSpec::online_softmax_combine()],
                    0,
                )],
                total_outer_live_words: 0,
                has_final_element_stage: false,
            },
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 8, 0),
        );
        for cand in &cands {
            if cand.try_prepare_problem(&prob).is_err() {
                continue;
            }
            let om_h = client.empty(rows * 4);
            let os_h = client.empty(rows * 4);
            cand.launch::<OnlineSoftmaxCombineProgram>(&client, &prob, |prep| {
                OnlineSoftmaxCombineArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(im_h.clone(), rows * splits) },
                    unsafe { BufferArg::from_raw_parts(is_h.clone(), rows * splits) },
                    unsafe { BufferArg::from_raw_parts(om_h.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(os_h.clone(), rows) },
                    prob.lines_per_row(prep.lane_count()),
                )
            })
            .unwrap();
            let om = f32::from_bytes(&client.read_one_unchecked(om_h)).to_vec();
            let os = f32::from_bytes(&client.read_one_unchecked(os_h)).to_vec();
            let tag = format!("splits={splits} {}", cand.name());
            let want_s0 = 1.5f32 * (-1.0f32).exp() + 2.0f32;
            assert_eq!(om[0].to_bits(), 3.0f32.to_bits(), "comb finite m {tag}");
            assert!((os[0] - want_s0).abs() < 1e-5, "comb finite s {tag}");
            assert_eq!(
                om[1].to_bits(),
                f32::INFINITY.to_bits(),
                "comb pinf m {tag}"
            );
            assert!(os[1].is_nan(), "comb pinf s {tag}");
            assert!(om[2].is_nan() && os[2].is_nan(), "comb nan {tag}");
            assert_eq!(
                om[3].to_bits(),
                f32::NEG_INFINITY.to_bits(),
                "comb ninf m {tag}"
            );
            assert_eq!(os[3].to_bits(), 6.0f32.to_bits(), "comb ninf s {tag}");
            assert_eq!(om[4].to_bits(), (-0.0f32).to_bits(), "comb neg0 m {tag}");
            assert_eq!(os[4].to_bits(), 3.0f32.to_bits(), "comb neg0 s {tag}");
            assert_eq!(
                om[5].to_bits(),
                f32::INFINITY.to_bits(),
                "comb dirty pinf0 m {tag}"
            );
            assert!(os[5].is_nan(), "comb dirty pinf0 s {tag}");
            assert!(om[6].is_nan() && os[6].is_nan(), "comb dirty nan0 {tag}");
            executed_combine.insert(topology_family_key(cand.name()));
        }
    }
    assert_full_topology_coverage(&executed_combine, "composed OnlineSoftmaxCombine corpus");

    // 4. Portable GroupReduce::Halving (no plane ops) for FMax, OnlineSoftmaxReduce, and
    //    OnlineSoftmaxCombine across HeldRow and Streaming.
    {
        let no_plane_hw = devices::lacking_every_feature(Hardware::from_client(&client));
        let halving_cands: Vec<ComposeCandidate> = ComposeCandidate::list(&no_plane_hw)
            .into_iter()
            .filter(|c| {
                c.name() == "cube-groups-held units=16"
                    || c.name() == "cube-groups-streaming units=16"
            })
            .collect();
        assert_eq!(halving_cands.len(), 2);

        let (rows, cols) = (4usize, 32usize);
        let mut x = vec![1.0f32; rows * cols];
        // row 0: all NaN; row 1: causal -inf; row 2: +inf; row 3: all -inf
        for c in 0..cols {
            x[c] = f32::NAN;
            x[cols + c] = if c == 0 { 2.0 } else { f32::NEG_INFINITY };
            x[2 * cols + c] = if c == 0 { f32::INFINITY } else { 1.0 };
            x[3 * cols + c] = f32::NEG_INFINITY;
        }
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let fmax_prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            ComposeSpec {
                barriers: vec![BarrierSpec::new(
                    vec![ReduceItemSpec::scalar(ReduceOperation::FMax)],
                    0,
                )],
                total_outer_live_words: 0,
                has_final_element_stage: false,
            },
            F32,
            F32,
            RetentionSummary::simple(F32, 0, 4, 0),
        );
        let os_prob = ComposeRoutineProblem::dense_composed(
            &[rows, cols],
            1,
            ComposeSpec {
                barriers: vec![BarrierSpec::new(
                    vec![ReduceItemSpec::online_softmax_reduce()],
                    2,
                )],
                total_outer_live_words: 2,
                has_final_element_stage: true,
            },
            F32,
            F32,
            RetentionSummary::simple(F32, 4, 4, 4),
        );
        for cand in &halving_cands {
            let out_h = client.empty(rows * 4);
            cand.launch::<ScalarOuterOnlyF32Program>(&client, &fmax_prob, |prep| {
                ScalarOuterOnlyF32ArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(out_h.clone(), rows) },
                    fmax_prob.lines_per_row(prep.lane_count()),
                )
            })
            .unwrap();
            let fmax_got = f32::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert!(fmax_got[0].is_nan(), "halving fmax all_nan {}", cand.name());
            assert_eq!(fmax_got[1].to_bits(), 2.0f32.to_bits());
            assert_eq!(fmax_got[2].to_bits(), f32::INFINITY.to_bits());
            assert_eq!(fmax_got[3].to_bits(), f32::NEG_INFINITY.to_bits());

            let om_h = client.empty(rows * 4);
            let os_h = client.empty(rows * 4);
            let op_h = client.empty(rows * cols * 4);
            cand.launch::<OnlineSoftmaxProgram>(&client, &os_prob, |prep| {
                OnlineSoftmaxArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(x_h.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(om_h.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(os_h.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(op_h.clone(), rows * cols) },
                    os_prob.lines_per_row(prep.lane_count()),
                )
            })
            .unwrap();
            let om = f32::from_bytes(&client.read_one_unchecked(om_h)).to_vec();
            let os = f32::from_bytes(&client.read_one_unchecked(os_h)).to_vec();
            assert!(
                om[0].is_nan() && os[0].is_nan(),
                "halving nan {}",
                cand.name()
            );
            assert_eq!(om[1].to_bits(), 2.0f32.to_bits());
            assert_eq!(os[1].to_bits(), 1.0f32.to_bits());
            assert_eq!(om[2].to_bits(), f32::INFINITY.to_bits());
            assert!(os[2].is_nan(), "halving pinf sum {}", cand.name());
            assert_eq!(om[3].to_bits(), f32::NEG_INFINITY.to_bits());
            assert_eq!(os[3].to_bits(), (cols as f32).to_bits());

            // Also run OnlineSoftmaxCombine under Halving (with empty (-inf, 0) & dirty (+inf, 0))
            let mut cm = vec![f32::NEG_INFINITY; rows * cols];
            let mut cs = vec![0.0f32; rows * cols];
            cm[0] = 2.0;
            cs[0] = 1.5;
            cm[5] = 3.0;
            cs[5] = 2.0;
            cm[cols + 3] = f32::INFINITY;
            cs[cols + 3] = 0.0;
            cm[2 * cols + 2] = f32::NAN;
            cs[2 * cols + 2] = 0.0;
            cm[3 * cols + 1] = f32::NEG_INFINITY;
            cs[3 * cols + 1] = 4.0;
            let cm_h = client.create_from_slice(f32::as_bytes(&cm));
            let cs_h = client.create_from_slice(f32::as_bytes(&cs));
            let comb_prob = ComposeRoutineProblem::dense_composed(
                &[rows, cols],
                1,
                ComposeSpec {
                    barriers: vec![BarrierSpec::new(
                        vec![ReduceItemSpec::online_softmax_combine()],
                        0,
                    )],
                    total_outer_live_words: 0,
                    has_final_element_stage: false,
                },
                F32,
                F32,
                RetentionSummary::simple(F32, 0, 8, 0),
            );
            let com_h = client.empty(rows * 4);
            let cos_h = client.empty(rows * 4);
            cand.launch::<OnlineSoftmaxCombineProgram>(&client, &comb_prob, |prep| {
                OnlineSoftmaxCombineArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(cm_h.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(cs_h.clone(), rows * cols) },
                    unsafe { BufferArg::from_raw_parts(com_h.clone(), rows) },
                    unsafe { BufferArg::from_raw_parts(cos_h.clone(), rows) },
                    comb_prob.lines_per_row(prep.lane_count()),
                )
            })
            .unwrap();
            let com = f32::from_bytes(&client.read_one_unchecked(com_h)).to_vec();
            let cos = f32::from_bytes(&client.read_one_unchecked(cos_h)).to_vec();
            let want_cs0 = 1.5f32 * (-1.0f32).exp() + 2.0f32;
            assert_eq!(com[0].to_bits(), 3.0f32.to_bits(), "halving comb m0");
            assert!((cos[0] - want_cs0).abs() < 1e-5, "halving comb s0");
            assert_eq!(com[1].to_bits(), f32::INFINITY.to_bits(), "halving comb m1");
            assert!(cos[1].is_nan(), "halving comb s1");
            assert!(com[2].is_nan() && cos[2].is_nan(), "halving comb nan");
            assert_eq!(
                com[3].to_bits(),
                f32::NEG_INFINITY.to_bits(),
                "halving comb m3"
            );
            assert_eq!(cos[3].to_bits(), 4.0f32.to_bits(), "halving comb s3");
        }
    }

    // 5. Negative preparation checks for OnlineSoftmax* and FMax with invalid accumulator/arities
    {
        use cubecl::ir::IntKind;
        use cubek_reduce::compose::ReduceItemKind;
        let i32_ty = ElemType::Int(IntKind::I32);
        let bad_specs = [
            (
                "fmax_int",
                ComposeSpec {
                    barriers: vec![BarrierSpec::new(
                        vec![ReduceItemSpec::scalar(ReduceOperation::FMax)],
                        0,
                    )],
                    total_outer_live_words: 0,
                    has_final_element_stage: false,
                },
                i32_ty,
            ),
            (
                "online_reduce_int",
                ComposeSpec {
                    barriers: vec![BarrierSpec::new(
                        vec![ReduceItemSpec::online_softmax_reduce()],
                        0,
                    )],
                    total_outer_live_words: 0,
                    has_final_element_stage: false,
                },
                i32_ty,
            ),
            (
                "online_combine_int",
                ComposeSpec {
                    barriers: vec![BarrierSpec::new(
                        vec![ReduceItemSpec::online_softmax_combine()],
                        0,
                    )],
                    total_outer_live_words: 0,
                    has_final_element_stage: false,
                },
                i32_ty,
            ),
            (
                "online_reduce_bad_arity",
                ComposeSpec {
                    barriers: vec![BarrierSpec::new(
                        vec![ReduceItemSpec {
                            kind: ReduceItemKind::OnlineSoftmaxReduce,
                            input_arity: 2,
                            accumulator_state_arity: 2,
                            result_arity: 2,
                        }],
                        0,
                    )],
                    total_outer_live_words: 0,
                    has_final_element_stage: false,
                },
                F32,
            ),
            (
                "online_combine_bad_arity",
                ComposeSpec {
                    barriers: vec![BarrierSpec::new(
                        vec![ReduceItemSpec {
                            kind: ReduceItemKind::OnlineSoftmaxCombine,
                            input_arity: 1,
                            accumulator_state_arity: 2,
                            result_arity: 2,
                        }],
                        0,
                    )],
                    total_outer_live_words: 0,
                    has_final_element_stage: false,
                },
                F32,
            ),
        ];
        for (label, spec, acc) in bad_specs {
            let prob = ComposeRoutineProblem::dense_composed(
                &[4, 32],
                1,
                spec,
                acc,
                acc,
                RetentionSummary::simple(acc, 0, 4, 0),
            );
            for cand in &cands {
                assert!(
                    cand.try_prepare_problem(&prob).is_err(),
                    "expected decline for {label} on {}",
                    cand.name()
                );
            }
        }
    }
}
