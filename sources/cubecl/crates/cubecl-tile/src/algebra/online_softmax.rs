//! Coupled online softmax `(max, sum)` algebraic reduction carrier.

use cubecl::ir::dialect::math::ExpOp;
use cubecl::prelude::*;

use super::carrier::{Carrier, max_keeping_nan};
use super::monoid::Monoid;
use super::unit_share::UnitShare;

/// Coupled online softmax `(max, sum)` reduction state carried pointwise over `N` vector lanes.
///
/// Implements the topology-invariant Inductor/Triton `online_softmax_reduce` contract:
/// - [`identity`](Self::identity) is `(-inf, 0.0)`, the exact two-sided empty-partial identity.
/// - [`single`](Self::single) and [`from_partial`](Self::from_partial) establish the invariant
///   that any active `+inf` or `NaN` maximum immediately carries `sum = NaN`, while `-inf` keeps
///   its active count/sum (`1.0` per active element, `0.0` for empty padding).
/// - [`accumulate_vector`](Self::accumulate_vector) and
///   [`accumulate_partial_vector`](Self::accumulate_partial_vector) fold an `N`-element vector
///   into a 2-scalar accumulator using one vector-max rescaling (`N + 1` exponentials instead of
///   `2 * N`).
/// - [`combine`](Self::combine), [`reduce_lanes`](Self::reduce_lanes), and
///   [`across`](Self::across) agree bit-for-bit on the raw `(max, sum)` truth table across every
///   topology and split stage, with two-phase `reduce_lanes` and `across` evaluating only one
///   exponential per lane or cooperating unit.
///
/// # Invariants
///
/// - `E` must be a floating-point element type (enforced at kernel expansion).
/// - Every non-empty partial with `max == +inf` or `is_nan(max)` carries `is_nan(sum)`.
/// - Empty partials `(-inf, 0.0)` act as exact two-sided algebraic identities under [`combine`],
///   [`reduce_lanes`], [`across`], and vector-max accumulation.
#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct OnlineSoftmaxPair<E: Numeric, N: Size> {
    pub max: Vector<E, N>,
    pub sum: Vector<E, N>,
}

/// Refuses non-floating-point element types at kernel expansion.
#[cube]
fn float_only<E: Numeric>() {
    let elem = elem_type_of::<E>();
    comptime!(assert!(
        elem.is_float(),
        "OnlineSoftmaxPair requires a floating-point element type, got {elem:?}"
    ));
}

/// Natural exponential over any float scalar or vector carrier (`ExpOp`).
#[cube]
fn float_exp<T: CubePrimitive>(x: T) -> T {
    let elem = elem_type_of::<T>();
    comptime!(assert!(
        elem.is_float(),
        "OnlineSoftmaxPair::float_exp requires a floating-point element type, got {elem:?}"
    ));
    intrinsic!(|scope| {
        let x = x.read_value(scope);
        let op = ExpOp::new(scope.ctx_mut(), x);
        scope.register_with_result(&op).into()
    })
}

#[cube]
impl<E: Numeric, N: Size> OnlineSoftmaxPair<E, N> {
    /// Unchecked internal constructor from already-normalized `(max, sum)` vectors (e.g., when
    /// round-tripping values through shared memory). External inputs MUST enter through
    /// [`single`](Self::single) or [`from_partial`](Self::from_partial).
    pub fn new(max: Vector<E, N>, sum: Vector<E, N>) -> Self {
        float_only::<E>();
        OnlineSoftmaxPair::<E, N> { max, sum }
    }

    /// Empty partial `(-inf, 0.0)`, the two-sided identity of [`combine`](Self::combine).
    pub fn identity() -> Self {
        float_only::<E>();
        OnlineSoftmaxPair::<E, N> {
            max: Vector::<E, N>::new(E::cast_from(f32::NEG_INFINITY)),
            sum: Vector::<E, N>::new(E::from_int(0)),
        }
    }

    /// Lifts one value per lane into a normalized 1-element partial:
    /// - finite `x` -> `(x, 1.0)`
    /// - `-inf` -> `(-inf, 1.0)`
    /// - `+inf` -> `(+inf, NaN)`
    /// - `NaN` -> `(NaN, NaN)`
    #[allow(clippy::eq_op)]
    pub fn single(x: Vector<E, N>) -> Self {
        float_only::<E>();
        let neg_inf = Vector::<E, N>::new(E::cast_from(f32::NEG_INFINITY));
        let one = Vector::<E, N>::new(E::from_int(1));
        let sum = select_many(x.equal(&neg_inf), one, one + (x - x));
        OnlineSoftmaxPair::<E, N> { max: x, sum }
    }

    /// Normalizes an external `(max, sum)` partial (e.g., from split Stage-0 or Stage-1 inputs):
    /// preserves empty `(-inf, 0.0)`, active `(-inf, count)`, and finite `(m, s)`, while
    /// establishing `sum = NaN` whenever `max` is `+inf` or `NaN`.
    #[allow(clippy::eq_op)]
    pub fn from_partial(max: Vector<E, N>, sum: Vector<E, N>) -> Self {
        float_only::<E>();
        let neg_inf = Vector::<E, N>::new(E::cast_from(f32::NEG_INFINITY));
        let norm_sum = select_many(max.equal(&neg_inf), sum, sum + (max - max));
        OnlineSoftmaxPair::<E, N> { max, sum: norm_sum }
    }

    /// Pairwise online softmax combine with exact two-sided `(-inf, 0.0)` empty-partial identity,
    /// NaN-propagating maximum, and `out_max == -inf` rescaling guard.
    pub fn combine(lhs: Self, rhs: Self) -> Self {
        float_only::<E>();
        let neg_inf = Vector::<E, N>::new(E::cast_from(f32::NEG_INFINITY));
        let zero = Vector::<E, N>::new(E::from_int(0));
        let lhs_empty = lhs.max.equal(&neg_inf).vec_and(lhs.sum.equal(&zero));
        let rhs_empty = rhs.max.equal(&neg_inf).vec_and(rhs.sum.equal(&zero));

        let out_max = max_keeping_nan::<Vector<E, N>>(lhs.max, rhs.max);
        let all_neg_inf = out_max.equal(&neg_inf);
        let lhs_delta = select_many(all_neg_inf, zero, lhs.max - out_max);
        let rhs_delta = select_many(all_neg_inf, zero, rhs.max - out_max);
        let combined_sum = lhs.sum * float_exp::<Vector<E, N>>(lhs_delta)
            + rhs.sum * float_exp::<Vector<E, N>>(rhs_delta);

        let max = select_many(
            lhs_empty,
            select_many(rhs_empty, neg_inf, rhs.max),
            select_many(rhs_empty, lhs.max, out_max),
        );
        let sum = select_many(
            lhs_empty,
            select_many(rhs_empty, zero, rhs.sum),
            select_many(rhs_empty, lhs.sum, combined_sum),
        );
        OnlineSoftmaxPair::<E, N> { max, sum }
    }

    /// Incremental pointwise single-value update (`combine(self, single(x))`).
    pub fn accumulate_value(self, x: Vector<E, N>) -> Self {
        OnlineSoftmaxPair::<E, N>::combine(self, OnlineSoftmaxPair::<E, N>::single(x))
    }

    /// Two-phase single-exponential fold of `N` vector lanes into a scalar
    /// `OnlineSoftmaxPair<E, Const<1>>`.
    pub fn reduce_lanes(self) -> OnlineSoftmaxPair<E, Const<1>> {
        float_only::<E>();
        let n = N::value();
        if comptime!(n == 1) {
            OnlineSoftmaxPair::<E, Const<1>>::from_scalars(
                self.max.extract(0usize),
                self.sum.extract(0usize),
            )
        } else {
            let neg_inf_s = E::cast_from(f32::NEG_INFINITY);
            let zero_v = Vector::<E, N>::new(E::from_int(0));
            let m_all = Monoid::reduce::<E, N>(self.max, n, Monoid::Max);
            let m_all_v = Vector::<E, N>::new(m_all);
            let all_neg_inf = Vector::<bool, N>::new(m_all == neg_inf_s);
            let delta = select_many(all_neg_inf, zero_v, self.max - m_all_v);
            let scaled = self.sum * float_exp::<Vector<E, N>>(delta);
            let s_all = Monoid::reduce::<E, N>(scaled, n, Monoid::Sum);
            OnlineSoftmaxPair::<E, Const<1>>::from_scalars(m_all, s_all)
        }
    }

    /// Two-phase single-exponential cooperative merge across `share`, broadcasting the leader's
    /// `(max, sum)` so every unit in the plane or group observes identical bits.
    pub fn across(value: Self, #[comptime] share: UnitShare) -> Self {
        float_only::<E>();
        let hardware = comptime::hardware_properties().comptime();
        let share = comptime!(if hardware.plane_size_max <= 1 {
            UnitShare::Whole
        } else {
            share
        });
        match share {
            UnitShare::Repeated | UnitShare::Whole => value,
            UnitShare::Plane => {
                let neg_inf = Vector::<E, N>::new(E::cast_from(f32::NEG_INFINITY));
                let zero = Vector::<E, N>::new(E::from_int(0));
                let m_all = Vector::<E, N>::across(value.max, UnitShare::Plane, Monoid::Max);
                let delta = select_many(m_all.equal(&neg_inf), zero, value.max - m_all);
                let scaled = value.sum * float_exp::<Vector<E, N>>(delta);
                let s_all = Vector::<E, N>::across(scaled, UnitShare::Plane, Monoid::Sum);
                OnlineSoftmaxPair::<E, N> {
                    max: plane_broadcast(m_all, 0u32),
                    sum: plane_broadcast(s_all, 0u32),
                }
            }
            UnitShare::Group { unit_bits } => {
                let neg_inf = Vector::<E, N>::new(E::cast_from(f32::NEG_INFINITY));
                let zero = Vector::<E, N>::new(E::from_int(0));
                let group = comptime!(UnitShare::Group { unit_bits });
                let m_all = Vector::<E, N>::across(value.max, group, Monoid::Max);
                let delta = select_many(m_all.equal(&neg_inf), zero, value.max - m_all);
                let scaled = value.sum * float_exp::<Vector<E, N>>(delta);
                let s_all = Vector::<E, N>::across(scaled, group, Monoid::Sum);
                let leader = UNIT_POS_PLANE & comptime!(!(unit_bits as u32));
                OnlineSoftmaxPair::<E, N> {
                    max: plane_shuffle(m_all, leader),
                    sum: plane_shuffle(s_all, leader),
                }
            }
        }
    }
}

#[cube]
impl<E: Numeric> OnlineSoftmaxPair<E, Const<1>> {
    /// Wraps a scalar `(max, sum)` pair as a 1-lane [`OnlineSoftmaxPair`].
    pub fn from_scalars(max: E, sum: E) -> Self {
        OnlineSoftmaxPair::<E, Const<1>>::new(Vector::new(max), Vector::new(sum))
    }

    /// Scalar maximum component.
    pub fn scalar_max(self) -> E {
        self.max.extract(0usize)
    }

    /// Scalar normalization sum component.
    pub fn scalar_sum(self) -> E {
        self.sum.extract(0usize)
    }

    /// Vector-max amortized accumulation of an `N`-element value vector `x` into a scalar
    /// `(max, sum)` accumulator (`N + 1` exponentials per vector instead of `2 * N`, keeping only
    /// 2 scalar registers live per chain).
    pub fn accumulate_vector<N: Size>(self, x: Vector<E, N>) -> Self {
        float_only::<E>();
        let neg_inf_s = E::cast_from(f32::NEG_INFINITY);
        let zero_s = E::from_int(0);
        let acc_max = self.scalar_max();
        let acc_sum = self.scalar_sum();
        let line_max = Monoid::reduce::<E, N>(x, N::value(), Monoid::Max);
        let new_max = max_keeping_nan::<E>(acc_max, line_max);
        let all_neg_inf = new_max == neg_inf_s;
        let acc_delta = select(all_neg_inf, zero_s, acc_max - new_max);
        let acc_scale = float_exp::<E>(acc_delta);
        let new_max_v = Vector::<E, N>::new(new_max);
        let zero_v = Vector::<E, N>::new(zero_s);
        let all_neg_inf_v = Vector::<bool, N>::new(all_neg_inf);
        let x_delta = select_many(all_neg_inf_v, zero_v, x - new_max_v);
        let line_sum =
            Monoid::reduce::<E, N>(float_exp::<Vector<E, N>>(x_delta), N::value(), Monoid::Sum);
        OnlineSoftmaxPair::<E, Const<1>>::from_scalars(new_max, acc_sum * acc_scale + line_sum)
    }

    /// Vector-max amortized accumulation of an `N`-element `(max, sum)` partial vector into a
    /// scalar `(max, sum)` accumulator (`N + 1` exponentials per vector).
    pub fn accumulate_partial_vector<N: Size>(
        self,
        m_vec: Vector<E, N>,
        s_vec: Vector<E, N>,
    ) -> Self {
        float_only::<E>();
        let partial = OnlineSoftmaxPair::<E, N>::from_partial(m_vec, s_vec);
        let neg_inf_s = E::cast_from(f32::NEG_INFINITY);
        let zero_s = E::from_int(0);
        let acc_max = self.scalar_max();
        let acc_sum = self.scalar_sum();
        let line_max = Monoid::reduce::<E, N>(partial.max, N::value(), Monoid::Max);
        let new_max = max_keeping_nan::<E>(acc_max, line_max);
        let all_neg_inf = new_max == neg_inf_s;
        let acc_delta = select(all_neg_inf, zero_s, acc_max - new_max);
        let acc_scale = float_exp::<E>(acc_delta);
        let new_max_v = Vector::<E, N>::new(new_max);
        let zero_v = Vector::<E, N>::new(zero_s);
        let all_neg_inf_v = Vector::<bool, N>::new(all_neg_inf);
        let m_delta = select_many(all_neg_inf_v, zero_v, partial.max - new_max_v);
        let scaled = partial.sum * float_exp::<Vector<E, N>>(m_delta);
        let line_sum = Monoid::reduce::<E, N>(scaled, N::value(), Monoid::Sum);
        OnlineSoftmaxPair::<E, Const<1>>::from_scalars(new_max, acc_sum * acc_scale + line_sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_dev;
    use cubecl::ir::{ElemType, FloatKind};

    #[cube(launch_unchecked)]
    fn online_softmax_truth_kernel<E: Numeric, N: Size>(
        input: &[E],
        out_vec_max: &mut [E],
        out_vec_sum: &mut [E],
        out_pair_max: &mut [E],
        out_pair_sum: &mut [E],
        out_part_max: &mut [E],
        out_part_sum: &mut [E],
        len: usize,
        #[define(E)] _e: ElemType,
    ) {
        let lane = UNIT_POS_X as usize;
        let stride = CUBE_DIM_X as usize;
        let n = N::value();

        // Path 1: vector-max accumulation + two-phase plane merge
        let mut acc_vec = OnlineSoftmaxPair::<E, Const<1>>::identity();
        // Path 2: vector-wide single + combine + two-phase reduce_lanes + two-phase plane merge
        let mut acc_pair = OnlineSoftmaxPair::<E, N>::identity();
        // Path 3: 2-operand partial vector-max accumulation (1.0 for active, 0.0 for empty)
        let mut acc_part = OnlineSoftmaxPair::<E, Const<1>>::identity();

        let vec_count = len / n;
        let mut v_idx = lane;
        while v_idx < vec_count {
            let x = input.as_vectorized().with_vector_size::<N>()[v_idx];
            acc_vec = acc_vec.accumulate_vector::<N>(x);
            acc_pair =
                OnlineSoftmaxPair::<E, N>::combine(acc_pair, OnlineSoftmaxPair::<E, N>::single(x));
            let ones = Vector::<E, N>::new(E::from_int(1));
            acc_part = acc_part.accumulate_partial_vector::<N>(x, ones);
            v_idx += stride;
        }
        // Ragged scalar tail on lane 0..tail (must converge before plane `across`!)
        let tail_start = vec_count * n;
        let tail_idx = tail_start + lane;
        let mut folded_pair = acc_pair.reduce_lanes();
        if tail_idx < len {
            let x = Vector::<E, Const<1>>::new(input[tail_idx]);
            acc_vec = acc_vec.accumulate_vector::<Const<1>>(x);
            let mut single_lane = OnlineSoftmaxPair::<E, Const<1>>::single(x);
            // Exercise combining with an empty partial directly
            single_lane = OnlineSoftmaxPair::<E, Const<1>>::combine(
                single_lane,
                OnlineSoftmaxPair::<E, Const<1>>::identity(),
            );
            folded_pair = OnlineSoftmaxPair::<E, Const<1>>::combine(folded_pair, single_lane);
            acc_part = acc_part.accumulate_partial_vector::<Const<1>>(
                x,
                Vector::<E, Const<1>>::new(E::from_int(1)),
            );
        }
        let m_vec = OnlineSoftmaxPair::<E, Const<1>>::across(acc_vec, UnitShare::Plane);
        let m_pair = OnlineSoftmaxPair::<E, Const<1>>::across(folded_pair, UnitShare::Plane);
        let m_part = OnlineSoftmaxPair::<E, Const<1>>::across(acc_part, UnitShare::Plane);
        out_vec_max[lane] = m_vec.scalar_max();
        out_vec_sum[lane] = m_vec.scalar_sum();
        out_pair_max[lane] = m_pair.scalar_max();
        out_pair_sum[lane] = m_pair.scalar_sum();
        out_part_max[lane] = m_part.scalar_max();
        out_part_sum[lane] = m_part.scalar_sum();
    }

    fn check_val_f32(got: f32, want: Option<f32>, exact_bits: bool, ctx: &str) {
        match want {
            None => assert!(got.is_nan(), "{ctx}: expected NaN, got {got:?}"),
            Some(w) if exact_bits => assert_eq!(
                got.to_bits(),
                w.to_bits(),
                "{ctx}: got {got:?} (0x{:08x}), want {w:?} (0x{:08x})",
                got.to_bits(),
                w.to_bits()
            ),
            Some(w) => assert!(
                (got - w).abs() <= 1e-4 * w.abs().max(1.0),
                "{ctx}: got {got:?}, want {w:?}"
            ),
        }
    }

    #[test]
    fn online_softmax_pair_truth_table_agrees_across_all_paths() {
        let client = cubecl_dev::test_device().client();
        let plane = client.properties().hardware.plane_size_max as usize;
        if plane < 4 {
            return;
        }
        type TruthCase<T> = (&'static str, Vec<T>, Option<T>, Option<T>, bool);
        for (len, vec_width) in [(1usize, 1usize), (13, 4), (128, 4), (137, 4)] {
            let mut cases: Vec<TruthCase<f32>> = vec![
                (
                    "finite",
                    vec![1.5f32; len],
                    Some(1.5),
                    Some(len as f32),
                    false,
                ),
                ("all_nan", vec![f32::NAN; len], None, None, true),
                (
                    "one_nan",
                    (0..len)
                        .map(|i| if i == 0 { f32::NAN } else { 1.0 })
                        .collect(),
                    None,
                    None,
                    true,
                ),
                (
                    "all_ninf",
                    vec![f32::NEG_INFINITY; len],
                    Some(f32::NEG_INFINITY),
                    Some(len as f32),
                    true,
                ),
                (
                    "causal_ninf",
                    (0..len)
                        .map(|i| if i == 0 { 2.0 } else { f32::NEG_INFINITY })
                        .collect(),
                    Some(2.0),
                    Some(1.0),
                    true,
                ),
                (
                    "one_pinf",
                    (0..len)
                        .map(|i| if i == 0 { f32::INFINITY } else { 1.0 })
                        .collect(),
                    Some(f32::INFINITY),
                    None,
                    true,
                ),
                (
                    "pinf_and_ninf",
                    (0..len)
                        .map(|i| {
                            if i == 0 {
                                f32::INFINITY
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                        .collect(),
                    Some(f32::INFINITY),
                    None,
                    true,
                ),
                (
                    "all_neg_zero",
                    vec![-0.0f32; len],
                    Some(-0.0),
                    Some(len as f32),
                    true,
                ),
                (
                    "neg_pos_zero",
                    (0..len)
                        .map(|i| if i + 1 == len { 0.0f32 } else { -0.0f32 })
                        .collect(),
                    Some(0.0),
                    Some(len as f32),
                    true,
                ),
            ];
            for (name, data, want_max, want_sum, exact_bits) in cases.drain(..) {
                let in_h = client.create_from_slice(f32::as_bytes(&data));
                let out_vm = client.empty(plane * 4);
                let out_vs = client.empty(plane * 4);
                let out_pm = client.empty(plane * 4);
                let out_ps = client.empty(plane * 4);
                let out_rm = client.empty(plane * 4);
                let out_rs = client.empty(plane * 4);
                unsafe {
                    online_softmax_truth_kernel::launch_unchecked(
                        &client,
                        CubeCount::new_1d(1),
                        CubeDim::new_1d(plane as u32),
                        vec_width,
                        BufferArg::from_raw_parts(in_h, len),
                        BufferArg::from_raw_parts(out_vm.clone(), plane),
                        BufferArg::from_raw_parts(out_vs.clone(), plane),
                        BufferArg::from_raw_parts(out_pm.clone(), plane),
                        BufferArg::from_raw_parts(out_ps.clone(), plane),
                        BufferArg::from_raw_parts(out_rm.clone(), plane),
                        BufferArg::from_raw_parts(out_rs.clone(), plane),
                        len,
                        ElemType::Float(FloatKind::F32),
                    );
                }
                let vm = f32::from_bytes(&client.read_one_unchecked(out_vm)).to_vec();
                let vs = f32::from_bytes(&client.read_one_unchecked(out_vs)).to_vec();
                let pm = f32::from_bytes(&client.read_one_unchecked(out_pm)).to_vec();
                let ps = f32::from_bytes(&client.read_one_unchecked(out_ps)).to_vec();
                let rm = f32::from_bytes(&client.read_one_unchecked(out_rm)).to_vec();
                let rs = f32::from_bytes(&client.read_one_unchecked(out_rs)).to_vec();
                for lane in 0..plane {
                    let ctx = format!("f32 len={len} vw={vec_width} {name} lane={lane}");
                    check_val_f32(vm[lane], want_max, exact_bits, &format!("{ctx} vec_max"));
                    check_val_f32(vs[lane], want_sum, exact_bits, &format!("{ctx} vec_sum"));
                    check_val_f32(pm[lane], want_max, exact_bits, &format!("{ctx} pair_max"));
                    check_val_f32(ps[lane], want_sum, exact_bits, &format!("{ctx} pair_sum"));
                    check_val_f32(rm[lane], want_max, exact_bits, &format!("{ctx} part_max"));
                    check_val_f32(rs[lane], want_sum, exact_bits, &format!("{ctx} part_sum"));
                    // Every lane in the plane must observe identical bits.
                    assert_eq!(vm[lane].to_bits(), vm[0].to_bits(), "{ctx} vm bcast");
                    assert_eq!(vs[lane].to_bits(), vs[0].to_bits(), "{ctx} vs bcast");
                    assert_eq!(pm[lane].to_bits(), pm[0].to_bits(), "{ctx} pm bcast");
                    assert_eq!(ps[lane].to_bits(), ps[0].to_bits(), "{ctx} ps bcast");
                    assert_eq!(rm[lane].to_bits(), rm[0].to_bits(), "{ctx} rm bcast");
                    assert_eq!(rs[lane].to_bits(), rs[0].to_bits(), "{ctx} rs bcast");
                }
            }
        }

        // Also verify f64 over the full truth table (vw=2, ragged len=13 and aligned len=64).
        for (len, vec_width) in [(1usize, 1usize), (13, 2), (64, 2)] {
            let cases_f64: [TruthCase<f64>; 7] = [
                (
                    "finite",
                    vec![1.5f64; len],
                    Some(1.5),
                    Some(len as f64),
                    false,
                ),
                ("all_nan", vec![f64::NAN; len], None, None, true),
                (
                    "all_ninf",
                    vec![f64::NEG_INFINITY; len],
                    Some(f64::NEG_INFINITY),
                    Some(len as f64),
                    true,
                ),
                (
                    "causal_ninf",
                    (0..len)
                        .map(|i| if i == 0 { 2.0 } else { f64::NEG_INFINITY })
                        .collect(),
                    Some(2.0),
                    Some(1.0),
                    true,
                ),
                (
                    "one_pinf",
                    (0..len)
                        .map(|i| if i == 0 { f64::INFINITY } else { 1.0 })
                        .collect(),
                    Some(f64::INFINITY),
                    None,
                    true,
                ),
                (
                    "all_neg_zero",
                    vec![-0.0f64; len],
                    Some(-0.0),
                    Some(len as f64),
                    true,
                ),
                (
                    "neg_pos_zero",
                    (0..len)
                        .map(|i| if i + 1 == len { 0.0f64 } else { -0.0f64 })
                        .collect(),
                    Some(0.0),
                    Some(len as f64),
                    true,
                ),
            ];
            for (name, data, want_max, want_sum, exact_bits) in cases_f64 {
                let in_h = client.create_from_slice(f64::as_bytes(&data));
                let out_vm = client.empty(plane * 8);
                let out_vs = client.empty(plane * 8);
                let out_pm = client.empty(plane * 8);
                let out_ps = client.empty(plane * 8);
                let out_rm = client.empty(plane * 8);
                let out_rs = client.empty(plane * 8);
                unsafe {
                    online_softmax_truth_kernel::launch_unchecked(
                        &client,
                        CubeCount::new_1d(1),
                        CubeDim::new_1d(plane as u32),
                        vec_width,
                        BufferArg::from_raw_parts(in_h, len),
                        BufferArg::from_raw_parts(out_vm.clone(), plane),
                        BufferArg::from_raw_parts(out_vs.clone(), plane),
                        BufferArg::from_raw_parts(out_pm.clone(), plane),
                        BufferArg::from_raw_parts(out_ps.clone(), plane),
                        BufferArg::from_raw_parts(out_rm.clone(), plane),
                        BufferArg::from_raw_parts(out_rs.clone(), plane),
                        len,
                        ElemType::Float(FloatKind::F64),
                    );
                }
                let vm = f64::from_bytes(&client.read_one_unchecked(out_vm)).to_vec();
                let vs = f64::from_bytes(&client.read_one_unchecked(out_vs)).to_vec();
                let pm = f64::from_bytes(&client.read_one_unchecked(out_pm)).to_vec();
                let ps = f64::from_bytes(&client.read_one_unchecked(out_ps)).to_vec();
                let rm = f64::from_bytes(&client.read_one_unchecked(out_rm)).to_vec();
                let rs = f64::from_bytes(&client.read_one_unchecked(out_rs)).to_vec();
                for lane in 0..plane {
                    let ctx = format!("f64 len={len} vw={vec_width} {name} lane={lane}");
                    for (got, want, label) in [
                        (vm[lane], want_max, "vm"),
                        (vs[lane], want_sum, "vs"),
                        (pm[lane], want_max, "pm"),
                        (ps[lane], want_sum, "ps"),
                        (rm[lane], want_max, "rm"),
                        (rs[lane], want_sum, "rs"),
                    ] {
                        match want {
                            None => assert!(got.is_nan(), "{ctx} {label}: got {got:?}"),
                            Some(w) if exact_bits => assert_eq!(
                                got.to_bits(),
                                w.to_bits(),
                                "{ctx} {label}: got {got:?}, want {w:?}"
                            ),
                            Some(w) => assert!(
                                (got - w).abs() <= 1e-12 * w.abs().max(1.0),
                                "{ctx} {label}: got {got:?}, want {w:?}"
                            ),
                        }
                    }
                    assert_eq!(vm[lane].to_bits(), vm[0].to_bits(), "{ctx} vm bcast");
                    assert_eq!(vs[lane].to_bits(), vs[0].to_bits(), "{ctx} vs bcast");
                    assert_eq!(rm[lane].to_bits(), rm[0].to_bits(), "{ctx} rm bcast");
                    assert_eq!(rs[lane].to_bits(), rs[0].to_bits(), "{ctx} rs bcast");
                }
            }
        }
    }
}
