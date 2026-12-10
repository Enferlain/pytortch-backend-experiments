//! Coupled Welford `(mean, m2, weight)` online mean/variance carrier.

use cubecl::prelude::*;

use crate::algebra::indexed::nan_lanes;
use crate::space::UnitShare;

/// Coupled Welford `(mean, m2, weight)` statistics carried pointwise over `N` vector lanes.
///
/// Implements incremental single-value updates ([`accumulate_value`](Self::accumulate_value)),
/// guarded Chan parallel combines ([`combine`](Self::combine)) with exact zero-weight partial
/// identity semantics in both operand positions, balanced pairwise lane folding
/// ([`reduce_lanes`](Self::reduce_lanes)), and descending butterfly XOR cross-unit reductions
/// ([`across`](Self::across)) with leader broadcast so every unit in a row observes the exact
/// same `(mean, m2, weight)` bit pattern.
///
/// # Invariants
///
/// - `E` must be a floating-point element type (enforced at kernel expansion).
/// - Constructors [`single`](Self::single) and [`from_partial`](Self::from_partial) establish
///   `is_nan(mean) && is_nan(m2)` for any `NaN` input/partial, and all operations
///   ([`accumulate_value`](Self::accumulate_value), [`combine`](Self::combine),
///   [`reduce_lanes`](Self::reduce_lanes), [`across`](Self::across)) preserve
///   `is_nan(mean) && is_nan(m2)`. Combining `±inf` with a differing mean can yield
///   `(NaN, +inf, weight)` (non-finite in both components).
/// - Any zero-weight partial (`weight == 0`, regardless of finite or nonfinite payload) acts as an
///   exact identity in both operand positions of [`combine`](Self::combine); combining two
///   zero-weight partials returns the canonical identity `(0, 0, 0)`.
#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Welford<E: Numeric, N: Size> {
    pub mean: Vector<E, N>,
    pub m2: Vector<E, N>,
    pub weight: Vector<E, N>,
}

/// Refuses integer element types, which Welford statistics have no meaning under.
#[cube]
fn float_only<E: Numeric>() {
    let elem = elem_type_of::<E>();
    comptime!(assert!(
        elem.is_float(),
        "Welford requires a floating-point element type, got {elem:?}"
    ));
}

#[cube]
impl<E: Numeric, N: Size> Welford<E, N> {
    /// Unchecked internal constructor from already-normalized `(mean, m2, weight)` vectors (e.g.,
    /// when round-tripping values through shared memory). External inputs MUST enter through
    /// [`single`](Self::single) or [`from_partial`](Self::from_partial) so zero-weight payloads
    /// are sanitized and `NaN` propagates into both `mean` and `m2`.
    pub fn new(mean: Vector<E, N>, m2: Vector<E, N>, weight: Vector<E, N>) -> Self {
        float_only::<E>();
        Welford::<E, N> { mean, m2, weight }
    }

    /// Empty partial `(0, 0, 0)`, the two-sided identity of [`combine`](Self::combine).
    pub fn identity() -> Self {
        float_only::<E>();
        let zero = Vector::<E, N>::new(E::from_int(0));
        Welford::<E, N> {
            mean: zero,
            m2: zero,
            weight: zero,
        }
    }

    /// Lifts one value per lane into a weight-1 partial `(x, x - x, 1)`.
    ///
    /// For any finite `x`, `x - x` is exact `0.0`. For `NaN` and `±inf`, IEEE-754 `x - x` yields
    /// `NaN` so even a singleton row (`D = 1`) or a 1-pass combine tree over `all ±inf` never
    /// produces a finite `m2` / `var` / `rstd` (matching `PyTorch` eager and float64 reference).
    #[allow(clippy::eq_op)]
    pub fn single(x: Vector<E, N>) -> Self {
        float_only::<E>();
        let one = Vector::<E, N>::new(E::from_int(1));
        Welford::<E, N> {
            mean: x,
            m2: x - x,
            weight: one,
        }
    }

    /// Normalizes an external `(mean, m2, weight)` partial (e.g. from `welford_combine` inputs).
    ///
    /// - Zero-weight lanes (`weight == 0`) sanitize to exact `(0, 0, 0)` regardless of payload.
    /// - Non-empty lanes (`weight != 0`) propagate `NaN` from `mean` into `m2`, reconciling
    ///   singleton/single-nonempty-partial inputs from upstream producers with the contract that
    ///   `NaN` propagates into both `mean` and `m2`.
    pub fn from_partial(mean: Vector<E, N>, m2: Vector<E, N>, weight: Vector<E, N>) -> Self {
        float_only::<E>();
        let zero = Vector::<E, N>::new(E::from_int(0));
        let empty = weight.equal(&zero);
        let nan_mean = nan_lanes::<E, N>(mean);
        let norm_m2 = select_many(nan_mean, mean, m2);
        Welford::<E, N> {
            mean: select_many(empty, zero, mean),
            m2: select_many(empty, zero, norm_m2),
            weight: select_many(empty, zero, weight),
        }
    }

    /// Incremental single-value Welford update (`triton_helpers.welford_reduce`, post-peel).
    ///
    /// Caller must initialize the accumulator on the first active element with
    /// [`single`](Self::single) before calling `accumulate_value` on subsequent elements.
    pub fn accumulate_value(self, x: Vector<E, N>) -> Self {
        float_only::<E>();
        let one = Vector::<E, N>::new(E::from_int(1));
        let delta = x - self.mean;
        let weight = self.weight + one;
        let mean = self.mean + delta / weight;
        let m2 = self.m2 + delta * (x - mean);
        Welford::<E, N> { mean, m2, weight }
    }

    /// Guarded Chan parallel Welford combine with exact zero-weight partial semantics for both
    /// operand positions.
    ///
    /// - If both `lhs` and `rhs` have `weight == 0`, returns exact `(0, 0, 0)`.
    /// - If only `lhs` has `weight == 0`, returns exact `rhs` (no `div.full` drift on `w_b / w_b`,
    ///   no cancellation or nonfinite poisoning from `lhs`'s payload).
    /// - If only `rhs` has `weight == 0`, returns exact `lhs` (prevents `(-inf) * 0 = NaN` when a
    ///   valid `±inf` partial meets an empty `rhs`, prevents `delta * delta` overflow on huge
    ///   finite partials, and blocks nonfinite payloads in `rhs`).
    /// - When both are non-empty, uses equal-mean `delta = 0` (preventing `inf - inf = NaN` on
    ///   equal infinities and preserving exact `m2 == 0` on constant rows) and Triton's
    ///   left-to-right `((delta * delta) * w_a) * ratio` product.
    pub fn combine(lhs: Self, rhs: Self) -> Self {
        float_only::<E>();
        let zero = Vector::<E, N>::new(E::from_int(0));
        let lhs_empty = lhs.weight.equal(&zero);
        let rhs_empty = rhs.weight.equal(&zero);

        let same_mean = lhs.mean.equal(&rhs.mean);
        let delta = select_many(same_mean, zero, rhs.mean - lhs.mean);
        let weight = lhs.weight + rhs.weight;
        let denom_zero = weight.equal(&zero);
        let ratio = select_many(denom_zero, zero, rhs.weight / weight);
        let combined_mean = lhs.mean + delta * ratio;
        let combined_m2 = lhs.m2 + rhs.m2 + ((delta * delta) * lhs.weight) * ratio;

        let mean = select_many(
            lhs_empty,
            select_many(rhs_empty, zero, rhs.mean),
            select_many(rhs_empty, lhs.mean, combined_mean),
        );
        let m2 = select_many(
            lhs_empty,
            select_many(rhs_empty, zero, rhs.m2),
            select_many(rhs_empty, lhs.m2, combined_m2),
        );
        let out_weight = select_many(
            lhs_empty,
            select_many(rhs_empty, zero, rhs.weight),
            select_many(rhs_empty, lhs.weight, weight),
        );

        Welford::<E, N> {
            mean,
            m2,
            weight: out_weight,
        }
    }

    /// Folds the `N` vector lanes into a single scalar Welford accumulator using a balanced
    /// pairwise binary tree.
    pub fn reduce_lanes(self) -> Welford<E, Const<1>> {
        float_only::<E>();
        reduce_welford_tree::<E, N>(self, 0usize, N::value())
    }

    /// Combines partials across cooperating units in `share` using descending butterfly XOR
    /// shuffles followed by leader broadcast, so every unit in the plane or group observes the
    /// exact same `(mean, m2, weight)` bit pattern.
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
            UnitShare::Plane => Welford::<E, N>::across_plane(value),
            UnitShare::Group { unit_bits } => Welford::<E, N>::across_group(value, unit_bits),
        }
    }

    /// Descending butterfly XOR across the full plane, then broadcast from lane `0`.
    fn across_plane(value: Self) -> Self {
        let hardware = comptime::hardware_properties().comptime();
        let mut total = value;
        if comptime!(
            hardware.plane_size_min == hardware.plane_size_max
                && hardware.plane_size_min.is_power_of_two()
        ) {
            let unit_bits = comptime!((hardware.plane_size_min as usize) - 1);
            let width = comptime!(usize::BITS - unit_bits.leading_zeros());
            #[unroll]
            for step in 0..width {
                let bit = comptime!(width - 1 - step);
                if unit_bits & (1 << bit) != 0 {
                    total = Welford::<E, N>::combined_across_mask(total, 1u32 << bit);
                }
            }
        } else {
            let mut offset = PLANE_DIM / 2u32;
            while offset > 0u32 {
                total = Welford::<E, N>::combined_across_mask(total, offset);
                offset /= 2u32;
            }
        }
        Welford::<E, N> {
            mean: plane_broadcast(total.mean, 0u32),
            m2: plane_broadcast(total.m2, 0u32),
            weight: plane_broadcast(total.weight, 0u32),
        }
    }

    /// Descending butterfly XOR across the group defined by `unit_bits`, then broadcast from the
    /// group's lowest-index leader lane (`UNIT_POS_PLANE & !unit_bits`).
    fn across_group(value: Self, #[comptime] unit_bits: usize) -> Self {
        if comptime!(unit_bits == 0) {
            value
        } else {
            let mut total = value;
            let width = comptime!(usize::BITS - unit_bits.leading_zeros());
            #[unroll]
            for step in 0..width {
                let bit = comptime!(width - 1 - step);
                if unit_bits & (1 << bit) != 0 {
                    total = Welford::<E, N>::combined_across_mask(total, 1u32 << bit);
                }
            }
            let leader_lane = UNIT_POS_PLANE & comptime!(!(unit_bits as u32));
            Welford::<E, N> {
                mean: plane_shuffle(total.mean, leader_lane),
                m2: plane_shuffle(total.m2, leader_lane),
                weight: plane_shuffle(total.weight, leader_lane),
            }
        }
    }

    /// Swaps `(mean, m2, weight)` with `UNIT_POS_PLANE ^ mask` and combines.
    fn combined_across_mask(total: Self, mask: u32) -> Self {
        let other = Welford::<E, N> {
            mean: plane_shuffle_xor(total.mean, mask),
            m2: plane_shuffle_xor(total.m2, mask),
            weight: plane_shuffle_xor(total.weight, mask),
        };
        Welford::<E, N>::combine(total, other)
    }
}

#[cube]
impl<E: Numeric> Welford<E, Const<1>> {
    /// Unchecked internal wrapper around already-normalized scalar `(mean, m2, weight)` components
    /// (e.g., read back from shared memory). External partials MUST use
    /// [`from_partial`](Self::from_partial).
    pub fn from_scalars(mean: E, m2: E, weight: E) -> Self {
        Welford::<E, Const<1>>::new(Vector::new(mean), Vector::new(m2), Vector::new(weight))
    }

    /// Scalar `mean` component.
    pub fn scalar_mean(self) -> E {
        self.mean.extract(0usize)
    }

    /// Scalar `m2` component.
    pub fn scalar_m2(self) -> E {
        self.m2.extract(0usize)
    }

    /// Scalar `weight` component.
    pub fn scalar_weight(self) -> E {
        self.weight.extract(0usize)
    }
}

/// Balanced pairwise binary-tree Welford fold over lanes `lo..hi` (`lo < hi`).
#[cube]
fn reduce_welford_tree<E: Numeric, N: Size>(
    w: Welford<E, N>,
    #[comptime] lo: usize,
    #[comptime] hi: usize,
) -> Welford<E, Const<1>> {
    if comptime!(hi - lo == 1) {
        Welford::<E, Const<1>>::new(
            Vector::new(w.mean.extract(lo)),
            Vector::new(w.m2.extract(lo)),
            Vector::new(w.weight.extract(lo)),
        )
    } else {
        let mid = comptime!(lo + (hi - lo) / 2);
        let left = reduce_welford_tree::<E, N>(w, lo, mid);
        let right = reduce_welford_tree::<E, N>(w, mid, hi);
        Welford::<E, Const<1>>::combine(left, right)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_dev;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl_dev::client::Client;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[cube(launch_unchecked)]
    fn single_kernel<E: Numeric, N: Size>(
        input: &[E],
        out_mean: &mut [E],
        out_m2: &mut [E],
        out_weight: &mut [E],
        #[define(E)] _e: ElemType,
    ) {
        let idx = ABSOLUTE_POS;
        let x = input.as_vectorized().with_vector_size::<N>()[idx];
        let w = Welford::<E, N>::single(x);
        out_mean.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = w.mean;
        out_m2.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = w.m2;
        out_weight.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = w.weight;
    }

    #[cube(launch_unchecked)]
    fn from_partial_kernel<E: Numeric, N: Size>(
        in_mean: &[E],
        in_m2: &[E],
        in_weight: &[E],
        out_mean: &mut [E],
        out_m2: &mut [E],
        out_weight: &mut [E],
        #[define(E)] _e: ElemType,
    ) {
        let idx = ABSOLUTE_POS;
        let w = Welford::<E, N>::from_partial(
            in_mean.as_vectorized().with_vector_size::<N>()[idx],
            in_m2.as_vectorized().with_vector_size::<N>()[idx],
            in_weight.as_vectorized().with_vector_size::<N>()[idx],
        );
        out_mean.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = w.mean;
        out_m2.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = w.m2;
        out_weight.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = w.weight;
    }

    #[cube(launch_unchecked)]
    fn combine_kernel<E: Numeric, N: Size>(
        a_mean: &[E],
        a_m2: &[E],
        a_weight: &[E],
        b_mean: &[E],
        b_m2: &[E],
        b_weight: &[E],
        out_mean: &mut [E],
        out_m2: &mut [E],
        out_weight: &mut [E],
        #[define(E)] _e: ElemType,
    ) {
        let idx = ABSOLUTE_POS;
        let lhs = Welford::<E, N>::new(
            a_mean.as_vectorized().with_vector_size::<N>()[idx],
            a_m2.as_vectorized().with_vector_size::<N>()[idx],
            a_weight.as_vectorized().with_vector_size::<N>()[idx],
        );
        let rhs = Welford::<E, N>::new(
            b_mean.as_vectorized().with_vector_size::<N>()[idx],
            b_m2.as_vectorized().with_vector_size::<N>()[idx],
            b_weight.as_vectorized().with_vector_size::<N>()[idx],
        );
        let c = Welford::<E, N>::combine(lhs, rhs);
        out_mean.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = c.mean;
        out_m2.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = c.m2;
        out_weight.as_vectorized_mut().with_vector_size_mut::<N>()[idx] = c.weight;
    }

    #[cube(launch_unchecked)]
    fn accumulate_row_kernel<E: Numeric, N: Size>(
        input: &[E],
        out_mean: &mut [E],
        out_m2: &mut [E],
        out_weight: &mut [E],
        #[comptime] n_lines: usize,
        #[define(E)] _e: ElemType,
    ) {
        let vecs = input.as_vectorized().with_vector_size::<N>();
        let mut acc = Welford::<E, N>::single(vecs[0usize]);
        #[allow(clippy::needless_range_loop)]
        for i in 1usize..n_lines {
            acc = acc.accumulate_value(vecs[i]);
        }
        let folded = acc.reduce_lanes();
        out_mean[0usize] = folded.scalar_mean();
        out_m2[0usize] = folded.scalar_m2();
        out_weight[0usize] = folded.scalar_weight();
    }

    #[cube(launch_unchecked)]
    fn reduce_lanes_partials_kernel<E: Numeric, N: Size>(
        in_mean: &[E],
        in_m2: &[E],
        in_weight: &[E],
        out_mean: &mut [E],
        out_m2: &mut [E],
        out_weight: &mut [E],
        #[define(E)] _e: ElemType,
    ) {
        let w = Welford::<E, N>::from_partial(
            in_mean.as_vectorized().with_vector_size::<N>()[0usize],
            in_m2.as_vectorized().with_vector_size::<N>()[0usize],
            in_weight.as_vectorized().with_vector_size::<N>()[0usize],
        );
        let folded = w.reduce_lanes();
        out_mean[0usize] = folded.scalar_mean();
        out_m2[0usize] = folded.scalar_m2();
        out_weight[0usize] = folded.scalar_weight();
    }

    #[cube(launch_unchecked)]
    fn across_kernel<E: Numeric>(
        in_mean: &[E],
        in_m2: &[E],
        in_weight: &[E],
        out_mean: &mut [E],
        out_m2: &mut [E],
        out_weight: &mut [E],
        #[comptime] share: UnitShare,
        #[define(E)] _e: ElemType,
    ) {
        let idx = ABSOLUTE_POS;
        let w = Welford::<E, Const<1>>::from_partial(
            Vector::new(in_mean[idx]),
            Vector::new(in_m2[idx]),
            Vector::new(in_weight[idx]),
        );
        let total = Welford::<E, Const<1>>::across(w, share);
        out_mean[idx] = total.scalar_mean();
        out_m2[idx] = total.scalar_m2();
        out_weight[idx] = total.scalar_weight();
    }

    fn upload(client: &Client, data: &[f32]) -> cubecl::server::Handle {
        client.create_from_slice(f32::as_bytes(data))
    }

    fn download(client: &Client, handle: cubecl::server::Handle) -> Vec<f32> {
        f32::from_bytes(&client.read_one_unchecked(handle)).to_vec()
    }

    fn fp64_stats(vals: &[f32]) -> (f64, f64, f64) {
        let w = vals.len() as f64;
        let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / w;
        let m2 = vals
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>();
        (mean, m2, w)
    }

    #[test]
    fn single_and_from_partial_propagate_nan_and_sanitize_zero_weight() {
        let client = cubecl_dev::test_device().client();
        let xs = [
            3.5f32,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            1e19,
            -7.25,
        ];
        let in_h = upload(&client, &xs);
        let m_h = client.empty(xs.len() * 4);
        let q_h = client.empty(xs.len() * 4);
        let w_h = client.empty(xs.len() * 4);
        unsafe {
            single_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(2),
                4,
                BufferArg::from_raw_parts(in_h, xs.len()),
                BufferArg::from_raw_parts(m_h.clone(), xs.len()),
                BufferArg::from_raw_parts(q_h.clone(), xs.len()),
                BufferArg::from_raw_parts(w_h.clone(), xs.len()),
                F32,
            );
        }
        let means = download(&client, m_h);
        let m2s = download(&client, q_h);
        let weights = download(&client, w_h);
        assert_eq!(weights, vec![1.0; xs.len()]);
        // Finite & -0.0
        assert_eq!(means[0], 3.5);
        assert_eq!(m2s[0], 0.0);
        assert_eq!(means[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(m2s[1], 0.0);
        // NaN propagates to BOTH mean and m2!
        assert!(means[2].is_nan());
        assert!(m2s[2].is_nan());
        // ±inf keep non-finite mean and m2 == NaN (inf - inf = NaN, matching PyTorch eager)
        assert!(means[3].is_infinite() && means[3].is_sign_positive());
        assert!(m2s[3].is_nan());
        assert!(means[4].is_infinite() && means[4].is_sign_negative());
        assert!(m2s[4].is_nan());

        // from_partial: zero-weight dirty/nonfinite payloads sanitize to (0,0,0),
        // nonempty NaN mean with m2=0 reconciles to (NaN, NaN, w).
        let p_mean = [
            f32::NAN,
            f32::INFINITY,
            1e38,
            f32::NAN,
            4.0,
            f32::INFINITY,
            2.5,
            -1e38,
        ];
        let p_m2 = [
            f32::NAN,
            f32::NEG_INFINITY,
            99.0,
            0.0,
            1.5,
            0.0,
            f32::NAN,
            7.0,
        ];
        let p_w = [0.0, 0.0, -0.0, 1.0, 3.0, 2.0, 4.0, 0.0];
        let pm_h = upload(&client, &p_mean);
        let pq_h = upload(&client, &p_m2);
        let pw_h = upload(&client, &p_w);
        let om_h = client.empty(p_mean.len() * 4);
        let oq_h = client.empty(p_mean.len() * 4);
        let ow_h = client.empty(p_mean.len() * 4);
        unsafe {
            from_partial_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(2),
                4,
                BufferArg::from_raw_parts(pm_h, p_mean.len()),
                BufferArg::from_raw_parts(pq_h, p_mean.len()),
                BufferArg::from_raw_parts(pw_h, p_mean.len()),
                BufferArg::from_raw_parts(om_h.clone(), p_mean.len()),
                BufferArg::from_raw_parts(oq_h.clone(), p_mean.len()),
                BufferArg::from_raw_parts(ow_h.clone(), p_mean.len()),
                F32,
            );
        }
        let om = download(&client, om_h);
        let oq = download(&client, oq_h);
        let ow = download(&client, ow_h);
        // Zero-weight lanes 0, 1, 2, 7 -> exact (0, 0, 0)
        for &i in &[0usize, 1, 2, 7] {
            assert_eq!(
                (om[i].to_bits(), oq[i].to_bits(), ow[i].to_bits()),
                (0, 0, 0),
                "lane {i}"
            );
        }
        // Lane 3: singleton nonempty NaN partial -> both mean and m2 are NaN!
        assert!(om[3].is_nan() && oq[3].is_nan() && ow[3] == 1.0);
        // Lane 4: normal finite partial untouched
        assert_eq!((om[4], oq[4], ow[4]), (4.0, 1.5, 3.0));
        // Lane 5: +inf nonempty partial untouched
        assert!(om[5].is_infinite() && om[5].is_sign_positive() && oq[5] == 0.0 && ow[5] == 2.0);
        // Lane 6: finite mean with NaN m2 keeps NaN m2
        assert_eq!(om[6], 2.5);
        assert!(oq[6].is_nan());
        assert_eq!(ow[6], 4.0);
    }

    #[test]
    fn combine_exact_zero_weight_both_positions_and_special_values() {
        let client = cubecl_dev::test_device().client();
        // 24 test cases covering both zero-weight positions (valid, dirty, nonfinite),
        // constant rows, equal infinities, opposite infinities, ±inf + finite, NaN propagation,
        // exact 2^24 weight boundary, and finite Chan combine.
        type Partial = (f32, f32, f32);
        let cases: Vec<(Partial, Partial)> = vec![
            // 0: empty(0,0,0) + valid
            ((0.0, 0.0, 0.0), (3.25, 1.5, 5.0)),
            // 1: valid + empty(0,0,0)
            ((3.25, 1.5, 5.0), (0.0, 0.0, 0.0)),
            // 2: empty(dirty huge) + valid -> exact rhs
            ((1e38, 999.0, 0.0), (3.25, 1.5, 5.0)),
            // 3: valid + empty(dirty huge) -> exact lhs
            ((3.25, 1.5, 5.0), (1e38, 999.0, 0.0)),
            // 4: empty(NaN, NaN, 0) + valid -> exact rhs
            ((f32::NAN, f32::NAN, 0.0), (3.25, 1.5, 5.0)),
            // 5: valid + empty(NaN, NaN, 0) -> exact lhs
            ((3.25, 1.5, 5.0), (f32::NAN, f32::NAN, 0.0)),
            // 6: empty(+inf, -inf, 0) + valid -> exact rhs
            ((f32::INFINITY, f32::NEG_INFINITY, 0.0), (3.25, 1.5, 5.0)),
            // 7: valid(+inf) + empty(0,0,0) -> exact (+inf, 0, 1), NOT NaN!
            ((f32::INFINITY, 0.0, 1.0), (0.0, 0.0, 0.0)),
            // 8: empty(0,0,0) + valid(-inf) -> exact (-inf, 0, 1)
            ((0.0, 0.0, 0.0), (f32::NEG_INFINITY, 0.0, 1.0)),
            // 9: valid(huge 3e19) + empty(0,0,0) -> exact (3e19, 0, 3), no delta*delta overflow
            ((3e19, 0.0, 3.0), (0.0, 0.0, 0.0)),
            // 10: empty(NaN, inf, 0) + empty(-inf, 1e38, -0.0) -> exact (0, 0, 0)
            (
                (f32::NAN, f32::INFINITY, 0.0),
                (f32::NEG_INFINITY, 1e38, -0.0),
            ),
            // 11: constant finite equal means -> exact mean, m2 == 0.0
            ((0.375, 0.0, 7.0), (0.375, 0.0, 13.0)),
            // 12: equal +inf -> (+inf, 0.0, 5.0), no inf-inf NaN
            ((f32::INFINITY, 0.0, 2.0), (f32::INFINITY, 0.0, 3.0)),
            // 13: opposite infinities -> non-finite
            ((f32::INFINITY, 0.0, 2.0), (f32::NEG_INFINITY, 0.0, 3.0)),
            // 14: non-empty NaN on lhs + finite rhs -> both mean & m2 NaN, exact weight
            ((f32::NAN, f32::NAN, 2.0), (1.0, 0.5, 3.0)),
            // 15: two non-empty finite partials: {1, 2} and {4, 6, 8}
            ((1.5, 0.5, 2.0), (6.0, 8.0, 3.0)),
            // 16: finite lhs + non-empty NaN on rhs -> both mean & m2 NaN, exact weight
            ((1.0, 0.5, 3.0), (f32::NAN, f32::NAN, 2.0)),
            // 17: valid(NaN, NaN, 1) + empty(dirty) -> (NaN, NaN, 1)
            ((f32::NAN, f32::NAN, 1.0), (1e38, 0.0, 0.0)),
            // 18: empty(dirty) + valid(NaN, NaN, 1) -> (NaN, NaN, 1)
            (
                (f32::INFINITY, f32::NEG_INFINITY, 0.0),
                (f32::NAN, f32::NAN, 1.0),
            ),
            // 19: exact weight at 2^24 boundary: (2^24 - 1) + 1 == 2^24
            ((0.5, 0.0, 16_777_215.0), (0.5, 0.0, 1.0)),
            // 20-23: ±inf combined with finite in both operand orders -> non-finite, exact weight
            ((f32::INFINITY, 0.0, 2.0), (1.5, 0.25, 3.0)),
            ((1.5, 0.25, 3.0), (f32::INFINITY, 0.0, 2.0)),
            ((f32::NEG_INFINITY, 0.0, 2.0), (1.5, 0.25, 3.0)),
            ((1.5, 0.25, 3.0), (f32::NEG_INFINITY, 0.0, 2.0)),
        ];
        let n = cases.len();
        let am: Vec<f32> = cases.iter().map(|c| c.0.0).collect();
        let aq: Vec<f32> = cases.iter().map(|c| c.0.1).collect();
        let aw: Vec<f32> = cases.iter().map(|c| c.0.2).collect();
        let bm: Vec<f32> = cases.iter().map(|c| c.1.0).collect();
        let bq: Vec<f32> = cases.iter().map(|c| c.1.1).collect();
        let bw: Vec<f32> = cases.iter().map(|c| c.1.2).collect();

        let om_h = client.empty(n * 4);
        let oq_h = client.empty(n * 4);
        let ow_h = client.empty(n * 4);
        unsafe {
            combine_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d((n / 4) as u32),
                4,
                BufferArg::from_raw_parts(upload(&client, &am), n),
                BufferArg::from_raw_parts(upload(&client, &aq), n),
                BufferArg::from_raw_parts(upload(&client, &aw), n),
                BufferArg::from_raw_parts(upload(&client, &bm), n),
                BufferArg::from_raw_parts(upload(&client, &bq), n),
                BufferArg::from_raw_parts(upload(&client, &bw), n),
                BufferArg::from_raw_parts(om_h.clone(), n),
                BufferArg::from_raw_parts(oq_h.clone(), n),
                BufferArg::from_raw_parts(ow_h.clone(), n),
                F32,
            );
        }
        let om = download(&client, om_h);
        let oq = download(&client, oq_h);
        let ow = download(&client, ow_h);

        for i in 0..=6 {
            assert_eq!((om[i], oq[i], ow[i]), (3.25, 1.5, 5.0), "case {i}");
        }
        assert!(om[7].is_infinite() && om[7].is_sign_positive() && oq[7] == 0.0 && ow[7] == 1.0);
        assert!(om[8].is_infinite() && om[8].is_sign_negative() && oq[8] == 0.0 && ow[8] == 1.0);
        assert_eq!((om[9], oq[9], ow[9]), (3e19, 0.0, 3.0));
        assert_eq!(
            (om[10].to_bits(), oq[10].to_bits(), ow[10].to_bits()),
            (0, 0, 0)
        );
        assert_eq!((om[11], oq[11], ow[11]), (0.375, 0.0, 20.0));
        assert!(
            om[12].is_infinite() && om[12].is_sign_positive() && oq[12] == 0.0 && ow[12] == 5.0
        );
        assert!(!(om[13].is_finite() && oq[13].is_finite()) && ow[13] == 5.0);
        assert!(om[14].is_nan() && oq[14].is_nan() && ow[14] == 5.0);

        // Case 15: {1, 2, 4, 6, 8} -> mean = 4.2, m2 = 32.8, weight = 5.0
        let (want_m, want_q, want_w) = fp64_stats(&[1.0, 2.0, 4.0, 6.0, 8.0]);
        assert!((om[15] as f64 - want_m).abs() < 1e-6);
        assert!((oq[15] as f64 - want_q).abs() < 1e-5);
        assert_eq!(ow[15] as f64, want_w);

        // Case 16: finite + non-empty NaN -> both mean & m2 NaN, weight == 5
        assert!(om[16].is_nan() && oq[16].is_nan() && ow[16] == 5.0);
        // Cases 17 & 18: valid NaN + dirty empty (both orders) -> (NaN, NaN, 1)
        assert!(om[17].is_nan() && oq[17].is_nan() && ow[17] == 1.0);
        assert!(om[18].is_nan() && oq[18].is_nan() && ow[18] == 1.0);
        // Case 19: exact weight at 2^24 boundary and constant m2 == 0.0
        assert_eq!((om[19], oq[19], ow[19]), (0.5, 0.0, 16_777_216.0));
        // Cases 20-23: ±inf + finite in both orders -> non-finite, exact weight == 5
        for i in 20..24 {
            assert!(
                !(om[i].is_finite() && oq[i].is_finite()) && ow[i] == 5.0,
                "case {i}: ({}, {}, {})",
                om[i],
                oq[i],
                ow[i]
            );
        }
    }

    #[test]
    fn accumulate_and_reduce_lanes_match_fp64_and_constant_exactness() {
        let client = cubecl_dev::test_device().client();
        // 16 lines x 4 lanes = 64 elements
        let vals: Vec<f32> = (0..64)
            .map(|i| 1000.0 + ((i * 17 + 3) % 29) as f32 * 0.25)
            .collect();
        let (want_m, want_q, want_w) = fp64_stats(&vals);

        let om_h = client.empty(4);
        let oq_h = client.empty(4);
        let ow_h = client.empty(4);
        unsafe {
            accumulate_row_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                4,
                BufferArg::from_raw_parts(upload(&client, &vals), vals.len()),
                BufferArg::from_raw_parts(om_h.clone(), 1),
                BufferArg::from_raw_parts(oq_h.clone(), 1),
                BufferArg::from_raw_parts(ow_h.clone(), 1),
                16usize,
                F32,
            );
        }
        let m = download(&client, om_h)[0];
        let q = download(&client, oq_h)[0];
        let w = download(&client, ow_h)[0];
        assert_eq!(w as f64, want_w);
        assert!((m as f64 - want_m).abs() < 1e-4, "got {m}, want {want_m}");
        assert!((q as f64 - want_q).abs() < 1e-3, "got {q}, want {want_q}");

        // Constant huge row (N = 8): mean exact, m2 == 0.0, weight == 64.0
        let const_vals = vec![3e19f32; 64];
        let cm_h = client.empty(4);
        let cq_h = client.empty(4);
        let cw_h = client.empty(4);
        unsafe {
            accumulate_row_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                8,
                BufferArg::from_raw_parts(upload(&client, &const_vals), const_vals.len()),
                BufferArg::from_raw_parts(cm_h.clone(), 1),
                BufferArg::from_raw_parts(cq_h.clone(), 1),
                BufferArg::from_raw_parts(cw_h.clone(), 1),
                8usize,
                F32,
            );
        }
        assert_eq!(download(&client, cm_h)[0], 3e19);
        assert_eq!(download(&client, cq_h)[0], 0.0);
        assert_eq!(download(&client, cw_h)[0], 64.0);

        // Single non-empty NaN lane among 3 empty lanes -> both mean and m2 are NaN!
        let sm_h = client.empty(4);
        let sq_h = client.empty(4);
        let sw_h = client.empty(4);
        unsafe {
            reduce_lanes_partials_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                4,
                BufferArg::from_raw_parts(upload(&client, &[f32::NAN, 0.0, 0.0, 0.0]), 4),
                BufferArg::from_raw_parts(upload(&client, &[0.0, 0.0, 0.0, 0.0]), 4),
                BufferArg::from_raw_parts(upload(&client, &[1.0, 0.0, 0.0, 0.0]), 4),
                BufferArg::from_raw_parts(sm_h.clone(), 1),
                BufferArg::from_raw_parts(sq_h.clone(), 1),
                BufferArg::from_raw_parts(sw_h.clone(), 1),
                F32,
            );
        }
        assert!(download(&client, sm_h)[0].is_nan());
        assert!(download(&client, sq_h)[0].is_nan());
        assert_eq!(download(&client, sw_h)[0], 1.0);

        // N = 1 singleton NaN row through accumulate_row_kernel (1 line x 1 lane = D = 1)
        let d1m_h = client.empty(4);
        let d1q_h = client.empty(4);
        let d1w_h = client.empty(4);
        unsafe {
            accumulate_row_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                1,
                BufferArg::from_raw_parts(upload(&client, &[f32::NAN]), 1),
                BufferArg::from_raw_parts(d1m_h.clone(), 1),
                BufferArg::from_raw_parts(d1q_h.clone(), 1),
                BufferArg::from_raw_parts(d1w_h.clone(), 1),
                1usize,
                F32,
            );
        }
        assert!(download(&client, d1m_h)[0].is_nan());
        assert!(download(&client, d1q_h)[0].is_nan());
        assert_eq!(download(&client, d1w_h)[0], 1.0);

        // NaN first / middle / last in accumulate_value loop -> both mean & m2 NaN, exact weight
        for &nan_pos in &[0usize, 17, 63] {
            let mut v = vals.clone();
            v[nan_pos] = f32::NAN;
            let nm_h = client.empty(4);
            let nq_h = client.empty(4);
            let nw_h = client.empty(4);
            unsafe {
                accumulate_row_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(1),
                    4,
                    BufferArg::from_raw_parts(upload(&client, &v), v.len()),
                    BufferArg::from_raw_parts(nm_h.clone(), 1),
                    BufferArg::from_raw_parts(nq_h.clone(), 1),
                    BufferArg::from_raw_parts(nw_h.clone(), 1),
                    16usize,
                    F32,
                );
            }
            assert!(download(&client, nm_h)[0].is_nan(), "nan_pos {nan_pos}");
            assert!(download(&client, nq_h)[0].is_nan(), "nan_pos {nan_pos}");
            assert_eq!(download(&client, nw_h)[0], 64.0, "nan_pos {nan_pos}");
        }

        // ±inf in accumulate_value ([+inf, +inf], [+inf, 1.0], [1.0, +inf]) -> non-finite
        for seq in [
            [f32::INFINITY, f32::INFINITY],
            [f32::INFINITY, 1.0],
            [1.0, f32::INFINITY],
        ] {
            let im_h = client.empty(4);
            let iq_h = client.empty(4);
            let iw_h = client.empty(4);
            unsafe {
                accumulate_row_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(1),
                    1,
                    BufferArg::from_raw_parts(upload(&client, &seq), 2),
                    BufferArg::from_raw_parts(im_h.clone(), 1),
                    BufferArg::from_raw_parts(iq_h.clone(), 1),
                    BufferArg::from_raw_parts(iw_h.clone(), 1),
                    2usize,
                    F32,
                );
            }
            let im = download(&client, im_h)[0];
            let iq = download(&client, iq_h)[0];
            let iw = download(&client, iw_h)[0];
            assert!(
                !(im.is_finite() && iq.is_finite()) && iw == 2.0,
                "{seq:?}: ({im}, {iq}, {iw})"
            );
        }
    }

    #[test]
    fn across_plane_and_group_broadcast_identical_bits_and_handle_empty_and_singleton_nan() {
        let client = cubecl_dev::test_device().client();
        let lanes = 32usize;

        // 1. Full 32-lane plane reduction on non-uniform values: every lane must hold exact
        //    bit-identical (mean, m2, weight) matching fp64.
        let vals: Vec<f32> = (0..lanes)
            .map(|i| 100.0 + ((i * 13 + 5) % 19) as f32 * 0.375)
            .collect();
        let (want_m, want_q, want_w) = fp64_stats(&vals);
        let zeros = vec![0.0f32; lanes];
        let ones = vec![1.0f32; lanes];
        let om_h = client.empty(lanes * 4);
        let oq_h = client.empty(lanes * 4);
        let ow_h = client.empty(lanes * 4);
        unsafe {
            across_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(lanes as u32),
                BufferArg::from_raw_parts(upload(&client, &vals), lanes),
                BufferArg::from_raw_parts(upload(&client, &zeros), lanes),
                BufferArg::from_raw_parts(upload(&client, &ones), lanes),
                BufferArg::from_raw_parts(om_h.clone(), lanes),
                BufferArg::from_raw_parts(oq_h.clone(), lanes),
                BufferArg::from_raw_parts(ow_h.clone(), lanes),
                UnitShare::Plane,
                F32,
            );
        }
        let om = download(&client, om_h);
        let oq = download(&client, oq_h);
        let ow = download(&client, ow_h);
        for l in 1..lanes {
            assert_eq!(
                om[l].to_bits(),
                om[0].to_bits(),
                "lane {l} mean bit mismatch"
            );
            assert_eq!(oq[l].to_bits(), oq[0].to_bits(), "lane {l} m2 bit mismatch");
            assert_eq!(
                ow[l].to_bits(),
                ow[0].to_bits(),
                "lane {l} weight bit mismatch"
            );
        }
        assert_eq!(ow[0] as f64, want_w);
        assert!((om[0] as f64 - want_m).abs() < 1e-4);
        assert!((oq[0] as f64 - want_q).abs() < 1e-3);

        // 2. Group of 8 lanes (`unit_bits = 7`): 4 independent groups in one 32-lane warp:
        //    - group 0 (lanes 0..8): 5 active finite + 3 empty
        //    - group 1 (lanes 8..16): singleton NaN at lane 8 + 7 empty -> (NaN, NaN, 1)
        //    - group 2 (lanes 16..24): constant 0.375 across all 8 -> (0.375, 0.0, 8)
        //    - group 3 (lanes 24..32): singleton +inf at lane 24 + 7 dirty empty -> (+inf, 0.0, 1)
        let mut gm = vec![0.0f32; lanes];
        let mut gq = vec![0.0f32; lanes];
        let mut gw = vec![0.0f32; lanes];
        let g0_vals = [2.0f32, 4.0, 6.0, 8.0, 10.0];
        for (i, &v) in g0_vals.iter().enumerate() {
            gm[i] = v;
            gw[i] = 1.0;
        }
        gm[8] = f32::NAN;
        gw[8] = 1.0;
        for i in 16..24 {
            gm[i] = 0.375;
            gw[i] = 1.0;
        }
        gm[24] = f32::INFINITY;
        gw[24] = 1.0;
        for i in 25..32 {
            gm[i] = f32::NAN;
            gq[i] = f32::NEG_INFINITY;
            gw[i] = 0.0;
        }

        let gom_h = client.empty(lanes * 4);
        let goq_h = client.empty(lanes * 4);
        let gow_h = client.empty(lanes * 4);
        unsafe {
            across_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(lanes as u32),
                BufferArg::from_raw_parts(upload(&client, &gm), lanes),
                BufferArg::from_raw_parts(upload(&client, &gq), lanes),
                BufferArg::from_raw_parts(upload(&client, &gw), lanes),
                BufferArg::from_raw_parts(gom_h.clone(), lanes),
                BufferArg::from_raw_parts(goq_h.clone(), lanes),
                BufferArg::from_raw_parts(gow_h.clone(), lanes),
                UnitShare::Group { unit_bits: 7 },
                F32,
            );
        }
        let gom = download(&client, gom_h);
        let goq = download(&client, goq_h);
        let gow = download(&client, gow_h);

        // Group 0: {2,4,6,8,10} -> mean=6, m2=40, weight=5, bit-identical across 0..8
        for l in 0..8 {
            assert_eq!(gom[l].to_bits(), gom[0].to_bits());
            assert_eq!(goq[l].to_bits(), goq[0].to_bits());
            assert_eq!(gow[l].to_bits(), gow[0].to_bits());
        }
        assert!((gom[0] - 6.0).abs() < 1e-6);
        assert!((goq[0] - 40.0).abs() < 1e-5);
        assert_eq!(gow[0], 5.0);

        // Group 1: singleton NaN -> NaN in BOTH mean and m2, weight == 1
        for l in 8..16 {
            assert!(gom[l].is_nan(), "lane {l} mean");
            assert!(goq[l].is_nan(), "lane {l} m2");
            assert_eq!(gow[l], 1.0, "lane {l} weight");
        }

        // Group 2: constant 0.375 -> exact 0.375, m2 == 0.0, weight == 8
        for l in 16..24 {
            assert_eq!((gom[l], goq[l], gow[l]), (0.375, 0.0, 8.0));
        }

        // Group 3: singleton +inf + dirty empty lanes -> exact (+inf, 0.0, 1.0)
        for l in 24..32 {
            assert!(gom[l].is_infinite() && gom[l].is_sign_positive());
            assert_eq!(goq[l], 0.0);
            assert_eq!(gow[l], 1.0);
        }
    }
}
