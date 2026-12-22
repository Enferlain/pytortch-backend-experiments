//! A value carried with the index it was read at, for the argmax and argmin.

use cubecl::ir::dialect::math::IsNanOp;
use cubecl::prelude::*;

use super::carrier::Carrier;
use super::monoid::Monoid;
use super::unit_share::UnitShare;

/// A value with the index it was read at, pointwise on vectors: `Monoid::Max` over it is the
/// argmax, `Monoid::Min` the argmin.
///
/// Under `Max` the larger value wins, under `Min` the smaller; between equal values, the lower
/// index. A NaN wins over every number under both, as the monoid keeps NaN on numbers, and
/// between NaNs the lower index wins: the result is the first NaN's index. `-0` and `+0` are
/// equal values. The identities are `(-inf, u32::MAX)` under `Max` and `(+inf, u32::MAX)` under
/// `Min`, an integer's bounds in place of the infinities, which every read value beats, `-inf`
/// itself by its lower index.
///
/// `Sum` and `Prod` have no meaning on an index, so they are refused when the kernel expands.
#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Indexed<E: Numeric, N: Size> {
    pub value: Vector<E, N>,
    pub index: Vector<u32, N>,
}

#[cube]
impl<E: Numeric, N: Size> Indexed<E, N> {
    /// Constructs an [`Indexed`] pair from value and index vectors.
    pub fn new(value: Vector<E, N>, index: Vector<u32, N>) -> Self {
        Indexed::<E, N> { value, index }
    }

    /// [`combine`](Carrier::combine) where `later` was read at a higher index than any value
    /// `earlier` holds (or is invalid with index `u32::MAX`): an invalid `later` never overwrites
    /// `earlier`, any valid `later` overwrites an invalid `earlier`, and between two valid reads
    /// a tie keeps `earlier` so `later` wins only when ahead by value or NaN while `earlier` is
    /// not NaN.
    pub fn combine_later(earlier: Self, later: Self, #[comptime] monoid: Monoid) -> Self {
        ordered_only(monoid);
        let takes = later_takes::<E, N>(
            earlier.value,
            earlier.index,
            later.value,
            later.index,
            monoid,
        );
        Indexed::<E, N> {
            value: select_many(takes, later.value, earlier.value),
            index: select_many(takes, later.index, earlier.index),
        }
    }

    /// Folds the `N` vector lanes into a single scalar `Indexed<E, Const<1>>` using a balanced
    /// pairwise binary tree under `monoid`.
    pub fn reduce_lanes(self, #[comptime] monoid: Monoid) -> Indexed<E, Const<1>> {
        ordered_only(monoid);
        reduce_indexed_tree::<E, N>(self, 0usize, N::value(), monoid)
    }
}

#[cube]
impl<E: Numeric> Indexed<E, Const<1>> {
    /// Wraps a scalar `(value, index)` pair as a 1-lane [`Indexed`].
    pub fn from_scalars(value: E, index: u32) -> Self {
        Indexed::<E, Const<1>>::new(Vector::new(value), Vector::new(index))
    }

    /// Scalar winning value.
    pub fn scalar_value(self) -> E {
        self.value.extract(0usize)
    }

    /// Scalar winning index (`u32::MAX` if empty/invalid).
    pub fn scalar_index(self) -> u32 {
        self.index.extract(0usize)
    }
}

/// Balanced pairwise binary-tree fold over lanes `lo..hi` (`lo < hi`).
#[cube]
fn reduce_indexed_tree<E: Numeric, N: Size>(
    x: Indexed<E, N>,
    #[comptime] lo: usize,
    #[comptime] hi: usize,
    #[comptime] monoid: Monoid,
) -> Indexed<E, Const<1>> {
    if comptime!(hi - lo == 1) {
        Indexed::<E, Const<1>>::from_scalars(x.value.extract(lo), x.index.extract(lo))
    } else {
        let mid = comptime!(lo + (hi - lo) / 2);
        let left = reduce_indexed_tree::<E, N>(x, lo, mid, monoid);
        let right = reduce_indexed_tree::<E, N>(x, mid, hi, monoid);
        Indexed::<E, Const<1>>::combine(left, right, monoid)
    }
}

/// Where `later`, read at `later_index` (higher than `held_index`, or `u32::MAX` when invalid),
/// beats `held`: invalid `later` never takes over; any valid `later` beats an invalid `held`
/// (`held_index == u32::MAX`) regardless of payload; otherwise `later` wins when ahead in the
/// monoid's order or NaN while `held` is not NaN.
#[cube(harness)]
fn later_takes<E: Numeric, N: Size>(
    held: Vector<E, N>,
    held_index: Vector<u32, N>,
    later: Vector<E, N>,
    later_index: Vector<u32, N>,
    #[comptime] monoid: Monoid,
) -> Vector<bool, N> {
    let sentinel = Vector::<u32, N>::new(u32::MAX);
    let later_valid = !later_index.equal(&sentinel);
    let takes = ahead::<E, N>(later, held, monoid);
    let elem = elem_type_of::<E>();
    let takes = if comptime!(elem.is_float()) {
        // Metal fast math can fold a self-comparison even when the held value is NaN.
        takes.vec_and(!nan_lanes::<E, N>(held))
    } else {
        takes
    };
    let holds_no_read = held_index.equal(&sentinel);
    later_valid.vec_and(takes.or(holds_no_read))
}

#[cube]
impl<E: Numeric, N: Size> Carrier for Indexed<E, N> {
    fn combine(lhs: Self, rhs: Self, #[comptime] monoid: Monoid) -> Self {
        ordered_only(monoid);
        let keep_lhs = wins::<E, N>(lhs, rhs, monoid);
        Indexed::<E, N> {
            value: select_many(keep_lhs, lhs.value, rhs.value),
            index: select_many(keep_lhs, lhs.index, rhs.index),
        }
    }

    fn identity(#[comptime] monoid: Monoid) -> Self {
        ordered_only(monoid);
        Indexed::<E, N> {
            value: Vector::new(Monoid::identity::<E>(monoid)),
            index: Vector::new(u32::MAX),
        }
    }

    fn across(value: Self, #[comptime] share: UnitShare, #[comptime] monoid: Monoid) -> Self {
        ordered_only(monoid);
        let hardware = comptime::hardware_properties().comptime();
        let share = comptime!(if hardware.plane_size_max <= 1 {
            UnitShare::Whole
        } else {
            share
        });
        match share {
            UnitShare::Repeated | UnitShare::Whole => value,
            UnitShare::Plane => Indexed::<E, N>::across_plane(value, monoid),
            UnitShare::Group { unit_bits } => {
                Indexed::<E, N>::across_group(value, unit_bits, monoid)
            }
        }
    }
}

#[cube]
impl<E: Numeric, N: Size> Indexed<E, N> {
    /// Descending butterfly XOR across the full plane using [`Indexed::combine`], followed by
    /// leader `plane_broadcast` from lane `0` so ties (including `-0.0` vs `+0.0` and NaNs) keep
    /// the exact winning value bits of the lowest index across every lane.
    fn across_plane(value: Self, #[comptime] monoid: Monoid) -> Self {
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
                    total = Indexed::<E, N>::combined_across_mask(total, 1u32 << bit, monoid);
                }
            }
        } else {
            let mut offset = PLANE_DIM / 2u32;
            while offset > 0u32 {
                total = Indexed::<E, N>::combined_across_mask(total, offset, monoid);
                offset /= 2u32;
            }
        }
        Indexed::<E, N> {
            value: plane_broadcast(total.value, 0u32),
            index: plane_broadcast(total.index, 0u32),
        }
    }

    /// Descending butterfly XOR across the group defined by `unit_bits`, followed by broadcast
    /// from the group's lowest-index leader lane (`UNIT_POS_PLANE & !unit_bits`).
    fn across_group(value: Self, #[comptime] unit_bits: usize, #[comptime] monoid: Monoid) -> Self {
        if comptime!(unit_bits == 0) {
            value
        } else {
            let mut total = value;
            let width = comptime!(usize::BITS - unit_bits.leading_zeros());
            #[unroll]
            for step in 0..width {
                let bit = comptime!(width - 1 - step);
                if unit_bits & (1 << bit) != 0 {
                    total = Indexed::<E, N>::combined_across_mask(total, 1u32 << bit, monoid);
                }
            }
            let leader_lane = UNIT_POS_PLANE & comptime!(!(unit_bits as u32));
            Indexed::<E, N> {
                value: plane_shuffle(total.value, leader_lane),
                index: plane_shuffle(total.index, leader_lane),
            }
        }
    }

    /// `total` combined with the pair of the unit whose index differs by `mask`.
    fn combined_across_mask(total: Self, mask: u32, #[comptime] monoid: Monoid) -> Self {
        let other = Indexed::<E, N> {
            value: plane_shuffle_xor(total.value, mask),
            index: plane_shuffle_xor(total.index, mask),
        };
        Indexed::<E, N>::combine(total, other, monoid)
    }
}

/// Where `lhs` wins over `rhs` under `monoid`: validity first (`index != u32::MAX` beats invalid
/// regardless of unused value payload), then by value, then by the lower index.
#[cube]
pub fn wins<E: Numeric, N: Size>(
    lhs: Indexed<E, N>,
    rhs: Indexed<E, N>,
    #[comptime] monoid: Monoid,
) -> Vector<bool, N> {
    let sentinel = Vector::<u32, N>::new(u32::MAX);
    let lhs_invalid = lhs.index.equal(&sentinel);
    let rhs_invalid = rhs.index.equal(&sentinel);
    let by_value_or_index = select_many(
        same_value::<E, N>(lhs.value, rhs.value),
        lhs.index.less_than(&rhs.index),
        ahead::<E, N>(lhs.value, rhs.value, monoid),
    );
    rhs_invalid.or((!lhs_invalid).vec_and(by_value_or_index))
}

/// Refuses `Sum` and `Prod`, which an index has no meaning under.
#[cube]
pub fn ordered_only(#[comptime] monoid: Monoid) {
    comptime!(assert!(
        matches!(monoid, Monoid::Max | Monoid::Min),
        "Indexed: {monoid:?} has no meaning on an index; an Indexed combines under Max or Min"
    ));
}

/// Where `lhs` wins over `rhs` by value alone: larger under `Max`, smaller under `Min`, or NaN.
#[cube(harness)]
fn ahead<E: Numeric, N: Size>(
    lhs: Vector<E, N>,
    rhs: Vector<E, N>,
    #[comptime] monoid: Monoid,
) -> Vector<bool, N> {
    let elem = elem_type_of::<E>();
    let by_order = match monoid {
        Monoid::Max => lhs.greater_than(&rhs),
        _ => lhs.less_than(&rhs),
    };
    if comptime!(elem.is_float()) {
        nan_lanes::<E, N>(lhs).or(by_order)
    } else {
        by_order
    }
}

/// Where `lhs` and `rhs` tie by value: equal, or both NaN.
#[cube(harness)]
pub fn same_value<E: Numeric, N: Size>(lhs: Vector<E, N>, rhs: Vector<E, N>) -> Vector<bool, N> {
    let elem = elem_type_of::<E>();
    if comptime!(elem.is_float()) {
        lhs.equal(&rhs)
            .or(nan_lanes::<E, N>(lhs).vec_and(nan_lanes::<E, N>(rhs)))
    } else {
        lhs.equal(&rhs)
    }
}

/// Moves `cursor` one on along a list of `len` entries: whether it still points at one.
#[cube]
pub fn step_cursor(cursor: &mut usize, #[comptime] len: usize) -> bool {
    *cursor += 1;
    *cursor < len
}

/// Where `value` is NaN. `cubecl`'s `is_nan` asks the type for a float element; this one takes any
/// element and is called only once the element is known to be a float.
#[cube]
pub fn nan_lanes<E: Numeric, N: Size>(value: Vector<E, N>) -> Vector<bool, N> {
    intrinsic!(|scope| {
        let value = value.read_value(scope);
        let op = IsNanOp::new(scope.ctx_mut(), value);
        scope.register_with_result(&op).into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
    use cubecl_runtime::TestRuntime;

    /// Larger, smaller, a NaN against a number, and equal: under `Max` the larger and the NaN win.
    #[test]
    fn ahead_under_max_is_larger_or_nan() {
        let ahead = ahead::harness::<TestRuntime, f32, Const<4>>(
            &[2.0, 1.0, f32::NAN, 3.0],
            &[1.0, 2.0, 0.0, 3.0],
            Monoid::Max,
        );
        assert_eq!(ahead, [true, false, true, false]);
    }

    /// Larger, smaller, a NaN against a number, and equal: under `Min` the smaller and the NaN win.
    #[test]
    fn ahead_under_min_is_smaller_or_nan() {
        let ahead = ahead::harness::<TestRuntime, f32, Const<4>>(
            &[2.0, 1.0, f32::NAN, 3.0],
            &[1.0, 2.0, 0.0, 3.0],
            Monoid::Min,
        );
        assert_eq!(ahead, [false, true, true, false]);
    }

    /// Against a held read: a later larger value, a later equal one, a later NaN, and any later
    /// value against a held NaN. Under `Max` the larger and the NaN take over.
    #[test]
    fn under_max_a_later_larger_value_or_nan_takes_over() {
        let takes = later_takes::harness::<TestRuntime, f32, Const<4>>(
            &[1.0, 2.0, 2.0, f32::NAN],
            &[0, 0, 0, 0],
            &[2.0, 2.0, f32::NAN, 3.0],
            &[1, 1, 1, 1],
            Monoid::Max,
        );
        assert_eq!(takes, [true, false, true, false]);
    }

    /// Against a held read: a later smaller value, a later equal one, a later NaN, and any later
    /// value against a held NaN. Under `Min` the smaller and the NaN take over.
    #[test]
    fn under_min_a_later_smaller_value_or_nan_takes_over() {
        let takes = later_takes::harness::<TestRuntime, f32, Const<4>>(
            &[2.0, 2.0, 2.0, f32::NAN],
            &[0, 0, 0, 0],
            &[1.0, 2.0, f32::NAN, 0.0],
            &[1, 1, 1, 1],
            Monoid::Min,
        );
        assert_eq!(takes, [true, false, true, false]);
    }

    /// The identity, which holds no read, is taken over by any valid read (even if the invalid
    /// slot carries a dirty payload), while an invalid later read never takes over.
    #[test]
    fn validity_beats_payload_in_later_takes() {
        let takes = later_takes::harness::<TestRuntime, f32, Const<4>>(
            &[f32::NEG_INFINITY, f32::NAN, -5.0, -5.0],
            &[u32::MAX, u32::MAX, 0, 0],
            &[f32::NEG_INFINITY, -5.0, f32::NAN, 100.0],
            &[0, 2, u32::MAX, u32::MAX],
            Monoid::Max,
        );
        assert_eq!(takes, [true, true, false, false]);
    }

    /// Equal numbers, two NaNs, a NaN against a number, and different numbers.
    #[test]
    fn same_value_is_equal_or_both_nan() {
        let same = same_value::harness::<TestRuntime, f32, Const<4>>(
            &[1.0, f32::NAN, f32::NAN, 2.0],
            &[1.0, f32::NAN, 0.0, 3.0],
        );
        assert_eq!(same, [true, true, false, false]);
    }

    #[cube(launch_unchecked)]
    fn combine_indexed_kernel<E: Numeric, N: Size>(
        a_val: &[E],
        a_idx: &[u32],
        b_val: &[E],
        b_idx: &[u32],
        out_val: &mut [E],
        out_idx: &mut [u32],
        #[comptime] monoid: Monoid,
        #[define(E)] _e: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        let lhs = Indexed::<E, N> {
            value: a_val.as_vectorized().with_vector_size::<N>()[i],
            index: a_idx.as_vectorized().with_vector_size::<N>()[i],
        };
        let rhs = Indexed::<E, N> {
            value: b_val.as_vectorized().with_vector_size::<N>()[i],
            index: b_idx.as_vectorized().with_vector_size::<N>()[i],
        };
        let c = Indexed::<E, N>::combine(lhs, rhs, monoid);
        out_val.as_vectorized_mut().with_vector_size_mut::<N>()[i] = c.value;
        out_idx.as_vectorized_mut().with_vector_size_mut::<N>()[i] = c.index;
    }

    #[cube(launch_unchecked)]
    fn across_plane_indexed_kernel<E: Numeric>(
        in_val: &[E],
        in_idx: &[u32],
        out_val: &mut [E],
        out_idx: &mut [u32],
        #[comptime] monoid: Monoid,
        #[define(E)] _e: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        let item = Indexed::<E, Const<1>>::from_scalars(in_val[i], in_idx[i]);
        let total = Indexed::<E, Const<1>>::across(item, UnitShare::Plane, monoid);
        out_val[i] = total.scalar_value();
        out_idx[i] = total.scalar_index();
    }

    #[test]
    fn wins_is_validity_aware_regardless_of_dirty_invalid_payload() {
        let client = cubecl_runtime::test_device().client();
        // Negative-only valid vs dirty 0.0/+inf/NaN invalid (Max), and positive-only valid vs
        // dirty -inf/NaN invalid (Min), plus signed zero tie-break.
        let a_val = [
            -5.0f32,
            0.0,
            f32::NAN,
            -0.0,
            5.0,
            f32::NEG_INFINITY,
            f32::NAN,
            0.0,
        ];
        let a_idx = [3u32, u32::MAX, u32::MAX, 0, 4, u32::MAX, u32::MAX, 0];
        let b_val = [0.0f32, -5.0, -5.0, 0.0, 0.0, 5.0, 5.0, -0.0];
        let b_idx = [u32::MAX, 3, 3, 1, u32::MAX, 4, 4, 1];

        for (monoid, want_val_bits, want_idx) in [
            (
                Monoid::Max,
                [
                    (-5.0f32).to_bits(),
                    (-5.0f32).to_bits(),
                    (-5.0f32).to_bits(),
                    (-0.0f32).to_bits(),
                    5.0f32.to_bits(),
                    5.0f32.to_bits(),
                    5.0f32.to_bits(),
                    0.0f32.to_bits(),
                ],
                [3u32, 3, 3, 0, 4, 4, 4, 0],
            ),
            (
                Monoid::Min,
                [
                    (-5.0f32).to_bits(),
                    (-5.0f32).to_bits(),
                    (-5.0f32).to_bits(),
                    (-0.0f32).to_bits(),
                    5.0f32.to_bits(),
                    5.0f32.to_bits(),
                    5.0f32.to_bits(),
                    0.0f32.to_bits(),
                ],
                [3u32, 3, 3, 0, 4, 4, 4, 0],
            ),
        ] {
            let av_h = client.create_from_slice(f32::as_bytes(&a_val));
            let ai_h = client.create_from_slice(u32::as_bytes(&a_idx));
            let bv_h = client.create_from_slice(f32::as_bytes(&b_val));
            let bi_h = client.create_from_slice(u32::as_bytes(&b_idx));
            let ov_h = client.empty(a_val.len() * 4);
            let oi_h = client.empty(a_idx.len() * 4);
            unsafe {
                combine_indexed_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(2),
                    4,
                    BufferArg::from_raw_parts(av_h, a_val.len()),
                    BufferArg::from_raw_parts(ai_h, a_idx.len()),
                    BufferArg::from_raw_parts(bv_h, b_val.len()),
                    BufferArg::from_raw_parts(bi_h, b_idx.len()),
                    BufferArg::from_raw_parts(ov_h.clone(), a_val.len()),
                    BufferArg::from_raw_parts(oi_h.clone(), a_idx.len()),
                    monoid,
                    ElemType::Float(FloatKind::F32),
                );
            }
            let ov = f32::from_bytes(&client.read_one_unchecked(ov_h)).to_vec();
            let oi = u32::from_bytes(&client.read_one_unchecked(oi_h)).to_vec();
            for k in 0..a_val.len() {
                assert_eq!(ov[k].to_bits(), want_val_bits[k], "{monoid:?} lane {k}");
                assert_eq!(oi[k], want_idx[k], "{monoid:?} lane {k}");
            }
        }
    }

    #[test]
    fn across_plane_preserves_signed_zero_bits_and_ignores_dirty_inactive_lanes() {
        let client = cubecl_runtime::test_device().client();
        let plane = client.properties().hardware.plane_size_max as usize;
        if plane < 4 {
            return;
        }
        // [-0.0 (idx 0), +0.0 (idx 1), inactive dirty NaN / +inf / 0.0 on rest]
        let mut vals = vec![f32::NAN; plane];
        let mut idxs = vec![u32::MAX; plane];
        vals[0] = -0.0;
        idxs[0] = 0;
        vals[1] = 0.0;
        idxs[1] = 1;
        vals[2] = -0.0;
        idxs[2] = 2;

        for monoid in [Monoid::Max, Monoid::Min] {
            let iv_h = client.create_from_slice(f32::as_bytes(&vals));
            let ii_h = client.create_from_slice(u32::as_bytes(&idxs));
            let ov_h = client.empty(plane * 4);
            let oi_h = client.empty(plane * 4);
            unsafe {
                across_plane_indexed_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    BufferArg::from_raw_parts(iv_h, plane),
                    BufferArg::from_raw_parts(ii_h, plane),
                    BufferArg::from_raw_parts(ov_h.clone(), plane),
                    BufferArg::from_raw_parts(oi_h.clone(), plane),
                    monoid,
                    ElemType::Float(FloatKind::F32),
                );
            }
            let ov = f32::from_bytes(&client.read_one_unchecked(ov_h)).to_vec();
            let oi = u32::from_bytes(&client.read_one_unchecked(oi_h)).to_vec();
            for lane in 0..plane {
                assert_eq!(
                    ov[lane].to_bits(),
                    (-0.0f32).to_bits(),
                    "{monoid:?} lane {lane}: expected -0.0"
                );
                assert_eq!(oi[lane], 0, "{monoid:?} lane {lane}");
            }
        }

        // Integer type-bound ragged row (all i8::MIN valid lanes + dirty i8::MAX invalid lanes)
        let mut iv = vec![i8::MAX; plane];
        let mut ii = vec![u32::MAX; plane];
        iv[0] = i8::MIN;
        ii[0] = 0;
        iv[1] = i8::MIN;
        ii[1] = 1;
        let iv_h = client.create_from_slice(i8::as_bytes(&iv));
        let ii_h = client.create_from_slice(u32::as_bytes(&ii));
        let ov_h = client.empty(plane);
        let oi_h = client.empty(plane * 4);
        unsafe {
            across_plane_indexed_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(plane as u32),
                BufferArg::from_raw_parts(iv_h, plane),
                BufferArg::from_raw_parts(ii_h, plane),
                BufferArg::from_raw_parts(ov_h.clone(), plane),
                BufferArg::from_raw_parts(oi_h.clone(), plane),
                Monoid::Max,
                ElemType::Int(IntKind::I8),
            );
        }
        let ov = i8::from_bytes(&client.read_one_unchecked(ov_h)).to_vec();
        let oi = u32::from_bytes(&client.read_one_unchecked(oi_h)).to_vec();
        assert_eq!(ov, vec![i8::MIN; plane]);
        assert_eq!(oi, vec![0u32; plane]);

        // Unsigned u8 ragged row (all 0 valid + dirty 255 invalid under Max, and all 255 valid +
        // dirty 0 invalid under Min)
        let mut uv = vec![255u8; plane];
        let mut ui = vec![u32::MAX; plane];
        uv[0] = 0;
        ui[0] = 5;
        let uv_h = client.create_from_slice(u8::as_bytes(&uv));
        let ui_h = client.create_from_slice(u32::as_bytes(&ui));
        let ov_h = client.empty(plane);
        let oi_h = client.empty(plane * 4);
        unsafe {
            across_plane_indexed_kernel::launch_unchecked(
                &client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(plane as u32),
                BufferArg::from_raw_parts(uv_h, plane),
                BufferArg::from_raw_parts(ui_h, plane),
                BufferArg::from_raw_parts(ov_h.clone(), plane),
                BufferArg::from_raw_parts(oi_h.clone(), plane),
                Monoid::Max,
                ElemType::UInt(UIntKind::U8),
            );
        }
        let ov = u8::from_bytes(&client.read_one_unchecked(ov_h)).to_vec();
        let oi = u32::from_bytes(&client.read_one_unchecked(oi_h)).to_vec();
        assert_eq!(ov, vec![0u8; plane]);
        assert_eq!(oi, vec![5u32; plane]);
    }
}
