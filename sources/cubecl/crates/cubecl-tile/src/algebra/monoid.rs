//! An identity and an associative operation.

use cubecl::prelude::*;

use super::carrier::Carrier;
use crate::comptime_only;

/// An identity and an associative operation, used by everything that merges values.
///
/// On floats, `Max` and `Min` keep NaN: a NaN on either side is the result, as `max(NaN, x)` is
/// in a reduction that must not hide one. Their identities are `-inf` and `+inf`, so a run of
/// `-inf` stays `-inf` under `Max`, where the lowest finite value would replace it. On integers
/// they are the plain order, with the type's bounds as identities.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Monoid {
    /// `acc + val`, identity `0`.
    Sum,
    /// `acc * val`, identity `1`.
    Prod,
    /// `max(acc, val)`, NaN kept; identity `-inf` on floats, the lowest value on integers.
    Max,
    /// `fmax(acc, val)` on floats, non-NaN preferred (IEEE `maxNum`); identity `NaN`.
    FMax,
    /// `min(acc, val)`, NaN kept; identity `+inf` on floats, the highest value on integers.
    Min,
    /// `acc ^ val` on integers, identity `0`.
    BitXor,
}

#[cube]
impl Monoid {
    /// This monoid's identity element; a masked read past an operand's extent must return it.
    pub fn identity<E: Numeric>(#[comptime] monoid: Monoid) -> E {
        match monoid {
            Monoid::Sum => E::from_int(0),
            Monoid::Prod => E::from_int(1),
            Monoid::Max => lowest::<E>(),
            Monoid::FMax => {
                let elem = elem_type_of::<E>();
                comptime!(assert!(
                    elem.is_float(),
                    "Monoid::FMax requires a floating-point element type, got {elem:?}"
                ));
                E::cast_from(f32::NAN)
            }
            Monoid::Min => highest::<E>(),
            Monoid::BitXor => {
                let elem = elem_type_of::<E>();
                comptime!(assert!(
                    !elem.is_float(),
                    "Monoid::BitXor requires an integer element type, got {elem:?}"
                ));
                E::from_int(0)
            }
        }
    }

    /// A vector's first `width` components combined into one value using a
    /// balanced pairwise binary tree.
    pub fn reduce<E: Numeric, N: Size>(
        v: Vector<E, N>,
        #[comptime] width: usize,
        #[comptime] monoid: Monoid,
    ) -> E {
        if comptime!(width == 0) {
            Monoid::identity::<E>(monoid)
        } else {
            reduce_tree::<E, N>(v, 0usize, width, monoid)
        }
    }
}

/// Balanced pairwise binary-tree reduction over `v[lo..hi]` (`lo < hi`).
#[cube]
fn reduce_tree<E: Numeric, N: Size>(
    v: Vector<E, N>,
    #[comptime] lo: usize,
    #[comptime] hi: usize,
    #[comptime] monoid: Monoid,
) -> E {
    if comptime!(hi - lo == 1) {
        v.extract(lo)
    } else {
        let mid = comptime!(lo + (hi - lo) / 2);
        let left = reduce_tree::<E, N>(v, lo, mid, monoid);
        let right = reduce_tree::<E, N>(v, mid, hi, monoid);
        monoid.combine::<E>(left, right)
    }
}

/// The lowest value of `E`: `-inf` on floats, the lowest value on integers.
#[cube]
fn lowest<E: Numeric>() -> E {
    let elem = elem_type_of::<E>();
    if comptime!(elem.is_float()) {
        E::cast_from(f32::NEG_INFINITY)
    } else {
        E::min_value()
    }
}

/// The highest value of `E`: `+inf` on floats, the highest value on integers.
#[cube]
fn highest<E: Numeric>() -> E {
    let elem = elem_type_of::<E>();
    if comptime!(elem.is_float()) {
        E::cast_from(f32::INFINITY)
    } else {
        E::max_value()
    }
}

// Written by hand: a comptime-only type has no `{Name}Expand` for `#[cube]` to target.
impl Monoid {
    /// `lhs` and `rhs` combined under this monoid, as the carrier's [`Carrier::combine`] does.
    pub fn combine<T: Carrier>(self, lhs: T, rhs: T) -> T {
        T::combine(lhs, rhs, self)
    }

    pub fn __expand_combine_method<T: Carrier>(
        self,
        scope: &Scope,
        lhs: T::ExpandType,
        rhs: T::ExpandType,
    ) -> T::ExpandType {
        T::__expand_combine(scope, lhs, rhs, self)
    }
}

comptime_only!(Monoid);
