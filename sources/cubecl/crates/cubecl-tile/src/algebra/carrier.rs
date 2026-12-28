//! What a [`Monoid`] combines: numbers, and the carriers built over them.

use cubecl::ir::dialect::bitwise::BitwiseXorOp;
use cubecl::ir::dialect::cmp::{FMaxNanOp, FMaxOp, FMinNanOp};
use cubecl::ir::dialect::general::ReinterpretCastOp;
use cubecl::ir::dialect::math::{IAddOp, IMulOp};
use cubecl::ir::interfaces::TypedExt;
use cubecl::ir::types::VectorType;
use cubecl::ir::{ElemType, IntKind};
use cubecl::prelude::*;
use pliron::builtin::types::{IntegerType, Signedness};
use pliron::context::Context;
use pliron::r#type::{TypeHandle, Typed};

use super::monoid::Monoid;
use super::unit_share::UnitShare;

/// A value a [`Monoid`] combines, and how each monoid combines it. A monoid is a carrier, an
/// operation and an identity, so the carrier says what each monoid it has does on it.
///
/// # Assumptions
///
/// Every monoid passed is one the carrier combines under: all five integer monoids (excluding
/// float-only `FMax`) for integers and their vectors, and all five non-bitwise monoids (`Sum`,
/// `Prod`, `Max`, `FMax`, `Min`) for floats; `Max` and `Min` for [`Indexed`](crate::Indexed),
/// [`TopK`](crate::TopK) and [`TopValues`](crate::TopValues).
///
/// # Panics
///
/// An implementation may panic as the kernel expands where that Assumption is broken.
#[cube]
pub trait Carrier: CubeType + Sized {
    /// `lhs ∗ rhs` under `monoid`.
    fn combine(lhs: Self, rhs: Self, #[comptime] monoid: Monoid) -> Self;

    /// The value `monoid` leaves every other value unchanged with.
    fn identity(#[comptime] monoid: Monoid) -> Self;

    /// The partials of one cell, held as `share` says, combined under `monoid`, the total left on
    /// every holder.
    fn across(value: Self, #[comptime] share: UnitShare, #[comptime] monoid: Monoid) -> Self;
}

/// Numbers and their vectors, pointwise. On floats, `Max` and `Min` keep NaN, from `-inf` and
/// `+inf` ([`Monoid`]). On signed integers, `Sum` and `Prod` wrap modulo `2^width` through
/// same-width unsigned reinterpretation so no reduction stage relies on signed C++ overflow UB.
#[cube]
impl<T> Carrier for T
where
    T: CubePrimitive<Scalar: Numeric>
        + Cast
        + CubePartialOrd
        + CubeAdd
        + CubeMul
        + core::ops::Add<T, Output = T>
        + core::ops::Mul<T, Output = T>,
{
    fn combine(lhs: T, rhs: T, #[comptime] monoid: Monoid) -> T {
        match monoid {
            Monoid::Sum => wrapping_add::<T>(lhs, rhs),
            Monoid::Prod => wrapping_mul::<T>(lhs, rhs),
            Monoid::Max => larger::<T>(lhs, rhs),
            Monoid::FMax => fmax_ignoring_nan::<T>(lhs, rhs),
            Monoid::Min => smaller::<T>(lhs, rhs),
            Monoid::BitXor => bitwise_xor::<T>(lhs, rhs),
        }
    }

    fn identity(#[comptime] monoid: Monoid) -> T {
        T::cast_from(Monoid::identity::<T::Scalar>(monoid))
    }

    fn across(value: T, #[comptime] share: UnitShare, #[comptime] monoid: Monoid) -> T {
        match share {
            UnitShare::Repeated | UnitShare::Whole => value,
            UnitShare::Plane => match monoid {
                Monoid::Sum => {
                    let elem = elem_type_of::<T>();
                    if comptime!(matches!(elem, ElemType::Int(_))) {
                        across_plane_butterfly::<T>(value, Monoid::Sum)
                    } else {
                        plane_sum(value)
                    }
                }
                Monoid::Prod => {
                    let elem = elem_type_of::<T>();
                    if comptime!(matches!(elem, ElemType::Int(_))) {
                        across_plane_butterfly::<T>(value, Monoid::Prod)
                    } else {
                        plane_prod(value)
                    }
                }
                Monoid::Max => plane_keeping_nan::<T>(value, plane_max(value), monoid),
                Monoid::FMax => {
                    let elem = elem_type_of::<T>();
                    comptime!(assert!(
                        elem.is_float(),
                        "Monoid::FMax requires a floating-point element type, got {elem:?}"
                    ));
                    plane_max(value)
                }
                Monoid::Min => plane_keeping_nan::<T>(value, plane_min(value), monoid),
                Monoid::BitXor => across_plane_butterfly::<T>(value, Monoid::BitXor),
            },
            UnitShare::Group { unit_bits } => across_group::<T>(value, unit_bits, monoid),
        }
    }
}

/// Same-width unsigned scalar or vector IR type matching signed integer `elem` and vector shape
/// of `ty`.
fn same_width_unsigned_type(ctx: &Context, ty: TypeHandle, elem: ElemType) -> TypeHandle {
    let width = match elem {
        ElemType::Int(IntKind::I8) => 8,
        ElemType::Int(IntKind::I16) => 16,
        ElemType::Int(IntKind::I32) => 32,
        ElemType::Int(IntKind::I64) => 64,
        other => panic!("same_width_unsigned_type expects signed integer, got {other:?}"),
    };
    let unsigned_scalar: TypeHandle = IntegerType::get(ctx, width, Signedness::Unsigned).into();
    if ty.is_vector(ctx) {
        VectorType::get(ctx, unsigned_scalar, ty.vector_size(ctx)).into()
    } else {
        unsigned_scalar
    }
}

/// Modular two's-complement addition for signed integers (reinterpreting through the same-width
/// unsigned type so C++/CUDA codegen never relies on signed overflow UB), and standard `+` for
/// unsigned integers and floats.
#[cube]
pub fn wrapping_add<T: CubePrimitive + CubeAdd + core::ops::Add<T, Output = T>>(
    lhs: T,
    rhs: T,
) -> T {
    let elem = elem_type_of::<T>();
    if comptime!(matches!(elem, ElemType::Int(_))) {
        intrinsic!(|scope| {
            let (lhs, rhs) = (lhs.read_value(scope), rhs.read_value(scope));
            let ty = lhs.get_type(scope.ctx());
            let unsigned_ty = same_width_unsigned_type(scope.ctx(), ty, elem);
            let u_lhs = scope.register_with_result(&ReinterpretCastOp::new(
                scope.ctx_mut(),
                unsigned_ty,
                lhs,
            ));
            let u_rhs = scope.register_with_result(&ReinterpretCastOp::new(
                scope.ctx_mut(),
                unsigned_ty,
                rhs,
            ));
            let u_sum = scope.register_with_result(&IAddOp::new(scope.ctx_mut(), u_lhs, u_rhs));
            let out =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), ty, u_sum));
            out.into()
        })
    } else {
        lhs + rhs
    }
}

/// Modular two's-complement multiplication for signed integers (reinterpreting through the
/// same-width unsigned type so C++/CUDA codegen never relies on signed overflow UB), and standard
/// `*` for unsigned integers and floats.
#[cube]
pub fn wrapping_mul<T: CubePrimitive + CubeMul + core::ops::Mul<T, Output = T>>(
    lhs: T,
    rhs: T,
) -> T {
    let elem = elem_type_of::<T>();
    if comptime!(matches!(elem, ElemType::Int(_))) {
        intrinsic!(|scope| {
            let (lhs, rhs) = (lhs.read_value(scope), rhs.read_value(scope));
            let ty = lhs.get_type(scope.ctx());
            let unsigned_ty = same_width_unsigned_type(scope.ctx(), ty, elem);
            let u_lhs = scope.register_with_result(&ReinterpretCastOp::new(
                scope.ctx_mut(),
                unsigned_ty,
                lhs,
            ));
            let u_rhs = scope.register_with_result(&ReinterpretCastOp::new(
                scope.ctx_mut(),
                unsigned_ty,
                rhs,
            ));
            let u_prod = scope.register_with_result(&IMulOp::new(scope.ctx_mut(), u_lhs, u_rhs));
            let out =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), ty, u_prod));
            out.into()
        })
    } else {
        lhs * rhs
    }
}

/// Pointwise bitwise XOR for integer carriers. Refuses floating-point types at kernel expansion.
#[cube]
pub fn bitwise_xor<T: CubePrimitive>(lhs: T, rhs: T) -> T {
    let elem = elem_type_of::<T>();
    comptime!(assert!(
        !elem.is_float(),
        "Monoid::BitXor requires an integer element type, got {elem:?}"
    ));
    intrinsic!(|scope| {
        let (lhs, rhs) = (lhs.read_value(scope), rhs.read_value(scope));
        let op = BitwiseXorOp::new(scope.ctx_mut(), lhs, rhs);
        scope.register_with_result(&op).into()
    })
}

/// Full-plane descending butterfly XOR reduction via [`Monoid::combine`], used for signed integer
/// modular `Sum`/`Prod` (avoiding signed C++ `+`/`*` in `plane_sum`/`plane_prod` polyfills) and
/// for `Monoid::BitXor`.
#[cube]
fn across_plane_butterfly<T: Carrier + CubePrimitive>(value: T, #[comptime] monoid: Monoid) -> T {
    let hardware = comptime::hardware_properties().comptime();
    if comptime!(
        hardware.plane_size_min == hardware.plane_size_max
            && hardware.plane_size_min.is_power_of_two()
    ) {
        let unit_bits = comptime!((hardware.plane_size_min as usize) - 1);
        across_group::<T>(value, unit_bits, monoid)
    } else {
        let mut total = value;
        let mut offset = PLANE_DIM / 2u32;
        while offset > 0u32 {
            total = monoid.combine::<T>(total, plane_shuffle_xor(total, offset));
            offset /= 2u32;
        }
        total
    }
}

/// `ordered`, the plane's max or min of `value` as the plane instruction gives it, with a NaN put
/// back where any unit held one: the instruction drops NaN, the monoid keeps it.
///
/// Each unit sends `-inf` under `Max` (`+inf` under `Min`), or NaN where it holds one: its value
/// pushed past that infinity and back, which only a NaN survives. The plane sums them, which keeps
/// NaN, so the sum is that infinity or NaN; and combining `ordered` with it leaves `ordered`,
/// infinities and zeros of either sign included, or gives NaN. Integers hold no NaN.
#[cube]
fn plane_keeping_nan<T: CubePrimitive<Scalar: Numeric> + Cast + Carrier>(
    value: T,
    ordered: T,
    #[comptime] monoid: Monoid,
) -> T {
    let elem = elem_type_of::<T>();
    if comptime!(elem.is_float()) {
        plane_nan_put_back::<T>(value, ordered, monoid)
    } else {
        ordered
    }
}

/// [`plane_keeping_nan`] on a float carrier.
#[cube]
fn plane_nan_put_back<T: CubePrimitive<Scalar: Numeric> + Cast + Carrier>(
    value: T,
    ordered: T,
    #[comptime] monoid: Monoid,
) -> T {
    let far = match monoid {
        Monoid::Max => T::cast_from(f32::NEG_INFINITY),
        _ => T::cast_from(f32::INFINITY),
    };
    let nan_or_far = match monoid {
        Monoid::Max => max_keeping_nan::<T>(min_keeping_nan::<T>(value, far), far),
        _ => min_keeping_nan::<T>(max_keeping_nan::<T>(value, far), far),
    };
    monoid.combine::<T>(ordered, plane_sum(nan_or_far))
}

/// The larger of `lhs` and `rhs`, NaN kept on floats.
#[cube]
fn larger<T: CubePrimitive + CubePartialOrd>(lhs: T, rhs: T) -> T {
    let elem = elem_type_of::<T>();
    if comptime!(elem.is_float()) {
        max_keeping_nan::<T>(lhs, rhs)
    } else {
        max(lhs, rhs)
    }
}

/// The smaller of `lhs` and `rhs`, NaN kept on floats.
#[cube]
fn smaller<T: CubePrimitive + CubePartialOrd>(lhs: T, rhs: T) -> T {
    let elem = elem_type_of::<T>();
    if comptime!(elem.is_float()) {
        min_keeping_nan::<T>(lhs, rhs)
    } else {
        min(lhs, rhs)
    }
}

/// `value` combined under `monoid` across the units whose index differs only in `unit_bits`, by
/// one shuffle for each bit, ordered from highest bit to lowest.
///
/// Descending XOR order (`half, half/2, ..., 1`) folds any heavier active prefix onto the
/// lighter/empty tail at the first step so partial sums stay balanced on partial-tail rows
/// (matching standard butterfly reductions such as Triton/CUB).
#[cube]
fn across_group<T: Carrier + CubePrimitive>(
    value: T,
    #[comptime] unit_bits: usize,
    #[comptime] monoid: Monoid,
) -> T {
    let mut total = value;
    let width = comptime!(usize::BITS - unit_bits.leading_zeros());
    #[unroll]
    for step in 0..width {
        let bit = comptime!(width - 1 - step);
        if unit_bits & (1 << bit) != 0 {
            total = monoid.combine::<T>(total, plane_shuffle_xor(total, 1u32 << bit));
        }
    }
    total
}

/// The larger of two float carriers, NaN on either side kept. Any float carrier, so a carrier
/// whose element is known only at expansion can call it; `cubecl`'s own `max_nan` asks the type
/// for a float element.
#[cube]
pub fn max_keeping_nan<T: CubePrimitive>(lhs: T, rhs: T) -> T {
    intrinsic!(|scope| {
        let (lhs, rhs) = (lhs.read_value(scope), rhs.read_value(scope));
        let op = FMaxNanOp::new(scope.ctx_mut(), lhs, rhs);
        scope.register_with_result(&op).into()
    })
}

/// Non-NaN-propagating floating-point maximum (IEEE `maxNum` / CUDA `fmaxf`/`fmax`), whose exact
/// two-sided algebraic identity is `NaN`. Refuses non-floating-point carriers at expansion.
#[cube]
pub fn fmax_ignoring_nan<T: CubePrimitive>(lhs: T, rhs: T) -> T {
    let elem = elem_type_of::<T>();
    comptime!(assert!(
        elem.is_float(),
        "Monoid::FMax requires a floating-point element type, got {elem:?}"
    ));
    intrinsic!(|scope| {
        let (lhs, rhs) = (lhs.read_value(scope), rhs.read_value(scope));
        let op = FMaxOp::new(scope.ctx_mut(), lhs, rhs);
        scope.register_with_result(&op).into()
    })
}

/// The smaller of two float carriers, NaN on either side kept ([`max_keeping_nan`]).
#[cube]
pub fn min_keeping_nan<T: CubePrimitive>(lhs: T, rhs: T) -> T {
    intrinsic!(|scope| {
        let (lhs, rhs) = (lhs.read_value(scope), rhs.read_value(scope));
        let op = FMinNanOp::new(scope.ctx_mut(), lhs, rhs);
        scope.register_with_result(&op).into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_dev;
    use cubecl::ir::{ElemType, IntKind, UIntKind};

    #[cube(launch_unchecked)]
    fn plane_monoid_kernel<E: Numeric, N: Size>(
        input: &[E],
        out: &mut [E],
        #[comptime] monoid: Monoid,
        #[define(E)] _e: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        let v = input.as_vectorized().with_vector_size::<N>()[i];
        let lane_folded = Monoid::reduce::<E, N>(v, N::value(), monoid);
        let plane_total = E::across(lane_folded, UnitShare::Plane, monoid);
        out[i] = plane_total;
    }

    #[test]
    fn signed_wrapping_sum_prod_and_bitxor_across_all_int_widths() {
        let client = cubecl_dev::test_device().client();
        let plane = client.properties().hardware.plane_size_max as usize;
        if plane < 4 {
            return;
        }
        let n = plane * 4;

        // i8: overflowing signed sum, prod, and bitxor across vector fold + plane butterfly
        let i8_vals: Vec<i8> = (0..n)
            .map(|i| match i % 4 {
                0 => i8::MAX,
                1 => i8::MIN,
                2 => 97,
                _ => -73,
            })
            .collect();
        let want_i8_sum = i8_vals.iter().copied().fold(0i8, i8::wrapping_add);
        let want_i8_prod = i8_vals.iter().copied().fold(1i8, i8::wrapping_mul);
        let want_i8_xor = i8_vals.iter().copied().fold(0i8, |a, b| a ^ b);
        for (monoid, want) in [
            (Monoid::Sum, want_i8_sum),
            (Monoid::Prod, want_i8_prod),
            (Monoid::BitXor, want_i8_xor),
        ] {
            let in_h = client.create_from_slice(i8::as_bytes(&i8_vals));
            let out_h = client.empty(plane);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    4,
                    BufferArg::from_raw_parts(in_h, n),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    monoid,
                    ElemType::Int(IntKind::I8),
                );
            }
            let got = i8::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want; plane], "i8 {monoid:?}");
        }

        // i16: overflowing signed sum, prod, and bitxor
        let i16_vals: Vec<i16> = (0..n)
            .map(|i| match i % 4 {
                0 => i16::MAX,
                1 => i16::MIN,
                2 => 23_451,
                _ => -19_123,
            })
            .collect();
        for (monoid, want) in [
            (
                Monoid::Sum,
                i16_vals.iter().copied().fold(0i16, i16::wrapping_add),
            ),
            (
                Monoid::Prod,
                i16_vals.iter().copied().fold(1i16, i16::wrapping_mul),
            ),
            (
                Monoid::BitXor,
                i16_vals.iter().copied().fold(0i16, |a, b| a ^ b),
            ),
        ] {
            let in_h = client.create_from_slice(i16::as_bytes(&i16_vals));
            let out_h = client.empty(plane * 2);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    4,
                    BufferArg::from_raw_parts(in_h, n),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    monoid,
                    ElemType::Int(IntKind::I16),
                );
            }
            let got = i16::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want; plane], "i16 {monoid:?}");
        }

        // i32: overflowing signed sum, prod, and bitxor
        let i32_vals: Vec<i32> = (0..n)
            .map(|i| match i % 4 {
                0 => i32::MAX,
                1 => i32::MIN,
                2 => 1_000_000_007,
                _ => -777_777_777,
            })
            .collect();
        for (monoid, want) in [
            (
                Monoid::Sum,
                i32_vals.iter().copied().fold(0i32, i32::wrapping_add),
            ),
            (
                Monoid::Prod,
                i32_vals.iter().copied().fold(1i32, i32::wrapping_mul),
            ),
            (
                Monoid::BitXor,
                i32_vals.iter().copied().fold(0i32, |a, b| a ^ b),
            ),
        ] {
            let in_h = client.create_from_slice(i32::as_bytes(&i32_vals));
            let out_h = client.empty(plane * 4);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    4,
                    BufferArg::from_raw_parts(in_h, n),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    monoid,
                    ElemType::Int(IntKind::I32),
                );
            }
            let got = i32::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want; plane], "i32 {monoid:?}");
        }

        // i64: overflowing signed sum, prod, and bitxor (N = 2 = 16 bytes)
        let n64 = plane * 2;
        let i64_vals: Vec<i64> = (0..n64)
            .map(|i| match i % 4 {
                0 => i64::MAX,
                1 => i64::MIN,
                2 => 3_000_000_000_000_000_019,
                _ => -5_000_000_000_000_000_023,
            })
            .collect();
        for (monoid, want) in [
            (
                Monoid::Sum,
                i64_vals.iter().copied().fold(0i64, i64::wrapping_add),
            ),
            (
                Monoid::Prod,
                i64_vals.iter().copied().fold(1i64, i64::wrapping_mul),
            ),
            (
                Monoid::BitXor,
                i64_vals.iter().copied().fold(0i64, |a, b| a ^ b),
            ),
        ] {
            let in_h = client.create_from_slice(i64::as_bytes(&i64_vals));
            let out_h = client.empty(plane * 8);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    2,
                    BufferArg::from_raw_parts(in_h, n64),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    monoid,
                    ElemType::Int(IntKind::I64),
                );
            }
            let got = i64::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want; plane], "i64 {monoid:?}");
        }

        // u8: wrapping sum, prod, and bitxor
        let u8_vals: Vec<u8> = (0..n).map(|i| ((i * 53 + 17) & 0xff) as u8).collect();
        for (monoid, want) in [
            (
                Monoid::Sum,
                u8_vals.iter().copied().fold(0u8, u8::wrapping_add),
            ),
            (
                Monoid::Prod,
                u8_vals.iter().copied().fold(1u8, u8::wrapping_mul),
            ),
            (
                Monoid::BitXor,
                u8_vals.iter().copied().fold(0u8, |a, b| a ^ b),
            ),
        ] {
            let in_h = client.create_from_slice(u8::as_bytes(&u8_vals));
            let out_h = client.empty(plane);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    4,
                    BufferArg::from_raw_parts(in_h, n),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    monoid,
                    ElemType::UInt(UIntKind::U8),
                );
            }
            let got = u8::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want; plane], "u8 {monoid:?}");
        }

        // Odd-only overflowing modular products (guaranteed nonzero mod 2^N, non-periodic across
        // lanes so omitted or prematurely zeroed factors cannot be masked by absorbing zero).
        {
            let i8_odd: Vec<i8> = (0..n)
                .map(|i| {
                    let v = (((i * 37 + 13) & 0xff) as u8 | 1) as i8;
                    if i % 3 == 0 { v.wrapping_neg() } else { v }
                })
                .collect();
            let want_i8 = i8_odd.iter().copied().fold(1i8, i8::wrapping_mul);
            assert_ne!(want_i8, 0, "odd i8 product must be nonzero");
            let in_h = client.create_from_slice(i8::as_bytes(&i8_odd));
            let out_h = client.empty(plane);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    4,
                    BufferArg::from_raw_parts(in_h, n),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    Monoid::Prod,
                    ElemType::Int(IntKind::I8),
                );
            }
            let got = i8::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want_i8; plane], "i8 odd nonzero wrapping Prod");

            let i16_odd: Vec<i16> = (0..n)
                .map(|i| {
                    let v = (((i * 19_123 + 7_331) & 0xffff) as u16 | 1) as i16;
                    if i % 3 == 1 { v.wrapping_neg() } else { v }
                })
                .collect();
            let want_i16 = i16_odd.iter().copied().fold(1i16, i16::wrapping_mul);
            assert_ne!(want_i16, 0, "odd i16 product must be nonzero");
            let in_h = client.create_from_slice(i16::as_bytes(&i16_odd));
            let out_h = client.empty(plane * 2);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    4,
                    BufferArg::from_raw_parts(in_h, n),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    Monoid::Prod,
                    ElemType::Int(IntKind::I16),
                );
            }
            let got = i16::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want_i16; plane], "i16 odd nonzero wrapping Prod");

            let i32_odd: Vec<i32> = (0..n)
                .map(|i| {
                    let v =
                        (((i as u32).wrapping_mul(1_000_000_007).wrapping_add(777_777)) | 1) as i32;
                    if i % 2 == 1 { v.wrapping_neg() } else { v }
                })
                .collect();
            let want_i32 = i32_odd.iter().copied().fold(1i32, i32::wrapping_mul);
            assert_ne!(want_i32, 0, "odd i32 product must be nonzero");
            let in_h = client.create_from_slice(i32::as_bytes(&i32_odd));
            let out_h = client.empty(plane * 4);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    4,
                    BufferArg::from_raw_parts(in_h, n),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    Monoid::Prod,
                    ElemType::Int(IntKind::I32),
                );
            }
            let got = i32::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want_i32; plane], "i32 odd nonzero wrapping Prod");

            let i64_odd: Vec<i64> = (0..n64)
                .map(|i| {
                    let v = (((i as u64)
                        .wrapping_mul(3_000_000_000_000_000_019)
                        .wrapping_add(5_000_000_000_000_000_023))
                        | 1) as i64;
                    if i % 2 == 0 { v.wrapping_neg() } else { v }
                })
                .collect();
            let want_i64 = i64_odd.iter().copied().fold(1i64, i64::wrapping_mul);
            assert_ne!(want_i64, 0, "odd i64 product must be nonzero");
            let in_h = client.create_from_slice(i64::as_bytes(&i64_odd));
            let out_h = client.empty(plane * 8);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    2,
                    BufferArg::from_raw_parts(in_h, n64),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    Monoid::Prod,
                    ElemType::Int(IntKind::I64),
                );
            }
            let got = i64::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want_i64; plane], "i64 odd nonzero wrapping Prod");

            let u8_odd: Vec<u8> = (0..n).map(|i| (((i * 53 + 17) & 0xff) as u8) | 1).collect();
            let want_u8 = u8_odd.iter().copied().fold(1u8, u8::wrapping_mul);
            assert_ne!(want_u8, 0, "odd u8 product must be nonzero");
            let in_h = client.create_from_slice(u8::as_bytes(&u8_odd));
            let out_h = client.empty(plane);
            unsafe {
                plane_monoid_kernel::launch_unchecked(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(plane as u32),
                    4,
                    BufferArg::from_raw_parts(in_h, n),
                    BufferArg::from_raw_parts(out_h.clone(), plane),
                    Monoid::Prod,
                    ElemType::UInt(UIntKind::U8),
                );
            }
            let got = u8::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
            assert_eq!(got, vec![want_u8; plane], "u8 odd nonzero wrapping Prod");
        }
    }

    #[cube(launch_unchecked)]
    fn ragged_fmax_kernel<E: Numeric>(
        input: &[E],
        out: &mut [E],
        len: usize,
        #[define(E)] _e: ElemType,
    ) {
        let lane = UNIT_POS_X as usize;
        let stride = CUBE_DIM_X as usize;
        let mut acc = Monoid::identity::<E>(Monoid::FMax);
        let mut idx = lane;
        while idx < len {
            acc = Monoid::FMax.combine::<E>(acc, input[idx]);
            idx += stride;
        }
        let plane_total = E::across(acc, UnitShare::Plane, Monoid::FMax);
        out[lane] = plane_total;
    }

    #[test]
    fn fmax_monoid_nan_identity_and_specials() {
        let client = cubecl_dev::test_device().client();
        let plane = client.properties().hardware.plane_size_max as usize;
        if plane < 4 {
            return;
        }
        use cubecl::ir::FloatKind;

        for len in [1usize, 8, 13, 37] {
            // f32 cases: all_nan, single_nan_with_finite, all_neg_inf, all_neg_zero, neg_pos_zero
            let cases_f32: [(&str, Vec<f32>, Option<u32>); 5] = [
                ("all_nan", vec![f32::NAN; len], None),
                (
                    "one_nan_finite",
                    (0..len)
                        .map(|i| {
                            if i == 0 {
                                f32::NAN
                            } else {
                                -3.5 + i as f32 * 0.25
                            }
                        })
                        .collect(),
                    if len == 1 {
                        None
                    } else {
                        Some((-3.5 + (len - 1) as f32 * 0.25).to_bits())
                    },
                ),
                (
                    "all_ninf",
                    vec![f32::NEG_INFINITY; len],
                    Some(f32::NEG_INFINITY.to_bits()),
                ),
                (
                    "all_neg_zero",
                    vec![-0.0f32; len],
                    Some((-0.0f32).to_bits()),
                ),
                (
                    "neg_pos_zero",
                    (0..len)
                        .map(|i| if i + 1 == len { 0.0f32 } else { -0.0f32 })
                        .collect(),
                    Some(0.0f32.to_bits()),
                ),
            ];
            for (name, data, want_bits) in cases_f32 {
                let in_h = client.create_from_slice(f32::as_bytes(&data));
                let out_h = client.empty(plane * 4);
                unsafe {
                    ragged_fmax_kernel::launch_unchecked(
                        &client,
                        CubeCount::new_1d(1),
                        CubeDim::new_1d(plane as u32),
                        BufferArg::from_raw_parts(in_h, len),
                        BufferArg::from_raw_parts(out_h.clone(), plane),
                        len,
                        ElemType::Float(FloatKind::F32),
                    );
                }
                let got = f32::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                for (lane, &v) in got.iter().enumerate() {
                    match want_bits {
                        None => assert!(v.is_nan(), "f32 len={len} {name} lane={lane}: got {v:?}"),
                        Some(bits) => assert_eq!(
                            v.to_bits(),
                            bits,
                            "f32 len={len} {name} lane={lane}: got {v:?} (0x{:08x}), want 0x{:08x}",
                            v.to_bits(),
                            bits
                        ),
                    }
                }
            }

            // f64 cases
            let cases_f64: [(&str, Vec<f64>, Option<u64>); 5] = [
                ("all_nan", vec![f64::NAN; len], None),
                (
                    "one_nan_finite",
                    (0..len)
                        .map(|i| {
                            if i == 0 {
                                f64::NAN
                            } else {
                                -3.5 + i as f64 * 0.25
                            }
                        })
                        .collect(),
                    if len == 1 {
                        None
                    } else {
                        Some((-3.5 + (len - 1) as f64 * 0.25).to_bits())
                    },
                ),
                (
                    "all_ninf",
                    vec![f64::NEG_INFINITY; len],
                    Some(f64::NEG_INFINITY.to_bits()),
                ),
                (
                    "all_neg_zero",
                    vec![-0.0f64; len],
                    Some((-0.0f64).to_bits()),
                ),
                (
                    "neg_pos_zero",
                    (0..len)
                        .map(|i| if i + 1 == len { 0.0f64 } else { -0.0f64 })
                        .collect(),
                    Some(0.0f64.to_bits()),
                ),
            ];
            for (name, data, want_bits) in cases_f64 {
                let in_h = client.create_from_slice(f64::as_bytes(&data));
                let out_h = client.empty(plane * 8);
                unsafe {
                    ragged_fmax_kernel::launch_unchecked(
                        &client,
                        CubeCount::new_1d(1),
                        CubeDim::new_1d(plane as u32),
                        BufferArg::from_raw_parts(in_h, len),
                        BufferArg::from_raw_parts(out_h.clone(), plane),
                        len,
                        ElemType::Float(FloatKind::F64),
                    );
                }
                let got = f64::from_bytes(&client.read_one_unchecked(out_h)).to_vec();
                for (lane, &v) in got.iter().enumerate() {
                    match want_bits {
                        None => assert!(v.is_nan(), "f64 len={len} {name} lane={lane}: got {v:?}"),
                        Some(bits) => assert_eq!(
                            v.to_bits(),
                            bits,
                            "f64 len={len} {name} lane={lane}: got {v:?} (0x{:016x}), want 0x{:016x}",
                            v.to_bits(),
                            bits
                        ),
                    }
                }
            }
        }
    }
}
