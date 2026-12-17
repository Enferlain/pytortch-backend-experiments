use crate::EnumSetType;
use cubecl_common::{e4m3, e5m2, ue8m0};
use pliron::{context::Context, derive::format, r#type::TypeHandle};

use crate::types::scalar::{Float8E4M3Type, Float8E5M2Type, Float8E8M0Type};

/// Bit mask of the seven magnitude bits of an fp8 code.
const FP8_MAGNITUDE_MASK: u32 = 0x7F;
const F32_MANTISSA_BITS: u32 = f32::MANTISSA_DIGITS - 1;
const F32_MANTISSA_MASK: u32 = (1 << F32_MANTISSA_BITS) - 1;
const F32_MAGNITUDE_MASK: u32 = u32::MAX >> 1;
const F32_EXPONENT_BIAS: u32 = (f32::MAX_EXP - 1) as u32;
const F32_INFINITY_BITS: u32 = f32::INFINITY.to_bits();
const F32_CANONICAL_QNAN_BITS: u32 = 0x7FC0_0000;
/// Exact midpoint between `e5m2::MAX` (`57344.0`, `0x7b`, odd) and `65536.0` (`0x7c`, even).
/// Under RTNE with `OverflowToInf`, magnitudes `>= 61440.0` (`0x4770_0000`) overflow to `±inf`.
pub const E5M2_OVERFLOW_TO_INF_THRESHOLD_BITS: u32 = 0x4770_0000;

/// Explicit overflow/conversion policy for [`crate::dialect::general::FpCastOp`].
#[format]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatOverflowPolicy {
    /// Finite overflow and `±inf` saturate to `±max_finite`.
    SaturateFinite,
    /// Finite overflow and `±inf` produce `±inf`.
    OverflowToInf,
    /// Decode from an FP8 format to a non-FP8 target where no FP8 encoding overflow policy
    /// applies: the FP8 input is first decoded to an `f32` intermediate preserving `±inf` (never
    /// clamping decoded infinities). For `f32` destinations that value is returned directly; for
    /// other non-FP8 destinations (`f16`, `bf16`, integers, `bool`), the `f32 -> dst` step
    /// delegates to ordinary [`crate::dialect::general::CastOp`] semantics (framework-specific
    /// exceptional float-to-integer/bool policies remain separate in the frontend).
    DecodePreserve,
}

/// The 8-bit float formats, described by the field constants their host codecs publish.
///
/// [`Fp8Format::UE8M0`] is the odd one: it carries no sign and no mantissa, so it is a bare
/// exponent rather than an IEEE-style minifloat. It belongs here anyway because the question this
/// enum answers — which 8-bit formats does the backend convert natively, and which need the
/// software path — is the same question for it, and it is the scale type MXFP4 is defined on.
/// The generic field arithmetic below does not serve it; the codec branches on it instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, EnumSetType)]
pub enum Fp8Format {
    E4M3,
    E5M2,
    UE8M0,
}

impl Fp8Format {
    pub const fn exponent_bits(self) -> u32 {
        match self {
            // Eight bits and no sign, so the usual `7 - mantissa` does not describe it.
            Fp8Format::UE8M0 => 8,
            _ => 7 - self.mantissa_bits(),
        }
    }

    pub const fn mantissa_bits(self) -> u32 {
        match self {
            Fp8Format::E4M3 => e4m3::MANTISSA_DIGITS - 1,
            Fp8Format::E5M2 => e5m2::MANTISSA_DIGITS - 1,
            Fp8Format::UE8M0 => 0,
        }
    }

    pub const fn bias(self) -> u32 {
        let min_exp = match self {
            Fp8Format::E4M3 => e4m3::MIN_EXP,
            Fp8Format::E5M2 => e5m2::MIN_EXP,
            // Code 127 is 2^0, so the bias is 127. Spelled out because `ue8m0` publishes no
            // `MIN_EXP`: it has no subnormals for one to describe.
            Fp8Format::UE8M0 => return 127,
        };
        (2 - min_exp) as u32
    }

    pub const fn max_value(self) -> f32 {
        match self {
            Fp8Format::E4M3 => e4m3::MAX.to_f32(),
            Fp8Format::E5M2 => e5m2::MAX.to_f32(),
            Fp8Format::UE8M0 => ue8m0::MAX.to_f32(),
        }
    }

    pub const fn max_code(self) -> u32 {
        match self {
            Fp8Format::E4M3 => e4m3::MAX.to_bits() as u32,
            Fp8Format::E5M2 => e5m2::MAX.to_bits() as u32,
            Fp8Format::UE8M0 => ue8m0::MAX.to_bits() as u32,
        }
    }

    /// Both formats have several NaN encodings and the payload is not carried across: the codecs
    /// truncate the source mantissa, the hardware paths do as they please. This is the code for a
    /// canonical NaN, which is what the codec returns for `f32::NAN`. Reading `NAN` instead would
    /// give e5m2 a payload no conversion produces.
    pub const fn nan_code(self) -> u32 {
        let nan = match self {
            Fp8Format::E4M3 => e4m3::from_f32(f32::NAN).to_bits(),
            Fp8Format::E5M2 => e5m2::from_f32(f32::NAN).to_bits(),
            // The all-ones code, one past the maximum. Unsigned, so no magnitude mask applies.
            Fp8Format::UE8M0 => return 0xFF,
        };
        nan as u32 & FP8_MAGNITUDE_MASK
    }

    pub const fn has_infinity(self) -> bool {
        match self {
            // Its one code past the maximum is the NaN, so there is no infinity to reach.
            Fp8Format::UE8M0 => false,
            _ => self.decode(self.max_code() + 1).is_infinite(),
        }
    }

    pub const fn min_normal(self) -> f32 {
        match self {
            Fp8Format::E4M3 => e4m3::MIN_POSITIVE.to_f32(),
            Fp8Format::E5M2 => e5m2::MIN_POSITIVE.to_f32(),
            // Every `ue8m0` code is normal in its own terms, so its smallest normal is the bottom
            // of its range.
            Fp8Format::UE8M0 => ue8m0::MIN.to_f32(),
        }
    }

    pub const fn subnormal_step(self) -> f32 {
        match self {
            // No subnormal ladder to step along — the codec never takes that arm for `ue8m0`.
            Fp8Format::UE8M0 => 0.0,
            _ => self.decode(1),
        }
    }

    const fn decode(self, code: u32) -> f32 {
        match self {
            Fp8Format::E4M3 => e4m3::from_bits(code as u8).to_f32(),
            Fp8Format::E5M2 => e5m2::from_bits(code as u8).to_f32(),
            // `ue8m0::to_f32` is not `const`; the code is the f32 exponent field outright.
            Fp8Format::UE8M0 => f32::from_bits(code << 23),
        }
    }

    pub fn of_type(ctx: &Context, ty: TypeHandle) -> Option<Self> {
        let ty = ty.deref(ctx);
        if ty.is::<Float8E4M3Type>() {
            Some(Fp8Format::E4M3)
        } else if ty.is::<Float8E5M2Type>() {
            Some(Fp8Format::E5M2)
        } else if ty.is::<Float8E8M0Type>() {
            Some(Fp8Format::UE8M0)
        } else {
            None
        }
    }

    /// Encode an `f32` to 8-bit FP8 bits using deterministic RTNE and the declared overflow policy.
    ///
    /// Returns `None` for invalid `(format, policy)` pairs (`UE8M0`, `(E4M3, OverflowToInf)`,
    /// or `DecodePreserve`). Bit-faithful mirror of `cubecl-core`'s `f32_to_fp8_bits`.
    pub fn encode_f32_bits(self, value: f32, overflow: FloatOverflowPolicy) -> Option<u8> {
        match (self, overflow) {
            (Fp8Format::E4M3, FloatOverflowPolicy::SaturateFinite)
            | (
                Fp8Format::E5M2,
                FloatOverflowPolicy::SaturateFinite | FloatOverflowPolicy::OverflowToInf,
            ) => {}
            _ => return None,
        }
        let bits = value.to_bits();
        let sign = ((bits >> 24) & 0x80) as u8;
        let mag_bits = bits & F32_MAGNITUDE_MASK;
        let mag = f32::from_bits(mag_bits);
        let mantissa_bits = self.mantissa_bits();
        let mantissa_shift = F32_MANTISSA_BITS - mantissa_bits;
        let rebias = self.bias().wrapping_sub(F32_EXPONENT_BIAS);
        let half_ulp = 1u32 << (mantissa_shift - 1);
        let subnormal_scale = 1.0f32 / self.subnormal_step();
        let min_normal = self.min_normal();
        let max_value = self.max_value();
        let max_code = self.max_code();
        let nan_code = self.nan_code();

        let code = if mag_bits > F32_INFINITY_BITS {
            nan_code
        } else if matches!(
            (self, overflow),
            (Fp8Format::E5M2, FloatOverflowPolicy::OverflowToInf)
        ) && mag_bits >= E5M2_OVERFLOW_TO_INF_THRESHOLD_BITS
        {
            max_code + 1
        } else if matches!(overflow, FloatOverflowPolicy::SaturateFinite) && mag > max_value {
            max_code
        } else if mag < min_normal {
            let steps = mag * subnormal_scale;
            let truncated = steps as u32;
            let fraction = steps - (truncated as f32);
            let round_up = u32::from(fraction > 0.5 || (fraction == 0.5 && (truncated & 1) == 1));
            truncated + round_up
        } else {
            let exponent = (mag_bits >> F32_MANTISSA_BITS).wrapping_add(rebias);
            let mantissa = mag_bits & F32_MANTISSA_MASK;
            let lsb = (mantissa >> mantissa_shift) & 1;
            let rounded = ((exponent << F32_MANTISSA_BITS) | mantissa)
                .wrapping_add(half_ulp - 1)
                .wrapping_add(lsb);
            rounded >> mantissa_shift
        };
        Some((code as u8) | sign)
    }

    /// Decode an 8-bit `E4M3` or `E5M2` code to `f32`, preserving sign on zero, inf, and NaN
    /// (`0x7fc0_0000 | (sign << 31)`).
    ///
    /// Unlike `float8-0.7.0`'s `to_f32()` (which strips `-NaN` sign), this matches
    /// `cubecl-core`'s `fp8_bits_to_f32` bit for bit across all 256 codes.
    pub fn decode_bits_to_f32(self, code: u8) -> Option<f32> {
        if matches!(self, Fp8Format::UE8M0) {
            return None;
        }
        let bits = u32::from(code);
        let mantissa_bits = self.mantissa_bits();
        let exponent_mask = (1u32 << self.exponent_bits()) - 1;
        let rebias = (F32_EXPONENT_BIAS - self.bias()) << F32_MANTISSA_BITS;
        let mantissa_shift = F32_MANTISSA_BITS - mantissa_bits;
        let subnormal_step = self.subnormal_step();
        let smallest_normal = 1u32 << mantissa_bits;
        let special = exponent_mask << mantissa_bits;

        let sign = (bits & 0x80) << 24;
        let mag = bits & FP8_MAGNITUDE_MASK;
        let value = if mag < smallest_normal {
            ((mag as f32) * subnormal_step).to_bits()
        } else {
            (mag << mantissa_shift) + rebias
        };
        let result = if self.has_infinity() {
            if mag == special {
                F32_INFINITY_BITS
            } else if mag > special {
                F32_CANONICAL_QNAN_BITS
            } else {
                value
            }
        } else if mag == FP8_MAGNITUDE_MASK {
            F32_CANONICAL_QNAN_BITS
        } else {
            value
        };
        Some(f32::from_bits(result | sign))
    }
}
