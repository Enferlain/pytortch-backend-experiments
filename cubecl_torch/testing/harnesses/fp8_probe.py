"""Executable FP8 conversion probe, exact reference codec, and truth-table generator.

Supports Track B (`uaj.3`) and Track A Change B (`4x9.11.2`).

Runs across:
1. Exact mathematical reference codec in pure Python (`fractions.Fraction` over IEEE-754 bits),
   supporting `saturate_finite`, `overflow_to_inf`, and `overflow_to_nan` policies.
2. Exact Python simulation of CubeCL `minifloat.rs` (`f32_to_fp8_bits` / `fp8_bits_to_f32`)
   for both current saturating semantics and the proposed `overflow_to_inf` E5M2 mode.
3. PyTorch eager CUDA (`torch.float8_e4m3fn`, `torch.float8_e5m2`).
4. CUDA 13.0 `cuda_fp8.hpp` NVRTC kernels (`__NV_SATFINITE` and `__NV_NOSAT`).
5. Inductor+Triton (`torch.compile(..., backend="inductor")`) AND standalone `@triton.jit`
   kernels (isolating Inductor lowering vs. standalone Triton codegen on `sm_86`).

Usage::

    .venv/bin/python -m cubecl_torch.testing.harnesses.fp8_probe run \\
        --gpu 3080 \\
        --out cubecl_torch/testing/results/research/fp8-probe-results.json
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import random
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PYTHON = {
    "cubecl": str(REPO / ".venv/bin/python"),
    "triton": "/home/imi/Projects/sd-scripts/.venv-wsl/bin/python",
}
DEVICES = {"3080": "NVIDIA GeForce RTX 3080", "3090": "NVIDIA GeForce RTX 3090"}

FP8_FORMATS = {
    "e4m3fn": {
        "exp_bits": 4,
        "mant_bits": 3,
        "bias": 7,
        "has_inf": False,
        "max_code": 0x7E,
        "nan_code": 0x7F,
    },
    "e5m2": {
        "exp_bits": 5,
        "mant_bits": 2,
        "bias": 15,
        "has_inf": True,
        "max_code": 0x7B,
        "inf_code": 0x7C,
        "nan_code": 0x7F,
    },
}
# CubeCL `Fp8Format::nan_code()` emits IEEE canonical quiet NaN (`0x7e` for E5M2,
# `0x7f` for E4M3FN), matching `e5m2::from_f32(f32::NAN)` while preserving sign.
CUBECL_FP8_NAN_CODE = {"e4m3fn": 0x7F, "e5m2": 0x7E}


# ---------------------------------------------------------------------------
# 1. Exact IEEE-754 / OCP FP8 reference codec (fractions.Fraction, zero drift)
# ---------------------------------------------------------------------------


def u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def f32_to_u32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def f32_bits_to_exact(u: int) -> tuple[int, str, Fraction | None]:
    """Return ``(sign_bit, kind, exact_magnitude_fraction)`` for IEEE-754 binary32 ``u``."""
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    if exp == 0xFF:
        if mant == 0:
            return sign, "inf", None
        return sign, "nan", None
    if exp == 0:
        if mant == 0:
            return sign, "zero", Fraction(0)
        return sign, "subnormal", Fraction(mant, 1 << 149)
    e = exp - 127
    if e >= 23:
        mag = Fraction((1 << 23) + mant) * (1 << (e - 23))
    else:
        mag = Fraction((1 << 23) + mant, 1 << (23 - e))
    return sign, "normal", mag


def f16_bits_to_exact(u: int) -> tuple[int, str, Fraction | None]:
    """Independent IEEE-754 binary16 raw-bit decoder (no PyTorch widening)."""
    sign = (u >> 15) & 1
    exp = (u >> 10) & 0x1F
    mant = u & 0x3FF
    if exp == 0x1F:
        if mant == 0:
            return sign, "inf", None
        return sign, "nan", None
    if exp == 0:
        if mant == 0:
            return sign, "zero", Fraction(0)
        return sign, "subnormal", Fraction(mant, 1 << 24)
    e = exp - 15
    if e >= 10:
        mag = Fraction((1 << 10) + mant) * (1 << (e - 10))
    else:
        mag = Fraction((1 << 10) + mant, 1 << (10 - e))
    return sign, "normal", mag


def bf16_bits_to_exact(u: int) -> tuple[int, str, Fraction | None]:
    """Independent bfloat16 raw-bit decoder (no PyTorch widening)."""
    sign = (u >> 15) & 1
    exp = (u >> 7) & 0xFF
    mant = u & 0x7F
    if exp == 0xFF:
        if mant == 0:
            return sign, "inf", None
        return sign, "nan", None
    if exp == 0:
        if mant == 0:
            return sign, "zero", Fraction(0)
        return sign, "subnormal", Fraction(mant, 1 << 133)
    e = exp - 127
    if e >= 7:
        mag = Fraction((1 << 7) + mant) * (1 << (e - 7))
    else:
        mag = Fraction((1 << 7) + mant, 1 << (7 - e))
    return sign, "normal", mag


def decode_fp8_exact(code: int, fmt: str) -> tuple[int, str, Fraction | None]:
    """Exact mathematical value of an 8-bit FP8 code."""
    spec = FP8_FORMATS[fmt]
    sign = (code >> 7) & 1
    ebits = spec["exp_bits"]
    mbits = spec["mant_bits"]
    bias = spec["bias"]
    emask = (1 << ebits) - 1
    mmask = (1 << mbits) - 1
    exp = (code >> mbits) & emask
    mant = code & mmask
    if spec["has_inf"]:
        if exp == emask:
            return (sign, "inf", None) if mant == 0 else (sign, "nan", None)
    elif exp == emask and mant == mmask:
        return sign, "nan", None
    if exp == 0:
        if mant == 0:
            return sign, "zero", Fraction(0)
        return sign, "subnormal", Fraction(mant, 1 << (bias - 1 + mbits))
    e = exp - bias
    if e >= mbits:
        mag = Fraction((1 << mbits) + mant) * (1 << (e - mbits))
    else:
        mag = Fraction((1 << mbits) + mant, 1 << (mbits - e))
    return sign, "normal", mag


def decode_fp8_to_f32_bits_ref(code: int, fmt: str) -> int:
    """Reference FP8 -> binary32 bits (signed canonical qNaN `0x7fc00000 | sign<<31`)."""
    sign, kind, mag = decode_fp8_exact(code, fmt)
    sbit = sign << 31
    if kind == "zero":
        return sbit
    if kind == "inf":
        return sbit | 0x7F800000
    if kind == "nan":
        return sbit | 0x7FC00000
    val = float(mag)
    if sign:
        val = -val
    return f32_to_u32(val)


def _finite_table(fmt: str) -> list[tuple[int, Fraction]]:
    """All non-negative finite codes (0..=max_code) with exact rational magnitudes."""
    max_code = FP8_FORMATS[fmt]["max_code"]
    rows = []
    for code in range(max_code + 1):
        _, _, mag = decode_fp8_exact(code, fmt)
        assert mag is not None
        rows.append((code, mag))
    return rows


_FINITE_TABLES = {fmt: _finite_table(fmt) for fmt in FP8_FORMATS}


def encode_exact_to_fp8(
    sign: int,
    kind: str,
    mag: Fraction | None,
    fmt: str,
    *,
    overflow: str = "saturate_finite",
    preserve_nan_sign: bool = True,
    nan_code: int | None = None,
) -> int:
    """Exact mathematical RNE encoder from ``(sign, kind, Fraction)`` to FP8 bits.

    ``overflow``:
      - ``"saturate_finite"``: finite overflow and +-inf clamp to ``±max_code``
      - ``"overflow_to_inf"``: finite overflow (`>= max_val + ulp/2`) and +-inf map to ``±inf_code`` (E5M2)
      - ``"overflow_to_nan"``: finite overflow and +-inf map to ``±nan_code`` (E4M3FN `__NV_NOSAT`)
    """
    spec = FP8_FORMATS[fmt]
    chosen_nan = spec["nan_code"] if nan_code is None else nan_code
    sbit = (sign & 1) << 7
    if kind == "nan":
        return (sbit if preserve_nan_sign else 0) | chosen_nan
    if kind == "zero":
        return sbit
    if kind == "inf":
        if overflow == "saturate_finite":
            return sbit | spec["max_code"]
        if overflow == "overflow_to_inf":
            if not spec["has_inf"]:
                raise ValueError(f"{fmt} has no infinity for overflow_to_inf")
            return sbit | spec["inf_code"]
        if overflow == "overflow_to_nan":
            return sbit | chosen_nan
        raise ValueError(f"unknown overflow policy {overflow!r}")

    assert mag is not None
    table = _FINITE_TABLES[fmt]
    max_code, max_val = table[-1]
    prev_val = table[-2][1]
    # Exact overflow threshold: midpoint between max finite and next hypothetical grid step.
    max_ulp = max_val - prev_val
    overflow_mid = max_val + max_ulp / 2

    if mag > overflow_mid or (mag == overflow_mid and (max_code & 1) == 1):
        if overflow == "saturate_finite":
            return sbit | max_code
        if overflow == "overflow_to_inf":
            if not spec["has_inf"]:
                raise ValueError(f"{fmt} has no infinity for overflow_to_inf")
            return sbit | spec["inf_code"]
        if overflow == "overflow_to_nan":
            return sbit | chosen_nan
        raise ValueError(f"unknown overflow policy {overflow!r}")
    if mag >= max_val:
        return sbit | max_code

    # Binary search in sorted finite table.
    lo, hi = 0, len(table) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if table[mid][1] <= mag:
            lo = mid
        else:
            hi = mid
    c_lo, v_lo = table[lo]
    c_hi, v_hi = table[hi]
    d_lo = mag - v_lo
    d_hi = v_hi - mag
    if d_lo < d_hi:
        chosen = c_lo
    elif d_hi < d_lo:
        chosen = c_hi
    else:
        chosen = c_lo if (c_lo & 1) == 0 else c_hi
    return sbit | chosen


def encode_f32_bits_ref(
    u: int,
    fmt: str,
    *,
    overflow: str = "saturate_finite",
    preserve_nan_sign: bool = True,
    nan_code: int | None = None,
) -> int:
    """Exact mathematical RNE binary32 -> FP8 encoder using `fractions.Fraction`."""
    sign, kind, mag = f32_bits_to_exact(u)
    return encode_exact_to_fp8(
        sign,
        kind,
        mag,
        fmt,
        overflow=overflow,
        preserve_nan_sign=preserve_nan_sign,
        nan_code=nan_code,
    )


def encode_f16_bits_ref(
    u16: int,
    fmt: str,
    *,
    overflow: str = "saturate_finite",
    preserve_nan_sign: bool = True,
    nan_code: int | None = None,
) -> int:
    """Independent exact RNE binary16 -> FP8 encoder (no PyTorch widening)."""
    sign, kind, mag = f16_bits_to_exact(u16)
    return encode_exact_to_fp8(
        sign,
        kind,
        mag,
        fmt,
        overflow=overflow,
        preserve_nan_sign=preserve_nan_sign,
        nan_code=nan_code,
    )


def encode_bf16_bits_ref(
    u16: int,
    fmt: str,
    *,
    overflow: str = "saturate_finite",
    preserve_nan_sign: bool = True,
    nan_code: int | None = None,
) -> int:
    """Independent exact RNE bfloat16 -> FP8 encoder (no PyTorch widening)."""
    sign, kind, mag = bf16_bits_to_exact(u16)
    return encode_exact_to_fp8(
        sign,
        kind,
        mag,
        fmt,
        overflow=overflow,
        preserve_nan_sign=preserve_nan_sign,
        nan_code=nan_code,
    )


def simulate_cubecl_minifloat_encode(
    u: int,
    fmt: str,
    *,
    overflow: str = "saturate_finite",
    nan_code: int | None = None,
) -> int:
    """Bit-faithful Python simulation of `cubecl-core/src/post_processing/minifloat.rs::f32_to_fp8_bits_with_policy`."""
    spec = FP8_FORMATS[fmt]
    mbits = spec["mant_bits"]
    mshift = 23 - mbits
    bias = spec["bias"]
    rebias = (bias - 127) & 0xFFFFFFFF
    half_ulp = 1 << (mshift - 1)
    subnormal_step = 2.0 ** (1 - bias - mbits)
    subnormal_scale = 1.0 / subnormal_step
    min_normal = 2.0 ** (1 - bias)
    max_code = spec["max_code"]
    max_val = float(_FINITE_TABLES[fmt][-1][1])
    chosen_nan = CUBECL_FP8_NAN_CODE[fmt] if nan_code is None else nan_code

    sign = (u >> 24) & 0x80
    mag_bits = u & 0x7FFFFFFF
    mag = u32_to_f32(mag_bits)

    # Subnormal branch (float32 arithmetic matching minifloat.rs).
    if mag < min_normal:
        steps = struct.unpack("<f", struct.pack("<f", mag * subnormal_scale))[0]
        truncated = int(steps)
        frac = struct.unpack("<f", struct.pack("<f", steps - float(truncated)))[0]
        round_up = 1 if (frac > 0.5 or (frac == 0.5 and (truncated & 1) == 1)) else 0
        code = truncated + round_up
    else:
        exp = ((mag_bits >> 23) + rebias) & 0xFFFFFFFF
        mant = mag_bits & 0x7FFFFF
        lsb = (mant >> mshift) & 1
        rounded = (((exp << 23) | mant) + (half_ulp - 1) + lsb) & 0xFFFFFFFF
        code = (rounded >> mshift) & 0xFFFFFFFF

    if overflow == "saturate_finite":
        if mag > max_val:
            code = max_code
    elif overflow == "overflow_to_inf":
        if not spec["has_inf"]:
            raise ValueError(f"{fmt} has no infinity")
        if mag_bits >= f32_to_u32(61440.0):
            code = spec["inf_code"]
    else:
        raise ValueError(f"unsupported overflow {overflow!r}")

    if mag_bits > 0x7F800000:
        code = chosen_nan
    return (code | sign) & 0xFF


# ---------------------------------------------------------------------------
# 2. Programmatically generated float32 boundary/midpoint/predecessor/successor cases
# ---------------------------------------------------------------------------


def describe_f32_bits(u: int) -> str:
    sign, kind, mag = f32_bits_to_exact(u)
    pfx = "-" if sign else "+"
    if kind == "zero":
        return f"{pfx}0.0"
    if kind == "inf":
        return f"{pfx}inf"
    if kind == "nan":
        q = (u >> 22) & 1
        payload = u & 0x3FFFFF
        tag = "qNaN" if q else "sNaN"
        return f"{pfx}{tag}(0x{payload:x})" if payload else f"{pfx}{tag}"
    assert mag is not None
    # Exact decimal representation for terminating dyadic rationals when concise.
    val = u32_to_f32(u)
    return f"{val:.10g}"


def generate_f32_cases(
    fmt: str,
    *,
    mirror_negatives: bool = True,
    include_all_finite: bool = True,
    random_count: int = 2048,
    seed: int = 0x465038,
) -> list[dict]:
    """Generate symmetric boundary, midpoint, predecessor, successor, all-finite,
    and deterministic seeded randomized binary32 cases (F09)."""
    table = _FINITE_TABLES[fmt]
    max_val = table[-1][1]
    prev_val = table[-2][1]
    overflow_mid = max_val + (max_val - prev_val) / 2
    min_sub = table[1][1]

    raw_u32: list[tuple[str, int]] = []
    seen: set[int] = set()

    def add(label: str, u: int) -> None:
        u &= 0xFFFFFFFF
        if u not in seen:
            seen.add(u)
            raw_u32.append((label, u))

    def add_sym(label: str, u: int) -> None:
        add(label, u)
        if mirror_negatives:
            add(f"{label} (neg)", u | 0x80000000)

    # Signed zeros & half-min-subnormal midpoint + neighbors.
    add("+0.0", 0x00000000)
    add("-0.0", 0x80000000)
    half_sub_u = f32_to_u32(float(min_sub / 2))
    add_sym("min_sub/2 - ulp", half_sub_u - 1)
    add_sym("min_sub/2 (tie->0)", half_sub_u)
    add_sym("min_sub/2 + ulp", half_sub_u + 1)

    # All representable finite FP8 values (both positive and negative).
    if include_all_finite:
        for code, val in table:
            add_sym(f"exact(0x{code:02x})", f32_to_u32(float(val)))

    # All midpoints between consecutive positive finite FP8 values, plus pred/succ (mirrored to negative).
    for i in range(len(table) - 1):
        c0, v0 = table[i]
        c1, v1 = table[i + 1]
        mid_f = (v0 + v1) / 2
        mid_u = f32_to_u32(float(mid_f))
        add_sym(f"mid(0x{c0:02x},0x{c1:02x}) - ulp", mid_u - 1)
        add_sym(f"mid(0x{c0:02x},0x{c1:02x}) tie", mid_u)
        add_sym(f"mid(0x{c0:02x},0x{c1:02x}) + ulp", mid_u + 1)

    # Max finite, overflow midpoint + pred/succ, and explicit above-overflow values.
    max_u = f32_to_u32(float(max_val))
    ov_u = f32_to_u32(float(overflow_mid))
    add_sym("max_finite", max_u)
    add_sym("overflow_mid - ulp", ov_u - 1)
    add_sym("overflow_mid (tie)", ov_u)
    add_sym("overflow_mid + ulp", ov_u + 1)

    # Extra named values referenced in prior notes & F01/F02 checks.
    for label, u in (
        ("1.125", f32_to_u32(1.125)),
        ("1.375", f32_to_u32(1.375)),
        ("13*2^-11 (0x3bd00000)", 0x3BD00000),
        ("7.5*2^-9 (0x3c700000)", f32_to_u32(7.5 * (2.0**-9))),
        ("500.0", f32_to_u32(500.0)),
        ("-500.0", f32_to_u32(-500.0)),
        ("60000.0", f32_to_u32(60000.0)),
        ("65536.0", f32_to_u32(65536.0)),
        ("1e6", f32_to_u32(1e6)),
        ("-1e6", f32_to_u32(-1e6)),
        ("+inf", 0x7F800000),
        ("-inf", 0xFF800000),
        ("+qNaN", 0x7FC00000),
        ("-qNaN", 0xFFC00000),
        ("+qNaN(payload)", 0x7FC01234),
        ("-qNaN(payload)", 0xFFC01234),
        ("+sNaN", 0x7F800001),
        ("-sNaN", 0xFF800001),
    ):
        add(label, u)

    # Deterministic seeded randomized raw u32 patterns (subnormals, active exponents, full u32).
    if random_count > 0:
        rng = random.Random(seed ^ (0xE4 if fmt == "e4m3fn" else 0xE5))
        for idx in range(random_count):
            if idx % 4 == 0:
                # Active FP8 exponent range (biased f32 exp 100..150) for dense rounding coverage.
                sign = rng.getrandbits(1)
                exp = rng.randint(100, 150)
                mant = rng.getrandbits(23)
                u = (sign << 31) | (exp << 23) | mant
            elif idx % 4 == 1:
                # Binary32 subnormals & very small magnitudes.
                sign = rng.getrandbits(1)
                exp = rng.randint(0, 10)
                mant = rng.getrandbits(23)
                u = (sign << 31) | (exp << 23) | mant
            else:
                u = rng.getrandbits(32)
            add(f"rand_{idx}", u)

    out = []
    for label, u in raw_u32:
        sign, kind, _mag = f32_bits_to_exact(u)
        out.append(
            {
                "label": label,
                "u32_hex": f"0x{u:08x}",
                "u32": u,
                "value_str": describe_f32_bits(u),
                "kind": kind,
                "sign": sign,
            }
        )
    return out


def qualify_16bit_widening_to_f32(torch_mod, device) -> dict[str, dict]:
    """Separately qualify CUDA ``float16 -> float32`` and ``bfloat16 -> float32``
    widening across all 65,536 raw bit patterns against independent Fraction decoders."""
    all16 = torch_mod.arange(65536, device=device, dtype=torch_mod.int32).to(
        torch_mod.uint16
    )
    summary = {}
    for name, dt, exact_fn in (
        ("float16", torch_mod.float16, f16_bits_to_exact),
        ("bfloat16", torch_mod.bfloat16, bf16_bits_to_exact),
    ):
        widened = [
            v & 0xFFFFFFFF
            for v in all16.view(dt)
            .to(torch_mod.float32)
            .view(torch_mod.int32)
            .cpu()
            .tolist()
        ]
        non_nan_mismatches = 0
        pos_nan_preserved = 0
        neg_nan_preserved = 0
        neg_nan_canonicalized_pos = 0
        for u16, u32 in enumerate(widened):
            s16, k16, m16 = exact_fn(u16)
            s32, k32, m32 = f32_bits_to_exact(u32)
            if k16 == "nan":
                if k32 != "nan":
                    non_nan_mismatches += 1
                elif s16 == 0 and s32 == 0:
                    pos_nan_preserved += 1
                elif s16 == 1 and s32 == 1:
                    neg_nan_preserved += 1
                elif s16 == 1 and s32 == 0:
                    neg_nan_canonicalized_pos += 1
            elif (s16, k16, m16) != (s32, k32, m32):
                # Normal/subnormal kind can promote (f16 subnormal -> f32 normal),
                # so compare exact signed value and inf/zero classification.
                if k16 in ("zero", "inf"):
                    if (s16, k16) != (s32, k32):
                        non_nan_mismatches += 1
                elif s16 != s32 or m16 != m32:
                    non_nan_mismatches += 1
        summary[name] = {
            "total": 65536,
            "non_nan_mismatches": non_nan_mismatches,
            "pos_nan_preserved": pos_nan_preserved,
            "neg_nan_preserved": neg_nan_preserved,
            "neg_nan_canonicalized_pos": neg_nan_canonicalized_pos,
        }
    return summary


# ---------------------------------------------------------------------------
# 3. GPU probes: Eager CUDA, CUDA 13.0 cuda_fp8.hpp NVRTC, Inductor & Standalone Triton
# ---------------------------------------------------------------------------


def _nvrtc_cuda_fp8_probe(torch, device_idx: int, cases_by_fmt: dict[str, list[dict]]):
    """Compile and run CUDA 13.0 `cuda_fp8.hpp` conversions directly via NVRTC."""
    from cubecl_torch.compiler import nvrtc
    from cubecl_torch.runtime import native

    cuda_src = r"""
#include <cuda_fp8.h>

extern "C" __global__ void cvt_f32_to_fp8(
    const unsigned int* in_u32,
    unsigned char* out_e4_sat,
    unsigned char* out_e4_nosat,
    unsigned char* out_e5_sat,
    unsigned char* out_e5_nosat,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = __uint_as_float(in_u32[i]);
        out_e4_sat[i]   = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
        out_e4_nosat[i] = __nv_cvt_float_to_fp8(x, __NV_NOSAT,     __NV_E4M3);
        out_e5_sat[i]   = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2);
        out_e5_nosat[i] = __nv_cvt_float_to_fp8(x, __NV_NOSAT,     __NV_E5M2);
    }
}

extern "C" __global__ void cvt_fp8_to_f32(
    const unsigned char* in_code,
    unsigned int* out_e4,
    unsigned int* out_e5,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned char c = in_code[i];
        __half_raw h4 = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3);
        __half_raw h5 = __nv_cvt_fp8_to_halfraw(c, __NV_E5M2);
        out_e4[i] = __float_as_uint(__half2float(__half(h4)));
        out_e5[i] = __float_as_uint(__half2float(__half(h5)));
    }
}
"""
    import tempfile

    props = torch.cuda.get_device_properties(device_idx)
    with tempfile.TemporaryDirectory() as td:
        ptx = nvrtc.compile_ptx(
            cuda_src,
            Path(td),
            (props.major, props.minor),
            numerics=nvrtc.Numerics(fp_contract=False, exact_division=True),
        )

    # Load PTX directly via libcuda driver API (cuModuleLoadData / cuLaunchKernel).
    libcuda = C.CDLL("libcuda.so.1")
    libcuda.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_char_p]
    libcuda.cuModuleLoadData.restype = C.c_int
    libcuda.cuModuleGetFunction.argtypes = [
        C.POINTER(C.c_void_p),
        C.c_void_p,
        C.c_char_p,
    ]
    libcuda.cuModuleGetFunction.restype = C.c_int
    libcuda.cuLaunchKernel.argtypes = [
        C.c_void_p,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_void_p,
        C.POINTER(C.c_void_p),
        C.c_void_p,
    ]
    libcuda.cuLaunchKernel.restype = C.c_int

    _ = native.launcher()  # ensure primary context / native libs ok
    torch.empty(1, device="cuda")
    mod = C.c_void_p()
    rc = libcuda.cuModuleLoadData(C.byref(mod), ptx)
    assert rc == 0, f"cuModuleLoadData failed: {rc}"

    fn_enc = C.c_void_p()
    fn_dec = C.c_void_p()
    assert libcuda.cuModuleGetFunction(C.byref(fn_enc), mod, b"cvt_f32_to_fp8") == 0
    assert libcuda.cuModuleGetFunction(C.byref(fn_dec), mod, b"cvt_fp8_to_f32") == 0

    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)

    # 1. Decode all 256 codes.
    codes = torch.arange(256, device="cuda", dtype=torch.uint8)
    dec_e4 = torch.empty(256, device="cuda", dtype=torch.int32)
    dec_e5 = torch.empty(256, device="cuda", dtype=torch.int32)
    p0 = C.c_uint64(codes.data_ptr())
    p1 = C.c_uint64(dec_e4.data_ptr())
    p2 = C.c_uint64(dec_e5.data_ptr())
    n_c = C.c_int(256)
    params = (C.c_void_p * 4)(
        C.cast(C.byref(p0), C.c_void_p),
        C.cast(C.byref(p1), C.c_void_p),
        C.cast(C.byref(p2), C.c_void_p),
        C.cast(C.byref(n_c), C.c_void_p),
    )
    assert (
        libcuda.cuLaunchKernel(fn_dec, 1, 1, 1, 256, 1, 1, 0, stream, params, None) == 0
    )
    torch.cuda.synchronize()
    decode_out = {
        "e4m3fn": [int(v) & 0xFFFFFFFF for v in dec_e4.cpu().tolist()],
        "e5m2": [int(v) & 0xFFFFFFFF for v in dec_e5.cpu().tolist()],
    }

    # 2. Encode helper.
    def run_enc(u32_list: list[int]):
        n = len(u32_list)
        inp = torch.tensor(
            [v - (1 << 32) if v >= (1 << 31) else v for v in u32_list],
            device="cuda",
            dtype=torch.int32,
        )
        o_e4_s = torch.empty(n, device="cuda", dtype=torch.uint8)
        o_e4_n = torch.empty(n, device="cuda", dtype=torch.uint8)
        o_e5_s = torch.empty(n, device="cuda", dtype=torch.uint8)
        o_e5_n = torch.empty(n, device="cuda", dtype=torch.uint8)
        a0 = C.c_uint64(inp.data_ptr())
        a1 = C.c_uint64(o_e4_s.data_ptr())
        a2 = C.c_uint64(o_e4_n.data_ptr())
        a3 = C.c_uint64(o_e5_s.data_ptr())
        a4 = C.c_uint64(o_e5_n.data_ptr())
        an = C.c_int(n)
        ps = (C.c_void_p * 6)(
            C.cast(C.byref(a0), C.c_void_p),
            C.cast(C.byref(a1), C.c_void_p),
            C.cast(C.byref(a2), C.c_void_p),
            C.cast(C.byref(a3), C.c_void_p),
            C.cast(C.byref(a4), C.c_void_p),
            C.cast(C.byref(an), C.c_void_p),
        )
        grid = (n + 255) // 256
        assert (
            libcuda.cuLaunchKernel(fn_enc, grid, 1, 1, 256, 1, 1, 0, stream, ps, None)
            == 0
        )
        torch.cuda.synchronize()
        return (
            o_e4_s.cpu().tolist(),
            o_e4_n.cpu().tolist(),
            o_e5_s.cpu().tolist(),
            o_e5_n.cpu().tolist(),
        )

    enc_f32 = {}
    for fmt, clist in cases_by_fmt.items():
        e4s, e4n, e5s, e5n = run_enc([c["u32"] for c in clist])
        enc_f32[fmt] = {
            "satfinite": e4s if fmt == "e4m3fn" else e5s,
            "nosat": e4n if fmt == "e4m3fn" else e5n,
        }

    # Exhaustive f16 & bf16 -> f32 -> cuda_fp8.h.
    enc_16 = {}
    all16 = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16)
    for src_name, src_dt in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        f32_u = all16.view(src_dt).to(torch.float32).view(torch.int32).cpu().tolist()
        u32_list = [v & 0xFFFFFFFF for v in f32_u]
        e4s, e4n, e5s, e5n = run_enc(u32_list)
        enc_16[src_name] = {
            "e4m3fn_satfinite": e4s,
            "e4m3fn_nosat": e4n,
            "e5m2_satfinite": e5s,
            "e5m2_nosat": e5n,
        }
    return {
        "ptx_contains_f64": (b".f64" in ptx),
        "decode_256": decode_out,
        "encode_f32": enc_f32,
        "encode_16": enc_16,
    }


def _provenance(backend: str, gpu: str, torch, device_idx: int) -> dict:
    props = torch.cuda.get_device_properties(device_idx)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    uuid, drv = None, None
    for line in driver.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0] == DEVICES[gpu]:
            uuid, drv = parts[1], parts[2]
    info = {
        "backend": backend,
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": DEVICES[gpu],
        "uuid": uuid,
        "driver_version": drv,
        "compute_capability": [props.major, props.minor],
        "git_head": head,
    }
    if backend == "triton":
        import triton

        info["triton_version"] = getattr(triton, "__version__", None)
    return info


def _diff_summary_16(
    src_name: str,
    fmt: str,
    got: list[int],
    ref: list[int],
    src_f32_u32: list[int],
    *,
    max_examples: int = 8,
) -> dict:
    total = len(got)
    mismatches = []
    nan_mismatches = 0
    non_nan_mismatches = 0
    for idx in range(total):
        if got[idx] != ref[idx]:
            _, kind, _ = f32_bits_to_exact(src_f32_u32[idx])
            if kind == "nan":
                nan_mismatches += 1
            else:
                non_nan_mismatches += 1
            if len(mismatches) < max_examples:
                mismatches.append(
                    {
                        "src_u16": f"0x{idx:04x}",
                        "f32_u32": f"0x{src_f32_u32[idx]:08x}",
                        "value": describe_f32_bits(src_f32_u32[idx]),
                        "got": f"0x{got[idx]:02x}",
                        "ref": f"0x{ref[idx]:02x}",
                    }
                )
    return {
        "total": total,
        "exact_matches": total - nan_mismatches - non_nan_mismatches,
        "non_nan_mismatches": non_nan_mismatches,
        "nan_mismatches": nan_mismatches,
        "examples": mismatches,
    }


def worker_cubecl(gpu: str) -> dict:
    import torch

    device_idx = next(
        i
        for i in range(torch.cuda.device_count())
        if torch.cuda.get_device_name(i) == DEVICES[gpu]
    )
    torch.cuda.set_device(device_idx)
    prov = _provenance("cubecl", gpu, torch, device_idx)

    cases_by_fmt = {fmt: generate_f32_cases(fmt) for fmt in FP8_FORMATS}
    torch_fp8 = {"e4m3fn": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}

    # 1. Eager CUDA decode all 256 codes.
    codes = torch.arange(256, device="cuda", dtype=torch.uint8)
    eager_decode = {}
    for fmt, dt in torch_fp8.items():
        f32_bits = codes.view(dt).to(torch.float32).view(torch.int32).cpu().tolist()
        eager_decode[fmt] = [v & 0xFFFFFFFF for v in f32_bits]

    # 2. Eager CUDA encode generated f32 cases.
    eager_enc_f32 = {}
    for fmt, dt in torch_fp8.items():
        u32s = [c["u32"] for c in cases_by_fmt[fmt]]
        i32s = [v - (1 << 32) if v >= (1 << 31) else v for v in u32s]
        t = torch.tensor(i32s, device="cuda", dtype=torch.int32).view(torch.float32)
        eager_enc_f32[fmt] = t.to(dt).view(torch.uint8).cpu().tolist()

    # 3. Eager CUDA exhaustive 65,536 f16 and bf16 encode.
    all16 = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16)
    eager_enc_16 = {}
    src16_f32_u32 = {}
    for src_name, src_dt in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        t16 = all16.view(src_dt)
        src16_f32_u32[src_name] = [
            v & 0xFFFFFFFF
            for v in t16.to(torch.float32).view(torch.int32).cpu().tolist()
        ]
        eager_enc_16[src_name] = {
            fmt: t16.to(dt).view(torch.uint8).cpu().tolist()
            for fmt, dt in torch_fp8.items()
        }

    # 4. CUDA 13.0 cuda_fp8.hpp NVRTC probe.
    nvrtc_res = _nvrtc_cuda_fp8_probe(torch, device_idx, cases_by_fmt)

    # 5. Exact reference + CubeCL minifloat.rs simulation summaries (exhaustive 16-bit!).
    # Raw u16 inputs feed independent binary16/bfloat16 Fraction decoders directly (F03),
    # without routing the mathematical oracle through PyTorch widening.
    exhaustive_16_summaries = {}
    for src_name, enc16_ref in (
        ("float16", encode_f16_bits_ref),
        ("bfloat16", encode_bf16_bits_ref),
    ):
        u32s = src16_f32_u32[src_name]
        exhaustive_16_summaries[src_name] = {}
        for fmt, default_ov in (
            ("e4m3fn", "saturate_finite"),
            ("e5m2", "overflow_to_inf"),
        ):
            ref_pytorch = [
                enc16_ref(u16, fmt, overflow=default_ov) for u16 in range(65536)
            ]
            ref_sat = [
                enc16_ref(u16, fmt, overflow="saturate_finite") for u16 in range(65536)
            ]
            sim_sat = [
                simulate_cubecl_minifloat_encode(u, fmt, overflow="saturate_finite")
                for u in u32s
            ]
            sim_py = [
                simulate_cubecl_minifloat_encode(u, fmt, overflow=default_ov)
                for u in u32s
            ]
            exhaustive_16_summaries[src_name][fmt] = {
                "eager_vs_ref": _diff_summary_16(
                    src_name, fmt, eager_enc_16[src_name][fmt], ref_pytorch, u32s
                ),
                "cuda_fp8_satfinite_vs_ref_sat": _diff_summary_16(
                    src_name,
                    fmt,
                    nvrtc_res["encode_16"][src_name][f"{fmt}_satfinite"],
                    ref_sat,
                    u32s,
                ),
                "cuda_fp8_nosat_vs_ref_pytorch": _diff_summary_16(
                    src_name,
                    fmt,
                    nvrtc_res["encode_16"][src_name][f"{fmt}_nosat"],
                    ref_pytorch,
                    u32s,
                ),
                "minifloat_sat_vs_ref_sat": _diff_summary_16(
                    src_name, fmt, sim_sat, ref_sat, u32s
                ),
                "minifloat_proposed_vs_ref_pytorch": _diff_summary_16(
                    src_name, fmt, sim_py, ref_pytorch, u32s
                ),
            }

    return {
        "provenance": prov,
        "cases_by_fmt": cases_by_fmt,
        "eager_decode_256": eager_decode,
        "eager_encode_f32": eager_enc_f32,
        "nvrtc_ptx_contains_f64": nvrtc_res["ptx_contains_f64"],
        "nvrtc_decode_256": nvrtc_res["decode_256"],
        "nvrtc_encode_f32": nvrtc_res["encode_f32"],
        "exhaustive_16_summaries": exhaustive_16_summaries,
    }


def worker_triton(gpu: str) -> dict:
    """Measure Inductor+Triton AND standalone @triton.jit kernels on `gpu`."""
    import torch
    import triton
    import triton.language as tl
    from torch.profiler import ProfilerActivity, profile

    device_idx = next(
        i
        for i in range(torch.cuda.device_count())
        if torch.cuda.get_device_name(i) == DEVICES[gpu]
    )
    torch.cuda.set_device(device_idx)
    prov = _provenance("triton", gpu, torch, device_idx)

    @triton.jit
    def _triton_enc_e5m2(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(in_ptr + offs, mask=mask)
        y = x.to(tl.float8e5)
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.jit
    def _triton_dec_e5m2(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(in_ptr + offs, mask=mask)
        y = x.to(tl.float32)
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.jit
    def _triton_enc_e4m3(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(in_ptr + offs, mask=mask)
        y = x.to(tl.float8e4nv)
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.jit
    def _triton_dec_e4m3(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(in_ptr + offs, mask=mask)
        y = x.to(tl.float32)
        tl.store(out_ptr + offs, y, mask=mask)

    cases_by_fmt = {fmt: generate_f32_cases(fmt) for fmt in FP8_FORMATS}
    torch_fp8 = {"e4m3fn": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
    triton_enc_fn = {"e4m3fn": _triton_enc_e4m3, "e5m2": _triton_enc_e5m2}
    triton_dec_fn = {"e4m3fn": _triton_dec_e4m3, "e5m2": _triton_dec_e5m2}

    def run_inductor_with_kernels(fn, arg):
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="inductor")
        _ = compiled(arg)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            out = compiled(arg)
            torch.cuda.synchronize()
        knames = sorted(
            {
                e.name
                for e in prof.events()
                if e.device_type.name == "CUDA" and e.device_time > 0
            }
        )
        return out, knames

    inductor_decode = {}
    inductor_decode_kernels = {}
    inductor_encode_f32 = {}
    inductor_encode_kernels = {}
    standalone_decode = {}
    standalone_encode_f32 = {}
    standalone_errors = {}

    codes = torch.arange(256, device="cuda", dtype=torch.uint8)
    for fmt, dt in torch_fp8.items():
        # Inductor decode.
        out_dec, knames = run_inductor_with_kernels(
            lambda x: x.to(torch.float32), codes.view(dt)
        )
        inductor_decode[fmt] = [
            v & 0xFFFFFFFF for v in out_dec.view(torch.int32).cpu().tolist()
        ]
        inductor_decode_kernels[fmt] = knames

        # Standalone Triton decode.
        try:
            st_dec = torch.empty(256, device="cuda", dtype=torch.float32)
            triton_dec_fn[fmt][(1,)](codes.view(dt), st_dec, 256, BLOCK=256)
            torch.cuda.synchronize()
            standalone_decode[fmt] = [
                v & 0xFFFFFFFF for v in st_dec.view(torch.int32).cpu().tolist()
            ]
        except Exception as exc:  # noqa: BLE001
            standalone_decode[fmt] = None
            standalone_errors[f"decode_{fmt}"] = f"{type(exc).__name__}: {exc}"

        # Inductor encode f32.
        u32s = [c["u32"] for c in cases_by_fmt[fmt]]
        i32s = [v - (1 << 32) if v >= (1 << 31) else v for v in u32s]
        t_in = torch.tensor(i32s, device="cuda", dtype=torch.int32).view(torch.float32)
        out_enc, knames = run_inductor_with_kernels(lambda x, d=dt: x.to(d), t_in)
        inductor_encode_f32[fmt] = out_enc.view(torch.uint8).cpu().tolist()
        inductor_encode_kernels[fmt] = knames

        # Standalone Triton encode f32.
        try:
            st_enc = torch.empty(len(u32s), device="cuda", dtype=dt)
            grid = ((len(u32s) + 255) // 256,)
            triton_enc_fn[fmt][grid](t_in, st_enc, len(u32s), BLOCK=256)
            torch.cuda.synchronize()
            standalone_encode_f32[fmt] = st_enc.view(torch.uint8).cpu().tolist()
        except Exception as exc:  # noqa: BLE001
            standalone_encode_f32[fmt] = None
            standalone_errors[f"encode_{fmt}"] = f"{type(exc).__name__}: {exc}"

    # Standalone Triton exhaustive f16/bf16 -> f32 -> e5m2 summary (since e4m3nv fails on sm_86).
    all16 = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16)
    triton_16_summaries = {}
    for src_name, src_dt in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        t_f32 = all16.view(src_dt).to(torch.float32)
        u32s = [v & 0xFFFFFFFF for v in t_f32.view(torch.int32).cpu().tolist()]
        triton_16_summaries[src_name] = {}
        for fmt, default_ov in (
            ("e4m3fn", "saturate_finite"),
            ("e5m2", "overflow_to_inf"),
        ):
            dt = torch_fp8[fmt]
            ref = [encode_f32_bits_ref(u, fmt, overflow=default_ov) for u in u32s]
            out_ind, _ = run_inductor_with_kernels(lambda x, d=dt: x.to(d), t_f32)
            ind_list = out_ind.view(torch.uint8).cpu().tolist()
            entry = {
                "inductor_vs_ref": _diff_summary_16(src_name, fmt, ind_list, ref, u32s)
            }
            try:
                st_out = torch.empty(65536, device="cuda", dtype=dt)
                triton_enc_fn[fmt][(256,)](t_f32, st_out, 65536, BLOCK=256)
                torch.cuda.synchronize()
                st_list = st_out.view(torch.uint8).cpu().tolist()
                entry["standalone_triton_vs_ref"] = _diff_summary_16(
                    src_name, fmt, st_list, ref, u32s
                )
                entry["inductor_equals_standalone"] = ind_list == st_list
            except Exception as exc:  # noqa: BLE001
                entry["standalone_triton_error"] = f"{type(exc).__name__}: {exc}"
            triton_16_summaries[src_name][fmt] = entry

    return {
        "provenance": prov,
        "inductor_decode_256": inductor_decode,
        "inductor_decode_kernels": inductor_decode_kernels,
        "inductor_encode_f32": inductor_encode_f32,
        "inductor_encode_kernels": inductor_encode_kernels,
        "standalone_decode_256": standalone_decode,
        "standalone_encode_f32": standalone_encode_f32,
        "standalone_errors": standalone_errors,
        "triton_16_summaries": triton_16_summaries,
    }


def _decode_diff_summary(fmt: str, got: list[int], ref: list[int]) -> dict:
    non_nan_diffs = []
    nan_diffs = []
    for code in range(256):
        if got[code] != ref[code]:
            _, kind, _ = decode_fp8_exact(code, fmt)
            rec = {
                "code": f"0x{code:02x}",
                "got": f"0x{got[code]:08x}",
                "ref": f"0x{ref[code]:08x}",
            }
            if kind == "nan":
                nan_diffs.append(rec)
            else:
                non_nan_diffs.append(rec)
    return {
        "total": 256,
        "non_nan_mismatches": len(non_nan_diffs),
        "nan_mismatches": len(nan_diffs),
        "non_nan_examples": non_nan_diffs[:8],
        "nan_diffs": nan_diffs,
    }


def run_all(gpu: str, out_path: Path) -> dict:
    p_cubecl = subprocess.run(
        [
            PYTHON["cubecl"],
            "-m",
            "cubecl_torch.testing.harnesses.fp8_probe",
            "worker",
            "cubecl",
            gpu,
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    c_res = json.loads(p_cubecl.stdout.strip().splitlines()[-1])

    p_triton = subprocess.run(
        [
            PYTHON["triton"],
            "-m",
            "cubecl_torch.testing.harnesses.fp8_probe",
            "worker",
            "triton",
            gpu,
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    t_res = json.loads(p_triton.stdout.strip().splitlines()[-1])

    # Assemble per-case full encoded-bit rows & decode/encode diff summaries.
    decode_summaries = {}
    encode_f32_rows = {}
    encode_f32_summaries = {}

    for fmt, default_ov in (("e4m3fn", "saturate_finite"), ("e5m2", "overflow_to_inf")):
        ref_dec = [decode_fp8_to_f32_bits_ref(c, fmt) for c in range(256)]
        decode_summaries[fmt] = {
            "eager_vs_ref": _decode_diff_summary(
                fmt, c_res["eager_decode_256"][fmt], ref_dec
            ),
            "cuda_fp8_vs_ref": _decode_diff_summary(
                fmt, c_res["nvrtc_decode_256"][fmt], ref_dec
            ),
            "inductor_vs_ref": _decode_diff_summary(
                fmt, t_res["inductor_decode_256"][fmt], ref_dec
            ),
            "inductor_kernels": t_res["inductor_decode_kernels"][fmt],
            "standalone_triton_vs_ref": (
                _decode_diff_summary(fmt, t_res["standalone_decode_256"][fmt], ref_dec)
                if t_res["standalone_decode_256"][fmt] is not None
                else {"error": t_res["standalone_errors"].get(f"decode_{fmt}")}
            ),
        }

        rows = []
        cases = c_res["cases_by_fmt"][fmt]
        e_list = c_res["eager_encode_f32"][fmt]
        n_sat = c_res["nvrtc_encode_f32"][fmt]["satfinite"]
        n_nosat = c_res["nvrtc_encode_f32"][fmt]["nosat"]
        ind_list = t_res["inductor_encode_f32"][fmt]
        st_list = t_res["standalone_encode_f32"][fmt]

        counts = {
            "eager_vs_ref_non_nan": 0,
            "minifloat_sat_vs_ref_sat": 0,
            "minifloat_proposed_vs_ref": 0,
            "inductor_vs_ref_non_nan": 0,
            "inductor_vs_ref_nan": 0,
            "standalone_vs_inductor": 0,
        }
        for idx, case in enumerate(cases):
            u = case["u32"]
            ref_py = encode_f32_bits_ref(u, fmt, overflow=default_ov)
            ref_sat = encode_f32_bits_ref(u, fmt, overflow="saturate_finite")
            mf_sat = simulate_cubecl_minifloat_encode(
                u, fmt, overflow="saturate_finite"
            )
            mf_prop = simulate_cubecl_minifloat_encode(u, fmt, overflow=default_ov)
            row = {
                "label": case["label"],
                "u32_hex": case["u32_hex"],
                "value_str": case["value_str"],
                "kind": case["kind"],
                "ref_pytorch": f"0x{ref_py:02x}",
                "ref_satfinite": f"0x{ref_sat:02x}",
                "eager": f"0x{e_list[idx]:02x}",
                "inductor": f"0x{ind_list[idx]:02x}",
                "standalone_triton": (
                    f"0x{st_list[idx]:02x}" if st_list is not None else None
                ),
                "cuda_fp8_satfinite": f"0x{n_sat[idx]:02x}",
                "cuda_fp8_nosat": f"0x{n_nosat[idx]:02x}",
                "minifloat_sat": f"0x{mf_sat:02x}",
                "minifloat_proposed": f"0x{mf_prop:02x}",
            }
            rows.append(row)
            if case["kind"] != "nan" and e_list[idx] != ref_py:
                counts["eager_vs_ref_non_nan"] += 1
            if mf_sat != ref_sat:
                counts["minifloat_sat_vs_ref_sat"] += 1
            if mf_prop != ref_py:
                counts["minifloat_proposed_vs_ref"] += 1
            if ind_list[idx] != ref_py:
                if case["kind"] == "nan":
                    counts["inductor_vs_ref_nan"] += 1
                else:
                    counts["inductor_vs_ref_non_nan"] += 1
            if st_list is not None and st_list[idx] != ind_list[idx]:
                counts["standalone_vs_inductor"] += 1

        encode_f32_rows[fmt] = rows
        encode_f32_summaries[fmt] = {
            "total_cases": len(rows),
            "inductor_kernels": t_res["inductor_encode_kernels"][fmt],
            "standalone_error": t_res["standalone_errors"].get(f"encode_{fmt}"),
            "mismatch_counts": counts,
        }

    result = {
        "schema_version": 1,
        "gpu": gpu,
        "provenance": {
            "cubecl_env": c_res["provenance"],
            "triton_env": t_res["provenance"],
        },
        "nvrtc_ptx_contains_f64": c_res["nvrtc_ptx_contains_f64"],
        "decode_256_summaries": decode_summaries,
        "decode_256_raw": {
            "eager": {
                fmt: [f"0x{v:08x}" for v in vals]
                for fmt, vals in c_res["eager_decode_256"].items()
            },
            "cuda_fp8": {
                fmt: [f"0x{v:08x}" for v in vals]
                for fmt, vals in c_res["nvrtc_decode_256"].items()
            },
            "inductor": {
                fmt: [f"0x{v:08x}" for v in vals]
                for fmt, vals in t_res["inductor_decode_256"].items()
            },
            "standalone_triton": {
                fmt: ([f"0x{v:08x}" for v in vals] if vals is not None else None)
                for fmt, vals in t_res["standalone_decode_256"].items()
            },
        },
        "encode_f32_summaries": encode_f32_summaries,
        "encode_f32_rows": encode_f32_rows,
        "exhaustive_16_summaries": {
            "cubecl_env": c_res["exhaustive_16_summaries"],
            "triton_env": t_res["triton_16_summaries"],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("worker")
    w.add_argument("backend", choices=("cubecl", "triton"))
    w.add_argument("gpu", choices=sorted(DEVICES))
    r = sub.add_parser("run")
    r.add_argument("--gpu", choices=sorted(DEVICES), default="3080")
    r.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "worker":
        fn = worker_cubecl if args.backend == "cubecl" else worker_triton
        print(json.dumps(fn(args.gpu)))
        return 0
    res = run_all(args.gpu, Path(args.out))
    print(
        json.dumps(
            {
                "nvrtc_ptx_contains_f64": res["nvrtc_ptx_contains_f64"],
                "decode_256_summaries": res["decode_256_summaries"],
                "encode_f32_summaries": res["encode_f32_summaries"],
                "exhaustive_16_summaries": res["exhaustive_16_summaries"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
