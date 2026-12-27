"""Independent unsigned Python reference for Random123 Philox4x32-10 RNG ops.

Matches the native 32-bit UMulHiOp Philox4x32-10 kernels in
``cubecl_torch/native/src/effects.rs`` across scalar and vectorized plans.
"""

import math
import struct

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
MASK = MASK32


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def philox_words(seed: int, counter: int) -> list[int]:
    c = [counter & MASK32, (counter >> 32) & MASK32, 0, 0]
    k = [seed & MASK32, (seed >> 32) & MASK32]
    for r in range(10):
        p0 = c[0] * 0xD2511F53
        p1 = c[2] * 0xCD9E8D57
        c = [
            ((p1 >> 32) ^ c[1] ^ k[0]) & MASK32,
            p1 & MASK32,
            ((p0 >> 32) ^ c[3] ^ k[1]) & MASK32,
            p0 & MASK32,
        ]
        if r < 9:
            k = [(k[0] + 0x9E3779B9) & MASK32, (k[1] + 0xBB67AE85) & MASK32]
    return c


def uniform_scalar(seed: int, counter: int) -> float:
    """Legacy per-counter word-0 top-24-bit uniform (philox4x32_10_top24)."""
    return (philox_words(seed, counter & MASK32)[0] >> 8) / 16777216


def uniform(seed: int, counter: int) -> float:
    """Quad-indexed top-24-bit uniform in [0, 1) (philox4x32_10_4x_top24)."""
    ctr = counter & MASK32
    return (philox_words(seed, ctr >> 2)[ctr & 3] >> 8) / 16777216


def _word_to_open01_f32(word: int) -> float:
    scale = _f32(1.0 / 4294967296.0)
    half = _f32(0.5 / 4294967296.0)
    return _f32(_f32(_f32(float(word & MASK32)) * scale) + half)


def normal(seed: int, counter: int) -> float:
    """Quad-indexed open-interval Box-Muller N(0, 1) (philox4x32_10_4x_box_muller)."""
    ctr = counter & MASK32
    words = philox_words(seed, ctr >> 2)
    pair = (ctr & 2) >> 1
    w_a = words[2 * pair]
    w_b = words[2 * pair + 1]
    u1 = _word_to_open01_f32(w_a)
    u2 = _word_to_open01_f32(w_b)
    r = _f32(math.sqrt(_f32(-2.0 * _f32(math.log(u1)))))
    th = _f32(_f32(math.tau) * u2)
    trig = _f32(math.sin(th)) if (ctr & 1) else _f32(math.cos(th))
    return _f32(r * trig)


def randint64(seed: int, counter: int, low: int, high: int) -> int:
    """Pair-indexed UB-free unsigned-mod int64 in [low, high) (philox4x32_10_2x_mod_u64)."""
    ctr = counter & MASK32
    words = philox_words(seed, ctr >> 1)
    half = ctr & 1
    bits = (words[2 * half] & MASK32) | ((words[2 * half + 1] & MASK32) << 32)
    low_u = low & MASK64
    high_u = high & MASK64
    rng = (high_u - low_u) & MASK64
    safe_rng = 1 if rng == 0 else rng
    res_u = (low_u + (bits % safe_rng)) & MASK64
    return res_u - (1 << 64) if res_u >= (1 << 63) else res_u


assert philox_words(0, 0) == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
