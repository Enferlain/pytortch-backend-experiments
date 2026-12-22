"""IEEE float64 storage, compute, bit-level ops, effects, and ABI qualification.

OpenSpec change ``float64-storage`` (bead ``4x9.11.3``, Track A Change C).

Separates numerical verification by operation class:
1. Exact-bit operations (bitcast, signbit, copysign, nextafter, ldexp, frexp,
   neg, abs, rounding, fmod/remainder, minimum/maximum on -0.0/+0.0/NaN,
   exact casts) -> exact int64/bool/int32 bit equality.
2. ULP-sensitive operations (IEEE binary64 arithmetic and all 24 transcendentals)
   -> measured in binary64 ULPs against an independent 60-digit Decimal/Fraction
   oracle plus pinned PyTorch eager CUDA.
3. Explicit and fused ``float64 -> float16/bfloat16`` conversion boundaries
   around double-rounding-sensitive midpoints (``LowerWideBf16CastPass`` and
   CUDA ``__double2half``) under both ``emulate_precision_casts=False`` and
   ``True``.
4. Runtime ABI enforcement (dtype, mandatory 16B alignment for ``w=2``,
   backing-storage span, aliasing), ``masked``/indirect/RNG/``atomic_add``,
   and forced ``w=1`` vs ``w=2`` tail/canary equivalence + ``w=4,8`` refusal.
"""

import pytest
import torch

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor import legality
from cubecl_torch.runtime import rules
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.testing.fixtures import run_python

_SUBPROCESS_HELPERS = """
import decimal
import math
import struct
from fractions import Fraction

import torch
import torch.nn.functional as F
from torch._inductor import config as inductor_config

import cubecl_torch.inductor as ci
from cubecl_torch.testing.fixtures import native_launches

def _pick_device():
    for i in range(torch.cuda.device_count()):
        if "3080" in torch.cuda.get_device_name(i):
            torch.cuda.set_device(i)
            return torch.device(f"cuda:{i}")
    torch.cuda.set_device(0)
    return torch.device("cuda:0")

DEV = _pick_device()

def f64_bits(t):
    return t.contiguous().view(torch.int64)

def ordered_f64_int(x: float) -> int:
    b = struct.unpack("<q", struct.pack("<d", x))[0]
    return b if b >= 0 else -(b & ((1 << 63) - 1))

def ulp_distance_f64(a: float, b: float) -> int:
    if math.isnan(a) and math.isnan(b):
        return 0
    if math.isnan(a) or math.isnan(b):
        return 1 << 62
    if math.isinf(a) or math.isinf(b):
        return 0 if a == b else (1 << 62)
    return abs(ordered_f64_int(a) - ordered_f64_int(b))

def compile_and_run(fn, *args, tuning="baseline", dynamic=False, require_launch=True, check_repeat=True):
    torch._dynamo.reset()
    backend = (
        ci.compile_backend
        if tuning == "first_use"
        else (lambda gm, inp: ci.compile_backend(gm, inp, tuning=tuning))
    )
    compiled = torch.compile(fn, backend=backend, dynamic=dynamic)
    got1 = compiled(*args)
    torch.cuda.synchronize(DEV)
    before = native_launches()
    got2 = compiled(*args)
    torch.cuda.synchronize(DEV)
    launches = native_launches() - before
    if require_launch:
        assert launches > 0, f"expected native CubeCL launch, got {launches}"
    def _same_tree(a, b):
        if isinstance(a, tuple):
            assert isinstance(b, tuple) and len(a) == len(b)
            for x, y in zip(a, b):
                _same_tree(x, y)
            return
        assert a.dtype == b.dtype and a.shape == b.shape
        if not check_repeat:
            return
        if a.dtype == torch.float64:
            assert torch.equal(f64_bits(a), f64_bits(b))
        elif a.dtype == torch.float32:
            assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
        elif a.dtype in (torch.float16, torch.bfloat16):
            assert torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
        else:
            assert torch.equal(a, b)
    _same_tree(got1, got2)
    return got1, launches
"""


def _rtx3080_or_default_device() -> torch.device:
    for i in range(torch.cuda.device_count()):
        if "3080" in torch.cuda.get_device_name(i):
            return torch.device(f"cuda:{i}")
    return torch.device("cuda:0")


def _f64_copy_descriptor() -> dict:
    n = rules.scalar(0)
    buf = {
        "dtype": "float64",
        "offset": rules.constant(0),
        "size": [n],
        "stride": [rules.constant(1)],
    }
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n,
        "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
        "buffers": [{"access": "read", **buf}, {"access": "write", **buf}],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": {"op": "linear"},
                "dtype": "float64",
                "semantic_dtype": "float64",
            },
            {
                "op": "store",
                "args": ["x"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": "float64",
                "semantic_dtype": "float64",
            },
        ],
    }


def _f64_mixed_descriptor(
    src_dtype: str, dst_dtype: str, op_kind: str = "cast"
) -> dict:
    n = rules.scalar(0)
    in_buf = {
        "access": "read",
        "dtype": src_dtype,
        "offset": rules.constant(0),
        "size": [n],
        "stride": [rules.constant(1)],
    }
    out_buf = {
        "access": "write",
        "dtype": dst_dtype,
        "offset": rules.constant(0),
        "size": [n],
        "stride": [rules.constant(1)],
    }
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n,
        "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
        "buffers": [in_buf, out_buf],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": {"op": "linear"},
                "dtype": src_dtype,
                "semantic_dtype": src_dtype,
            },
            {
                "id": "y",
                "op": op_kind,
                "args": ["x"],
                "dtype": dst_dtype,
                "semantic_dtype": dst_dtype,
            },
            {
                "op": "store",
                "args": ["y"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": dst_dtype,
                "semantic_dtype": dst_dtype,
            },
        ],
    }


def test_float64_runtime_abi_guards_and_width_limits(tmp_path):
    """Direct LoadedKernel ABI guards (dtype, w=2 alignment, span, alias)
    and width > 2 refusal across both Python legality and Rust plan.rs."""
    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path / "cache")
    sem = _f64_copy_descriptor()

    # Width 4 and 8 exceed 16-byte transaction ceiling for 8-byte float64.
    x_ok = torch.arange(32, dtype=torch.float64, device=dev)
    y_ok = torch.empty_like(x_ok)
    target = {"device_max_threads": 1024, "plane_width": 32}
    for bad_w in (4, 8):
        plan = PhysicalCandidate("vector_pointwise", vector_width=bad_w)
        assert (
            legality.structural_reason(plan, sem, (32,), (x_ok, y_ok), target)
            is not None
        )
        with pytest.raises(RuntimeError, match="vector storage width"):
            compile_descriptor(sem, plan.to_dict(), cache=cache)

    # Misaligned 8-byte pointer is rejected by legality for w=2.
    x_mis = torch.arange(34, dtype=torch.float64, device=dev)[1:33]
    assert x_mis.data_ptr() % 16 == 8
    plan_w2 = PhysicalCandidate("vector_pointwise", vector_width=2)
    assert (
        legality.structural_reason(plan_w2, sem, (32,), (x_mis, y_ok), target)
        is not None
    )

    # Compile scalar (w=1) and vector (w=2) artifacts directly.
    art_w1 = compile_descriptor(
        sem, PhysicalCandidate("scalar_pointwise_baseline").to_dict(), cache=cache
    ).artifact
    art_w2 = compile_descriptor(
        sem,
        PhysicalCandidate("vector_pointwise", vector_width=2).to_dict(),
        cache=cache,
    ).artifact
    assert art_w2.tensors[0].alignment == 16
    assert art_w2.tensors[1].alignment == 16

    k_w1 = LoadedKernel(art_w1, device=dev)
    k_w2 = LoadedKernel(art_w2, device=dev)

    # 1. Dtype mismatch (float32 or int64 passed for float64) -> refused pre-enqueue.
    for bad_dtype in (torch.float32, torch.int64):
        bad_in = torch.zeros(16, dtype=bad_dtype, device=dev)
        bad_out = torch.zeros(16, dtype=torch.float64, device=dev)
        with pytest.raises(LaunchContractError):
            k_w1((16,), bad_in, bad_out)
        with pytest.raises(LaunchContractError):
            k_w1((16,), bad_out, bad_in)

    # 2. Mandatory 16-byte alignment for w=2 -> misaligned input or output refused pre-enqueue.
    base = torch.arange(20, dtype=torch.float64, device=dev)
    mis = base[1:17]
    aligned = torch.empty(16, dtype=torch.float64, device=dev)
    assert mis.data_ptr() % 16 == 8
    with pytest.raises(LaunchContractError):
        k_w2((16,), mis, aligned)
    with pytest.raises(LaunchContractError):
        k_w2((16,), aligned, mis)

    # 3. Aliasing (same buffer or overlapping slices) -> refused pre-enqueue.
    with pytest.raises(LaunchContractError):
        k_w1((16,), aligned, aligned)
    with pytest.raises(LaunchContractError):
        k_w1((8,), base[0:8], base[4:12])

    # 4. Backing-storage byte-span guard (storage_offset + size exceeds backing storage) -> refused.
    off_desc = _f64_copy_descriptor()
    off_desc["scalars"].append({"id": 1, "dtype": "int64", "positive": False})
    off_desc["buffers"][1]["offset"] = rules.scalar(1)
    k_off = LoadedKernel(
        compile_descriptor(
            off_desc,
            PhysicalCandidate("scalar_pointwise_baseline").to_dict(),
            cache=cache,
        ).artifact,
        device=dev,
    )
    small_storage = torch.empty(16, dtype=torch.float64, device=dev).untyped_storage()
    undersized_view = torch.empty(0, dtype=torch.float64, device=dev).set_(
        small_storage, storage_offset=8, size=(16,), stride=(1,)
    )
    with pytest.raises(LaunchContractError) as exc:
        k_off((16, 8), aligned, undersized_view)
    assert exc.value.kind == "layout"
    assert k_w1.launch_count == 0
    assert k_w2.launch_count == 0
    assert k_off.launch_count == 0

    # 5. Valid w=1 and w=2 launches succeed bit-for-bit.
    src = torch.tensor(
        [1.0 + 2.0**-52, -0.0, float("inf"), float("-inf"), 2.0**-1074, -1.25] * 3,
        dtype=torch.float64,
        device=dev,
    )[:16]
    out1 = torch.empty_like(src)
    out2 = torch.empty_like(src)
    k_w1((16,), src, out1)
    k_w2((16,), src, out2)
    torch.cuda.synchronize(dev)
    assert torch.equal(out1.view(torch.int64), src.view(torch.int64))
    assert torch.equal(out2.view(torch.int64), src.view(torch.int64))


def test_float64_exact_bit_operations(tmp_path):
    """Exact-bit float64 operations: bitcast, signbit, copysign, nextafter,
    ldexp (native LdexpOp incl. counterexample ldexp(1.375, -51) at n=-1023),
    frexp, minimum/maximum (-0.0 vs +0.0 and NaN on sm_86), rounding, fmod,
    remainder, comparisons, and predicates."""
    code = (
        _SUBPROCESS_HELPERS
        + """
# 1. to_dtype_bitcast float64 <-> int64 (exact raw 64-bit round trip, incl. signed zero & NaN payloads)
raw_bits = torch.tensor([
    0x0000_0000_0000_0000,   # +0.0
    -0x8000_0000_0000_0000,  # -0.0
    0x0000_0000_0000_0001,   # smallest +subnormal 2^-1074
    0x000f_ffff_ffff_ffff,   # largest +subnormal
    0x0010_0000_0000_0000,   # smallest +normal 2^-1022
    0x3ff0_0000_0000_0001,   # 1.0 + 2^-52
    0x7fef_ffff_ffff_ffff,   # max finite
    0x7ff0_0000_0000_0000,   # +inf
    -0x0010_0000_0000_0000,  # -inf (0xfff0_0000_0000_0000)
    0x7ff8_0000_0000_0001,   # +qNaN with payload
    -0x0007_ffff_ffff_fffe,  # -qNaN with payload
], dtype=torch.int64, device=DEV)

got_f, _ = compile_and_run(lambda b: (b ^ 0).view(torch.float64).clone().view(torch.int64), raw_bits)
assert torch.equal(got_f, raw_bits)

f_vals = raw_bits.view(torch.float64)
got_b, _ = compile_and_run(lambda x: (x.view(torch.int64) ^ 0x1234_5678_9abc_def0).view(torch.float64), f_vals)
assert torch.equal(f64_bits(got_b), raw_bits ^ 0x1234_5678_9abc_def0)

# 2. signbit (exact bool across +0.0, -0.0, subnormals, +-inf, +-NaN)
got_sb, _ = compile_and_run(torch.signbit, f_vals)
assert torch.equal(got_sb, torch.signbit(f_vals))

# 3. copysign (exact 64-bit bits across all sign/magnitude combinations)
cs_x = torch.tensor([1.0 + 2.0**-52, -1.5, 0.0, -0.0, float("inf"), float("-inf"), 2.0**-1074, -2.0**-1022], dtype=torch.float64, device=DEV)
cs_y = torch.tensor([-1.0, 2.0, -0.0, 0.0, -3.0, 4.0, -0.0, 1.0], dtype=torch.float64, device=DEV)
got_cs, _ = compile_and_run(torch.copysign, cs_x, cs_y)
assert torch.equal(f64_bits(got_cs), f64_bits(torch.copysign(cs_x, cs_y)))

# 4. nextafter (exact 64-bit step across subnormals, normal boundary, 1.0, max, inf, eq, NaN)
na_x = torch.tensor([0.0, -0.0, 2.0**-1074, -2.0**-1074, 2.0**-1022, 1.0, 1.0, float("inf"), 1.5, float("nan")], dtype=torch.float64, device=DEV)
na_y = torch.tensor([1.0, -1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.5, 1.0], dtype=torch.float64, device=DEV)
got_na, _ = compile_and_run(torch.nextafter, na_x, na_y)
want_na = torch.nextafter(na_x, na_y)
nan_mask = torch.isnan(want_na)
assert torch.equal(torch.isnan(got_na), nan_mask)
assert torch.equal(f64_bits(got_na)[~nan_mask], f64_bits(want_na)[~nan_mask])

# 5. ldexp (native LdexpOp): includes exact review counterexample ldexp(1.375, -51) at n = -1023
#    and both int32 and int64 exponents including extreme wrap values.
ld_x = torch.tensor([
    math.ldexp(1.375, -51),  # review counterexample -> 0x0.0000000000001p-1022
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    2.0**-1022, 2.0**-1022, 2.0**-1074,
    -0.0, 0.0, float("inf"), float("-inf"), float("nan"),
    1.0 + 2.0**-52, -1.5,
], dtype=torch.float64, device=DEV)
ld_n32 = torch.tensor([
    -1023, -1074, -1075, 1023, 1024, -2**31, 2**31 - 1,
    -52, 1022, 2097,
    1000, -1000, -1000, -1000, 5,
    500, -500,
], dtype=torch.int32, device=DEV)
got_ld32, _ = compile_and_run(torch.ldexp, ld_x, ld_n32)
want_ld32 = torch.ldexp(ld_x, ld_n32)
assert got_ld32[0].item() == float.fromhex("0x0.0000000000001p-1022"), got_ld32[0].item().hex()
nan_m = torch.isnan(want_ld32)
assert torch.equal(torch.isnan(got_ld32), nan_m)
assert torch.equal(f64_bits(got_ld32)[~nan_m], f64_bits(want_ld32)[~nan_m])

ld_n64 = torch.tensor([
    -1023, -1074, -1075, 1023, 1024, 2**32 + 1, -2**32 - 1,
    -52, 1022, 2097,
    1000, -1000, -1000, -1000, 5,
    500, -500,
], dtype=torch.int64, device=DEV)
got_ld64, _ = compile_and_run(torch.ldexp, ld_x, ld_n64)
want_ld64 = torch.ldexp(ld_x, ld_n64)
assert got_ld64[5].item() == 2.0 and got_ld64[6].item() == 0.5
nan_m64 = torch.isnan(want_ld64)
assert torch.equal(torch.isnan(got_ld64), nan_m64)
assert torch.equal(f64_bits(got_ld64)[~nan_m64], f64_bits(want_ld64)[~nan_m64])

# 6. frexp (64-bit musl decomposition): normals, subnormals, +-0.0, +-inf, NaN
fx = torch.tensor([
    0.0, -0.0, 1.0, -1.0, 1.0 + 2.0**-52, 2.0**-1074, -2.0**-1050,
    (1.0 - 2.0**-52) * 2.0**-1022, 2.0**-1022, 1.7976931348623157e+308,
    float("inf"), float("-inf"), float("nan"),
], dtype=torch.float64, device=DEV)
(got_fm, got_fe), _ = compile_and_run(torch.frexp, fx)
want_fm, want_fe = torch.frexp(fx)
assert got_fe.dtype == torch.int32
assert torch.equal(got_fe, want_fe)
nan_fx = torch.isnan(want_fm)
assert torch.equal(torch.isnan(got_fm), nan_fx)
assert torch.equal(f64_bits(got_fm)[~nan_fx], f64_bits(want_fm)[~nan_fx])

# 7. minimum / maximum on sm_86: BOTH orders of (+0.0, -0.0) and NaN propagation!
ex_a = torch.tensor([0.0, -0.0, 1.0, float("nan"), 1.0, float("nan"), -2.5, float("inf")], dtype=torch.float64, device=DEV)
ex_b = torch.tensor([-0.0, 0.0, float("nan"), 1.0, 2.0, float("nan"), -2.5, -float("inf")], dtype=torch.float64, device=DEV)
for op_name, fn in (("minimum", torch.minimum), ("maximum", torch.maximum)):
    got_ex, _ = compile_and_run(fn, ex_a, ex_b)
    want_ex = fn(ex_a, ex_b)
    nan_ex = torch.isnan(want_ex)
    assert torch.equal(torch.isnan(got_ex), nan_ex), f"{op_name} NaN mismatch"
    assert torch.equal(f64_bits(got_ex)[~nan_ex], f64_bits(want_ex)[~nan_ex]), (
        f"{op_name} signed-zero/extrema bit mismatch: "
        f"got={[hex(v & 0xffffffffffffffff) for v in f64_bits(got_ex).tolist()]} "
        f"want={[hex(v & 0xffffffffffffffff) for v in f64_bits(want_ex).tolist()]}"
    )

# 8. neg, abs, floor, ceil, trunc, round, fmod, remainder, comparisons, isnan, isinf
rv = torch.tensor([-3.5, -2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.5, 1.0 + 2.0**-52, float("inf"), float("-inf"), float("nan")], dtype=torch.float64, device=DEV)
for fn in (torch.neg, torch.abs, torch.floor, torch.ceil, torch.trunc, torch.round):
    got, _ = compile_and_run(fn, rv)
    want = fn(rv)
    nm = torch.isnan(want)
    assert torch.equal(torch.isnan(got), nm)
    assert torch.equal(f64_bits(got)[~nm], f64_bits(want)[~nm])

rem_a = torch.tensor([7.5, -7.5, 7.5, -7.5, 1e100 + 1.5, -0.0, 0.0], dtype=torch.float64, device=DEV)
rem_b = torch.tensor([2.5, 2.5, -2.5, -2.5, 3.0, 2.0, -2.0], dtype=torch.float64, device=DEV)
for fn in (torch.fmod, torch.remainder):
    got, _ = compile_and_run(fn, rem_a, rem_b)
    want = fn(rem_a, rem_b)
    assert torch.equal(f64_bits(got), f64_bits(want))

for fn in (torch.isnan, torch.isinf):
    got, _ = compile_and_run(fn, rv)
    assert torch.equal(got, fn(rv))
for fn in (torch.eq, torch.ne, torch.lt, torch.le, torch.gt, torch.ge):
    got, _ = compile_and_run(fn, ex_a, ex_b)
    assert torch.equal(got, fn(ex_a, ex_b))

print(json.dumps({"ok": True}))
"""
    )
    out = run_python(code, tmp_path)
    assert out["ok"] is True


def test_float64_ulp_sensitive_arithmetic_and_transcendentals(tmp_path):
    """Binary64 ULP-measured qualification of arithmetic and all 24 transcendentals
    against an independent 60-digit Decimal/Fraction oracle and eager CUDA."""
    code = (
        _SUBPROCESS_HELPERS
        + """
decimal.getcontext().prec = 60
D = decimal.Decimal

def d_from_f64(x: float) -> decimal.Decimal:
    # Exact decimal value of the binary64 rational!
    f = Fraction(x)
    return D(f.numerator) / D(f.denominator)

def d_exp(x: decimal.Decimal) -> decimal.Decimal:
    return x.exp()

def d_ln(x: decimal.Decimal) -> decimal.Decimal:
    return x.ln()

def d_sin_cos(x: decimal.Decimal):
    # High-precision Taylor series after small argument (|x| <= 3.0)
    term_s = x
    s = x
    term_c = D(1)
    c = D(1)
    x2 = x * x
    for k in range(1, 45):
        term_c = -term_c * x2 / D((2 * k - 1) * (2 * k))
        c += term_c
        term_s = -term_s * x2 / D((2 * k) * (2 * k + 1))
        s += term_s
    return s, c

def d_erf(x: decimal.Decimal) -> decimal.Decimal:
    # erf(x) = 2/sqrt(pi) * sum_{n>=0} (-1)^n x^(2n+1) / (n! * (2n+1))
    # Compute pi to 60 digits via Machin's formula: pi/4 = 4*atan(1/5) - atan(1/239)
    def d_atan_small(z):
        t = z
        acc = z
        z2 = z * z
        for k in range(1, 60):
            t = -t * z2
            acc += t / D(2 * k + 1)
        return acc
    pi = D(4) * (D(4) * d_atan_small(D(1) / D(5)) - d_atan_small(D(1) / D(239)))
    term = x
    acc = x
    x2 = x * x
    for n in range(1, 70):
        term = -term * x2 / D(n)
        acc += term / D(2 * n + 1)
    return (D(2) / pi.sqrt()) * acc

# Verify ordered_f64_int / ulp_distance_f64 across signed zero and subnormals.
assert ulp_distance_f64(0.0, -0.0) == 0
assert ulp_distance_f64(2.0**-1074, -2.0**-1074) == 2

# 1. Exact IEEE binary64 arithmetic (0 ULP vs exact Fraction/Decimal, distinguishing from float32!)
a_list = [1.0 + 2.0**-52, 1.0 + 2.0**-40, -3.141592653589793, 1e100, 1e-100, 2.0**-500, 0.3, 1.0 + 2.0**-27]
b_list = [2.0**-52, -2.0**-40, 2.718281828459045, 1e86, 3.0e-100, 2.0**-520, 0.7, 1.0 - 2.0**-27]
c_list = [1e-15, 0.5, -1.0, 1e90, 2e-100, 2.0**-510, -0.1, -1.0]
ta = torch.tensor(a_list, dtype=torch.float64, device=DEV)
tb = torch.tensor(b_list, dtype=torch.float64, device=DEV)
tc = torch.tensor(c_list, dtype=torch.float64, device=DEV)

for name, fn, oracle in [
    ("add", lambda x, y: x + y, lambda x, y: float(Fraction(x) + Fraction(y))),
    ("sub", lambda x, y: x - y, lambda x, y: float(Fraction(x) - Fraction(y))),
    ("mul", lambda x, y: x * y, lambda x, y: float(Fraction(x) * Fraction(y))),
    ("truediv", lambda x, y: x / y, lambda x, y: float(Fraction(x) / Fraction(y))),
]:
    got, _ = compile_and_run(fn, ta, tb)
    for g, x, y in zip(got.tolist(), a_list, b_list):
        exact = oracle(x, y)
        assert ulp_distance_f64(g, exact) == 0, f"{name}({x}, {y}): got={g.hex()} exact={exact.hex()}"

# Verify 53-bit precision directly (would collapse to 1.0 in float32!)
got_53, _ = compile_and_run(lambda x, y: (x + y) - x, torch.ones(16, dtype=torch.float64, device=DEV), torch.full((16,), 2.0**-52, dtype=torch.float64, device=DEV))
assert torch.equal(f64_bits(got_53), f64_bits(torch.full((16,), 2.0**-52, dtype=torch.float64, device=DEV)))

# FMA (single rounding vs double rounding: (1+2^-27)*(1-2^-27) - 1 == -2^-54, whereas mul+add gives 0.0!)
got_fma, _ = compile_and_run(lambda x, y, z: torch.addcmul(z, x, y), ta, tb, tc)
assert got_fma[-1].item() == -(2.0**-54), f"fma double-rounded: got={got_fma[-1].item().hex()}"
for g, x, y, z in zip(got_fma.tolist(), a_list, b_list, c_list):
    exact = float(Fraction(x) * Fraction(y) + Fraction(z))
    assert ulp_distance_f64(g, exact) == 0, f"fma({x},{y},{z}): got={g.hex()} exact={exact.hex()}"

# sqrt, reciprocal, rsqrt, sigmoid
pos = torch.tensor([0.25, 0.5, 1.0 + 2.0**-52, 2.0, 3.0, 10.0, 1e-100, 1e100], dtype=torch.float64, device=DEV)
got_sqrt, _ = compile_and_run(torch.sqrt, pos)
for g, x in zip(got_sqrt.tolist(), pos.tolist()):
    exact = float(d_from_f64(x).sqrt())
    assert ulp_distance_f64(g, exact) == 0, f"sqrt({x}): got={g.hex()} exact={exact.hex()}"

got_rec, _ = compile_and_run(torch.reciprocal, pos)
for g, x in zip(got_rec.tolist(), pos.tolist()):
    exact = float(Fraction(1) / Fraction(x))
    assert ulp_distance_f64(g, exact) == 0, f"reciprocal({x}): got={g.hex()} exact={exact.hex()}"

for name, fn, max_ulps in [
    ("rsqrt", torch.rsqrt, 2),
    ("sigmoid", torch.sigmoid, 2),
    ("square", torch.square, 0),
    ("relu", torch.relu, 0),
]:
    got, _ = compile_and_run(fn, pos)
    want = fn(pos)
    worst = max(ulp_distance_f64(g, w) for g, w in zip(got.tolist(), want.tolist()))
    assert worst <= max_ulps, f"{name}: worst={worst} ULPs > {max_ulps}"

# 2. Representative transcendentals against independent 60-digit Decimal oracle (ULP-measured!)
tx_small = torch.tensor([-2.0, -0.75, -0.1, 0.0, 0.1, 0.5, 1.0 + 2.0**-40, 1.75], dtype=torch.float64, device=DEV)
tx_pos = torch.tensor([0.1, 0.5, 1.0 + 2.0**-40, 2.5, 10.0, 100.0], dtype=torch.float64, device=DEV)

for name, fn, inp, oracle, max_ulps in [
    ("exp", torch.exp, tx_small, lambda x: float(d_exp(d_from_f64(x))), 2),
    ("expm1", torch.expm1, tx_small, lambda x: float(d_exp(d_from_f64(x)) - D(1)), 2),
    ("exp2", torch.exp2, tx_small, lambda x: float(d_exp(d_from_f64(x) * D(2).ln())), 2),
    ("log", torch.log, tx_pos, lambda x: float(d_ln(d_from_f64(x))), 2),
    ("log2", torch.log2, tx_pos, lambda x: float(d_ln(d_from_f64(x)) / D(2).ln()), 2),
    ("log10", torch.log10, tx_pos, lambda x: float(d_from_f64(x).log10()), 2),
    ("log1p", torch.log1p, tx_pos, lambda x: float((D(1) + d_from_f64(x)).ln()), 2),
    ("sin", torch.sin, tx_small, lambda x: float(d_sin_cos(d_from_f64(x))[0]), 2),
    ("cos", torch.cos, tx_small, lambda x: float(d_sin_cos(d_from_f64(x))[1]), 2),
    ("tan", torch.tan, tx_small, lambda x: float(d_sin_cos(d_from_f64(x))[0] / d_sin_cos(d_from_f64(x))[1]), 3),
    ("sinh", torch.sinh, tx_small, lambda x: float((d_exp(d_from_f64(x)) - d_exp(-d_from_f64(x))) / D(2)), 2),
    ("cosh", torch.cosh, tx_small, lambda x: float((d_exp(d_from_f64(x)) + d_exp(-d_from_f64(x))) / D(2)), 2),
    ("tanh", torch.tanh, tx_small, lambda x: float((d_exp(d_from_f64(x)) - d_exp(-d_from_f64(x))) / (d_exp(d_from_f64(x)) + d_exp(-d_from_f64(x)))), 3),
    ("erf", torch.erf, tx_small, lambda x: float(d_erf(d_from_f64(x))), 3),
    ("erfc", torch.erfc, tx_small, lambda x: float(D(1) - d_erf(d_from_f64(x))), 4),
]:
    got, _ = compile_and_run(fn, inp)
    worst = max(ulp_distance_f64(g, oracle(x)) for g, x in zip(got.tolist(), inp.tolist()))
    assert worst <= max_ulps, f"{name} vs 60-digit Decimal oracle: worst={worst} ULPs > {max_ulps}"

# 3. Complete 24-transcendental sweep vs eager CUDA in binary64 ULPs
unit_open = torch.tensor([-0.9, -0.5, -0.1, 0.0, 0.1, 0.5, 0.9], dtype=torch.float64, device=DEV)
ge_one = torch.tensor([1.0, 1.0 + 2.0**-40, 1.5, 3.0, 10.0, 100.0], dtype=torch.float64, device=DEV)
for name, fn, inp in [
    ("asin", torch.asin, unit_open),
    ("acos", torch.acos, unit_open),
    ("atan", torch.atan, tx_small),
    ("asinh", torch.asinh, tx_small),
    ("acosh", torch.acosh, ge_one),
    ("atanh", torch.atanh, unit_open),
    ("erfinv", torch.erfinv, unit_open),
    ("lgamma", torch.lgamma, tx_pos),
]:
    got, _ = compile_and_run(fn, inp)
    want = fn(inp)
    worst = max(ulp_distance_f64(g, w) for g, w in zip(got.tolist(), want.tolist()))
    assert worst <= 2, f"{name} vs eager CUDA: worst={worst} ULPs > 2"

# Binary transcendentals: pow, atan2, hypot
p_a = torch.tensor([0.5, 1.5, 2.0 + 2.0**-40, 3.0, 10.0], dtype=torch.float64, device=DEV)
p_b = torch.tensor([0.25, 2.5, -1.5, 0.5, 1.25], dtype=torch.float64, device=DEV)
for name, fn in (("pow", torch.pow), ("atan2", torch.atan2), ("hypot", torch.hypot)):
    got, _ = compile_and_run(fn, p_a, p_b)
    want = fn(p_a, p_b)
    worst = max(ulp_distance_f64(g, w) for g, w in zip(got.tolist(), want.tolist()))
    assert worst <= 2, f"{name} vs eager CUDA: worst={worst} ULPs > 2"

# Also check hypot against 60-digit Decimal oracle
got_hyp, _ = compile_and_run(torch.hypot, p_a, p_b)
for g, x, y in zip(got_hyp.tolist(), p_a.tolist(), p_b.tolist()):
    exact = float((d_from_f64(x) ** 2 + d_from_f64(y) ** 2).sqrt())
    assert ulp_distance_f64(g, exact) <= 1, f"hypot({x},{y}): got={g.hex()} exact={exact.hex()}"

print(json.dumps({"ok": True}))
"""
    )
    out = run_python(code, tmp_path)
    assert out["ok"] is True


def test_float64_conversions_midpoint_boundaries_and_fp8_refusal(tmp_path):
    """Explicit & fused float64 -> float16/bfloat16 midpoint boundaries,
    eager-compatible float/int/bool conversions, 0-d CPU float64 lifted scalar
    coexistence, and fail-closed float64 <-> FP8 refusal."""
    code = (
        _SUBPROCESS_HELPERS
        + """
# 1. Audited FP64 -> BF16 / FP16 midpoint boundaries (explicit materialization AND fused chains)
#    Under our precision.py overlay, user-written .to(bf16/fp16) uses use_compute_types=False,
#    so CubeCL emits direct f64 -> bf16 (LowerWideBf16CastPass round-to-odd) and f64 -> fp16
#    (CUDA __double2half), performing single-rounded IEEE binary64->half conversion!
bf16_vals = [
    1.0 + 2.0**-8 + 2.0**-26,      # above even midpoint -> single-round 0x3f81 (double-round gives 0x3f80)
    1.0 + 3 * 2.0**-8 - 2.0**-26,  # below odd midpoint  -> single-round 0x3f81 (double-round gives 0x3f82)
    1.0 + 2.0**-8,                 # exact even midpoint -> 0x3f80
    1.0 + 3 * 2.0**-8,             # exact odd midpoint  -> 0x3f82
    -(1.0 + 2.0**-8 + 2.0**-26),   # negative mirror     -> 0xbf81
    2.0**-134 + 2.0**-152,         # subnormal midpoint+ -> 0x0001 (double-round gives 0x0000)
]
bf16_exact_u16 = [0x3f81, 0x3f81, 0x3f80, 0x3f82, 0xbf81, 0x0001]

f16_vals = [
    1.0 + 2.0**-11 + 2.0**-26,      # above even midpoint -> single-round 0x3c01
    1.0 + 3 * 2.0**-11 - 2.0**-26,  # below odd midpoint  -> single-round 0x3c01
    1.0 + 2.0**-11,                 # exact even midpoint -> 0x3c00
    1.0 + 3 * 2.0**-11,             # exact odd midpoint  -> 0x3c02
    -(1.0 + 2.0**-11 + 2.0**-26),   # negative mirror     -> 0xbc01
    2.0**-25 + 2.0**-50,            # subnormal midpoint+ -> 0x0001
]
f16_exact_u16 = [0x3c01, 0x3c01, 0x3c00, 0x3c02, 0xbc01, 0x0001]

t_bf = torch.tensor(bf16_vals, dtype=torch.float64, device=DEV)
t_f16 = torch.tensor(f16_vals, dtype=torch.float64, device=DEV)

for emu in (False, True):
    with inductor_config.patch(emulate_precision_casts=emu):
        # Explicit materialization
        got_bf, _ = compile_and_run(lambda x: x.to(torch.bfloat16), t_bf)
        assert got_bf.view(torch.uint16).tolist() == bf16_exact_u16, (
            f"emu={emu} f64->bf16 got={[hex(v) for v in got_bf.view(torch.uint16).tolist()]}"
        )
        got_h, _ = compile_and_run(lambda x: x.to(torch.float16), t_f16)
        assert got_h.view(torch.uint16).tolist() == f16_exact_u16, (
            f"emu={emu} f64->fp16 got={[hex(v) for v in got_h.view(torch.uint16).tolist()]}"
        )
        # Fused conversion chains (x.to(half).to(f64)) preserve the single-rounded half value!
        got_bf_rt, _ = compile_and_run(lambda x: x.to(torch.bfloat16).to(torch.float64), t_bf)
        want_bf_rt = torch.tensor(bf16_exact_u16, dtype=torch.uint16, device=DEV).view(torch.bfloat16).to(torch.float64)
        assert torch.equal(f64_bits(got_bf_rt), f64_bits(want_bf_rt)), f"emu={emu} f64->bf16->f64 mismatch"

        got_h_rt, _ = compile_and_run(lambda x: x.to(torch.float16).to(torch.float64), t_f16)
        want_h_rt = torch.tensor(f16_exact_u16, dtype=torch.uint16, device=DEV).view(torch.float16).to(torch.float64)
        assert torch.equal(f64_bits(got_h_rt), f64_bits(want_h_rt)), f"emu={emu} f64->fp16->f64 mismatch"

# 2. General conversions between float64 and float32 / float16 / bfloat16 / bool / integers
f64_in = torch.tensor([-129.0, -128.0, -1.5, -0.0, 0.0, 0.5, 1.0 + 2.0**-52, 127.0, 255.0, 300.0, 1e10, 2.0**52], dtype=torch.float64, device=DEV)
for dst in (torch.float32, torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
    # Note: for int8/int16/int32/int64 use in-range values to stay in defined domain;
    # for uint8 include out-of-range values to verify eager CUDA int64-wrap compatibility.
    if dst == torch.int8:
        inp = torch.tensor([-128.0, -1.9, -0.0, 0.0, 1.9, 127.0], dtype=torch.float64, device=DEV)
    elif dst == torch.int16:
        inp = torch.tensor([-32768.0, -1.9, 0.0, 1.9, 32767.0], dtype=torch.float64, device=DEV)
    elif dst == torch.int32:
        inp = torch.tensor([-2147483648.0, -1.5, 0.0, 1.5, 2147483647.0], dtype=torch.float64, device=DEV)
    elif dst == torch.int64:
        inp = torch.tensor([-float(2**53), -1.5, 0.0, 1.5, float(2**53)], dtype=torch.float64, device=DEV)
    elif dst == torch.bool:
        inp = torch.tensor([-0.0, 0.0, 2.0**-1074, -1.0, float("inf"), float("nan")], dtype=torch.float64, device=DEV)
    else:
        inp = f64_in
    got, _ = compile_and_run(lambda x, d=dst: x.to(d), inp)
    want = inp.to(dst)
    assert torch.equal(got, want), f"float64 -> {dst}: got={got.tolist()} want={want.tolist()}"

# Reverse conversions to float64 (including int64 values > 2^53 testing exact binary64 rounding!)
for src_t in [
    torch.tensor([-1.5, -0.0, 0.0, 1.0 + 2.0**-23, float("inf"), float("nan")], dtype=torch.float32, device=DEV),
    torch.tensor([-1.5, -0.0, 0.0, 1.5, 65504.0], dtype=torch.float16, device=DEV),
    torch.tensor([-1.5, -0.0, 0.0, 1.5, 1e20], dtype=torch.bfloat16, device=DEV),
    torch.tensor([False, True], dtype=torch.bool, device=DEV),
    torch.tensor([-128, -1, 0, 1, 127], dtype=torch.int8, device=DEV),
    torch.tensor([0, 1, 128, 255], dtype=torch.uint8, device=DEV),
    torch.tensor([-32768, -1, 0, 1, 32767], dtype=torch.int16, device=DEV),
    torch.tensor([-2**31, -1, 0, 1, 2**31 - 1], dtype=torch.int32, device=DEV),
    torch.tensor([-2**63, -(2**53 + 1), -1, 0, 1, 2**53 + 1, 2**53 + 3, 2**63 - 1], dtype=torch.int64, device=DEV),
]:
    got, _ = compile_and_run(lambda x: x.to(torch.float64), src_t)
    want = src_t.to(torch.float64)
    nm = torch.isnan(want)
    assert torch.equal(torch.isnan(got), nm)
    assert torch.equal(f64_bits(got)[~nm], f64_bits(want)[~nm]), f"{src_t.dtype} -> float64 mismatch"

# 3. 0-d CPU float64 lifted scalar coexists with CUDA float64 tensors under dynamic=True
x_dyn = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64, device=DEV)
got_dyn, _ = compile_and_run(lambda x, s: x * s + 0.5, x_dyn, 1.0 + 2.0**-40, dynamic=True)
want_dyn = x_dyn * (1.0 + 2.0**-40) + 0.5
assert torch.equal(f64_bits(got_dyn), f64_bits(want_dyn))

# 4. Fail-closed refusal of float64 <-> FP8 (explicit UnsupportedCubeCL rejection, 0 launches!)
for fp8_dt in (torch.float8_e4m3fn, torch.float8_e5m2):
    for label, fn, arg in [
        (f"float64->{fp8_dt}", lambda x, d=fp8_dt: x.to(d), x_dyn),
        (f"{fp8_dt}->float64", lambda x: x.to(torch.float64), torch.tensor([1.0, -2.0, 0.5, 4.0], dtype=fp8_dt, device=DEV)),
    ]:
        torch._dynamo.reset()
        before = native_launches()
        compiled_bad = torch.compile(fn, backend=lambda gm, inp: ci.compile_backend(gm, inp, tuning="baseline"))
        try:
            compiled_bad(arg)
        except Exception as exc:
            assert "UnsupportedCubeCL" in str(exc) or "UnsupportedCubeCL" in type(exc).__name__, f"{label}: unexpected {exc}"
        else:
            raise AssertionError(f"{label} must be refused by CubeCL admission")
        assert native_launches() - before == 0, f"{label} unexpectedly launched a native kernel"

print(json.dumps({"ok": True}))
"""
    )
    out = run_python(code, tmp_path)
    assert out["ok"] is True

    # Also verify direct descriptor compilation refuses float64 <-> fp8 at semantic.rs.
    cache = ArtifactCache(tmp_path / "fp8_refuse_cache")
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    for fp8_name, policy in (
        ("float8_e4m3fn", "saturate_finite"),
        ("float8_e5m2", "overflow_to_inf"),
    ):
        d_to = _f64_mixed_descriptor("float64", fp8_name)
        d_to["ops"][1]["overflow"] = policy
        with pytest.raises(RuntimeError, match="float64 <-> fp8"):
            compile_descriptor(d_to, plan, cache=cache)
        d_from = _f64_mixed_descriptor(fp8_name, "float64")
        with pytest.raises(RuntimeError, match="float64 <-> fp8"):
            compile_descriptor(d_from, plan, cache=cache)


def test_float64_masked_indirect_rng_and_atomic_add(tmp_path):
    """float64 clone, where, masked fills (incl. -0.0, +-inf, nan), indirect
    gather/scatter, RNG cast to float64, and non-deterministic atomic_add +
    deterministic-mode refusal."""
    code = (
        _SUBPROCESS_HELPERS
        + """
# 1. clone, where, masked (F.pad with finite, -0.0, +-inf, nan fill values)
x = torch.tensor([1.0 + 2.0**-52, -2.5, 3.25, -4.75], dtype=torch.float64, device=DEV)
y = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float64, device=DEV)
m = torch.tensor([True, False, True, False], dtype=torch.bool, device=DEV)

got_clone, _ = compile_and_run(lambda a: a.clone(), x)
assert torch.equal(f64_bits(got_clone), f64_bits(x))

got_where, _ = compile_and_run(torch.where, m, x, y)
assert torch.equal(f64_bits(got_where), f64_bits(torch.where(m, x, y)))

for pad_val in (0.0, -0.0, 1.25, float("inf"), float("-inf"), float("nan")):
    got_pad, _ = compile_and_run(lambda a, v=pad_val: F.pad(a, (2, 3), value=v), x)
    want_pad = F.pad(x, (2, 3), value=pad_val)
    nm = torch.isnan(want_pad)
    assert torch.equal(torch.isnan(got_pad), nm)
    assert torch.equal(f64_bits(got_pad)[~nm], f64_bits(want_pad)[~nm])

# 2. Indirect gather and non-atomic scatter
table = torch.tensor([1.0 + 2.0**-52, -2.0, 3.5, 4.25, -5.75, 6.125], dtype=torch.float64, device=DEV)
idx = torch.tensor([5, 0, 3, 1, 0, 4], dtype=torch.int64, device=DEV)
got_g, _ = compile_and_run(lambda t, i: t[i], table, idx)
assert torch.equal(f64_bits(got_g), f64_bits(table[idx]))

src_vals = torch.tensor([10.5, 20.25, 30.125, -40.5, 50.75, 60.0], dtype=torch.float64, device=DEV)
uniq_idx = torch.tensor([4, 1, 5, 0, 3, 2], dtype=torch.int64, device=DEV)
got_sc, _ = compile_and_run(
    lambda t, i, v: torch.index_put(t, (i,), v, accumulate=False),
    table, uniq_idx, src_vals,
)
assert torch.equal(f64_bits(got_sc), f64_bits(torch.index_put(table, (uniq_idx,), src_vals, accumulate=False)))

# 3. RNG cast to float64
got_rng, _ = compile_and_run(
    lambda a: (torch.rand_like(a, dtype=torch.float32).to(torch.float64) + a),
    x,
    check_repeat=False,
)
assert got_rng.dtype == torch.float64 and got_rng.shape == x.shape and torch.isfinite(got_rng).all()

# 4. Non-deterministic atomic_add into float64 (with colliding indices!)
#    Use powers of 2 / exact integers so parallel float64 atomic additions are order-independent & exact!
base = torch.tensor([1.0 + 2.0**-52, 2.0, 3.0, 4.0], dtype=torch.float64, device=DEV)
dup_idx = torch.tensor([0, 2, 0, 2, 0, 3, 2, 0], dtype=torch.int64, device=DEV)
adds = torch.tensor([0.25, 0.5, 0.25, 0.5, 0.25, 1.0, 0.5, 0.25], dtype=torch.float64, device=DEV)
got_at, l_at = compile_and_run(
    lambda b, i, v: torch.index_put(b, (i,), v, accumulate=True),
    base, dup_idx, adds,
)
want_at = torch.index_put(base, (dup_idx,), adds, accumulate=True)
assert l_at > 0
assert torch.equal(f64_bits(got_at), f64_bits(want_at))

# 5. Deterministic mode never emits float64 atomic_add (uses extern fallback, 0 native launches, matches eager)
from cubecl_torch.runtime import trace as _trace
torch.use_deterministic_algorithms(True)
try:
    torch._dynamo.reset()
    with _trace.scoped():
        start_ev = len(_trace.EVENTS)
        before_l = native_launches()
        compiled_det = torch.compile(
            lambda b, i, v: torch.index_put(b, (i,), v, accumulate=True),
            backend=lambda gm, inp: ci.compile_backend(gm, inp, tuning="baseline"),
        )
        got_det = compiled_det(base, dup_idx, adds)
        torch.cuda.synchronize(DEV)
        events = list(_trace.EVENTS)[start_ev:]
        descriptors = [e["descriptor"] for e in events if e.get("event") == "kernel"]
        assert any(e.get("execution_path") == "extern" for e in events), (
            f"expected extern fallback under deterministic mode, got events={events}"
        )
        assert not any(op["op"] == "atomic_add" for d in descriptors for op in d["ops"]), (
            "deterministic mode must never emit float64 atomic_add"
        )
        assert native_launches() - before_l == 0 or not any(
            op["op"] == "atomic_add" for d in descriptors for op in d["ops"]
        )
        assert torch.equal(f64_bits(got_det), f64_bits(want_at))
finally:
    torch.use_deterministic_algorithms(False)

print(json.dumps({"ok": True}))
"""
    )
    out = run_python(code, tmp_path)
    assert out["ok"] is True


def test_float64_vector_width_2_tail_canaries_and_mixed_width(tmp_path):
    """Forced w=1 vs w=2 bit-exact equivalence across even/odd tail extents
    with leading/trailing storage canaries for same-width and mixed-width kernels."""
    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path / "vec_cache")

    kernels = [
        ("f64_copy", _f64_copy_descriptor(), torch.float64, torch.float64),
        (
            "f64_to_f32",
            _f64_mixed_descriptor("float64", "float32"),
            torch.float64,
            torch.float32,
        ),
        (
            "f32_to_f64",
            _f64_mixed_descriptor("float32", "float64"),
            torch.float32,
            torch.float64,
        ),
        (
            "f64_to_f16",
            _f64_mixed_descriptor("float64", "float16"),
            torch.float64,
            torch.float16,
        ),
        (
            "f64_to_bf16",
            _f64_mixed_descriptor("float64", "bfloat16"),
            torch.float64,
            torch.bfloat16,
        ),
        (
            "f64_bitcast_i64",
            _f64_mixed_descriptor("float64", "int64", "bitcast"),
            torch.float64,
            torch.int64,
        ),
    ]

    p_w1 = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    p_w2 = PhysicalCandidate("vector_pointwise", vector_width=2).to_dict()
    pad = 16  # 16-element leading/trailing canary regions (16 * 8B = 128B aligned!)

    for name, sem, src_dt, dst_dt in kernels:
        k1 = LoadedKernel(
            compile_descriptor(sem, p_w1, cache=cache).artifact, device=dev
        )
        k2 = LoadedKernel(
            compile_descriptor(sem, p_w2, cache=cache).artifact, device=dev
        )
        for n in (1, 2, 3, 7, 15, 16, 17, 255, 257, 513):
            if src_dt == torch.float64:
                base_vals = (
                    torch.linspace(-5.0, 5.0, n, dtype=torch.float64, device=dev)
                    + 2.0**-45
                )
                if n >= 3:
                    base_vals[0] = -0.0
                    base_vals[1] = 1.0 + 2.0**-8 + 2.0**-26  # bf16 midpoint
                    base_vals[2] = 1.0 + 2.0**-11 + 2.0**-26  # f16 midpoint
            else:
                base_vals = torch.linspace(-5.0, 5.0, n, dtype=src_dt, device=dev)
            # Allocate aligned backing buffers with leading and trailing canaries.
            in_full = torch.empty(pad + n + pad, dtype=src_dt, device=dev)
            in_full.fill_(1.0)
            in_view = in_full[pad : pad + n]
            in_view.copy_(base_vals)

            canary_val = 0x5A5A_5A5A if dst_dt == torch.int64 else 123.5
            out1_full = torch.full(
                (pad + n + pad,), canary_val, dtype=dst_dt, device=dev
            )
            out2_full = torch.full(
                (pad + n + pad,), canary_val, dtype=dst_dt, device=dev
            )
            out1 = out1_full[pad : pad + n]
            out2 = out2_full[pad : pad + n]
            assert in_view.data_ptr() % 16 == 0
            assert out1.data_ptr() % 16 == 0
            assert out2.data_ptr() % 16 == 0

            k1((n,), in_view, out1)
            k2((n,), in_view, out2)
            torch.cuda.synchronize(dev)

            bits_dt = {
                torch.float64: torch.int64,
                torch.float32: torch.int32,
                torch.float16: torch.int16,
                torch.bfloat16: torch.int16,
                torch.int64: torch.int64,
            }[dst_dt]
            assert torch.equal(out1_full.view(bits_dt), out2_full.view(bits_dt)), (
                f"{name} n={n}: w=1 vs w=2 bit mismatch"
            )
            # Verify leading and trailing canaries untouched!
            expected_canary = torch.full(
                (pad,), canary_val, dtype=dst_dt, device=dev
            ).view(bits_dt)
            assert torch.equal(out2_full[:pad].view(bits_dt), expected_canary), (
                f"{name} n={n}: leading canary corrupted"
            )
            assert torch.equal(out2_full[pad + n :].view(bits_dt), expected_canary), (
                f"{name} n={n}: trailing canary corrupted"
            )


# ---------------------------------------------------------------------------
# Group 2 (Task 2.3): Native cooperative & CubeK bridge float64 reductions
# ---------------------------------------------------------------------------


def _f64_row_reduction_descriptor(rtype: str = "sum", acc: str = "float64") -> dict:
    rows, cols = rules.scalar(0), rules.scalar(1)
    idx_2d = {
        "op": "add",
        "args": [{"op": "mul", "args": [{"op": "linear"}, cols]}, {"op": "reduction"}],
    }
    in_buf = {
        "access": "read",
        "dtype": acc,
        "offset": rules.constant(0),
        "size": [rows, cols],
        "stride": [cols, rules.constant(1)],
    }
    out_buf = {
        "access": "write",
        "dtype": acc,
        "offset": rules.constant(0),
        "size": [rows],
        "stride": [rules.constant(1)],
    }
    return {
        "schema": 3,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": rows,
        "outer": rows,
        "reduction_extent": cols,
        "scalars": [
            {"id": 0, "dtype": "int64", "positive": True},
            {"id": 1, "dtype": "int64", "positive": True},
        ],
        "buffers": [in_buf, out_buf],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": idx_2d,
                "dtype": acc,
                "semantic_dtype": acc,
            },
            {
                "id": "r",
                "op": "reduction",
                "args": ["x"],
                "dtype": acc,
                "semantic_dtype": acc,
                "source_dtype": acc,
                "accumulator_dtype": acc,
                "reduction_type": rtype,
            },
            {
                "op": "store",
                "args": ["r"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": acc,
                "semantic_dtype": acc,
                "iteration_scope": "outer",
            },
        ],
    }


def _mixed_f32_f64_reduction_descriptor() -> dict:
    rows, cols = rules.scalar(0), rules.scalar(1)
    idx_2d = {
        "op": "add",
        "args": [{"op": "mul", "args": [{"op": "linear"}, cols]}, {"op": "reduction"}],
    }
    return {
        "schema": 3,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": rows,
        "outer": rows,
        "reduction_extent": cols,
        "scalars": [
            {"id": 0, "dtype": "int64", "positive": True},
            {"id": 1, "dtype": "int64", "positive": True},
        ],
        "buffers": [
            {
                "access": "read",
                "dtype": "float32",
                "offset": rules.constant(0),
                "size": [rows, cols],
                "stride": [cols, rules.constant(1)],
            },
            {
                "access": "read",
                "dtype": "float64",
                "offset": rules.constant(0),
                "size": [rows, cols],
                "stride": [cols, rules.constant(1)],
            },
            {
                "access": "write",
                "dtype": "float32",
                "offset": rules.constant(0),
                "size": [rows],
                "stride": [rules.constant(1)],
            },
            {
                "access": "write",
                "dtype": "float64",
                "offset": rules.constant(0),
                "size": [rows],
                "stride": [rules.constant(1)],
            },
        ],
        "ops": [
            {
                "id": "a",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": idx_2d,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "b",
                "op": "load",
                "args": [],
                "buffer": 1,
                "index": idx_2d,
                "dtype": "float64",
                "semantic_dtype": "float64",
            },
            {
                "id": "ra",
                "op": "reduction",
                "args": ["a"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
                "reduction_type": "sum",
            },
            {
                "id": "rb",
                "op": "reduction",
                "args": ["b"],
                "dtype": "float64",
                "semantic_dtype": "float64",
                "source_dtype": "float64",
                "accumulator_dtype": "float64",
                "reduction_type": "sum",
            },
            {
                "op": "store",
                "args": ["ra"],
                "buffer": 2,
                "index": {"op": "linear"},
                "dtype": "float32",
                "semantic_dtype": "float32",
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "args": ["rb"],
                "buffer": 3,
                "index": {"op": "linear"},
                "dtype": "float64",
                "semantic_dtype": "float64",
                "iteration_scope": "outer",
            },
        ],
    }


def test_float64_reduction_domain_isolation_and_tuning_compare(tmp_path):
    """Verify accumulator-scoped qualified_for_runtime (Review Point 4),
    sum-only CUBEK_REDUCE/FUSED_REDUCE scope (Review Point 5), uniform-acc
    COMPOSED_REDUCE enforcement, frozen template refusal, and tuning.compare."""
    from cubecl_torch.compiler.plan import COMPOSED_REDUCE, CUBEK_REDUCE, FUSED_REDUCE
    from cubecl_torch.inductor import reduction_policy, tuning

    dev = _rtx3080_or_default_device()
    sem_f32 = _f64_row_reduction_descriptor("sum", "float32")
    sem_f64 = _f64_row_reduction_descriptor("sum", "float64")
    sem_max64 = _f64_row_reduction_descriptor("max", "float64")
    sem_mixed = _mixed_f32_f64_reduction_descriptor()

    # 1. qualified_for_runtime stays FP32-scoped: float64 and mixed never inherit
    #    FP32's coarse 2.0 + 0.01*magnitude corruption guard!
    for strategy in (
        "shared_tree_compensated",
        CUBEK_REDUCE,
        FUSED_REDUCE,
        COMPOSED_REDUCE,
    ):
        plan = PhysicalCandidate(strategy)
        assert reduction_policy.qualified_for_runtime(sem_f32, plan) is True
        assert reduction_policy.qualified_for_runtime(sem_f64, plan) is False
        assert reduction_policy.qualified_for_runtime(sem_mixed, plan) is False

    # 2. tuning.compare() on float64:
    #    - sum uses an explicitly scoped elementwise float64 guard (1e-11 rtol/atol),
    #      rejecting FP32-level truncation (1e-7) AND mixed-magnitude corruption
    #      ([1e12, 1.0] vs [1e12, 0.0]) while accepting binary64 reassociation.
    expected = torch.tensor([10.0, -5.0, 2.5, 1.0], dtype=torch.float64, device=dev)
    tuning.compare(
        expected + 1e-14, expected, sem_f64, plan=PhysicalCandidate(CUBEK_REDUCE)
    )
    with pytest.raises(AssertionError, match="elementwise corruption guard"):
        tuning.compare(
            expected + 1e-7, expected, sem_f64, plan=PhysicalCandidate(CUBEK_REDUCE)
        )
    mixed_mag = torch.tensor([1e12, 1.0], dtype=torch.float64, device=dev)
    # Realistic condition-aware binary64 reassociation at both scales passes:
    tuning.compare(
        torch.tensor([1e12 + 1e-2, 1.0 + 1e-14], dtype=torch.float64, device=dev),
        mixed_mag,
        sem_f64,
        plan=PhysicalCandidate(CUBEK_REDUCE),
    )
    # Corruption in the small output MUST NOT hide behind the 1e12 element:
    bad_mixed = torch.tensor([1e12, 0.0], dtype=torch.float64, device=dev)
    for bad_plan in (PhysicalCandidate(CUBEK_REDUCE), None):
        with pytest.raises(AssertionError, match="elementwise corruption guard") as ei:
            tuning.compare(bad_mixed, mixed_mag, sem_f64, plan=bad_plan)
        rec = tuning.exclusion(bad_mixed, mixed_mag, sem_f64, ei.value)
        assert rec["guard_version"] == tuning.FP64_REDUCTION_GUARD_VERSION
        assert rec["offending_abs_difference"] == pytest.approx(1.0)
        assert rec["offending_abs_difference"] > rec["guard"]

    #    - Welford float64 uses its own scoped elementwise guard (NOT FP32's 0.01*scale),
    #      rejecting 0.5% and mixed-magnitude corruption while preserving FP32 legacy policy.
    sem_welf64 = _f64_row_reduction_descriptor("welford_reduce", "float64")
    sem_welf32 = _f64_row_reduction_descriptor("welford_reduce", "float32")
    tuning.compare(
        torch.tensor([1e12 + 1e5, 1.0 + 1e-7], dtype=torch.float64, device=dev),
        mixed_mag,
        sem_welf64,
    )
    for bad_w64 in ([1e12, 0.0], [1e12, 0.995], [1e12, 1.001]):
        bad_t = torch.tensor(bad_w64, dtype=torch.float64, device=dev)
        with pytest.raises(AssertionError, match="elementwise corruption guard") as ei:
            tuning.compare(bad_t, mixed_mag, sem_welf64)
        rec = tuning.exclusion(bad_t, mixed_mag, sem_welf64, ei.value)
        assert rec["guard_version"] == tuning.FP64_REDUCTION_GUARD_VERSION
        assert rec["offending_abs_difference"] > rec["guard"]
        assert rec["guard"] == pytest.approx(
            tuning.FP64_WELFORD_ATOL + tuning.FP64_WELFORD_RTOL * 1.0
        )
    # Legacy FP32 Welford policy stays intact (0.5% relative error accepted for FP32):
    tuning.compare(
        torch.tensor([100.0, 0.995], dtype=torch.float32, device=dev),
        torch.tensor([100.0, 1.0], dtype=torch.float32, device=dev),
        sem_welf32,
    )

    #    - exact max/min compares 64-bit int64 bits (rejects 1-ULP diff and -0.0 vs +0.0).
    z_pos = torch.tensor([0.0, 1.0], dtype=torch.float64, device=dev)
    z_neg = torch.tensor([-0.0, 1.0], dtype=torch.float64, device=dev)
    with pytest.raises(AssertionError):
        tuning.compare(z_pos, z_neg, sem_max64)
    with pytest.raises(AssertionError):
        tuning.compare(
            torch.tensor([1.0 + 2.0**-52], dtype=torch.float64, device=dev),
            torch.tensor([1.0], dtype=torch.float64, device=dev),
            sem_max64,
        )

    # 3. Physical reduction scope: CUBEK_REDUCE & FUSED_REDUCE are strictly sum-only;
    #    COMPOSED_REDUCE covers uniform float64 sum/max/min/Welford and refuses mixed f32+f64.
    x64 = torch.zeros(4, 64, dtype=torch.float64, device=dev)
    y64 = torch.zeros(4, dtype=torch.float64, device=dev)
    assert legality.cubek_reason(sem_f64, (4, 64), (x64, y64)) is None
    assert legality.cubek_reason(sem_max64, (4, 64), (x64, y64)) is not None
    assert (
        legality.cubek_qualification_reason(
            PhysicalCandidate(CUBEK_REDUCE), sem_f64, (4, 64)
        )
        is None
    )
    assert (
        legality.cubek_qualification_reason(
            PhysicalCandidate(CUBEK_REDUCE), sem_max64, (4, 64)
        )
        is not None
    )
    assert (
        legality.cubek_qualification_reason(
            PhysicalCandidate(FUSED_REDUCE), sem_f64, (4, 64)
        )
        is None
    )
    # FUSED_REDUCE now qualifies single-reduction scalar combiners (for strided
    # column reductions where COMPOSED_REDUCE cannot run), while still rejecting
    # multi-reduction/Welford kernels.
    assert (
        legality.cubek_qualification_reason(
            PhysicalCandidate(FUSED_REDUCE), sem_max64, (4, 64)
        )
        is None
    )
    assert (
        legality.cubek_qualification_reason(
            PhysicalCandidate(FUSED_REDUCE), sem_mixed, (4, 64)
        )
        is not None
    )
    assert (
        legality.cubek_qualification_reason(
            PhysicalCandidate(COMPOSED_REDUCE), sem_max64, (4, 64)
        )
        is None
    )
    assert (
        legality.cubek_qualification_reason(
            PhysicalCandidate(COMPOSED_REDUCE), sem_mixed, (4, 64)
        )
        is not None
    )

    layout_2d = {
        "outer": {"dims": [4], "strides": [64]},
        "reduction": {"dims": [64], "strides": [1]},
    }
    assert (
        legality.composed_reduce_reason(
            sem_mixed, {"a": layout_2d, "b": layout_2d}, (4, 64)
        )
        is not None
    )
    assert legality.composed_reduce_reason(sem_max64, {"x": layout_2d}, (4, 64)) is None

    # 4. Frozen f32 templates (final9, reference512) reject float64.
    cache = ArtifactCache(tmp_path / "frozen_f64_reject")
    ref512_plan = PhysicalCandidate(
        "plane_shared_reference512",
        workgroup=(512, 1, 1),
        private_accumulators=4,
        private_merge="adjacent",
        plane_width=32,
    ).to_dict()
    with pytest.raises(RuntimeError, match="does not support"):
        compile_descriptor(sem_f64, ref512_plan, cache=cache)
    final9_plan = PhysicalCandidate(
        "independent_planes_final9",
        workgroup=(32, 4, 1),
        outputs_per_workgroup=4,
        plane_width=32,
    ).to_dict()
    with pytest.raises(ValueError, match="unsupported final physical contract"):
        compile_descriptor(sem_f64, final9_plan, cache=cache)


def test_float64_reductions_native_cubek_and_higher_precision_oracle(tmp_path):
    """Qualify float64 sum, max, min, Welford (var/std/var_mean, welford_combine),
    LayerNorm, RMSNorm, and softmax across forced native plans and CubeK bridge
    paths (CUBEK_REDUCE, FUSED_REDUCE, COMPOSED_REDUCE, CUBEK_RULE) against an
    independent exact Fraction oracle plus eager CUDA."""
    code = (
        _SUBPROCESS_HELPERS
        + """
from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import (
    COMPOSED_REDUCE,
    CUBEK_REDUCE,
    CUBEK_RULE,
    FUSED_REDUCE,
    PhysicalCandidate,
)
from cubecl_torch.inductor import bridged, legality
from cubecl_torch.runtime import bridge, rules
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LoadedKernel

def exact_row_sum(rows_2d):
    return [float(sum(Fraction(v) for v in row)) for row in rows_2d]

def exact_row_mean_m2(rows_2d):
    means, m2s = [], []
    for row in rows_2d:
        fracs = [Fraction(v) for v in row]
        mu = sum(fracs) / len(fracs)
        m2 = sum((v - mu) * (v - mu) for v in fracs)
        means.append(float(mu))
        m2s.append(float(m2))
    return means, m2s

# 1. Precision-proving large-offset and cancellation rows where float32 catastrophically fails!
rows, cols = 8, 512
gen = torch.Generator(device="cpu").manual_seed(42)
base_small = torch.randn(rows, cols, generator=gen, dtype=torch.float64) * 1e-3
offsets = torch.tensor([0.0, 1e6, -1e6, 1e8, -1e8, 1e4, 1e-6, 1e7], dtype=torch.float64).unsqueeze(1)
x_cpu = base_small + offsets
x_cpu[0, 0] = 1e10
x_cpu[0, cols - 1] = -1e10
x_gpu = x_cpu.to(DEV)

truth_sum = exact_row_sum(x_cpu.tolist())
row_l1 = [sum(abs(v) for v in row) for row in x_cpu.tolist()]
truth_mean, truth_m2 = exact_row_mean_m2(x_cpu.tolist())

# Verify our oracle genuinely distinguishes binary64 from float32 on offset rows (float32 loses 100% of variance!):
f32_m2_rel = abs(x_cpu.float().var(-1, correction=0).double()[3].item() * cols - truth_m2[3]) / truth_m2[3]
assert f32_m2_rel > 0.99, f"expected float32 catastrophic relative error on 1e8 offset row, got {f32_m2_rel}"

# 2. Forced native plans (shared_tree, plane_shared w=1/2, independent_planes, coalesced_columns,
#    shared_tree_compensated) on float64 sum via compile_descriptor + LoadedKernel!
cache = ArtifactCache(os.environ["CUBECL_TORCH_CACHE_DIR"] + "/forced_red")
r_sym, c_sym = rules.scalar(0), rules.scalar(1)
idx_2d = {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, c_sym]}, {"op": "reduction"}]}
sum_desc = {
    "schema": 3, "index_dtype": "int64", "effects": {"rng": None, "mutation": False},
    "numel": r_sym, "outer": r_sym, "reduction_extent": c_sym,
    "scalars": [{"id": 0, "dtype": "int64", "positive": True}, {"id": 1, "dtype": "int64", "positive": True}],
    "buffers": [
        {"access": "read", "dtype": "float64", "offset": rules.constant(0), "size": [r_sym, c_sym], "stride": [c_sym, rules.constant(1)]},
        {"access": "write", "dtype": "float64", "offset": rules.constant(0), "size": [r_sym], "stride": [rules.constant(1)]},
    ],
    "ops": [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "index": idx_2d, "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "r", "op": "reduction", "args": ["x"], "dtype": "float64", "semantic_dtype": "float64",
         "source_dtype": "float64", "accumulator_dtype": "float64", "reduction_type": "sum"},
        {"op": "store", "args": ["r"], "buffer": 1, "index": {"op": "linear"},
         "dtype": "float64", "semantic_dtype": "float64", "iteration_scope": "outer"},
    ],
}

native_plans = [
    PhysicalCandidate("shared_tree_reduction_baseline"),
    PhysicalCandidate("shared_tree", workgroup=(128, 1, 1)),
    PhysicalCandidate("shared_tree_compensated", workgroup=(256, 1, 1)),
    PhysicalCandidate("plane_shared", workgroup=(256, 1, 1), vector_width=1, plane_width=32),
    PhysicalCandidate("plane_shared", workgroup=(256, 1, 1), vector_width=2, plane_width=32),
    PhysicalCandidate("independent_planes", workgroup=(32, 4, 1), outputs_per_workgroup=4, plane_width=32),
    PhysicalCandidate("coalesced_columns", workgroup=(32, 4, 1), outputs_per_workgroup=32),
]

for plan in native_plans:
    k = LoadedKernel(compile_descriptor(sum_desc, plan.to_dict(), cache=cache).artifact, device=DEV)
    out = torch.empty(rows, dtype=torch.float64, device=DEV)
    k((rows, cols), x_gpu, out)
    torch.cuda.synchronize(DEV)
    for row_i, (got_v, exact_v) in enumerate(zip(out.tolist(), truth_sum)):
        scale = max(1.0, row_l1[row_i])
        rel = abs(got_v - exact_v) / scale
        assert rel <= 1e-13, f"{plan.strategy} row {row_i}: got={got_v} exact={exact_v} rel={rel}"
    if plan.strategy == "shared_tree_compensated":
        # TwoSum recovers full binary64 precision even on the 1e10 + ... - 1e10 cancellation row!
        assert abs(out[0].item() - truth_sum[0]) <= 1e-14, f"compensated row 0: {out[0].item()} vs {truth_sum[0]}"

# 3. Direct CubeK bridge paths on float64:
#    - Plain CUBEK_REDUCE (sum-only) via bridge.reduce_candidates + bridge.sum_rows
dev_idx = DEV.index
plain_info = bridge.reduce_candidates(
    dev_idx, (rows, cols), (cols, 1), (rows, 1), (1, 1), 1,
    torch.float64, "float64", torch.float64, has_epilogue=False,
)
plain_sel = plain_info["cubek_selected"]
assert plain_sel is not None, f"expected CubeK candidate for float64 sum, got {plain_info}"
y_plain = torch.empty(rows, dtype=torch.float64, device=DEV)
bridge.sum_rows(x_gpu, y_plain, plain_sel, acc_dtype="float64")
torch.cuda.synchronize(DEV)
for row_i, (got_v, exact_v) in enumerate(zip(y_plain.tolist(), truth_sum)):
    scale = max(1.0, row_l1[row_i])
    assert abs(got_v - exact_v) / scale <= 1e-13, f"CUBEK_REDUCE row {row_i}: got={got_v} exact={exact_v}"

#    - FUSED_REDUCE (sum-only) via bridge.fused_reduce_candidates + bridge.fused_reduce_launch
fused_layout = {"outer": {"dims": [rows], "strides": [cols]}, "reduction": {"dims": [cols], "strides": [1]}}
fused_desc = {
    "schema": 3, "index_dtype": "int64", "effects": {"rng": None, "mutation": False},
    "numel": {"op": "constant", "value": rows}, "outer": {"op": "constant", "value": rows},
    "reduction_extent": {"op": "constant", "value": cols}, "scalars": [],
    "buffers": [
        {"access": "read", "dtype": "float64", "offset": rules.constant(0), "size": [rules.constant(rows), rules.constant(cols)], "stride": [rules.constant(cols), rules.constant(1)]},
        {"access": "write", "dtype": "float64", "offset": rules.constant(0), "size": [rules.constant(rows)], "stride": [rules.constant(1)]},
    ],
    "ops": [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, rules.constant(cols)]}, {"op": "reduction"}]}, "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "sq", "op": "mul", "args": ["x", "x"], "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "r", "op": "reduction", "args": ["sq"], "dtype": "float64", "semantic_dtype": "float64",
         "source_dtype": "float64", "accumulator_dtype": "float64", "reduction_type": "sum"},
        {"op": "store", "args": ["r"], "buffer": 1, "index": {"op": "linear"},
         "dtype": "float64", "semantic_dtype": "float64", "iteration_scope": "outer"},
    ],
}
fused_info = bridge.fused_reduce_candidates(dev_idx, fused_desc, fused_layout)
fused_sel = fused_info["cubek_selected"]
assert fused_sel is not None, f"expected FUSED_REDUCE candidate for float64 sum, got {fused_info}"
y_fused = torch.empty(rows, dtype=torch.float64, device=DEV)
bridge.fused_reduce(fused_desc, fused_layout, (x_gpu, y_fused), fused_sel)
torch.cuda.synchronize(DEV)
truth_sq = [float(sum(Fraction(v) * Fraction(v) for v in row)) for row in x_cpu.tolist()]
for row_i, (got_v, exact_v) in enumerate(zip(y_fused.tolist(), truth_sq)):
    assert abs(got_v - exact_v) / max(1.0, abs(exact_v)) <= 1e-13, f"FUSED_REDUCE row {row_i}"

#    - Direct COMPOSED_REDUCE on float64 welford_combine (3-operand coupled Welford!)
wc_rows, wc_parts = 4, 8
part_m = torch.tensor([[1e6 + 0.1 * j + 10.0 * i for j in range(wc_parts)] for i in range(wc_rows)], dtype=torch.float64, device=DEV)
part_q = torch.full((wc_rows, wc_parts), 2.5, dtype=torch.float64, device=DEV)
part_w = torch.full((wc_rows, wc_parts), 16.0, dtype=torch.float64, device=DEV)
wc_layout = {"outer": {"dims": [wc_rows], "strides": [wc_parts]}, "reduction": {"dims": [wc_parts], "strides": [1]}}
wc_idx = {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, rules.constant(wc_parts)]}, {"op": "reduction"}]}
wc_desc = {
    "schema": 3, "index_dtype": "int64", "effects": {"rng": None, "mutation": False},
    "numel": rules.constant(wc_rows), "outer": rules.constant(wc_rows),
    "reduction_extent": rules.constant(wc_parts), "scalars": [],
    "buffers": [
        {"access": "read", "dtype": "float64", "offset": rules.constant(0), "size": [rules.constant(wc_rows), rules.constant(wc_parts)], "stride": [rules.constant(wc_parts), rules.constant(1)]},
        {"access": "read", "dtype": "float64", "offset": rules.constant(0), "size": [rules.constant(wc_rows), rules.constant(wc_parts)], "stride": [rules.constant(wc_parts), rules.constant(1)]},
        {"access": "read", "dtype": "float64", "offset": rules.constant(0), "size": [rules.constant(wc_rows), rules.constant(wc_parts)], "stride": [rules.constant(wc_parts), rules.constant(1)]},
        {"access": "write", "dtype": "float64", "offset": rules.constant(0), "size": [rules.constant(wc_rows)], "stride": [rules.constant(1)]},
        {"access": "write", "dtype": "float64", "offset": rules.constant(0), "size": [rules.constant(wc_rows)], "stride": [rules.constant(1)]},
        {"access": "write", "dtype": "float64", "offset": rules.constant(0), "size": [rules.constant(wc_rows)], "stride": [rules.constant(1)]},
    ],
    "ops": [
        {"id": "pm", "op": "load", "args": [], "buffer": 0, "index": wc_idx, "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "pq", "op": "load", "args": [], "buffer": 1, "index": wc_idx, "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "pw", "op": "load", "args": [], "buffer": 2, "index": wc_idx, "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "wc", "op": "reduction", "args": ["pm", "pq", "pw"], "dtype": "float64", "semantic_dtype": "float64",
         "source_dtype": "float64", "accumulator_dtype": "float64", "reduction_type": "welford_combine"},
        {"id": "om", "op": "reduction_component", "args": ["wc"], "index": 0, "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "oq", "op": "reduction_component", "args": ["wc"], "index": 1, "dtype": "float64", "semantic_dtype": "float64"},
        {"id": "ow", "op": "reduction_component", "args": ["wc"], "index": 2, "dtype": "float64", "semantic_dtype": "float64"},
        {"op": "store", "args": ["om"], "buffer": 3, "index": {"op": "linear"}, "dtype": "float64", "semantic_dtype": "float64", "iteration_scope": "outer"},
        {"op": "store", "args": ["oq"], "buffer": 4, "index": {"op": "linear"}, "dtype": "float64", "semantic_dtype": "float64", "iteration_scope": "outer"},
        {"op": "store", "args": ["ow"], "buffer": 5, "index": {"op": "linear"}, "dtype": "float64", "semantic_dtype": "float64", "iteration_scope": "outer"},
    ],
}
wc_info = bridge.composed_reduce_candidates(dev_idx, wc_desc, wc_layout)
wc_sel = wc_info["cubek_selected"]
assert wc_sel is not None, f"expected COMPOSED_REDUCE candidate for float64 welford_combine, got {wc_info}"
om_c, oq_c, ow_c = (torch.empty(wc_rows, dtype=torch.float64, device=DEV) for _ in range(3))
bridge.composed_reduce_launch(wc_desc, wc_layout, (part_m, part_q, part_w, om_c, oq_c, ow_c), wc_sel)
om_n, oq_n, ow_n = (torch.empty(wc_rows, dtype=torch.float64, device=DEV) for _ in range(3))
k_wc = LoadedKernel(compile_descriptor(wc_desc, PhysicalCandidate("shared_tree_reduction_baseline").to_dict(), cache=cache).artifact, device=DEV)
k_wc((), part_m, part_q, part_w, om_n, oq_n, ow_n)
torch.cuda.synchronize(DEV)
assert torch.equal(f64_bits(ow_c), f64_bits(torch.full((wc_rows,), 128.0, dtype=torch.float64, device=DEV)))
assert torch.equal(f64_bits(ow_n), f64_bits(ow_c))
for i in range(wc_rows):
    em, eq, ew = Fraction(0), Fraction(0), Fraction(0)
    for j in range(wc_parts):
        mj, qj, wj = Fraction(part_m[i, j].item()), Fraction(part_q[i, j].item()), Fraction(part_w[i, j].item())
        nw = ew + wj
        d = mj - em
        em = em + d * wj / nw
        eq = eq + qj + d * d * ew * wj / nw
        ew = nw
    for tag, om_v, oq_v in (("COMPOSED_REDUCE", om_c[i].item(), oq_c[i].item()), ("native", om_n[i].item(), oq_n[i].item())):
        assert abs(om_v - float(em)) <= 1e-10, f"welford_combine {tag} mean row {i}: {om_v} vs {float(em)}"
        # Condition number for m ~ 1e6 is O(eps_f64 * m * w * d) ~ 3e-9 (vs >0.1 in float32).
        assert abs(oq_v - float(eq)) <= 1e-8, f"welford_combine {tag} q row {i}: {oq_v} vs {float(eq)}"

# 4. End-to-end torch.compile (both baseline & first_use/CubeK rule!) across:
#    - sum, amax, amin (with -0.0 vs +0.0 and NaN propagation!), var_mean (Welford),
#      LayerNorm, RMSNorm, softmax!
for mode in ("baseline", "first_use"):
    b0 = bridge.launch_count()
    got_sum, _ = compile_and_run(lambda t: t.sum(-1), x_gpu, tuning=mode)
    if mode == "first_use":
        assert bridge.launch_count() > b0, "first_use float64 sum must invoke CubeK bridge"
    for row_i, (got_v, exact_v) in enumerate(zip(got_sum.tolist(), truth_sum)):
        scale = max(1.0, row_l1[row_i])
        assert abs(got_v - exact_v) / scale <= 1e-13, f"sum ({mode}) row {row_i}"

    # Exact-bit max / min including IEEE-754 (-0.0 < +0.0) and NaN propagation!
    # Note: CubeCL/CubeK use IEEE-754 order-independent signed-zero extrema
    # (amax([0.0, -0.0]) = +0.0, amin([0.0, -0.0]) = -0.0), whereas eager CUDA
    # torch.amin uses order-dependent `<` (`0.0 < -0.0` is false -> returns first zero).
    ex_rows = torch.tensor([
        [0.0, -0.0, -0.0, 0.0],
        [-0.0, -0.0, -0.0, -0.0],
        [1.0, float("nan"), -5.0, 2.0],
        [1.0 + 2.0**-52, 1.0, 1.0 + 2.0**-51, -1e100],
    ], dtype=torch.float64, device=DEV)
    expected_extrema = {
        "amax": torch.tensor([0.0, -0.0, float("nan"), 1.0 + 2.0**-51], dtype=torch.float64, device=DEV),
        "amin": torch.tensor([-0.0, -0.0, float("nan"), -1e100], dtype=torch.float64, device=DEV),
    }
    for name, fn in (("amax", lambda t: t.amax(-1)), ("amin", lambda t: t.amin(-1))):
        got_ex, _ = compile_and_run(fn, ex_rows, tuning=mode)
        want_ex = expected_extrema[name]
        nm = torch.isnan(want_ex)
        assert torch.equal(torch.isnan(got_ex), nm), f"{name} ({mode}) NaN mismatch"
        assert torch.equal(f64_bits(got_ex)[~nm], f64_bits(want_ex)[~nm]), f"{name} ({mode}) bit mismatch"
        eager_ex = fn(ex_rows)
        assert torch.equal(got_ex[~nm], eager_ex[~nm]), f"{name} ({mode}) eager value mismatch"
        # Also verify larger 8x512 row invokes CubeK bridge under first_use!
        b_ex = bridge.launch_count()
        got_big, _ = compile_and_run(fn, x_gpu, tuning=mode)
        assert torch.equal(f64_bits(got_big), f64_bits(fn(x_gpu))), f"{name} 8x512 ({mode}) mismatch"
        if mode == "first_use":
            assert bridge.launch_count() > b_ex, f"first_use float64 {name} must invoke CubeK bridge"

    # Welford var_mean on 1e8-offset rows (exact Fraction oracle proves binary64 precision!)
    b_vm = bridge.launch_count()
    (got_var, got_mean), _ = compile_and_run(
        lambda t: torch.var_mean(t, dim=-1, correction=0), x_gpu, tuning=mode
    )
    if mode == "first_use":
        assert bridge.launch_count() > b_vm, "first_use float64 var_mean must invoke CubeK bridge"
    for row_i, (gv, gm, tm, tm2) in enumerate(zip(got_var.tolist(), got_mean.tolist(), truth_mean, truth_m2)):
        mean_scale = max(1.0, row_l1[row_i] / cols)
        assert abs(gm - tm) / mean_scale <= 1e-13, f"mean ({mode}) row {row_i}: got={gm} exact={tm}"
        exact_var = tm2 / cols
        assert abs(gv - exact_var) / max(1e-12, abs(exact_var)) <= 1e-6, (
            f"var ({mode}) row {row_i}: got={gv} exact={exact_var}"
        )

    # LayerNorm, RMSNorm, softmax in float64 (composed multi-stage reductions!)
    x_norm = (torch.randn(16, 256, generator=torch.Generator().manual_seed(7), dtype=torch.float64) + 100.0).to(DEV)
    w_norm = torch.linspace(0.5, 1.5, 256, dtype=torch.float64, device=DEV)
    b_norm = torch.linspace(-0.2, 0.2, 256, dtype=torch.float64, device=DEV)

    b_ln = bridge.launch_count()
    got_ln, _ = compile_and_run(lambda t, w, b: F.layer_norm(t, (256,), w, b, eps=1e-12), x_norm, w_norm, b_norm, tuning=mode)
    if mode == "first_use":
        assert bridge.launch_count() > b_ln, "first_use float64 LayerNorm must invoke CubeK bridge"
    want_ln = F.layer_norm(x_norm, (256,), w_norm, b_norm, eps=1e-12)
    assert (got_ln - want_ln).abs().max().item() <= 1e-11, f"LayerNorm ({mode}) diff={(got_ln - want_ln).abs().max().item()}"

    b_rms = bridge.launch_count()
    got_rms, _ = compile_and_run(lambda t, w: t * torch.rsqrt((t * t).mean(-1, keepdim=True) + 1e-12) * w, x_norm, w_norm, tuning=mode)
    if mode == "first_use":
        assert bridge.launch_count() > b_rms, "first_use float64 RMSNorm must invoke CubeK bridge"
    want_rms = x_norm * torch.rsqrt((x_norm * x_norm).mean(-1, keepdim=True) + 1e-12) * w_norm
    assert (got_rms - want_rms).abs().max().item() <= 1e-12, f"RMSNorm ({mode}) diff={(got_rms - want_rms).abs().max().item()}"

    b_sm = bridge.launch_count()
    got_sm, _ = compile_and_run(lambda t: torch.softmax(t, dim=-1), x_norm, tuning=mode)
    if mode == "first_use":
        assert bridge.launch_count() > b_sm, "first_use float64 softmax must invoke CubeK bridge"
    want_sm = torch.softmax(x_norm, dim=-1)
    assert (got_sm - want_sm).abs().max().item() <= 1e-12, f"softmax ({mode}) diff={(got_sm - want_sm).abs().max().item()}"

# 5. Long-row (> 2048) float64 Welford (non-persistent path -> emits welford_reduce directly!)
x_long = (torch.randn(4, 3000, generator=torch.Generator().manual_seed(99), dtype=torch.float64) * 1e-2 + 1e6).to(DEV)
long_means, long_m2s = exact_row_mean_m2(x_long.cpu().tolist())
for mode in ("baseline", "first_use"):
    b_long = bridge.launch_count()
    (lv, lm), _ = compile_and_run(lambda t: torch.var_mean(t, dim=-1, correction=0), x_long, tuning=mode)
    for row_i, (gv, gm, tm, tm2) in enumerate(zip(lv.tolist(), lm.tolist(), long_means, long_m2s)):
        assert abs(gm - tm) / max(1.0, abs(tm)) <= 1e-13, f"long mean ({mode}) row {row_i}"
        exact_var = tm2 / 3000
        assert abs(gv - exact_var) / max(1e-12, abs(exact_var)) <= 1e-8, f"long var ({mode}) row {row_i}"
    if mode == "first_use":
        assert bridge.launch_count() > b_long, "first_use long-row float64 Welford must invoke CubeK bridge"

print(json.dumps({"ok": True}))
"""
    )
    out = run_python(code, tmp_path)
    assert out["ok"] is True


def test_float64_mixed_f32_f64_multi_reduction_native_execution(tmp_path):
    """Mixed float32 + float64 multi-reduction in one schema-3 kernel executes
    natively on GPU with independent shared_f32/shared_f64 pools while preserving
    full 53-bit precision on the float64 reduction (and refused by COMPOSED_REDUCE)."""
    from fractions import Fraction

    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path / "mixed_red")
    desc = _mixed_f32_f64_reduction_descriptor()

    rows, cols = 6, 256
    a_cpu = torch.linspace(-2.0, 2.0, rows * cols, dtype=torch.float32).view(rows, cols)
    b_cpu = (
        torch.linspace(-1e-3, 1e-3, rows * cols, dtype=torch.float64).view(rows, cols)
        + 1e8
    )
    a_gpu, b_gpu = a_cpu.to(dev), b_cpu.to(dev)
    truth_a = [float(sum(Fraction(v) for v in row)) for row in a_cpu.tolist()]
    truth_b = [float(sum(Fraction(v) for v in row)) for row in b_cpu.tolist()]

    for plan in (
        PhysicalCandidate("shared_tree_reduction_baseline"),
        PhysicalCandidate("plane_shared", workgroup=(256, 1, 1), plane_width=32),
    ):
        k = LoadedKernel(
            compile_descriptor(desc, plan.to_dict(), cache=cache).artifact, device=dev
        )
        out_a = torch.empty(rows, dtype=torch.float32, device=dev)
        out_b = torch.empty(rows, dtype=torch.float64, device=dev)
        k((rows, cols), a_gpu, b_gpu, out_a, out_b)
        torch.cuda.synchronize(dev)
        for i, (ga, ta) in enumerate(zip(out_a.tolist(), truth_a, strict=True)):
            assert abs(ga - ta) <= 1e-4, f"{plan.strategy} f32 row {i}: {ga} vs {ta}"
        for i, (gb, tb) in enumerate(zip(out_b.tolist(), truth_b, strict=True)):
            assert abs(gb - tb) / max(1.0, abs(tb)) <= 1e-13, (
                f"{plan.strategy} f64 row {i}: {gb} vs {tb}"
            )

    # Also verify narrow-load (float16, vector_width=4) + float64 reduction-scope
    # vector store (emit.rs elem_bytes 16B double2 chunking + binding.py 16B alignment).
    r_sym, c_sym = rules.scalar(0), rules.scalar(1)
    idx_2d = {
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, c_sym]},
            {"op": "reduction"},
        ],
    }
    mixed_store_desc = {
        "schema": 3,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": r_sym,
        "outer": r_sym,
        "reduction_extent": c_sym,
        "scalars": [
            {"id": 0, "dtype": "int64", "positive": True},
            {"id": 1, "dtype": "int64", "positive": True},
        ],
        "buffers": [
            {
                "access": "read",
                "dtype": "float16",
                "offset": rules.constant(0),
                "size": [r_sym, c_sym],
                "stride": [c_sym, rules.constant(1)],
            },
            {
                "access": "write",
                "dtype": "float64",
                "offset": rules.constant(0),
                "size": [r_sym, c_sym],
                "stride": [c_sym, rules.constant(1)],
            },
        ],
        "ops": [
            {
                "id": "x16",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": idx_2d,
                "dtype": "float16",
                "semantic_dtype": "float16",
            },
            {
                "id": "x64",
                "op": "cast",
                "args": ["x16"],
                "dtype": "float64",
                "semantic_dtype": "float64",
            },
            {
                "id": "s64",
                "op": "reduction",
                "args": ["x64"],
                "dtype": "float64",
                "semantic_dtype": "float64",
                "source_dtype": "float64",
                "accumulator_dtype": "float64",
                "reduction_type": "sum",
            },
            {
                "id": "centered",
                "op": "sub",
                "args": ["x64", "s64"],
                "dtype": "float64",
                "semantic_dtype": "float64",
            },
            {
                "op": "store",
                "args": ["centered"],
                "buffer": 1,
                "index": idx_2d,
                "dtype": "float64",
                "semantic_dtype": "float64",
                "iteration_scope": "reduction",
            },
        ],
    }
    w4_plan = PhysicalCandidate(
        "plane_shared", workgroup=(256, 1, 1), vector_width=4, plane_width=32
    ).to_dict()
    art_w4 = compile_descriptor(mixed_store_desc, w4_plan, cache=cache).artifact
    # Verify binding.py enforces 16-byte alignment on the float64 vector store!
    assert art_w4.tensors[1].alignment == 16
    k_w4 = LoadedKernel(art_w4, device=dev)
    x16 = torch.linspace(-2.0, 2.0, rows * cols, dtype=torch.float16, device=dev).view(
        rows, cols
    )
    out64 = torch.empty(rows, cols, dtype=torch.float64, device=dev)
    k_w4((rows, cols), x16, out64)
    torch.cuda.synchronize(dev)
    want64 = x16.double() - x16.double().sum(-1, keepdim=True)
    assert (out64 - want64).abs().max().item() <= 1e-12


def test_float64_mixed_f32_f64_welford_full_shared_scratch_36b_per_unit(tmp_path):
    """Explicit mixed float32 + float64 Welford descriptor exercising BOTH
    three-component shared-memory pools simultaneously (12 + 24 = 36 bytes/unit:
    9216B on 256-unit shared_tree_reduction_baseline and 576B on 512-unit
    plane_shared) and verifying COMPOSED_REDUCE refuses it cleanly (F02)."""
    from fractions import Fraction

    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path / "mixed_welford_36b")

    r_sym, c_sym = rules.scalar(0), rules.scalar(1)
    idx_2d = {
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, c_sym]},
            {"op": "reduction"},
        ],
    }
    desc = {
        "schema": 3,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": r_sym,
        "outer": r_sym,
        "reduction_extent": c_sym,
        "scalars": [
            {"id": 0, "dtype": "int64", "positive": True},
            {"id": 1, "dtype": "int64", "positive": True},
        ],
        "buffers": [
            {
                "access": "read",
                "dtype": "float32",
                "offset": rules.constant(0),
                "size": [r_sym, c_sym],
                "stride": [c_sym, rules.constant(1)],
            },
            {
                "access": "read",
                "dtype": "float64",
                "offset": rules.constant(0),
                "size": [r_sym, c_sym],
                "stride": [c_sym, rules.constant(1)],
            },
            *[
                {
                    "access": "write",
                    "dtype": "float32",
                    "offset": rules.constant(0),
                    "size": [r_sym],
                    "stride": [rules.constant(1)],
                }
                for _ in range(3)
            ],
            *[
                {
                    "access": "write",
                    "dtype": "float64",
                    "offset": rules.constant(0),
                    "size": [r_sym],
                    "stride": [rules.constant(1)],
                }
                for _ in range(3)
            ],
        ],
        "ops": [
            {
                "id": "a",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": idx_2d,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "b",
                "op": "load",
                "args": [],
                "buffer": 1,
                "index": idx_2d,
                "dtype": "float64",
                "semantic_dtype": "float64",
            },
            {
                "id": "wa",
                "op": "reduction",
                "args": ["a"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
                "reduction_type": "welford_reduce",
            },
            {
                "id": "wb",
                "op": "reduction",
                "args": ["b"],
                "dtype": "float64",
                "semantic_dtype": "float64",
                "source_dtype": "float64",
                "accumulator_dtype": "float64",
                "reduction_type": "welford_reduce",
            },
            *[
                {
                    "id": f"wa_{i}",
                    "op": "reduction_component",
                    "args": ["wa"],
                    "index": i,
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                }
                for i in range(3)
            ],
            *[
                {
                    "id": f"wb_{i}",
                    "op": "reduction_component",
                    "args": ["wb"],
                    "index": i,
                    "dtype": "float64",
                    "semantic_dtype": "float64",
                }
                for i in range(3)
            ],
            *[
                {
                    "op": "store",
                    "args": [f"wa_{i}"],
                    "buffer": 2 + i,
                    "index": {"op": "linear"},
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "iteration_scope": "outer",
                }
                for i in range(3)
            ],
            *[
                {
                    "op": "store",
                    "args": [f"wb_{i}"],
                    "buffer": 5 + i,
                    "index": {"op": "linear"},
                    "dtype": "float64",
                    "semantic_dtype": "float64",
                    "iteration_scope": "outer",
                }
                for i in range(3)
            ],
        ],
    }

    rows, cols = 6, 512
    layout_2d = {
        "outer": {"dims": [rows], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]},
    }
    mixed_reason = legality.composed_reduce_reason(
        desc, {"a": layout_2d, "b": layout_2d}, (rows, cols)
    )
    assert (
        mixed_reason is not None
        and "uniform accumulator dtype required" in mixed_reason
    )

    gen = torch.Generator(device="cpu").manual_seed(2026)
    a_cpu = torch.randn(rows, cols, generator=gen, dtype=torch.float32) * 2.0 + 3.0
    b_cpu = torch.randn(rows, cols, generator=gen, dtype=torch.float64) * 1e-3 + 1e8
    a_gpu, b_gpu = a_cpu.to(dev), b_cpu.to(dev)

    def _exact_stats(rows_2d):
        means, m2s = [], []
        for row in rows_2d:
            fr = [Fraction(v) for v in row]
            mu = sum(fr) / len(fr)
            m2 = sum((v - mu) * (v - mu) for v in fr)
            means.append(float(mu))
            m2s.append(float(m2))
        return means, m2s

    a_mean_t, a_m2_t = _exact_stats(a_cpu.tolist())
    b_mean_t, b_m2_t = _exact_stats(b_cpu.tolist())
    assert (
        abs(b_cpu.float().var(-1, correction=0).double()[0].item() * cols - b_m2_t[0])
        / b_m2_t[0]
        > 0.99
    )

    for plan, expected_shared in (
        (PhysicalCandidate("shared_tree_reduction_baseline"), 256 * 36),
        (
            PhysicalCandidate("plane_shared", workgroup=(512, 1, 1), plane_width=32),
            16 * 36,
        ),
    ):
        art = compile_descriptor(desc, plan.to_dict(), cache=cache).artifact
        assert art.launch.shared_bytes == expected_shared, (
            f"{plan.strategy}/{plan.workgroup}: shared_bytes={art.launch.shared_bytes} != {expected_shared}"
        )
        k = LoadedKernel(art, device=dev)
        m32, q32, w32 = (
            torch.empty(rows, dtype=torch.float32, device=dev) for _ in range(3)
        )
        m64, q64, w64 = (
            torch.empty(rows, dtype=torch.float64, device=dev) for _ in range(3)
        )
        k((rows, cols), a_gpu, b_gpu, m32, q32, w32, m64, q64, w64)
        torch.cuda.synchronize(dev)
        assert torch.equal(
            w32, torch.full((rows,), float(cols), dtype=torch.float32, device=dev)
        )
        assert torch.equal(
            w64, torch.full((rows,), float(cols), dtype=torch.float64, device=dev)
        )
        for i in range(rows):
            assert abs(m32[i].item() - a_mean_t[i]) <= 1e-4
            assert abs(q32[i].item() - a_m2_t[i]) / max(1.0, abs(a_m2_t[i])) <= 1e-4
            assert (
                abs(m64[i].item() - b_mean_t[i]) / max(1.0, abs(b_mean_t[i])) <= 1e-13
            )
            # offset/std = 1e11 has binary64 condition number O(1e11 * eps_f64) ~ 1e-5.
            assert abs(q64[i].item() - b_m2_t[i]) / max(1e-12, abs(b_m2_t[i])) <= 1e-5
