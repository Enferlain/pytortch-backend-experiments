"""Narrow integer tensor storage qualification (OpenSpec narrow-integer-storage, bead 4x9.11.1).

Covers Tasks 2.2 and 2.3:
- Sign- vs. zero-extension on load and two's-complement wrapping/narrowing on store
- Float <-> narrow-int storage conversions, explicitly distinguishing:
  (1) documented semantics (finite in-range truncation toward zero),
  (2) observed target-specific exceptional behavior (NaN, +-inf, out-of-range),
  (3) intentional eager-CUDA compatibility policy (vs. Triton saturation)
- Exact encoded-bit storage bitcasts (float32<->int32, float16/bfloat16<->int16, int8<->uint8)
- Mixed-width fused arithmetic, F.pad, torch.where, arange(int32), full(uint8)
- Rejection of uint16/uint32/uint64 storage by name
- Scalar-vs-vectorized equivalence across tail extents and shifted/misaligned pointers
- Runtime ABI guards (wrong width/signedness, undersized span, overlapping output alias)
"""

import os

import pytest
import torch

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor import legality, tuning
from cubecl_torch.runtime import rules
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.testing.fixtures import native_launches, run_python

LAUNCH_HELPER = """
from cubecl_torch.testing.fixtures import native_launches

def check_exact(fn, *args, require_launch=True):
    torch._dynamo.reset()
    f = torch.compile(fn, backend=ci.compile_backend)
    want = fn(*args)
    got = f(*args)
    torch.cuda.synchronize()
    before = native_launches()
    got2 = f(*args)
    torch.cuda.synchronize()
    launches = native_launches() - before
    if require_launch:
        assert launches > 0, f"expected native launch, got {launches}"
    assert got.dtype == want.dtype and got.shape == want.shape, (
        got.dtype, want.dtype, got.shape, want.shape
    )
    assert torch.equal(got, want), f"mismatch: got={got} want={want}"
    assert torch.equal(got2, want), f"second-run mismatch: got={got2} want={want}"
    return launches
"""


def _pointwise_add_one_descriptor(dtype_name: str) -> dict:
    """Dynamic schema-4 descriptor for ``y = x + 1`` in ``dtype_name``."""
    n = rules.scalar(0)
    buf = {
        "dtype": dtype_name,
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
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
            },
            {
                "id": "one",
                "op": "constant",
                "args": [],
                "value": 1,
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
            },
            {
                "id": "y",
                "op": "add",
                "args": ["x", "one"],
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
            },
            {
                "op": "store",
                "args": ["y"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
            },
        ],
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_sign_zero_extension_and_wrapping_boundaries(tmp_path):
    """Loads preserve signedness (sign- vs zero-extension) and narrowing stores wrap mod 2^width."""
    code = (
        LAUNCH_HELPER
        + """
cases = {
    "int8_boundaries": (
        lambda x: (x.to(torch.int64), (x + 1), (x - 1), (-x)),
        (torch.tensor([-128, -127, -1, 0, 1, 126, 127], device="cuda", dtype=torch.int8),),
    ),
    "int16_boundaries": (
        lambda x: (x.to(torch.int64), (x + 1), (x - 1), (-x)),
        (torch.tensor([-32768, -32767, -128, -1, 0, 1, 127, 128, 255, 32766, 32767], device="cuda", dtype=torch.int16),),
    ),
    "int32_boundaries": (
        lambda x: (x.to(torch.int64), (x + 1), (x - 1), (-x)),
        (torch.tensor([-2147483648, -2147483647, -1, 0, 1, 127, 128, 255, 2147483646, 2147483647], device="cuda", dtype=torch.int32),),
    ),
    "uint8_boundaries": (
        lambda x: (x.to(torch.int64), (x + 1), (x - 1)),
        (torch.tensor([0, 1, 127, 128, 254, 255], device="cuda", dtype=torch.uint8),),
    ),
}
out = {}
for name, (fn, args) in cases.items():
    torch._dynamo.reset()
    f = torch.compile(fn, backend=ci.compile_backend)
    want = fn(*args)
    got = f(*args)
    torch.cuda.synchronize()
    before = native_launches()
    got2 = f(*args)
    torch.cuda.synchronize()
    launches = native_launches() - before
    assert launches > 0, (name, launches)
    for w, g, g2 in zip(want, got, got2):
        assert g.dtype == w.dtype and torch.equal(g, w) and torch.equal(g2, w), (name, g, w)
    out[name] = launches

# Narrowing stores from wide int64 wrap modulo 2^width for every narrow dtype.
wide = torch.tensor(
    [-2147483649, -2147483648, -32769, -32768, -129, -128, -1, 0, 1, 127, 128, 255, 256, 32767, 32768, 2147483647, 2147483648],
    device="cuda",
    dtype=torch.int64,
)
for target in (torch.int8, torch.int16, torch.int32, torch.uint8):
    out[f"narrow_{target}"] = check_exact(lambda x, t=target: (x + 3).to(t), wide)

# Non-contiguous strided narrow-int views (transposed + sliced).
for dt in (torch.int8, torch.int16, torch.int32, torch.uint8):
    m = torch.arange(12 * 17, device="cuda", dtype=torch.int64).to(dt).view(12, 17)
    view = m.t()[1::2, 2::3]
    assert not view.is_contiguous()
    out[f"strided_{dt}"] = check_exact(lambda x: x + 1, view)

print(json.dumps(out))
"""
    )
    result = run_python(code, tmp_path)
    assert all(v > 0 for v in result.values()), result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_float_to_narrow_int_conversions_classified(tmp_path):
    """Float <-> narrow-int storage conversions with explicit semantic classification.

    Classification (Design Decision 6):
    1. Documented semantics: finite source values whose *actual represented value
       after conversion to the source float dtype* truncates inside ``[min, max]``
       truncate toward zero.
    2. Observed target-specific behavior: NaN, +-inf, negative->uint8, and
       out-of-range represented finite values (including FP32 literals that round
       out-of-range when converted to FP16/BF16, e.g. BF16(127.9) == 128.0 for
       INT8) wrap via a wider integer on eager CUDA whereas Triton saturates.
    3. Intentional compatibility policy: per ``integer-arithmetic``, CubeCL
       matches eager CUDA on exceptional conversions rather than Triton's
       saturation.
    """
    code = (
        LAUNCH_HELPER
        + """
out = {}

# Concrete check that FP16/BF16 source rounding changes classification:
# BF16 rounds 127.9 -> 128.0 (outside int8 [-128, 127]), while FP16 rounds 127.9 -> 127.875 (in-range).
assert torch.tensor([127.9], dtype=torch.float32).to(torch.bfloat16).item() == 128.0
assert torch.tensor([127.9], dtype=torch.float32).to(torch.float16).item() == 127.875

# Destination-specific candidate pools covering fractional edges, exact min/max,
# rounded-to-boundary values, out-of-range finite values, NaN, and +-inf.
pools = {
    torch.int8: [
        float("nan"), float("inf"), float("-inf"),
        -300.5, -129.9, -129.0, -128.9, -128.5, -128.0, -127.9, -127.1,
        -2.9, -1.5, -0.9, -0.0, 0.0, 0.9, 1.5, 2.9,
        126.9, 127.0, 127.4, 127.5, 127.9, 128.0, 128.5, 256.5,
    ],
    torch.uint8: [
        float("nan"), float("inf"), float("-inf"),
        -129.9, -1.5, -1.0, -0.9, -0.5, -0.0, 0.0, 0.9, 1.5,
        127.5, 127.9, 128.0, 128.5,
        254.9, 255.0, 255.4, 255.5, 255.9, 256.0, 256.5, 512.0,
    ],
    torch.int16: [
        float("nan"), float("inf"), float("-inf"),
        -1e6, -70000.0, -65504.0, -33000.0, -32769.0, -32768.5, -32768.0,
        -32767.5, -32767.0, -256.5, -1.5, -0.0, 0.0, 1.5, 256.5,
        32640.0, 32766.0, 32767.0, 32767.4, 32767.5, 32768.0, 32768.5,
        33000.0, 65504.0, 70000.0, 1e6,
    ],
    torch.int32: [
        float("nan"), float("inf"), float("-inf"),
        -1e10, -3e9, -2147483904.0, -2147483648.0, -2147483520.0, -16777216.0,
        -65536.5, -32768.5, -1.5, -0.0, 0.0, 1.5, 32768.5, 65536.5,
        16777216.0, 2147483520.0, 2147483648.0, 2147483904.0, 3e9, 1e10,
    ],
}

for idt, literals in pools.items():
    info = torch.iinfo(idt)
    base_pool = torch.tensor(literals, device="cuda", dtype=torch.float32)
    for fdt in (torch.float32, torch.float16, torch.bfloat16):
        # Classify strictly by the ACTUAL represented source value after fdt conversion.
        src = base_pool.to(fdt)
        rep = src.to(torch.float64)
        trunc = torch.trunc(rep)
        in_range = torch.isfinite(rep) & (trunc >= info.min) & (trunc <= info.max)
        doc_vals = src[in_range]
        exc_vals = src[~in_range]
        assert doc_vals.numel() > 0 and exc_vals.numel() > 0, (fdt, idt)

        # Verify BF16(127.9) == 128.0 is placed in exc_vals for int8, not doc_vals.
        if fdt is torch.bfloat16 and idt is torch.int8:
            assert (doc_vals.to(torch.float64) < 128.0).all()
            assert (exc_vals.to(torch.float64) == 128.0).any()

        # (1) Documented finite in-range truncation toward zero: verify both
        # independent truncation formula and compiled-vs-eager exact equality.
        expected_trunc = torch.trunc(doc_vals.to(torch.float64)).to(torch.int64).to(idt)
        assert torch.equal(doc_vals.to(idt), expected_trunc), (fdt, idt)
        out[f"doc_f2i_{fdt}_{idt}"] = check_exact(lambda x, t=idt: x.to(t), doc_vals)

        # (2)/(3) Observed target-specific exceptional values & eager-CUDA policy.
        out[f"policy_exceptional_{fdt}_{idt}"] = check_exact(
            lambda x, t=idt: x.to(t), exc_vals
        )

    # Round-trip narrow integer boundary values -> float storage.
    if idt is torch.uint8:
        ibound = [0, 1, 127, 128, 254, 255]
    else:
        ibound = [info.min, info.min + 1, -128, -1, 0, 1, 127, info.max - 1, info.max]
    ints = torch.tensor(ibound, device="cuda", dtype=idt)
    for fdt in (torch.float32, torch.float16, torch.bfloat16):
        out[f"doc_i2f_{idt}_{fdt}"] = check_exact(lambda x, t=fdt: x.to(t), ints)

print(json.dumps(out))
"""
    )
    result = run_python(code, tmp_path)
    assert all(v > 0 for v in result.values()), result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_exact_encoded_bit_storage_bitcasts(tmp_path):
    """Exact encoded-bit storage bitcasts across float32<->int32, f16/bf16<->int16, int8<->uint8.

    Qualifies +0.0, -0.0, subnormals, +-inf, and relevant NaN encodings.
    Note: half-precision (float16/bfloat16) NaN payload canonicalization during
    f16/bf16 <-> f32 compute round-trips is an existing tracked caveat (bead ddu).
    """
    code = (
        LAUNCH_HELPER
        + """
out = {}

# float32 <-> int32: exact bit preservation including +0.0, -0.0, subnormals, +-inf, and NaN payloads.
# Fuse an arithmetic op around view() so Inductor emits to_dtype_bitcast in a generated kernel.
f32_bits = torch.tensor(
    [
        0x00000000,   # +0.0
        -0x80000000,  # -0.0 (0x80000000 as signed int32)
        0x00000001,   # smallest +subnormal
        -0x7FFFFFFF,  # smallest -subnormal (0x80000001)
        0x3F800000,   # +1.0
        -0x40800000,  # -1.0 (0xBF800000)
        0x7F800000,   # +inf
        -0x00800000,  # -inf (0xFF800000)
        0x7FC00000,   # canonical qNaN
        0x7FC01234,   # custom +qNaN payload
        -0x003FEDCB,  # custom -qNaN payload
    ],
    device="cuda",
    dtype=torch.int32,
)
out["i32_to_f32_bits"] = check_exact(
    lambda i: (i ^ 0).view(torch.float32).view(torch.int32),
    f32_bits,
)
out["f32_to_i32_bits"] = check_exact(
    lambda x: (x.view(torch.int32) ^ 0),
    f32_bits.view(torch.float32),
)
# Also store float32 output directly and verify exact bit representation via view(int32).
torch._dynamo.reset()
fn_f32 = lambda i: (i ^ 0).view(torch.float32)
f_f32 = torch.compile(fn_f32, backend=ci.compile_backend)
got_f32 = f_f32(f32_bits)
torch.cuda.synchronize()
before = native_launches()
got_f32_2 = f_f32(f32_bits)
torch.cuda.synchronize()
want_f32 = fn_f32(f32_bits)
assert torch.equal(got_f32.view(torch.int32), want_f32.view(torch.int32))
assert torch.equal(got_f32_2.view(torch.int32), want_f32.view(torch.int32))
out["i32_to_f32_direct"] = native_launches() - before

# int8 <-> uint8: all 256 byte patterns preserved bit-for-bit.
u8_all = torch.arange(256, device="cuda", dtype=torch.uint8)
i8_all = u8_all.view(torch.int8)
out["u8_to_i8"] = check_exact(lambda x: (x ^ 0).view(torch.int8), u8_all)
out["i8_to_u8"] = check_exact(lambda x: (x ^ 0).view(torch.uint8), i8_all)

# float16 <-> int16 and bfloat16 <-> int16: exact encoded bits for +0.0, -0.0,
# subnormals, normals, and +-inf. (NaN payload canonicalization through f32
# compute round-trips is tracked separately under bead ddu.)
f16_bits = torch.tensor(
    [
        0x0000,   # +0.0
        -0x8000,  # -0.0 (0x8000)
        0x0001,   # smallest +subnormal
        -0x7FFF,  # smallest -subnormal (0x8001)
        0x3C00,   # +1.0
        -0x4400,  # -1.0 (0xBC00)
        0x7C00,   # +inf
        -0x0400,  # -inf (0xFC00)
    ],
    device="cuda",
    dtype=torch.int16,
)
bf16_bits = torch.tensor(
    [
        0x0000,   # +0.0
        -0x8000,  # -0.0 (0x8000)
        0x0001,   # smallest +subnormal
        -0x7FFF,  # smallest -subnormal (0x8001)
        0x3F80,   # +1.0
        -0x4080,  # -1.0 (0xBF80)
        0x7F80,   # +inf
        -0x0080,  # -inf (0xFF80)
    ],
    device="cuda",
    dtype=torch.int16,
)
for label, fdt, bits in (("f16", torch.float16, f16_bits), ("bf16", torch.bfloat16, bf16_bits)):
    out[f"{label}_to_i16"] = check_exact(lambda x: x.view(torch.int16) ^ 0, bits.view(fdt))
    out[f"i16_to_{label}"] = check_exact(
        lambda i, t=fdt: (i ^ 0).view(t).view(torch.int16),
        bits,
    )
    # Verify NaN still round-trips as NaN (exact payload caveat tracked in bead ddu).
    nan_i16 = torch.tensor([0x7E00 if fdt == torch.float16 else 0x7FC0], device="cuda", dtype=torch.int16)
    torch._dynamo.reset()
    f_nan = torch.compile(lambda i, t=fdt: (i ^ 0).view(t), backend=ci.compile_backend)
    got_nan = f_nan(nan_i16)
    torch.cuda.synchronize()
    before = native_launches()
    got_nan_2 = f_nan(nan_i16)
    torch.cuda.synchronize()
    assert native_launches() - before > 0, label
    assert torch.isnan(got_nan).all().item() and torch.isnan(got_nan_2).all().item(), (label, got_nan)

print(json.dumps(out))
"""
    )
    result = run_python(code, tmp_path)
    assert all(v > 0 for v in result.values()), result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_mixed_width_fusion_masked_fills_and_index_generated_outputs(tmp_path):
    """Mixed-width fused arithmetic, F.pad, torch.where, arange(int32), and full(uint8)."""
    code = (
        LAUNCH_HELPER
        + """
import torch.nn.functional as F

a_i8 = torch.tensor([-128, -5, 0, 7, 127], device="cuda", dtype=torch.int8)
b_u8 = torch.tensor([0, 1, 127, 128, 255], device="cuda", dtype=torch.uint8)
c_i16 = torch.tensor([-32768, -10, 0, 100, 32767], device="cuda", dtype=torch.int16)
d_i32 = torch.tensor([-100000, -1, 0, 42, 100000], device="cuda", dtype=torch.int32)
mask = torch.tensor([True, False, True, False, True], device="cuda", dtype=torch.bool)

out = {
    "mixed_i8_u8_to_i16": check_exact(lambda a, b: (a + b) * 2, a_i8, b_u8),
    "mixed_i8_i16_i32": check_exact(lambda a, c, d: a + c + d, a_i8, c_i16, d_i32),
    "mixed_u8_scale_f32_to_i16": check_exact(
        lambda b: (b.to(torch.float32) * 1.5 - 50.0).to(torch.int16), b_u8
    ),
    "pad_int8": check_exact(lambda x: F.pad(x, (3, 4), mode="constant", value=-7), a_i8),
    "pad_int16": check_exact(lambda x: F.pad(x, (2, 5), mode="constant", value=1234), c_i16),
    "pad_int32": check_exact(lambda x: F.pad(x, (4, 1), mode="constant", value=-99), d_i32),
    "pad_uint8": check_exact(lambda x: F.pad(x, (1, 3), mode="constant", value=200), b_u8),
    "where_int8": check_exact(lambda m, a: torch.where(m, a, a.new_full(a.shape, -1)), mask, a_i8),
    "where_uint8": check_exact(lambda m, b: torch.where(m, b, b.new_full(b.shape, 255)), mask, b_u8),
    "where_int16": check_exact(lambda m, c: torch.where(m, c, c + 1), mask, c_i16),
    "where_int32": check_exact(lambda m, d: torch.where(m, d, d - 1), mask, d_i32),
    "arange_int32": check_exact(
        lambda x: torch.arange(x.numel(), device=x.device, dtype=torch.int32) + x,
        d_i32,
    ),
    "full_uint8": check_exact(
        lambda x: torch.full(x.shape, 173, device=x.device, dtype=torch.uint8) ^ x,
        b_u8,
    ),
}
print(json.dumps(out))
"""
    )
    result = run_python(code, tmp_path)
    assert all(v > 0 for v in result.values()), result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_unsupported_unsigned_storage_rejected_by_name(tmp_path):
    """uint16, uint32, and uint64 storage stay rejected by name without compiling."""
    code = """
from cubecl_torch.inductor import kernels
out = {}
for dt in (torch.uint16, torch.uint32, torch.uint64):
    x = torch.arange(16, device="cuda", dtype=torch.int64).to(dt)
    for label, fn, arg in (
        (f"input_{dt}", lambda t: t + 1, x),
        (f"output_{dt}", lambda t, target=dt: (t + 1).to(target), torch.arange(16, device="cuda", dtype=torch.int32)),
    ):
        torch._dynamo.reset()
        before = kernels.COMPILER_INVOCATIONS
        try:
            torch.compile(fn, backend=ci.compile_backend)(arg)
            out[label] = ["accepted", False]
        except Exception as e:
            out[label] = [str(e), kernels.COMPILER_INVOCATIONS == before]
print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    for dt_name in ("uint16", "uint32", "uint64"):
        for prefix in ("input", "output"):
            key = f"{prefix}_torch.{dt_name}"
            msg, no_compile = result[key]
            assert no_compile, (key, msg)
            assert dt_name in msg and "unsupported" in msg.lower(), (key, msg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_scalar_vs_vectorized_equivalence_tails_and_alignments(tmp_path):
    """Direct descriptor scalar-vs-vector equivalence across tails, plus alignment & width legality."""
    specs = [
        ("int32", torch.int32, (2, 4), (8,)),
        ("int16", torch.int16, (2, 4, 8), ()),
        ("int8", torch.int8, (2, 4, 8), ()),
        ("uint8", torch.uint8, (2, 4, 8), ()),
    ]
    extents = (1, 3, 7, 8, 9, 15, 16, 17, 255, 256, 257, 1031)

    cache = ArtifactCache(tmp_path)
    for dtype_name, torch_dtype, legal_widths, illegal_widths in specs:
        desc = _pointwise_add_one_descriptor(dtype_name)
        scalar_plan = PhysicalCandidate("scalar_pointwise_baseline")
        scalar_kernel = LoadedKernel(
            compile_descriptor(desc, scalar_plan.to_dict(), cache=cache).artifact
        )

        # Legality rejects over-width vector plans (e.g., int32 width=8 -> 32 B > 16 B).
        aligned_in = torch.arange(64, device="cuda", dtype=torch.int64).to(torch_dtype)
        aligned_out = torch.empty_like(aligned_in)
        target = {"device_max_threads": 1024, "plane_width": 32}
        for bad_w in illegal_widths:
            bad_plan = PhysicalCandidate("vector_pointwise", (128, 1, 1), bad_w)
            reason = legality.structural_reason(
                bad_plan, desc, [64], [aligned_in, aligned_out], target
            )
            assert reason == "unsupported storage transaction width", (
                dtype_name,
                bad_w,
                reason,
            )

        for width in legal_widths:
            vec_plan = PhysicalCandidate("vector_pointwise", (128, 1, 1), width)
            # Aligned pointers are legal.
            assert (
                legality.structural_reason(
                    vec_plan, desc, [64], [aligned_in, aligned_out], target
                )
                is None
            ), (dtype_name, width)

            # Shifted sub-slice pointers: verify alignment boundary matches width * elem_size.
            for shift in (1, 2, 4):
                shifted_in = aligned_in[shift : shift + 32]
                shifted_out = aligned_out[:32]
                reason = legality.structural_reason(
                    vec_plan, desc, [32], [shifted_in, shifted_out], target
                )
                req_align = min(16, width * torch_dtype.itemsize)
                if shifted_in.data_ptr() % req_align == 0:
                    assert reason is None, (dtype_name, width, shift, reason)
                else:
                    assert reason == "runtime pointer is misaligned", (
                        dtype_name,
                        width,
                        shift,
                        reason,
                    )

            vec_artifact = compile_descriptor(
                desc, vec_plan.to_dict(), cache=cache
            ).artifact
            req_align = min(16, width * torch_dtype.itemsize)
            assert [t.alignment for t in vec_artifact.tensors] == [req_align, req_align]
            vec_kernel = LoadedKernel(vec_artifact)
            assert vec_kernel.launch_check is None

            # Direct LoadedKernel enforces alignment before enqueue (both input & output).
            misaligned_in = aligned_in[1:33]
            misaligned_out = aligned_out[1:33]
            assert misaligned_in.data_ptr() % req_align != 0
            assert misaligned_out.data_ptr() % req_align != 0
            before_launches = native_launches()
            with pytest.raises(LaunchContractError, match="misaligned") as exc_in:
                vec_kernel([32], misaligned_in, aligned_out[:32])
            assert exc_in.value.kind == "layout"
            assert vec_kernel.launch_count == 0 and native_launches() == before_launches
            with pytest.raises(LaunchContractError, match="misaligned") as exc_out:
                vec_kernel([32], aligned_in[:32], misaligned_out)
            assert exc_out.value.kind == "layout"
            assert vec_kernel.launch_count == 0 and native_launches() == before_launches

            for n in extents:
                # Seed with boundary-spanning values (including negative / >=128 / wrap edges).
                base = torch.arange(n, device="cuda", dtype=torch.int64) - (n // 2)
                if torch_dtype == torch.int8:
                    base = base - 120
                elif torch_dtype == torch.uint8:
                    base = base + 125
                x = base.to(torch_dtype)
                want = x + 1
                out_scalar = torch.empty_like(x)
                out_vec = torch.empty_like(x)
                scalar_kernel([n], x, out_scalar)
                vec_kernel([n], x, out_vec)
                torch.cuda.synchronize()
                assert torch.equal(out_scalar, want), (dtype_name, width, n, "scalar")
                assert torch.equal(out_vec, out_scalar), (
                    dtype_name,
                    width,
                    n,
                    "vector",
                )

    # End-to-end torch.compile on shifted (misaligned) narrow-int sub-slices picks a legal plan.
    code = (
        LAUNCH_HELPER
        + """
out = {}
for dt in (torch.int8, torch.int16, torch.int32, torch.uint8):
    big = (torch.arange(1050, device="cuda", dtype=torch.int64) - 520).to(dt)
    for shift in (1, 2, 3):
        sub = big[shift : shift + 1024]
        out[f"shifted_{dt}_{shift}"] = check_exact(lambda x: x + 1, sub)
print(json.dumps(out))
"""
    )
    result = run_python(code, tmp_path)
    assert all(v > 0 for v in result.values()), result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_runtime_abi_guards_for_narrow_integers(tmp_path):
    """Runtime refuses wrong width/signedness, undersized spans, and overlapping output aliases."""
    n = 64
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()

    # 1. Wrong width or signedness mismatch -> LaunchContractError("dtype").
    mismatch_pairs = [
        ("int8", torch.int8, torch.uint8),
        ("uint8", torch.uint8, torch.int8),
        ("int16", torch.int16, torch.int32),
        ("int32", torch.int32, torch.int64),
        ("int32", torch.int32, torch.float32),
    ]
    cache = ArtifactCache(tmp_path)
    for expected_name, expected_dt, wrong_dt in mismatch_pairs:
        kernel = LoadedKernel(
            compile_descriptor(
                _pointwise_add_one_descriptor(expected_name), plan, cache=cache
            ).artifact
        )
        good_in = torch.zeros(n, device="cuda", dtype=expected_dt)
        good_out = torch.empty(n, device="cuda", dtype=expected_dt)
        bad_in = torch.zeros(n, device="cuda", dtype=wrong_dt)
        bad_out = torch.empty(n, device="cuda", dtype=wrong_dt)
        with pytest.raises(LaunchContractError) as exc_in:
            kernel([n], bad_in, good_out)
        assert exc_in.value.kind == "dtype", (expected_name, wrong_dt, exc_in.value)
        with pytest.raises(LaunchContractError) as exc_out:
            kernel([n], good_in, bad_out)
        assert exc_out.value.kind == "dtype", (expected_name, wrong_dt, exc_out.value)

    # 2. Undersized storage span & overlapping output aliases on narrow integer tensors.
    for dtype_name, torch_dt in (
        ("int8", torch.int8),
        ("int16", torch.int16),
        ("int32", torch.int32),
        ("uint8", torch.uint8),
    ):
        kernel = LoadedKernel(
            compile_descriptor(
                _pointwise_add_one_descriptor(dtype_name), plan, cache=cache
            ).artifact
        )
        # Undersized span: input/output shape mismatch and undersized backing storage.
        short_in = torch.zeros(n - 1, device="cuda", dtype=torch_dt)
        good_in = torch.zeros(n, device="cuda", dtype=torch_dt)
        short_out = torch.empty(n - 1, device="cuda", dtype=torch_dt)
        good_out = torch.empty(n, device="cuda", dtype=torch_dt)
        with pytest.raises(LaunchContractError) as exc_span:
            kernel([n], short_in, good_out)
        assert exc_span.value.kind == "layout", (dtype_name, exc_span.value)
        with pytest.raises(LaunchContractError) as exc_out_extent:
            kernel([n], good_in, short_out)
        assert exc_out_extent.value.kind == "extent", (
            dtype_name,
            exc_out_extent.value,
        )
        # Matching numel (n,) with wrong stride on narrow-int output hits layout guard.
        strided_out = torch.empty(2 * n, device="cuda", dtype=torch_dt)[::2]
        with pytest.raises(LaunchContractError) as exc_out_layout:
            kernel([n], good_in, strided_out)
        assert exc_out_layout.value.kind == "layout", (
            dtype_name,
            exc_out_layout.value,
        )

        # Exact alias (same storage for read and write).
        shared = torch.zeros(n + 4, device="cuda", dtype=torch_dt)
        with pytest.raises(LaunchContractError) as exc_same:
            kernel([n], shared[:n], shared[:n])
        assert exc_same.value.kind == "alias", (dtype_name, exc_same.value)

        # Partial overlap (shifted by 1 element).
        with pytest.raises(LaunchContractError) as exc_overlap:
            kernel([n], shared[:n], shared[1 : n + 1])
        assert exc_overlap.value.kind == "alias", (dtype_name, exc_overlap.value)

        # Even non-overlapping slices of one backing storage are refused when
        # shared between an input and an output (stronger input/output alias contract).
        big = torch.arange(2 * n, device="cuda", dtype=torch.int64).to(torch_dt)
        with pytest.raises(LaunchContractError) as exc_shared_io:
            kernel([n], big[:n], big[n:])
        assert exc_shared_io.value.kind == "alias", (dtype_name, exc_shared_io.value)

        # Separate backing storages succeed and match eager.
        inp = big[:n].clone()
        out = torch.empty_like(inp)
        kernel([n], inp, out)
        torch.cuda.synchronize()
        assert torch.equal(out, inp + 1), dtype_name


def _pointwise_cast_descriptor(in_dtype: str, out_dtype: str) -> dict:
    """Dynamic schema-4 descriptor for ``y = x.to(out_dtype)``."""
    n = rules.scalar(0)
    in_buf = {
        "access": "read",
        "dtype": in_dtype,
        "offset": rules.constant(0),
        "size": [n],
        "stride": [rules.constant(1)],
    }
    out_buf = {
        "access": "write",
        "dtype": out_dtype,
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
                "dtype": in_dtype,
                "semantic_dtype": in_dtype,
            },
            {
                "id": "y",
                "op": "cast",
                "args": ["x"],
                "dtype": out_dtype,
                "semantic_dtype": out_dtype,
            },
            {
                "op": "store",
                "args": ["y"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": out_dtype,
                "semantic_dtype": out_dtype,
            },
        ],
    }


def _mixed_two_input_descriptor(a_dtype: str, b_dtype: str, out_dtype: str) -> dict:
    """Dynamic schema-4 descriptor for ``y = a.to(out_dtype) + b.to(out_dtype)``."""
    n = rules.scalar(0)

    def _buf(access: str, dt: str) -> dict:
        return {
            "access": access,
            "dtype": dt,
            "offset": rules.constant(0),
            "size": [n],
            "stride": [rules.constant(1)],
        }

    ops = [
        {
            "id": "a",
            "op": "load",
            "args": [],
            "buffer": 0,
            "index": {"op": "linear"},
            "dtype": a_dtype,
            "semantic_dtype": a_dtype,
        },
        {
            "id": "b",
            "op": "load",
            "args": [],
            "buffer": 1,
            "index": {"op": "linear"},
            "dtype": b_dtype,
            "semantic_dtype": b_dtype,
        },
    ]
    a_id, b_id = "a", "b"
    if a_dtype != out_dtype:
        ops.append(
            {
                "id": "ac",
                "op": "cast",
                "args": ["a"],
                "dtype": out_dtype,
                "semantic_dtype": out_dtype,
            }
        )
        a_id = "ac"
    if b_dtype != out_dtype:
        ops.append(
            {
                "id": "bc",
                "op": "cast",
                "args": ["b"],
                "dtype": out_dtype,
                "semantic_dtype": out_dtype,
            }
        )
        b_id = "bc"
    ops.extend(
        [
            {
                "id": "y",
                "op": "add",
                "args": [a_id, b_id],
                "dtype": out_dtype,
                "semantic_dtype": out_dtype,
            },
            {
                "op": "store",
                "args": ["y"],
                "buffer": 2,
                "index": {"op": "linear"},
                "dtype": out_dtype,
                "semantic_dtype": out_dtype,
            },
        ]
    )
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n,
        "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
        "buffers": [
            _buf("read", a_dtype),
            _buf("read", b_dtype),
            _buf("write", out_dtype),
        ],
        "ops": ops,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_narrow_integer_vector_tail_canaries_and_mixed_width(tmp_path):
    """F02: Vectorized narrow-integer tail stores stay confined inside surrounding storage canaries."""
    cache = ArtifactCache(tmp_path)
    tail_extents = (1, 3, 7, 9, 15, 17, 255, 257)
    sentinels = {
        torch.int8: -91,
        torch.uint8: 213,
        torch.int16: -12345,
        torch.int32: -135792468,
    }

    # 1. Same-width vectorized kernels across all legal widths.
    same_specs = [
        ("int32", torch.int32, (2, 4)),
        ("int16", torch.int16, (2, 4, 8)),
        ("int8", torch.int8, (2, 4, 8)),
        ("uint8", torch.uint8, (2, 4, 8)),
    ]
    for dtype_name, torch_dt, widths in same_specs:
        desc = _pointwise_add_one_descriptor(dtype_name)
        sentinel = sentinels[torch_dt]
        for width in widths:
            plan = PhysicalCandidate("vector_pointwise", (128, 1, 1), width).to_dict()
            kernel = LoadedKernel(compile_descriptor(desc, plan, cache=cache).artifact)
            pad = max(16 // torch_dt.itemsize, width)
            canary = torch.full((pad,), sentinel, device="cuda", dtype=torch_dt)
            for n in tail_extents:
                x = (torch.arange(n, device="cuda", dtype=torch.int64) - 50).to(
                    torch_dt
                )
                backing = torch.full(
                    (n + 2 * pad,), sentinel, device="cuda", dtype=torch_dt
                )
                y = backing[pad : pad + n]
                kernel([n], x, y)
                torch.cuda.synchronize()
                assert torch.equal(y, x + 1), (dtype_name, width, n)
                assert torch.equal(backing[:pad], canary), (
                    dtype_name,
                    width,
                    n,
                    "leading canary corrupted",
                )
                assert torch.equal(backing[pad + n :], canary), (
                    dtype_name,
                    width,
                    n,
                    "trailing canary corrupted",
                )

    # 2. Mixed-width vectorized kernels (widening, narrowing, and 2-input mixed width).
    cast_specs = [
        ("int8", torch.int8, "int32", torch.int32, (2, 4)),
        ("int32", torch.int32, "int8", torch.int8, (2, 4)),
        ("int16", torch.int16, "uint8", torch.uint8, (2, 4, 8)),
    ]
    for in_name, in_dt, out_name, out_dt, widths in cast_specs:
        desc = _pointwise_cast_descriptor(in_name, out_name)
        sentinel = sentinels[out_dt]
        for width in widths:
            plan = PhysicalCandidate("vector_pointwise", (128, 1, 1), width).to_dict()
            art = compile_descriptor(desc, plan, cache=cache).artifact
            assert art.tensors[0].alignment == min(16, width * in_dt.itemsize)
            assert art.tensors[1].alignment == min(16, width * out_dt.itemsize)
            kernel = LoadedKernel(art)
            pad = max(16 // out_dt.itemsize, width)
            canary = torch.full((pad,), sentinel, device="cuda", dtype=out_dt)
            for n in tail_extents:
                x = (torch.arange(n, device="cuda", dtype=torch.int64) * 19 - 300).to(
                    in_dt
                )
                backing = torch.full(
                    (n + 2 * pad,), sentinel, device="cuda", dtype=out_dt
                )
                y = backing[pad : pad + n]
                kernel([n], x, y)
                torch.cuda.synchronize()
                assert torch.equal(y, x.to(out_dt)), (in_name, out_name, width, n)
                assert torch.equal(backing[:pad], canary), (
                    in_name,
                    out_name,
                    width,
                    n,
                    "leading canary",
                )
                assert torch.equal(backing[pad + n :], canary), (
                    in_name,
                    out_name,
                    width,
                    n,
                    "trailing canary",
                )

    # 3. Two-input mixed-width (uint8 + int16 -> int16).
    desc_mix = _mixed_two_input_descriptor("uint8", "int16", "int16")
    sentinel = sentinels[torch.int16]
    for width in (2, 4, 8):
        plan = PhysicalCandidate("vector_pointwise", (128, 1, 1), width).to_dict()
        art = compile_descriptor(desc_mix, plan, cache=cache).artifact
        assert [t.alignment for t in art.tensors] == [
            min(16, width * 1),
            min(16, width * 2),
            min(16, width * 2),
        ]
        kernel = LoadedKernel(art)
        pad = max(16 // torch.int16.itemsize, width)
        canary = torch.full((pad,), sentinel, device="cuda", dtype=torch.int16)
        for n in tail_extents:
            a = (torch.arange(n, device="cuda", dtype=torch.int64) + 120).to(
                torch.uint8
            )
            b = (torch.arange(n, device="cuda", dtype=torch.int64) * 3 - 500).to(
                torch.int16
            )
            backing = torch.full(
                (n + 2 * pad,), sentinel, device="cuda", dtype=torch.int16
            )
            y = backing[pad : pad + n]
            kernel([n], a, b, y)
            torch.cuda.synchronize()
            want = a.to(torch.int16) + b
            assert torch.equal(y, want), ("uint8+int16", width, n)
            assert torch.equal(backing[:pad], canary)
            assert torch.equal(backing[pad + n :], canary)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_narrow_integer_backing_storage_byte_span_guard(tmp_path):
    """F03: Independently qualify the backing-storage byte-span guard without unsafe launches."""
    cache = ArtifactCache(tmp_path)
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    n = 64

    def _offset_descriptor(dtype_name: str, in_off: int, out_off: int) -> dict:
        desc = _pointwise_add_one_descriptor(dtype_name)
        desc["buffers"][0]["offset"] = rules.constant(in_off)
        desc["buffers"][1]["offset"] = rules.constant(out_off)
        return desc

    for dtype_name, torch_dt in (
        ("int8", torch.int8),
        ("int16", torch.int16),
        ("int32", torch.int32),
        ("uint8", torch.uint8),
    ):
        # A. Input descriptor offset pushes required span past backing storage bytes
        # while shape, stride, and output numel all match the contract.
        in_kernel = LoadedKernel(
            compile_descriptor(
                _offset_descriptor(dtype_name, in_off=4, out_off=0), plan, cache=cache
            ).artifact
        )
        tight_in = torch.zeros(n, device="cuda", dtype=torch_dt)
        tight_out = torch.empty(n, device="cuda", dtype=torch_dt)
        before = native_launches()
        with pytest.raises(
            LaunchContractError, match="direct layout exceeds original storage"
        ) as exc_in:
            in_kernel([n], tight_in, tight_out)
        assert exc_in.value.kind == "layout"
        assert in_kernel.launch_count == 0 and native_launches() == before

        # B. Output descriptor offset pushes required span past backing storage bytes
        # while output shape, numel, and stride all pass earlier guards.
        out_kernel = LoadedKernel(
            compile_descriptor(
                _offset_descriptor(dtype_name, in_off=0, out_off=4), plan, cache=cache
            ).artifact
        )
        before = native_launches()
        with pytest.raises(
            LaunchContractError, match="direct layout exceeds original storage"
        ) as exc_out:
            out_kernel([n], tight_in, tight_out)
        assert exc_out.value.kind == "layout"
        assert out_kernel.launch_count == 0 and native_launches() == before

        # C. Exact 1-element (elem_size-byte) boundary with non-zero storage_offset():
        # backing has n+3 elements, slice starts at offset 2 -> available_bytes = (n+1)*elem_size,
        # while descriptor offset=2 requires (n+2)*elem_size (short by exactly 1 element).
        edge_kernel = LoadedKernel(
            compile_descriptor(
                _offset_descriptor(dtype_name, in_off=2, out_off=0), plan, cache=cache
            ).artifact
        )
        short_backing = torch.zeros(n + 3, device="cuda", dtype=torch_dt)
        short_sub = short_backing[2 : 2 + n]
        before = native_launches()
        with pytest.raises(
            LaunchContractError, match="direct layout exceeds original storage"
        ) as exc_edge:
            edge_kernel([n], short_sub, tight_out)
        assert exc_edge.value.kind == "layout"
        assert edge_kernel.launch_count == 0 and native_launches() == before

        # Adding 1 element makes available_bytes == s_bytes == (n+2)*elem_size,
        # which passes _validate cleanly (checked without launching an offset kernel).
        exact_backing = torch.zeros(n + 4, device="cuda", dtype=torch_dt)
        exact_sub = exact_backing[2 : 2 + n]
        edge_kernel._validate([n], (exact_sub, tight_out))


def test_tuning_compare_exact_non_floating_regressions():
    """F04: CPU regression tests for exact chunked non-floating comparison in tuning.compare."""
    semantic = {"schema": 4, "ops": []}

    # 1. One-unit integer discrepancies at dtype limits across every integer dtype.
    for dt in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        info = torch.iinfo(dt)
        base = torch.tensor([info.min, 0, info.max], dtype=dt)
        tuning.compare(base, base.clone(), semantic)

        off_min = base.clone()
        off_min[0] = info.min + 1
        with pytest.raises(AssertionError):
            tuning.compare(off_min, base, semantic)

        off_max = base.clone()
        off_max[-1] = info.max - 1
        with pytest.raises(AssertionError):
            tuning.compare(off_max, base, semantic)

    # 2. int64 values beyond float64 exactness (2^53 + 1 vs 2^53).
    hi = torch.tensor([(1 << 53), -(1 << 53)], dtype=torch.int64)
    hi_plus = torch.tensor([(1 << 53) + 1, -(1 << 53)], dtype=torch.int64)
    hi_minus = torch.tensor([(1 << 53), -(1 << 53) - 1], dtype=torch.int64)
    tuning.compare(hi, hi.clone(), semantic)
    with pytest.raises(AssertionError):
        tuning.compare(hi_plus, hi, semantic)
    with pytest.raises(AssertionError):
        tuning.compare(hi_minus, hi, semantic)

    # 3. Bool mismatches.
    b_expected = torch.tensor([True, False, True, False], dtype=torch.bool)
    tuning.compare(b_expected, b_expected.clone(), semantic)
    b_actual = b_expected.clone()
    b_actual[2] = False
    with pytest.raises(AssertionError):
        tuning.compare(b_actual, b_expected, semantic)

    # 4. Non-contiguous tensors and empty tensors.
    mat = torch.arange(24, dtype=torch.int16).view(4, 6).t()
    assert not mat.is_contiguous()
    tuning.compare(mat, mat.clone(), semantic)
    mat_diff = mat.clone()
    mat_diff[-1, -1] += 1
    with pytest.raises(AssertionError):
        tuning.compare(mat_diff, mat, semantic)

    empty_a = torch.empty((3, 0, 4), dtype=torch.int8)
    empty_b = torch.empty((3, 0, 4), dtype=torch.int8)
    tuning.compare(empty_a, empty_b, semantic)
    with pytest.raises(AssertionError):
        tuning.compare(empty_a, torch.empty((3, 0, 5), dtype=torch.int8), semantic)
    with pytest.raises(AssertionError):
        tuning.compare(empty_a, torch.empty((3, 0, 4), dtype=torch.uint8), semantic)

    # 5. Mismatches in later chunks (> _COMPARE_CHUNK_ELEMS) for contiguous and non-contiguous views.
    chunk_n = tuning._COMPARE_CHUNK_ELEMS + 19
    big_a = torch.zeros(chunk_n, dtype=torch.int8)
    big_b = torch.zeros(chunk_n, dtype=torch.int8)
    tuning.compare(big_a, big_b, semantic)
    big_b[-1] = 1
    with pytest.raises(AssertionError):
        tuning.compare(big_a, big_b, semantic)

    nc_a = torch.zeros((4097, 1025), dtype=torch.int8).t()
    nc_b = torch.zeros((4097, 1025), dtype=torch.int8).t()
    assert not nc_a.is_contiguous() and nc_a.numel() > tuning._COMPARE_CHUNK_ELEMS
    tuning.compare(nc_a, nc_b, semantic)
    nc_b[-1, -1] = -1
    with pytest.raises(AssertionError):
        tuning.compare(nc_a, nc_b, semantic)

    # 6. Dtype mismatch with identical numeric values is rejected.
    with pytest.raises(AssertionError):
        tuning.compare(
            torch.tensor([1, 2, 3], dtype=torch.int8),
            torch.tensor([1, 2, 3], dtype=torch.uint8),
            semantic,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_public_int32_indexing_ops_and_uint8_mask_semantics(tmp_path):
    """Group 3.2(a): Public int32 indexing ops, integer-output gathers, uint8 masks, and atomic refusal."""
    code = (
        LAUNCH_HELPER
        + """
import torch.nn.functional as F
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import kernels
from cubecl_torch.runtime import trace

out = {}
idx_wrap = torch.tensor([-16, -15, -1, 0, 1, 7, 15, -3], device="cuda", dtype=torch.int32)
idx_pos = torch.tensor([0, 1, 7, 15, 3, 12, 5, 0], device="cuda", dtype=torch.int32)
idx_2d = torch.tensor([[0, 2, 1, 3], [3, 1, 2, 0]], device="cuda", dtype=torch.int32)

# 1. Public int32 indexing across float AND narrow-integer value tables (including exact boundaries).
for label, dt in (
    ("f32", torch.float32),
    ("f16", torch.float16),
    ("bf16", torch.bfloat16),
    ("i8", torch.int8),
    ("i16", torch.int16),
    ("i32", torch.int32),
    ("u8", torch.uint8),
):
    if dt.is_floating_point:
        table1d = torch.linspace(-3.0, 4.0, 16, device="cuda", dtype=dt)
        table2d = torch.linspace(-5.0, 5.0, 16 * 8, device="cuda", dtype=dt).view(16, 8)
        g_src = torch.linspace(-2.0, 2.0, 4 * 4, device="cuda", dtype=dt).view(4, 4)
    else:
        base = torch.arange(16, device="cuda", dtype=torch.int64) - (8 if dt != torch.uint8 else -120)
        table1d = base.to(dt)
        table2d = (torch.arange(16 * 8, device="cuda", dtype=torch.int64) - (64 if dt != torch.uint8 else -120)).to(dt).view(16, 8)
        g_src = (torch.arange(16, device="cuda", dtype=torch.int64) - (8 if dt != torch.uint8 else -120)).to(dt).view(4, 4)

    # x[idx]: preserves negative-index wrapping across exact boundaries [-N, -1, 0, N-1].
    out[f"adv_{label}"] = check_exact(lambda x, i: x[i], table1d, idx_wrap)
    # index_select: valid boundary indices [0, N-1] match eager bit for bit.
    out[f"index_select_{label}"] = check_exact(lambda x, i: torch.index_select(x, 0, i), table2d, idx_pos)
    # gather: non-wrapping bounds check over exact boundaries [0, N-1].
    out[f"gather_{label}"] = check_exact(lambda x, i: torch.gather(x, 0, i), g_src, idx_2d)
    # F.embedding: exact boundaries [0, N-1].
    if dt in (torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int8, torch.uint8):
        out[f"embedding_{label}"] = check_exact(lambda i, w: F.embedding(i, w), idx_pos, table2d)

# 1b. Upstream eager-versus-compiled semantic discrepancy for index_select with negative int32 indices:
# PyTorch eager CUDA asserts 0 <= idx < size, while torch._decomp lowers aten.index_select to x[idx],
# so compiled CubeCL matches Inductor+Triton's negative wrapping (-1 -> N-1, -N -> 0).
f32_2d = torch.arange(16 * 8, device="cuda", dtype=torch.float32).view(16, 8)
neg_idx = torch.tensor([-16, -1, 0, 15], device="cuda", dtype=torch.int32)
torch._dynamo.reset()
compiled_isel = torch.compile(lambda x, i: torch.index_select(x, 0, i), backend=ci.compile_backend)
got_isel_neg = compiled_isel(f32_2d, neg_idx)
torch.cuda.synchronize()
assert torch.equal(got_isel_neg, f32_2d[neg_idx]), (got_isel_neg, f32_2d[neg_idx])
out["index_select_neg_wrapped"] = True

# 2. Trace SSA dependencies of each require_in_range indirect op (not merely any where op in the kernel).
def capture_indirect_ssa(fn, *args):
    torch._dynamo.reset()
    with trace.scoped():
        start = len(trace.EVENTS)
        torch.compile(fn, backend=ci.compile_backend)(*args)
        torch.cuda.synchronize()
        events = [e for e in list(trace.EVENTS)[start:] if e.get("event") == "kernel"]
    indirect_found = False
    indirect_fed_by_where = False
    for e in events:
        ops = e["descriptor"]["ops"]
        by_id = {op["id"]: op for op in ops if "id" in op}
        for op in ops:
            if op["op"] == "indirect" and op.get("bounds") == "require_in_range":
                indirect_found = True
                stack = list(op.get("args", ()))
                seen = set()
                while stack:
                    cur = stack.pop()
                    if cur in seen or cur not in by_id:
                        continue
                    seen.add(cur)
                    node = by_id[cur]
                    if node["op"] == "where":
                        indirect_fed_by_where = True
                        break
                    stack.extend(node.get("args", ()))
    return {
        "has_indirect": indirect_found,
        "indirect_fed_by_where": indirect_fed_by_where,
    }

f32_1d = torch.arange(16, device="cuda", dtype=torch.float32)
f32_4x4 = torch.arange(16, device="cuda", dtype=torch.float32).view(4, 4)
out["ir_adv"] = capture_indirect_ssa(lambda x, i: x[i], f32_1d, idx_wrap)
out["ir_index_select"] = capture_indirect_ssa(lambda x, i: torch.index_select(x, 0, i), f32_2d, idx_pos)
out["ir_embedding"] = capture_indirect_ssa(lambda i, w: F.embedding(i, w), idx_pos, f32_2d)
out["ir_gather"] = capture_indirect_ssa(lambda x, i: torch.gather(x, 0, i), f32_4x4, idx_2d)

# 3. Public uint8 advanced indexing retains PyTorch boolean-mask semantics (never treated as int indices).
# Numerical assertion stays strictly OUTSIDE the exception handler; only recognized
# unsupported-op / Dynamo fake-tensor rejections are accepted.
u8_mask = torch.tensor([1, 0, 1, 0, 0, 1, 0, 1], device="cuda", dtype=torch.uint8)
vals = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], device="cuda")
want_masked = vals[u8_mask]
assert want_masked.tolist() == [10.0, 30.0, 60.0, 80.0], want_masked.tolist()
torch._dynamo.reset()
got_masked = None
try:
    got_masked = torch.compile(lambda x, m: x[m], backend=ci.compile_backend)(vals, u8_mask)
    torch.cuda.synchronize()
except (torch._dynamo.exc.TorchRuntimeError, UnsupportedCubeCL) as e:
    msg = str(e)
    assert (
        "tensors used as indices" in msg
        or "unsupported" in msg.lower()
    ), f"unexpected uint8 mask rejection: {msg}"
    out["uint8_mask"] = f"rejected:{type(e).__name__}"
if got_masked is not None:
    assert torch.equal(got_masked, want_masked), (got_masked, want_masked)
    out["uint8_mask"] = "matched_mask_semantics"

# 4. atomic_add (scatter_add) admits int32 (4x9.12) while sub-32-bit integer tables stay refused.
for label, dt in (("i32", torch.int32), ("i8", torch.int8), ("u8", torch.uint8)):
    src = torch.ones(16, device="cuda", dtype=dt)
    idx = torch.arange(16, device="cuda", dtype=torch.int64)
    torch._dynamo.reset()
    before = kernels.COMPILER_INVOCATIONS
    try:
        got = torch.compile(
            lambda s, i: torch.zeros_like(s).scatter_add(0, i, s),
            backend=ci.compile_backend,
        )(src, idx)
        want = torch.zeros_like(src).scatter_add(0, idx, src)
        out[f"atomic_{label}"] = [
            "accepted",
            bool(torch.equal(got, want)) and kernels.COMPILER_INVOCATIONS > before,
        ]
    except Exception as e:
        out[f"atomic_{label}"] = [str(e), kernels.COMPILER_INVOCATIONS == before]

print(json.dumps(out))
"""
    )
    result = run_python(code, tmp_path)
    for key, val in result.items():
        if (
            key.startswith(("adv_", "index_select_", "gather_", "embedding_"))
            and key != "index_select_neg_wrapped"
        ):
            assert val > 0, (key, val)
    assert result["index_select_neg_wrapped"] is True
    # SSA dependency check: x[idx] and decomposed index_select feed a where()
    # into require_in_range; F.embedding and torch.gather do not.
    for wrapping in ("ir_adv", "ir_index_select"):
        assert result[wrapping]["has_indirect"] is True, (wrapping, result[wrapping])
        assert result[wrapping]["indirect_fed_by_where"] is True, (
            wrapping,
            result[wrapping],
        )
    for non_wrapping in ("ir_embedding", "ir_gather"):
        assert result[non_wrapping]["has_indirect"] is True, (
            non_wrapping,
            result[non_wrapping],
        )
        assert result[non_wrapping]["indirect_fed_by_where"] is False, (
            non_wrapping,
            result[non_wrapping],
        )
    assert result["uint8_mask"] in (
        "matched_mask_semantics",
        "rejected:TorchRuntimeError",
        "rejected:UnsupportedCubeCL",
    ), result["uint8_mask"]
    assert result["atomic_i32"] == ["accepted", True], result["atomic_i32"]
    for label in ("i8", "u8"):
        msg, no_compile = result[f"atomic_{label}"]
        assert no_compile and "atomic" in msg.lower(), (label, msg)


def _narrow_indirect_gather_descriptor(
    idx_dtype: str, val_dtype: str = "int32"
) -> dict:
    """Schema-4 descriptor widening a narrow integer index buffer to int64 before ``indirect``."""
    n_idx = rules.scalar(0)
    n_tbl = rules.scalar(1)
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n_idx,
        "scalars": [
            {"id": 0, "dtype": "int64", "positive": True},
            {"id": 1, "dtype": "int64", "positive": True},
        ],
        "buffers": [
            {
                "access": "read",
                "dtype": val_dtype,
                "offset": rules.constant(0),
                "size": [n_tbl],
                "stride": [rules.constant(1)],
            },
            {
                "access": "read",
                "dtype": idx_dtype,
                "offset": rules.constant(0),
                "size": [n_idx],
                "stride": [rules.constant(1)],
            },
            {
                "access": "write",
                "dtype": val_dtype,
                "offset": rules.constant(0),
                "size": [n_idx],
                "stride": [rules.constant(1)],
            },
        ],
        "ops": [
            {
                "id": "raw_idx",
                "op": "load",
                "args": [],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": idx_dtype,
                "semantic_dtype": idx_dtype,
            },
            {
                "id": "wide_idx",
                "op": "cast",
                "args": ["raw_idx"],
                "dtype": "int64",
                "semantic_dtype": "int64",
            },
            {
                "id": "checked_idx",
                "op": "indirect",
                "args": ["wide_idx"],
                "dtype": "int64",
                "semantic_dtype": "int64",
                "size": n_tbl,
                "bounds": "require_in_range",
            },
            {
                "id": "val",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": {"op": "value", "id": "checked_idx"},
                "dtype": val_dtype,
                "semantic_dtype": val_dtype,
            },
            {
                "op": "store",
                "args": ["val"],
                "buffer": 2,
                "index": {"op": "linear"},
                "dtype": val_dtype,
                "semantic_dtype": val_dtype,
            },
        ],
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_internal_narrow_integer_indirect_widening(tmp_path):
    """Group 3.2(b): Internal narrow-int indirect_indexing widening (sign/zero-extension + bounds)."""
    # 1. Codegen-level check on CubeCLKernel.indirect_indexing:
    # widens int8/int16/int32/uint8 to int64 before emitting "indirect", rejects bool/float32.
    code = """
import sympy
from torch.utils._sympy.value_ranges import ValueRanges
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor.codegen import CubeCLKernel, CubeCLValue

class _StubKernel:
    indirect_indexing = CubeCLKernel.indirect_indexing
    convert = CubeCLKernel.convert

    def __init__(self):
        self.ops = []
        self.indirect_values = {}

    def emit(self, op, *args, dtype, semantic=None, **extra):
        ssa = f"v{len(self.ops)}"
        self.ops.append({"id": ssa, "op": op, "args": [a.ssa for a in args], "dtype": str(dtype), **extra})
        return CubeCLValue(ssa, ValueRanges.unknown(), dtype=dtype)

    def check_index(self, expr):
        return {"op": "constant", "value": int(expr)}

out = {}
for name, dt in (("i8", torch.int8), ("i16", torch.int16), ("i32", torch.int32), ("u8", torch.uint8), ("i64", torch.int64)):
    k = _StubKernel()
    sym = k.indirect_indexing(CubeCLValue("raw", ValueRanges.unknown(), dtype=dt), sympy.Integer(256))
    out[name] = {"ops": k.ops, "sym": str(sym), "mapped": k.indirect_values[sym]}

for name, dt in (("bool", torch.bool), ("f32", torch.float32)):
    k = _StubKernel()
    try:
        k.indirect_indexing(CubeCLValue("raw", ValueRanges.unknown(), dtype=dt), sympy.Integer(256))
        out[f"reject_{name}"] = "accepted"
    except UnsupportedCubeCL as e:
        out[f"reject_{name}"] = str(e)

print(json.dumps(out))
"""
    cg = run_python(code, tmp_path)
    for name in ("i8", "i16", "i32", "u8"):
        ops = cg[name]["ops"]
        assert [op["op"] for op in ops] == ["cast", "indirect"], (name, ops)
        assert ops[0]["dtype"] == "torch.int64" and ops[0]["args"] == ["raw"]
        assert (
            ops[1]["args"] == [ops[0]["id"]] and ops[1]["bounds"] == "require_in_range"
        )
    assert [op["op"] for op in cg["i64"]["ops"]] == ["indirect"]
    assert "unsupported indirect" in cg["reject_bool"]
    assert "unsupported indirect" in cg["reject_f32"]

    # 2. Compiled descriptor execution proving sign/zero extension (including uint8 >= 128)
    # and device trap emission (RequireOp -> PTX trap;).
    cache = ArtifactCache(tmp_path)
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    table = (torch.arange(256, device="cuda", dtype=torch.int32) * 1000) - 50000

    for idx_name, idx_tensor in (
        ("int8", torch.tensor([0, 1, 63, 127], device="cuda", dtype=torch.int8)),
        (
            "int16",
            torch.tensor([0, 1, 127, 128, 255], device="cuda", dtype=torch.int16),
        ),
        (
            "int32",
            torch.tensor([0, 1, 127, 128, 255], device="cuda", dtype=torch.int32),
        ),
        # uint8 >= 128 must zero-extend to 128..255 (never sign-extend to negative OOB!).
        (
            "uint8",
            torch.tensor(
                [0, 1, 127, 128, 192, 254, 255], device="cuda", dtype=torch.uint8
            ),
        ),
    ):
        compiled = compile_descriptor(
            _narrow_indirect_gather_descriptor(idx_name, "int32"), plan, cache=cache
        )
        assert b"trap;" in compiled.artifact.ptx, (
            f"missing bounds trap in PTX for {idx_name}"
        )
        kernel = LoadedKernel(compiled.artifact)
        got = torch.empty(idx_tensor.numel(), device="cuda", dtype=torch.int32)
        kernel([idx_tensor.numel(), table.numel()], table, idx_tensor, got)
        torch.cuda.synchronize()
        want = table[idx_tensor.to(torch.int64)]
        assert torch.equal(got, want), (idx_name, got, want)


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("CUBECL_TORCH_GPU_TRAPS") != "1",
    reason="faults the GPU on purpose (set CUBECL_TORCH_GPU_TRAPS=1)",
)
@pytest.mark.parametrize(
    ("idx_name", "idx_dtype", "bad_value"),
    [
        ("int8", torch.int8, -1),
        ("int32", torch.int32, -1),
        ("uint8", torch.uint8, 200),
    ],
)
def test_narrow_int_indirect_oob_device_trap(tmp_path, idx_name, idx_dtype, bad_value):
    """Negative signed narrow-int or upper-OOB uint8 index traps on device via RequireOp."""
    code = f"""
from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LoadedKernel
from cubecl_torch.testing.test_narrow_integer_storage import _narrow_indirect_gather_descriptor

desc = _narrow_indirect_gather_descriptor({idx_name!r}, "int32")
plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
art = compile_descriptor(desc, plan, cache=ArtifactCache({str(tmp_path)!r})).artifact
kernel = LoadedKernel(art)
table = torch.arange(128, device="cuda", dtype=torch.int32)
idx = torch.tensor([{bad_value}], device="cuda", dtype=torch.{idx_name})
out = torch.empty(1, device="cuda", dtype=torch.int32)
kernel([1, 128], table, idx, out)
launched = kernel.launch_count
try:
    torch.cuda.synchronize()
    outcome, msg = "accepted", ""
except RuntimeError as e:
    outcome, msg = "trapped", str(e)
print(json.dumps({{"outcome": outcome, "launched": launched, "msg": msg}}))
"""
    res = run_python(code, tmp_path)
    assert res["outcome"] == "trapped" and res["launched"] == 1, res
    low = res["msg"].lower()
    assert any(
        k in low
        for k in (
            "unspecified launch failure",
            "cuda_error_launch_failed",
            "illegal instruction",
            "trap",
            "device-side assert",
        )
    ), res


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("CUBECL_TORCH_GPU_TRAPS") != "1",
    reason="faults the GPU on purpose (set CUBECL_TORCH_GPU_TRAPS=1)",
)
@pytest.mark.parametrize(
    ("op_kind", "bad_value"),
    [
        ("adv", -17),
        ("adv", 16),
        ("embedding", -1),
        ("embedding", 16),
        ("gather", -1),
        ("gather", 4),
    ],
)
def test_public_int32_indexing_oob_device_trap(tmp_path, op_kind, bad_value):
    """F05: Public int32 indexing OOB cases execute and trap on device in isolated subprocesses."""
    code = f"""
import torch.nn.functional as F
from cubecl_torch.testing.fixtures import native_launches

if {op_kind!r} == "adv":
    table = torch.arange(16, device="cuda", dtype=torch.float32)
    valid_idx = torch.tensor([0, 15], device="cuda", dtype=torch.int32)
    bad_idx = torch.tensor([{bad_value}, 0], device="cuda", dtype=torch.int32)
    fn = lambda t, i: t[i]
elif {op_kind!r} == "embedding":
    table = torch.arange(16 * 4, device="cuda", dtype=torch.float32).view(16, 4)
    valid_idx = torch.tensor([0, 15], device="cuda", dtype=torch.int32)
    bad_idx = torch.tensor([{bad_value}, 0], device="cuda", dtype=torch.int32)
    fn = lambda t, i: F.embedding(i, t)
else:
    table = torch.arange(16, device="cuda", dtype=torch.float32).view(4, 4)
    valid_idx = torch.tensor([[0, 1, 2, 3]], device="cuda", dtype=torch.int32)
    bad_idx = torch.tensor([[{bad_value}, 0, 1, 2]], device="cuda", dtype=torch.int32)
    fn = lambda t, i: torch.gather(t, 0, i)

compiled = torch.compile(fn, backend=ci.compile_backend)
# Warm compile & verify valid boundary execution succeeds first.
_ = compiled(table, valid_idx)
torch.cuda.synchronize()
before = native_launches()
_ = compiled(table, bad_idx)
launched = native_launches() - before
try:
    torch.cuda.synchronize()
    outcome, msg = "accepted", ""
except RuntimeError as e:
    outcome, msg = "trapped", str(e)
print(json.dumps({{"outcome": outcome, "launched": launched, "msg": msg}}))
"""
    res = run_python(code, tmp_path)
    assert res["outcome"] == "trapped" and res["launched"] > 0, res
    low = res["msg"].lower()
    assert any(
        k in low
        for k in (
            "unspecified launch failure",
            "cuda_error_launch_failed",
            "illegal instruction",
            "trap",
            "device-side assert",
        )
    ), res


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_direct_integer_inputs_in_reductions_and_cubek_bridge(tmp_path):
    """Group 3.3(a) + F07: Direct non-indirect integer inputs in float-accumulated CubeK reductions.

    Covers ordinary magnitudes, destination-specific dtype limits, and FP32
    representability boundaries around 2^24 (qualifying explicit int->float32
    conversion independently of summation rounding via exact single-entry rows).
    """
    code = """
from cubecl_torch.runtime import bridge

out = {}
rows, cols = 32, 256
scale = torch.linspace(0.25, 1.75, cols, device="cuda", dtype=torch.float32)

for label, dt in (
    ("int8", torch.int8),
    ("int16", torch.int16),
    ("int32", torch.int32),
    ("uint8", torch.uint8),
    ("int64", torch.int64),
):
    base = torch.arange(rows * cols, device="cuda", dtype=torch.int64) % 200
    if dt != torch.uint8:
        base = base - 100
    x = base.to(dt).view(rows, cols)

    for case_name, fn, args in (
        (f"sum_{label}", lambda t: t.float().sum(-1), (x,)),
        (f"scaled_sum_{label}", lambda t, s: (t.float() * s).sum(-1), (x, scale)),
        (
            f"composed_center_{label}",
            lambda t: t.float() - t.float().mean(-1, keepdim=True),
            (x,),
        ),
    ):
        torch._dynamo.reset()
        f = torch.compile(fn, backend=ci.compile_backend)
        want = fn(*args)
        got = f(*args)
        torch.cuda.synchronize()
        before = bridge.launch_count()
        got2 = f(*args)
        torch.cuda.synchronize()
        launches = bridge.launch_count() - before
        assert got.dtype == torch.float32 and want.dtype == torch.float32
        assert torch.allclose(got, want, rtol=1e-5, atol=1e-4), (
            case_name,
            (got - want).abs().max().item(),
        )
        assert torch.allclose(got2, want, rtol=1e-5, atol=1e-4), case_name
        out[case_name] = launches

# F07: Destination-specific dtype limits and FP32 representability boundaries (2^24).
# Each row places a single non-zero boundary value among zeros so the sum is exact
# in float32 (zero reassociation noise), qualifying explicit int->float32 conversion
# bit-for-bit independently of reduction rounding.
limit_cases = {
    "int8": (torch.int8, [-128, -127, -1, 0, 1, 126, 127]),
    "uint8": (torch.uint8, [0, 1, 127, 128, 254, 255]),
    "int16": (torch.int16, [-32768, -32767, -256, -1, 0, 1, 256, 32766, 32767]),
    "int32": (
        torch.int32,
        [
            -(1 << 31),
            -(1 << 31) + 1,
            -(1 << 24) - 3,
            -(1 << 24) - 2,
            -(1 << 24) - 1,
            -(1 << 24),
            (1 << 24) - 1,
            (1 << 24),
            (1 << 24) + 1,
            (1 << 24) + 2,
            (1 << 24) + 3,
            (1 << 31) - 2,
            (1 << 31) - 1,
        ],
    ),
    "int64": (
        torch.int64,
        [
            -(1 << 63),
            -(1 << 53) - 1,
            -(1 << 53),
            -(1 << 31),
            -(1 << 24) - 1,
            -(1 << 24),
            (1 << 24),
            (1 << 24) + 1,
            (1 << 24) + 3,
            (1 << 31),
            (1 << 53),
            (1 << 53) + 1,
            (1 << 63) - 1,
        ],
    ),
}
for label, (dt, vals) in limit_cases.items():
    r = len(vals)
    exact_rows = torch.zeros((r, 128), device="cuda", dtype=dt)
    for row_idx, v in enumerate(vals):
        exact_rows[row_idx, (row_idx * 11 + 3) % 128] = v
    torch._dynamo.reset()
    f = torch.compile(lambda t: t.float().sum(-1), backend=ci.compile_backend)
    want = exact_rows.float().sum(-1)
    # Also verify exact_rows.float().sum(-1) equals direct float32 conversion of vals.
    want_conv = torch.tensor(vals, device="cuda", dtype=dt).float()
    assert torch.equal(want, want_conv), (label, want, want_conv)
    got = f(exact_rows)
    torch.cuda.synchronize()
    before = bridge.launch_count()
    got2 = f(exact_rows)
    torch.cuda.synchronize()
    assert torch.equal(got, want), (label, got, want)
    assert torch.equal(got2, want), (label, got2, want)
    out[f"exact_conv_limits_{label}"] = bridge.launch_count() - before

    # Multi-element large-magnitude rows at dtype limits (within float32 reduction band).
    full_rows = torch.tensor(vals, device="cuda", dtype=dt).repeat(4, (128 + r - 1) // r)[:, :128].contiguous()
    torch._dynamo.reset()
    f_full = torch.compile(lambda t: t.float().sum(-1), backend=ci.compile_backend)
    want_full = full_rows.float().sum(-1)
    got_full = f_full(full_rows)
    torch.cuda.synchronize()
    before = bridge.launch_count()
    got_full2 = f_full(full_rows)
    torch.cuda.synchronize()
    assert torch.allclose(got_full, want_full, rtol=1e-5, atol=1e-4), (label, got_full, want_full)
    assert torch.allclose(got_full2, want_full, rtol=1e-5, atol=1e-4), label
    out[f"full_limits_{label}"] = bridge.launch_count() - before

print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    assert all(v > 0 for v in result.values()), result


def _composed_mixed_int_output_fixture(
    rows: int,
    cols: int,
    int_dtype: str,
    *,
    elem_out_stride: tuple[int, int] | None = None,
    outer_out_stride: int = 1,
    duplicate_elem_out: bool = False,
):
    """Schema-3 composed reduction writing float32 centered rows plus non-reduced
    per-element and outer-scope integer outputs."""

    def c(v):
        return {"op": "constant", "value": v}

    r_stride, c_stride = elem_out_stride or (cols, 1)
    row_idx = {
        "op": "add",
        "args": [
            {"op": "reduction"},
            {"op": "mul", "args": [c(cols), {"op": "linear"}]},
        ],
    }
    elem_out_idx = {
        "op": "add",
        "args": [
            {"op": "mul", "args": [c(c_stride), {"op": "reduction"}]},
            {"op": "mul", "args": [c(r_stride), {"op": "linear"}]},
        ],
    }
    outer_out_idx = (
        {"op": "linear"}
        if outer_out_stride == 1
        else {"op": "mul", "args": [c(outer_out_stride), {"op": "linear"}]}
    )
    buffers = [
        {
            "access": "read",
            "dtype": "float32",
            "offset": c(0),
            "size": [c(rows), c(cols)],
            "stride": [c(cols), c(1)],
        },
        {
            "access": "read",
            "dtype": int_dtype,
            "offset": c(0),
            "size": [c(rows), c(cols)],
            "stride": [c(cols), c(1)],
        },
        {
            "access": "read",
            "dtype": int_dtype,
            "offset": c(0),
            "size": [c(rows)],
            "stride": [c(1)],
        },
        {
            "access": "write",
            "dtype": "float32",
            "offset": c(0),
            "size": [c(rows), c(cols)],
            "stride": [c(cols), c(1)],
        },
        {
            "access": "write",
            "dtype": int_dtype,
            "offset": c(0),
            "size": [c(rows), c(cols)],
            "stride": [c(r_stride), c(c_stride)],
        },
        {
            "access": "write",
            "dtype": int_dtype,
            "offset": c(0),
            "size": [c(rows)],
            "stride": [c(outer_out_stride)],
        },
    ]
    ops = [
        {
            "id": "x",
            "op": "load",
            "args": [],
            "buffer": 0,
            "dtype": "float32",
            "semantic_dtype": "float32",
            "index": row_idx,
        },
        {
            "id": "tag",
            "op": "load",
            "args": [],
            "buffer": 1,
            "dtype": int_dtype,
            "semantic_dtype": int_dtype,
            "index": row_idx,
        },
        {
            "id": "rtag",
            "op": "load",
            "args": [],
            "buffer": 2,
            "dtype": int_dtype,
            "semantic_dtype": int_dtype,
            "index": {"op": "linear"},
        },
        {
            "id": "s",
            "op": "reduction",
            "args": ["x"],
            "dtype": "float32",
            "semantic_dtype": "float32",
            "source_dtype": "float32",
            "accumulator_dtype": "float32",
            "reduction_type": "sum",
        },
        {
            "id": "inv_n",
            "op": "constant",
            "args": [],
            "value": 1.0 / cols,
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "mean",
            "op": "mul",
            "args": ["s", "inv_n"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "centered",
            "op": "sub",
            "args": ["x", "mean"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "one",
            "op": "constant",
            "args": [],
            "value": 1,
            "dtype": int_dtype,
            "semantic_dtype": int_dtype,
        },
        {
            "id": "tag1",
            "op": "add",
            "args": ["tag", "one"],
            "dtype": int_dtype,
            "semantic_dtype": int_dtype,
        },
        {
            "id": "rtag1",
            "op": "add",
            "args": ["rtag", "one"],
            "dtype": int_dtype,
            "semantic_dtype": int_dtype,
        },
        {
            "op": "store",
            "args": ["centered"],
            "buffer": 3,
            "dtype": "float32",
            "semantic_dtype": "float32",
            "index": row_idx,
            "iteration_scope": "reduction",
        },
        {
            "op": "store",
            "args": ["tag1"],
            "buffer": 4,
            "dtype": int_dtype,
            "semantic_dtype": int_dtype,
            "index": elem_out_idx,
            "iteration_scope": "reduction",
        },
        {
            "op": "store",
            "args": ["rtag1"],
            "buffer": 5,
            "dtype": int_dtype,
            "semantic_dtype": int_dtype,
            "index": outer_out_idx,
            "iteration_scope": "outer",
        },
    ]
    if duplicate_elem_out:
        buffers.append(
            {
                "access": "write",
                "dtype": int_dtype,
                "offset": c(0),
                "size": [c(rows), c(cols)],
                "stride": [c(r_stride), c(c_stride)],
            }
        )
        ops.append(
            {
                "op": "store",
                "args": ["tag1"],
                "buffer": 6,
                "dtype": int_dtype,
                "semantic_dtype": int_dtype,
                "index": elem_out_idx,
                "iteration_scope": "reduction",
            }
        )
    desc = {
        "schema": 3,
        "index_dtype": "int64",
        "outer": c(rows),
        "reduction_extent": c(cols),
        "numel": c(rows),
        "scalars": [],
        "buffers": buffers,
        "ops": ops,
    }
    layout = {
        "outer": {"dims": [rows], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]},
    }
    return desc, layout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_composed_reduction_non_reduced_integer_outputs_exact_strided_and_aliases(
    tmp_path,
):
    """Group 3.3(b): Non-reduced per-element & outer-scope integer outputs in composed reductions.

    Verifies exact bit equality (never float tolerances), mixed-width alignment
    including shifted sub-slices, strided integer output storage, disjoint
    shared-storage output slices, and g8b alias refusals.
    """
    from cubecl_torch.compiler.plan import CUBEK_RULE
    from cubecl_torch.runtime import bridge

    rows, cols = 16, 128
    g = torch.Generator(device="cuda").manual_seed(19)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32, generator=g)
    want_centered = x - x.mean(-1, keepdim=True)

    for int_name, dt in (
        ("int8", torch.int8),
        ("int16", torch.int16),
        ("int32", torch.int32),
        ("uint8", torch.uint8),
        ("int64", torch.int64),
    ):
        # Seed with boundary-spanning values (negative, wrap edges, >=128 for uint8).
        raw_elem = torch.arange(rows * cols, device="cuda", dtype=torch.int64) - 120
        raw_outer = torch.arange(rows, device="cuda", dtype=torch.int64) + (
            245 if dt == torch.uint8 else -128
        )
        tag = raw_elem.to(dt).view(rows, cols)
        rtag = raw_outer.to(dt)
        want_tag1 = tag + 1
        want_rtag1 = rtag + 1

        # 1. Contiguous mixed-width composed reduction (per-element + outer integer outputs).
        desc, layout = _composed_mixed_int_output_fixture(rows, cols, int_name)
        out_f32 = torch.empty_like(x)
        out_elem = torch.empty_like(tag)
        out_outer = torch.empty_like(rtag)
        bridge.composed_reduce_launch(
            desc, layout, (x, tag, rtag, out_f32, out_elem, out_outer), CUBEK_RULE
        )
        torch.cuda.synchronize()
        assert torch.allclose(out_f32, want_centered, rtol=1e-5, atol=1e-4), int_name
        assert torch.equal(out_elem, want_tag1), (int_name, "contiguous elem")
        assert torch.equal(out_outer, want_rtag1), (int_name, "contiguous outer")

        # 2. Mixed-width misaligned (shifted) input & output pointers.
        tag_pad = torch.zeros(rows * cols + 3, device="cuda", dtype=dt)
        tag_shifted = tag_pad[1 : 1 + rows * cols].view(rows, cols)
        tag_shifted.copy_(tag)
        out_elem_pad = torch.empty(rows * cols + 3, device="cuda", dtype=dt)
        out_elem_shifted = out_elem_pad[1 : 1 + rows * cols].view(rows, cols)
        out_f32.zero_()
        out_outer.zero_()
        bridge.composed_reduce_launch(
            desc,
            layout,
            (x, tag_shifted, rtag, out_f32, out_elem_shifted, out_outer),
            CUBEK_RULE,
        )
        torch.cuda.synchronize()
        assert torch.allclose(out_f32, want_centered, rtol=1e-5, atol=1e-4), int_name
        assert torch.equal(out_elem_shifted, want_tag1), (int_name, "shifted elem")
        assert torch.equal(out_outer, want_rtag1), (int_name, "shifted outer")

        # 3. Strided non-contiguous integer outputs (padded row stride & strided outer view).
        pad_cols = cols + 17
        desc_strided, layout_strided = _composed_mixed_int_output_fixture(
            rows,
            cols,
            int_name,
            elem_out_stride=(pad_cols, 1),
            outer_out_stride=3,
        )
        elem_backing = torch.full((rows, pad_cols), 7, device="cuda", dtype=dt)
        elem_view = elem_backing[:, :cols]
        outer_backing = torch.full((rows * 3,), 5, device="cuda", dtype=dt)
        outer_view = outer_backing[::3]
        out_f32.zero_()
        bridge.composed_reduce_launch(
            desc_strided,
            layout_strided,
            (x, tag, rtag, out_f32, elem_view, outer_view),
            CUBEK_RULE,
        )
        torch.cuda.synchronize()
        assert torch.allclose(out_f32, want_centered, rtol=1e-5, atol=1e-4), int_name
        assert torch.equal(elem_view, want_tag1), (int_name, "strided elem")
        assert torch.equal(outer_view, want_rtag1), (int_name, "strided outer")
        # Padding columns & skipped outer slots stay untouched (store confinement).
        assert (elem_backing[:, cols:] == 7).all().item(), (
            int_name,
            "elem padding clobbered",
        )
        assert (outer_backing[1::3] == 5).all().item() and (
            outer_backing[2::3] == 5
        ).all().item(), (
            int_name,
            "outer padding clobbered",
        )

        # 4. Disjoint shared-storage output slices succeed; overlapping aliases refused (g8b).
        desc_dup, layout_dup = _composed_mixed_int_output_fixture(
            rows, cols, int_name, duplicate_elem_out=True
        )
        disjoint_out = torch.empty(2 * rows, cols, device="cuda", dtype=dt)
        bridge.composed_reduce_launch(
            desc_dup,
            layout_dup,
            (
                x,
                tag,
                rtag,
                out_f32,
                disjoint_out[:rows],
                out_outer,
                disjoint_out[rows:],
            ),
            CUBEK_RULE,
        )
        torch.cuda.synchronize()
        assert torch.equal(disjoint_out[:rows], want_tag1), (int_name, "disjoint A")
        assert torch.equal(disjoint_out[rows:], want_tag1), (int_name, "disjoint B")

        # 4b (F03): Interleaved same-width outputs with OVERLAPPING 1D bounding boxes
        # (exercising g8b periodic-residue strided-footprint proof) + padding canary!
        desc_inter, layout_inter = _composed_mixed_int_output_fixture(
            rows,
            cols,
            int_name,
            elem_out_stride=(cols * 3, 3),
            duplicate_elem_out=True,
        )
        # Write distinct values (tag + 1 vs tag + 2) to buffer 4 vs buffer 6.
        desc_inter["ops"].insert(
            -1,
            {
                "id": "two",
                "op": "constant",
                "args": [],
                "value": 2,
                "dtype": int_name,
                "semantic_dtype": int_name,
            },
        )
        desc_inter["ops"].insert(
            -1,
            {
                "id": "tag2",
                "op": "add",
                "args": ["tag", "two"],
                "dtype": int_name,
                "semantic_dtype": int_name,
            },
        )
        desc_inter["ops"][-1]["args"] = ["tag2"]
        inter_sentinel = 77
        inter_backing = torch.full(
            (rows, cols * 3), inter_sentinel, device="cuda", dtype=dt
        )
        inter_a = inter_backing[:, 0::3]
        inter_b = inter_backing[:, 1::3]
        span_a = (
            (rows - 1) * inter_a.stride(0) + (cols - 1) * inter_a.stride(1) + 1
        ) * dt.itemsize
        assert inter_a.data_ptr() < inter_b.data_ptr() < inter_a.data_ptr() + span_a
        bridge.composed_reduce_launch(
            desc_inter,
            layout_inter,
            (x, tag, rtag, out_f32, inter_a, out_outer, inter_b),
            CUBEK_RULE,
        )
        torch.cuda.synchronize()
        assert torch.equal(inter_a, tag + 1), (int_name, "interleaved A")
        assert torch.equal(inter_b, tag + 2), (int_name, "interleaved B")
        assert (inter_backing[:, 2::3] == inter_sentinel).all().item(), (
            int_name,
            "interleaved canary clobbered",
        )

        # 4c (F03): Unprovable store confinement on those exact same disjoint interleaved
        # views (overlapping bounding boxes) MUST be refused fail-closed without writes.
        desc_unconfined = {
            **desc_inter,
            "ops": [dict(op) for op in desc_inter["ops"]],
        }
        buf4_stores = [
            i
            for i, op in enumerate(desc_unconfined["ops"])
            if op.get("op") == "store" and op.get("buffer") == 4
        ]
        assert len(buf4_stores) == 1
        s4_idx = buf4_stores[0]
        # Adding +1 to buffer 4's store index breaks confinement to view stride (cols*3, 3).
        desc_unconfined["ops"][s4_idx] = {
            **desc_unconfined["ops"][s4_idx],
            "index": {
                "op": "add",
                "args": [
                    desc_unconfined["ops"][s4_idx]["index"],
                    {"op": "constant", "value": 1},
                ],
            },
        }
        unconfined_backing = torch.full(
            (rows, cols * 3), inter_sentinel, device="cuda", dtype=dt
        )
        with pytest.raises(bridge.BridgeError, match="overlap in storage"):
            bridge.composed_reduce_launch(
                desc_unconfined,
                layout_inter,
                (
                    x,
                    tag,
                    rtag,
                    out_f32,
                    unconfined_backing[:, 0::3],
                    out_outer,
                    unconfined_backing[:, 1::3],
                ),
                CUBEK_RULE,
            )
        assert (unconfined_backing == inter_sentinel).all().item(), (
            int_name,
            "unconfined refusal modified storage",
        )

        # Overlapping integer outputs refused.
        overlap_out = torch.empty(rows + 4, cols, device="cuda", dtype=dt)
        with pytest.raises(bridge.BridgeError, match="overlap in storage"):
            bridge.composed_reduce_launch(
                desc_dup,
                layout_dup,
                (
                    x,
                    tag,
                    rtag,
                    out_f32,
                    overlap_out[:rows],
                    out_outer,
                    overlap_out[4 : 4 + rows],
                ),
                CUBEK_RULE,
            )

        # Integer output aliasing integer input refused.
        with pytest.raises(bridge.BridgeError, match="aliases input"):
            bridge.composed_reduce_launch(
                desc,
                layout,
                (x, tag, rtag, out_f32, tag, out_outer),
                CUBEK_RULE,
            )

    # 4d (F03): Interleaved MIXED-WIDTH outputs (int32 + int16 + int8) in ONE backing
    # storage with overlapping bounding boxes (8-byte record: [0..4)=i32, [4..6)=i16,
    # [6]=i8, [7]=0x5A canary), plus actual mixed-width byte-overlap rejection!
    def c(v):
        return {"op": "constant", "value": v}

    row_idx = {
        "op": "add",
        "args": [
            {"op": "reduction"},
            {"op": "mul", "args": [c(cols), {"op": "linear"}]},
        ],
    }

    def strided_idx(rs, cs):
        return {
            "op": "add",
            "args": [
                {"op": "mul", "args": [c(cs), {"op": "reduction"}]},
                {"op": "mul", "args": [c(rs), {"op": "linear"}]},
            ],
        }

    desc_mixed_inter = {
        "schema": 3,
        "index_dtype": "int64",
        "outer": c(rows),
        "reduction_extent": c(cols),
        "numel": c(rows),
        "scalars": [],
        "buffers": [
            {
                "access": "read",
                "dtype": "float32",
                "offset": c(0),
                "size": [c(rows), c(cols)],
                "stride": [c(cols), c(1)],
            },
            {
                "access": "read",
                "dtype": "int32",
                "offset": c(0),
                "size": [c(rows), c(cols)],
                "stride": [c(cols), c(1)],
            },
            {
                "access": "write",
                "dtype": "float32",
                "offset": c(0),
                "size": [c(rows), c(cols)],
                "stride": [c(cols), c(1)],
            },
            {
                "access": "write",
                "dtype": "int32",
                "offset": c(0),
                "size": [c(rows), c(cols)],
                "stride": [c(cols * 2), c(2)],
            },
            {
                "access": "write",
                "dtype": "int16",
                "offset": c(0),
                "size": [c(rows), c(cols)],
                "stride": [c(cols * 4), c(4)],
            },
            {
                "access": "write",
                "dtype": "int8",
                "offset": c(0),
                "size": [c(rows), c(cols)],
                "stride": [c(cols * 8), c(8)],
            },
        ],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": row_idx,
            },
            {
                "id": "src_i32",
                "op": "load",
                "args": [],
                "buffer": 1,
                "dtype": "int32",
                "semantic_dtype": "int32",
                "index": row_idx,
            },
            {
                "id": "s",
                "op": "reduction",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
                "reduction_type": "sum",
            },
            {
                "id": "inv_n",
                "op": "constant",
                "args": [],
                "value": 1.0 / cols,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "mean",
                "op": "mul",
                "args": ["s", "inv_n"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "centered",
                "op": "sub",
                "args": ["x", "mean"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "one32",
                "op": "constant",
                "args": [],
                "value": 1,
                "dtype": "int32",
                "semantic_dtype": "int32",
            },
            {
                "id": "v_i32",
                "op": "add",
                "args": ["src_i32", "one32"],
                "dtype": "int32",
                "semantic_dtype": "int32",
            },
            {
                "id": "v_i16",
                "op": "cast",
                "args": ["v_i32"],
                "dtype": "int16",
                "semantic_dtype": "int16",
            },
            {
                "id": "v_i8",
                "op": "cast",
                "args": ["v_i32"],
                "dtype": "int8",
                "semantic_dtype": "int8",
            },
            {
                "op": "store",
                "args": ["centered"],
                "buffer": 2,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": row_idx,
                "iteration_scope": "reduction",
            },
            {
                "op": "store",
                "args": ["v_i32"],
                "buffer": 3,
                "dtype": "int32",
                "semantic_dtype": "int32",
                "index": strided_idx(cols * 2, 2),
                "iteration_scope": "reduction",
            },
            {
                "op": "store",
                "args": ["v_i16"],
                "buffer": 4,
                "dtype": "int16",
                "semantic_dtype": "int16",
                "index": strided_idx(cols * 4, 4),
                "iteration_scope": "reduction",
            },
            {
                "op": "store",
                "args": ["v_i8"],
                "buffer": 5,
                "dtype": "int8",
                "semantic_dtype": "int8",
                "index": strided_idx(cols * 8, 8),
                "iteration_scope": "reduction",
            },
        ],
    }
    mixed_layout = {
        "outer": {"dims": [rows], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]},
    }
    src_i32 = (
        torch.arange(rows * cols, device="cuda", dtype=torch.int32) * 131 - 40000
    ).view(rows, cols)
    raw_rec = torch.full((rows, cols, 8), 0x5A, device="cuda", dtype=torch.uint8)
    out_i32 = raw_rec.view(torch.int32)[:, :, 0]
    out_i16 = raw_rec.view(torch.int16)[:, :, 2]
    out_i8 = raw_rec.view(torch.int8)[:, :, 6]
    span_i32 = ((rows - 1) * out_i32.stride(0) + (cols - 1) * out_i32.stride(1) + 1) * 4
    assert out_i32.data_ptr() < out_i16.data_ptr() < out_i8.data_ptr()
    assert out_i8.data_ptr() < out_i32.data_ptr() + span_i32
    out_f32_m = torch.empty_like(x)
    bridge.composed_reduce_launch(
        desc_mixed_inter,
        mixed_layout,
        (x, src_i32, out_f32_m, out_i32, out_i16, out_i8),
        CUBEK_RULE,
    )
    torch.cuda.synchronize()
    assert torch.allclose(out_f32_m, want_centered, rtol=1e-5, atol=1e-4)
    assert torch.equal(out_i32, src_i32 + 1)
    assert torch.equal(out_i16, (src_i32 + 1).to(torch.int16))
    assert torch.equal(out_i8, (src_i32 + 1).to(torch.int8))
    assert (raw_rec[:, :, 7] == 0x5A).all().item(), "mixed-width byte canary clobbered"

    # Actual mixed-width byte overlap: int16 at byte offset [2..4) overlaps int32 [0..4).
    raw_overlap = torch.full((rows, cols, 8), 0x5A, device="cuda", dtype=torch.uint8)
    with pytest.raises(bridge.BridgeError, match="overlap in storage"):
        bridge.composed_reduce_launch(
            desc_mixed_inter,
            mixed_layout,
            (
                x,
                src_i32,
                out_f32_m,
                raw_overlap.view(torch.int32)[:, :, 0],
                raw_overlap.view(torch.int16)[:, :, 1],
                raw_overlap.view(torch.int8)[:, :, 6],
            ),
            CUBEK_RULE,
        )
    assert (raw_overlap == 0x5A).all().item()

    # 5 (F06). End-to-end torch.compile composed reduction returning float reduction + exact int outputs
    # in ONE single fused schema-3 reduction kernel (verified via descriptor trace + warm got_f2 check).
    code = """
from cubecl_torch.runtime import bridge, trace

rows, cols = 32, 128
x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
out = {}
for label, dt in (("int8", torch.int8), ("int16", torch.int16), ("int32", torch.int32), ("uint8", torch.uint8), ("int64", torch.int64)):
    tag = (torch.arange(rows * cols, device="cuda", dtype=torch.int64) - (60 if dt != torch.uint8 else -120)).to(dt).view(rows, cols)
    # Sharing ``t`` in both the reduction input and non-reduced integer output fuses both stores into one schema-3 region.
    fn = lambda f, t: ((f + t.float() * 0.01) - (f + t.float() * 0.01).mean(-1, keepdim=True), t + 1)
    torch._dynamo.reset()
    with trace.scoped():
        start = len(trace.EVENTS)
        compiled = torch.compile(fn, backend=ci.compile_backend)
        want_f, want_t = fn(x, tag)
        got_f, got_t = compiled(x, tag)
        torch.cuda.synchronize()
        kernel_events = [e for e in list(trace.EVENTS)[start:] if e.get("event") == "kernel"]
    before = bridge.launch_count()
    got_f2, got_t2 = compiled(x, tag)
    torch.cuda.synchronize()
    assert torch.allclose(got_f, want_f, rtol=1e-5, atol=1e-4), label
    assert torch.allclose(got_f2, want_f, rtol=1e-5, atol=1e-4), (label, "warm float")
    assert torch.equal(got_t, want_t) and torch.equal(got_t2, want_t), label
    fused_regions = [
        e["descriptor"]
        for e in kernel_events
        if e["descriptor"].get("schema") == 3
        and {op["dtype"] for op in e["descriptor"]["ops"] if op["op"] == "store"} == {"float32", label}
    ]
    assert len(fused_regions) == 1, (label, len(kernel_events), [e["descriptor"].get("schema") for e in kernel_events])
    out[label] = bridge.launch_count() - before
print(json.dumps(out))
"""
    e2e = run_python(code, tmp_path)
    assert all(v > 0 for v in e2e.values()), e2e


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_integer_reduction_forced_execution_paths(tmp_path):
    """F04: Independently qualify native scalar, CubeK fused, HeldRow, Streaming, and prepared mixed-width paths."""
    from cubecl_torch.compiler.plan import COMPOSED_REDUCE
    from cubecl_torch.inductor.tuning import AutotunedKernel
    from cubecl_torch.runtime import bridge

    rows, cols = 8, 128
    g = torch.Generator(device="cuda").manual_seed(29)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32, generator=g)
    want_centered = x - x.mean(-1, keepdim=True)
    cache = ArtifactCache(tmp_path)

    def c(v):
        return {"op": "constant", "value": v}

    for int_name, dt in (("int8", torch.int8), ("int32", torch.int32)):
        tag = (
            (torch.arange(rows * cols, device="cuda", dtype=torch.int64) - 60)
            .to(dt)
            .view(rows, cols)
        )
        rtag = (torch.arange(rows, device="cuda", dtype=torch.int64) - 10).to(dt)
        desc, layout = _composed_mixed_int_output_fixture(rows, cols, int_name)

        # 1. Native scalar reduction (shared_tree_reduction_baseline) via direct LoadedKernel.
        native_plan = PhysicalCandidate("shared_tree_reduction_baseline").to_dict()
        native_kernel = LoadedKernel(
            compile_descriptor(desc, native_plan, cache=cache).artifact
        )
        n_f32 = torch.empty_like(x)
        n_elem = torch.empty_like(tag)
        n_outer = torch.empty_like(rtag)
        native_kernel((), x, tag, rtag, n_f32, n_elem, n_outer)
        torch.cuda.synchronize()
        assert torch.allclose(n_f32, want_centered, rtol=1e-5, atol=1e-4), (
            int_name,
            "native",
        )
        assert torch.equal(n_elem, tag + 1), (int_name, "native elem")
        assert torch.equal(n_outer, rtag + 1), (int_name, "native outer")

        # 2. CubeK fused_reduce on direct integer input -> float32 sum.
        row_idx = {
            "op": "add",
            "args": [
                {"op": "reduction"},
                {"op": "mul", "args": [c(cols), {"op": "linear"}]},
            ],
        }
        fused_desc = {
            "schema": 3,
            "index_dtype": "int64",
            "outer": c(rows),
            "reduction_extent": c(cols),
            "numel": c(rows),
            "scalars": [],
            "buffers": [
                {
                    "access": "read",
                    "dtype": int_name,
                    "offset": c(0),
                    "size": [c(rows), c(cols)],
                    "stride": [c(cols), c(1)],
                },
                {
                    "access": "write",
                    "dtype": "float32",
                    "offset": c(0),
                    "size": [c(rows)],
                    "stride": [c(1)],
                },
            ],
            "ops": [
                {
                    "id": "xi",
                    "op": "load",
                    "args": [],
                    "buffer": 0,
                    "dtype": int_name,
                    "semantic_dtype": int_name,
                    "index": row_idx,
                },
                {
                    "id": "xf",
                    "op": "cast",
                    "args": ["xi"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                },
                {
                    "id": "s",
                    "op": "reduction",
                    "args": ["xf"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "source_dtype": "float32",
                    "accumulator_dtype": "float32",
                    "reduction_type": "sum",
                },
                {
                    "op": "store",
                    "args": ["s"],
                    "buffer": 1,
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "index": {"op": "linear"},
                    "iteration_scope": "outer",
                },
            ],
        }
        fused_info = bridge.fused_reduce_candidates(0, fused_desc, layout)
        fused_cand = next(
            cand["name"] for cand in fused_info["candidates"] if cand["applicable"]
        )
        fused_out = torch.empty(rows, device="cuda", dtype=torch.float32)
        bridge.fused_reduce(fused_desc, layout, (tag, fused_out), fused_cand)
        torch.cuda.synchronize()
        assert torch.allclose(fused_out, tag.float().sum(-1), rtol=1e-5, atol=1e-4), (
            int_name,
            fused_cand,
        )

        # 3. Forced CubeK composed HeldRow AND forced Streaming candidates, plus
        #    prepared ComposedKernel execution across aligned -> shifted -> aligned transitions!
        comp_info = bridge.composed_reduce_candidates(0, desc, layout)
        held_cand = next(
            (
                cand["name"]
                for cand in comp_info["candidates"]
                if cand["applicable"] and cand["is_held"]
            ),
            None,
        )
        stream_cand = next(
            (
                cand["name"]
                for cand in comp_info["candidates"]
                if cand["applicable"] and not cand["is_held"]
            ),
            None,
        )
        assert held_cand is not None and stream_cand is not None, (
            int_name,
            comp_info["candidates"],
        )

        full_lay = {**layout, "offset": 0}
        raw_layouts = {
            "x": full_lay,
            "tag": full_lay,
            "store:3": full_lay,
            "store:4": full_lay,
        }
        ak = AutotunedKernel(desc, 0, "baseline", layouts=raw_layouts)

        tag_pad = torch.zeros(rows * cols + 3, device="cuda", dtype=dt)
        tag_shifted = tag_pad[1 : 1 + rows * cols].view(rows, cols)
        tag_shifted.copy_(tag)
        out_elem_pad = torch.empty(rows * cols + 3, device="cuda", dtype=dt)
        out_elem_shifted = out_elem_pad[1 : 1 + rows * cols].view(rows, cols)

        for mode_label, cname in (("held", held_cand), ("streaming", stream_cand)):
            # Direct forced candidate launch.
            c_f32 = torch.empty_like(x)
            c_elem = torch.empty_like(tag)
            c_outer = torch.empty_like(rtag)
            bridge.composed_reduce_launch(
                desc, layout, (x, tag, rtag, c_f32, c_elem, c_outer), cname
            )
            torch.cuda.synchronize()
            assert torch.allclose(c_f32, want_centered, rtol=1e-5, atol=1e-4), (
                int_name,
                mode_label,
                cname,
            )
            assert torch.equal(c_elem, tag + 1), (int_name, mode_label, "elem")
            assert torch.equal(c_outer, rtag + 1), (int_name, mode_label, "outer")

            # Prepared ComposedKernel across aligned -> shifted (misaligned) -> aligned transitions.
            ck = ak.compile(PhysicalCandidate(COMPOSED_REDUCE, candidate=cname))
            p_f32 = torch.empty_like(x)
            p_elem = torch.empty_like(tag)
            p_outer = torch.empty_like(rtag)

            ck((), x, tag, rtag, p_f32, p_elem, p_outer)
            torch.cuda.synchronize()
            assert len(ck.kernel._prepared_handles) == 1
            assert torch.allclose(p_f32, want_centered, rtol=1e-5, atol=1e-4)
            assert torch.equal(p_elem, tag + 1) and torch.equal(p_outer, rtag + 1)

            # Alignment transition: shifted int input & output prepares a distinct handle.
            p_f32.zero_()
            p_outer.zero_()
            ck((), x, tag_shifted, rtag, p_f32, out_elem_shifted, p_outer)
            torch.cuda.synchronize()
            assert len(ck.kernel._prepared_handles) == 2
            assert torch.allclose(p_f32, want_centered, rtol=1e-5, atol=1e-4)
            assert torch.equal(out_elem_shifted, tag + 1) and torch.equal(
                p_outer, rtag + 1
            )

            # Transition back to aligned reuses cached handle without growing table.
            p_f32.zero_()
            p_elem.zero_()
            p_outer.zero_()
            ck((), x, tag, rtag, p_f32, p_elem, p_outer)
            torch.cuda.synchronize()
            assert len(ck.kernel._prepared_handles) == 2
            assert torch.allclose(p_f32, want_centered, rtol=1e-5, atol=1e-4)
            assert torch.equal(p_elem, tag + 1) and torch.equal(p_outer, rtag + 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_out_of_scope_integer_reductions_and_indirect_reductions_refused(tmp_path):
    """Group 3.3(c): Integer reduction combiners (4x9.18) and indirect reductions
    over int32/int64 indices (4z8.25) execute accurately; FP8 indirect reductions stay refused."""
    code = """
from cubecl_torch.inductor import kernels

rows, cols = 16, 64
x_f32 = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
x_fp8 = x_f32.to(torch.float8_e4m3fn)
idx_i32 = torch.arange(rows, device="cuda", dtype=torch.int32)
idx_i64 = torch.arange(rows, device="cuda", dtype=torch.int64)

admitted = {
    "int32_sum": (lambda t: t.sum(-1), (torch.arange(rows * cols, device="cuda", dtype=torch.int32).view(rows, cols),), True),
    "int8_sum": (lambda t: t.sum(-1), (torch.arange(rows * cols, device="cuda", dtype=torch.int64).to(torch.int8).view(rows, cols),), True),
    "uint8_sum": (lambda t: t.sum(-1), (torch.arange(rows * cols, device="cuda", dtype=torch.int64).to(torch.uint8).view(rows, cols),), True),
    "int64_sum": (lambda t: t.sum(-1), (torch.arange(rows * cols, device="cuda", dtype=torch.int64).view(rows, cols),), True),
    "int32_amax": (lambda t: t.amax(-1), (torch.arange(rows * cols, device="cuda", dtype=torch.int32).view(rows, cols),), True),
    "indirect_reduce_i32": (lambda x, i: x[i].sum(-1), (x_f32, idx_i32), False),
    "indirect_reduce_i64": (lambda x, i: x[i].sum(-1), (x_f32, idx_i64), False),
}
refused = {
    "indirect_reduce_fp8": (lambda x, i: x[i].float().sum(-1), (x_fp8, idx_i64)),
}
out = {}
for name, (fn, args, exact) in admitted.items():
    torch._dynamo.reset()
    got = torch.compile(fn, backend=ci.compile_backend)(*args)
    ref = fn(*args)
    ok = torch.equal(got, ref) if exact else torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
    out[name] = ["ok" if ok else "mismatch", True]
for name, (fn, args) in refused.items():
    torch._dynamo.reset()
    before = kernels.COMPILER_INVOCATIONS
    try:
        torch.compile(fn, backend=ci.compile_backend)(*args)
        out[name] = ["accepted", False]
    except Exception as e:
        out[name] = [str(e), kernels.COMPILER_INVOCATIONS == before]
print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    for name in (
        "int32_sum",
        "int8_sum",
        "uint8_sum",
        "int64_sum",
        "int32_amax",
        "indirect_reduce_i32",
        "indirect_reduce_i64",
    ):
        assert result[name] == ["ok", True], (name, result[name])
    msg, no_compile = result["indirect_reduce_fp8"]
    assert no_compile, msg
    assert "float8_e4m3fn" in msg, msg
