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

import pytest
import torch

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor import legality
from cubecl_torch.runtime import rules
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.testing.fixtures import run_python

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
    1. Documented semantics: finite in-range values truncate toward zero.
    2. Observed target-specific behavior: NaN, +-inf, negative->uint8, and
       out-of-range finite values wrap via a wider integer on eager CUDA
       whereas Triton saturates them.
    3. Intentional compatibility policy: per ``integer-arithmetic``, CubeCL
       matches eager CUDA on exceptional conversions rather than Triton's
       saturation.
    """
    code = (
        LAUNCH_HELPER
        + """
out = {}

# (1) Documented semantics: finite in-range truncation toward zero, plus round-trip to float.
finite_signed = torch.tensor([-127.9, -127.1, -2.9, -1.5, -0.9, -0.0, 0.0, 0.9, 1.5, 2.9, 126.9, 127.0], device="cuda", dtype=torch.float32)
finite_unsigned = torch.tensor([0.0, 0.9, 1.5, 127.9, 128.1, 254.9, 255.0], device="cuda", dtype=torch.float32)

for fdt in (torch.float32, torch.float16, torch.bfloat16):
    fs = finite_signed.to(fdt)
    fu = finite_unsigned.to(fdt)
    for idt in (torch.int8, torch.int16, torch.int32):
        out[f"doc_f2i_{fdt}_{idt}"] = check_exact(lambda x, t=idt: x.to(t), fs)
        # Round-trip narrow integer storage -> float storage.
        ints = fs.to(idt)
        out[f"doc_i2f_{idt}_{fdt}"] = check_exact(lambda x, t=fdt: x.to(t), ints)
    out[f"doc_f2i_{fdt}_uint8"] = check_exact(lambda x: x.to(torch.uint8), fu)
    out[f"doc_i2f_uint8_{fdt}"] = check_exact(lambda x, t=fdt: x.to(t), fu.to(torch.uint8))

# (2) Observed target-specific exceptional behavior & (3) Intentional eager-CUDA compatibility policy:
# NaN, +-inf, negative -> uint8, and out-of-range finite values (where Triton saturates but eager CUDA wraps).
exceptional = torch.tensor(
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -1e10,
        -3e9,
        -1e6,
        -300.5,
        -129.9,
        -1.5,
        128.5,
        256.5,
        33000.0,
        1e6,
        3e9,
        1e10,
    ],
    device="cuda",
    dtype=torch.float32,
)
for fdt in (torch.float32, torch.float16, torch.bfloat16):
    fe = exceptional.to(fdt)
    for idt in (torch.int8, torch.int16, torch.int32, torch.uint8):
        out[f"policy_exceptional_{fdt}_{idt}"] = check_exact(lambda x, t=idt: x.to(t), fe)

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

            vec_kernel = LoadedKernel(
                compile_descriptor(desc, vec_plan.to_dict(), cache=cache).artifact
            )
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
