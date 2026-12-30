"""End-to-end tests for ops.bucketize and BackendFeature.BUCKETIZE (4x9.13 Checkpoint 1)."""

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_bucketize_and_searchsorted_1d_nd_sorter_and_dtypes(tmp_path):
    """Verify torch.bucketize & torch.searchsorted across 1-D/N-D, scalar/tensor,
    right=False/True, out_int32=False/True, optional sorter, empty/singleton/large
    boundaries, NaN/±0.0/±inf, all supported dtypes, mixed dtypes, and strided views."""
    code = """
import sys
import torch

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

# 1. 1-D bucketize across edge values (NaN, -0.0, +0.0, +/-inf, exact hits, out of bounds)
b_f32 = torch.tensor([-5.0, -0.0, 1.0, 3.0, 3.0, 7.0], device="cuda", dtype=torch.float32)
v_f32 = torch.tensor(
    [-float("inf"), -10.0, -5.0, -0.0, 0.0, 0.5, 1.0, 3.0, 5.0, 7.0, 9.0, float("inf"), float("nan")],
    device="cuda",
    dtype=torch.float32,
)
for right in (False, True):
    for out_int32 in (False, True):
        torch._dynamo.reset()
        fn = torch.compile(
            lambda x, bnd, r=right, o32=out_int32: torch.bucketize(x, bnd, right=r, out_int32=o32),
            backend=ci.compile_backend,
        )
        got = fn(v_f32, b_f32)
        ref = torch.bucketize(v_f32, b_f32, right=right, out_int32=out_int32)
        assert got.dtype == ref.dtype, (got.dtype, ref.dtype)
        assert torch.equal(got, ref), (right, out_int32, got, ref)

# 2. Empty boundaries (size 0), empty queries (size 0), singleton boundary (size 1), large (4096)
for b_len in (0, 1, 2, 3, 7, 16, 4096):
    bnd = torch.linspace(-10.0, 10.0, b_len, device="cuda", dtype=torch.float32)
    qry = torch.randn(128, device="cuda", dtype=torch.float32) * 12.0
    if b_len > 0:
        qry[0] = float("nan")
        qry[1] = bnd[0]
        qry[2] = bnd[-1]
    torch._dynamo.reset()
    fn = torch.compile(lambda x, b: torch.bucketize(x, b, right=True), backend=ci.compile_backend)
    assert torch.equal(fn(qry, bnd), torch.bucketize(qry, bnd, right=True)), b_len

torch._dynamo.reset()
fn_empty_q = torch.compile(lambda x, b: torch.bucketize(x, b), backend=ci.compile_backend)
eq = torch.empty(0, device="cuda", dtype=torch.float32)
assert torch.equal(fn_empty_q(eq, b_f32), torch.bucketize(eq, b_f32))

# 3. Scalar query bucketize & searchsorted
torch._dynamo.reset()
fn_sc = torch.compile(
    lambda b: (torch.bucketize(3.0, b, right=True), torch.searchsorted(b, 3.0, side="left")),
    backend=ci.compile_backend,
)
g1, g2 = fn_sc(b_f32)
assert torch.equal(g1, torch.bucketize(3.0, b_f32, right=True))
assert torch.equal(g2, torch.searchsorted(b_f32, 3.0, side="left"))

# 4. N-D searchsorted with and without sorter (including non-contiguous & sliced inside compile)
seq = torch.randn(4, 3, 37, device="cuda", dtype=torch.float32)
seq_sorted, _ = torch.sort(seq, dim=-1)
sorter = torch.argsort(seq, dim=-1)
qry_nd = torch.randn(4, 3, 19, device="cuda", dtype=torch.float32)
qry_nd[0, 1, 0] = float("nan")
qry_nd[2, 0, 5] = seq_sorted[2, 0, 10]

for side in ("left", "right"):
    for out_int32 in (False, True):
        torch._dynamo.reset()
        fn_nd = torch.compile(
            lambda s, q, sd=side, o32=out_int32: torch.searchsorted(s, q, side=sd, out_int32=o32),
            backend=ci.compile_backend,
        )
        assert torch.equal(fn_nd(seq_sorted, qry_nd), torch.searchsorted(seq_sorted, qry_nd, side=side, out_int32=out_int32))

        torch._dynamo.reset()
        fn_srt = torch.compile(
            lambda s, q, srt, sd=side, o32=out_int32: torch.searchsorted(s, q, side=sd, out_int32=o32, sorter=srt),
            backend=ci.compile_backend,
        )
        assert torch.equal(
            fn_srt(seq, qry_nd, sorter),
            torch.searchsorted(seq, qry_nd, side=side, out_int32=out_int32, sorter=sorter),
        )

# 5. Sliced / strided boundaries and sorter (both passed in and sliced inside compiled graph)
full_b = torch.arange(40, device="cuda", dtype=torch.float32)
q_sl = torch.tensor([-1.0, 4.0, 5.0, 6.0, 18.0, 39.0, float("nan")], device="cuda")

# External slice
b_ext = full_b[4:30:2]
torch._dynamo.reset()
fn_ext = torch.compile(lambda x, b: torch.bucketize(x, b, right=True), backend=ci.compile_backend)
assert torch.equal(fn_ext(q_sl, b_ext), torch.bucketize(q_sl, b_ext, right=True))

# Internal slice inside compiled graph (exercises non-zero ReinterpretView layout.offset!)
torch._dynamo.reset()
fn_int = torch.compile(
    lambda x, fb: torch.bucketize(x, fb[4:30:2], right=True),
    backend=ci.compile_backend,
)
assert torch.equal(fn_int(q_sl, full_b), torch.bucketize(q_sl, full_b[4:30:2], right=True))

# Internal N-D slice + strided sorter
torch._dynamo.reset()
fn_nd_sl = torch.compile(
    lambda s, q: torch.searchsorted(s[:, 1:, 2::2], q[:, 1:, :], right=False),
    backend=ci.compile_backend,
)
assert torch.equal(
    fn_nd_sl(seq_sorted, qry_nd),
    torch.searchsorted(seq_sorted[:, 1:, 2::2], qry_nd[:, 1:, :], right=False),
)

# Non-contiguous transposed boundaries & sorter
seq_t = seq.transpose(0, 1)
sorter_t = sorter.transpose(0, 1)
qry_t = qry_nd.transpose(0, 1)
torch._dynamo.reset()
fn_t = torch.compile(
    lambda s, q, srt: torch.searchsorted(s, q, right=True, sorter=srt),
    backend=ci.compile_backend,
)
assert torch.equal(
    fn_t(seq_t, qry_t, sorter_t),
    torch.searchsorted(seq_t, qry_t, right=True, sorter=sorter_t),
)

# 6. All PyTorch-supported numeric dtypes & mixed-dtype combinations
dtype_pairs = [
    (torch.float16, torch.float16),
    (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.float32),
    (torch.float64, torch.float64),
    (torch.int8, torch.int8),
    (torch.int16, torch.int16),
    (torch.int32, torch.int32),
    (torch.int64, torch.int64),
    (torch.uint8, torch.uint8),
    # Mixed dtypes:
    (torch.float32, torch.float64),
    (torch.float64, torch.float32),
    (torch.float16, torch.float32),
    (torch.bfloat16, torch.float32),
    (torch.int32, torch.float32),
    (torch.float32, torch.int32),
    (torch.int64, torch.float32),
    (torch.float32, torch.int64),
    (torch.int16, torch.int64),
    (torch.int8, torch.uint8),
    (torch.uint8, torch.int8),
    (torch.uint8, torch.int32),
]
for v_dt, b_dt in dtype_pairs:
    if b_dt == torch.uint8:
        bnd = torch.tensor([0, 3, 10, 50, 200], device="cuda", dtype=b_dt)
    else:
        bnd = torch.tensor([-10, -1, 0, 3, 12, 40], device="cuda", dtype=b_dt)
    if v_dt == torch.uint8:
        qry = torch.tensor([0, 2, 3, 49, 50, 255], device="cuda", dtype=v_dt)
    elif v_dt.is_floating_point:
        qry = torch.tensor([-20.0, -10.0, -0.0, 0.0, 2.5, 3.0, 40.0, 99.0, float("nan")], device="cuda", dtype=v_dt)
    else:
        qry = torch.tensor([-20, -10, 0, 2, 3, 40, 99], device="cuda", dtype=v_dt)
    torch._dynamo.reset()
    fn_dt = torch.compile(lambda x, b: torch.bucketize(x, b, right=True), backend=ci.compile_backend)
    got = fn_dt(qry, bnd)
    ref = torch.bucketize(qry, bnd, right=True)
    assert torch.equal(got, ref), (v_dt, b_dt, got, ref)

# 6b. int64 vs float32 rounding boundary > 2^24 (promote_types -> float32)
big_b = torch.tensor([16777216, 16777218], device="cuda", dtype=torch.int64)
big_q = torch.tensor([16777216.0, 16777217.0, 16777218.0], device="cuda", dtype=torch.float32)
for right in (False, True):
    torch._dynamo.reset()
    fn_big = torch.compile(lambda x, b, r=right: torch.bucketize(x, b, right=r), backend=ci.compile_backend)
    assert torch.equal(fn_big(big_q, big_b), torch.bucketize(big_q, big_b, right=right)), right

# 6c. F01: Mixed int / FP16 and int / BF16 promotion rounding in BOTH operand orientations
# and BOTH right=False/True across BOTH torch.bucketize and torch.searchsorted!
# E.g. int32(2049) rounds to 2048.0 in FP16, int32(257) rounds to 256.0 in BF16.
mixed_round_cases = [
    ("fp16_b_i32_v", torch.tensor([2048.0, 2050.0], dtype=torch.float16, device="cuda"), torch.tensor([2049, 2051], dtype=torch.int32, device="cuda")),
    ("fp16_b_i64_v", torch.tensor([2048.0, 2050.0], dtype=torch.float16, device="cuda"), torch.tensor([2049, 2051], dtype=torch.int64, device="cuda")),
    ("bf16_b_i32_v", torch.tensor([256.0, 258.0], dtype=torch.bfloat16, device="cuda"), torch.tensor([257, 259], dtype=torch.int32, device="cuda")),
    ("bf16_b_i16_v", torch.tensor([256.0, 258.0], dtype=torch.bfloat16, device="cuda"), torch.tensor([257, 259], dtype=torch.int16, device="cuda")),
    ("i32_b_fp16_v", torch.tensor([2048, 2049, 2050], dtype=torch.int32, device="cuda"), torch.tensor([2048.0, 2050.0], dtype=torch.float16, device="cuda")),
    ("i64_b_fp16_v", torch.tensor([2048, 2049, 2050], dtype=torch.int64, device="cuda"), torch.tensor([2048.0, 2050.0], dtype=torch.float16, device="cuda")),
    ("i32_b_bf16_v", torch.tensor([256, 257, 258], dtype=torch.int32, device="cuda"), torch.tensor([256.0, 258.0], dtype=torch.bfloat16, device="cuda")),
    ("i16_b_bf16_v", torch.tensor([256, 257, 258], dtype=torch.int16, device="cuda"), torch.tensor([256.0, 258.0], dtype=torch.bfloat16, device="cuda")),
]
for label, b_m, v_m in mixed_round_cases:
    for right in (False, True):
        torch._dynamo.reset()
        fn_mb = torch.compile(lambda vv, bb, r=right: torch.bucketize(vv, bb, right=r), backend=ci.compile_backend)
        got_mb = fn_mb(v_m, b_m)
        ref_mb = torch.bucketize(v_m, b_m, right=right)
        assert torch.equal(got_mb, ref_mb), ("bucketize", label, right, got_mb, ref_mb)

        torch._dynamo.reset()
        fn_ms = torch.compile(lambda bb, vv, r=right: torch.searchsorted(bb, vv, right=r), backend=ci.compile_backend)
        got_ms = fn_ms(b_m, v_m)
        ref_ms = torch.searchsorted(b_m, v_m, right=right)
        assert torch.equal(got_ms, ref_ms), ("searchsorted", label, right, got_ms, ref_ms)

# 7. Mutated / aliased boundaries and sorter buffers (exercises canonicalize())
torch._dynamo.reset()
def mut_fn(q, b, s):
    b.add_(0.0)
    s.add_(0)
    return torch.searchsorted(b, q, right=True, sorter=s)
b_mut = torch.tensor([3.0, 1.0, 4.0, 2.0, 2.0], device="cuda", dtype=torch.float32)
s_mut = torch.argsort(b_mut, stable=True)
q_mut = torch.tensor([0.5, 2.0, 3.5, 5.0], device="cuda", dtype=torch.float32)
got_mut = torch.compile(mut_fn, backend=ci.compile_backend)(q_mut, b_mut.clone(), s_mut.clone())
ref_mut = mut_fn(q_mut, b_mut.clone(), s_mut.clone())
assert torch.equal(got_mut, ref_mut)

# 8. Empty boundaries with sorter, and duplicate boundaries with sorter
empty_b = torch.empty(0, device="cuda", dtype=torch.float32)
empty_s = torch.empty(0, device="cuda", dtype=torch.int64)
torch._dynamo.reset()
fn_es = torch.compile(lambda s, q, srt: torch.searchsorted(s, q, sorter=srt), backend=ci.compile_backend)
assert torch.equal(fn_es(empty_b, q_mut, empty_s), torch.searchsorted(empty_b, q_mut, sorter=empty_s))

# 9. Negative-stride boundaries (flip inside graph) with sorter
neg_base = torch.tensor([10.0, 7.0, 4.0, 1.0], device="cuda", dtype=torch.float32)
torch._dynamo.reset()
fn_flip = torch.compile(lambda b, q: torch.bucketize(q, b.flip(0), right=True), backend=ci.compile_backend)
assert torch.equal(fn_flip(neg_base, q_mut), torch.bucketize(q_mut, neg_base.flip(0), right=True))

# 10. Malformed extreme sorter indices (i64::MAX, i64::MIN, -5, 999) with stride >= 2 remain memory-safe.
bad_sorter = torch.tensor(
    [-5, 999, (1 << 63) - 1, -(1 << 63)],
    device="cuda",
    dtype=torch.int64,
)
small_seq_strided = torch.arange(8, device="cuda", dtype=torch.float32)[::2]
small_q = torch.tensor([0.5, 2.5, 5.0, float("nan")], device="cuda", dtype=torch.float32)
torch._dynamo.reset()
fn_bad_srt = torch.compile(
    lambda s, q, srt: torch.searchsorted(s, q, sorter=srt),
    backend=ci.compile_backend,
)
out_bad = fn_bad_srt(small_seq_strided, small_q, bad_sorter)
torch.cuda.synchronize()
assert out_bad.shape == small_q.shape

# 11. bucketize inside ops.masked (padded/conditional load branch)
torch._dynamo.reset()
def masked_bucketize(x, b):
    idx = torch.arange(x.shape[0], device=x.device)
    shifted = torch.where(idx > 2, x, torch.zeros_like(x))
    return torch.where(idx > 2, torch.bucketize(shifted, b, right=True), torch.zeros_like(idx))
xm = torch.randn(32, device="cuda")
bm = torch.linspace(-2.0, 2.0, 9, device="cuda")
assert torch.equal(
    torch.compile(masked_bucketize, backend=ci.compile_backend)(xm, bm),
    masked_bucketize(xm, bm),
)

# 12. F02: Descriptor static validation & dynamic host guard tests for storage span,
# non-negative extents, int32/int64 bounds, and stride-product overflow safety.
from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.descriptor import MalformedDescriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel

plan_d = PhysicalCandidate("scalar_pointwise_baseline").to_dict()

# 12a. Malformed static descriptor: 4-element boundary buffer with boundaries_size=8, boundaries_storage_size=8
bad_static_span = {
    "schema": 4,
    "index_dtype": "int64",
    "effects": {"rng": None, "mutation": False},
    "numel": {"op": "constant", "value": 4},
    "scalars": [],
    "buffers": [
        {"access": "read", "dtype": "float32", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "read", "dtype": "float32", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int64", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
    ],
    "ops": [
        {"id": "v", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}},
        {"id": "bi", "op": "constant", "args": [], "dtype": "int64", "semantic_dtype": "int64", "value": 0},
        {
            "id": "b",
            "op": "bucketize",
            "dtype": "int64",
            "semantic_dtype": "int64",
            "compare_dtype": "float32",
            "right": False,
            "boundaries_buffer": 1,
            "boundaries_size": {"op": "constant", "value": 8},
            "boundaries_storage_size": {"op": "constant", "value": 8},
            "boundaries_stride": {"op": "constant", "value": 1},
            "args": ["v", "bi"],
        },
        {"op": "store", "buffer": 2, "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}, "args": ["b"]},
    ],
}
try:
    compile_descriptor(bad_static_span, plan_d)
    raise AssertionError("expected MalformedDescriptor for boundaries_storage_size > buffer span")
except MalformedDescriptor as exc:
    assert "storage span" in str(exc)

# 12b. Dynamic launch negative tests: int32 > i32::MAX, int64 < 0, int64 == i64::MAX,
# boundaries_storage_size > validated span, sorter_storage_size > validated span,
# negative stride, and overflowing (boundaries_size - 1) * stride.
desc_dyn = {
    "schema": 4,
    "index_dtype": "int64",
    "effects": {"rng": None, "mutation": False},
    "numel": {"op": "constant", "value": 4},
    "scalars": [
        {"id": 0, "dtype": "int64", "positive": False},  # boundaries_size
        {"id": 1, "dtype": "int64", "positive": False},  # boundaries_storage_size
        {"id": 2, "dtype": "int64", "positive": False},  # boundaries_stride
        {"id": 3, "dtype": "int64", "positive": False},  # sorter_storage_size
        {"id": 4, "dtype": "int64", "positive": False},  # sorter_stride
    ],
    "buffers": [
        {"access": "read", "dtype": "float32", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "read", "dtype": "float32", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "read", "dtype": "int64", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int64", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
    ],
    "ops": [
        {"id": "v", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}},
        {"id": "bi", "op": "constant", "args": [], "dtype": "int64", "semantic_dtype": "int64", "value": 0},
        {"id": "si", "op": "constant", "args": [], "dtype": "int64", "semantic_dtype": "int64", "value": 0},
        {
            "id": "b",
            "op": "bucketize",
            "dtype": "int64",
            "semantic_dtype": "int64",
            "compare_dtype": "float32",
            "right": False,
            "boundaries_buffer": 1,
            "boundaries_size": {"op": "scalar", "slot": 0},
            "boundaries_storage_size": {"op": "scalar", "slot": 1},
            "boundaries_stride": {"op": "scalar", "slot": 2},
            "sorter_buffer": 2,
            "sorter_storage_size": {"op": "scalar", "slot": 3},
            "sorter_stride": {"op": "scalar", "slot": 4},
            "args": ["v", "bi", "si"],
        },
        {"op": "store", "buffer": 3, "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}, "args": ["b"]},
    ],
}
art_d = compile_descriptor(desc_dyn, plan_d)
kern_d = LoadedKernel(art_d.artifact)
t_q = torch.zeros(4, device="cuda", dtype=torch.float32)
t_b = torch.arange(4, device="cuda", dtype=torch.float32)
t_s = torch.arange(4, device="cuda", dtype=torch.int64)
t_o = torch.empty(4, device="cuda", dtype=torch.int64)

for bad_scalars, reason in [
    ((-1, 4, 1, 4, 1), "negative boundaries_size"),
    (((1 << 63) - 1, 4, 1, 4, 1), "i64::MAX boundaries_size"),
    ((8, 8, 1, 4, 1), "boundaries_storage_size > validated span (4)"),
    ((4, -1, 1, 4, 1), "negative boundaries_storage_size"),
    ((4, 4, -1, 4, 1), "negative boundaries_stride"),
    ((4, 4, 1 << 62, 4, 1), "overflowing boundaries stride product"),
    ((4, 4, 1, 8, 1), "sorter_storage_size > validated span (4)"),
    ((4, 4, 1, 4, -1), "negative sorter_stride"),
    ((4, 4, 1, 4, 1 << 62), "overflowing sorter stride product"),
]:
    try:
        kern_d(bad_scalars, t_q, t_b, t_s, t_o)
        raise AssertionError(f"expected LaunchContractError for {reason}")
    except LaunchContractError:
        pass

# Also verify int32 output range guard rejects boundaries_size > i32::MAX
desc_dyn_i32 = {
    **desc_dyn,
    "buffers": [
        *desc_dyn["buffers"][:3],
        {"access": "write", "dtype": "int32", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
    ],
    "ops": [
        *desc_dyn["ops"][:3],
        {**desc_dyn["ops"][3], "dtype": "int32", "semantic_dtype": "int32"},
        {"op": "store", "buffer": 3, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "linear"}, "args": ["b"]},
    ],
}
kern_d32 = LoadedKernel(compile_descriptor(desc_dyn_i32, plan_d).artifact)
t_o32 = torch.empty(4, device="cuda", dtype=torch.int32)
try:
    kern_d32((1 << 31, 4, 1, 4, 1), t_q, t_b, t_s, t_o32)
    raise AssertionError("expected LaunchContractError for boundaries_size > i32::MAX")
except LaunchContractError as exc:
    assert "int32" in str(exc)

# Verify CUDA context is NOT poisoned after host-side refusals and valid launch succeeds:
kern_d((4, 4, 1, 4, 1), t_q, t_b, t_s, t_o)
torch.cuda.synchronize()
assert torch.equal(t_o, torch.zeros(4, device="cuda", dtype=torch.int64))

# 12c. Overflow-safe base + off addition on device: huge boundary_indices = i64::MAX must not wrap into [0, 4).
desc_base_ovf = {
    "schema": 4,
    "index_dtype": "int64",
    "effects": {"rng": None, "mutation": False},
    "numel": {"op": "constant", "value": 4},
    "scalars": [],
    "buffers": [
        {"access": "read", "dtype": "float32", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "read", "dtype": "float32", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int64", "size": [{"op": "constant", "value": 4}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
    ],
    "ops": [
        {"id": "v", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}},
        {"id": "bi", "op": "constant", "args": [], "dtype": "int64", "semantic_dtype": "int64", "value": (1 << 63) - 1},
        {
            "id": "b",
            "op": "bucketize",
            "dtype": "int64",
            "semantic_dtype": "int64",
            "compare_dtype": "float32",
            "right": False,
            "boundaries_buffer": 1,
            "boundaries_size": {"op": "constant", "value": 4},
            "boundaries_storage_size": {"op": "constant", "value": 4},
            "boundaries_stride": {"op": "constant", "value": 1},
            "args": ["v", "bi"],
        },
        {"op": "store", "buffer": 2, "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}, "args": ["b"]},
    ],
}
kern_ovf = LoadedKernel(compile_descriptor(desc_base_ovf, plan_d).artifact)
kern_ovf((), t_q, t_b, t_o)
torch.cuda.synchronize()
assert torch.equal(t_o, torch.zeros(4, device="cuda", dtype=torch.int64))

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_bucketize_dynamic_shapes_fusion_and_cuda_graph_capture(tmp_path):
    """Verify dynamic shapes, fusion with pointwise/reduction consumers,
    mode='reduce-overhead' CUDA graph capture & replay, and zero ATen fallback."""
    code = """
import sys
import torch
from torch.profiler import ProfilerActivity, profile
from cubecl_torch.inductor.fallback import FallbackRecorder

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

# 1. Dynamic shapes (varying both query size and boundaries size) + zero fallback
rec = FallbackRecorder()
backend_g = ci.configure_backend(fallback="graceful", provenance=rec)
torch._dynamo.reset()
dyn_fn = torch.compile(
    lambda x, b: torch.bucketize(x * 2.0, b, right=True) + 1,
    backend=backend_g,
    dynamic=True,
)
for q_n, b_n in ((32, 7), (128, 33), (257, 129), (16, 1), (16, 0)):
    b = torch.linspace(-5.0, 5.0, b_n, device="cuda")
    x = torch.randn(q_n, device="cuda") * 3.0
    x[0] = float("nan")
    got = dyn_fn(x, b)
    ref = torch.bucketize(x * 2.0, b, right=True) + 1
    assert torch.equal(got, ref), (q_n, b_n)
assert not rec.accepted_events(), f"unexpected fallback events: {rec.accepted_events()}"

# 2. Fused with downstream reduction (bucketize -> sum)
torch._dynamo.reset()
red_fn = torch.compile(
    lambda x, b: torch.bucketize(x, b, right=False).sum(dim=-1),
    backend=ci.compile_backend,
)
xr = torch.randn(8, 256, device="cuda")
br = torch.linspace(-2.0, 2.0, 17, device="cuda")
assert torch.equal(red_fn(xr, br), torch.bucketize(xr, br, right=False).sum(dim=-1))

# 3. CUDA graph capture under mode="reduce-overhead" (verify real cudaGraphLaunch > 0)
torch._dynamo.reset()
cg_fn = torch.compile(
    lambda x, b, s: torch.searchsorted(b, x, right=True, sorter=s),
    backend=ci.compile_backend,
    mode="reduce-overhead",
)
b_cg = torch.randn(4, 64, device="cuda")
s_cg = torch.argsort(b_cg, dim=-1)
x_cg = torch.randn(4, 128, device="cuda")
for i in range(4):
    xi = torch.randn(4, 128, device="cuda") + float(i) * 0.25
    got = cg_fn(xi, b_cg, s_cg).clone()
    ref = torch.searchsorted(b_cg, xi, right=True, sorter=s_cg)
    assert torch.equal(got, ref)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    out_p = cg_fn(x_cg, b_cg, s_cg).clone()
    torch.cuda.synchronize()
gl = sum("cudaGraphLaunch" in e.name() for e in prof.profiler.kineto_results.events())
assert gl > 0
assert torch.equal(out_p, torch.searchsorted(b_cg, x_cg, right=True, sorter=s_cg))

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
print(json.dumps({"gl": gl, "ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True
    assert res["gl"] > 0
