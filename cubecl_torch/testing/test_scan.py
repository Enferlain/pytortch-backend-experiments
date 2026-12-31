"""End-to-end tests for ops.scan, SplitScan, BackendFeature.SCAN & TUPLE_REDUCTION (4x9.13 Checkpoint 2)."""

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_scan_ops_fwd_bwd_dtypes_and_edge_cases(tmp_path):
    """Verify cumsum, cumprod, logcumsumexp, cummax, cummin (forward & backward),
    all dtypes, multi-dim / non-contiguous layouts, NaN/±inf/ties, empty/singleton,
    and zero ATen fallback."""
    code = """
import sys
import torch
from cubecl_torch.inductor.fallback import FallbackRecorder

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

rec = FallbackRecorder()
backend = ci.configure_backend(fallback="graceful", provenance=rec)

# 1. cumsum across dtypes, dims, sizes (including non-pow2, empty, singleton, multi-tile)
for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64,
           torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool):
    for shape, dim in (((7,), 0), ((4, 33), -1), ((3, 129), 1), ((2, 1100), -1), ((5, 9), 0), ((0, 8), -1), ((4, 0), -1), ((4, 1), -1)):
        if dt == torch.bool:
            x = torch.rand(shape, device="cuda") > 0.5
        elif dt.is_floating_point:
            x = (torch.randn(shape, device="cuda") * 0.25).to(dt)
        elif dt == torch.uint8:
            x = torch.randint(0, 3, shape, device="cuda", dtype=dt)
        else:
            x = torch.randint(-2, 3, shape, device="cuda", dtype=dt)
        torch._dynamo.reset()
        fn = torch.compile(lambda t, d=dim: t.cumsum(dim=d), backend=backend)
        got = fn(x)
        if dt in (torch.float16, torch.bfloat16):
            ref = x.float().cumsum(dim=dim).to(dt)
            torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
        elif dt.is_floating_point:
            ref = x.cumsum(dim=dim)
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
        else:
            ref = x.cumsum(dim=dim)
            assert torch.equal(got, ref), (dt, shape, dim)

# 2. Non-contiguous strided cumsum (transposed)
x_nc = torch.randn(19, 37, device="cuda").transpose(0, 1)
torch._dynamo.reset()
fn_nc = torch.compile(lambda t: t.cumsum(dim=-1), backend=backend)
torch.testing.assert_close(fn_nc(x_nc), x_nc.cumsum(dim=-1), rtol=1e-4, atol=1e-4)

# 3. cumprod (f32, f64, i64)
for dt, x in [
    (torch.float32, (torch.rand(6, 70, device="cuda") * 0.2 + 0.9)),
    (torch.float64, (torch.rand(4, 300, device="cuda", dtype=torch.float64) * 0.05 + 0.98)),
    (torch.int64, torch.randint(1, 3, (4, 32), device="cuda", dtype=torch.int64)),
]:
    torch._dynamo.reset()
    fn_cp = torch.compile(lambda t: t.cumprod(dim=-1), backend=backend)
    got = fn_cp(x)
    ref = x.cumprod(dim=-1)
    if dt.is_floating_point:
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
    else:
        assert torch.equal(got, ref)

# 4. logcumsumexp including -inf, +inf, mixed edges, and multi-tile
lce_edge = torch.tensor(
    [
        [-float("inf"), -float("inf"), -5.0, 0.0, 2.0, float("inf"), 3.0],
        [1.0, -float("inf"), 1.0, float("nan"), 2.0, 3.0, 4.0],
    ],
    device="cuda",
    dtype=torch.float32,
)
torch._dynamo.reset()
fn_lce = torch.compile(lambda t: torch.logcumsumexp(t, dim=-1), backend=backend)
torch.testing.assert_close(fn_lce(lce_edge), torch.logcumsumexp(lce_edge, dim=-1), equal_nan=True)

lce_big = torch.randn(4, 1300, device="cuda", dtype=torch.float32)
torch._dynamo.reset()
fn_lce_big = torch.compile(lambda t: torch.logcumsumexp(t, dim=-1), backend=backend)
torch.testing.assert_close(fn_lce_big(lce_big), torch.logcumsumexp(lce_big, dim=-1), rtol=1e-4, atol=1e-4)

# 5. cummax & cummin: rightmost-index tie-breaking, NaN propagation, multi-tile, integer dtypes
cm_edge = torch.tensor(
    [
        [1.0, 3.0, 3.0, 2.0, 3.0, float("nan"), 5.0, float("nan")],
        [5.0, 2.0, 2.0, 4.0, 2.0, 1.0, 1.0, 3.0],
    ],
    device="cuda",
    dtype=torch.float32,
)
for op_fn in (torch.cummax, torch.cummin):
    torch._dynamo.reset()
    cfn = torch.compile(lambda t, f=op_fn: f(t, dim=-1), backend=backend)
    gv, gi = cfn(cm_edge)
    rv, ri = op_fn(cm_edge, dim=-1)
    torch.testing.assert_close(gv, rv, equal_nan=True)
    assert torch.equal(gi, ri), (op_fn.__name__, gi, ri)

    cm_big = torch.randint(-10, 10, (3, 1200), device="cuda", dtype=torch.int32)
    torch._dynamo.reset()
    cfn_i = torch.compile(lambda t, f=op_fn: f(t, dim=-1), backend=backend)
    gv2, gi2 = cfn_i(cm_big)
    rv2, ri2 = op_fn(cm_big, dim=-1)
    assert torch.equal(gv2, rv2)
    assert torch.equal(gi2, ri2)

# 6. Representative forward + backward (cumsum, cumprod, logcumsumexp, cummax)
for name, fwd in [
    ("cumsum_bwd", lambda t: (t.cumsum(dim=-1) * torch.arange(1, t.shape[-1] + 1, device=t.device)).sum()),
    ("cumprod_bwd", lambda t: t.cumprod(dim=-1).sum()),
    ("logcumsumexp_bwd", lambda t: torch.logcumsumexp(t, dim=-1).sum()),
    ("cummax_bwd", lambda t: torch.cummax(t, dim=-1).values.sum()),
]:
    x_ref = (torch.rand(4, 64, device="cuda", dtype=torch.float32) * 0.3 + 0.85).requires_grad_(True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    torch._dynamo.reset()
    cfn = torch.compile(fwd, backend=backend)
    loss_got = cfn(x_got)
    loss_got.backward()
    loss_ref = fwd(x_ref)
    loss_ref.backward()
    torch.testing.assert_close(loss_got, loss_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-3, atol=1e-3)

assert not rec.accepted_events(), f"unexpected fallback events: {rec.accepted_events()}"
assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_associative_scan_tuples_non_commutative_and_refusals(tmp_path):
    """Verify heterogeneous multi-tensor associative_scan (K=1..4), non-commutative
    multi-tile scan exercising all four F03 prefix levels, K>4 refusal, and impure
    combine_fn refusal."""
    code = """
import sys
import torch
from torch._higher_order_ops.associative_scan import associative_scan
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor.fallback import FallbackRecorder
from cubecl_torch.runtime import bridge

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

rec = FallbackRecorder()
backend = ci.configure_backend(fallback="graceful", provenance=rec)

# 1. Non-commutative 2-tuple affine scan across 2500 elements (> 2 tiles, exercises all 4 F03 levels!)
def affine_combine(lhs, rhs):
    a1, b1 = lhs
    a2, b2 = rhs
    return (a2 * a1, a2 * b1 + b2)

N = 2500
a = torch.randint(1, 4, (3, N), device="cuda", dtype=torch.int32)
b = torch.randint(-5, 6, (3, N), device="cuda", dtype=torch.int32)
torch._dynamo.reset()
fn_aff = torch.compile(
    lambda x, y: associative_scan(affine_combine, (x, y), dim=-1, combine_mode="pointwise"),
    backend=backend,
)
ga, gb = fn_aff(a, b)
# CPU exact reference
ra = torch.empty_like(a, device="cpu")
rb = torch.empty_like(b, device="cpu")
ac, bc = a.cpu(), b.cpu()
for r in range(3):
    ca, cb = ac[r, 0].item(), bc[r, 0].item()
    ra[r, 0], rb[r, 0] = ca, cb
    for i in range(1, N):
        ai, bi = ac[r, i].item(), bc[r, i].item()
        ca = ((ai * ca) & 0xFFFFFFFF)
        if ca >= 0x80000000: ca -= 0x100000000
        cb = ((ai * cb + bi) & 0xFFFFFFFF)
        if cb >= 0x80000000: cb -= 0x100000000
        ra[r, i], rb[r, i] = ca, cb
assert torch.equal(ga.cpu(), ra)
assert torch.equal(gb.cpu(), rb)

# 2. Heterogeneous K=4 tuple scan: (float32, int64, int32, uint8)
def het4_combine(lhs, rhs):
    f1, i64_1, i32_1, u8_1 = lhs
    f2, i64_2, i32_2, u8_2 = rhs
    return (f1 + f2, i64_1 + i64_2, torch.maximum(i32_1, i32_2), u8_1 ^ u8_2)

M = 1200
t0 = torch.randn(2, M, device="cuda", dtype=torch.float32) * 0.1
t1 = torch.randint(-10, 10, (2, M), device="cuda", dtype=torch.int64)
t2 = torch.randint(-100, 100, (2, M), device="cuda", dtype=torch.int32)
t3 = torch.randint(0, 255, (2, M), device="cuda", dtype=torch.uint8)
torch._dynamo.reset()
fn_k4 = torch.compile(
    lambda a0, a1, a2, a3: associative_scan(het4_combine, (a0, a1, a2, a3), dim=-1, combine_mode="pointwise"),
    backend=backend,
)
o0, o1, o2, o3 = fn_k4(t0, t1, t2, t3)
torch.testing.assert_close(o0, t0.cumsum(-1), rtol=1e-4, atol=1e-4)
assert torch.equal(o1, t1.cumsum(-1))
assert torch.equal(o2, torch.cummax(t2, dim=-1).values)
# Reference XOR prefix for uint8
u3_cpu = t3.cpu()
u3_ref = torch.empty_like(u3_cpu)
for r in range(2):
    acc = 0
    for i in range(M):
        acc ^= int(u3_cpu[r, i].item())
        u3_ref[r, i] = acc
assert torch.equal(o3.cpu(), u3_ref)
assert not rec.accepted_events(), f"unexpected fallback for K<=4: {rec.accepted_events()}"

# 3. K > 4 (K = 5) is cleanly refused under strict mode (UnsupportedCubeCL)
def k5_combine(lhs, rhs):
    return tuple(a + b for a, b in zip(lhs, rhs))

xs5 = tuple(torch.ones(2, 64, device="cuda") for _ in range(5))
torch._dynamo.reset()
fn_k5 = torch.compile(
    lambda a0, a1, a2, a3, a4: associative_scan(k5_combine, (a0, a1, a2, a3, a4), dim=-1, combine_mode="pointwise"),
    backend=ci.compile_backend,
)
refused_k5 = False
try:
    fn_k5(*xs5)
except Exception as exc:
    if "outside supported range" in str(exc) or "UnsupportedCubeCL" in type(exc).__name__ or isinstance(getattr(exc, "inner_exception", None), UnsupportedCubeCL):
        refused_k5 = True
    else:
        raise
assert refused_k5, "K=5 scan must be refused cleanly"

# 4. Bridge spec refuses impure combine_ops (load inside combine_fn)
impure_desc = {
    "kind": "scan",
    "split_requested": False,
    "scalars": [],
    "buffers": [{"access": "read", "dtype": "float32"}, {"access": "write", "dtype": "float32"}],
    "ops": [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
        {
            "id": "s", "op": "scan", "args": ["x"], "dtypes": ["float32"], "output_ids": ["y"],
            "combine_lhs_ids": ["l"], "combine_rhs_ids": ["r"],
            "combine_ops": [{"id": "bad", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "constant", "value": 0}}],
            "combine_out_ids": ["bad"],
        },
        {"op": "store", "args": ["y"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
    ],
}
refused_impure = False
try:
    bridge.scan_workspace_words(t0.device, impure_desc, 1, 64)
except bridge.BridgeError as exc:
    assert "impure" in str(exc).lower() or "forbidden" in str(exc).lower()
    refused_impure = True
assert refused_impure, "impure combine_fn must be refused"

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_split_scan_fused_masked_scatter_dynamic_and_cuda_graph(tmp_path):
    """Verify long >= 1M SplitScan (Packed32 & Split64), fused single-kernel
    masked_scatter peak-memory closure (~4 MiB vs 16 MiB), lazy empty-source safety,
    dynamic shapes, and >= 10-replay CUDA graph capture."""
    code = """
import sys, time
import torch
from torch.profiler import ProfilerActivity, profile
from cubecl_torch.inductor.fallback import FallbackRecorder

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

_t0 = time.monotonic()
def _mark(msg):
    sys.stderr.write(f"[split-scan +{time.monotonic() - _t0:6.2f}s] {msg}\\n")
    sys.stderr.flush()

rec = FallbackRecorder()
backend = ci.configure_backend(fallback="graceful", provenance=rec)

# 1. Long >= 1M SplitScan: Packed32 (int32 & float32) and Split64 (int64 & float64),
# plus >= 1M cumprod and logcumsumexp
M = 1_048_576 + 137  # non-power-of-two tail tile!
for dt, x in [
    (torch.int32, torch.randint(-2, 3, (M,), device="cuda", dtype=torch.int32)),
    (torch.int64, torch.randint(-3, 4, (M,), device="cuda", dtype=torch.int64)),
    (torch.float32, torch.randn(M, device="cuda", dtype=torch.float32) * 0.01),
    (torch.float64, torch.randn(M, device="cuda", dtype=torch.float64) * 0.01),
]:
    _mark(f"1. cumsum {dt} M={M} start")
    torch._dynamo.reset()
    fn = torch.compile(lambda t: t.cumsum(dim=0, dtype=t.dtype), backend=backend)
    got = fn(x)
    torch.cuda.synchronize()
    ref = x.cumsum(dim=0, dtype=x.dtype)
    if dt.is_floating_point:
        tol = 1e-3 if dt == torch.float32 else 1e-9
        torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
    else:
        assert torch.equal(got, ref), dt
    _mark(f"1. cumsum {dt} M={M} ok")

# Long >= 1M cumprod (bounded near 1.0 to avoid overflow) and logcumsumexp
_mark(f"1e. cumprod float32 M={M} start")
x_cp_1m = torch.ones(M, device="cuda", dtype=torch.float32) + (
    torch.randint(-1, 2, (M,), device="cuda", dtype=torch.float32) * 1e-5
)
torch._dynamo.reset()
fn_cp_1m = torch.compile(lambda t: t.cumprod(dim=0), backend=backend)
got_cp = fn_cp_1m(x_cp_1m)
torch.cuda.synchronize()
torch.testing.assert_close(got_cp, x_cp_1m.cumprod(dim=0), rtol=1e-3, atol=1e-3)
_mark(f"1e. cumprod float32 M={M} ok")

_mark(f"1f. logcumsumexp float32 M={M} start")
x_lce_1m = torch.randn(M, device="cuda", dtype=torch.float32) * 0.5
torch._dynamo.reset()
fn_lce_1m = torch.compile(lambda t: torch.logcumsumexp(t, dim=0), backend=backend)
got_lce = fn_lce_1m(x_lce_1m)
torch.cuda.synchronize()
torch.testing.assert_close(got_lce, torch.logcumsumexp(x_lce_1m, dim=0), rtol=1e-3, atol=1e-3)
_mark(f"1f. logcumsumexp float32 M={M} ok")

# 2. Fused single-kernel masked_scatter on 1M float32: verify peak VRAM closure (~4.01 MiB, < 6 MiB)
_mark("2. masked_scatter 1M float32 start")
N_MS = 1_048_576
base = torch.randn(N_MS, device="cuda", dtype=torch.float32)
mask = torch.rand(N_MS, device="cuda") > 0.5
src = torch.randn(int(mask.sum().item()) + 8, device="cuda", dtype=torch.float32)
torch._dynamo.reset()
ms_fn = torch.compile(lambda a, m, s: a.masked_scatter(m, s), backend=backend)
got_ms = ms_fn(base, mask, src)
torch.cuda.synchronize()
assert torch.equal(got_ms, base.masked_scatter(mask, src))
torch.cuda.reset_peak_memory_stats()
mem_before = torch.cuda.memory_allocated()
out_ms2 = ms_fn(base, mask, src)
torch.cuda.synchronize()
peak_delta_mib = (torch.cuda.max_memory_allocated() - mem_before) / (1024 * 1024)
assert peak_delta_mib < 6.0, f"expected single-kernel fused masked_scatter (~4.01 MiB), got {peak_delta_mib:.2f} MiB"
_mark(f"2. masked_scatter 1M float32 ok (peak={peak_delta_mib:.2f} MiB)")

# 3. Lazy all-False masked_scatter with empty source (must not OOB or trap!)
_mark("3. masked_scatter 4096 empty_src start")
empty_src = torch.empty(0, device="cuda", dtype=torch.float32)
all_false = torch.zeros(4096, device="cuda", dtype=torch.bool)
base_small = torch.randn(4096, device="cuda", dtype=torch.float32)
torch._dynamo.reset()
ms_lazy = torch.compile(lambda a, m, s: a.masked_scatter(m, s), backend=backend)
got_lazy = ms_lazy(base_small, all_false, empty_src)
torch.cuda.synchronize()
assert torch.equal(got_lazy, base_small)
_mark("3. masked_scatter 4096 empty_src ok")

# 4. Dynamic shapes across SingleCube and SplitScan regimes
_mark("4. dynamic cumsum int64 start")
torch._dynamo.reset()
dyn_fn = torch.compile(lambda t: t.cumsum(dim=-1), backend=backend, dynamic=True)
for shape in ((4, 32), (8, 513), (2, 2050), (1, 100_000)):
    _mark(f"4. dynamic cumsum shape={shape} start")
    xd = torch.randint(-3, 4, shape, device="cuda", dtype=torch.int64)
    got_d = dyn_fn(xd)
    torch.cuda.synchronize()
    assert torch.equal(got_d, xd.cumsum(dim=-1)), shape
    _mark(f"4. dynamic cumsum shape={shape} ok")

# 5. CUDA graph capture: mode="reduce-overhead" with >= 10 replays of SplitScan (1M)
_mark("5. reduce-overhead masked_scatter 1M start")
torch._dynamo.reset()
cg_fn = torch.compile(lambda a, m, s: a.masked_scatter(m, s), backend=ci.compile_backend, mode="reduce-overhead")
for rep in range(12):
    _mark(f"5. reduce-overhead rep={rep} start")
    m_i = torch.rand(N_MS, device="cuda") > 0.4
    b_i = torch.randn(N_MS, device="cuda")
    s_i = torch.randn(N_MS, device="cuda")
    got_i = cg_fn(b_i, m_i, s_i).clone()
    torch.cuda.synchronize()
    assert torch.equal(got_i, b_i.masked_scatter(m_i, s_i)), f"replay {rep} mismatch"
_mark("5. reduce-overhead 12 replays ok; starting profiler")
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    out_p = cg_fn(base, mask, src[:N_MS] if src.numel() >= N_MS else torch.randn(N_MS, device="cuda")).clone()
    torch.cuda.synchronize()
gl = sum("cudaGraphLaunch" in e.name() for e in prof.profiler.kineto_results.events())
assert gl > 0
_mark(f"5. reduce-overhead profiler ok (gl={gl})")

# 6. Direct bridge scan_launch inside manual torch.cuda.graph with record_stream=True
_mark("6. manual cudagraph bridge.scan_launch start")
from cubecl_torch.runtime import bridge
s_in = torch.arange(1, 1025, device="cuda", dtype=torch.int32)
s_out = torch.empty_like(s_in)
desc_direct = {
    "kind": "scan",
    "split_requested": False,
    "scalars": [],
    "buffers": [{"access": "read", "dtype": "int32"}, {"access": "write", "dtype": "int32"}],
    "ops": [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
        {
            "id": "s", "op": "scan", "args": ["x"], "dtypes": ["int32"], "output_ids": ["y"],
            "combine_lhs_ids": ["l"], "combine_rhs_ids": ["r"],
            "combine_ops": [{"id": "c", "op": "add", "args": ["l", "r"], "dtype": "int32", "semantic_dtype": "int32"}],
            "combine_out_ids": ["c"],
        },
        {"op": "store", "args": ["y"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
    ],
}
bridge.scan_launch(desc_direct, [s_in, s_out], [], 1, 1024, record_stream=True)
torch.cuda.synchronize()
assert torch.equal(s_out, s_in.cumsum(0, dtype=torch.int32))
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    bridge.scan_launch(desc_direct, [s_in, s_out], [], 1, 1024, record_stream=True)
s_in.fill_(2)
g.replay()
torch.cuda.synchronize()
assert torch.equal(s_out, s_in.cumsum(0, dtype=torch.int32))
_mark("6. manual cudagraph bridge.scan_launch ok")

# 7. Multi-device capture-check safety (when >= 2 GPUs are visible)
if torch.cuda.device_count() >= 2:
    _mark("7. multi-device check start")
    torch.cuda.set_device(0)
    x_d1 = torch.randint(-3, 4, (4, 128), device="cuda:1", dtype=torch.int32)
    torch._dynamo.reset()
    fn_d1 = torch.compile(lambda t: t.cumsum(dim=-1, dtype=torch.int32), backend=backend)
    assert torch.equal(fn_d1(x_d1), x_d1.cumsum(dim=-1, dtype=torch.int32))
    _mark("7. multi-device check ok")

assert not rec.accepted_events(), f"unexpected fallback events: {rec.accepted_events()}"
assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
print(json.dumps({"ok": True, "peak_delta_mib": round(peak_delta_mib, 3), "gl": gl}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True
    assert res["peak_delta_mib"] < 6.0
    assert res["gl"] > 0


def test_scan_write_safety_interleaved_views_and_multipass_gpu(tmp_path):
    """External Review 2 regressions (F01, F02, F04):
    - F01: BridgedScanKernel / BridgedSortKernel write-safety (writable injectivity,
      partial_write confinement, read_write index compatibility), ParsedScan ownership
      refusals (prologue stores, store-to-read, load-from-write, read_write mismatch),
      and public bridge.scan_launch / bridge.sort_launch runtime validation.
    - F02: 4-element offset-aware strided alias views allowing disjoint interleaved
      outputs with overlapping bounding boxes in static & dynamic BridgedScanKernel
      and bridge.scan_launch, plus non-zero offset span enforcement.
    - F04: Real CUDA hardware qualification of ScanMode::MultiPass (3-pass fallback)
      across ragged tails, multiple rows, long partial-prefix scans (num_tiles > 512),
      64-bit / non-commutative combine, fused masked_scatter epilogue, and CUDA graph replay."""
    code = """
import sys
import torch
from cubecl_torch.inductor.bridged import BridgedScanKernel, BridgedSortKernel
from cubecl_torch.runtime import bridge

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

dev = torch.device("cuda")

def _make_scan_desc(
    buffers,
    ops,
    *,
    outer={"op": "constant", "value": 4},
    extent={"op": "constant", "value": 16},
    scalars=(),
    split_requested=False,
    force_multipass=False,
):
    return {
        "kind": "scan",
        "split_requested": split_requested,
        "force_multipass": force_multipass,
        "outer": outer,
        "reduction_extent": extent,
        "scalars": list(scalars),
        "buffers": list(buffers),
        "ops": list(ops),
    }

# 1. F02: Disjoint interleaved outputs with overlapping bounding boxes (4-tuple views)
# Two outputs sharing one backing storage (4, 16, 2): out_a = base[:, :, 0], out_b = base[:, :, 1].
# Both have stride (32, 2), ptr_b = ptr_a + 4, so their 1D bounding boxes overlap!
interleaved_ops = [
    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "int32", "semantic_dtype": "int32",
     "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 16}]}, {"op": "reduction"}]}},
    {
        "id": "s", "op": "scan", "args": ["x"], "dtypes": ["int32"], "output_ids": ["y"],
        "combine_lhs_ids": ["l"], "combine_rhs_ids": ["r"],
        "combine_ops": [{"id": "c", "op": "add", "args": ["l", "r"], "dtype": "int32", "semantic_dtype": "int32"}],
        "combine_out_ids": ["c"],
    },
    {"op": "store", "args": ["y"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "iteration_scope": "reduction",
     "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 32}]}, {"op": "mul", "args": [{"op": "reduction"}, {"op": "constant", "value": 2}]}]}},
    {"op": "store", "args": ["x"], "buffer": 2, "dtype": "int32", "semantic_dtype": "int32", "iteration_scope": "reduction",
     "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 32}]}, {"op": "mul", "args": [{"op": "reduction"}, {"op": "constant", "value": 2}]}]}},
]
interleaved_static = _make_scan_desc(
    [
        {"access": "read", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 16}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 32}, {"op": "constant", "value": 2}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 32}, {"op": "constant", "value": 2}], "offset": {"op": "constant", "value": 0}},
    ],
    interleaved_ops,
)
x_il = torch.randint(-5, 6, (4, 16), device=dev, dtype=torch.int32)
base_il = torch.empty((4, 16, 2), device=dev, dtype=torch.int32)
out_a = base_il[:, :, 0]
out_b = base_il[:, :, 1]
# Static BridgedScanKernel:
k_il_static = BridgedScanKernel(interleaved_static, dev)
k_il_static((), x_il, out_a, out_b)
torch.cuda.synchronize()
assert torch.equal(out_a, x_il.cumsum(-1, dtype=torch.int32))
assert torch.equal(out_b, x_il)
# Truly overlapping output (out_a passed twice) MUST be refused:
try:
    k_il_static((), x_il, out_a, out_a)
    raise AssertionError("overlapping identical outputs must be refused")
except ValueError:
    pass

# Dynamic BridgedScanKernel with interleaved disjoint outputs:
interleaved_dyn = _make_scan_desc(
    [
        {"access": "read", "dtype": "int32", "size": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 16}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int32", "size": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 32}, {"op": "constant", "value": 2}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int32", "size": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 32}, {"op": "constant", "value": 2}], "offset": {"op": "constant", "value": 0}},
    ],
    interleaved_ops,
    outer={"op": "scalar", "slot": 0},
    scalars=[{"id": 0, "dtype": "int64", "positive": True}],
)
base_il.zero_()
k_il_dyn = BridgedScanKernel(interleaved_dyn, dev)
k_il_dyn((4,), x_il, out_a, out_b)
torch.cuda.synchronize()
assert torch.equal(out_a, x_il.cumsum(-1, dtype=torch.int32))
assert torch.equal(out_b, x_il)

# Direct bridge.scan_launch with interleaved disjoint outputs:
base_il.zero_()
bridge.scan_launch(interleaved_static, [x_il, out_a, out_b], [], 4, 16)
torch.cuda.synchronize()
assert torch.equal(out_a, x_il.cumsum(-1, dtype=torch.int32))
assert torch.equal(out_b, x_il)

# F02: Non-zero descriptor offset exceeding storage MUST be refused (offset-aware span!)
off_desc = _make_scan_desc(
    [
        {"access": "read", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 16}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 16}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 8}},
    ],
    [
        interleaved_ops[0],
        interleaved_ops[1],
        {"op": "store", "args": ["y"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "iteration_scope": "reduction",
         "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 16}]}, {"op": "reduction"}]}},
    ],
)
k_off = BridgedScanKernel(off_desc, dev)
tight_out = torch.empty((4, 16), device=dev, dtype=torch.int32)
try:
    k_off((), x_il, tight_out)
    raise AssertionError("offset-aware span exceeding storage must be refused")
except ValueError:
    pass

# 2. F01: Write-safety negative regressions (BridgedScanKernel, ParsedScan, bridge.scan_launch, BridgedSortKernel)
# 2a. Non-injective writable layout (broadcast stride=0 on size=4)
bcast_desc = _make_scan_desc(
    [
        {"access": "read", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 16}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 0}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
    ],
    [
        interleaved_ops[0],
        interleaved_ops[1],
        {"op": "store", "args": ["y"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "iteration_scope": "reduction", "index": {"op": "reduction"}},
    ],
)
bcast_out = torch.empty((1, 16), device=dev, dtype=torch.int32).expand(4, 16)
k_bcast = BridgedScanKernel(bcast_desc, dev)
for call_fn in (
    lambda: k_bcast((), x_il, bcast_out),
    lambda: bridge.scan_launch(bcast_desc, [x_il, bcast_out], [], 4, 16),
):
    try:
        call_fn()
        raise AssertionError("non-injective writable layout must be refused")
    except (ValueError, bridge.BridgeError):
        pass

# 2b. Unconfined partial_write store index (writes at linear*16 + reduction + 100)
pw_bad_desc = _make_scan_desc(
    [
        {"access": "read", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 16}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "partial_write": True, "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 16}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
    ],
    [
        interleaved_ops[0],
        interleaved_ops[1],
        {"op": "store", "args": ["y"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "iteration_scope": "reduction",
         "index": {"op": "add", "args": [{"op": "constant", "value": 100}, {"op": "reduction"}]}},
    ],
)
k_pw_bad = BridgedScanKernel(pw_bad_desc, dev)
for call_fn in (
    lambda: k_pw_bad((), x_il, tight_out),
    lambda: bridge.scan_launch(pw_bad_desc, [x_il, tight_out], [], 4, 16),
):
    try:
        call_fn()
        raise AssertionError("unconfined partial_write must be refused")
    except (ValueError, bridge.BridgeError):
        pass

# 2c. ParsedScan Rust ownership refusals: prologue store, store-to-read, load-from-write, read_write index mismatch
for label, bad_parsed in [
    (
        "prologue store",
        _make_scan_desc(
            [{"access": "read", "dtype": "int32"}, {"access": "write", "dtype": "int32"}],
            [
                interleaved_ops[0],
                {"op": "store", "args": ["x"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
                interleaved_ops[1],
                {"op": "store", "args": ["y"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
            ],
        ),
    ),
    (
        "store to read-only buffer",
        _make_scan_desc(
            [{"access": "read", "dtype": "int32"}, {"access": "write", "dtype": "int32"}],
            [
                interleaved_ops[0],
                interleaved_ops[1],
                {"op": "store", "args": ["y"], "buffer": 0, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
                {"op": "store", "args": ["y"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
            ],
        ),
    ),
    (
        "load from write-only buffer",
        _make_scan_desc(
            [{"access": "write", "dtype": "int32"}],
            [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
                interleaved_ops[1],
                {"op": "store", "args": ["y"], "buffer": 0, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
            ],
        ),
    ),
    (
        "read_write load/store index mismatch",
        _make_scan_desc(
            [{"access": "read_write", "dtype": "int32"}],
            [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
                interleaved_ops[1],
                {"op": "store", "args": ["y"], "buffer": 0, "dtype": "int32", "semantic_dtype": "int32",
                 "index": {"op": "add", "args": [{"op": "reduction"}, {"op": "constant", "value": 1}]}},
            ],
        ),
    ),
]:
    try:
        bridge.scan_workspace_words(dev, bad_parsed, 4, 16)
        raise AssertionError(f"ParsedScan must refuse {label}")
    except bridge.BridgeError:
        pass

# 2d. Public bridge.scan_launch rejects wrong dtype, input-output alias, and wrong buffer count
valid_min = _make_scan_desc(
    [{"access": "read", "dtype": "int32"}, {"access": "write", "dtype": "int32"}],
    [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
        interleaved_ops[1],
        {"op": "store", "args": ["y"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
    ],
)
for bad_call, why in [
    (lambda: bridge.scan_launch(valid_min, [x_il.float(), tight_out], [], 4, 16), "wrong dtype"),
    (lambda: bridge.scan_launch(valid_min, [x_il, x_il], [], 4, 16), "input-output alias"),
    (lambda: bridge.scan_launch(valid_min, [x_il], [], 4, 16), "wrong buffer count"),
]:
    try:
        bad_call()
        raise AssertionError(f"bridge.scan_launch must refuse {why}")
    except bridge.BridgeError:
        pass

# 2e. Variant check on BridgedSortKernel: disjoint interleaved outputs (4-tuple views) succeed
sort_il_desc = {
    "kind": "sort",
    "outer": {"op": "constant", "value": 4},
    "reduction_extent": {"op": "constant", "value": 16},
    "scalars": [],
    "buffers": [
        {"access": "read", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 16}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 32}, {"op": "constant", "value": 2}], "offset": {"op": "constant", "value": 0}},
        {"access": "write", "dtype": "int32", "size": [{"op": "constant", "value": 4}, {"op": "constant", "value": 16}], "stride": [{"op": "constant", "value": 32}, {"op": "constant", "value": 2}], "offset": {"op": "constant", "value": 0}},
    ],
    "ops": [
        {"id": "v", "op": "load", "args": [], "buffer": 0, "dtype": "int32", "semantic_dtype": "int32",
         "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 16}]}, {"op": "reduction"}]}},
        {"id": "i", "op": "index", "args": [], "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
        {"id": "s", "op": "sort", "args": ["v", "i"], "dtypes": ["int32", "int32"], "output_ids": ["sv", "si"], "stable": True, "descending": False},
        {"op": "store", "args": ["sv"], "buffer": 1, "dtype": "int32", "semantic_dtype": "int32", "iteration_scope": "reduction",
         "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 32}]}, {"op": "mul", "args": [{"op": "reduction"}, {"op": "constant", "value": 2}]}]}},
        {"op": "store", "args": ["si"], "buffer": 2, "dtype": "int32", "semantic_dtype": "int32", "iteration_scope": "reduction",
         "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 32}]}, {"op": "mul", "args": [{"op": "reduction"}, {"op": "constant", "value": 2}]}]}},
    ],
}
base_il.zero_()
k_sort_il = BridgedSortKernel(sort_il_desc, dev)
k_sort_il((), x_il, out_a, out_b)
torch.cuda.synchronize()
rv_il, ri_il = torch.sort(x_il, dim=-1, stable=True)
assert torch.equal(out_a, rv_il) and torch.equal(out_b, ri_il.to(torch.int32))

# 3. F04: Real CUDA GPU qualification of ScanMode::MultiPass (3-pass fallback)
# 3a. Multi-row + ragged tail (outer=7, extent=5003 -> 3 tiles with ragged tail) on i32 & i64
for dt_str, dt_t in (("int32", torch.int32), ("int64", torch.int64)):
    outer_mp, ext_mp = 7, 5003
    desc_mp = _make_scan_desc(
        [{"access": "read", "dtype": dt_str}, {"access": "write", "dtype": dt_str}],
        [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": dt_str, "semantic_dtype": dt_str,
             "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": ext_mp}]}, {"op": "reduction"}]}},
            {
                "id": "s", "op": "scan", "args": ["x"], "dtypes": [dt_str], "output_ids": ["y"],
                "combine_lhs_ids": ["l"], "combine_rhs_ids": ["r"],
                "combine_ops": [{"id": "c", "op": "add", "args": ["l", "r"], "dtype": dt_str, "semantic_dtype": dt_str}],
                "combine_out_ids": ["c"],
            },
            {"op": "store", "args": ["y"], "buffer": 1, "dtype": dt_str, "semantic_dtype": dt_str,
             "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": ext_mp}]}, {"op": "reduction"}]}},
        ],
        split_requested=True,
        force_multipass=True,
    )
    # MultiPass partials workspace = outer * ceil(5003 / 2048) = 7 * 3 = 21 u64 words!
    ws_mp = bridge.scan_workspace_words(dev, desc_mp, outer_mp, ext_mp)
    assert ws_mp == outer_mp * 3, (dt_str, ws_mp)
    x_mp = torch.randint(-4, 5, (outer_mp, ext_mp), device=dev, dtype=dt_t)
    y_mp = torch.empty_like(x_mp)
    bridge.scan_launch(desc_mp, [x_mp, y_mp], [], outer_mp, ext_mp)
    torch.cuda.synchronize()
    assert torch.equal(y_mp, x_mp.cumsum(-1, dtype=dt_t)), (dt_str, "MultiPass multi-row ragged")

# 3b. Long partial-prefix MultiPass scan: 1_050_013 elements -> ceil(1_050_013 / 2048) = 513 tiles > cube_dim_x=512
# Forces Pass 2 (multi_pass_scan_partials_kernel) to loop across multiple tiles with carry!
outer_long, ext_long = 2, 1_050_013
desc_mp_long = _make_scan_desc(
    [{"access": "read", "dtype": "int64"}, {"access": "write", "dtype": "int64"}],
    [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "int64", "semantic_dtype": "int64",
         "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": ext_long}]}, {"op": "reduction"}]}},
        {
            "id": "s", "op": "scan", "args": ["x"], "dtypes": ["int64"], "output_ids": ["y"],
            "combine_lhs_ids": ["l"], "combine_rhs_ids": ["r"],
            "combine_ops": [{"id": "c", "op": "add", "args": ["l", "r"], "dtype": "int64", "semantic_dtype": "int64"}],
            "combine_out_ids": ["c"],
        },
        {"op": "store", "args": ["y"], "buffer": 1, "dtype": "int64", "semantic_dtype": "int64",
         "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": ext_long}]}, {"op": "reduction"}]}},
    ],
    split_requested=True,
    force_multipass=True,
)
ws_long = bridge.scan_workspace_words(dev, desc_mp_long, outer_long, ext_long)
assert ws_long == outer_long * 513, ws_long
x_long = torch.randint(-3, 4, (outer_long, ext_long), device=dev, dtype=torch.int64)
y_long = torch.empty_like(x_long)
bridge.scan_launch(desc_mp_long, [x_long, y_long], [], outer_long, ext_long)
torch.cuda.synchronize()
assert torch.equal(y_long, x_long.cumsum(-1, dtype=torch.int64)), "MultiPass long >512 tiles"

# 3c. MultiPass with fused epilogue (masked_scatter-style lazy conditional load + carry_ids) + CUDA graph replay!
N_FMP = 17_321  # 9 tiles with ragged tail
base_fmp = torch.randn(N_FMP, device=dev, dtype=torch.float32)
mask_fmp = torch.rand(N_FMP, device=dev) > 0.45
src_fmp = torch.randn(int(mask_fmp.sum().item()) + 4, device=dev, dtype=torch.float32)
out_fmp = torch.empty_like(base_fmp)
desc_fmp = _make_scan_desc(
    [
        {"access": "read", "dtype": "bool"},
        {"access": "read", "dtype": "float32"},
        {"access": "read", "dtype": "float32"},
        {"access": "write", "dtype": "float32"},
    ],
    [
        {"id": "m", "op": "load", "args": [], "buffer": 0, "dtype": "bool", "semantic_dtype": "bool", "index": {"op": "reduction"}},
        {"id": "mi", "op": "cast", "args": ["m"], "dtype": "int64", "semantic_dtype": "int64"},
        {"id": "bv", "op": "load", "args": [], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
        {
            "id": "s", "op": "scan", "args": ["mi"], "dtypes": ["int64"], "output_ids": ["cs"],
            "combine_lhs_ids": ["l"], "combine_rhs_ids": ["r"],
            "combine_ops": [{"id": "c", "op": "add", "args": ["l", "r"], "dtype": "int64", "semantic_dtype": "int64"}],
            "combine_out_ids": ["c"],
        },
        {"id": "one", "op": "constant", "args": [], "value": 1, "dtype": "int64", "semantic_dtype": "int64"},
        {"id": "sidx", "op": "sub", "args": ["cs", "one"], "dtype": "int64", "semantic_dtype": "int64"},
        {
            "id": "sv", "op": "masked", "args": ["m"], "other": 0.0, "dtype": "float32", "semantic_dtype": "float32",
            "body": [
                {"id": "sl", "op": "load", "args": [], "buffer": 2, "dtype": "float32", "semantic_dtype": "float32",
                 "index": {"op": "value", "id": "sidx"}},
            ],
            "result": "sl",
        },
        {"id": "res", "op": "where", "args": ["m", "sv", "bv"], "dtype": "float32", "semantic_dtype": "float32"},
        {"op": "store", "args": ["res"], "buffer": 3, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
    ],
    split_requested=True,
    force_multipass=True,
)
bridge.scan_launch(desc_fmp, [mask_fmp, base_fmp, src_fmp, out_fmp], [], 1, N_FMP)
torch.cuda.synchronize()
assert torch.equal(out_fmp, base_fmp.masked_scatter(mask_fmp, src_fmp))

# Capture MultiPass fused epilogue into a CUDA graph and replay with updated inputs
g_mp = torch.cuda.CUDAGraph()
with torch.cuda.graph(g_mp):
    bridge.scan_launch(desc_fmp, [mask_fmp, base_fmp, src_fmp, out_fmp], [], 1, N_FMP)
for _ in range(3):
    base_fmp.copy_(torch.randn_like(base_fmp))
    g_mp.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_fmp, base_fmp.masked_scatter(mask_fmp, src_fmp))

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_fused_masked_scatter_insufficient_source_traps(tmp_path):
    """Verify fused SplitScan masked_scatter preserves device bounds trapping when
    source has fewer elements than mask.sum() (isolated subprocess)."""
    code = """
import torch
a = torch.zeros(4096, device="cuda", dtype=torch.float32)
m = torch.ones(4096, device="cuda", dtype=torch.bool)
s = torch.ones(10, device="cuda", dtype=torch.float32)
fn = torch.compile(lambda x, mask, src: x.masked_scatter(mask, src), backend=ci.compile_backend)
trapped = False
try:
    out = fn(a, m, s)
    torch.cuda.synchronize()
except RuntimeError as exc:
    trapped = True
assert trapped, "expected CUDA trap on insufficient masked_scatter source"
print(json.dumps({"trapped": True}))
"""
    res = run_python(code, tmp_path)
    assert res["trapped"] is True
