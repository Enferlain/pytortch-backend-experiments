"""End-to-end tests for ops.sort and BackendFeature.SORT (4x9.13 Checkpoint 3)."""

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_sort_dtypes_regimes_special_values_and_bwd(tmp_path):
    """Verify torch.sort across all dtypes, F04 ownership regimes (P<=32, P<=128, P<=512),
    pow2/non-pow2/empty/singleton/strided layouts, NaN/±0.0/±inf/ties, stable/descending,
    exact NaN payload & -0.0 sign-bit preservation, and backward gradients."""
    code = """
import sys
import torch
from cubecl_torch.inductor.fallback import FallbackRecorder

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

rec = FallbackRecorder()
backend = ci.configure_backend(fallback="graceful", provenance=rec)

# 1. Exact special values: distinct NaN payloads, -0.0 / +0.0, ±inf, ties, non-pow2
# Build edge tensors from raw bit patterns so Python float() never canonicalizes NaN payloads.
from cubecl_torch.runtime import bridge as _bridge

for dt, dt_str, int_dt, nan_a_bits, nan_b_bits in (
    (torch.float16, "float16", torch.int16, 0x7E12, 0x7E34),
    (torch.bfloat16, "bfloat16", torch.int16, 0x7FC1, 0x7FD2),
    (torch.float32, "float32", torch.int32, 0x7FC01234, 0x7FC05678),
    (torch.float64, "float64", torch.int64, 0x7FF8000000001234, 0x7FF8000000005678),
):
    edge = torch.tensor(
        [
            [3.0, -0.0, 0.0, +0.0, 3.0, 0.0, -5.0, 3.0, -0.0, float("inf"), -float("inf"), 1.0, 2.0],
            [0.0, 1.0, 1.0, 1.0, -0.0, +0.0, -0.0, 2.0, 0.0, -1.0, -1.0, 0.0, 5.0],
        ],
        device="cuda",
        dtype=dt,
    )
    edge_bits = edge.view(int_dt)
    edge_bits[0, 2] = nan_a_bits
    edge_bits[0, 5] = nan_b_bits
    edge_bits[1, 0] = nan_b_bits
    edge_bits[1, 8] = nan_a_bits
    for stable in (False, True):
        for descending in (False, True):
            torch._dynamo.reset()
            fn = torch.compile(
                lambda t, s=stable, d=descending: torch.sort(t, dim=-1, stable=s, descending=d),
                backend=backend,
            )
            gv, gi = fn(edge)
            rv, ri = torch.sort(edge, dim=-1, stable=stable, descending=descending)
            torch.testing.assert_close(gv, rv, equal_nan=True)
            if stable:
                assert torch.equal(gi, ri), (dt, stable, descending, gi, ri)
                expected_bits = torch.gather(edge.view(int_dt), -1, ri)
                got_bits = gv.view(int_dt)
                if dt in (torch.float16, torch.bfloat16):
                    # Inductor ops.load upcasts f16/bf16 via get_computation_dtype (matching Triton
                    # bit-for-bit): -0.0/+0.0 and all non-NaN bits match bitwise, NaNs stay NaN.
                    non_nan = ~torch.isnan(rv)
                    assert torch.equal(got_bits[non_nan], expected_bits[non_nan]), (dt, stable, descending)
                    assert torch.isnan(gv[~non_nan]).all(), (dt, stable, descending)
                else:
                    # Exact bitwise preservation of -0.0/+0.0 AND distinct NaN payloads!
                    assert torch.equal(got_bits, expected_bits), (dt, stable, descending)
    # Direct bridge path on f16/bf16 preserves raw NaN payloads & -0.0 sign bits bitwise too!
    if dt in (torch.float16, torch.bfloat16):
        out_v = torch.empty_like(edge)
        out_i = torch.empty(edge.shape, device="cuda", dtype=torch.int32)
        raw_desc = {
            "kind": "sort",
            "scalars": [],
            "buffers": [
                {"access": "read", "dtype": dt_str},
                {"access": "write", "dtype": dt_str},
                {"access": "write", "dtype": "int32"},
            ],
            "ops": [
                {"id": "v", "op": "load", "args": [], "buffer": 0, "dtype": dt_str, "semantic_dtype": dt_str,
                 "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 13}]}, {"op": "reduction"}]}},
                {"id": "idx", "op": "index", "args": [], "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
                {"id": "s", "op": "sort", "args": ["v", "idx"], "dtypes": [dt_str, "int32"], "output_ids": ["sv", "si"], "stable": True, "descending": False},
                {"op": "store", "args": ["sv"], "buffer": 1, "dtype": dt_str, "semantic_dtype": dt_str,
                 "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 13}]}, {"op": "reduction"}]}},
                {"op": "store", "args": ["si"], "buffer": 2, "dtype": "int32", "semantic_dtype": "int32",
                 "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 13}]}, {"op": "reduction"}]}},
            ],
        }
        _bridge.sort_launch(raw_desc, [edge, out_v, out_i], [], 2, 13)
        torch.cuda.synchronize()
        _, ri_raw = torch.sort(edge, dim=-1, stable=True, descending=False)
        expected_raw_bits = torch.gather(edge.view(int_dt), -1, ri_raw)
        assert torch.equal(out_v.view(int_dt), expected_raw_bits), (dt, "direct bridge NaN payload")
        assert torch.equal(out_i, ri_raw.to(torch.int32)), (dt, "direct bridge indices")

# 2. All dtypes & sizes across all three F04 regimes (P<=32, P<=128, P=256/512, empty, singleton, dim=0)
# plus descending=True and stable=False on non-f32 dtypes
for dt in (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
):
    for shape, dim in (((7,), 0), ((4, 32), -1), ((3, 100), -1), ((4, 512), -1), ((9, 5), 0), ((0, 8), -1), ((4, 0), -1), ((4, 1), -1)):
        if dt == torch.bool:
            x = torch.rand(shape, device="cuda") > 0.5
        elif dt.is_floating_point:
            x = (torch.randn(shape, device="cuda") * 2.0).to(dt)
        elif dt == torch.uint8:
            x = torch.randint(0, 20, shape, device="cuda", dtype=dt)
        else:
            x = torch.randint(-15, 16, shape, device="cuda", dtype=dt)
        torch._dynamo.reset()
        fn = torch.compile(lambda t, d=dim: torch.sort(t, dim=d, stable=True), backend=backend)
        gv, gi = fn(x)
        rv, ri = torch.sort(x, dim=dim, stable=True)
        assert torch.equal(gv, rv), (dt, shape, dim)
        assert torch.equal(gi, ri), (dt, shape, dim)
    # Also test descending=True and stable=False on non-f32 dtypes
    x_alt = (
        (torch.rand((4, 65), device="cuda") > 0.5)
        if dt == torch.bool
        else (torch.randn((4, 65), device="cuda") * 2.0).to(dt)
        if dt.is_floating_point
        else torch.randint(0, 20, (4, 65), device="cuda", dtype=dt)
        if dt == torch.uint8
        else torch.randint(-15, 16, (4, 65), device="cuda", dtype=dt)
    )
    for stable, desc in ((True, True), (False, True), (False, False)):
        torch._dynamo.reset()
        fn_alt = torch.compile(
            lambda t, s=stable, d=desc: torch.sort(t, dim=-1, stable=s, descending=d),
            backend=backend,
        )
        gv, gi = fn_alt(x_alt)
        rv, ri = torch.sort(x_alt, dim=-1, stable=stable, descending=desc)
        assert torch.equal(gv, rv), (dt, stable, desc)
        if stable:
            assert torch.equal(gi, ri), (dt, stable, desc)
        else:
            assert torch.equal(torch.gather(x_alt, -1, gi), gv), (dt, stable, desc)

# 2b. Fused prologue/epilogue sort exercising carry_ids (epilogue reads unsorted prologue value)
x_fuse = torch.randn(6, 96, device="cuda", dtype=torch.float32)
torch._dynamo.reset()
fn_fuse = torch.compile(
    lambda t: (lambda u: (torch.sort(u, dim=-1, stable=True).values + u, torch.sort(u, dim=-1, stable=True).indices))(t * 1.5 + 0.25),
    backend=backend,
)
fv, fi = fn_fuse(x_fuse)
u_ref = x_fuse * 1.5 + 0.25
rv_f, ri_f = torch.sort(u_ref, dim=-1, stable=True)
torch.testing.assert_close(fv, rv_f + u_ref, rtol=1e-5, atol=1e-5)
assert torch.equal(fi, ri_f)

# 3. Non-contiguous strided sort (transposed)
x_nc = torch.randn(130, 17, device="cuda").transpose(0, 1)
torch._dynamo.reset()
fn_nc = torch.compile(lambda t: torch.sort(t, dim=-1, stable=True, descending=True), backend=backend)
gv, gi = fn_nc(x_nc)
rv, ri = torch.sort(x_nc, dim=-1, stable=True, descending=True)
assert torch.equal(gv, rv) and torch.equal(gi, ri)

# 4. Forward + backward gradients through torch.sort
x_ref = torch.randn(8, 128, device="cuda", dtype=torch.float32, requires_grad=True)
x_got = x_ref.detach().clone().requires_grad_(True)
weights = torch.linspace(0.5, 2.0, 128, device="cuda")
torch._dynamo.reset()
fn_bwd = torch.compile(lambda t: (torch.sort(t, dim=-1, stable=True).values * weights).sum(), backend=backend)
loss_got = fn_bwd(x_got)
loss_got.backward()
loss_ref = (torch.sort(x_ref, dim=-1, stable=True).values * weights).sum()
loss_ref.backward()
torch.testing.assert_close(loss_got, loss_ref, rtol=1e-4, atol=1e-4)
torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-4, atol=1e-4)

assert not rec.accepted_events(), f"unexpected fallback events: {rec.accepted_events()}"
assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_sort_decomposed_ops_large_dynamic_cudagraph_and_fallbacks(tmp_path):
    """Verify decompose_sort_ops=True (topk, kthvalue, median, mode, large int32 sort up to 4096),
    dynamic shapes crossing blueprint regimes, CUDA graph capture (>=10 replays + manual
    bridge record_stream), and graceful fallback / refusal on oversized or masked sorts."""
    code = """
import sys
import torch
from torch._inductor import config
from torch.profiler import ProfilerActivity, profile
from cubecl_torch.inductor.fallback import FallbackRecorder
from cubecl_torch.runtime import bridge

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

rec = FallbackRecorder()
backend = ci.configure_backend(fallback="graceful", provenance=rec)

# 1. decompose_sort_ops=True: topk (fwd+bwd), kthvalue, median, mode, large int32 sort (3000 & opt-in 8192)
with config.patch({"triton.decompose_sort_ops": True}):
    # Unique per-row float values so topk/kthvalue/median indices are uniquely defined!
    x256 = (torch.arange(8 * 256, device="cuda", dtype=torch.float32).reshape(8, 256) * 0.001 + torch.randn(8, 256, device="cuda") * 10.0)
    for name, op in [
        ("topk_desc", lambda t: torch.topk(t, 16, dim=-1, largest=True, sorted=True)),
        ("topk_asc", lambda t: torch.topk(t, 12, dim=-1, largest=False, sorted=True)),
        ("kthvalue", lambda t: torch.kthvalue(t, 17, dim=-1)),
        ("median", lambda t: torch.median(t, dim=-1)),
    ]:
        torch._dynamo.reset()
        cfn = torch.compile(op, backend=backend)
        g = cfn(x256)
        r = op(x256)
        torch.testing.assert_close(g.values, r.values)
        assert torch.equal(g.indices, r.indices), (name, g.indices, r.indices)

    # mode on integer values: verify unique-mode exact match + tied-mode max-frequency validity
    x_mode = torch.randint(0, 8, (6, 64), device="cuda", dtype=torch.int32)
    x_mode[0, :20] = 5  # guaranteed unique mode in row 0
    torch._dynamo.reset()
    cfn_mode = torch.compile(lambda t: torch.mode(t, dim=-1), backend=backend)
    gm = cfn_mode(x_mode)
    rm = torch.mode(x_mode, dim=-1)
    assert gm.values[0].item() == rm.values[0].item() == 5
    got_counts = (x_mode == gm.values.unsqueeze(-1)).sum(dim=-1)
    ref_counts = (x_mode == rm.values.unsqueeze(-1)).sum(dim=-1)
    assert torch.equal(got_counts, ref_counts), (got_counts, ref_counts)
    gathered_mode = torch.gather(x_mode, -1, gm.indices.unsqueeze(-1)).squeeze(-1)
    assert torch.equal(gathered_mode, gm.values)

    # Backward through topk
    xt_ref = torch.randn(4, 128, device="cuda", requires_grad=True)
    xt_got = xt_ref.detach().clone().requires_grad_(True)
    torch._dynamo.reset()
    cfn_tb = torch.compile(lambda t: torch.topk(t, 10, dim=-1).values.sum(), backend=backend)
    lt_g = cfn_tb(xt_got)
    lt_g.backward()
    lt_r = torch.topk(xt_ref, 10, dim=-1).values.sum()
    lt_r.backward()
    torch.testing.assert_close(lt_g, lt_r, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(xt_got.grad, xt_ref.grad, rtol=1e-4, atol=1e-4)

    # Large sorts: 3000 -> P=4096 and opt-in smem 8192 (72 KB on Ampere)
    for large_n in (3000, 8192):
        x_lg = torch.randn(2, large_n, device="cuda", dtype=torch.float32)
        torch._dynamo.reset()
        cfn_lg = torch.compile(lambda t: torch.sort(t, dim=-1, stable=True), backend=backend)
        gv_lg, gi_lg = cfn_lg(x_lg)
        rv_lg, ri_lg = torch.sort(x_lg, dim=-1, stable=True)
        assert torch.equal(gv_lg, rv_lg) and torch.equal(gi_lg, ri_lg), large_n

# 2. Dynamic shapes crossing padded_extent blueprint regimes (P=16 -> 64 -> 256 -> 512)
# plus same-padded_extent reuse (P=64: 50 and 60) and cold-prepare refusal inside CUDA graph capture
torch._dynamo.reset()
dyn_fn = torch.compile(lambda t: torch.sort(t, dim=-1, stable=True), backend=backend)
for idx_d, shape in enumerate(((4, 13), (6, 50), (5, 60), (3, 200), (2, 512))):
    xd = torch.randn(shape, device="cuda", dtype=torch.float32)
    if idx_d == 0:
        torch._dynamo.mark_dynamic(xd, 0)
        torch._dynamo.mark_dynamic(xd, 1, min=2, max=512)
    gv, gi = dyn_fn(xd)
    rv, ri = torch.sort(xd, dim=-1, stable=True)
    assert torch.equal(gv, rv) and torch.equal(gi, ri), shape

# Cold-prepare refusal inside manual CUDA graph capture for unseen padded_extent regime (P=128)
torch._dynamo.reset()
cg_dyn_fn = torch.compile(lambda t: torch.sort(t, dim=-1, stable=True), backend=backend)
xd_warm = torch.randn(4, 13, device="cuda", dtype=torch.float32)
torch._dynamo.mark_dynamic(xd_warm, 0)
torch._dynamo.mark_dynamic(xd_warm, 1, min=2, max=512)
_ = cg_dyn_fn(xd_warm)
torch.cuda.synchronize()
xd_cold = torch.randn(4, 100, device="cuda", dtype=torch.float32)
g_cold = torch.cuda.CUDAGraph()
refused_cold = False
try:
    with torch.cuda.graph(g_cold):
        _ = cg_dyn_fn(xd_cold)
except RuntimeError as exc:
    refused_cold = "capture" in str(exc).lower()
assert refused_cold, "cold BridgedSortKernel prepare inside CUDA graph capture must raise"

# 3. CUDA graph capture: mode="reduce-overhead" with >= 10 replays
torch._dynamo.reset()
cg_fn = torch.compile(lambda t: torch.sort(t, dim=-1, stable=True), backend=ci.compile_backend, mode="reduce-overhead")
for rep in range(12):
    xi = torch.randn(32, 256, device="cuda", dtype=torch.float32)
    gv, gi = cg_fn(xi)
    gv, gi = gv.clone(), gi.clone()
    rv, ri = torch.sort(xi, dim=-1, stable=True)
    assert torch.equal(gv, rv) and torch.equal(gi, ri), f"replay {rep} mismatch"
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    _ = cg_fn(torch.randn(32, 256, device="cuda", dtype=torch.float32))
    torch.cuda.synchronize()
gl = sum("cudaGraphLaunch" in e.name() for e in prof.profiler.kineto_results.events())
assert gl > 0

# 4. Direct bridge sort_launch inside manual torch.cuda.graph with record_stream=True
s_in = torch.randn(4, 128, device="cuda", dtype=torch.float32)
s_out_v = torch.empty_like(s_in)
s_out_i = torch.empty((4, 128), device="cuda", dtype=torch.int32)
desc_direct = {
    "kind": "sort",
    "scalars": [],
    "buffers": [
        {"access": "read", "dtype": "float32"},
        {"access": "write", "dtype": "float32"},
        {"access": "write", "dtype": "int32"},
    ],
    "ops": [
        {"id": "v", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32",
         "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 128}]}, {"op": "reduction"}]}},
        {"id": "idx", "op": "index", "args": [], "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
        {"id": "s", "op": "sort", "args": ["v", "idx"], "dtypes": ["float32", "int32"], "output_ids": ["sv", "si"], "stable": True, "descending": False},
        {"op": "store", "args": ["sv"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32",
         "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 128}]}, {"op": "reduction"}]}},
        {"op": "store", "args": ["si"], "buffer": 2, "dtype": "int32", "semantic_dtype": "int32",
         "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": 128}]}, {"op": "reduction"}]}},
    ],
}
bridge.sort_launch(desc_direct, [s_in, s_out_v, s_out_i], [], 4, 128, record_stream=True)
torch.cuda.synchronize()
rv, ri = torch.sort(s_in, dim=-1, stable=True)
assert torch.equal(s_out_v, rv) and torch.equal(s_out_i, ri.to(torch.int32))
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    bridge.sort_launch(desc_direct, [s_in, s_out_v, s_out_i], [], 4, 128, record_stream=True)
s_in.copy_(torch.randn_like(s_in))
g.replay()
torch.cuda.synchronize()
rv2, ri2 = torch.sort(s_in, dim=-1, stable=True)
assert torch.equal(s_out_v, rv2) and torch.equal(s_out_i, ri2.to(torch.int32))

assert not rec.accepted_events(), f"unexpected fallback events: {rec.accepted_events()}"

# 5. Oversized sorts exceeding opt-in shared memory cleanly fall back in graceful mode and refuse in strict mode
rec_fb = FallbackRecorder()
backend_fb = ci.configure_backend(fallback="graceful", provenance=rec_fb)
backend_strict = ci.configure_backend(fallback="strict")
with config.patch({"triton.decompose_sort_ops": True}):
    # (2, 16384) f32+i32 requires 144 KB > 99 KB opt-in; (2, 8192) f64+i32 requires 104 KB > 99 KB opt-in
    for shape, dt in (((2, 16384), torch.float32), ((2, 8192), torch.float64)):
        x_big = torch.randn(shape, device="cuda", dtype=dt)
        torch._dynamo.reset()
        fn_fb = torch.compile(lambda t: torch.sort(t, dim=-1, stable=True), backend=backend_fb)
        gv, gi = fn_fb(x_big)
        rv, ri = torch.sort(x_big, dim=-1, stable=True)
        assert torch.equal(gv, rv) and torch.equal(gi, ri)
    # Strict mode must refuse oversized sort
    x_strict = torch.randn((2, 16384), device="cuda", dtype=torch.float32)
    torch._dynamo.reset()
    refused_strict = False
    try:
        fn_strict = torch.compile(lambda t: torch.sort(t, dim=-1, stable=True), backend=backend_strict)
        _ = fn_strict(x_strict)
    except Exception:
        refused_strict = True
    assert refused_strict, "strict mode must refuse oversized sort"
assert len(rec_fb.accepted_events()) >= 2, "expected graceful fallback on oversized sorts"

# 5b. F02: Dynamic transitions across hardware/dtype shared-memory boundary
# Resource-aware ShapeEnv upper-bound guards (<= 8192 for f32+i32, <= 4096 for
# f64+i32 on Ampere) ensure crossing the boundary under dynamic=True / mark_dynamic
# triggers clean Dynamo guard-miss + recompilation + graceful fallback (or compile-time
# refusal in strict mode) rather than a runtime BridgeError!
rec_dyn_bd = FallbackRecorder()
backend_dyn_bd = ci.configure_backend(fallback="graceful", provenance=rec_dyn_bd)
with config.patch({"triton.decompose_sort_ops": True}):
    for dt_bd, in_bounds_sizes, over_size in (
        (torch.float32, (256, 4096), 10000),
        (torch.float64, (256, 2048), 6000),
    ):
        fb_before_bd = len(rec_dyn_bd.accepted_events())
        torch._dynamo.reset()
        fn_dyn_bd = torch.compile(
            lambda t: torch.sort(t, dim=-1, stable=True),
            backend=backend_dyn_bd,
            dynamic=True,
        )
        for sz in in_bounds_sizes:
            x_bd = torch.randn((2, sz), device="cuda", dtype=dt_bd)
            gv_bd, gi_bd = fn_dyn_bd(x_bd)
            rv_bd, ri_bd = torch.sort(x_bd, dim=-1, stable=True)
            assert torch.equal(gv_bd, rv_bd) and torch.equal(gi_bd, ri_bd), (dt_bd, sz)
        # In-bounds dynamic calls must run on CubeCL with zero fallbacks:
        assert len(rec_dyn_bd.accepted_events()) == fb_before_bd, (dt_bd, "unexpected fallback in bounds")
        # Crossing the hardware/dtype shared-memory boundary must NOT raise BridgeError;
        # it must guard-miss, recompile, and gracefully fall back with exact outputs!
        x_over = torch.randn((2, over_size), device="cuda", dtype=dt_bd)
        gv_ov, gi_ov = fn_dyn_bd(x_over)
        rv_ov, ri_ov = torch.sort(x_over, dim=-1, stable=True)
        assert torch.equal(gv_ov, rv_ov) and torch.equal(gi_ov, ri_ov), (dt_bd, over_size)
        assert len(rec_dyn_bd.accepted_events()) > fb_before_bd, (dt_bd, "expected graceful fallback past boundary")

    # Strict mode crossing the boundary must refuse at recompile time, not BridgeError!
    torch._dynamo.reset()
    fn_dyn_strict = torch.compile(
        lambda t: torch.sort(t, dim=-1, stable=True),
        backend=backend_strict,
        dynamic=True,
    )
    x_st_ok = torch.randn((2, 256), device="cuda", dtype=torch.float32)
    _ = fn_dyn_strict(x_st_ok)
    x_st_over = torch.randn((2, 10000), device="cuda", dtype=torch.float32)
    strict_over_err = None
    try:
        _ = fn_dyn_strict(x_st_over)
    except Exception as exc:
        strict_over_err = exc
    assert strict_over_err is not None, "strict mode must refuse crossing sort smem boundary"
    assert not isinstance(strict_over_err, bridge.BridgeError), (
        f"expected compile-time refusal, got runtime BridgeError: {strict_over_err}"
    )

    # Bounded mark_dynamic within hardware/dtype max (<= 8192 f32, <= 4096 f64) compiles cleanly:
    for dt_b, max_b, test_sz in ((torch.float32, 8192, 4096), (torch.float64, 4096, 2048)):
        torch._dynamo.reset()
        fn_mb = torch.compile(lambda t: torch.sort(t, dim=-1, stable=True), backend=backend)
        x_m0 = torch.randn((2, 256), device="cuda", dtype=dt_b)
        torch._dynamo.mark_dynamic(x_m0, 1, min=2, max=max_b)
        gv0, gi0 = fn_mb(x_m0)
        rv0, ri0 = torch.sort(x_m0, dim=-1, stable=True)
        assert torch.equal(gv0, rv0) and torch.equal(gi0, ri0)
        x_m1 = torch.randn((2, test_sz), device="cuda", dtype=dt_b)
        gv1, gi1 = fn_mb(x_m1)
        rv1, ri1 = torch.sort(x_m1, dim=-1, stable=True)
        assert torch.equal(gv1, rv1) and torch.equal(gi1, ri1)

# 5c. F01: Direct bridge.sort_launch & ParsedSort write-safety negative regressions
for bad_call, why in [
    (lambda: bridge.sort_launch(desc_direct, [s_in.double(), s_out_v, s_out_i], [], 4, 128), "wrong dtype"),
    (lambda: bridge.sort_launch(desc_direct, [s_in, s_in, s_out_i], [], 4, 128), "input-output alias"),
    (lambda: bridge.sort_launch(desc_direct, [s_in, torch.empty((1, 128), device="cuda").expand(4, 128), s_out_i], [], 4, 128), "non-injective broadcast output"),
    (lambda: bridge.sort_launch(desc_direct, [s_in, s_out_v], [], 4, 128), "wrong buffer count"),
]:
    try:
        bad_call()
        raise AssertionError(f"bridge.sort_launch must refuse {why}")
    except bridge.BridgeError:
        pass

for bad_own_desc, label in [
    (
        {
            **desc_direct,
            "ops": [
                desc_direct["ops"][0],
                {"op": "store", "args": ["v"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
                *desc_direct["ops"][1:],
            ],
        },
        "prologue store",
    ),
    (
        {
            **desc_direct,
            "ops": [
                *desc_direct["ops"],
                {"op": "store", "args": ["sv"], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
            ],
        },
        "store to read-only buffer",
    ),
]:
    try:
        bridge.sort_check(s_in.device, bad_own_desc, 4, 128)
        raise AssertionError(f"ParsedSort must refuse {label}")
    except bridge.BridgeError:
        pass

# 6. Bridge refuses ops.sort / disallowed ops nested inside masked subblock and unsupported dtypes
for bad_desc, label in [
    (
        {
            "kind": "sort",
            "scalars": [],
            "buffers": [{"access": "read", "dtype": "float32"}, {"access": "write", "dtype": "float32"}],
            "ops": [
                {"id": "m", "op": "constant", "args": [], "value": True, "dtype": "bool", "semantic_dtype": "bool"},
                {"id": "blk", "op": "masked", "mask": "m", "body": [
                    {"id": "s", "op": "sort", "args": ["v", "i"], "dtypes": ["float32", "int32"], "output_ids": ["sv", "si"], "stable": True, "descending": False}
                ], "other": 0.0, "dtype": "float32", "semantic_dtype": "float32"},
                {"op": "store", "args": ["blk"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
            ],
        },
        "nested sort inside masked",
    ),
    (
        {
            "kind": "sort",
            "scalars": [],
            "buffers": [{"access": "read", "dtype": "float32"}, {"access": "write", "dtype": "float32"}],
            "ops": [
                {"id": "m", "op": "constant", "args": [], "value": True, "dtype": "bool", "semantic_dtype": "bool"},
                {"id": "blk", "op": "masked", "mask": "m", "body": [
                    {"id": "r", "op": "rand", "args": [], "seed": 1, "offset": {"op": "reduction"}, "dtype": "float32", "semantic_dtype": "float32"}
                ], "other": 0.0, "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "i", "op": "index", "args": [], "dtype": "int32", "semantic_dtype": "int32", "index": {"op": "reduction"}},
                {"id": "s", "op": "sort", "args": ["blk", "i"], "dtypes": ["float32", "int32"], "output_ids": ["sv", "si"], "stable": True, "descending": False},
                {"op": "store", "args": ["sv"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
            ],
        },
        "nested rand inside masked",
    ),
]:
    refused = False
    try:
        bridge.sort_check(s_in.device, bad_desc, 1, 32)
    except bridge.BridgeError:
        refused = True
    assert refused, f"{label} must be refused"

# 7. Inductor CubeCLKernel.sort refuses ops.sort when _masked_depth > 0
from cubecl_torch.inductor.codegen import CubeCLKernel, UnsupportedCubeCL

refused_inductor_masked = False
k_dummy = object.__new__(CubeCLKernel)
k_dummy._masked_depth = 1
k_dummy.inside_reduction = True
k_dummy._has_scan = False
try:
    k_dummy.sort((torch.float32, torch.int32), (None, None), True, False)
except UnsupportedCubeCL:
    refused_inductor_masked = True
assert refused_inductor_masked, "CubeCLKernel.sort inside ops.masked must raise UnsupportedCubeCL"

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
print(json.dumps({"ok": True, "gl": gl, "fb": len(rec_fb.accepted_events())}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True
    assert res["gl"] > 0
    assert res["fb"] >= 2
