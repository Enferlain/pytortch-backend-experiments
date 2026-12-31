"""End-to-end CUDA graph capture and mode='reduce-overhead' contract tests (4z8.10)."""

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_reduce_overhead_modes_options_reset_and_kernels(tmp_path):
    """Verify mode='reduce-overhead', options={'triton.cudagraphs': True},
    config.patch({'triton.cudagraphs': True}), unsupported mode/option rejection,
    configure_backend / compile_backend.reset(), real cudaGraphLaunch replay across
    pointwise/reduction/online-softmax/dynamic shapes, and GIL=off / triton-absent."""
    code = """
import sys
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile
from torch._inductor import config as ind_config

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

# 1. configure_backend equality, validation, and reset hook.
b1 = ci.configure_backend(tuning="first_use", fallback="strict")
b2 = ci.configure_backend(tuning="first_use", fallback="strict")
b3 = ci.configure_backend(tuning="baseline", fallback="strict")
assert b1 == b2 and b1 != b3
assert hasattr(ci.compile_backend, "reset") and hasattr(b1, "reset")

# Unsupported modes, options, types, and conflicts raise explicit errors.
x_small = torch.randn(64, device="cuda")

def expect_error(fn, exc_cls, substr):
    try:
        fn()
        raise AssertionError(f"expected {exc_cls.__name__} matching {substr!r}")
    except Exception as err:
        cur = err
        found = False
        while cur is not None:
            if isinstance(cur, exc_cls) and substr in str(cur):
                found = True
                break
            cur = getattr(cur, "inner_exception", None) or cur.__cause__
        assert found, f"got {type(err).__name__}: {err}"

# max-autotune modes and options are supported by CubeCL (4x9.14); unsupported
# modes and options continue to raise UnsupportedPolicyContract.
assert torch.equal(
    torch.compile(lambda t: t + 1, backend=ci.compile_backend, mode="max-autotune")(x_small),
    x_small + 1,
)
assert torch.equal(
    torch.compile(lambda t: t + 1, backend=ci.compile_backend, mode="max-autotune-no-cudagraphs")(x_small),
    x_small + 1,
)
assert torch.equal(
    torch.compile(lambda t: t + 1, backend=ci.compile_backend, options={"max_autotune": True})(x_small),
    x_small + 1,
)
assert torch.equal(
    torch.compile(lambda t: t + 1, backend=ci.compile_backend, options={"max_autotune_gemm": True})(x_small),
    x_small + 1,
)
expect_error(
    lambda: torch.compile(lambda t: t + 1, backend=ci.compile_backend, mode="unsupported-mode")(x_small),
    ci.UnsupportedPolicyContract,
    "unsupported-mode",
)
expect_error(
    lambda: torch.compile(lambda t: t + 1, backend=ci.compile_backend, options={"max_autotune_pointwise": True})(x_small),
    ci.UnsupportedPolicyContract,
    "max_autotune_pointwise",
)
expect_error(
    lambda: torch.compile(lambda t: t + 1, backend=ci.compile_backend, options={"combo_kernels": True})(x_small),
    ci.UnsupportedPolicyContract,
    "combo_kernels",
)
expect_error(
    lambda: torch.compile(lambda t: t + 1, backend=ci.compile_backend, options={"no_such_option": True})(x_small),
    ValueError,
    "no_such_option",
)
expect_error(
    lambda: torch.compile(lambda t: t + 1, backend=ci.compile_backend, options={"triton.cudagraphs": "yes"})(x_small),
    ValueError,
    "bool",
)
expect_error(
    lambda: torch.compile(
        lambda t: t + 1,
        backend=ci.compile_backend,
        options={"triton.cudagraph_dynamic_shape_warn_limit": True},
    )(x_small),
    ValueError,
    "int or None",
)
expect_error(
    lambda: torch.compile(
        lambda t: t + 1,
        backend=ci.compile_backend,
        options={"triton.cudagraph_capture_sizes": [1, 2]},
    )(x_small),
    ValueError,
    "tuple",
)
expect_error(
    lambda: torch.compile(
        lambda t: t + 1,
        backend=ci.compile_backend,
        options={"triton.cudagraph_capture_sizes": ((),)},
    )(x_small),
    ValueError,
    "tuple",
)
expect_error(
    lambda: torch.compile(
        lambda t: t + 1,
        backend=ci.compile_backend,
        options={"triton.cudagraph_capture_sizes": (True,)},
    )(x_small),
    ValueError,
    "tuple",
)
expect_error(
    lambda: ci.configure_backend(mode="reduce-overhead", options={"triton.cudagraphs": True}),
    ValueError,
    "both",
)
expect_error(
    lambda: torch.compile(
        lambda t: t + 1,
        backend=ci.configure_backend(mode="reduce-overhead"),
        mode="reduce-overhead",
    )(x_small),
    ValueError,
    "both",
)

def count_graph_launches(fn, *args):
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        out = fn(*args)
        torch.cuda.synchronize()
    events = prof.profiler.kineto_results.events()
    return sum("cudaGraphLaunch" in e.name() for e in events), out

# 2. mode="reduce-overhead" across pointwise, LayerNorm, softmax, log_softmax.
def workload(x, w, b):
    h = F.layer_norm(x, (x.shape[-1],), w, b)
    s = F.softmax(h * 1.5, dim=-1)
    ls = F.log_softmax(h, dim=-1)
    return s.sum(dim=-1) + ls.mean(dim=-1)

torch._dynamo.reset()
compiled = torch.compile(workload, backend=ci.compile_backend, mode="reduce-overhead")
w = torch.randn(512, device="cuda")
b = torch.randn(512, device="cuda")
x = torch.randn(32, 512, device="cuda")
# Warmup (call 1) + record (call 2) + replay (call 3+).
for i in range(3):
    x_i = torch.randn(32, 512, device="cuda") + float(i)
    got = compiled(x_i, w, b).clone()
    ref = workload(x_i, w, b)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

gl_ro, out_ro = count_graph_launches(compiled, x, w, b)
torch.testing.assert_close(out_ro.clone(), workload(x, w, b), rtol=1e-4, atol=1e-4)

# 3. options={"triton.cudagraphs": True} with streaming online softmax (D=4096).
torch._dynamo.reset()
opt_fn = torch.compile(
    lambda t: F.softmax(t, dim=-1),
    backend=ci.configure_backend(tuning="first_use"),
    options={"triton.cudagraphs": True},
)
xs = torch.randn(16, 4096, device="cuda")
for _ in range(3):
    ys = opt_fn(xs).clone()
    torch.testing.assert_close(ys, F.softmax(xs, dim=-1), rtol=1e-5, atol=1e-5)
gl_opt, out_opt = count_graph_launches(opt_fn, xs)
torch.testing.assert_close(out_opt.clone(), F.softmax(xs, dim=-1), rtol=1e-5, atol=1e-5)

# 4. config.patch({"triton.cudagraphs": True}) honored when mode/options omitted,
# and explicit options={"triton.cudagraphs": False} overrides it; hyphenated
# option keys and valid cudagraph_capture_sizes tuples are accepted.
torch._dynamo.reset()
with ind_config.patch({"triton.cudagraphs": True}):
    cfg_fn = torch.compile(lambda t: (t * 2.0 + 1.0).sum(dim=-1), backend=ci.compile_backend)
    xc = torch.randn(16, 256, device="cuda")
    for _ in range(3):
        yc = cfg_fn(xc).clone()
        torch.testing.assert_close(yc, (xc * 2.0 + 1.0).sum(dim=-1), rtol=1e-4, atol=1e-4)
    gl_cfg, _ = count_graph_launches(cfg_fn, xc)

    # Explicit options={"triton.cudagraphs": False} overrides active config.patch.
    torch._dynamo.reset()
    no_cg_fn = torch.compile(
        lambda t: (t * 2.0 + 1.0).sum(dim=-1),
        backend=ci.compile_backend,
        options={"triton.cudagraphs": False, "triton.cudagraph-trees": True, "triton.cudagraph_capture_sizes": (16, (16, 256))},
    )
    for _ in range(3):
        torch.testing.assert_close(no_cg_fn(xc), (xc * 2.0 + 1.0).sum(dim=-1), rtol=1e-4, atol=1e-4)
    gl_override_off, _ = count_graph_launches(no_cg_fn, xc)
    assert gl_override_off == 0

# 5. Dynamic shapes under mode="reduce-overhead" (two size buckets, both captured).
torch._dynamo.reset()
dyn_fn = torch.compile(
    lambda t: F.softmax(t, dim=-1),
    backend=ci.compile_backend,
    mode="reduce-overhead",
    dynamic=True,
)
gl_dyn_shapes = []
for shape in ((8, 128), (16, 256)):
    td = torch.randn(shape, device="cuda")
    for _ in range(3):
        yd = dyn_fn(td).clone()
        torch.testing.assert_close(yd, F.softmax(td, dim=-1), rtol=1e-5, atol=1e-5)
    gl_s, _ = count_graph_launches(dyn_fn, td)
    gl_dyn_shapes.append(gl_s)
gl_dyn = min(gl_dyn_shapes)

# 6. torch._dynamo.reset() invokes compile_backend.reset() / ConfiguredBackend.reset()
# and clears the active cudagraph_trees manager.
from torch._inductor import cudagraph_trees as _cgt

assert _cgt.get_manager(0, create_if_none_exists=False) is not None
torch._dynamo.reset()
assert _cgt.get_manager(0, create_if_none_exists=False) is None
after_reset_fn = torch.compile(
    lambda t: torch.sin(t) + 1.0,
    backend=ci.configure_backend(),
    mode="reduce-overhead",
)
xr = torch.randn(1024, device="cuda")
for _ in range(3):
    yr = after_reset_fn(xr).clone()
    torch.testing.assert_close(yr, torch.sin(xr) + 1.0, rtol=1e-5, atol=1e-5)
gl_reset, _ = count_graph_launches(after_reset_fn, xr)
assert _cgt.get_manager(0, create_if_none_exists=False) is not None
torch._dynamo.reset()
assert _cgt.get_manager(0, create_if_none_exists=False) is None

# 7. Concurrent GIL-free _info_entry allocations across two threads/kernels on the
# same device do not collide on _metadata_pool's beginAllocateToPool scope.
import threading
from concurrent.futures import ThreadPoolExecutor

b_base = ci.configure_backend(tuning="baseline")
fn_t1 = torch.compile(lambda t: torch.sin(t) + 3.0, backend=b_base, dynamic=True)
fn_t2 = torch.compile(lambda t: torch.cos(t) - 3.0, backend=b_base, dynamic=True)
_ = fn_t1(torch.randn(16, device="cuda"))
_ = fn_t2(torch.randn(16, device="cuda"))
barrier = threading.Barrier(2)

def worker(fn, base):
    barrier.wait()
    for sz in range(base, base + 24):
        t = torch.randn(sz, device="cuda")
        _ = fn(t)

with ThreadPoolExecutor(max_workers=2) as pool_ex:
    f_a = pool_ex.submit(worker, fn_t1, 100)
    f_b = pool_ex.submit(worker, fn_t2, 200)
    f_a.result()
    f_b.result()

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
print(json.dumps({
    "gl_ro": gl_ro,
    "gl_opt": gl_opt,
    "gl_cfg": gl_cfg,
    "gl_dyn": gl_dyn,
    "gl_reset": gl_reset,
}))
"""
    res = run_python(code, tmp_path)
    assert res["gl_ro"] > 0
    assert res["gl_opt"] > 0
    assert res["gl_cfg"] > 0
    assert res["gl_dyn"] > 0
    assert res["gl_reset"] > 0


def test_manual_capture_cold_boundaries_policy_and_interleaved_graphs(tmp_path):
    """F01 & F02: Test all three cold boundaries:
    (1) first Dynamo/AOT/Inductor compile inside active capture refused upfront,
    (2) policy-preserving cold selection bypass without polluting _selections
        (including long float32 sum > 4096 choosing shared_tree_compensated),
    (3) interleaved two-graph manual replay with zero cross-talk."""
    code = """
import torch
import torch.nn.functional as F
from cubecl_torch.inductor import diagnostics, kernels, tuning
from cubecl_torch.runtime import trace as rt_trace

# 1. Boundary 1: Cold compilation inside active manual capture refused upfront
# (both via torch.compile / Dynamo and via direct compile_backend invocation).
torch._dynamo.reset()
cold_fn = torch.compile(lambda t: t * 2.0 + 1.0, backend=ci.compile_backend)
x0 = torch.randn(256, device="cuda")
cap = torch.cuda.Stream()
cap.wait_stream(torch.cuda.current_stream())
g_bad = torch.cuda.CUDAGraph()
cold_compile_err = ""
try:
    with torch.cuda.graph(g_bad, stream=cap):
        cold_fn(x0)
except Exception as err:
    cold_compile_err = str(err)
assert "CUDA graph capture" in cold_compile_err, cold_compile_err

gm_direct = torch.fx.symbolic_trace(lambda t: t * 2.0 + 1.0)
g_bad2 = torch.cuda.CUDAGraph()
direct_compile_err = ""
try:
    with torch.cuda.graph(g_bad2, stream=cap):
        ci.compile_backend(gm_direct, [x0])
except Exception as err:
    direct_compile_err = str(err)
assert "active CUDA graph capture" in direct_compile_err, direct_compile_err

# 1b. Boundary 1 (lazy AOT backward): forward compiled outside capture, then
# FIRST lazy backward invoked inside manual capture must be refused upfront
# at inner_compile in both strict and graceful modes; once both forward and
# backward are warmed outside capture, manual capture + replay succeeds.
for fb_mode in ("strict", "graceful"):
    torch._dynamo.reset()
    b_lazy = ci.configure_backend(fallback=fb_mode)
    lazy_fn = torch.compile(lambda t: (torch.sin(t) * 2.0 + 1.0).sum(), backend=b_lazy)
    x_lazy = torch.randn(256, device="cuda", requires_grad=True)
    with torch.cuda.stream(cap):
        y_warm = lazy_fn(x_lazy)
    del y_warm
    torch.cuda.synchronize()
    g_lazy_bad = torch.cuda.CUDAGraph()
    lazy_bwd_err = ""
    try:
        with torch.cuda.graph(g_lazy_bad, stream=cap):
            y_cap = lazy_fn(x_lazy)
            y_cap.backward()
    except RuntimeError as err:
        lazy_bwd_err = str(err)
    assert "lazy AOT backward" in lazy_bwd_err and "active CUDA graph capture" in lazy_bwd_err, (
        fb_mode,
        lazy_bwd_err,
    )

# Warmed forward + backward captures and replays cleanly in manual capture.
torch._dynamo.reset()
warm_bwd_fn = torch.compile(lambda t: (torch.sin(t) * 2.0 + 1.0).sum(), backend=ci.compile_backend)
x_wb = torch.randn(256, device="cuda", requires_grad=True)
with torch.cuda.stream(cap):
    warm_bwd_fn(x_wb).backward()
x_wb.grad.zero_()
torch.cuda.synchronize()
g_wb = torch.cuda.CUDAGraph()
with torch.cuda.graph(g_wb, stream=cap):
    y_wb = warm_bwd_fn(x_wb)
    y_wb.backward()
for val in (0.25, -0.75):
    with torch.no_grad():
        x_wb.fill_(val)
        x_wb.grad.zero_()
    g_wb.replay()
    torch.cuda.synchronize()
    expected_grad = torch.cos(x_wb.detach()) * 2.0
    torch.testing.assert_close(x_wb.grad, expected_grad, rtol=1e-5, atol=1e-5)

# 2. Boundary 3: Cold legacy first_use selection on an already-compiled graph
# inside capture preserves numerical policy and does NOT pollute _selections.
# Use an offset long float32 sum with a consumer/mask so it stays on legacy
# native reduction plans where uncompensated plans are excluded (> 4096).
torch._dynamo.reset()
tuning.CACHE.clear()
fn_pw = torch.compile(lambda t: torch.sin(t) + torch.cos(t), backend=ci.compile_backend)
x_pw = torch.randn(1024, device="cuda")
_ = fn_pw(x_pw)  # compile FX graph
# Clear selection caches to simulate cold selection on an already-compiled graph.
pw_kernels = list(tuning.CACHE.values())
assert pw_kernels
for tk in pw_kernels:
    tk.selections.clear()
    tk._fast_dispatch.clear()
    tk._fast_dispatch_snap = (tk._selection_version, {})

g_pw = torch.cuda.CUDAGraph()
y_pw = None
with diagnostics.detailed_trace():
    rt_trace.EVENTS.clear()
    with torch.cuda.graph(g_pw, stream=cap):
        y_pw = fn_pw(x_pw)
    trace_events = list(kernels.EVENTS)
bypass_events = [
    e for e in trace_events
    if e.get("event") == "tuning_bypass"
    and e.get("reason") == "cuda_graph_capture_without_warmup"
]
assert bypass_events, f"expected capture bypass event, got {trace_events}"
# Persistent _selections and _fast_dispatch must remain unpolluted!
for tk in pw_kernels:
    assert len(tk.selections) == 0
    assert len(tk._fast_dispatch) == 0

for val in (0.5, -1.25, 2.0):
    x_pw.fill_(val)
    g_pw.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y_pw, torch.sin(x_pw) + torch.cos(x_pw), rtol=1e-5, atol=1e-5)

# Subsequent non-capturing call tunes normally and populates _selections.
_ = fn_pw(x_pw)
assert any(len(tk.selections) > 0 for tk in pw_kernels)

# 2b. Real compiled long float32 sum (> 4096) with masked_load (F.pad) stays on
# multi-candidate native plans [shared_tree_compensated(256), shared_tree_compensated(512)]
# where uncompensated plans are excluded by numerical policy. Clearing selections
# and capturing cold exercises _policy_fallback_plan end-to-end without mocking.
torch._dynamo.reset()
tuning.CACHE.clear()
pad_sum_fn = torch.compile(
    lambda t: F.pad(t, (1, 1), value=0.5).sum(dim=-1),
    backend=ci.compile_backend,
)
long_x = torch.randn(2, 8192, device="cuda")
_ = pad_sum_fn(long_x)
comp_kernels = [
    tk
    for tk in tuning.CACHE.values()
    if tk.last is not None and tk.last.plan.strategy == "shared_tree_compensated"
]
assert comp_kernels, f"expected shared_tree_compensated kernel, got {[tk.last for tk in tuning.CACHE.values()]}"
for tk in comp_kernels:
    tk.selections.clear()
    tk._fast_dispatch.clear()
    tk._fast_dispatch_snap = (tk._selection_version, {})

g_long = torch.cuda.CUDAGraph()
with diagnostics.detailed_trace():
    rt_trace.EVENTS.clear()
    with torch.cuda.graph(g_long, stream=cap):
        long_y = pad_sum_fn(long_x)
    long_events = list(kernels.EVENTS)
assert all(tk.last.plan.strategy == "shared_tree_compensated" for tk in comp_kernels)
assert any(
    e.get("event") == "tuning_bypass"
    and e.get("reason") == "cuda_graph_capture_without_warmup"
    and e.get("winner", {}).get("strategy") == "shared_tree_compensated"
    for e in long_events
)
for tk in comp_kernels:
    assert len(tk.selections) == 0
    assert len(tk._fast_dispatch) == 0
long_x.fill_(1.0)
g_long.replay()
torch.cuda.synchronize()
# 8192 ones + two 0.5 padding elements = 8193.0
torch.testing.assert_close(long_y, torch.full((2,), 8193.0, device="cuda"))

# 2c. Automatic flat-cudagraph path with options={"triton.cudagraphs": True,
# "triton.cudagraph_trees": False, "triton.skip_cudagraph_warmup": True}
# records and replays cleanly with cudaGraphLaunch > 0.
from torch.profiler import ProfilerActivity, profile

torch._dynamo.reset()
tuning.CACHE.clear()
skip_warm_fn = torch.compile(
    lambda t: torch.sin(t) * 2.0 + torch.cos(t),
    backend=ci.compile_backend,
    options={
        "triton.cudagraphs": True,
        "triton.cudagraph_trees": False,
        "triton.skip_cudagraph_warmup": True,
    },
)
x_sw = torch.randn(512, device="cuda")
y_sw = skip_warm_fn(x_sw).clone()
torch.testing.assert_close(y_sw, torch.sin(x_sw) * 2.0 + torch.cos(x_sw), rtol=1e-5, atol=1e-5)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof_sw:
    y_sw2 = skip_warm_fn(x_sw).clone()
    torch.cuda.synchronize()
gl_skip_warm = sum("cudaGraphLaunch" in e.name() for e in prof_sw.profiler.kineto_results.events())
assert gl_skip_warm > 0
torch.testing.assert_close(y_sw2, torch.sin(x_sw) * 2.0 + torch.cos(x_sw), rtol=1e-5, atol=1e-5)

chosen_policy = comp_kernels[0].last.plan

# 3. Interleaved two-graph manual replay (pointwise + composed online softmax).
torch._dynamo.reset()
f1 = torch.compile(lambda t: F.softmax(t, dim=-1), backend=ci.compile_backend)
f2 = torch.compile(lambda t: F.log_softmax(t * 2.0, dim=-1), backend=ci.compile_backend)
a1 = torch.randn(16, 4096, device="cuda")
a2 = torch.randn(16, 4096, device="cuda")
_ = f1(a1)
_ = f2(a2)
torch.cuda.synchronize()
g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1, stream=cap):
    o1 = f1(a1)
g2 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g2, stream=cap):
    o2 = f2(a2)

for k in range(4):
    a1.copy_(torch.randn_like(a1) + float(k))
    a2.copy_(torch.randn_like(a2) - float(k))
    g1.replay()
    g2.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(o1, F.softmax(a1, dim=-1), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o2, F.log_softmax(a2 * 2.0, dim=-1), rtol=1e-5, atol=1e-5)

print(json.dumps({"ok": True, "chosen_policy": chosen_policy.strategy}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True
    assert res["chosen_policy"] == "shared_tree_compensated"


def test_static_mutations_adamw_and_rng_replay_semantics(tmp_path):
    """Verify static-input in-place AdamW mutation under mode='reduce-overhead'
    plus F03 RNG contract: differing replays, reseeding reproducibility,
    uncaptured parity, multiple RNG ops, interleaved RNG graphs, and dropout
    forward+backward."""
    code = """
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

# 1. In-place static-input AdamW step under mode="reduce-overhead".
def adamw_step(p, g, m, v):
    m.mul_(0.9).add_(g, alpha=0.1)
    v.mul_(0.999).addcmul_(g, g, value=0.001)
    p.mul_(1.0 - 1e-3 * 1e-2).addcdiv_(m, v.sqrt().add_(1e-8), value=-1e-3)
    return p

torch._dynamo.reset()
compiled_adam = torch.compile(adamw_step, backend=ci.compile_backend, mode="reduce-overhead")
p_ref = torch.randn(4096, device="cuda")
g_buf = torch.randn(4096, device="cuda")
m_ref = torch.zeros_like(p_ref)
v_ref = torch.zeros_like(p_ref)
p_c = p_ref.clone()
m_c = m_ref.clone()
v_c = v_ref.clone()
for t in (p_c, g_buf, m_c, v_c):
    torch._dynamo.mark_static_address(t)

for step in range(6):
    g_step = torch.randn(4096, device="cuda") * (0.1 * (step + 1))
    g_buf.copy_(g_step)
    adamw_step(p_ref, g_step, m_ref, v_ref)
    compiled_adam(p_c, g_buf, m_c, v_c)
    torch.testing.assert_close(p_c, p_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(m_c, m_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_c, v_ref, rtol=1e-5, atol=1e-5)

torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    compiled_adam(p_c, g_buf, m_c, v_c)
    torch.cuda.synchronize()
gl_adam = sum("cudaGraphLaunch" in e.name() for e in prof.profiler.kineto_results.events())

# 2. F03: Generator-boundary Philox RNG (multiple RNG ops, reseeding, uncaptured parity).
def multi_rng(x):
    u = torch.rand_like(x)
    n = torch.randn_like(x)
    i = torch.randint(0, 1000, x.shape, device=x.device, dtype=torch.int64)
    return u, n, i

def run_rng_seq(use_cudagraphs):
    torch._dynamo.reset()
    torch.cuda.manual_seed(20261229)
    mode = "reduce-overhead" if use_cudagraphs else "default"
    fn = torch.compile(multi_rng, backend=ci.compile_backend, mode=mode)
    x = torch.empty(1024, device="cuda")
    outs = []
    for _ in range(5):
        u, n, i = fn(x)
        outs.append((u.clone(), n.clone(), i.clone()))
    return outs

seq_cg_a = run_rng_seq(True)
seq_cg_b = run_rng_seq(True)
seq_eager_c = run_rng_seq(False)

# Differing across successive replays (warmup, record, replays 3..5).
for k in range(len(seq_cg_a) - 1):
    assert not torch.equal(seq_cg_a[k][0], seq_cg_a[k + 1][0])
    assert not torch.equal(seq_cg_a[k][1], seq_cg_a[k + 1][1])
    assert not torch.equal(seq_cg_a[k][2], seq_cg_a[k + 1][2])

# Reseeding reproducibility: identical outputs across fresh reseeded captures!
for a, b in zip(seq_cg_a, seq_cg_b, strict=True):
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert torch.equal(a[2], b[2])

# Generator advancement parity against uncaptured same-backend execution:
# every step advances Philox state identically under reseeded runs!
# Check post-warmup/capture steps advance identically or match uncaptured count.
uncaptured_matches = sum(
    torch.equal(a[0], c[0]) and torch.equal(a[1], c[1]) and torch.equal(a[2], c[2])
    for a, c in zip(seq_cg_a, seq_eager_c, strict=True)
)

# 3. Interleaved two RNG graphs under mode="reduce-overhead" (verify real cudaGraphLaunch).
torch._dynamo.reset()
torch.cuda.manual_seed(777)
rg1 = torch.compile(lambda t: torch.rand_like(t), backend=ci.compile_backend, mode="reduce-overhead")
rg2 = torch.compile(lambda t: torch.randn_like(t), backend=ci.compile_backend, mode="reduce-overhead")
t1 = torch.empty(512, device="cuda")
t2 = torch.empty(512, device="cuda")
prev1, prev2 = None, None
for _ in range(4):
    o1 = rg1(t1).clone()
    o2 = rg2(t2).clone()
    if prev1 is not None:
        assert not torch.equal(o1, prev1)
        assert not torch.equal(o2, prev2)
    prev1, prev2 = o1, o2
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof_rg:
    _ = rg1(t1)
    _ = rg2(t2)
    torch.cuda.synchronize()
gl_interleaved_rng = sum("cudaGraphLaunch" in e.name() for e in prof_rg.profiler.kineto_results.events())
assert gl_interleaved_rng >= 2

# 4. Dropout forward + backward under mode="reduce-overhead" (verify real cudaGraphLaunch).
torch._dynamo.reset()
torch.cuda.manual_seed(999)
drop_fn = torch.compile(
    lambda t: F.dropout(t * 2.0, p=0.3, training=True),
    backend=ci.compile_backend,
    mode="reduce-overhead",
)
prev_mask = None
for _ in range(4):
    xd = torch.ones(2048, device="cuda", requires_grad=True)
    yd = drop_fn(xd).clone()
    yd.sum().backward()
    mask = (yd != 0)
    # Kept entries have exact value 2.0 / (1 - 0.3) and gradient 2.0 / (1 - 0.3).
    scale = 2.0 / 0.7
    torch.testing.assert_close(yd[mask], torch.full_like(yd[mask], scale), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(xd.grad[mask], torch.full_like(xd.grad[mask], scale), rtol=1e-5, atol=1e-5)
    assert torch.equal(xd.grad[~mask], torch.zeros_like(xd.grad[~mask]))
    if prev_mask is not None:
        assert not torch.equal(mask, prev_mask)
    prev_mask = mask
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof_drop:
    xd_p = torch.ones(2048, device="cuda", requires_grad=True)
    yd_p = drop_fn(xd_p)
    yd_p.sum().backward()
    torch.cuda.synchronize()
gl_dropout = sum("cudaGraphLaunch" in e.name() for e in prof_drop.profiler.kineto_results.events())
assert gl_dropout > 0

# 5. Deterministic explicit-seed/counter control (F03): the compiled
# explicit-seed CubeCL kernel replays identically when its seed buffer is
# unchanged, and changes immediately when the seed buffer is updated.
from cubecl_torch.inductor import tuning as _tuning

torch._dynamo.reset()
_tuning.CACHE.clear()
exp_fn = torch.compile(lambda t: torch.rand_like(t), backend=ci.compile_backend)
_ = exp_fn(torch.empty(256, device="cuda"))
rng_kernels = [tk for tk in _tuning.CACHE.values() if tk.pure_rng_deterministic]
assert len(rng_kernels) == 1
rng_tk = rng_kernels[0]
s_in = torch.tensor([42], device="cuda", dtype=torch.int64)
out_exp = torch.empty(256, device="cuda", dtype=torch.float32)
torch.cuda.synchronize()
cap_rng = torch.cuda.Stream()
cap_rng.wait_stream(torch.cuda.current_stream())
g_exp = torch.cuda.CUDAGraph()
with torch.cuda.graph(g_exp, stream=cap_rng):
    rng_tk((), s_in, out_exp)
g_exp.replay()
torch.cuda.synchronize()
snap1 = out_exp.clone()
g_exp.replay()
torch.cuda.synchronize()
snap2 = out_exp.clone()
assert torch.equal(snap1, snap2)
s_in.fill_(43)
g_exp.replay()
torch.cuda.synchronize()
assert not torch.equal(snap1, out_exp)

print(json.dumps({"gl_adam": gl_adam, "uncaptured_matches": uncaptured_matches}))
"""
    res = run_python(code, tmp_path)
    assert res["gl_adam"] > 0
    assert res["uncaptured_matches"] == 5


def test_graceful_fallback_automatic_vs_manual_capture(tmp_path):
    """F04: Under automatic mode='reduce-overhead' with fallback='graceful',
    supported graphs capture while inner-graph and region fallbacks run safely
    outside capture. Inside caller-owned manual torch.cuda.graph(g), invoking
    EagerFallbackOutputCode or RegionEagerWrapper raises an explicit refusal."""
    code = """
import torch
from torch.profiler import ProfilerActivity, profile
from cubecl_torch.inductor import fallback as fb_mod
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1. Automatic mode="reduce-overhead" with fallback="graceful":
# (a) Supported graph captures cleanly.
rec = FallbackRecorder()
backend_g = ci.configure_backend(fallback="graceful", provenance=rec)
torch._dynamo.reset()
ok_fn = torch.compile(lambda t: torch.sin(t) * 2.0 + 1.0, backend=backend_g, mode="reduce-overhead")
x = torch.randn(1024, device="cuda")
for _ in range(3):
    y = ok_fn(x).clone()
    torch.testing.assert_close(y, torch.sin(x) * 2.0 + 1.0, rtol=1e-5, atol=1e-5)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    ok_fn(x)
    torch.cuda.synchronize()
gl_supported = sum("cudaGraphLaunch" in e.name() for e in prof.profiler.kineto_results.events())

# (b) Unsupported uint16 input hits pre-AOT region fallback gracefully under mode="reduce-overhead".
def uint16_region(t):
    return t.to(torch.int32) + 1

torch._dynamo.reset()
u16_fn = torch.compile(uint16_region, backend=backend_g, mode="reduce-overhead")
for _ in range(3):
    a = torch.arange(32, dtype=torch.int32).to(torch.uint16).cuda()
    assert torch.equal(u16_fn(a), uint16_region(a))
assert any(e.category == "region_fallback" for e in rec.accepted_events())

# (c) Inner-graph fallback (EagerFallbackOutputCode) disables cudagraphs cleanly
# via BoxedBool.disable under automatic mode="reduce-overhead": test both direct
# post_compile BoxedBool disabling and an end-to-end inner-graph fallback compiled
# with mode="reduce-overhead".
from torch._inductor.utils import BoxedBool
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import codegen as _codegen

gm_inner = torch.fx.symbolic_trace(lambda t: t + 1.0)
inner_code = fb_mod.make_eager_fallback_output_code(
    gm_inner, phase="forward", reason="test_inner_fallback", recorder=rec
)
cg_flag = BoxedBool(True)
inner_code.post_compile([torch.ones(16, device="cuda")], None, {"cudagraphs": cg_flag})
assert bool(cg_flag) is False
out_eager = inner_code([torch.ones(16, device="cuda")])
torch.testing.assert_close(out_eager, torch.full((16,), 2.0, device="cuda"))

# Real end-to-end inner-graph fallback under torch.compile(..., mode="reduce-overhead"):
orig_codegen_node = _codegen.CubeCLScheduling.codegen_node
def _boom_codegen(self, node):
    raise UnsupportedCubeCL("synthetic_inner_fallback_for_cudagraph_test")

torch._dynamo.reset()
_codegen.CubeCLScheduling.codegen_node = _boom_codegen
try:
    fb_inner_fn = torch.compile(
        lambda t: torch.sin(t) + 2.0,
        backend=backend_g,
        mode="reduce-overhead",
    )
    xi = torch.randn(128, device="cuda")
    for _ in range(3):
        yi = fb_inner_fn(xi)
        torch.testing.assert_close(yi, torch.sin(xi) + 2.0, rtol=1e-5, atol=1e-5)
finally:
    _codegen.CubeCLScheduling.codegen_node = orig_codegen_node
assert any(
    e.category == "inner_graph_fallback"
    and "synthetic_inner_fallback_for_cudagraph_test" in e.reason
    for e in rec.accepted_events()
)

# 2. Caller-owned manual capture conservatively refuses EagerFallbackOutputCode
# and RegionEagerWrapper rather than partially recording non-capturable code.
cap = torch.cuda.Stream()
cap.wait_stream(torch.cuda.current_stream())
t_cap = torch.ones(16, device="cuda")

inner_refused = ""
g_in = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g_in, stream=cap):
        inner_code([t_cap])
except Exception as err:
    inner_refused = str(err)
assert "manual CUDA graph capture" in inner_refused, inner_refused

region_wrapper = fb_mod.RegionEagerWrapper(
    gm_inner, reason="test_region_fallback", recorder=rec
)
region_refused = ""
g_reg = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g_reg, stream=cap):
        region_wrapper(t_cap)
except Exception as err:
    region_refused = str(err)
assert "manual CUDA graph capture" in region_refused, region_refused

print(json.dumps({"gl_supported": gl_supported, "ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True
    assert res["gl_supported"] > 0
