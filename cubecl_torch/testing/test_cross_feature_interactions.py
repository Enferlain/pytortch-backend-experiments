"""Cross-feature interaction contract tests.

Covers combinations of backend features that individual unit suites test in
isolation:
  1. ``mode="reduce-overhead"`` (CUDA graphs) + ``fallback="graceful"`` +
     ``dynamic=True`` (changing + repeated shapes, ``node_fallback`` interop,
     mixed CPU+CUDA ``cpu_policy="auto"``).
  2. ``CUBECL_TORCH_FAST_DISPATCH=0`` vs ``CUBECL_TORCH_FAST_DISPATCH=1``
     bitwise differential parity across all warm launch families (native PTX
     static & repeated-dynamic, bridged/fused/composed reductions, scan, sort,
     matmul template, and NHWC conv2d template).
  3. Free-threaded (``PYTHON_GIL=0``) concurrent CUDA graph replay on two
     independent streams alongside live warm CubeCL dispatch on a third stream.
"""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("cross-feature-cache")


def test_reduce_overhead_with_graceful_fallback_and_dynamic_shapes(cache_dir):
    """Combine CUDA graphs (mode='reduce-overhead'), graceful fallback, and dynamic=True."""
    code = """
import sys
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

# 1. Dynamic shapes + mode="reduce-overhead" + fallback="graceful" on native
#    pointwise + composed reduction (RMSNorm + LayerNorm), stepping through
#    changing and repeated shapes with updated input values.
rec_dyn = FallbackRecorder()
backend_dyn = ci.configure_backend(
    tuning="first_use", fallback="graceful", provenance=rec_dyn
)

def rms_and_ln(x, w):
    h = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
    return F.layer_norm(h * w, (x.shape[-1],))

compiled_dyn = torch.compile(
    rms_and_ln, backend=backend_dyn, mode="reduce-overhead", dynamic=True
)
dyn_checks = []
for step, (rows, cols, scale) in enumerate(
    [(16, 256, 1.0), (16, 256, 2.0), (16, 256, -1.5), (32, 256, 0.7), (32, 256, 3.1), (16, 256, 4.2), (24, 512, 1.3), (24, 512, -0.9)]
):
    gen = torch.Generator(device="cuda").manual_seed(100 + step)
    x = torch.randn(rows, cols, device="cuda", generator=gen) * scale
    w = torch.randn(cols, device="cuda", generator=gen)
    ref = rms_and_ln(x, w)
    out = compiled_dyn(x, w)
    torch.cuda.synchronize()
    dyn_checks.append(torch.allclose(out, ref, atol=1e-4, rtol=1e-4))

# Confirm a repeated dynamic shape actually hits cudaGraphLaunch on steady replay.
x_rep = torch.randn(16, 256, device="cuda")
w_rep = torch.randn(256, device="cuda")
compiled_dyn(x_rep, w_rep)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    out_rep = compiled_dyn(x_rep, w_rep)
    torch.cuda.synchronize()
graph_launches = sum(
    1 for e in prof.events() if "cudaGraphLaunch" in (e.name or "")
)
assert torch.allclose(out_rep, rms_and_ln(x_rep, w_rep), atol=1e-4, rtol=1e-4)

# 2. mode="reduce-overhead" + fallback="graceful" + dynamic=True with a genuine
#    node_fallback op (lgamma) chained between CubeCL pointwise and reduction.
torch._dynamo.reset()
rec_nf = FallbackRecorder()
backend_nf = ci.configure_backend(
    tuning="baseline", fallback="graceful", provenance=rec_nf
)

def mixed_with_fallback(x):
    a = x.abs() + 1.5
    b = torch.lgamma(a)
    c = (b * 0.5 + torch.sin(a))
    return c - c.mean(dim=-1, keepdim=True)

compiled_nf = torch.compile(
    mixed_with_fallback, backend=backend_nf, mode="reduce-overhead", dynamic=True
)
before_comp = kernels.COMPILER_INVOCATIONS
nf_checks = []
for step, (rows, cols) in enumerate([(16, 128), (16, 128), (16, 128), (24, 128), (24, 128), (16, 128)]):
    gen = torch.Generator(device="cuda").manual_seed(200 + step)
    x = torch.randn(rows, cols, device="cuda", generator=gen)
    ref = mixed_with_fallback(x)
    out = compiled_nf(x)
    torch.cuda.synchronize()
    nf_checks.append(torch.allclose(out, ref, atol=1e-4, rtol=1e-4))
nf_compiled = kernels.COMPILER_INVOCATIONS - before_comp
nf_cats = sorted({e.category for e in rec_nf.accepted_events()})

# 3. mode="reduce-overhead" + fallback="graceful" + cpu_policy="auto" with mixed
#    CPU + CUDA inputs (must succeed without poisoning cudagraph_trees).
torch._dynamo.reset()
rec_cpu = FallbackRecorder()
backend_cpu = ci.configure_backend(
    tuning="baseline", fallback="graceful", cpu_policy="auto", provenance=rec_cpu
)

def mixed_cpu_cuda(cpu_scale, cuda_x):
    return (cuda_x * cpu_scale.to(cuda_x.device)).cos() + 1.0

compiled_cpu = torch.compile(
    mixed_cpu_cuda, backend=backend_cpu, mode="reduce-overhead"
)
cpu_checks = []
for val in (1.5, 2.5, -0.75, 3.0):
    s = torch.tensor([val], dtype=torch.float32, device="cpu")
    x = torch.randn(32, 64, device="cuda")
    ref = mixed_cpu_cuda(s, x)
    out = compiled_cpu(s, x)
    torch.cuda.synchronize()
    cpu_checks.append(torch.allclose(out, ref, atol=1e-5, rtol=1e-5))
cpu_cats = sorted({e.category for e in rec_cpu.accepted_events()})

print(json.dumps({
    "dyn_all_ok": all(dyn_checks),
    "dyn_fallbacks": [e.category for e in rec_dyn.accepted_events() if e.category != "inductor_extern"],
    "graph_launches": graph_launches,
    "nf_all_ok": all(nf_checks),
    "nf_compiled": nf_compiled,
    "nf_cats": nf_cats,
    "cpu_all_ok": all(cpu_checks),
    "cpu_cats": cpu_cats,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
"""
    res = run_python(code, cache_dir)
    assert res["dyn_all_ok"] is True
    assert res["dyn_fallbacks"] == []
    assert res["graph_launches"] >= 1
    assert res["nf_all_ok"] is True
    assert res["nf_compiled"] > 0
    assert "node_fallback" in res["nf_cats"]
    assert "region_fallback" not in res["nf_cats"]
    assert "inner_graph_fallback" not in res["nf_cats"]
    assert res["cpu_all_ok"] is True
    assert "cpu_execution" in res["cpu_cats"]
    assert "region_fallback" not in res["cpu_cats"]
    assert res["gil"] is False
    assert res["triton_loaded"] is False


def test_fast_dispatch_enabled_vs_disabled_differential_parity(cache_dir):
    """CUBECL_TORCH_FAST_DISPATCH=1 and =0 produce bitwise-identical outputs across all warm families."""
    worker_code = """
import hashlib
import sys
import torch
import torch.nn.functional as F
from cubecl_torch.runtime import fast_dispatch
from cubecl_torch.inductor import conv_runtime as cr
from cubecl_torch.inductor import matmul_runtime as mr
from cubecl_torch.inductor.templates import (
    force_cubecl_conv_template,
    force_cubecl_matmul_template,
)
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

dev = torch.device("cuda")
torch.manual_seed(12345)
torch.cuda.manual_seed_all(12345)

def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()

def fast_hit_count(kernel) -> int:
    st = kernel._fast_stats()
    return int(st[0]) + int(st[1]) if len(st) == 4 else int(st[0])

digests = {}
fast_hits = {}

# 1. Static pointwise (LoadedKernel, vectorized bf16)
a_bf16 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
b_bf16 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
c_poi, ak_poi = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: (x + y) * 0.5, (a_bf16, b_bf16), device=dev
)
torch.cuda.synchronize()
for _ in range(4):
    o_poi = c_poi(a_bf16, b_bf16)
torch.cuda.synchronize()
digests["pointwise_bf16"] = digest(o_poi)
fast_hits["pointwise_bf16"] = fast_hit_count(ak_poi)

# 2. Repeated dynamic pointwise (AutotunedKernel)
d1 = torch.randn(32, 128, device=dev)
d2 = torch.randn(48, 128, device=dev)
c_dyn, ak_dyn = _compile_and_capture(
    torch, ci.compile_backend, lambda x: torch.sin(x) + x * 0.25, (d1,), device=dev, dynamic=True
)
c_dyn(d2)
torch.cuda.synchronize()
for _ in range(4):
    o_d1 = c_dyn(d1)
    o_d2 = c_dyn(d2)
torch.cuda.synchronize()
digests["dynamic_poi_1"] = digest(o_d1)
digests["dynamic_poi_2"] = digest(o_d2)
fast_hits["dynamic_poi"] = fast_hit_count(ak_dyn)

# 3. Plain / fused reduction (BridgedKernel / FusedKernel)
r_in = torch.randn(128, 1024, device=dev)
c_red, ak_red = _compile_and_capture(
    torch, ci.compile_backend, lambda x: (x * x + 0.1).sum(dim=-1), (r_in,), device=dev
)
torch.cuda.synchronize()
for _ in range(4):
    o_red = c_red(r_in)
torch.cuda.synchronize()
digests["fused_reduce"] = digest(o_red)
fast_hits["fused_reduce"] = fast_hit_count(ak_red)

# 4. Composed reductions: Welford LayerNorm and Online Softmax
w_ln = torch.randn(1024, device=dev)
b_ln = torch.randn(1024, device=dev)
c_ln, ak_ln = _compile_and_capture(
    torch,
    ci.compile_backend,
    lambda x, w, b: F.layer_norm(x, (1024,), w, b),
    (r_in, w_ln, b_ln),
    device=dev,
)
torch.cuda.synchronize()
for _ in range(4):
    o_ln = c_ln(r_in, w_ln, b_ln)
torch.cuda.synchronize()
digests["composed_welford_ln"] = digest(o_ln)
fast_hits["composed_welford_ln"] = fast_hit_count(ak_ln)

c_sm, ak_sm = _compile_and_capture(
    torch, ci.compile_backend, lambda x: torch.softmax(x, dim=-1), (r_in,), device=dev
)
torch.cuda.synchronize()
for _ in range(4):
    o_sm = c_sm(r_in)
torch.cuda.synchronize()
digests["composed_softmax"] = digest(o_sm)
fast_hits["composed_softmax"] = fast_hit_count(ak_sm)

# 5. Cooperative scan (cumsum) & sort
s_in = torch.randn(64, 256, device=dev)
c_scan, ak_scan = _compile_and_capture(
    torch, ci.compile_backend, lambda x: torch.cumsum(x, dim=-1), (s_in,), device=dev
)
torch.cuda.synchronize()
for _ in range(4):
    o_scan = c_scan(s_in)
torch.cuda.synchronize()
digests["scan_cumsum"] = digest(o_scan)
fast_hits["scan_cumsum"] = fast_hit_count(ak_scan)

c_sort, ak_sort = _compile_and_capture(
    torch, ci.compile_backend, lambda x: torch.sort(x, dim=-1, stable=True)[0], (s_in,), device=dev
)
torch.cuda.synchronize()
for _ in range(4):
    o_sort = c_sort(s_in)
torch.cuda.synchronize()
digests["sort_stable"] = digest(o_sort)
fast_hits["sort_stable"] = fast_hit_count(ak_sort)

# 6. Matmul template (bmm + silu) & Conv2d template (NHWC stem C_in=4 + bias + silu)
mm_runners = []
orig_mm_builder = mr.compile_matmul_template
def _wrap_mm(*args, **kwargs):
    runner = orig_mm_builder(*args, **kwargs)
    mm_runners.append(runner)
    return runner
mr.compile_matmul_template = _wrap_mm

bm_a = torch.randn(4, 64, 64, device=dev, dtype=torch.bfloat16)
bm_b = torch.randn(4, 64, 64, device=dev, dtype=torch.bfloat16)
try:
    with force_cubecl_matmul_template(True):
        c_mm = torch.compile(
            lambda a, b: F.silu(torch.bmm(a, b)), backend=ci.compile_backend
        )
        for _ in range(4):
            o_mm = c_mm(bm_a, bm_b)
finally:
    mr.compile_matmul_template = orig_mm_builder
torch.cuda.synchronize()
assert mm_runners, "expected matmul template runner to be constructed"
digests["matmul_bmm_silu"] = digest(o_mm)
fast_hits["matmul_template"] = sum(r._fast_stats()[0] for r in mm_runners)

cv_runners = []
orig_cv_builder = cr.compile_conv_template
def _wrap_cv(*args, **kwargs):
    runner = orig_cv_builder(*args, **kwargs)
    cv_runners.append(runner)
    return runner
cr.compile_conv_template = _wrap_cv

cx = torch.randn(1, 4, 32, 32, device=dev, dtype=torch.bfloat16).to(
    memory_format=torch.channels_last
)
cw = torch.randn(32, 4, 3, 3, device=dev, dtype=torch.bfloat16).to(
    memory_format=torch.channels_last
)
cb = torch.randn(32, device=dev, dtype=torch.bfloat16)
try:
    with force_cubecl_conv_template(True):
        c_cv = torch.compile(
            lambda x, w, b: F.silu(F.conv2d(x, w, b, padding=1)),
            backend=ci.compile_backend,
        )
        for _ in range(4):
            o_cv = c_cv(cx, cw, cb)
finally:
    cr.compile_conv_template = orig_cv_builder
torch.cuda.synchronize()
assert cv_runners, "expected conv template runner to be constructed"
digests["conv_stem_silu"] = digest(o_cv)
fast_hits["conv_template"] = sum(r._fast_stats()[0] for r in cv_runners)

print(json.dumps({
    "available": fast_dispatch.AVAILABLE,
    "digests": digests,
    "fast_hits": fast_hits,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
"""
    res_off = run_python(
        worker_code, cache_dir, env={"CUBECL_TORCH_FAST_DISPATCH": "0"}
    )
    res_on = run_python(worker_code, cache_dir, env={"CUBECL_TORCH_FAST_DISPATCH": "1"})

    assert res_off["available"] is False
    assert res_on["available"] is True
    assert res_off["gil"] is False and res_on["gil"] is False
    assert res_off["triton_loaded"] is False and res_on["triton_loaded"] is False

    # Every single warm launch family must hit the native fast-dispatch path when FD=1
    # and produce 0 fast-dispatch hits when FD=0.
    for family, hits in res_off["fast_hits"].items():
        assert hits == 0, f"FD=0 had unexpected fast hits on {family}: {hits}"
    for family, hits in res_on["fast_hits"].items():
        assert hits >= 2, f"FD=1 did not exercise fast dispatch on {family}: {hits}"

    # Bitwise identical outputs across all 10 digests (9 warm-path workloads).
    assert res_on["digests"] == res_off["digests"], (
        f"FD=1 vs FD=0 digest mismatch:\n"
        f"  FD=1: {res_on['digests']}\n"
        f"  FD=0: {res_off['digests']}"
    )


def test_free_threaded_concurrent_cuda_graph_replay_and_live_dispatch(cache_dir):
    """Concurrently replay two captured CUDA graphs and dispatch live compiled kernels across 3 GIL-free threads."""
    code = """
import sys
import threading
import torch
import torch.nn.functional as F

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

dev = torch.device("cuda")

def graph_fn(x, w):
    return F.layer_norm(x * 1.25 + 0.5, (x.shape[-1],), w)

def live_fn(x):
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)

c_graph = torch.compile(graph_fn, backend=ci.compile_backend)
c_live = torch.compile(live_fn, backend=ci.compile_backend)

w0 = torch.randn(512, device=dev)
w1 = torch.randn(512, device=dev)
x0_buf = torch.randn(64, 512, device=dev)
x1_buf = torch.randn(64, 512, device=dev)
x2_seed = torch.randn(64, 512, device=dev)

# Warm up compilation and prepared handles before capture.
for _ in range(3):
    c_graph(x0_buf, w0)
    c_live(x2_seed)
torch.cuda.synchronize()

# Capture two independent graphs on explicit streams.
s0 = torch.cuda.Stream(device=dev)
s1 = torch.cuda.Stream(device=dev)
s2 = torch.cuda.Stream(device=dev)

g0 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g0, stream=s0):
    y0_buf = c_graph(x0_buf, w0)

g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1, stream=s1):
    y1_buf = c_graph(x1_buf, w1)

torch.cuda.synchronize()

# Pre-generate deterministic per-round inputs & eager references.
rounds = 12
g0_inputs = [torch.randn(64, 512, device=dev) + r * 0.1 for r in range(rounds)]
g1_inputs = [torch.randn(64, 512, device=dev) - r * 0.1 for r in range(rounds)]
live_inputs = [torch.randn(64, 512, device=dev) * (1.0 + 0.05 * r) for r in range(rounds)]
g0_refs = [graph_fn(t, w0) for t in g0_inputs]
g1_refs = [graph_fn(t, w1) for t in g1_inputs]
live_refs = [live_fn(t) for t in live_inputs]
torch.cuda.synchronize()

barrier = threading.Barrier(3)
errors = []

def run_graph(stream, graph, x_static, y_static, inputs, refs, tag):
    try:
        barrier.wait(timeout=10.0)
        with torch.cuda.stream(stream):
            for idx, (inp, ref) in enumerate(zip(inputs, refs)):
                x_static.copy_(inp)
                graph.replay()
                stream.synchronize()
                if not torch.allclose(y_static, ref, atol=1e-4, rtol=1e-4):
                    errors.append(f"{tag}[{idx}]: mismatch")
                    return
    except Exception as exc:
        errors.append(f"{tag}: {type(exc).__name__}: {exc}")

def run_live(stream, inputs, refs):
    try:
        barrier.wait(timeout=10.0)
        with torch.cuda.stream(stream):
            for idx, (inp, ref) in enumerate(zip(inputs, refs)):
                out = c_live(inp)
                stream.synchronize()
                if not torch.allclose(out, ref, atol=1e-4, rtol=1e-4):
                    errors.append(f"live[{idx}]: mismatch")
                    return
    except Exception as exc:
        errors.append(f"live: {type(exc).__name__}: {exc}")

threads = [
    threading.Thread(target=run_graph, args=(s0, g0, x0_buf, y0_buf, g0_inputs, g0_refs, "g0")),
    threading.Thread(target=run_graph, args=(s1, g1, x1_buf, y1_buf, g1_inputs, g1_refs, "g1")),
    threading.Thread(target=run_live, args=(s2, live_inputs, live_refs)),
]
for t in threads:
    t.start()
for t in threads:
    t.join()

print(json.dumps({
    "errors": errors,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
"""
    res = run_python(code, cache_dir)
    assert res["errors"] == []
    assert res["gil"] is False
    assert res["triton_loaded"] is False
