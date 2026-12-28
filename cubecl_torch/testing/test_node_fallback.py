"""GPU tests for Checkpoint 2 Pass 1 (targeted pre-lowering) and Pass 2 (bounded origin-guided) node_fallback."""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("node-fallback-cache")


def test_multidim_reduction_compiles_natively_with_zero_fallbacks_in_graceful_mode(
    cache_dir,
):
    """4z8.7: Conv2d/NCHW bias-grad multi-dim sum now compiles natively on CubeCL with zero fallbacks."""
    result = run_python(
        """
import functools
import sys
from torch._inductor import lowering
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

low_before = set(lowering.lowerings.keys())
fb_before = set(lowering.fallbacks)

conv = torch.nn.Conv2d(8, 8, 3, padding=1, bias=True, device="cuda")

def model(x):
    # Forward: conv + relu + mul + single-dim sum (all CubeCL/extern);
    # Backward: bias grad reduces [0, 2, 3] natively on CubeCL (4z8.7 implemented) with 0 fallbacks.
    h = conv(x).relu() * 2.0 + 0.5
    s_1d = h.sum(dim=-1, keepdim=True)
    return h + s_1d * 0.01

x_ref = torch.randn(2, 8, 8, 8, device="cuda", requires_grad=True)
y_ref = model(x_ref)
y_ref.sum().backward()
ref_gx = x_ref.grad.clone()
ref_gw = conv.weight.grad.clone()
ref_gb = conv.bias.grad.clone()
conv.zero_grad()

rec = FallbackRecorder()
x = x_ref.detach().clone().requires_grad_(True)
backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
)
before = kernels.COMPILER_INVOCATIONS
compiled = torch.compile(model, backend=backend)
y = compiled(x)
y.sum().backward()
compiled_count = kernels.COMPILER_INVOCATIONS - before

events = rec.accepted_events()
node_fb = [e for e in events if e.category == "node_fallback"]
inner_fb = [e for e in events if e.category == "inner_graph_fallback"]
region_fb = [e for e in events if e.category == "region_fallback"]

print(json.dumps({
    "compiled_count": compiled_count,
    "node_fb_count": len(node_fb),
    "node_fb_reasons": [e.reason for e in node_fb],
    "inner_fb_count": len(inner_fb),
    "region_fb_count": len(region_fb),
    "out_match": torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4),
    "gx_match": torch.allclose(x.grad, ref_gx, atol=1e-4, rtol=1e-4),
    "gw_match": torch.allclose(conv.weight.grad, ref_gw, atol=1e-4, rtol=1e-4),
    "gb_match": torch.allclose(conv.bias.grad, ref_gb, atol=1e-4, rtol=1e-4),
    "global_lowerings_unchanged": set(lowering.lowerings.keys()) == low_before,
    "global_fallbacks_unchanged": set(lowering.fallbacks) == fb_before,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    assert result["compiled_count"] > 0
    assert result["node_fb_count"] == 0, result["node_fb_reasons"]
    assert result["inner_fb_count"] == 0
    assert result["region_fb_count"] == 0
    assert result["out_match"] is True
    assert result["gx_match"] is True
    assert result["gw_match"] is True
    assert result["gb_match"] is True
    assert result["global_lowerings_unchanged"] is True
    assert result["global_fallbacks_unchanged"] is True
    assert result["gil"] is False
    assert result["triton_loaded"] is False


def test_reflect_pad_compiles_natively_with_zero_fallbacks_in_graceful_mode(cache_dir):
    """4z8.26: reflection_pad1d fwd+bwd compiles natively on CubeCL with zero fallbacks."""
    result = run_python(
        """
import functools
import sys
import torch.nn.functional as F
from torch._inductor import lowering
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

low_before = set(lowering.lowerings.keys())
fb_before = set(lowering.fallbacks)

def fn(x):
    h = torch.sin(x) + 1.0
    p = F.pad(h, (2, 2), mode="reflect")
    return p * 3.0 - 0.5

x_ref = torch.randn(2, 8, 16, device="cuda", requires_grad=True)
y_ref = fn(x_ref)
y_ref.sum().backward()
ref_gx = x_ref.grad.clone()

rec = FallbackRecorder()
x = x_ref.detach().clone().requires_grad_(True)
backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
)
before = kernels.COMPILER_INVOCATIONS
compiled = torch.compile(fn, backend=backend)
y = compiled(x)
y.sum().backward()
compiled_count = kernels.COMPILER_INVOCATIONS - before

events = rec.accepted_events()
node_fb = [e for e in events if e.category == "node_fallback"]
inner_fb = [e for e in events if e.category == "inner_graph_fallback"]
region_fb = [e for e in events if e.category == "region_fallback"]

print(json.dumps({
    "compiled_count": compiled_count,
    "node_fb_count": len(node_fb),
    "inner_fb_count": len(inner_fb),
    "region_fb_count": len(region_fb),
    "out_match": torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4),
    "gx_match": torch.allclose(x.grad, ref_gx, atol=1e-4, rtol=1e-4),
    "global_lowerings_unchanged": set(lowering.lowerings.keys()) == low_before,
    "global_fallbacks_unchanged": set(lowering.fallbacks) == fb_before,
    "gil": sys._is_gil_enabled(),
}))
""",
        cache_dir,
    )
    assert result["compiled_count"] >= 2
    assert result["node_fb_count"] == 0
    assert result["inner_fb_count"] == 0
    assert result["region_fb_count"] == 0
    assert result["out_match"] is True
    assert result["gx_match"] is True
    assert result["global_lowerings_unchanged"] is True
    assert result["global_fallbacks_unchanged"] is True
    assert result["gil"] is False


def test_pass1_special_ops_rng_and_atomic_scatter_node_fallback(cache_dir):
    """4x9.4 special ops, 4x9.5 randn (while rand stays CubeCL), and 4x9.12 bf16 scatter_add use node_fallback."""
    result = run_python(
        """
import functools
import sys
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1. Special ops (lgamma, erfinv) chained with supported pointwise ops (abs, add, mul).
def fn_special(x):
    a = x.abs() + 1.0
    b = torch.lgamma(a)
    c = torch.special.digamma(a)
    return (b + c) * 2.0 - 1.0

x_sp = torch.randn(32, 32, device="cuda")
rec_sp = FallbackRecorder()
before = kernels.COMPILER_INVOCATIONS
out_sp = torch.compile(
    fn_special,
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_sp),
)(x_sp)
sp_compiled = kernels.COMPILER_INVOCATIONS - before
sp_cats = [e.category for e in rec_sp.accepted_events()]
sp_node_reasons = [e.reason for e in rec_sp.accepted_events() if e.category == "node_fallback"]

# 2a. Unsupported RNG (randn_like and bf16 rand_like) use node_fallback while surrounding sin/add
#     and float32 rand_like compile on CubeCL.
def fn_rng(x):
    return torch.randn_like(x) + torch.sin(x) * 2.0

rec_rng = FallbackRecorder()
before = kernels.COMPILER_INVOCATIONS
out_rng = torch.compile(
    fn_rng,
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_rng),
)(x_sp)
rng_compiled = kernels.COMPILER_INVOCATIONS - before
rng_cats = [e.category for e in rec_rng.accepted_events()]
rng_node_reasons = [e.reason for e in rec_rng.accepted_events() if e.category == "node_fallback"]

# 2b. float32 rand_like stays on CubeCL (0 fallbacks); bf16 rand_like uses Pass 1 node_fallback (not region_fallback).
rec_rand_f32 = FallbackRecorder()
before = kernels.COMPILER_INVOCATIONS
_ = torch.compile(
    lambda t: torch.rand_like(t) + t,
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_rand_f32),
)(x_sp)
rand_f32_compiled = kernels.COMPILER_INVOCATIONS - before
rand_f32_fb = [
    e.category
    for e in rec_rand_f32.accepted_events()
    if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
]

x_bf16_rng = x_sp.to(torch.bfloat16)
rec_rand_bf16 = FallbackRecorder()
before = kernels.COMPILER_INVOCATIONS
out_rand_bf16 = torch.compile(
    lambda t: torch.rand_like(t) + t,
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_rand_bf16),
)(x_bf16_rng)
rand_bf16_compiled = kernels.COMPILER_INVOCATIONS - before
rand_bf16_cats = [e.category for e in rec_rand_bf16.accepted_events()]

# 2c. Explicit rng_policy="aten_extern" attributes RNG to inductor_extern, NOT node_fallback.
rec_rng_ext = FallbackRecorder()
_ = torch.compile(
    fn_rng,
    backend=functools.partial(
        ci.compile_backend,
        tuning="baseline",
        fallback="graceful",
        rng_policy="aten_extern",
        provenance=rec_rng_ext,
    ),
)(x_sp)
rng_ext_cats = [e.category for e in rec_rng_ext.accepted_events()]

# 3a. bfloat16 scatter_add on cc < 9.0 uses Inductor's native ScatterFallback (inductor_extern),
#     NOT false Pass 1 node_fallback; surrounding mul/add stays CubeCL.
def fn_scatter_bf16(src, idx):
    base = torch.zeros(16, 16, dtype=src.dtype, device=src.device)
    acc = base.scatter_add(0, idx, src * 2.0)
    return acc + 1.0

src_bf16 = torch.randn(16, 16, dtype=torch.bfloat16, device="cuda")
idx = torch.arange(16, device="cuda").flip(0).unsqueeze(1).expand(16, 16).contiguous()
rec_bf16 = FallbackRecorder()
before = kernels.COMPILER_INVOCATIONS
out_bf16 = torch.compile(
    fn_scatter_bf16,
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_bf16),
)(src_bf16, idx)
bf16_sc_compiled = kernels.COMPILER_INVOCATIONS - before
bf16_sc_cats = [e.category for e in rec_bf16.accepted_events()]

# 3b. Unsupported atomic scatter_add on int8 (4x9.12) uses Pass 1 node_fallback; surrounding mul/add stays CubeCL.
def fn_scatter(src, idx):
    base = torch.zeros(16, 16, dtype=src.dtype, device=src.device)
    acc = base.scatter_add(0, idx, src * 2)
    return acc + 1

src = torch.randint(-3, 4, (16, 16), dtype=torch.int8, device="cuda")
rec_sc = FallbackRecorder()
before = kernels.COMPILER_INVOCATIONS
out_sc = torch.compile(
    fn_scatter,
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_sc),
)(src, idx)
sc_compiled = kernels.COMPILER_INVOCATIONS - before
sc_cats = [e.category for e in rec_sc.accepted_events()]
sc_node_reasons = [e.reason for e in rec_sc.accepted_events() if e.category == "node_fallback"]

print(json.dumps({
    "sp_match": torch.allclose(out_sp, fn_special(x_sp), atol=1e-4, rtol=1e-4),
    "sp_compiled": sp_compiled,
    "sp_cats": sp_cats,
    "sp_node_reasons": sp_node_reasons,
    "rng_shape_ok": list(out_rng.shape) == [32, 32] and out_rng.device.type == "cuda",
    "rng_compiled": rng_compiled,
    "rng_cats": rng_cats,
    "rng_node_reasons": rng_node_reasons,
    "rand_f32_compiled": rand_f32_compiled,
    "rand_f32_fb": rand_f32_fb,
    "rand_bf16_shape_ok": (
        list(out_rand_bf16.shape) == [32, 32] and out_rand_bf16.dtype == torch.bfloat16
    ),
    "rand_bf16_compiled": rand_bf16_compiled,
    "rand_bf16_cats": rand_bf16_cats,
    "rng_ext_cats": rng_ext_cats,
    "bf16_sc_match": torch.allclose(out_bf16, fn_scatter_bf16(src_bf16, idx), atol=1e-2, rtol=1e-2),
    "bf16_sc_compiled": bf16_sc_compiled,
    "bf16_sc_cats": bf16_sc_cats,
    "sc_match": torch.equal(out_sc, fn_scatter(src, idx)),
    "sc_compiled": sc_compiled,
    "sc_cats": sc_cats,
    "sc_node_reasons": sc_node_reasons,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    assert result["sp_match"] is True
    assert result["sp_compiled"] > 0
    assert "node_fallback" in result["sp_cats"]
    assert "inner_graph_fallback" not in result["sp_cats"]
    assert any("4x9.4" in r for r in result["sp_node_reasons"])

    assert result["rng_shape_ok"] is True
    assert result["rng_compiled"] > 0
    # 4x9.5: randn_like and bf16 rand_like now compile natively on CubeCL (0 fallbacks).
    assert "node_fallback" not in result["rng_cats"], result["rng_node_reasons"]
    assert "inner_graph_fallback" not in result["rng_cats"]
    assert "region_fallback" not in result["rng_cats"]

    assert result["rand_f32_compiled"] > 0
    assert result["rand_f32_fb"] == []
    assert result["rand_bf16_shape_ok"] is True
    assert result["rand_bf16_compiled"] > 0
    assert "node_fallback" not in result["rand_bf16_cats"]
    assert "inner_graph_fallback" not in result["rand_bf16_cats"]
    assert "region_fallback" not in result["rand_bf16_cats"]

    assert "node_fallback" not in result["rng_ext_cats"]
    assert "inductor_extern" in result["rng_ext_cats"]

    assert result["bf16_sc_match"] is True
    assert result["bf16_sc_compiled"] > 0
    assert "node_fallback" not in result["bf16_sc_cats"]
    assert "region_fallback" not in result["bf16_sc_cats"]

    assert result["sc_match"] is True
    assert result["sc_compiled"] > 0
    assert "node_fallback" in result["sc_cats"]
    assert "inner_graph_fallback" not in result["sc_cats"]
    assert any("4x9.12" in r for r in result["sc_node_reasons"])
    assert result["gil"] is False
    assert result["triton_loaded"] is False


def test_pass2_dynamic_max_slice_and_gather_reduce_minimal_origin_recovery(cache_dir):
    """4z8.18 Max() dynamic slices and 4z8.25 gather-then-reduce now compile natively (0 fallbacks);
    Pass 2 recovers indirect FP8 reduction with minimal node_fallback."""
    result = run_python(
        """
import functools
import sys
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1. Dynamic Max() slice (4z8.18) now compiles natively on CubeCL (0 fallbacks!).
def fn_max_slice(x):
    clean = torch.cos(x) * 2.0 + 0.5
    s = x[1:, 1:]
    a = s + 1.0
    return a, clean

rec_max = FallbackRecorder()
backend_max = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_max
)
compiled_max = torch.compile(fn_max_slice, backend=backend_max, dynamic=True)
before = kernels.COMPILER_INVOCATIONS
max_matches = []
for shape in ((8, 16), (13, 29), (5, 32)):
    x = torch.randn(shape, device="cuda")
    ya, yc = compiled_max(x)
    ra, rc = fn_max_slice(x)
    max_matches.append(
        torch.allclose(ya, ra, atol=1e-4, rtol=1e-4)
        and torch.allclose(yc, rc, atol=1e-4, rtol=1e-4)
    )
max_compiled = kernels.COMPILER_INVOCATIONS - before
max_cats = [e.category for e in rec_max.accepted_events()]
max_attempts = rec_max.recovery_attempts()

# 2. Dynamic gather-then-reduce (4z8.25): now compiles natively on CubeCL with 0 fallbacks!
def fn_gather_reduce(table, idx):
    g = table[idx]
    return (g * 2.0).sum(dim=-1) + 1.0

rec_g = FallbackRecorder()
backend_g = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_g
)
compiled_g = torch.compile(fn_gather_reduce, backend=backend_g, dynamic=True)
before = kernels.COMPILER_INVOCATIONS
g_matches = []
for (n_tbl, d_tbl, r_idx, c_idx) in ((64, 32, 16, 8), (48, 24, 12, 6), (80, 16, 10, 5)):
    table = torch.randn(n_tbl, d_tbl, device="cuda")
    idx = torch.randint(0, n_tbl, (r_idx, c_idx), device="cuda")
    out_g = compiled_g(table, idx)
    g_matches.append(torch.allclose(out_g, fn_gather_reduce(table, idx), atol=1e-4, rtol=1e-4))
g_compiled = kernels.COMPILER_INVOCATIONS - before
g_cats = [e.category for e in rec_g.accepted_events()]
g_attempts = [a["outcome"] for a in rec_g.recovery_attempts()]

# 2b. FP8 indirect reduction (still unsupported in reductions): Pass 2 realizes the
#     FP8 gather so the downstream float32 reduction compiles on CubeCL with minimal node_fallback.
def fn_fp8_gather_reduce(table_fp8, idx):
    g = table_fp8[idx].float()
    return (g * 2.0).sum(dim=-1) + 1.0

rec_fp8 = FallbackRecorder()
backend_fp8 = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_fp8
)
compiled_fp8 = torch.compile(fn_fp8_gather_reduce, backend=backend_fp8, dynamic=True)
before = kernels.COMPILER_INVOCATIONS
fp8_matches = []
for (n_tbl, d_tbl, r_idx, c_idx) in ((64, 32, 16, 8), (48, 24, 12, 6)):
    table_fp8 = torch.randn(n_tbl, d_tbl, device="cuda").to(torch.float8_e4m3fn)
    idx = torch.randint(0, n_tbl, (r_idx, c_idx), device="cuda")
    out_fp8 = compiled_fp8(table_fp8, idx)
    fp8_matches.append(
        torch.allclose(out_fp8, fn_fp8_gather_reduce(table_fp8, idx), atol=1e-3, rtol=1e-3)
    )
fp8_compiled = kernels.COMPILER_INVOCATIONS - before
fp8_cats = [e.category for e in rec_fp8.accepted_events()]
fp8_attempts = [a["outcome"] for a in rec_fp8.recovery_attempts()]
fp8_node_targets = [e.target for e in rec_fp8.accepted_events() if e.category == "node_fallback"]

# 3. Dynamic GroupNorm (4z8.22 / 4z8.18 pattern) across multiple shapes.
gn = torch.nn.GroupNorm(8, 32, device="cuda")
def fn_gn(x):
    return gn(x).relu() * 1.5

rec_gn = FallbackRecorder()
compiled_gn = torch.compile(
    fn_gn,
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_gn),
    dynamic=True,
)
gn_matches = []
for shape in ((2, 32, 8, 8), (3, 32, 12, 12)):
    xg = torch.randn(shape, device="cuda", requires_grad=True)
    yg = compiled_gn(xg)
    yg.sum().backward()
    xg_ref = xg.detach().clone().requires_grad_(True)
    yg_ref = fn_gn(xg_ref)
    yg_ref.sum().backward()
    gn_matches.append(
        torch.allclose(yg, yg_ref, atol=1e-3, rtol=1e-3)
        and torch.allclose(xg.grad, xg_ref.grad, atol=1e-3, rtol=1e-3)
    )

print(json.dumps({
    "max_matches": max_matches,
    "max_compiled": max_compiled,
    "max_cats": max_cats,
    "max_attempts": [a["outcome"] for a in max_attempts],
    "g_matches": g_matches,
    "g_compiled": g_compiled,
    "g_cats": g_cats,
    "g_attempts": g_attempts,
    "fp8_matches": fp8_matches,
    "fp8_compiled": fp8_compiled,
    "fp8_cats": fp8_cats,
    "fp8_attempts": fp8_attempts,
    "fp8_node_targets": fp8_node_targets,
    "gn_matches": gn_matches,
    "gil": sys._is_gil_enabled(),
}))
""",
        cache_dir,
    )
    assert result["max_matches"] == [True, True, True]
    assert result["max_compiled"] > 0
    assert result["max_cats"] == []
    assert result["max_attempts"] == []

    assert result["g_matches"] == [True, True, True]
    assert result["g_compiled"] > 0
    assert result["g_cats"] == []
    assert result["g_attempts"] == []

    assert result["fp8_matches"] == [True, True]
    assert result["fp8_compiled"] > 0
    assert "node_fallback" in result["fp8_cats"]
    assert "inner_graph_fallback" not in result["fp8_cats"]
    assert "retrying" in result["fp8_attempts"]
    assert result["fp8_node_targets"]

    assert result["gn_matches"] == [True, True]
    assert result["gil"] is False


def test_pass2_retry_cap_isolation_and_non_fallbackable_prim_degradation(cache_dir):
    """Pass 2 isolates failed attempts, respects max_retries=2, and stops on non-fallbackable prims."""
    result = run_python(
        """
import types
import torch._inductor.lowering  # registers prims.inductor_*
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import backend as cb, node_fallback as nf
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1. Persistent rejection across >MAX_NODE_FALLBACK_RETRIES nodes:
#    verifies bounded retry cap (3 total attempts), diagnostic-only failed
#    attempts (zero inflated node_fallback counts), and clean inner_graph_fallback degradation.
g = torch.fx.Graph()
x = g.placeholder("x")
a = g.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
b = g.call_function(torch.ops.aten.mul.Tensor, (a, 2.0))
c = g.call_function(torch.ops.aten.sin.default, (b,))
d = g.call_function(torch.ops.aten.cos.default, (c,))
g.output((d,))
gm = torch.fx.GraphModule({}, g)

attempt_nodes = [a, b, c, d]
calls = []
def always_reject_next_origin(attempt_gm, example_inputs, *args, **kwargs):
    idx = len(calls)
    calls.append(idx)
    # Simulate a staged node_fallback from an earlier attempt that MUST NOT leak on failure.
    staged = cb._staged_nodes.get()
    if staged is not None:
        staged.clear()
    # Pick the next unforced node in attempt_gm so select_pass2_origins finds a new candidate each retry.
    target_name = attempt_nodes[min(idx, len(attempt_nodes) - 1)].name
    origin_node = next(n for n in attempt_gm.graph.nodes if n.name == target_name)
    fake_sched = types.SimpleNamespace(node=types.SimpleNamespace(origins={origin_node}))
    raise nf.PreFusionRejected([(fake_sched, [f"CubeCL unsupported before fusion: persistent_{idx}"])])

rec_cap = FallbackRecorder()
wrapped_cap = cb._graceful_graph(
    always_reject_next_origin,
    recorder=rec_cap,
    staged_recorder=None,
    region_index=0,
    synchronous_box=[False],
    escalation_box=None,
)
sample = torch.randn(4, device="cuda")
code = wrapped_cap(gm, [sample])
(out,) = code([sample])
cap_match = torch.allclose(out, torch.cos(torch.sin((sample + 1.0) * 2.0)))
cap_accepted = [e.category for e in rec_cap.accepted_events()]
cap_outcomes = [a["outcome"] for a in rec_cap.recovery_attempts()]

# 2. Non-fallbackable prims.inductor_random origin:
#    Pass 2 detects no_fallbackable_origin on attempt 1 (zero wasted retries),
#    Gate B rejects sub_gm_orig, and UnsupportedCubeCL propagates cleanly!
g_prim = torch.fx.Graph()
s = g_prim.placeholder("seed")
r = g_prim.call_function(torch.ops.prims.inductor_random.default, ((4,), s, "randn"))
g_prim.output((r,))
gm_prim = torch.fx.GraphModule({}, g_prim)

prim_calls = []
def reject_prim_inner(attempt_gm, example_inputs, *args, **kwargs):
    prim_calls.append(1)
    origin_node = next(n for n in attempt_gm.graph.nodes if n.op == "call_function")
    fake_sched = types.SimpleNamespace(node=types.SimpleNamespace(origins={origin_node}))
    raise nf.PreFusionRejected([(fake_sched, ["CubeCL unsupported before fusion: semantic operation randn unsupported"])])

rec_prim = FallbackRecorder()
wrapped_prim = cb._graceful_graph(
    reject_prim_inner,
    recorder=rec_prim,
    staged_recorder=None,
    region_index=0,
    synchronous_box=[False],
    escalation_box=None,
)
prim_caught = None
try:
    wrapped_prim(gm_prim, [torch.zeros((), dtype=torch.int64, device="cuda")])
except UnsupportedCubeCL:
    prim_caught = "UnsupportedCubeCL"

print(json.dumps({
    "cap_calls": len(calls),
    "cap_match": cap_match,
    "cap_accepted": cap_accepted,
    "cap_outcomes": cap_outcomes,
    "prim_calls": len(prim_calls),
    "prim_caught": prim_caught,
    "prim_accepted": [e.category for e in rec_prim.accepted_events()],
    "prim_outcomes": [a["outcome"] for a in rec_prim.recovery_attempts()],
}))
""",
        cache_dir,
    )
    assert result["cap_calls"] == 3  # 1 initial + MAX_NODE_FALLBACK_RETRIES(2)
    assert result["cap_match"] is True
    assert result["cap_accepted"] == ["inner_graph_fallback"]
    assert result["cap_outcomes"] == ["retrying", "retrying", "retry_cap_exhausted"]

    assert result["prim_calls"] == 1  # stopped immediately, zero wasted retries
    assert result["prim_caught"] == "UnsupportedCubeCL"
    assert result["prim_accepted"] == []
    assert result["prim_outcomes"] == ["no_fallbackable_origin"]


def test_full_tensor_reduction_stays_on_cubecl_and_cpu_scalar_ancestor_avoids_cpp(
    cache_dir,
):
    """Full-tensor sum stays 100% CubeCL; lifted 0-d CPU scalar feeding node_fallback never invokes CppScheduling."""
    result = run_python(
        """
import functools
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1. Full-tensor 2D sum AND adjacent leading-dims sum (like moss_image/optimizer)
#    must NOT falsely trigger Pass 1 4z8.7 and must stay 100% CubeCL.
def fn_norm(x):
    return (x * x).sum()

x2d = torch.randn(1024, 1024, device="cuda")
rec1 = FallbackRecorder()
before = kernels.COMPILER_INVOCATIONS
out1 = torch.compile(
    fn_norm,
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec1),
)(x2d)
norm_compiled = kernels.COMPILER_INVOCATIONS - before
norm_fb = [
    e.category
    for e in rec1.accepted_events()
    if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
]

# Also verify moss_image-shaped (1, 1024, 24, 128).sum(dim=[0, 1, 2], keepdim=True) stays 100% CubeCL.
x4d = torch.randn(1, 1024, 24, 128, device="cuda")
rec1b = FallbackRecorder()
out1b = torch.compile(
    lambda t: t.sum(dim=[0, 1, 2], keepdim=True),
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec1b),
)(x4d)
norm_fb.extend(
    e.category
    for e in rec1b.accepted_events()
    if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
)
norm_4d_match = torch.allclose(out1b, x4d.sum(dim=[0, 1, 2], keepdim=True), atol=1e-2, rtol=1e-2)

# 2. Lifted 0-d CPU float64 scalar cast feeding a node_fallback op under cpu_policy="aten"
#    must route the 0-d CPU cast to ATen CPU FallbackKernel instead of CppScheduling.
def fn_scalar_into_fallback(x, eps):
    clean = torch.cos(x) + eps
    a = torch.special.digamma(x.float().abs() + 1.0 + eps)
    return a, clean

x_bf16 = torch.randn(8, 16, dtype=torch.bfloat16, device="cuda")
rec2 = FallbackRecorder()
compiled2 = torch.compile(
    fn_scalar_into_fallback,
    backend=functools.partial(
        ci.compile_backend,
        tuning="baseline",
        fallback="graceful",
        cpu_policy="aten",
        provenance=rec2,
    ),
    dynamic=True,
)
ya, yc = compiled2(x_bf16, 1e-6)
ra, rc = fn_scalar_into_fallback(x_bf16, 1e-6)
cats2 = sorted({e.category for e in rec2.accepted_events()})

print(json.dumps({
    "norm_match": torch.allclose(out1, fn_norm(x2d), atol=1e-3, rtol=1e-3) and norm_4d_match,
    "norm_compiled": norm_compiled,
    "norm_fb": norm_fb,
    "scalar_match": (
        torch.allclose(ya, ra, atol=1e-4, rtol=1e-4)
        and torch.allclose(yc, rc, atol=1e-2, rtol=1e-2)
    ),
    "cats2": cats2,
}))
""",
        cache_dir,
    )
    assert result["norm_match"] is True
    assert result["norm_compiled"] > 0
    assert result["norm_fb"] == []
    assert result["scalar_match"] is True
    assert "node_fallback" in result["cats2"]
    assert "inner_graph_fallback" not in result["cats2"]


def test_hook_propagate_mutation_reentry_and_shape_env_rollback(cache_dir):
    """Verify propagate_mutation re-entry is not intercepted and ShapeEnv rollback invalidates caches."""
    result = run_python(
        """
import functools
from torch._inductor import lowering
from torch._inductor.graph import GraphLowering
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from cubecl_torch.inductor import node_fallback as nf
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1a. Direct hook re-entry test: run a real GraphLowering on an in-place FX node
#     marked with NODE_FALLBACK_META_KEY on a non-contiguous FakeTensor input so
#     cubecl_call_function runs layout_constraints -> fallback_handler ->
#     _node_fallback_active.set(False) -> propagate_mutation -> aten.copy_.default.
nf.install_node_fallback_hook()

prop_active_flags = []
copy_active_flags = []
orig_prop = GraphLowering.propagate_mutation
orig_copy_lowering = lowering.lowerings[torch.ops.aten.copy_.default]

def spy_propagate_mutation(self, node, old_args, old_kwargs, new_args, new_kwargs):
    prop_active_flags.append(nf._node_fallback_active.get())
    return orig_prop(self, node, old_args, old_kwargs, new_args, new_kwargs)

def spy_copy_lowering(*args, **kwargs):
    copy_active_flags.append(nf._node_fallback_active.get())
    return orig_copy_lowering(*args, **kwargs)

with FakeTensorMode() as fake_mode:
    fake_buf = fake_mode.from_tensor(
        torch.zeros(16, 16, dtype=torch.bfloat16, device="cuda").t()
    )
    fake_idx = fake_mode.from_tensor(
        torch.zeros(16, 16, dtype=torch.int64, device="cuda")
    )
    fake_src = fake_mode.from_tensor(
        torch.zeros(16, 16, dtype=torch.bfloat16, device="cuda")
    )

g = torch.fx.Graph()
p_buf = g.placeholder("buf")
p_buf.meta["val"] = fake_buf
p_idx = g.placeholder("idx")
p_idx.meta["val"] = fake_idx
p_src = g.placeholder("src")
p_src.meta["val"] = fake_src
forced_node = g.call_function(
    torch.ops.aten.scatter_add_.default, (p_buf, 0, p_idx, p_src)
)
forced_node.meta["val"] = fake_buf
forced_node.meta[nf.NODE_FALLBACK_META_KEY] = (
    "4x9.12: unsupported atomic scatter_add_ (torch.bfloat16)",
    "pass1_pre_lowering",
    "aten::scatter_add_",
)
g.output((forced_node,))
gm_inplace = torch.fx.GraphModule({}, g)

GraphLowering.propagate_mutation = spy_propagate_mutation
lowering.lowerings[torch.ops.aten.copy_.default] = spy_copy_lowering
try:
    gl = GraphLowering(gm_inplace, example_inputs=[fake_buf, fake_idx, fake_src])
    gl.is_backward = True
    with (
        V.set_fake_mode(fake_mode),
        V.set_graph_handler(gl),
        nf.node_fallback_scope(collect_pass2=False),
    ):
        active_before = nf._node_fallback_active.get()
        gl.run(fake_buf, fake_idx, fake_src)
        active_after = nf._node_fallback_active.get()
finally:
    GraphLowering.propagate_mutation = orig_prop
    lowering.lowerings[torch.ops.aten.copy_.default] = orig_copy_lowering

# 1b. End-to-end non-contiguous in-place mutation on CUDA:
#     user-visible scatter_add_ on a transposed bf16 input now compiles natively
#     (4z8.9) using Inductor's native bf16 scatter extern + CubeCL pointwise ops,
#     preserving exact mutation semantics on the caller's transposed buffer.
def fn_inplace(buf, idx, src):
    buf.scatter_add_(0, idx, src * 2.0)
    return buf + 1.0

buf_base_ref = torch.zeros(16, 16, dtype=torch.bfloat16, device="cuda").t()
buf_base = buf_base_ref.clone()
src = torch.randn(16, 16, dtype=torch.bfloat16, device="cuda")
idx = torch.arange(16, device="cuda").flip(0).unsqueeze(1).expand(16, 16).contiguous()

ref_out = fn_inplace(buf_base_ref, idx, src)
rec = FallbackRecorder()
compiled = torch.compile(
    fn_inplace,
    backend=functools.partial(ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec),
)
out = compiled(buf_base, idx, src)
inplace_out_match = torch.allclose(out, ref_out, atol=1e-2, rtol=1e-2)
inplace_buf_match = torch.allclose(buf_base, buf_base_ref, atol=1e-2, rtol=1e-2)
inplace_cats = [e.category for e in rec.accepted_events()]

# 2. ShapeEnv rollback unit check: version counters strictly advance, flags reset, caches cleared.
se = ShapeEnv()
snap = nf.snapshot_shape_env(se)
v0 = se._version_counter
rv0 = se._replacements_version_counter
se._version_counter += 3
se._replacements_version_counter += 2
se.guards.append("dummy_guard")
if hasattr(se, "_resimplify_floor_div_axioms"):
    se._resimplify_floor_div_axioms = False
if hasattr(se, "fake_tensor_cache"):
    se.fake_tensor_cache["dummy_key"] = "dummy_val"
if hasattr(se, "real_tensor_prop_unbacked_vals"):
    se.real_tensor_prop_unbacked_vals["u0"] = 42

nf.restore_shape_env(se, snap)

print(json.dumps({
    "active_before": active_before,
    "active_after": active_after,
    "prop_active_flags": prop_active_flags,
    "copy_active_flags": copy_active_flags,
    "inplace_out_match": inplace_out_match,
    "inplace_buf_match": inplace_buf_match,
    "inplace_cats": inplace_cats,
    "guards_restored": se.guards == snap["guards"],
    "version_advanced": se._version_counter > v0 + 3,
    "repl_version_advanced": se._replacements_version_counter > rv0 + 2,
    "resimplify_set": getattr(se, "_resimplify_floor_div_axioms", True) is True,
    "fake_cache_cleared": len(getattr(se, "fake_tensor_cache", {})) == 0,
    "unbacked_vals_restored": getattr(se, "real_tensor_prop_unbacked_vals", {}) == {},
}))
""",
        cache_dir,
    )
    assert result["active_before"] is True
    assert result["active_after"] is True
    assert result["prop_active_flags"] == [False]
    assert result["copy_active_flags"] == [False]
    assert result["inplace_out_match"] is True
    assert result["inplace_buf_match"] is True
    assert "region_fallback" not in result["inplace_cats"]
    assert "inner_graph_fallback" not in result["inplace_cats"]
    assert "node_fallback" not in result["inplace_cats"]
    assert result["guards_restored"] is True
    assert result["version_advanced"] is True
    assert result["repl_version_advanced"] is True
    assert result["resimplify_set"] is True
    assert result["fake_cache_cleared"] is True
    assert result["unbacked_vals_restored"] is True


def test_pass2_recovery_matches_direct_forced_fallback_differentially(cache_dir):
    """F02: Real Pass 2 ShapeEnv recovery matches direct compilation with the final forced set."""
    result = run_python(
        """
import torch
from cubecl_torch.inductor import node_fallback as nf
from cubecl_torch.inductor.fallback import FallbackRecorder

def _run_differential_case(fn, run_steps, *, dynamic=True):
    def _execute(seed_by_sig=None):
        torch._dynamo.reset()
        rec = FallbackRecorder()
        compile_calls = []
        guard_snapshots = []
        captured_by_sig = {}
        restore_calls = [0]

        orig_apply = nf.apply_forced_fallbacks
        orig_compute = nf.compute_pass1_fallbacks
        orig_restore = nf.restore_shape_env

        def spy_restore(se, snap):
            restore_calls[0] += 1
            return orig_restore(se, snap)

        def spy_apply(gm, forced, **kwargs):
            sig = tuple(n.name for n in gm.graph.nodes)
            captured_by_sig[sig] = dict(forced)
            return orig_apply(gm, forced, **kwargs)

        def direct_compute(gm, **kwargs):
            base = orig_compute(gm, **kwargs)
            sig = tuple(n.name for n in gm.graph.nodes)
            if sig in seed_by_sig:
                merged = dict(base)
                merged.update(seed_by_sig[sig])
                return merged
            return base

        def counting_backend(gm, inputs):
            se = nf.find_shape_env(inputs)
            compile_calls.append(len(inputs))
            out = ci.compile_backend(
                gm, inputs, tuning="baseline", fallback="graceful", provenance=rec
            )
            if se is not None:
                guard_snapshots.append((
                    sorted({str(g.expr) for g in se.guards}),
                    sorted({
                        str(ra.expr)
                        for ras in se.deferred_runtime_asserts.values()
                        for ra in ras
                    }),
                ))
            return out

        nf.restore_shape_env = spy_restore
        if seed_by_sig is not None:
            nf.compute_pass1_fallbacks = direct_compute
        else:
            nf.apply_forced_fallbacks = spy_apply

        try:
            compiled = torch.compile(fn, backend=counting_backend, dynamic=dynamic)
            tensors = run_steps(compiled)
        finally:
            nf.restore_shape_env = orig_restore
            nf.compute_pass1_fallbacks = orig_compute
            nf.apply_forced_fallbacks = orig_apply

        accepted = sorted(
            (e.category, e.phase, e.target) for e in rec.accepted_events()
        )
        attempts = [a["outcome"] for a in rec.recovery_attempts()]
        return {
            "compiles": len(compile_calls),
            "restores": restore_calls[0],
            "attempts": attempts,
            "accepted": accepted,
            "guards": guard_snapshots,
            "tensors": tensors,
            "captured": captured_by_sig,
        }

    path_a = _execute(seed_by_sig=None)
    path_b = _execute(seed_by_sig=path_a["captured"])
    eager_tensors = run_steps(fn)

    max_diff_ab = [
        max((a - b).abs().max().item() for a, b in zip(step_a, step_b))
        for step_a, step_b in zip(path_a["tensors"], path_b["tensors"])
    ]
    eager_match_a = all(
        torch.allclose(a, e, atol=1e-4, rtol=1e-4)
        for step_a, step_e in zip(path_a["tensors"], eager_tensors)
        for a, e in zip(step_a, step_e)
    )
    return {
        "compiles_a": path_a["compiles"],
        "compiles_b": path_b["compiles"],
        "restores_a": path_a["restores"],
        "restores_b": path_b["restores"],
        "attempts_a": path_a["attempts"],
        "attempts_b": path_b["attempts"],
        "accepted_match": path_a["accepted"] == path_b["accepted"],
        "guards_match": path_a["guards"] == path_b["guards"],
        "guards_a": path_a["guards"],
        "max_diff_ab": max_diff_ab,
        "eager_match_a": eager_match_a,
    }

# Case 1: Backed dynamic 2D fwd+bwd (Max() dynamic slice + CubeCL pointwise/sum +
# Pass 2 FP8 indirect reduction).
# Path A reaches the final forced-fallback set via real Pass 2 recovery + ShapeEnv rollback;
# Path B compiles directly with that final forced set (0 retries / 0 rollbacks).
torch.manual_seed(0)
w_base = torch.randn(1, 1, device="cuda")
tbl_c1 = torch.randn(16, 8, device="cuda").to(torch.float8_e4m3fn)

def fn_backed_2d(x, w, idx):
    clean = (torch.cos(x) * w + 0.5).sum(dim=-1)
    s = x[1:, 1:]
    a = (s * 2.0 + 0.5).sum(dim=-1)
    g = tbl_c1[idx].float().sum(dim=-1)
    return clean, a, g

def run_backed_2d(call_fn):
    out = []
    for shape in ((7, 9), (11, 13), (5, 16), (9, 7), (3, 4)):
        torch.manual_seed(sum(shape) + 17)
        x = torch.randn(shape, device="cuda", requires_grad=True)
        w = w_base.detach().clone().requires_grad_(True)
        idx = torch.randint(0, 16, (shape[0],), device="cuda")
        y1, y2, y3 = call_fn(x, w, idx)
        (y1.sum() + y2.sum() + y3.sum()).backward()
        out.append((
            y1.detach().clone(),
            y2.detach().clone(),
            y3.detach().clone(),
            x.grad.detach().clone(),
            w.grad.detach().clone(),
        ))
    return out

case1 = _run_differential_case(fn_backed_2d, run_backed_2d, dynamic=True)

# Case 2: Dynamic 4D GroupNorm + Max() slice fwd+bwd + Pass 2 FP8 indirect reduction
# (reproduces ShapeEnv._inner_evaluate_expr stale @lru_cache guard-drop hazard
# if plain @lru_cache methods are not cleared on rollback).
torch.manual_seed(0)
gn = torch.nn.GroupNorm(4, 16, device="cuda")
tbl_c2 = torch.randn(16, 8, device="cuda").to(torch.float8_e4m3fn)

def fn_gn_4d(x, idx):
    clean = gn(x).relu() * 1.5
    s = x[:, :, 1:, 1:]
    a = (s * 2.0 + 0.5).sum(dim=-1)
    g = tbl_c2[idx].float().sum(dim=-1)
    return clean.sum(dim=-1), a, g

def run_gn_4d(call_fn):
    out = []
    for shape in ((2, 16, 7, 9), (3, 16, 11, 13), (4, 16, 10, 14), (2, 16, 8, 8)):
        torch.manual_seed(sum(shape))
        x = torch.randn(shape, device="cuda", requires_grad=True)
        idx = torch.randint(0, 16, (shape[0],), device="cuda")
        gn.zero_grad()
        y1, y2, y3 = call_fn(x, idx)
        (y1.sum() + y2.sum() + y3.sum()).backward()
        out.append((
            y1.detach().clone(),
            y2.detach().clone(),
            y3.detach().clone(),
            x.grad.detach().clone(),
            gn.weight.grad.detach().clone(),
            gn.bias.grad.detach().clone(),
        ))
    return out

case2 = _run_differential_case(fn_gn_4d, run_gn_4d, dynamic=True)

# Case 3: Unbacked symbols (mark_unbacked + torch._check) with Pass 2 FP8 indirect reduction recovery.
torch.manual_seed(0)
table = torch.randn(32, 16, device="cuda").to(torch.float8_e4m3fn)

def fn_unbacked_gather(tbl, idx):
    torch._check(idx.shape[0] >= 2)
    torch._check(idx.shape[1] >= 2)
    g = tbl[idx].float()
    return g.sum(dim=-1), (tbl.float() * 0.5).sin()

def run_unbacked_gather(call_fn):
    out = []
    for i, shape in enumerate(((5, 7), (9, 11), (3, 13))):
        torch.manual_seed(sum(shape) + 101)
        idx = torch.randint(0, 32, shape, device="cuda")
        if i == 0 and call_fn is not fn_unbacked_gather:
            torch._dynamo.decorators.mark_unbacked(idx, 0)
            torch._dynamo.decorators.mark_unbacked(idx, 1)
        y1, y2 = call_fn(table, idx)
        out.append((y1.detach().clone(), y2.detach().clone()))
    return out

case3 = _run_differential_case(fn_unbacked_gather, run_unbacked_gather, dynamic=False)

print(json.dumps({
    "case1": case1,
    "case2": case2,
    "case3": case3,
}))
""",
        cache_dir,
    )
    # Case 1: backed dynamic fwd+bwd — recovery vs direct forced-fallback
    c1 = result["case1"]
    assert c1["restores_a"] >= 1
    assert c1["restores_b"] == 0
    assert "retrying" in c1["attempts_a"]
    assert c1["attempts_b"] == []
    assert c1["compiles_a"] == c1["compiles_b"] == 1
    assert c1["accepted_match"] is True
    assert c1["guards_match"] is True
    assert c1["max_diff_ab"] == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert c1["eager_match_a"] is True

    # Case 2: GroupNorm 4D dynamic fwd+bwd — exact guard parity across rollback + recompilation parity
    c2 = result["case2"]
    assert c2["restores_a"] > c2["restores_b"]
    assert c2["compiles_a"] == c2["compiles_b"]
    assert c2["accepted_match"] is True
    assert c2["guards_match"] is True
    assert c2["max_diff_ab"] == [0.0, 0.0, 0.0, 0.0]
    assert c2["eager_match_a"] is True

    # Case 3: unbacked symbols — deferred runtime asserts and outputs match identically
    c3 = result["case3"]
    assert c3["restores_a"] >= 1
    assert c3["compiles_a"] == c3["compiles_b"] == 1
    assert c3["guards_match"] is True
    assert any("2 <= u0" in asserts for _, asserts in c3["guards_a"])
    assert any("2 <= u1" in asserts for _, asserts in c3["guards_a"])
    assert c3["max_diff_ab"] == [0.0, 0.0, 0.0]
    assert c3["eager_match_a"] is True
