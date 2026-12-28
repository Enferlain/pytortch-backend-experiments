"""End-to-end GPU tests for graceful fallback, independent CPU policy, mutation, dynamic shapes, and GIL-free execution."""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("graceful-fallback-cache")


def test_explicit_policy_violations_never_fall_back(cache_dir):
    result = run_python(
        """
import functools
from torch._inductor import config as inductor_config
from cubecl_torch.compiler.errors import UnsupportedPolicyContract
from cubecl_torch.inductor.fallback import FallbackRecorder

x = torch.randn(16, device="cuda")
rec = FallbackRecorder()

def check_raises(fn, **kw):
    backend = functools.partial(
        ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec, **kw
    )
    torch._dynamo.reset()
    try:
        torch.compile(fn, backend=backend)(x)
        return None
    except Exception as exc:
        inner = getattr(exc, "inner_exception", exc)
        return type(inner).__name__

e_rng = check_raises(lambda a: a + 1, rng_policy="bogus")
with inductor_config.patch({"align_random_eager": True}):
    e_align = check_raises(lambda a: a + 1)
with inductor_config.patch({"numerics": "strict"}):
    e_strict = check_raises(lambda a: a + 1)

print(json.dumps({
    "e_rng": e_rng,
    "e_align": e_align,
    "e_strict": e_strict,
    "events": len(rec.accepted_events()),
}))
""",
        cache_dir,
    )
    assert result["e_rng"] == "UnsupportedPolicyContract"
    assert result["e_align"] == "UnsupportedPolicyContract"
    assert result["e_strict"] == "UnsupportedPolicyContract"
    assert result["events"] == 0


def test_cpu_only_and_mixed_cpu_cuda_independent_of_fallback(cache_dir):
    """CPU-only bookkeeping and mixed CPU+CUDA work with cpu_policy='aten'/'auto' and GIL=False."""
    result = run_python(
        """
import functools
import sys
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1. CPU-only wan22-style bookkeeping graph under fallback='strict' + cpu_policy='aten'!
rec_cpu = FallbackRecorder()
def grid_check(grid_sizes):
    return grid_sizes[0] == grid_sizes[1]

g = torch.tensor([16, 16, 4], dtype=torch.int64, device="cpu")
bk_strict_cpu = functools.partial(
    ci.compile_backend,
    tuning="baseline",
    fallback="strict",
    cpu_policy="aten",
    provenance=rec_cpu,
)
out_cpu = torch.compile(grid_check, backend=bk_strict_cpu)(g)

# 2. Mixed CPU+CUDA cosyvoice-style graph under fallback='graceful' (cpu_policy='auto')
rec_mix = FallbackRecorder()
def mixed(cpu_scale, cuda_x):
    return (cuda_x * cpu_scale.to(cuda_x.device)).sin() + 1.0

s_cpu = torch.tensor([2.5], dtype=torch.float32, device="cpu")
x_cuda = torch.randn(32, 32, device="cuda")
before = kernels.COMPILER_INVOCATIONS
bk_mix = functools.partial(
    ci.compile_backend,
    tuning="baseline",
    fallback="graceful",
    provenance=rec_mix,
)
out_mix = torch.compile(mixed, backend=bk_mix)(s_cpu, x_cuda)
compiled_cuda = kernels.COMPILER_INVOCATIONS > before

mix_summary = rec_mix.summary()
print(json.dumps({
    "cpu_ok": bool(out_cpu.item()) is True and out_cpu.device.type == "cpu",
    "mix_ok": torch.allclose(out_mix, mixed(s_cpu, x_cuda)),
    "compiled_cuda": compiled_cuda,
    "mix_cats": sorted(mix_summary["by_category"].keys()),
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    assert result["cpu_ok"] is True
    assert result["mix_ok"] is True
    assert result["compiled_cuda"] is True
    assert "cpu_execution" in result["mix_cats"]
    assert "region_fallback" not in result["mix_cats"]
    assert "inner_graph_fallback" not in result["mix_cats"]
    assert result["gil"] is False
    assert result["triton_loaded"] is False


def test_cuda_input_with_in_graph_cpu_tensor_creation(cache_dir):
    """CUDA-only inputs creating CPU tensors inside the Dynamo graph (meta['example_value']) dispatch cleanly."""
    result = run_python(
        """
import functools
import sys
from cubecl_torch.inductor.fallback import FallbackRecorder

def fn(x):
    c = torch.arange(4, dtype=torch.int64, device="cpu") + 1
    return x + c.to(x.device).float().sum()

x = torch.randn(8, 8, device="cuda")
rec = FallbackRecorder()
backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
)
out = torch.compile(fn, backend=backend)(x)
summary = rec.summary()
print(json.dumps({
    "match": torch.allclose(out, fn(x)),
    "cats": sorted(summary["by_category"].keys()),
    "gil": sys._is_gil_enabled(),
}))
""",
        cache_dir,
    )
    assert result["match"] is True
    assert "cpu_execution" in result["cats"]
    assert "region_fallback" not in result["cats"]
    assert "inner_graph_fallback" not in result["cats"]
    assert result["gil"] is False


def test_user_visible_mutation_and_aliasing_region_fallback(cache_dir):
    """User-visible in-place mutation (4z8.9) now compiles natively on CubeCL with zero fallbacks
    while preserving caller storage and view aliasing; an unsupported op inside a mutating region
    still recovers cleanly while preserving aliasing."""
    result = run_python(
        """
import functools
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

def inplace_update(a, b):
    a.mul_(2.0)
    a.add_(b)
    return a

base = torch.randn(16, 16, device="cuda")
alias = base.view(256)
b = torch.randn(16, 16, device="cuda")
expected = base.clone() * 2.0 + b

rec = FallbackRecorder()
backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
)
before = kernels.COMPILER_INVOCATIONS
out = torch.compile(inplace_update, backend=backend)(base, b)
compiled_count = kernels.COMPILER_INVOCATIONS - before
summary = rec.summary()

# Mutating region containing an unsupported special op (lgamma) recovers via
# node_fallback while still updating caller storage and view alias in place.
def inplace_with_special(a, b):
    a.add_(torch.lgamma(b.abs() + 1.0))
    return a

base2 = torch.randn(16, 16, device="cuda")
alias2 = base2.view(256)
expected2 = base2.clone() + torch.lgamma(b.abs() + 1.0)
rec2 = FallbackRecorder()
backend2 = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec2
)
out2 = torch.compile(inplace_with_special, backend=backend2)(base2, b)
summary2 = rec2.summary()

print(json.dumps({
    "compiled_count": compiled_count,
    "same_storage": out.data_ptr() == base.data_ptr(),
    "alias_updated": torch.allclose(alias, expected.view(256)),
    "out_match": torch.allclose(out, expected),
    "cats": list(summary["by_category"].keys()),
    "same_storage_fb": out2.data_ptr() == base2.data_ptr(),
    "alias_updated_fb": torch.allclose(alias2, expected2.view(256)),
    "out_match_fb": torch.allclose(out2, expected2, atol=1e-4, rtol=1e-4),
    "cats_fb": list(summary2["by_category"].keys()),
}))
""",
        cache_dir,
    )
    assert result["compiled_count"] > 0
    assert result["same_storage"] is True
    assert result["alias_updated"] is True
    assert result["out_match"] is True
    assert result["cats"] == []
    assert result["same_storage_fb"] is True
    assert result["alias_updated_fb"] is True
    assert result["out_match_fb"] is True
    assert "node_fallback" in result["cats_fb"]
    assert "region_fallback" not in result["cats_fb"]


def test_lifted_float64_cpu_scalar_stays_on_cubecl_in_graceful_mode(cache_dir):
    """Pure CUDA graph with a Dynamo-lifted 0-d CPU float64 scalar must not regress to fallback."""
    result = run_python(
        """
import functools
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

def rms_scale(x, eps):
    return x * torch.rsqrt((x.float() * x.float()).mean(dim=-1, keepdim=True) + eps).to(x.dtype)

rec = FallbackRecorder()
backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
)
x = torch.randn(16, 64, dtype=torch.bfloat16, device="cuda")
before = kernels.COMPILER_INVOCATIONS
out = torch.compile(rms_scale, backend=backend, dynamic=True)(x, 1e-6)
compiled = kernels.COMPILER_INVOCATIONS > before
fb_cats = [
    e.category
    for e in rec.accepted_events()
    if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
]
print(json.dumps({
    "match": torch.allclose(out, rms_scale(x, 1e-6), atol=1e-2, rtol=1e-2),
    "compiled": compiled,
    "fb_cats": fb_cats,
}))
""",
        cache_dir,
    )
    assert result == {"match": True, "compiled": True, "fb_cats": []}


def test_dynamic_shapes_across_fallback_boundary(cache_dir):
    """dynamic=True graph with Max() symbolic strides across inner_graph_fallback matches eager."""
    result = run_python(
        """
import functools
from torch._inductor.virtualized import V
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import codegen as cc
from cubecl_torch.inductor.fallback import FallbackRecorder

def fn(x):
    # Slicing emits Max(1, s - 1) symbolic strides, exercising SymExprPrinter in post_compile.
    s = x[1:, 1:]
    return torch.sin(s) + s * 0.5

# Force backward inner_graph_fallback post-pre-fusion so EagerFallbackOutputCode.post_compile
# exercises SymExprPrinter over Max(1, s - 1) symbolic strides across dynamic shapes.
orig_codegen = cc.CubeCLScheduling.codegen_node
def fail_bwd_codegen(self, node):
    if getattr(V.graph, "is_backward", False):
        raise UnsupportedCubeCL("simulated backward codegen refusal")
    return orig_codegen(self, node)

rec = FallbackRecorder()
backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
)
cc.CubeCLScheduling.codegen_node = fail_bwd_codegen
try:
    compiled = torch.compile(fn, backend=backend, dynamic=True)
    matches = []
    for shape in ((8, 16), (13, 29), (4, 64)):
        x = torch.randn(shape, device="cuda", requires_grad=True)
        y = compiled(x)
        y.sum().backward()
        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = fn(x_ref)
        y_ref.sum().backward()
        matches.append(
            torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4)
            and torch.allclose(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
        )
finally:
    cc.CubeCLScheduling.codegen_node = orig_codegen
print(json.dumps({
    "matches": matches,
    "cats": sorted(rec.summary()["by_category"].keys()),
}))
""",
        cache_dir,
    )
    assert result["matches"] == [True, True, True]
    assert "inner_graph_fallback" in result["cats"]


def test_triton_missing_recovery_only_when_triton_free(cache_dir):
    """Simulated TritonMissing recovers on clean ATen graph, propagates on Triton wrapper graph."""
    result = run_python(
        """
import functools
import sys
from torch._inductor.exc import TritonMissing
from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_functional
from cubecl_torch.inductor import backend as cb
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1. Eligible clean graph raising TritonMissing -> recovers cleanly, GIL=False, triton absent.
rec_ok = FallbackRecorder()
g_ok = torch.fx.Graph()
x_node = g_ok.placeholder("x")
y_node = g_ok.call_function(torch.ops.aten.add.Tensor, (x_node, 2.0))
g_ok.output((y_node,))
gm_ok = torch.fx.GraphModule({}, g_ok)

orig_compile = cb._compile
def raise_triton_missing(*args, **kwargs):
    raise TritonMissing(None)

cb._compile = raise_triton_missing
try:
    x = torch.randn(8, device="cuda")
    wrapped = cb.compile_backend(gm_ok, [x], fallback="graceful", provenance=rec_ok)
    (out,) = wrapped(x)
    ok_match = torch.allclose(out, x + 2.0)
    ok_cats = list(rec_ok.summary()["by_category"].keys())

    # 2. Graph with Triton user kernel wrapper raising TritonMissing -> MUST propagate!
    rec_bad = FallbackRecorder()
    g_bad = torch.fx.Graph()
    xb = g_bad.placeholder("x")
    yb = g_bad.call_function(triton_kernel_wrapper_functional, (), {"kernel_idx": 0})
    g_bad.output((yb,))
    gm_bad = torch.fx.GraphModule({}, g_bad)
    bad_caught = None
    try:
        cb.compile_backend(gm_bad, [x], fallback="graceful", provenance=rec_bad)
    except TritonMissing:
        bad_caught = "TritonMissing"
finally:
    cb._compile = orig_compile

print(json.dumps({
    "ok_match": ok_match,
    "ok_cats": ok_cats,
    "bad_caught": bad_caught,
    "bad_events": len(rec_bad.accepted_events()),
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    assert result == {
        "ok_match": True,
        "ok_cats": ["region_fallback"],
        "bad_caught": "TritonMissing",
        "bad_events": 0,
        "gil": False,
        "triton_loaded": False,
    }
