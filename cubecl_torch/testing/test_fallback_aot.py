"""AOT OutputCode adapter, lazy backward lifetime, saved-tensor layout, Gate B, and no-retry tests."""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("fallback-aot-cache")


def test_output_code_protocol_and_aot_cache_bypass(cache_dir):
    result = run_python(
        """
from torch._functorch._aot_autograd.autograd_cache import BypassAOTAutogradCache
from torch._guards import TracingContext
from torch._inductor.output_code import OutputCode
from torch._inductor.utils import BoxedBool
from cubecl_torch.inductor.fallback import FallbackRecorder, make_eager_fallback_output_code

g = torch.fx.Graph()
x = g.placeholder("x")
y = g.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
y.meta["val"] = torch.empty((4, 8), device="cuda")
g.output((y,))
gm = torch.fx.GraphModule({}, g)

rec = FallbackRecorder()
code = make_eager_fallback_output_code(
    gm, phase="bwd", reason="test reason", recorder=rec, region_index=0
)
assert isinstance(code, OutputCode)
assert getattr(code, "_boxed_call", False) is True
assert code._fx_graph_cache_key is None

# prepare_for_serialization must bypass AOT cache rather than poisoning it.
bypass_raised = False
try:
    code.prepare_for_serialization()
except BypassAOTAutogradCache:
    bypass_raised = True

# post_compile disables cudagraphs and populates output_strides when TracingContext requests them.
cg = BoxedBool(True)
code.post_compile([torch.empty((4, 8), device="cuda")], None, {"cudagraphs": cg})
code.set_triton_bundle(None)

inp = torch.randn((4, 8), device="cuda")
(out,) = code([inp])
match = torch.allclose(out, inp + 1.0)
summary = rec.summary()
print(json.dumps({
    "bypass_raised": bypass_raised,
    "cg_after": bool(cg),
    "match": match,
    "calls": summary["execution"]["inner_graph_fallback"]["calls"],
}))
""",
        cache_dir,
    )
    assert result == {
        "bypass_raised": True,
        "cg_after": False,
        "match": True,
        "calls": 1,
    }


def test_independent_cubecl_forward_and_lazy_backward_fallback(cache_dir):
    """Forward compiles on CubeCL; lazy backward falls back to inner_graph_fallback after compile_backend returns."""
    result = run_python(
        """
import functools
import torch._functorch.config
from torch._inductor.virtualized import V
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import codegen, kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

# Explicitly test PyTorch's default lazy backward lowering.
torch._functorch.config.force_non_lazy_backward_lowering = False

rec = FallbackRecorder()
conv = torch.nn.Conv2d(8, 8, 3, padding=1, bias=True, device="cuda")

def model(x):
    return (conv(x).relu() * 2.0)

x_ref = torch.randn(2, 8, 8, 8, device="cuda", requires_grad=True)
y_ref = model(x_ref)
y_ref.sum().backward()
ref_gx = x_ref.grad.clone()
ref_gw = conv.weight.grad.clone()
ref_gb = conv.bias.grad.clone()
conv.zero_grad()

# Force a post-pre-fusion codegen refusal ONLY in backward so we directly test
# lazy backward inner_graph_fallback independent of Pass 1/Pass 2 node recovery.
orig_codegen = codegen.CubeCLScheduling.codegen_node
def fail_bwd_codegen(self, node):
    if getattr(V.graph, "is_backward", False):
        raise UnsupportedCubeCL("simulated backward codegen refusal")
    return orig_codegen(self, node)

x = x_ref.detach().clone().requires_grad_(True)
backend = functools.partial(
    ci.compile_backend,
    tuning="baseline",
    fallback="graceful",
    provenance=rec,
    region_index=0,
)
codegen.CubeCLScheduling.codegen_node = fail_bwd_codegen
try:
    before = kernels.COMPILER_INVOCATIONS
    compiled = torch.compile(model, backend=backend)
    y = compiled(x)
    fwd_compiles = kernels.COMPILER_INVOCATIONS - before
    # Before backward runs, no bwd fallback event exists yet (lazy backward!).
    pre_bwd_events = [(e.category, e.phase) for e in rec.accepted_events()]

    y.sum().backward()
    post_bwd_events = [(e.category, e.phase) for e in rec.accepted_events()]
finally:
    codegen.CubeCLScheduling.codegen_node = orig_codegen

print(json.dumps({
    "fwd_compiles": fwd_compiles,
    "pre_bwd_fb": [e for e in pre_bwd_events if e[0] == "inner_graph_fallback"],
    "post_bwd_fb": [e for e in post_bwd_events if e[0] == "inner_graph_fallback"],
    "out_match": torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4),
    "gx_match": torch.allclose(x.grad, ref_gx, atol=1e-4, rtol=1e-4),
    "gw_match": torch.allclose(conv.weight.grad, ref_gw, atol=1e-4, rtol=1e-4),
    "gb_match": torch.allclose(conv.bias.grad, ref_gb, atol=1e-4, rtol=1e-4),
    "exec_calls": rec.summary()["execution"].get("inner_graph_fallback", {}).get("calls", 0),
}))
""",
        cache_dir,
    )
    assert result["fwd_compiles"] > 0
    assert result["pre_bwd_fb"] == []
    assert result["post_bwd_fb"] == [["inner_graph_fallback", "bwd"]]
    assert result["out_match"] is True
    assert result["gx_match"] is True
    assert result["gw_match"] is True
    assert result["gb_match"] is True
    assert result["exec_calls"] == 1


def test_proactive_saved_tensor_layout_under_lazy_backward_with_conv_and_view(
    cache_dir,
):
    """Static conv + permute/view across saved tensors works even when layout_optimization=True globally."""
    result = run_python(
        """
import functools
import torch._functorch.config
from torch._inductor import config as inductor_config
from torch._inductor.virtualized import V
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import codegen
from cubecl_torch.inductor.fallback import FallbackRecorder

torch._functorch.config.force_non_lazy_backward_lowering = False

conv1 = torch.nn.Conv2d(16, 16, 3, padding=1, bias=True, device="cuda")
conv2 = torch.nn.Conv2d(16, 16, 3, padding=1, bias=True, device="cuda")

def model(x):
    h = conv1(x).relu()
    # Non-contiguous view + reshape/view pattern across saved activations.
    h2 = h.permute(0, 2, 3, 1).contiguous().view(x.shape[0], -1, 16).view(x.shape[0], 8, 8, 16).permute(0, 3, 1, 2)
    return conv2(h2) * (h + 1.0)

x_ref = torch.randn(2, 16, 8, 8, device="cuda", requires_grad=True)
y_ref = model(x_ref)
y_ref.sum().backward()
ref_gx = x_ref.grad.clone()
ref_gb1 = conv1.bias.grad.clone()
ref_gb2 = conv2.bias.grad.clone()
conv1.zero_grad()
conv2.zero_grad()

orig_codegen = codegen.CubeCLScheduling.codegen_node
def fail_bwd_codegen(self, node):
    if getattr(V.graph, "is_backward", False):
        raise UnsupportedCubeCL("simulated backward codegen refusal")
    return orig_codegen(self, node)

rec = FallbackRecorder()
x = x_ref.detach().clone().requires_grad_(True)
backend = functools.partial(
    ci.compile_backend,
    tuning="baseline",
    fallback="graceful",
    provenance=rec,
)
codegen.CubeCLScheduling.codegen_node = fail_bwd_codegen
try:
    with inductor_config.patch({"layout_optimization": True, "force_layout_optimization": True}):
        compiled = torch.compile(model, backend=backend)
        y = compiled(x)
        y.sum().backward()
finally:
    codegen.CubeCLScheduling.codegen_node = orig_codegen

print(json.dumps({
    "out_match": torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4),
    "gx_match": torch.allclose(x.grad, ref_gx, atol=1e-4, rtol=1e-4),
    "gb1_match": torch.allclose(conv1.bias.grad, ref_gb1, atol=1e-4, rtol=1e-4),
    "gb2_match": torch.allclose(conv2.bias.grad, ref_gb2, atol=1e-4, rtol=1e-4),
    "bwd_fallback": any(
        e.category == "inner_graph_fallback" and e.phase == "bwd"
        for e in rec.accepted_events()
    ),
}))
""",
        cache_dir,
    )
    assert result == {
        "out_match": True,
        "gx_match": True,
        "gb1_match": True,
        "gb2_match": True,
        "bwd_fallback": True,
    }


def test_gate_b_escalation_for_decomposed_inductor_random_prim(cache_dir):
    """rand_like decomposes to prims.inductor_random in sub_gm -> Gate B rejects inner -> escalates to region_fallback."""
    result = run_python(
        """
import functools
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import codegen
from cubecl_torch.inductor.fallback import FallbackRecorder

rec = FallbackRecorder()
def fn(x):
    # rand_like(float32) decomposes via fast_random_decomps into prims.inductor_random.default.
    return torch.rand_like(x) + x

orig_codegen = codegen.CubeCLScheduling.codegen_node
def fail_codegen(self, node):
    raise UnsupportedCubeCL("simulated inner codegen refusal")

x = torch.randn(16, 16, device="cuda")
backend = functools.partial(
    ci.compile_backend,
    tuning="baseline",
    fallback="graceful",
    provenance=rec,
)
codegen.CubeCLScheduling.codegen_node = fail_codegen
try:
    out = torch.compile(fn, backend=backend)(x)
finally:
    codegen.CubeCLScheduling.codegen_node = orig_codegen
cats = [e.category for e in rec.accepted_events()]
print(json.dumps({
    "shape_ok": list(out.shape) == [16, 16] and out.device.type == "cuda",
    "cats": cats,
}))
""",
        cache_dir,
    )
    assert result["shape_ok"] is True
    assert "region_fallback" in result["cats"]
    assert "inner_graph_fallback" not in result["cats"]


def test_gate_b_failure_in_lazy_backward_propagates_cleanly(cache_dir):
    """If lazy backward fails Gate B, it must propagate rather than wrapping a broken OutputCode."""
    result = run_python(
        """
import functools
import torch._functorch.config
from torch._inductor.virtualized import V
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import codegen, fallback as fb

torch._functorch.config.force_non_lazy_backward_lowering = False
conv = torch.nn.Conv2d(4, 4, 3, padding=1, bias=True, device="cuda")

def model(x):
    return conv(x).relu()

orig_verify = fb.verify_eager_replacement
def reject_inner(gm, **kw):
    return (False, "simulated non-eager inner prim")

orig_codegen = codegen.CubeCLScheduling.codegen_node
def fail_bwd_codegen(self, node):
    if getattr(V.graph, "is_backward", False):
        raise UnsupportedCubeCL("simulated backward codegen refusal")
    return orig_codegen(self, node)

rec = fb.FallbackRecorder()
x = torch.randn(2, 4, 8, 8, device="cuda", requires_grad=True)
backend = functools.partial(
    ci.compile_backend,
    tuning="baseline",
    fallback="graceful",
    provenance=rec,
)
codegen.CubeCLScheduling.codegen_node = fail_bwd_codegen
try:
    compiled = torch.compile(model, backend=backend)
    y = compiled(x)

    caught = None
    fb.verify_eager_replacement = reject_inner
    try:
        y.sum().backward()
    except Exception as exc:
        caught = type(fb.unwrap_inductor_exception(exc)).__name__
    finally:
        fb.verify_eager_replacement = orig_verify
finally:
    codegen.CubeCLScheduling.codegen_node = orig_codegen

print(json.dumps({
    "caught": caught,
    "fb_events": len([e for e in rec.accepted_events() if e.category == "inner_graph_fallback"]),
}))
""",
        cache_dir,
    )
    assert result == {"caught": "UnsupportedCubeCL", "fb_events": 0}


def test_zero_execution_time_retry_on_runtime_error(cache_dir):
    """Runtime/launch errors must propagate immediately without re-executing earlier side effects."""
    result = run_python(
        """
import functools
from cubecl_torch.inductor.fallback import FallbackRecorder
from cubecl_torch.runtime.launch import LaunchContractError

calls = []
def fn(x):
    calls.append(1)
    return (x + 1.0) * 2.0

rec = FallbackRecorder()
backend = functools.partial(
    ci.compile_backend,
    tuning="baseline",
    fallback="graceful",
    provenance=rec,
)
compiled = torch.compile(fn, backend=backend)
x = torch.randn(16, device="cuda")
_ = compiled(x)  # warm compile

# Inject a runtime LaunchContractError on the compiled launch path.
from cubecl_torch.inductor import tuning as _tuning
orig_call = _tuning.AutotunedKernel.__call__
launch_attempts = []
def fail_launch(self, *args, **kwargs):
    launch_attempts.append(1)
    raise LaunchContractError("layout", "simulated runtime launch mismatch")

caught = None
_tuning.AutotunedKernel.__call__ = fail_launch
try:
    compiled(x)
except Exception as exc:
    caught = type(exc).__name__
finally:
    _tuning.AutotunedKernel.__call__ = orig_call

print(json.dumps({
    "caught": caught,
    "launch_attempts": len(launch_attempts),
    "fb_events": [e.category for e in rec.accepted_events() if e.category in ("inner_graph_fallback", "region_fallback")],
}))
""",
        cache_dir,
    )
    assert result == {
        "caught": "LaunchContractError",
        "launch_attempts": 1,
        "fb_events": [],
    }


def test_snapshot_preserves_live_module_state_on_region_and_inner_fallback(cache_dir):
    """F02: Graph snapshotting preserves live registered buffers/params on both region and inner fallback."""
    result = run_python(
        """
import functools
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import backend as cb
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1. Region fallback mutating a module-owned registered buffer (get_attr) must update the live buffer.
#    Use an unsupported uint16 input so pre-AOT check_graph triggers region_fallback now that
#    ordinary user-visible mutations (self.buf.add_(x)) compile natively on CubeCL (4z8.9).
class StatefulBufferMod(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("buf", torch.ones(8, device="cuda"))

    def forward(self, x, tag):
        self.buf.add_(x)
        return self.buf * 2.0 + tag.to(torch.float32)

mod = StatefulBufferMod()
buf_ptr_before = mod.buf.data_ptr()
rec_reg = FallbackRecorder()
backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_reg
)
x = torch.full((8,), 3.0, device="cuda")
tag = torch.zeros(8, device="cuda", dtype=torch.uint16)
out = torch.compile(mod, backend=backend)(x, tag)
region_same_ptr = mod.buf.data_ptr() == buf_ptr_before
region_buf_val = mod.buf.detach().cpu().tolist()
region_out_val = out.detach().cpu().tolist()
region_cats = [e.category for e in rec_reg.accepted_events()]

# 2. Inner compilation that mutates gm.graph in place before raising UnsupportedCubeCL
#    must still wrap the untouched pre-lowering sub_gm_orig with live buffer identity.
class InnerBufRoot(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("state", torch.full((4,), 10.0, device="cuda"))

root = InnerBufRoot()
state_ptr_before = root.state.data_ptr()
g = torch.fx.Graph()
x_node = g.placeholder("x")
s_node = g.get_attr("state")
add_node = g.call_function(torch.ops.aten.add.Tensor, (s_node, x_node))
g.output((add_node,))
inner_gm = torch.fx.GraphModule(root, g)

def mutating_failing_inner(gm, example_inputs, *args, **kwargs):
    # Mutate gm.graph in place (as post_grad_passes can) before failing.
    for n in list(gm.graph.nodes):
        if n.op == "call_function":
            n.target = torch.ops.aten.mul.Tensor
    gm.recompile()
    raise UnsupportedCubeCL("simulated post-grad unsupported op")

rec_inner = FallbackRecorder()
wrapped_inner = cb._graceful_graph(
    mutating_failing_inner,
    recorder=rec_inner,
    staged_recorder=None,
    region_index=0,
    synchronous_box=[False],
    escalation_box=None,
)
sample = torch.full((4,), 2.0, device="cuda")
code = wrapped_inner(inner_gm, [sample])
(inner_out,) = code([sample])
inner_val = inner_out.detach().cpu().tolist()
inner_same_ptr = code.gm.state.data_ptr() == state_ptr_before

# 3. Nested GraphModule owning extra_buf referenced only from the outer graph via get_attr("sub.extra_buf").
from cubecl_torch.inductor.fallback import snapshot_graph_module

g_sub = torch.fx.Graph()
xs = g_sub.placeholder("x")
ys = g_sub.call_function(torch.ops.aten.relu.default, (xs,))
g_sub.output(ys)
sub_gm = torch.fx.GraphModule({}, g_sub)
sub_gm.register_buffer("extra_buf", torch.full((4,), 5.0, device="cuda"))
extra_ptr = sub_gm.extra_buf.data_ptr()

g_outer = torch.fx.Graph()
xo = g_outer.placeholder("x")
h = g_outer.call_module("sub", (xo,))
eb = g_outer.get_attr("sub.extra_buf")
yo = g_outer.call_function(torch.ops.aten.add.Tensor, (h, eb))
g_outer.output((yo,))
outer_root = torch.nn.Module()
outer_root.sub = sub_gm
outer_gm = torch.fx.GraphModule(outer_root, g_outer)
snap_outer = snapshot_graph_module(outer_gm)
(nested_out,) = snap_outer(torch.full((4,), 2.0, device="cuda"))
nested_val = nested_out.detach().cpu().tolist()
nested_same_ptr = snap_outer.sub.extra_buf.data_ptr() == extra_ptr

print(json.dumps({
    "region_same_ptr": region_same_ptr,
    "region_buf_val": region_buf_val,
    "region_out_val": region_out_val,
    "region_cats": region_cats,
    "inner_val": inner_val,
    "inner_same_ptr": inner_same_ptr,
    "nested_val": nested_val,
    "nested_same_ptr": nested_same_ptr,
}))
""",
        cache_dir,
    )
    assert result["region_same_ptr"] is True
    assert result["region_buf_val"] == [4.0] * 8
    assert result["region_out_val"] == [8.0] * 8
    assert result["region_cats"] == ["region_fallback"]
    assert result["inner_val"] == [12.0] * 4
    assert result["inner_same_ptr"] is True
    assert result["nested_val"] == [7.0] * 4
    assert result["nested_same_ptr"] is True


def test_dynamic_lazy_backward_gate_b_escalation_not_swallowed_by_aot(cache_dir):
    """Under dynamic=True + lazy backward, Gate B escalation is captured via escalation_box and stages provenance (F04)."""
    result = run_python(
        """
import functools
import torch._functorch.config
from torch._inductor.virtualized import V
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import codegen, fallback as fb

torch._functorch.config.force_non_lazy_backward_lowering = False
conv = torch.nn.Conv2d(4, 4, 3, padding=1, bias=True, device="cuda")

def model(x):
    return conv(x).relu()

orig_verify = fb.verify_eager_replacement
def reject_inner_only(gm, **kw):
    # Inner AOT backward graph uses aten.convolution_backward; outer Dynamo graph uses conv2d.
    if any("convolution_backward" in str(n.target) for n in gm.graph.nodes):
        return (False, "simulated inner bwd Gate B failure")
    return orig_verify(gm, **kw)

orig_codegen = codegen.CubeCLScheduling.codegen_node
def fail_bwd_codegen(self, node):
    if getattr(V.graph, "is_backward", False):
        raise UnsupportedCubeCL("simulated backward codegen refusal")
    return orig_codegen(self, node)

rec = fb.FallbackRecorder()
x = torch.randn(2, 4, 8, 8, device="cuda", requires_grad=True)
x_ref = x.detach().clone().requires_grad_(True)
y_ref = model(x_ref)
y_ref.sum().backward()
ref_gx = x_ref.grad.clone()
conv.zero_grad()

fb.verify_eager_replacement = reject_inner_only
codegen.CubeCLScheduling.codegen_node = fail_bwd_codegen
try:
    backend = functools.partial(
        ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
    )
    compiled = torch.compile(model, backend=backend, dynamic=True)
    y = compiled(x)
    y.sum().backward()
finally:
    fb.verify_eager_replacement = orig_verify
    codegen.CubeCLScheduling.codegen_node = orig_codegen

cats = [e.category for e in rec.accepted_events()]
abandoned = [
    a for a in rec.recovery_attempts() if a.get("outcome") == "abandoned_by_region_fallback"
]
print(json.dumps({
    "out_match": torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4),
    "gx_match": torch.allclose(x.grad, ref_gx, atol=1e-4, rtol=1e-4),
    "cats": cats,
    "abandoned_count": len(abandoned),
    "abandoned_phases": sorted({a["phase"] for a in abandoned}),
}))
""",
        cache_dir,
    )
    assert result["out_match"] is True
    assert result["gx_match"] is True
    assert result["cats"] == ["region_fallback"]
    assert result["abandoned_count"] > 0
    assert result["abandoned_phases"] == ["fwd"]
