"""Unit tests for fallback policy, independent CPU policy, Gate A/B eligibility, and provenance."""

from __future__ import annotations

import pytest

from cubecl_torch.testing.fixtures import run_python


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("fallback-policy-cache")


def test_resolve_policies_and_invalid_configs(cache_dir):
    result = run_python(
        """
from cubecl_torch.inductor import fallback as fb

assert fb.resolve_policies() == ("strict", "strict")
assert fb.resolve_policies(fallback="graceful") == ("graceful", "auto")
assert fb.resolve_policies(fallback="strict", cpu_policy="aten") == ("strict", "aten")
assert fb.resolve_policies(fallback="strict", cpu_policy="cpp") == ("strict", "cpp")
assert fb.resolve_policies(fallback="graceful", cpu_policy="strict") == ("graceful", "strict")

errors = []
for kw in (
    {"fallback": "bogus"},
    {"cpu_policy": "bogus"},
    {"rejections": "bogus"},
    {"fallback": "graceful", "rejections": "all"},
):
    try:
        fb.resolve_policies(**kw)
    except ValueError as exc:
        errors.append(str(exc))
print(json.dumps({"n_errors": len(errors)}))
""",
        cache_dir,
    )
    assert result == {"n_errors": 4}


def test_gate_a_exception_eligibility(cache_dir):
    result = run_python(
        """
from torch._dynamo.exc import RestartAnalysis
from torch._inductor.exc import InductorError, TritonMissing
from cubecl_torch.compiler.errors import (
    MalformedDescriptor,
    UnsupportedCubeCL,
    UnsupportedPolicyContract,
)
from cubecl_torch.inductor import fallback as fb, rejections
from cubecl_torch.inductor.availability import CubeCLBackendUnavailable
from cubecl_torch.runtime.launch import LaunchContractError

def wrap(exc):
    err = InductorError.__new__(InductorError)
    err.inner_exception = exc
    return err

recoverable = [
    fb.classify_recoverable_exception(UnsupportedCubeCL("op digamma")),
    fb.classify_recoverable_exception(wrap(UnsupportedCubeCL("wrapped op"))),
    fb.classify_recoverable_exception(TritonMissing(None)),
    fb.classify_recoverable_exception(wrap(TritonMissing(None))),
]
non_recoverable = [
    fb.classify_recoverable_exception(RestartAnalysis()),
    fb.classify_recoverable_exception(wrap(RestartAnalysis())),
    fb.classify_recoverable_exception(UnsupportedPolicyContract("align_random_eager")),
    fb.classify_recoverable_exception(wrap(UnsupportedPolicyContract("strict numerics"))),
    fb.classify_recoverable_exception(rejections.Stop("scan stop")),
    fb.classify_recoverable_exception(CubeCLBackendUnavailable("missing binary")),
    fb.classify_recoverable_exception(wrap(CubeCLBackendUnavailable("missing binary"))),
    fb.classify_recoverable_exception(MalformedDescriptor("bad schema")),
    fb.classify_recoverable_exception(LaunchContractError("layout", "layout mismatch")),
    fb.classify_recoverable_exception(RuntimeError("internal bug")),
    fb.classify_recoverable_exception(ValueError("bad arg")),
]
print(json.dumps({
    "recoverable": [r[0] if r else None for r in recoverable],
    "non_recoverable": non_recoverable,
}))
""",
        cache_dir,
    )
    assert result["recoverable"] == [
        "unsupported_cubecl",
        "unsupported_cubecl",
        "triton_missing",
        "triton_missing",
    ]
    assert all(x is None for x in result["non_recoverable"])


def test_gate_b_replacement_path_eligibility(cache_dir):
    result = run_python(
        """
import torch._inductor.lowering  # registers prims.inductor_*
from torch._higher_order_ops.triton_kernel_wrap import (
    triton_kernel_wrapper_functional,
)
from torch._ops import HigherOrderOperator
from cubecl_torch.inductor import fallback as fb

# 1. Clean ATen graph -> eligible
g_clean = torch.fx.Graph()
x = g_clean.placeholder("x")
y = g_clean.call_function(torch.ops.aten.add.Tensor, (x, x))
g_clean.output((y,))
gm_clean = torch.fx.GraphModule({}, g_clean)
ok_clean, _ = fb.verify_eager_replacement(gm_clean)

# 2. Triton kernel wrapper -> rejected
g_triton = torch.fx.Graph()
x = g_triton.placeholder("x")
y = g_triton.call_function(triton_kernel_wrapper_functional, (), {"kernel_idx": 0})
g_triton.output((y,))
gm_triton = torch.fx.GraphModule({}, g_triton)
ok_triton, why_triton = fb.verify_eager_replacement(gm_triton)

# 3. Inductor-internal prims.inductor_random -> rejected
g_prim = torch.fx.Graph()
s = g_prim.placeholder("seed")
y = g_prim.call_function(torch.ops.prims.inductor_random.default, ((4,), s, "randn"))
g_prim.output((y,))
gm_prim = torch.fx.GraphModule({}, g_prim)
ok_prim, why_prim = fb.verify_eager_replacement(gm_prim)

# 4. Unverified HigherOrderOperator -> rejected
class _UnverifiedHOP(HigherOrderOperator):
    def __call__(self, *args, **kwargs):
        return args

custom_hop = _UnverifiedHOP("custom_unverified_hop")
g_hop = torch.fx.Graph()
x = g_hop.placeholder("x")
y = g_hop.call_function(custom_hop, (x,))
g_hop.output((y,))
gm_hop = torch.fx.GraphModule({}, g_hop)
ok_hop, why_hop = fb.verify_eager_replacement(gm_hop)

# 5. Verified Triton-free HOP (flex_attention) with clean nested subgraph -> eligible
g_score = torch.fx.Graph()
a = g_score.placeholder("score")
g_score.output((a,))
gm_score = torch.fx.GraphModule({}, g_score)
g_flex = torch.fx.Graph()
q = g_flex.placeholder("q")
sub = g_flex.get_attr("score_mod")
y = g_flex.call_function(torch.ops.higher_order.flex_attention, (q, sub))
g_flex.output((y,))
gm_flex = torch.fx.GraphModule({"score_mod": gm_score}, g_flex)
ok_flex, _ = fb.verify_eager_replacement(gm_flex)

# 6. Nested subgraph with Inductor prim -> rejected recursively
g_outer = torch.fx.Graph()
q = g_outer.placeholder("q")
sub_bad = g_outer.get_attr("bad_sub")
y = g_outer.call_function(torch.ops.higher_order.invoke_subgraph, (sub_bad, "id", q))
g_outer.output((y,))
gm_outer = torch.fx.GraphModule({"bad_sub": gm_prim}, g_outer)
ok_nested, why_nested = fb.verify_eager_replacement(gm_outer)

print(json.dumps({
    "ok_clean": ok_clean,
    "ok_triton": ok_triton, "why_triton": why_triton,
    "ok_prim": ok_prim, "why_prim": why_prim,
    "ok_hop": ok_hop, "why_hop": why_hop,
    "ok_flex": ok_flex,
    "ok_nested": ok_nested, "why_nested": why_nested,
}))
""",
        cache_dir,
    )
    assert result["ok_clean"] is True
    assert result["ok_triton"] is False
    assert "Triton" in result["why_triton"]
    assert result["ok_prim"] is False
    assert "inductor_random" in result["why_prim"]
    assert result["ok_hop"] is False
    assert "custom_unverified_hop" in result["why_hop"]
    assert result["ok_flex"] is True
    assert result["ok_nested"] is False
    assert "inductor_random" in result["why_nested"]


def test_cpu_auto_probes_usable_compilation_and_caches(cache_dir):
    result = run_python(
        """
from cubecl_torch.inductor import fallback as fb

calls = []
def fake_probe_fail():
    calls.append("fail")
    return False

def fake_probe_ok():
    calls.append("ok")
    return True

fb._reset_cpu_probe_cache()
orig = fb._probe_cpp_codegen_usable
try:
    fb._probe_cpp_codegen_usable = fake_probe_fail
    r1 = fb.resolve_cpu_backend("auto")
    r2 = fb.resolve_cpu_backend("auto")
    fb._reset_cpu_probe_cache()
    fb._probe_cpp_codegen_usable = fake_probe_ok
    r3 = fb.resolve_cpu_backend("auto")
    r4 = fb.resolve_cpu_backend("auto")
finally:
    fb._probe_cpp_codegen_usable = orig
    fb._reset_cpu_probe_cache()

print(json.dumps({"r": [r1, r2, r3, r4], "calls": calls}))
""",
        cache_dir,
    )
    assert result == {"r": ["aten", "aten", "cpp", "cpp"], "calls": ["fail", "ok"]}


def test_cpu_auto_unmocked_probe_and_nop_node_and_meta_only_op(cache_dir):
    """Unmocked cpu_policy='auto' probe runs without config error; NopKernel skipped; Meta-only op rejected."""
    result = run_python(
        """
import os
import sys
from torch._inductor.scheduler import NopKernelSchedulerNode
from cubecl_torch.inductor import fallback as fb

# 1. Real unmocked probe returns a valid mode ("aten" or "cpp"), restores env, keeps GIL off.
env_before = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
fb._reset_cpu_probe_cache()
mode = fb.resolve_cpu_backend("auto")
env_after = os.environ.get("TORCHINDUCTOR_CACHE_DIR")

# 2. NopKernelSchedulerNode must never inflate inductor_extern or cpu_execution.
nop = NopKernelSchedulerNode.__new__(NopKernelSchedulerNode)
nop.node = object()
cpu_t, ext_t = fb.classify_extern_nodes([nop])

# 3. Meta-only custom op (no CPU/CUDA/Composite kernel) is rejected by Gate B.
lib = torch.library.Library("cubecl_test_meta_only", "DEF")
lib.define("meta_only_op(Tensor x) -> Tensor")
lib_meta = torch.library.Library("cubecl_test_meta_only", "IMPL", "Meta")
lib_meta.impl("meta_only_op", lambda x: torch.empty_like(x))
g_meta = torch.fx.Graph()
x = g_meta.placeholder("x")
y = g_meta.call_function(torch.ops.cubecl_test_meta_only.meta_only_op.default, (x,))
g_meta.output((y,))
gm_meta = torch.fx.GraphModule({}, g_meta)
ok_meta, why_meta = fb.verify_eager_replacement(gm_meta)

print(json.dumps({
    "mode": mode,
    "env_preserved": env_before == env_after,
    "gil": sys._is_gil_enabled(),
    "cpu_t": cpu_t,
    "ext_t": ext_t,
    "ok_meta": ok_meta,
    "why_meta": why_meta,
}))
""",
        cache_dir,
    )
    assert result["mode"] in ("aten", "cpp")
    assert result["env_preserved"] is True
    assert result["gil"] is False
    assert result["cpu_t"] == []
    assert result["ext_t"] == []
    assert result["ok_meta"] is False
    assert "meta_only_op" in result["why_meta"]


def test_recorder_thread_safety_and_diagnostic_isolation(cache_dir):
    result = run_python(
        """
import threading
from cubecl_torch.inductor.fallback import FallbackRecorder

rec = FallbackRecorder()

def worker(i):
    rec.record_accepted("inductor_extern", phase="fwd", reason="inductor_extern", target="mm", region_index=i)
    rec.record_accepted("cpu_execution", phase="fwd", reason="cpu_device_dispatch", target="DeviceCopy", region_index=i)
    rec.record_accepted("inner_graph_fallback", phase="bwd", reason="multi-dim", target="bwd_gm.forward", region_index=i)
    rec.record_execution("inner_graph_fallback", 1.5)
    # Failed attempts must stay strictly in recovery_attempts diagnostics.
    rec.record_recovery_attempt(phase="bwd", attempt=1, outcome="failed", reasons=["bad origin"], region_index=i)

threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()

summary = rec.summary()
print(json.dumps(summary))
""",
        cache_dir,
    )
    assert result["by_category"] == {
        "inductor_extern": {"events": 8, "count": 8},
        "cpu_execution": {"events": 8, "count": 8},
        "inner_graph_fallback": {"events": 8, "count": 8},
    }
    # Only fallback categories (not inductor_extern / cpu_execution / recovery_attempts) appear in by_reason.
    assert result["by_reason"] == {"multi-dim": 8}
    assert result["execution"]["inner_graph_fallback"]["calls"] == 8
    assert result["execution"]["inner_graph_fallback"]["host_ms"] == pytest.approx(12.0)
    assert len(result["recovery_attempts"]) == 8
