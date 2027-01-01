"""Unit tests for fallback policy, independent CPU policy, Gate A/B eligibility, and provenance."""

from __future__ import annotations

import pytest

from cubecl_torch.testing.fixtures import run_python


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("fallback-policy-cache")


@pytest.fixture(scope="module")
def policy_batch_results(cache_dir):
    """Run the 6 stateless policy/Gate-A/Gate-B/recorder checks in one isolated subprocess.

    Avoids 5 redundant Python+PyTorch boots while keeping the overlay-installed
    environment completely isolated from the pytest parent process.
    """
    return run_python(
        """
import threading
import torch._inductor.lowering  # registers prims.inductor_*
from torch._dynamo.exc import RestartAnalysis
from torch._higher_order_ops.triton_kernel_wrap import (
    triton_kernel_wrapper_functional,
)
from torch._inductor.exc import InductorError, TritonMissing
from torch._ops import HigherOrderOperator
from cubecl_torch.compiler.errors import (
    MalformedDescriptor,
    UnsupportedCubeCL,
    UnsupportedPolicyContract,
)
from cubecl_torch.inductor import fallback as fb, rejections
from cubecl_torch.inductor.availability import CubeCLBackendUnavailable
from cubecl_torch.inductor.fallback import FallbackRecorder
from cubecl_torch.runtime.launch import LaunchContractError

out = {}

# --- 1. resolve_policies and invalid configs ---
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
out["resolve_policies"] = {"n_errors": len(errors)}

# --- 2. Gate A exception eligibility ---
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
out["gate_a"] = {
    "recoverable": [r[0] if r else None for r in recoverable],
    "non_recoverable": non_recoverable,
}

# --- 3. Gate B replacement path eligibility ---
g_clean = torch.fx.Graph()
x = g_clean.placeholder("x")
y = g_clean.call_function(torch.ops.aten.add.Tensor, (x, x))
g_clean.output((y,))
gm_clean = torch.fx.GraphModule({}, g_clean)
ok_clean, _ = fb.verify_eager_replacement(gm_clean)

g_triton = torch.fx.Graph()
x = g_triton.placeholder("x")
y = g_triton.call_function(triton_kernel_wrapper_functional, (), {"kernel_idx": 0})
g_triton.output((y,))
gm_triton = torch.fx.GraphModule({}, g_triton)
ok_triton, why_triton = fb.verify_eager_replacement(gm_triton)

g_prim = torch.fx.Graph()
s = g_prim.placeholder("seed")
y = g_prim.call_function(torch.ops.prims.inductor_random.default, ((4,), s, "randn"))
g_prim.output((y,))
gm_prim = torch.fx.GraphModule({}, g_prim)
ok_prim, why_prim = fb.verify_eager_replacement(gm_prim)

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

g_outer = torch.fx.Graph()
q = g_outer.placeholder("q")
sub_bad = g_outer.get_attr("bad_sub")
y = g_outer.call_function(torch.ops.higher_order.invoke_subgraph, (sub_bad, "id", q))
g_outer.output((y,))
gm_outer = torch.fx.GraphModule({"bad_sub": gm_prim}, g_outer)
ok_nested, why_nested = fb.verify_eager_replacement(gm_outer)

out["gate_b_replacement"] = {
    "ok_clean": ok_clean,
    "ok_triton": ok_triton, "why_triton": why_triton,
    "ok_prim": ok_prim, "why_prim": why_prim,
    "ok_hop": ok_hop, "why_hop": why_hop,
    "ok_flex": ok_flex,
    "ok_nested": ok_nested, "why_nested": why_nested,
}

# --- 4. Gate B device-aware & conservative callables ---
lib = torch.library.Library("cubecl_test_cpu_only", "DEF")
lib.define("cpu_only_op(Tensor x) -> Tensor")
lib_cpu = torch.library.Library("cubecl_test_cpu_only", "IMPL", "CPU")
lib_cpu.impl("cpu_only_op", lambda x: x + 1)
cpu_op = torch.ops.cubecl_test_cpu_only.cpu_only_op.default

g_cpu = torch.fx.Graph()
xc = g_cpu.placeholder("x")
xc.meta["val"] = torch.empty(4, device="cpu")
yc = g_cpu.call_function(cpu_op, (xc,))
yc.meta["val"] = torch.empty(4, device="cpu")
g_cpu.output((yc,))
gm_cpu = torch.fx.GraphModule({}, g_cpu)
ok_cpu_on_cpu, _ = fb.verify_eager_replacement(gm_cpu)

g_nometa = torch.fx.Graph()
xn = g_nometa.placeholder("x")
yn = g_nometa.call_function(cpu_op, (xn,))
g_nometa.output((yn,))
gm_nometa = torch.fx.GraphModule({}, g_nometa)
ok_nometa_cpu, _ = fb.verify_eager_replacement(
    gm_nometa, example_inputs=[torch.empty(4, device="cpu")]
)
ok_op_cuda, why_op_cuda = fb.verify_op_eager_replacement(cpu_op, frozenset(("cuda",)))
ok_op_mixed, why_op_mixed = fb.verify_op_eager_replacement(
    cpu_op, frozenset(("cuda", "cpu")), exact_devices=True
)
lib_pkt = torch.library.Library("cubecl_test_pkt", "DEF")
lib_pkt.define("pkt(Tensor x) -> Tensor")
lib_pkt.define("pkt.other(Tensor x, int n) -> Tensor")
lib_pkt_cuda = torch.library.Library("cubecl_test_pkt", "IMPL", "CUDA")
lib_pkt_cuda.impl("pkt", lambda x: x)
lib_pkt_cpu = torch.library.Library("cubecl_test_pkt", "IMPL", "CPU")
lib_pkt_cpu.impl("pkt.other", lambda x, n: x + n)
g_pkt = torch.fx.Graph()
xp = g_pkt.placeholder("x")
yp = g_pkt.call_function(torch.ops.cubecl_test_pkt.pkt, (xp, 2))
g_pkt.output((yp,))
gm_pkt = torch.fx.GraphModule({}, g_pkt)
ok_pkt_cuda, why_pkt_cuda = fb.verify_eager_replacement(
    gm_pkt, default_devices=frozenset(("cuda",))
)
fa_op = torch.ops.aten._scaled_dot_product_flash_attention.default
ok_fa_cuda, _ = fb.verify_op_eager_replacement(fa_op, frozenset(("cuda", "cpu")), exact_devices=True)
ok_fa_cpu, why_fa_cpu = fb.verify_op_eager_replacement(fa_op, frozenset(("cpu",)))

def user_mystery_fn(x):
    return x

g_fn = torch.fx.Graph()
xf = g_fn.placeholder("x")
yf = g_fn.call_function(user_mystery_fn, (xf,))
g_fn.output((yf,))
gm_fn = torch.fx.GraphModule({}, g_fn)
ok_user_fn, why_user_fn = fb.verify_eager_replacement(gm_fn)

g_builtin_fn = torch.fx.Graph()
xb = g_builtin_fn.placeholder("x")
yb = g_builtin_fn.call_function(torch.nn.functional.relu, (xb,))
g_builtin_fn.output((yb,))
gm_builtin_fn = torch.fx.GraphModule({}, g_builtin_fn)
ok_builtin_fn, _ = fb.verify_eager_replacement(gm_builtin_fn)

class _CustomMod(torch.nn.Module):
    def forward(self, x):
        return x

g_cmod = torch.fx.Graph()
xm = g_cmod.placeholder("x")
ym = g_cmod.call_module("sub", (xm,))
g_cmod.output((ym,))
gm_cmod = torch.fx.GraphModule({"sub": _CustomMod()}, g_cmod)
ok_cmod, why_cmod = fb.verify_eager_replacement(gm_cmod)

g_lin = torch.fx.Graph()
xl = g_lin.placeholder("x")
yl = g_lin.call_module("lin", (xl,))
g_lin.output((yl,))
gm_lin = torch.fx.GraphModule({"lin": torch.nn.Linear(4, 4)}, g_lin)
ok_lin, _ = fb.verify_eager_replacement(gm_lin)

g_meth_bad = torch.fx.Graph()
xmb = g_meth_bad.placeholder("x")
ymb = g_meth_bad.call_method("launch_custom_triton_kernel", (xmb,))
g_meth_bad.output((ymb,))
gm_meth_bad = torch.fx.GraphModule({}, g_meth_bad)
ok_meth_bad, why_meth_bad = fb.verify_eager_replacement(gm_meth_bad)

class _EvilObj:
    def add(self, x):
        return x

g_meth_evil = torch.fx.Graph()
xe = g_meth_evil.placeholder("x")
obj_node = g_meth_evil.get_attr("evil")
ye = g_meth_evil.call_method("add", (obj_node, xe))
g_meth_evil.output((ye,))
root_evil = torch.nn.Module()
root_evil.evil = _EvilObj()
gm_meth_evil = torch.fx.GraphModule(root_evil, g_meth_evil)
ok_meth_evil, why_meth_evil = fb.verify_eager_replacement(gm_meth_evil)

g_meth_ok = torch.fx.Graph()
xmo = g_meth_ok.placeholder("x")
ymo = g_meth_ok.call_method("relu", (xmo,))
g_meth_ok.output((ymo,))
gm_meth_ok = torch.fx.GraphModule({}, g_meth_ok)
ok_meth_ok, _ = fb.verify_eager_replacement(gm_meth_ok)

g_tdesc = torch.fx.Graph()
xtd = g_tdesc.placeholder("x")
ytd = g_tdesc.call_function(torch.Tensor.relu, (xtd,))
g_tdesc.output((ytd,))
gm_tdesc = torch.fx.GraphModule({}, g_tdesc)
ok_tdesc, _ = fb.verify_eager_replacement(gm_tdesc)

g_to_mps = torch.fx.Graph()
xtm = g_to_mps.placeholder("x")
ytm = g_to_mps.call_method("to", (xtm,), {"device": "mps"})
g_to_mps.output((ytm,))
gm_to_mps = torch.fx.GraphModule({}, g_to_mps)
ok_to_mps, why_to_mps = fb.verify_eager_replacement(gm_to_mps)

out["gate_b_device"] = {
    "ok_cpu_on_cpu": ok_cpu_on_cpu,
    "ok_nometa_cpu": ok_nometa_cpu,
    "ok_op_cuda": ok_op_cuda, "why_op_cuda": why_op_cuda,
    "ok_op_mixed": ok_op_mixed, "why_op_mixed": why_op_mixed,
    "ok_pkt_cuda": ok_pkt_cuda, "why_pkt_cuda": why_pkt_cuda,
    "ok_fa_cuda": ok_fa_cuda,
    "ok_fa_cpu": ok_fa_cpu, "why_fa_cpu": why_fa_cpu,
    "ok_user_fn": ok_user_fn, "why_user_fn": why_user_fn,
    "ok_builtin_fn": ok_builtin_fn,
    "ok_cmod": ok_cmod, "why_cmod": why_cmod,
    "ok_lin": ok_lin,
    "ok_meth_bad": ok_meth_bad, "why_meth_bad": why_meth_bad,
    "ok_meth_evil": ok_meth_evil, "why_meth_evil": why_meth_evil,
    "ok_meth_ok": ok_meth_ok,
    "ok_tdesc": ok_tdesc,
    "ok_to_mps": ok_to_mps, "why_to_mps": why_to_mps,
}

# --- 5. cpu_auto probe caching ---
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
out["cpu_auto_cache"] = {"r": [r1, r2, r3, r4], "calls": calls}

# --- 6. FallbackRecorder thread safety & diagnostic isolation ---
rec = FallbackRecorder()

def worker(i):
    rec.record_accepted("inductor_extern", phase="fwd", reason="inductor_extern", target="mm", region_index=i)
    rec.record_accepted("cpu_execution", phase="fwd", reason="cpu_device_dispatch", target="DeviceCopy", region_index=i)
    rec.record_accepted("inner_graph_fallback", phase="bwd", reason="multi-dim", target="bwd_gm.forward", region_index=i)
    rec.record_execution("inner_graph_fallback", 1.5)
    rec.record_recovery_attempt(phase="bwd", attempt=1, outcome="failed", reasons=["bad origin"], region_index=i)

threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()
out["recorder"] = rec.summary()

print(json.dumps(out))
""",
        cache_dir,
    )


def test_resolve_policies_and_invalid_configs(policy_batch_results):
    assert policy_batch_results["resolve_policies"] == {"n_errors": 4}


def test_gate_a_exception_eligibility(policy_batch_results):
    result = policy_batch_results["gate_a"]
    assert result["recoverable"] == [
        "unsupported_cubecl",
        "unsupported_cubecl",
        "triton_missing",
        "triton_missing",
    ]
    assert all(x is None for x in result["non_recoverable"])


def test_gate_b_replacement_path_eligibility(policy_batch_results):
    result = policy_batch_results["gate_b_replacement"]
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


def test_gate_b_device_aware_and_conservative_callables(policy_batch_results):
    """F01: Gate B verifies device-applicable dispatch keys and rejects unknown Python callables/modules."""
    result = policy_batch_results["gate_b_device"]
    assert result["ok_cpu_on_cpu"] is True
    assert result["ok_nometa_cpu"] is True
    assert result["ok_op_cuda"] is False
    assert "cuda" in result["why_op_cuda"]
    assert result["ok_op_mixed"] is False
    assert "cuda" in result["why_op_mixed"]
    assert result["ok_pkt_cuda"] is False
    assert "pkt.other" in result["why_pkt_cuda"]
    assert result["ok_fa_cuda"] is True
    assert result["ok_fa_cpu"] is False
    assert "cpu" in result["why_fa_cpu"]
    assert result["ok_user_fn"] is False
    assert "user_mystery_fn" in result["why_user_fn"]
    assert result["ok_builtin_fn"] is True
    assert result["ok_cmod"] is False
    assert "_CustomMod" in result["why_cmod"]
    assert result["ok_lin"] is True
    assert result["ok_meth_bad"] is False
    assert "launch_custom_triton_kernel" in result["why_meth_bad"]
    assert result["ok_meth_evil"] is False
    assert "_EvilObj" in result["why_meth_evil"]
    assert result["ok_meth_ok"] is True
    assert result["ok_tdesc"] is True
    assert result["ok_to_mps"] is False
    assert "mps" in result["why_to_mps"]


def test_cpu_auto_probes_usable_compilation_and_caches(policy_batch_results):
    assert policy_batch_results["cpu_auto_cache"] == {
        "r": ["aten", "aten", "cpp", "cpp"],
        "calls": ["fail", "ok"],
    }


def test_cpu_auto_unmocked_probe_and_nop_node_and_meta_only_op(cache_dir):
    """F03/F01: Unmocked cpu_policy='auto' probe runs naturally GIL-free in an isolated subprocess."""
    result = run_python(
        """
import os
import subprocess
import sys
from torch._inductor.scheduler import NopKernelSchedulerNode
from cubecl_torch.inductor import fallback as fb

# 1. Real unmocked probe spawns an isolated subprocess WITHOUT injecting
#    PYTHON_GIL=0 or -X gil=0, never mutates parent env, and keeps GIL off.
sentinel_cache = "/tmp/cubecl-parent-sentinel-cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sentinel_cache
orig_run = subprocess.run
spawned = []
env_during_probe = []
child_cache_dirs = []
child_gil_env = []
child_has_gil_xopt = []

def spy_run(cmd, *args, **kwargs):
    cmd_list = list(cmd)
    spawned.append(cmd_list)
    env_during_probe.append(os.environ.get("TORCHINDUCTOR_CACHE_DIR"))
    child_env = kwargs.get("env", {})
    child_cache_dirs.append(child_env.get("TORCHINDUCTOR_CACHE_DIR"))
    child_gil_env.append(child_env.get("PYTHON_GIL"))
    child_has_gil_xopt.append(any(str(a).startswith("gil=") for a in cmd_list))
    return orig_run(cmd, *args, **kwargs)

fb._reset_cpu_probe_cache()
subprocess.run = spy_run
try:
    mode = fb.resolve_cpu_backend("auto")
finally:
    subprocess.run = orig_run
env_after = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
child_cache_cleaned = bool(child_cache_dirs) and not os.path.exists(child_cache_dirs[0])

# Also verify that even if PYTHON_GIL=0 is present in parent env, the probe strips it
# so CPython naturally enforces extension GIL compatibility instead of forcing GIL off.
stripped_gil_env = []
def spy_strip(cmd, *args, **kwargs):
    stripped_gil_env.append(kwargs.get("env", {}).get("PYTHON_GIL"))
    return subprocess.CompletedProcess(cmd, 1)

os.environ["PYTHON_GIL"] = "0"
subprocess.run = spy_strip
try:
    fb._probe_cpp_codegen_usable()
finally:
    subprocess.run = orig_run
    os.environ.pop("PYTHON_GIL", None)

# Also verify that if the child subprocess starts with GIL enabled (e.g. PYTHON_GIL=1)
# while parent requires natural GIL-free execution ("1"), _CPU_PROBE_SCRIPT fails fast.
gil_enabled_proc = subprocess.run(
    [sys.executable, "-c", fb._CPU_PROBE_SCRIPT, "1"],
    env={**os.environ, "PYTHON_GIL": "1"},
    capture_output=True,
    timeout=30,
    check=False,
)

# Also verify timeout cleans up parent-owned temp dir.
timeout_dirs = []
def spy_timeout(cmd, *args, **kwargs):
    timeout_dirs.append(kwargs.get("env", {}).get("TORCHINDUCTOR_CACHE_DIR"))
    raise subprocess.TimeoutExpired(cmd, 60)

subprocess.run = spy_timeout
try:
    timeout_ok = fb._probe_cpp_codegen_usable()
finally:
    subprocess.run = orig_run
timeout_cleaned = bool(timeout_dirs) and not os.path.exists(timeout_dirs[0])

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
    "spawned_python": bool(spawned) and spawned[0][0] == sys.executable and "-c" in spawned[0],
    "python_gil_not_injected": child_gil_env == [None],
    "python_gil_stripped_when_forced": stripped_gil_env == [None],
    "no_gil_xopt": child_has_gil_xopt == [False],
    "require_gil_free_arg": bool(spawned) and spawned[0][-1] == "1",
    "gil_enabled_rejected": gil_enabled_proc.returncode != 0,
    "child_cache_cleaned": child_cache_cleaned,
    "timeout_ok": timeout_ok,
    "timeout_cleaned": timeout_cleaned,
    "env_untouched_during": env_during_probe == [sentinel_cache],
    "env_preserved": env_after == sentinel_cache,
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
    assert result["spawned_python"] is True
    assert result["python_gil_not_injected"] is True
    assert result["python_gil_stripped_when_forced"] is True
    assert result["no_gil_xopt"] is True
    assert result["require_gil_free_arg"] is True
    assert result["gil_enabled_rejected"] is True
    assert result["child_cache_cleaned"] is True
    assert result["timeout_ok"] is False
    assert result["timeout_cleaned"] is True
    assert result["env_untouched_during"] is True
    assert result["env_preserved"] is True
    assert result["gil"] is False
    assert result["cpu_t"] == []
    assert result["ext_t"] == []
    assert result["ok_meta"] is False
    assert "meta_only_op" in result["why_meta"]


def test_recorder_thread_safety_and_diagnostic_isolation(policy_batch_results):
    result = policy_batch_results["recorder"]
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


def test_device_copy_touches_cpu_classification():
    """CUDA-to-CUDA DeviceCopy does not touch CPU, whereas CPU<->CUDA DeviceCopy does."""
    import torch

    from cubecl_torch.inductor.fallback import _device_copy_touches_cpu

    class _FakeInput:
        def __init__(self, dev):
            self._dev = dev

        def get_device(self):
            return self._dev

    class _FakeCopy:
        def __init__(self, src_dev):
            self.inputs = [_FakeInput(src_dev)]

    cuda0 = torch.device("cuda", 0)
    cuda1 = torch.device("cuda", 1)
    cpu = torch.device("cpu")

    class _EmptyCopy:
        inputs = ()

    assert _device_copy_touches_cpu(_FakeCopy(cuda0), cuda1) is False
    assert _device_copy_touches_cpu(_FakeCopy(cpu), cuda0) is True
    assert _device_copy_touches_cpu(_FakeCopy(cuda0), cpu) is True
    assert _device_copy_touches_cpu(_FakeCopy(cpu), cpu) is True
    assert _device_copy_touches_cpu(_FakeCopy(None), cuda1) is False
    assert _device_copy_touches_cpu(_EmptyCopy(), None) is False
