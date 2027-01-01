"""Custom-op front end: eager use, mixed compiled graph, contracts, dynamic/CUDA graphs, free threading."""

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

EAGER_PRELUDE = """
import json, sys
from cubecl_torch.runtime import guard
guard.install()
import torch
"""


def test_eager_on_non_default_stream_without_inductor(tmp_path):
    code = """
import cubecl_torch.ops.sin_plus_one
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    x = torch.randn(3, 1001, device="cuda")
    y = torch.ops.cubecl_torch.sin_plus_one(x)
    z = y * 2
stream.synchronize()
from cubecl_torch.inductor import overlay
print(json.dumps({
    "equal": torch.allclose(z, (torch.sin(x) + 1) * 2, rtol=0, atol=1e-6),
    "shape": list(y.shape),
    "loaded": [m for m in sys.modules if m.startswith(("torch._inductor", "torch._dynamo"))],
    "overlay": overlay.installed(),
}))
"""
    result = run_python(code, tmp_path, prelude=EAGER_PRELUDE)
    assert result == {"equal": True, "shape": [3, 1001], "loaded": [], "overlay": False}


def test_descriptor_kernel_legality_refusals_and_device_caching(tmp_path):
    """DescriptorKernel refuses plans requiring per-launch legality checks and caches per device."""
    code = """
from cubecl_torch.compiler.final_plan import STRATEGY as FINAL9
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.ops.library import DescriptorKernel
from cubecl_torch.ops.sin_plus_one import KERNEL, descriptor

desc = descriptor()

# Plans with vector_width > 1 or FINAL9 must be rejected up front.
vec_err = None
try:
    DescriptorKernel(desc, PhysicalCandidate("vector_pointwise", vector_width=4).to_dict())
except ValueError as exc:
    vec_err = str(exc)

final9_err = None
try:
    DescriptorKernel(
        desc,
        PhysicalCandidate(
            FINAL9, (32, 4, 1), outputs_per_workgroup=4, plane_width=32
        ).to_dict(),
    )
except ValueError as exc:
    final9_err = str(exc)

cur = torch.cuda.current_device()
k_default = KERNEL.on(torch.device("cuda"))
k_explicit = KERNEL.on(torch.device("cuda", cur))

print(json.dumps({
    "vec_rejected": vec_err is not None and "x4" in vec_err,
    "final9_rejected": final9_err is not None and FINAL9 in final9_err,
    "cached_same_instance": k_default is k_explicit,
    "loaded_devices": sorted(KERNEL._loaded.keys()),
    "cur": cur,
    "gil": sys._is_gil_enabled(),
}))
"""
    result = run_python(code, tmp_path, prelude=EAGER_PRELUDE)
    assert result["vec_rejected"] is True
    assert result["final9_rejected"] is True
    assert result["cached_same_instance"] is True
    assert result["loaded_devices"] == [result["cur"]]
    assert result["gil"] is False


def test_custom_op_edge_shapes_strided_and_dtype_contracts(tmp_path):
    """Verify empty, 0-d scalar, non-contiguous strided views, and dtype refusal."""
    code = """
import cubecl_torch.ops.sin_plus_one

op = torch.ops.cubecl_torch.sin_plus_one

# Empty tensors
empty_1d = op(torch.empty(0, device="cuda", dtype=torch.float32))
empty_2d = op(torch.empty(0, 4, device="cuda", dtype=torch.float32))

# 0-d scalar tensor
scalar = torch.tensor(0.75, device="cuda", dtype=torch.float32)
scalar_out = op(scalar)

# Non-contiguous / transposed / sliced strided views
base = torch.randn(19, 37, device="cuda", dtype=torch.float32)
transposed = base.t()
sliced = base[::2, 1::3]
assert not transposed.is_contiguous() and not sliced.is_contiguous()
t_out = op(transposed)
s_out = op(sliced)

# Unsupported dtype raises TypeError cleanly
bad_dtype_err = None
try:
    op(torch.randn(16, device="cuda", dtype=torch.float16))
except TypeError as exc:
    bad_dtype_err = str(exc)

torch.cuda.synchronize()
print(json.dumps({
    "empty_1d": list(empty_1d.shape) == [0] and empty_1d.device.type == "cuda" and empty_1d.dtype == torch.float32,
    "empty_2d": list(empty_2d.shape) == [0, 4] and empty_2d.device.type == "cuda" and empty_2d.dtype == torch.float32,
    "scalar_ok": scalar_out.ndim == 0 and torch.allclose(scalar_out, torch.sin(scalar) + 1, rtol=0, atol=1e-6),
    "transposed_ok": list(t_out.shape) == list(transposed.shape) and torch.allclose(t_out, torch.sin(transposed) + 1, rtol=0, atol=1e-6),
    "sliced_ok": list(s_out.shape) == list(sliced.shape) and torch.allclose(s_out, torch.sin(sliced) + 1, rtol=0, atol=1e-6),
    "bad_dtype_rejected": bad_dtype_err is not None and "float32" in bad_dtype_err,
}))
"""
    result = run_python(code, tmp_path, prelude=EAGER_PRELUDE)
    assert result == {
        "empty_1d": True,
        "empty_2d": True,
        "scalar_ok": True,
        "transposed_ok": True,
        "sliced_ok": True,
        "bad_dtype_rejected": True,
    }


def test_mixed_graph(tmp_path):
    code = """
import cubecl_torch.ops.sin_plus_one
from torch._dynamo.utils import counters
from torch._inductor.utils import run_and_get_code
from cubecl_torch.inductor import tuning

def f(x):
    return torch.cos(torch.ops.cubecl_torch.sin_plus_one(x * 2)) + 1

compiled = torch.compile(f, backend=ci.compile_backend, fullgraph=True)
x = torch.randn(4097, device="cuda")
y, sources = run_and_get_code(compiled, x)
wrapper = "\\n".join(sources)
print(json.dumps({
    "equal": torch.equal(y, f(x)),
    "extern_calls": wrapper.count("torch.ops.cubecl_torch.sin_plus_one.default("),
    "generated": len(tuning.CACHE),
    "graph_breaks": sum(counters["graph_break"].values()),
}))
"""
    result = run_python(code, tmp_path)
    assert result == {
        "equal": True,
        "extern_calls": 1,
        "generated": 2,
        "graph_breaks": 0,
    }


def test_custom_op_dynamic_shapes_and_cuda_graph_capture(tmp_path):
    """Custom op composes with dynamic=True, mode='reduce-overhead' (CUDA graphs), and fullgraph=True."""
    code = """
import sys
import cubecl_torch.ops.sin_plus_one
from torch._dynamo.utils import counters
from torch.profiler import ProfilerActivity, profile

def f(x):
    return torch.cos(torch.ops.cubecl_torch.sin_plus_one(x * 1.5)) + 0.25

compiled = torch.compile(
    f,
    backend=ci.compile_backend,
    mode="reduce-overhead",
    dynamic=True,
    fullgraph=True,
)
checks = []
for step, shape in enumerate([(16, 64), (16, 64), (16, 64), (32, 64), (32, 64), (16, 64)]):
    gen = torch.Generator(device="cuda").manual_seed(300 + step)
    x = torch.randn(*shape, device="cuda", generator=gen)
    ref = f(x)
    out = compiled(x)
    torch.cuda.synchronize()
    checks.append(torch.allclose(out, ref, atol=1e-5, rtol=1e-5))

x_prof = torch.randn(16, 64, device="cuda")
compiled(x_prof)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    y_prof = compiled(x_prof)
    torch.cuda.synchronize()
graph_launches = sum(
    1 for e in prof.events() if "cudaGraphLaunch" in (e.name or "")
)
assert torch.allclose(y_prof, f(x_prof), atol=1e-5, rtol=1e-5)

print(json.dumps({
    "all_ok": all(checks),
    "graph_launches": graph_launches,
    "graph_breaks": sum(counters["graph_break"].values()),
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
"""
    result = run_python(code, tmp_path)
    assert result["all_ok"] is True
    assert result["graph_launches"] >= 1
    assert result["graph_breaks"] == 0
    assert result["gil"] is False
    assert result["triton_loaded"] is False


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_custom_op_multi_device_isolation(tmp_path):
    """DescriptorKernel compiles and caches independently per CUDA device without cross-device leaks."""
    code = """
import cubecl_torch.ops.sin_plus_one
from cubecl_torch.ops.sin_plus_one import KERNEL

op = torch.ops.cubecl_torch.sin_plus_one
x0 = torch.randn(1024, device="cuda:0")
x1 = torch.randn(1024, device="cuda:1")

torch.cuda.set_device(0)
y0 = op(x0)
y1 = op(x1)
after_dev = torch.cuda.current_device()
torch.cuda.synchronize(0)
torch.cuda.synchronize(1)

print(json.dumps({
    "ok0": y0.device == torch.device("cuda:0") and torch.allclose(y0, torch.sin(x0) + 1, rtol=0, atol=1e-6),
    "ok1": y1.device == torch.device("cuda:1") and torch.allclose(y1, torch.sin(x1) + 1, rtol=0, atol=1e-6),
    "devices_cached": sorted(KERNEL._loaded.keys()),
    "distinct_kernels": KERNEL.on(torch.device("cuda:0")) is not KERNEL.on(torch.device("cuda:1")),
    "current_device_preserved": after_dev == 0,
}))
"""
    result = run_python(code, tmp_path, prelude=EAGER_PRELUDE)
    assert result == {
        "ok0": True,
        "ok1": True,
        "devices_cached": [0, 1],
        "distinct_kernels": True,
        "current_device_preserved": True,
    }


def test_concurrent_threads(tmp_path):
    code = """
import threading
import cubecl_torch.ops.sin_plus_one
torch.ops.cubecl_torch.sin_plus_one(torch.ones(1, device="cuda"))  # compile once
errors = []

def work(i):
    try:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for n in (17, 4096, 70001):
                x = torch.randn(n, device="cuda") + i
                y = torch.ops.cubecl_torch.sin_plus_one(x)
                stream.synchronize()
                if not torch.allclose(y, torch.sin(x) + 1, rtol=0, atol=1e-6):
                    errors.append((i, n))
    except Exception as error:
        errors.append(repr(error))

threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
guard.state("after_threads")
print(json.dumps({"errors": errors, "gil": guard.inventory()["gil_states"]}))
"""
    result = run_python(code, tmp_path, prelude=EAGER_PRELUDE)
    assert result["errors"] == []
    assert not any(result["gil"].values())
