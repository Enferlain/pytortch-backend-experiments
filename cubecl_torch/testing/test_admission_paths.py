"""Admission paths differ only in their kernel kind's limits (``admission.PATHS``).

Ops and index values admitted on one path are admitted on all; fusion checks
each node against its own path, plus the reduction kernel's storage limits
when the fused group contains a reduction.
"""

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HELPERS = """
from cubecl_torch.runtime import trace

def compiled(fn, *args):
    torch._dynamo.reset()
    start = len(trace.EVENTS)
    with trace.scoped():
        out = torch.compile(fn, backend=ci.compile_backend, dynamic=False)(*args)
    events = list(trace.EVENTS)[start:]
    fusion = sorted(
        {
            e["reason"]
            for e in events
            if e["event"] == "capability"
            and e.get("boundary") == "fusion"
            and e["decision"] == "reject"
        }
    )
    kernels = sum(e["event"] == "kernel" for e in events)
    return out, fn(*args), kernels, fusion
"""


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("admission-cache")


def run(code, cache_dir):
    return run_python(HELPERS + code, cache_dir)


def test_indirect_kernels_admit_rsqrt_and_float_index_values(cache_dir):
    """Both were refused before fusion on the indirect path only."""
    result = run(
        """
w = torch.rand(100, 16, device="cuda") + 0.5
idx = torch.randint(0, 100, (64,), device="cuda")
cases = {
    "rsqrt": lambda w, idx: w[idx].rsqrt(),
    "float index": lambda w, idx: w[idx] * torch.arange(16, device=w.device).float(),
}
report = {}
for name, fn in cases.items():
    out, ref, kernels, _ = compiled(fn, w, idx)
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=0)
    report[name] = kernels
print(json.dumps(report))
""",
        cache_dir,
    )
    assert result == {"rsqrt": 1, "float index": 1}


def test_fusion_checks_each_node_against_its_own_path(cache_dir):
    """Direct non-indirect int64 buffers fuse into both pointwise kernels (the
    cat's two slices become one two-output kernel) and float-accumulated
    reduction kernels (4x9.11.1), while non-reduced integer outputs stay bit-exact."""
    result = run(
        """
x = torch.arange(-500, 500, device="cuda", dtype=torch.int64)
f = torch.randn(64, 128, device="cuda")
def concatenated(x):
    y = x * 3
    return torch.cat([y, y + 1]) * 2

cases = {
    "pointwise": (concatenated, x),
    "reduction": (lambda f: ((f > 0).long() * 3, f.sum(dim=1)), f),
}
report = {}
for name, (fn, arg) in cases.items():
    out, ref, _, fusion = compiled(fn, arg)
    if isinstance(out, tuple):
        assert torch.equal(out[0], ref[0])
        torch.testing.assert_close(out[1], ref[1])
    else:
        assert torch.equal(out, ref)
    report[name] = fusion
print(json.dumps(report))
""",
        cache_dir,
    )
    assert result["pointwise"] == []
    assert result["reduction"] == []


def test_direct_check_bounds_without_requested_bounds_is_admitted(cache_dir):
    """Indices built in the node (arange) become direct indexing plus a
    check_bounds; with no bound left to check it emits nothing, as in Triton
    (bead 4z8.27). A bound Inductor cannot prove stays rejected."""
    result = run(
        """
x = torch.randn(64, device="cuda")
mask = torch.ones(2, 16, device="cuda", dtype=torch.int64)
mask[1, 12:] = 0

def gather(x):
    return x[torch.arange(32, device=x.device) * 2] + 1

def causal_padding_mask(mask):
    # transformers' index-based sdpa mask: attention_mask[batch_idx, kv_idx].
    b, n = mask.shape
    bi = torch.arange(b, device=mask.device)[:, None, None, None]
    qi = torch.arange(n, device=mask.device)[None, None, :, None]
    ki = torch.arange(n, device=mask.device)[None, None, None, :]
    allowed = (ki <= qi) & mask[bi, ki].bool()
    return torch.where(allowed, 0.0, torch.finfo(torch.float32).min)

report = {}
for name, (fn, arg) in {"gather": (gather, x), "mask": (causal_padding_mask, mask)}.items():
    out, ref, kernels, _ = compiled(fn, arg)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    report[name] = kernels

def past_end(x):
    return x[torch.arange(70, device=x.device)] + 1

torch._dynamo.reset()
try:
    torch.compile(past_end, backend=ci.compile_backend, dynamic=False)(x)
    report["past end"] = "compiled"
except Exception as e:
    report["past end"] = str(e)
print(json.dumps(report))
""",
        cache_dir,
    )
    assert result["gather"] == result["mask"] == 1
    assert "check_bounds with requested bounds unsupported" in result["past end"]


def test_complex_inputs_feeding_aten_fallbacks_compile(cache_dir):
    """Bead 4z8.24: complex graph inputs (RoPE frequency tables) pass backend
    selection when consumed only by Inductor's ATen fallbacks, while any
    generated SchedulerNode touching complex storage stays rejected."""
    result = run(
        """
from dataclasses import dataclass
from types import SimpleNamespace
import torch.fx as fx
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V
from cubecl_torch.inductor import admission

# 1. RoPE-style complex64 forward + backward compiles real ops through CubeCL.
x = torch.randn(4, 16, device="cuda", dtype=torch.float32, requires_grad=True)
freqs = torch.polar(
    torch.ones(4, 8, device="cuda", dtype=torch.float32),
    torch.randn(4, 8, device="cuda", dtype=torch.float32),
)

def rope_fn(x, freqs):
    rot = torch.view_as_real(torch.view_as_complex(x.reshape(4, 8, 2)) * freqs)
    return rot.flatten(1) * 2.0 + 1.0

out, ref, rope_kernels, _ = compiled(rope_fn, x, freqs)
torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)
out.sum().backward()
grad_compiled = x.grad.clone()
x.grad = None
rope_fn(x, freqs).sum().backward()
torch.testing.assert_close(grad_compiled, x.grad, rtol=1e-6, atol=1e-6)

# 2. complex128 input feeding only ATen fallbacks alongside float32 CubeCL ops.
x2 = torch.randn(64, device="cuda", dtype=torch.float32)
z128 = torch.polar(
    torch.ones(16, device="cuda", dtype=torch.float64),
    torch.randn(16, device="cuda", dtype=torch.float64),
)
(y_out, z_out), (y_ref, z_ref), c128_kernels, _ = compiled(
    lambda a, z: (a * 2.0 + 1.0, z * z), x2, z128
)
torch.testing.assert_close(y_out, y_ref, rtol=1e-6, atol=1e-6)
torch.testing.assert_close(z_out, z_ref, rtol=1e-12, atol=1e-12)

# 3. CPU complex input is still rejected by the CUDA input contract.
cpu_reasons = list(
    admission.input_reasons([torch.zeros(4, dtype=torch.complex64)], admission.STORAGE)
)

# 4. A generated SchedulerNode reading/writing complex storage is rejected at
# pre-fusion with a reason naming the dtype.
g = fx.Graph()
ops = g.placeholder("ops")
idx = g.call_module("get_index", args=("index0",))
val = g.call_method("load", args=(ops, "arg_c64", idx))
g.call_method("store", args=(ops, "buf_c64", idx, val, None))
g.output(None)

class _FakeLayout:
    size = (4,)
    stride = (1,)
    offset = 0

class _FakeBuf:
    def get_dtype(self):
        return torch.complex64
    def get_layout(self):
        return _FakeLayout()

class _FakeGraph:
    def is_unspec_arg(self, name):
        return False
    def get_dtype(self, name):
        return torch.complex64
    def get_buffer(self, name):
        return _FakeBuf()

fake_node = object.__new__(SchedulerNode)
fake_node.is_template = lambda: False
fake_node.is_reduction = lambda: False
fake_node.get_ranges = lambda: ((4,), ())
fake_node._body = SimpleNamespace(
    indirect_vars=[],
    iter_vars=[],
    indexing_exprs={},
    root_block=SimpleNamespace(graph=g),
    subblocks={},
)
@dataclass(frozen=True)
class _FakeDep:
    name: str

fake_node.read_writes = SimpleNamespace(
    reads={_FakeDep("arg_c64")},
    writes={_FakeDep("buf_c64")},
)
with V.set_graph_handler(_FakeGraph()):
    node_reasons = list(admission.node_reasons(fake_node))

print(
    json.dumps(
        {
            "rope_kernels": rope_kernels,
            "c128_kernels": c128_kernels,
            "cpu_reasons": cpu_reasons,
            "node_reasons": node_reasons,
        }
    )
)
""",
        cache_dir,
    )
    assert result["rope_kernels"] >= 1
    assert result["c128_kernels"] >= 1
    assert result["cpu_reasons"] == ["CUDA tensor inputs required"]
    assert "tensor storage dtype torch.complex64 unsupported" in result["node_reasons"]
