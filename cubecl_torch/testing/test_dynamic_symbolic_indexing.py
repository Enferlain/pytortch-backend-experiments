"""GPU and unit tests for dynamic symbolic indexing (4z8.18 Max/Min and 4z8.22 positive divisors)."""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("dynamic-symbolic-indexing-cache")


def test_strict_dynamic_sliced_views_max_layouts(cache_dir):
    """4z8.18: Sliced dynamic views (Max(1, s-1), Max(1, (s+1)//2), 5D) compile strictly on CubeCL."""
    result = run_python(
        """
import functools
import sys
from cubecl_torch.inductor import kernels

# 1. 2D dynamic slices (x[1:, 1:], x[:, ::2]) with forward + backward under fallback="strict".
def fn_slices(x):
    a = x[1:, 1:] * 2.0 + 0.5
    b = x[:, ::2] - 1.0
    return a.sum(dim=-1), b.sum(dim=-1)

strict_backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="strict"
)
before = kernels.COMPILER_INVOCATIONS
compiled = torch.compile(fn_slices, backend=strict_backend, dynamic=True)
matches = []
for shape in ((8, 16), (13, 29), (5, 32), (3, 4), (1, 5)):
    torch.manual_seed(sum(shape))
    x = torch.randn(shape, device="cuda", requires_grad=True)
    y1, y2 = compiled(x)
    (y1.sum() + y2.sum()).backward()
    x_ref = x.detach().clone().requires_grad_(True)
    r1, r2 = fn_slices(x_ref)
    (r1.sum() + r2.sum()).backward()
    matches.append(
        torch.allclose(y1, r1, atol=1e-4, rtol=1e-4)
        and torch.allclose(y2, r2, atol=1e-4, rtol=1e-4)
        and torch.allclose(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    )
compiled_2d = kernels.COMPILER_INVOCATIONS - before

# 2. Rank-5 sliced dynamic view (Anima/Cosmos-style 5D video latent).
def fn_5d(v):
    return (v[:, :, 1:, 1:, ::2] * 1.5 - 0.25).relu()

torch._dynamo.reset()
before_5d = kernels.COMPILER_INVOCATIONS
compiled_5d = torch.compile(fn_5d, backend=strict_backend, dynamic=True)
matches_5d = []
for shape in ((2, 4, 5, 6, 8), (3, 4, 4, 7, 11)):
    torch.manual_seed(sum(shape))
    v = torch.randn(shape, device="cuda")
    matches_5d.append(torch.allclose(compiled_5d(v), fn_5d(v), atol=1e-4, rtol=1e-4))
compiled_5d_count = kernels.COMPILER_INVOCATIONS - before_5d

print(json.dumps({
    "matches": matches,
    "compiled_2d": compiled_2d,
    "matches_5d": matches_5d,
    "compiled_5d": compiled_5d_count,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    assert result["matches"] == [True, True, True, True, True]
    assert result["compiled_2d"] > 0
    assert result["matches_5d"] == [True, True]
    assert result["compiled_5d"] > 0
    assert result["gil"] is False
    assert result["triton_loaded"] is False


def test_strict_dynamic_groupnorm_and_guard_invalidation(cache_dir):
    """4z8.22: Dynamic GroupNorm (1x320x64x64 + SDXL shapes) compiles strictly and guards C < groups."""
    result = run_python(
        """
import functools
import sys
import torch.nn.functional as F
from cubecl_torch.inductor import kernels

strict_backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="strict"
)

# 1. Dynamic GroupNorm with dynamic C (s_C // 32) across 1x320x64x64 and SDXL shapes
#    (N=1 compiles 100% strictly; N>1 reduces multiple logical dims -> 4z8.7).
def fn_gn_fwd(x, w, b):
    return F.group_norm(x, 32, w, b).relu()

before = kernels.COMPILER_INVOCATIONS
compiled_gn = torch.compile(fn_gn_fwd, backend=strict_backend, dynamic=True)
fwd_matches = []
for shape in ((1, 320, 64, 64), (1, 640, 16, 16), (1, 1280, 8, 8), (1, 64, 12, 12)):
    torch.manual_seed(sum(shape))
    x = torch.randn(shape, device="cuda")
    w = torch.randn(shape[1], device="cuda")
    b = torch.randn(shape[1], device="cuda")
    y = compiled_gn(x, w, b)
    y_ref = fn_gn_fwd(x, w, b)
    fwd_matches.append(torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4))
compiled_gn_count = kernels.COMPILER_INVOCATIONS - before

# 2. Invalid channel count C < groups (16 < 32) must trigger Dynamo guard failure /
#    recompilation and raise PyTorch's normal error (never run an invalid kernel).
invalid_raised = None
try:
    x_bad = torch.randn(1, 16, 8, 8, device="cuda")
    w_bad = torch.randn(16, device="cuda")
    b_bad = torch.randn(16, device="cuda")
    compiled_gn(x_bad, w_bad, b_bad)
except (RuntimeError, ValueError) as exc:
    invalid_raised = type(exc).__name__

# 3. Dynamic GroupNorm forward + backward with dynamic N, H, W (1x320x64x64 & SDXL):
#    forward compiles 100% natively on CubeCL (0 fallbacks); backward's 2D spatial sum
#    is 4z8.7 (node_fallback), with ZERO 4z8.18/4z8.22 rejections and ZERO inner_graph_fallback.
torch._dynamo.reset()
from cubecl_torch.inductor.fallback import FallbackRecorder
gn = torch.nn.GroupNorm(32, 320, device="cuda")
rec_gn = FallbackRecorder()

def fn_gn_train(x):
    return gn(x).relu() * 1.5

compiled_train = torch.compile(
    fn_gn_train,
    backend=functools.partial(
        ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_gn
    ),
    dynamic=True,
)
train_matches = []
for shape in ((1, 320, 16, 16), (2, 320, 24, 20)):
    torch.manual_seed(sum(shape))
    x = torch.randn(shape, device="cuda", requires_grad=True)
    gn.zero_grad()
    y = compiled_train(x)
    y.sum().backward()
    gx = x.grad.detach().clone()
    gw = gn.weight.grad.detach().clone()
    gb = gn.bias.grad.detach().clone()

    x_ref = x.detach().clone().requires_grad_(True)
    gn.zero_grad()
    y_ref = fn_gn_train(x_ref)
    y_ref.sum().backward()
    train_matches.append(
        torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3)
        and torch.allclose(gx, x_ref.grad, atol=1e-3, rtol=1e-3)
        and torch.allclose(gw, gn.weight.grad, atol=1e-3, rtol=1e-3)
        and torch.allclose(gb, gn.bias.grad, atol=1e-3, rtol=1e-3)
    )

gn_events = [(e.category, e.phase, e.reason) for e in rec_gn.accepted_events()]

print(json.dumps({
    "fwd_matches": fwd_matches,
    "compiled_gn_count": compiled_gn_count,
    "invalid_raised": invalid_raised,
    "train_matches": train_matches,
    "gn_events": gn_events,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    assert result["fwd_matches"] == [True, True, True, True]
    assert result["compiled_gn_count"] > 0
    assert result["invalid_raised"] in (
        "RuntimeError",
        "TorchRuntimeError",
        "ValueError",
    )
    assert result["train_matches"] == [True, True]
    assert all(
        cat not in ("inner_graph_fallback", "region_fallback")
        for cat, _, _ in result["gn_events"]
    )
    assert all(
        "4z8.18" not in r and "4z8.22" not in r for _, _, r in result["gn_events"]
    )
    assert result["gil"] is False
    assert result["triton_loaded"] is False


def test_strict_derived_divisors_and_empty_recompilation(cache_dir):
    """4z8.22: Derived divisors (half-split s-(s+1)//2, dynamic s_a//s_b, empty recompilation) compile strictly."""
    result = run_python(
        """
import functools
from cubecl_torch.inductor import kernels

strict_backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="strict"
)

# 1. Half-split slice producing s - (s + 1)//2 in layout & modular indexing, plus empty s=1 recompilation.
def fn_half_split(x):
    mid = (x.shape[1] + 1) // 2
    right = x[:, mid:].transpose(0, 1).contiguous()
    return (right * 2.0 + 1.0).sum(dim=-1)

compile_calls = []
def counting_strict(gm, inputs):
    compile_calls.append(len(inputs))
    return strict_backend(gm, inputs)

before = kernels.COMPILER_INVOCATIONS
compiled = torch.compile(fn_half_split, backend=counting_strict, dynamic=True)
half_matches = []
for shape in ((4, 16), (6, 21), (3, 10), (4, 1)):
    torch.manual_seed(sum(shape))
    x = torch.randn(shape, device="cuda")
    half_matches.append(torch.allclose(compiled(x), fn_half_split(x), atol=1e-4, rtol=1e-4))
half_compiled = kernels.COMPILER_INVOCATIONS - before

# 2. Dynamic quotient reshape (s_a // s_b) with non-trivial dynamic divisor.
torch._dynamo.reset()
def fn_quotient(x, ref_b):
    b = ref_b.shape[0]
    y = x.view(x.shape[0] // b, b, x.shape[1]).transpose(0, 1).contiguous()
    return (y + 0.5).sum(dim=-1)

before_q = kernels.COMPILER_INVOCATIONS
compiled_q = torch.compile(fn_quotient, backend=strict_backend, dynamic=True)
q_matches = []
for (n, b, c) in ((12, 3, 8), (20, 4, 10), (15, 5, 6)):
    torch.manual_seed(n + b + c)
    x = torch.randn(n, c, device="cuda")
    ref_b = torch.empty(b, device="cuda")
    q_matches.append(torch.allclose(compiled_q(x, ref_b), fn_quotient(x, ref_b), atol=1e-4, rtol=1e-4))
q_compiled = kernels.COMPILER_INVOCATIONS - before_q

# 3. Dynamic squared-reshape pattern ((s**2)//s and Max(1, (s**2)//s)) like Anima/SDXL.
torch._dynamo.reset()
def fn_sq_div(x):
    n = x.shape[1]
    y = x.reshape(x.shape[0], n * n).reshape(x.shape[0], n, -1).transpose(1, 2).contiguous()
    return (y * 2.0).sum(dim=-1)

before_sq = kernels.COMPILER_INVOCATIONS
compiled_sq = torch.compile(fn_sq_div, backend=strict_backend, dynamic=True)
sq_matches = []
for shape in ((2, 8, 8), (3, 12, 12), (2, 6, 6)):
    torch.manual_seed(sum(shape))
    x = torch.randn(shape, device="cuda")
    sq_matches.append(torch.allclose(compiled_sq(x), fn_sq_div(x), atol=1e-4, rtol=1e-4))
sq_compiled = kernels.COMPILER_INVOCATIONS - before_sq

print(json.dumps({
    "half_matches": half_matches,
    "half_compiled": half_compiled,
    "half_compile_calls": len(compile_calls),
    "q_matches": q_matches,
    "q_compiled": q_compiled,
    "sq_matches": sq_matches,
    "sq_compiled": sq_compiled,
}))
""",
        cache_dir,
    )
    assert result["half_matches"] == [True, True, True, True]
    assert result["half_compiled"] > 0
    assert (
        result["half_compile_calls"] >= 2
    )  # empty s=1 triggers clean guard recompilation
    assert result["q_matches"] == [True, True, True]
    assert result["q_compiled"] > 0
    assert result["sq_matches"] == [True, True, True]
    assert result["sq_compiled"] > 0


def test_unbacked_soundness_and_scalar_limit_refusal(cache_dir):
    """Constrained unbacked divisors compile strictly; unprovable unbacked and >32 scalars refuse cleanly."""
    result = run_python(
        """
import functools
import sympy
import torch.nn.functional as F
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import admission, codegen, kernels

strict_backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="strict"
)

# 1. Constrained unbacked dimension (torch._check(u >= 32) and divisible by 32):
#    statically_known_gt(u // 32, 0) is True -> compiles strictly (cpu_policy="aten" for
#    torch._check AssertScalar, fallback="strict" for all CUDA ops).
strict_unbacked_backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="strict", cpu_policy="aten"
)
def fn_unbacked_ok(x, w, b):
    torch._check(x.shape[1] >= 32)
    torch._check(x.shape[1] % 32 == 0)
    return F.group_norm(x, 32, w, b).relu()

before = kernels.COMPILER_INVOCATIONS
compiled_ok = torch.compile(fn_unbacked_ok, backend=strict_unbacked_backend)
ub_matches = []
for i, c in enumerate((64, 128, 32)):
    torch.manual_seed(c)
    x = torch.randn(2, c, 8, 8, device="cuda")
    w = torch.randn(c, device="cuda")
    b = torch.randn(c, device="cuda")
    if i == 0:
        torch._dynamo.decorators.mark_unbacked(x, 1)
        torch._dynamo.decorators.mark_unbacked(w, 0)
        torch._dynamo.decorators.mark_unbacked(b, 0)
    ub_matches.append(
        torch.allclose(compiled_ok(x, w, b), F.group_norm(x, 32, w, b).relu(), atol=1e-4, rtol=1e-4)
    )
ub_compiled = kernels.COMPILER_INVOCATIONS - before

# 2. Unprovable unbacked divisor (no lower bound proving u // 32 > 0) must return None
#    (refused with UnsupportedCubeCL, never raises GuardOnDataDependentSymNode or assumes positive).
se = ShapeEnv()
u0 = se.create_unbacked_symint().node.expr
sv = SizeVarAllocator(se)
class _FakeGraph:
    sizevars = sv
with V.set_graph_handler(_FakeGraph()):
    unprovable_adm = admission.prove_positive_divisor(FloorDiv(u0, 32), install_guard=False)
    unprovable_cg = admission.prove_positive_divisor(FloorDiv(u0, 32), install_guard=True)
    # Constrained unbacked symbol proves positive without installing guards:
    se.guard_or_defer_runtime_assert(u0 >= 32, "test")
    provable_unbacked = admission.prove_positive_divisor(FloorDiv(u0, 32), install_guard=True)
    # Loop-dependent divisor referencing forbidden symbol is refused:
    lin = sympy.Symbol("xindex", integer=True, positive=True)
    loop_refused = admission.prove_positive_divisor(lin + 1, forbidden_symbols=frozenset((lin,)))
    # Reduction index (nonnegative r0_0) is refused when in forbidden_symbols:
    r0 = sympy.Symbol("r0_0", integer=True, nonnegative=True)
    reduce_refused = admission.prove_positive_divisor(r0 + 1, forbidden_symbols=frozenset((r0,)))
    # Refused outer expr with inner backed divisor must NOT leak inner guards:
    se_leak = ShapeEnv()
    from torch.fx.experimental.symbolic_shapes import DimDynamic
    from torch._dynamo.source import ConstantSource
    s_a = se_leak.create_symintnode(
        se_leak.create_symbol(10, source=ConstantSource("a"), dynamic_dim=DimDynamic.DYNAMIC),
        hint=10,
    ).node.expr
    s_b = se_leak.create_symintnode(
        se_leak.create_symbol(4, source=ConstantSource("b"), dynamic_dim=DimDynamic.DYNAMIC),
        hint=4,
    ).node.expr
    u_leak = se_leak.create_unbacked_symint().node.expr
    sv_leak = SizeVarAllocator(se_leak)
    guards_before = len(se_leak.guards)
    # Outer unbacked sum with inner backed divisor (s_a // (s_b - 2)):
    leak_unbacked = admission.prove_positive_divisor(
        u_leak + FloorDiv(s_a, s_b - 2), install_guard=True, sizevars=sv_leak
    )
    # Outer negative hint with inner backed divisor:
    leak_neghint = admission.prove_positive_divisor(
        FloorDiv(s_a, s_b - 2) - 100, install_guard=True, sizevars=sv_leak
    )
    guards_after = len(se_leak.guards)

# 2b. _has_unencodable_layout respects launch-invariant positive divisors (Pass 2 attribution):
from cubecl_torch.inductor.node_fallback import _has_unencodable_layout
from torch._subclasses.fake_tensor import FakeTensorMode
with FakeTensorMode(shape_env=se_leak) as fake_mode:
    t_sym = torch.empty((10,), device="cuda")
    # Build a fake tensor whose size uses a provably positive derived divisor s_a // (s_b - 2).
    sym_div = se_leak.create_symintnode(FloorDiv(s_a, s_b - 2), hint=5)
    t_div = torch.empty((sym_div,), device="cuda")
fake_fx_node = torch.fx.Graph().placeholder("x")
fake_fx_node.meta["val"] = t_div
layout_unencodable = _has_unencodable_layout(fake_fx_node)
layout_guards_after = len(se_leak.guards)

# 2c. _exact_floordiv handles Pow cancellation cleanly:
s_sym = sympy.Symbol("s89", integer=True, positive=True)
exact_pow = str(codegen._exact_floordiv(2048 * s_sym**2, s_sym))

# 3. Exceeding the 32-scalar ABI limit raises UnsupportedCubeCL (never MalformedDescriptor).
class _FakeArgs:
    def size(self, sym):
        pass
fake_kernel = codegen.CubeCLKernel.__new__(codegen.CubeCLKernel)
fake_kernel.runtime_symbols = []
fake_kernel.positive_runtime_symbols = set()
fake_kernel.args = _FakeArgs()
for idx in range(32):
    fake_kernel._register_runtime_symbol(sympy.Symbol(f"s{idx}", integer=True, positive=True))
scalar_limit_err = None
try:
    fake_kernel._register_runtime_symbol(sympy.Symbol("s32", integer=True, positive=True))
except UnsupportedCubeCL as exc:
    scalar_limit_err = str(exc)

print(json.dumps({
    "ub_matches": ub_matches,
    "ub_compiled": ub_compiled,
    "unprovable_adm": unprovable_adm is None,
    "unprovable_cg": unprovable_cg is None,
    "provable_unbacked": str(provable_unbacked),
    "loop_refused": loop_refused is None,
    "reduce_refused": reduce_refused is None,
    "leak_unbacked": leak_unbacked is None,
    "leak_neghint": leak_neghint is None,
    "guards_unchanged": guards_before == guards_after == layout_guards_after,
    "layout_unencodable": layout_unencodable,
    "exact_pow": exact_pow,
    "scalar_limit_err": scalar_limit_err,
}))
""",
        cache_dir,
    )
    assert result["ub_matches"] == [True, True, True]
    assert result["ub_compiled"] > 0
    assert result["unprovable_adm"] is True
    assert result["unprovable_cg"] is True
    assert "u0" in result["provable_unbacked"]
    assert result["loop_refused"] is True
    assert result["reduce_refused"] is True
    assert result["leak_unbacked"] is True
    assert result["leak_neghint"] is True
    assert result["guards_unchanged"] is True
    assert result["layout_unencodable"] is False
    assert result["exact_pow"] == "2048*s89"
    assert result["scalar_limit_err"] is not None
    assert "32" in result["scalar_limit_err"]


def test_strict_dynamic_repeated_symbol_square_tiling(cache_dir):
    """Repeated dynamic symbol (s, s, C) with 1D flat tiling avoids CantSplit on ((C*s**2)//s)."""
    result = run_python(
        """
import functools
from cubecl_torch.inductor import kernels

strict_backend = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="strict"
)

def fn(a, w):
    return a[:, None, :] + a[None, :, :] + w

compile_calls = []
def counting_strict(gm, inputs):
    compile_calls.append(len(inputs))
    return strict_backend(gm, inputs)

before = kernels.COMPILER_INVOCATIONS
compiled = torch.compile(fn, backend=counting_strict, dynamic=False)
w = torch.randn(2048, device="cuda", dtype=torch.float32)
matches = []
for i, s in enumerate((48, 32, 17)):
    torch.manual_seed(s)
    a = torch.randn(s, 2048, device="cuda", dtype=torch.float32)
    if i == 0:
        torch._dynamo.mark_dynamic(a, 0)
    y = compiled(a, w)
    matches.append(torch.allclose(y, fn(a, w), atol=1e-5, rtol=1e-5))
compiled_count = kernels.COMPILER_INVOCATIONS - before

print(json.dumps({
    "matches": matches,
    "compile_calls": len(compile_calls),
    "compiled_count": compiled_count,
}))
""",
        cache_dir,
    )
    assert result["matches"] == [True, True, True]
    assert result["compile_calls"] == 1
    assert result["compiled_count"] > 0
