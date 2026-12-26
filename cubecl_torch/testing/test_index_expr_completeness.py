"""GPU and unit tests for index-expr-completeness (4z8.26 Abs/Where and 4z8.8 value_expr SSA)."""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("index-expr-completeness-cache")


def test_value_expr_typing_rounding_and_address_separation(cache_dir):
    """4z8.8: Per-op typing/rounding, pure-int preservation, and address refusal of floating ops."""
    result = run_python(
        """
import sympy
from torch.utils._sympy.functions import (
    CeilToInt,
    FloatPow,
    FloatTrueDiv,
    FloorDiv,
    FloorToInt,
    IntTrueDiv,
    ModularIndexing,
    PowByNatural,
    RoundToInt,
    ToFloat,
    TruncToFloat,
    TruncToInt,
    Where,
)
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.compiler.indexing import encode
from cubecl_torch.inductor import admission

s0 = sympy.Symbol("s0", integer=True, positive=True)
s1 = sympy.Symbol("s1", integer=True)
x = sympy.Symbol("x", integer=True, nonnegative=True)

# 1. Pure-integer expressions do NOT trigger the floating value-expr path.
assert admission.has_value_only_sympy_ops(x + 2 * s0 - 1) is False
assert admission.has_value_only_sympy_ops(Where(x < s0, sympy.Abs(x - 4), s0)) is False
assert admission.has_value_only_sympy_ops(IntTrueDiv(s0, 25)) is True
assert admission.has_value_only_sympy_ops(sympy.Rational(3, 7)) is True
assert admission.has_value_only_sympy_ops(sympy.Float(0.5)) is True
assert admission.has_value_only_sympy_ops(TruncToFloat(ToFloat(x) + 0.5)) is True

# 2. Typed validation returns exact scalar kinds ("int64" vs "float64").
sym_map = lambda s: 0
assert admission.validate_value_expr(IntTrueDiv(s0, 25), sym_map) == "float64"
assert admission.validate_value_expr(FloatTrueDiv(s0, 25), sym_map) == "float64"
assert admission.validate_value_expr(ToFloat(s0), sym_map) == "float64"
assert admission.validate_value_expr(FloorToInt(IntTrueDiv(s0, 25) * x), sym_map) == "int64"
assert admission.validate_value_expr(CeilToInt(IntTrueDiv(s0, 25)), sym_map) == "int64"
assert admission.validate_value_expr(TruncToInt(IntTrueDiv(s0, 25)), sym_map) == "int64"
assert admission.validate_value_expr(RoundToInt(IntTrueDiv(s0, 25)), sym_map) == "int64"
assert admission.validate_value_expr(TruncToFloat(IntTrueDiv(s0, 25)), sym_map) == "float64"
assert admission.validate_value_expr(FloatPow(ToFloat(s0), 0.5), sym_map) == "float64"
assert admission.validate_value_expr(PowByNatural(s0, s1), sym_map) == "float64"
assert admission.validate_value_expr(sympy.Float(0.0), sym_map) == "float64"
assert admission.validate_value_expr(sympy.Float(-0.0), sym_map) == "float64"
assert admission.validate_value_expr(sympy.Float(2.0), sym_map) == "float64"
assert admission.validate_value_expr(sympy.Float(0.5), sym_map) == "float64"
assert admission.validate_value_expr(sympy.Rational(3, 7), sym_map) == "float64"
assert admission.validate_value_expr(Where(IntTrueDiv(s0, 25) > 0.5, x + 1, s0), sym_map) == "int64"
assert admission.validate_value_expr(Where(x < s0, IntTrueDiv(s0, 25), s0), sym_map) == "float64"
assert admission.validate_value_expr(
    ModularIndexing(FloorToInt(IntTrueDiv(s0, 25) * x), 1, s0), sym_map
) == "int64"

# 3. Direct address encoding still strictly rejects floating/rounding SymPy ops.
address_rejected = []
for expr in (
    IntTrueDiv(s0, 25),
    sympy.Float(0.5),
    sympy.Rational(1, 3),
    FloorToInt(IntTrueDiv(s0, 25)),
):
    try:
        encode(expr, sym_map, x)
        address_rejected.append(False)
    except UnsupportedCubeCL:
        address_rejected.append(True)

# 4. Floating FloorDiv and loop-dependent FloorDiv divisor in value_expr are refused.
float_floordiv_refused = False
try:
    admission.validate_value_expr(FloorDiv(IntTrueDiv(s0, 25), 2), sym_map)
except UnsupportedCubeCL:
    float_floordiv_refused = True

loop_div_refused = False
try:
    admission.validate_value_expr(
        FloorDiv(FloorToInt(IntTrueDiv(s0, 25)), x + 1),
        sym_map,
        forbidden_symbols=frozenset((x,)),
    )
except UnsupportedCubeCL:
    loop_div_refused = True

# 5. Direct unit test for _value_only_index_names across root_block & subblocks:
#    value-only keys classify as value_only; shared (load+index_expr), unused, and
#    subblock-load keys remain strictly address (signed int64) expressions.
import types
root_g = torch.fx.Graph()
ops_ph = root_g.placeholder("ops")
gi_val = root_g.call_module("get_index", ("idx_val",))
root_g.call_method("index_expr", (ops_ph, gi_val, torch.float64))
gi_shared = root_g.call_module("get_index", ("idx_shared",))
root_g.call_method("index_expr", (ops_ph, gi_shared, torch.float64))
root_g.call_method("load", (ops_ph, "buf0", gi_shared))
root_g.call_module("get_index", ("idx_unused",))
gi_sub_val = root_g.call_module("get_index", ("idx_sub_load",))
root_g.call_method("index_expr", (ops_ph, gi_sub_val, torch.float64))

sub_g = torch.fx.Graph()
sub_ops = sub_g.placeholder("ops")
gi_sub_only = sub_g.call_module("get_index", ("idx_sub_val_only",))
sub_g.call_method("value_expr", (sub_ops, gi_sub_only, torch.float64))
gi_sub_ld = sub_g.call_module("get_index", ("idx_sub_load",))
sub_g.call_method("load", (sub_ops, "buf1", gi_sub_ld))

fake_body = types.SimpleNamespace(
    root_block=types.SimpleNamespace(graph=root_g),
    subblocks={"masked_subblock0": types.SimpleNamespace(graph=sub_g)},
)
classified_val_only = sorted(admission._value_only_index_names(fake_body))
assert classified_val_only == ["idx_sub_val_only", "idx_val"], classified_val_only

# 6. GPU verification of TruncToFloat (-0.0 -> +0.0 canonicalization), RoundToInt
#    (IEEE half-to-even llrint), and sympy.Float/Rational literal handling via direct
#    CubeCLKernel.lower_value_expr compilation + execution.
import functools
from cubecl_torch.inductor import codegen
from cubecl_torch.testing.fixtures import physical

def run_lowered_value_expr(sym_expr, target_dtype, n=8):
    from torch._inductor.codegen.simd import SIMDKernelFeatures
    from torch._inductor.sizevars import SizeVarAllocator
    from torch._inductor.virtualized import V
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    class _MinGraph:
        sizevars = SizeVarAllocator(ShapeEnv())
        scheduler = None

    with V.set_graph_handler(_MinGraph()):
        k = codegen.CubeCLKernel(
            {"x": sympy.Integer(n)},
            features=SIMDKernelFeatures([], sympy.Integer(n), sympy.S.One),
        )
        x_sym = k.range_trees[0].index_sym()
        with k:
            expr_bound = sym_expr.xreplace({x: x_sym})
            val = k.lower_value_expr(expr_bound, target_dtype)
            k.operations.append(
                {
                    "op": "store",
                    "args": [val.ssa],
                    "dtype": codegen.DTYPES[target_dtype],
                    "semantic_dtype": codegen.DTYPES[target_dtype],
                    "buffer": 0,
                    "index": {"op": "linear"},
                }
            )
            semantic = {
                "schema": 4,
                "index_dtype": "int64",
                "numel": {"op": "constant", "value": n},
                "scalars": [],
                "buffers": [
                    {
                        "access": "write",
                        "dtype": codegen.DTYPES[target_dtype],
                        "size": [{"op": "constant", "value": n}],
                        "stride": [{"op": "constant", "value": 1}],
                        "offset": {"op": "constant", "value": 0},
                    }
                ],
                "ops": k.operations,
                "effects": {"rng": None, "mutation": False},
            }
    compiled_k = physical(semantic, "scalar_pointwise_baseline")
    out = torch.empty(n, device="cuda", dtype=target_dtype)
    compiled_k((), out)
    return out

# TruncToFloat on [-0.5, +0.5] must produce +0.0 (never -0.0, signbit False).
trunc_out = run_lowered_value_expr(TruncToFloat(IntTrueDiv(x - 1, 2)), torch.float64, n=4)
# x=0 -> -0.5 -> +0.0; x=1 -> 0.0 -> +0.0; x=2 -> +0.5 -> +0.0; x=3 -> 1.0 -> 1.0
assert trunc_out.tolist() == [0.0, 0.0, 0.0, 1.0], trunc_out.tolist()
assert not torch.signbit(trunc_out[0]).item(), "TruncToFloat(-0.5) must canonicalize -0.0 to +0.0"

# RoundToInt on half-integers matches IEEE half-to-even (llrint):
# x=0..7 -> (2*x - 5)/2 = -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5 -> [-2, -2, 0, 0, 2, 2, 4, 4]
round_out = run_lowered_value_expr(RoundToInt(IntTrueDiv(2 * x - 5, 2)), torch.int64, n=8)
assert round_out.tolist() == [-2, -2, 0, 0, 2, 2, 4, 4], round_out.tolist()

# sympy.Float and sympy.Rational literal values (including Float(0.0) where SymPy sets is_integer=True,
# plus Float(2.0), Float(0.5), Float(-0.5), and non-integer Rational(3, 7)).
pos_zero_out = run_lowered_value_expr(sympy.Float(0.0), torch.float64, n=1)
assert pos_zero_out[0].item() == 0.0 and torch.signbit(pos_zero_out[0]).item() is False
neg_half_out = run_lowered_value_expr(sympy.Float(-0.5), torch.float64, n=1)
assert neg_half_out[0].item() == -0.5
float_two_out = run_lowered_value_expr(sympy.Float(2.0) + sympy.Float(0.5), torch.float64, n=1)
assert float_two_out[0].item() == 2.5
rational_out = run_lowered_value_expr(sympy.Rational(3, 7), torch.float64, n=1)
assert abs(rational_out[0].item() - (3.0 / 7.0)) <= 1e-15

# 7. Pure-integer index_expr stays strictly int64 with zero float64 ops in the descriptor.
strict = functools.partial(ci.compile_backend, tuning="baseline", fallback="strict")
def pure_int_idx(x):
    return x + torch.arange(x.shape[0], device=x.device, dtype=torch.int64).to(x.dtype)

fn_pi = torch.compile(pure_int_idx, backend=strict, dynamic=True)
y_pi = fn_pi(torch.randn(17, device="cuda"))
kernel_events = [e for e in codegen.TRACE if e.get("event") == "kernel"]
pure_int_has_f64 = any(
    op.get("dtype") == "float64"
    for e in kernel_events
    for op in e["descriptor"]["ops"]
)

print(json.dumps({
    "address_rejected": address_rejected,
    "float_floordiv_refused": float_floordiv_refused,
    "loop_div_refused": loop_div_refused,
    "pure_int_has_f64": pure_int_has_f64,
    "pure_int_kernels": len(kernel_events),
}))
""",
        cache_dir,
        env={"CUBECL_TORCH_TRACE": "1"},
    )
    assert result["address_rejected"] == [True, True, True, True]
    assert result["float_floordiv_refused"] is True
    assert result["loop_div_refused"] is True
    assert result["pure_int_has_f64"] is False
    assert result["pure_int_kernels"] >= 1


def test_dynamic_interpolate_all_modes_fwd_and_bwd(cache_dir):
    """4z8.8: Dynamic F.interpolate (all modes, fwd+bwd, rounding-sensitive odd sizes) compiles strictly & gracefully."""
    result = run_python(
        """
import functools
import sys
import torch.nn.functional as F
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

strict = functools.partial(ci.compile_backend, tuning="baseline", fallback="strict")

def check_mode(name, fn, shapes, *, bwd=True, atol=1e-4, rtol=1e-4):
    torch._dynamo.reset()
    before = kernels.COMPILER_INVOCATIONS
    compiled = torch.compile(fn, backend=strict, dynamic=True)
    ok = []
    for sh in shapes:
        torch.manual_seed(sum(sh))
        x = torch.randn(sh, device="cuda", requires_grad=bwd)
        x_ref = x.detach().clone().requires_grad_(bwd)
        y = compiled(x)
        y_ref = fn(x_ref)
        fwd_ok = torch.allclose(y, y_ref, atol=atol, rtol=rtol)
        bwd_ok = True
        if bwd:
            y.sum().backward()
            y_ref.sum().backward()
            bwd_ok = torch.allclose(x.grad, x_ref.grad, atol=atol, rtol=rtol)
        ok.append(bool(fwd_ok and bwd_ok))
    return ok, kernels.COMPILER_INVOCATIONS - before

outcomes = {}
# Rounding-sensitive odd/non-divisible spatial sizes (upsample & downsample, including 1->5).
shapes_2d = ((1, 8, 16, 16), (2, 8, 13, 19), (1, 8, 31, 11), (1, 8, 7, 17), (1, 8, 1, 5))
outcomes["nearest"] = check_mode(
    "nearest", lambda x: F.interpolate(x, size=(25, 19), mode="nearest"), shapes_2d
)
outcomes["nearest_exact"] = check_mode(
    "nearest_exact",
    lambda x: F.interpolate(x, size=(25, 19), mode="nearest-exact"),
    shapes_2d,
    atol=0.0,
    rtol=0.0,
)
outcomes["bilinear_f"] = check_mode(
    "bilinear_f",
    lambda x: F.interpolate(x, size=(25, 19), mode="bilinear", align_corners=False),
    shapes_2d,
)
outcomes["bilinear_t"] = check_mode(
    "bilinear_t",
    lambda x: F.interpolate(x, size=(25, 19), mode="bilinear", align_corners=True),
    ((1, 8, 16, 16), (2, 8, 13, 19), (1, 8, 31, 11)),
)
outcomes["bicubic_f"] = check_mode(
    "bicubic_f",
    lambda x: F.interpolate(x, size=(25, 19), mode="bicubic", align_corners=False),
    ((1, 8, 16, 16), (2, 8, 13, 19), (1, 8, 7, 17), (1, 8, 1, 5)),
)
outcomes["bicubic_t"] = check_mode(
    "bicubic_t",
    lambda x: F.interpolate(x, size=(25, 19), mode="bicubic", align_corners=True),
    ((1, 8, 16, 16), (2, 8, 13, 19), (1, 8, 7, 17)),
)
outcomes["linear"] = check_mode(
    "linear",
    lambda x: F.interpolate(x, size=29, mode="linear", align_corners=False),
    ((2, 8, 13), (2, 8, 31), (1, 8, 7), (1, 8, 1)),
)
outcomes["trilinear"] = check_mode(
    "trilinear",
    lambda x: F.interpolate(x, size=(7, 13, 11), mode="trilinear", align_corners=False),
    ((1, 4, 5, 9, 8), (1, 4, 9, 7, 12)),
)
outcomes["area"] = check_mode(
    "area",
    lambda x: F.interpolate(x, size=(8, 8), mode="area"),
    ((1, 8, 16, 16), (2, 8, 24, 16)),
    bwd=False,
)

# Graceful mode also compiles dynamic interpolate with zero fallbacks.
torch._dynamo.reset()
rec = FallbackRecorder()
graceful = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
)
fn_g = lambda x: F.interpolate(x, size=(25, 19), mode="bilinear", align_corners=False)
xg = torch.randn(2, 8, 13, 17, device="cuda", requires_grad=True)
yg = torch.compile(fn_g, backend=graceful, dynamic=True)(xg)
yg.sum().backward()
graceful_fallbacks = [
    e.category
    for e in rec.accepted_events()
    if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
]

print(json.dumps({
    "outcomes": {k: {"ok": v[0], "compiled": v[1]} for k, v in outcomes.items()},
    "graceful_fallbacks": graceful_fallbacks,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    for name, info in result["outcomes"].items():
        assert all(info["ok"]), f"{name} failed: {info}"
        assert info["compiled"] > 0, f"{name} compiled 0 kernels"
    assert result["graceful_fallbacks"] == []
    assert result["gil"] is False
    assert result["triton_loaded"] is False


def test_reflect_pad_and_stft_strict_and_graceful(cache_dir):
    """4z8.26: Static & dynamic F.pad(reflect) 1D/2D/3D (fwd+bwd) and STFT reflect indexing compile natively."""
    result = run_python(
        """
import functools
import sys
import torch.nn.functional as F
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

strict = functools.partial(ci.compile_backend, tuning="baseline", fallback="strict")

def check_pad(fn, shapes, *, dynamic):
    torch._dynamo.reset()
    before = kernels.COMPILER_INVOCATIONS
    compiled = torch.compile(fn, backend=strict, dynamic=dynamic)
    ok = []
    for sh in shapes:
        torch.manual_seed(sum(sh))
        x = torch.randn(sh, device="cuda", requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        y = compiled(x)
        y_ref = fn(x_ref)
        y.sum().backward()
        y_ref.sum().backward()
        ok.append(
            bool(
                torch.equal(y, y_ref)
                and torch.allclose(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
            )
        )
    return ok, kernels.COMPILER_INVOCATIONS - before

pad_results = {
    "1d_static": check_pad(
        lambda x: F.pad(x, (4, 5), mode="reflect"), ((2, 8, 16),), dynamic=False
    ),
    "1d_dyn": check_pad(
        lambda x: F.pad(x, (4, 5), mode="reflect"),
        ((2, 8, 16), (3, 8, 23), (1, 8, 9)),
        dynamic=True,
    ),
    "2d_static": check_pad(
        lambda x: F.pad(x, (3, 2, 4, 1), mode="reflect"),
        ((2, 4, 12, 10),),
        dynamic=False,
    ),
    "2d_dyn": check_pad(
        lambda x: F.pad(x, (3, 2, 4, 1), mode="reflect"),
        ((2, 4, 12, 10), (1, 4, 17, 13), (3, 4, 7, 8)),
        dynamic=True,
    ),
    "3d_dyn": check_pad(
        lambda x: F.pad(x, (2, 1, 3, 2, 1, 2), mode="reflect"),
        ((1, 4, 6, 8, 7), (2, 4, 5, 9, 6)),
        dynamic=True,
    ),
}

# Real-valued STFT reflect-padding indexing (static & dynamic, distinct from the
# upstream PyTorch 2.14.1 complex-view AOTAutograd gen_alias_from_base bug).
stft_ok = {}
for dyn_label, dyn in (("static", False), ("dynamic", True)):
    torch._dynamo.reset()
    before = kernels.COMPILER_INVOCATIONS
    win = torch.hann_window(256, device="cuda")
    fn_stft = lambda x: torch.stft(
        x,
        n_fft=256,
        hop_length=64,
        win_length=256,
        window=win,
        return_complex=False,
        center=True,
        pad_mode="reflect",
    )
    compiled_stft = torch.compile(fn_stft, backend=strict, dynamic=dyn)
    matches = []
    for length in ((1024,) if not dyn else (1024, 1536, 768)):
        torch.manual_seed(length)
        wav = torch.randn(2, length, device="cuda")
        matches.append(
            bool(torch.allclose(compiled_stft(wav), fn_stft(wav), atol=1e-4, rtol=1e-4))
        )
    stft_ok[dyn_label] = {
        "ok": matches,
        "compiled": kernels.COMPILER_INVOCATIONS - before,
    }

# Graceful mode compiles dynamic reflect pad + STFT with zero fallbacks.
torch._dynamo.reset()
rec = FallbackRecorder()
graceful = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
)
fn_g = lambda x: F.pad(x * 2.0, (3, 2, 4, 1), mode="reflect").relu()
xg = torch.randn(2, 4, 12, 10, device="cuda", requires_grad=True)
yg = torch.compile(fn_g, backend=graceful, dynamic=True)(xg)
yg.sum().backward()
graceful_fallbacks = [
    e.category
    for e in rec.accepted_events()
    if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
]

print(json.dumps({
    "pad_results": {k: {"ok": v[0], "compiled": v[1]} for k, v in pad_results.items()},
    "stft_ok": stft_ok,
    "graceful_fallbacks": graceful_fallbacks,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    for name, info in result["pad_results"].items():
        assert all(info["ok"]), f"{name} failed: {info}"
        assert info["compiled"] > 0, f"{name} compiled 0 kernels"
    for name, info in result["stft_ok"].items():
        assert all(info["ok"]), f"stft {name} failed: {info}"
        assert info["compiled"] > 0, f"stft {name} compiled 0 kernels"
    assert result["graceful_fallbacks"] == []
    assert result["gil"] is False
    assert result["triton_loaded"] is False
