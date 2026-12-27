"""CPU, GPU, and Triton-differential tests for index-expr-completeness (4z8.26 + 4z8.8)."""

from __future__ import annotations

import os
import subprocess
import types
from pathlib import Path

import pytest
import sympy
import torch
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
from cubecl_torch.testing.fixtures import REPO, run_python

TRITON_PYTHON = Path("/home/imi/Projects/sd-scripts/.venv-wsl/bin/python")
NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("index-expr-completeness-cache")


def test_value_expr_admission_and_address_separation_cpu():
    """4z8.8 (CPU-only): Value-only admission typing, consumer separation, and address refusal."""
    s0 = sympy.Symbol("s0", integer=True, positive=True)
    s1 = sympy.Symbol("s1", integer=True)
    x = sympy.Symbol("x", integer=True, nonnegative=True)

    # 1. Pure-integer expressions do NOT trigger the floating value-expr path.
    assert admission.has_value_only_sympy_ops(x + 2 * s0 - 1) is False
    assert (
        admission.has_value_only_sympy_ops(Where(x < s0, sympy.Abs(x - 4), s0)) is False
    )
    assert admission.has_value_only_sympy_ops(IntTrueDiv(s0, 25)) is True
    assert admission.has_value_only_sympy_ops(sympy.Rational(3, 7)) is True
    assert admission.has_value_only_sympy_ops(sympy.Float(0.5)) is True
    assert admission.has_value_only_sympy_ops(TruncToFloat(ToFloat(x) + 0.5)) is True

    # 2. Typed validation returns exact scalar kinds ("int64" vs "float64").
    def sym_map(_s):
        return 0

    assert admission.validate_value_expr(IntTrueDiv(s0, 25), sym_map) == "float64"
    assert admission.validate_value_expr(FloatTrueDiv(s0, 25), sym_map) == "float64"
    assert admission.validate_value_expr(ToFloat(s0), sym_map) == "float64"
    assert (
        admission.validate_value_expr(FloorToInt(IntTrueDiv(s0, 25) * x), sym_map)
        == "int64"
    )
    assert admission.validate_value_expr(CeilToInt(IntTrueDiv(s0, 25)), sym_map) == (
        "int64"
    )
    assert admission.validate_value_expr(TruncToInt(IntTrueDiv(s0, 25)), sym_map) == (
        "int64"
    )
    assert admission.validate_value_expr(RoundToInt(IntTrueDiv(s0, 25)), sym_map) == (
        "int64"
    )
    assert admission.validate_value_expr(TruncToFloat(IntTrueDiv(s0, 25)), sym_map) == (
        "float64"
    )
    assert admission.validate_value_expr(FloatPow(ToFloat(s0), 0.5), sym_map) == (
        "float64"
    )
    assert admission.validate_value_expr(PowByNatural(s0, s1), sym_map) == "float64"
    assert admission.validate_value_expr(sympy.Float(0.0), sym_map) == "float64"
    assert admission.validate_value_expr(sympy.Float(2.0), sym_map) == "float64"
    assert admission.validate_value_expr(sympy.Float(0.5), sym_map) == "float64"
    assert admission.validate_value_expr(sympy.Rational(3, 7), sym_map) == "float64"
    assert (
        admission.validate_value_expr(
            Where(IntTrueDiv(s0, 25) > 0.5, x + 1, s0), sym_map
        )
        == "int64"
    )
    assert (
        admission.validate_value_expr(Where(x < s0, IntTrueDiv(s0, 25), s0), sym_map)
        == "float64"
    )
    assert (
        admission.validate_value_expr(
            ModularIndexing(FloorToInt(IntTrueDiv(s0, 25) * x), 1, s0), sym_map
        )
        == "int64"
    )
    assert (
        admission.validate_value_expr(
            ModularIndexing(FloorToInt(IntTrueDiv(s0, 25) * x), 2, s0), sym_map
        )
        == "int64"
    )

    # 3. Direct address encoding still strictly rejects floating/rounding SymPy ops.
    for expr in (
        IntTrueDiv(s0, 25),
        sympy.Float(0.5),
        sympy.Rational(1, 3),
        FloorToInt(IntTrueDiv(s0, 25)),
    ):
        with pytest.raises(UnsupportedCubeCL):
            encode(expr, sym_map, x)

    # 4. Floating FloorDiv and loop-dependent FloorDiv/ModularIndexing divisors refused.
    with pytest.raises(UnsupportedCubeCL):
        admission.validate_value_expr(FloorDiv(IntTrueDiv(s0, 25), 2), sym_map)
    with pytest.raises(UnsupportedCubeCL):
        admission.validate_value_expr(
            FloorDiv(FloorToInt(IntTrueDiv(s0, 25)), x + 1),
            sym_map,
            forbidden_symbols=frozenset((x,)),
        )
    with pytest.raises(UnsupportedCubeCL):
        admission.validate_value_expr(
            ModularIndexing(FloorToInt(IntTrueDiv(s0, 25)), x + 1, s0),
            sym_map,
            forbidden_symbols=frozenset((x,)),
        )

    # 5. _value_only_index_names across root_block & subblocks:
    #    value-only keys classify as value_only; shared (load+index_expr), unused, and
    #    subblock-load keys remain strictly address (signed int64) expressions.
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
    assert sorted(admission._value_only_index_names(fake_body)) == [
        "idx_sub_val_only",
        "idx_val",
    ]


@NEEDS_CUDA
def test_value_expr_gpu_typing_rounding_and_signed_mod(cache_dir):
    """4z8.8 (GPU): Direct lower_value_expr execution across all value-path branches & edge cases."""
    result = run_python(
        """
import functools
import math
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
from cubecl_torch.inductor import codegen
from cubecl_torch.testing.fixtures import physical

x = sympy.Symbol("x", integer=True, nonnegative=True)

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

# 1. TruncToFloat canonicalizes -0.0 -> +0.0 (signbit False).
trunc_out = run_lowered_value_expr(TruncToFloat(IntTrueDiv(x - 1, 2)), torch.float64, n=4)
assert trunc_out.tolist() == [0.0, 0.0, 0.0, 1.0], trunc_out.tolist()
assert not torch.signbit(trunc_out[0]).item()

# 2. RoundToInt matches IEEE half-to-even (llrint).
round_out = run_lowered_value_expr(RoundToInt(IntTrueDiv(2 * x - 5, 2)), torch.int64, n=8)
assert round_out.tolist() == [-2, -2, 0, 0, 2, 2, 4, 4], round_out.tolist()

# 3. CeilToInt and TruncToInt on negative & positive fractions.
ceil_out = run_lowered_value_expr(CeilToInt(IntTrueDiv(x - 3, 2)), torch.int64, n=6)
assert ceil_out.tolist() == [-1, -1, 0, 0, 1, 1], ceil_out.tolist()
trunci_out = run_lowered_value_expr(TruncToInt(IntTrueDiv(x - 3, 2)), torch.int64, n=6)
assert trunci_out.tolist() == [-1, -1, 0, 0, 0, 1], trunci_out.tolist()

# 4. sympy.Float (0.0, -0.5, 2.0, 0.5) and sympy.Rational(3, 7).
pos_zero_out = run_lowered_value_expr(sympy.Float(0.0), torch.float64, n=1)
assert pos_zero_out[0].item() == 0.0 and torch.signbit(pos_zero_out[0]).item() is False
neg_half_out = run_lowered_value_expr(sympy.Float(-0.5), torch.float64, n=1)
assert neg_half_out[0].item() == -0.5
float_two_out = run_lowered_value_expr(sympy.Float(2.0), torch.float64, n=1)
assert float_two_out[0].item() == 2.0
rational_out = run_lowered_value_expr(sympy.Rational(3, 7), torch.float64, n=1)
assert abs(rational_out[0].item() - (3.0 / 7.0)) <= 1e-15

# 5. Signed ModularIndexing (b=1 and b>1) and sympy.Mod use C truncdiv + C remainder
#    (matching TritonPrinter `(x // div) % mod`), NOT Python floor remainder.
mod_idx_b1 = run_lowered_value_expr(
    ModularIndexing(FloorToInt(IntTrueDiv(x - 1, 2)), 1, 4), torch.int64, n=4
)
# q = [-1, 0, 0, 1] -> C rem by 4 = [-1, 0, 0, 1] (Python rem would wrongly give [3, 0, 0, 1]).
assert mod_idx_b1.tolist() == [-1, 0, 0, 1], mod_idx_b1.tolist()

mod_idx_b2 = run_lowered_value_expr(
    ModularIndexing(FloorToInt(IntTrueDiv(2 * x - 7, 2)), 2, 4), torch.int64, n=8
)
# a = [-4, -3, -2, -1, 0, 1, 2, 3]; C truncdiv(a, 2) = [-2, -1, -1, 0, 0, 0, 1, 1]; C rem 4 = same.
assert mod_idx_b2.tolist() == [-2, -1, -1, 0, 0, 0, 1, 1], mod_idx_b2.tolist()

sympy_mod_neg = run_lowered_value_expr(
    sympy.Mod(FloorToInt(IntTrueDiv(x - 1, 2)), 4), torch.int64, n=4
)
assert sympy_mod_neg.tolist() == [-1, 0, 0, 1], sympy_mod_neg.tolist()

# FloorDiv on negative value-path dividend still uses floor division.
fdiv_neg = run_lowered_value_expr(
    FloorDiv(FloorToInt(IntTrueDiv(x - 1, 2)), 2), torch.int64, n=4
)
# a = [-1, 0, 0, 1] -> floor_div by 2 = [-1, 0, 0, 0].
assert fdiv_neg.tolist() == [-1, 0, 0, 0], fdiv_neg.tolist()

# 6. Intentional float64 IntTrueDiv precision above 2^24 (matches eager Python,
#    avoiding Triton's tl.float32 truncation of 16777219 -> 16777220).
prec_out = run_lowered_value_expr(
    FloorToInt(IntTrueDiv(x + 16777216, 2)), torch.int64, n=8
)
expected_prec = [(16777216 + i) // 2 for i in range(8)]
assert prec_out.tolist() == expected_prec, (prec_out.tolist(), expected_prec)

# 7. Value-path predicates (And/Or/Not/lt/le/gt/ge/eq/ne), Where (mixed int64/float64),
#    float Max/Min/Abs, and FloatPow / PowByNatural / float Pow.
where_mixed = run_lowered_value_expr(
    Where(
        sympy.And(x >= 1, sympy.Not(sympy.Eq(x, 2))),
        IntTrueDiv(x, 2),
        x,
    ),
    torch.float64,
    n=4,
)
assert where_mixed.tolist() == [0.0, 0.5, 2.0, 1.5], where_mixed.tolist()

where_or_extrema = run_lowered_value_expr(
    Where(
        sympy.Or(IntTrueDiv(x, 2) < 0.75, x > 2),
        sympy.Max(IntTrueDiv(x, 2), sympy.Float(0.25)),
        sympy.Min(sympy.Abs(IntTrueDiv(x - 4, 2)), sympy.Float(0.75)),
    ),
    torch.float64,
    n=4,
)
# x=0 -> Max(0.0, 0.25)=0.25; x=1 -> Max(0.5, 0.25)=0.5; x=2 -> Min(Abs(-1.0), 0.75)=0.75; x=3 -> Max(1.5, 0.25)=1.5
assert where_or_extrema.tolist() == [0.25, 0.5, 0.75, 1.5], where_or_extrema.tolist()

fpow_out = run_lowered_value_expr(
    FloatPow(ToFloat(x + 1), sympy.Float(0.5)), torch.float64, n=4
)
for i, v in enumerate(fpow_out.tolist()):
    assert abs(v - math.sqrt(i + 1)) <= 1e-14

pnat_out = run_lowered_value_expr(
    sympy.Pow(ToFloat(x + 1), sympy.Float(2.0)), torch.float64, n=4
)
assert pnat_out.tolist() == [1.0, 4.0, 9.0, 16.0], pnat_out.tolist()

# 8. Pure-integer index_expr stays strictly int64 with zero float64 ops AND matches eager.
trace_before = len(list(codegen.TRACE))
strict = functools.partial(ci.compile_backend, tuning="baseline", fallback="strict")
def pure_int_idx(t):
    return t + torch.arange(t.shape[0], device=t.device, dtype=torch.int64).to(t.dtype)

x_pi = torch.randn(17, device="cuda")
fn_pi = torch.compile(pure_int_idx, backend=strict, dynamic=True)
y_pi = fn_pi(x_pi)
assert torch.allclose(y_pi, pure_int_idx(x_pi), atol=1e-6, rtol=1e-6)
kernel_events = [e for e in list(codegen.TRACE)[trace_before:] if e.get("event") == "kernel"]
pure_int_has_f64 = any(
    op.get("dtype") == "float64"
    for e in kernel_events
    for op in e["descriptor"]["ops"]
)

print(json.dumps({
    "pure_int_has_f64": pure_int_has_f64,
    "pure_int_kernels": len(kernel_events),
}))
""",
        cache_dir,
        env={"CUBECL_TORCH_TRACE": "1"},
    )
    assert result["pure_int_has_f64"] is False
    assert result["pure_int_kernels"] >= 1


@NEEDS_CUDA
def test_dynamic_interpolate_all_modes_fwd_and_bwd(cache_dir):
    """4z8.8: Dynamic F.interpolate (all 7 modes, fwd+bwd with non-uniform grad, strict & graceful)."""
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
            torch.manual_seed(sum(sh) + 1000)
            grad_w = torch.randn_like(y_ref)
            (y * grad_w).sum().backward()
            (y_ref * grad_w).sum().backward()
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
    atol=1e-5,
    rtol=1e-5,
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
# area fwd + bwd on both divisible and non-divisible spatial sizes.
outcomes["area"] = check_mode(
    "area",
    lambda x: F.interpolate(x, size=(8, 7), mode="area"),
    ((1, 8, 16, 14), (2, 8, 24, 21), (1, 8, 13, 19)),
    bwd=True,
)

# Graceful mode compiles multiple dynamic interpolate modes with zero fallbacks.
graceful_fallbacks = {}
for mode_name, fn_g in (
    ("nearest_exact", lambda x: F.interpolate(x, size=(25, 19), mode="nearest-exact")),
    ("bilinear", lambda x: F.interpolate(x, size=(25, 19), mode="bilinear", align_corners=False)),
    ("bicubic", lambda x: F.interpolate(x, size=(25, 19), mode="bicubic", align_corners=False)),
):
    torch._dynamo.reset()
    rec = FallbackRecorder()
    graceful = functools.partial(
        ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
    )
    xg = torch.randn(2, 8, 13, 17, device="cuda", requires_grad=True)
    yg = torch.compile(fn_g, backend=graceful, dynamic=True)(xg)
    (yg * torch.randn_like(yg)).sum().backward()
    graceful_fallbacks[mode_name] = [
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
    for mode_name, fbs in result["graceful_fallbacks"].items():
        assert fbs == [], f"graceful {mode_name} had fallbacks: {fbs}"
    assert result["gil"] is False
    assert result["triton_loaded"] is False


@NEEDS_CUDA
def test_reflect_pad_and_stft_strict_and_graceful(cache_dir):
    """4z8.26: Static & dynamic F.pad(reflect) 1D/2D/3D (fwd+bwd) and STFT compile strictly & gracefully."""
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
        torch.manual_seed(sum(sh) + 2000)
        grad_w = torch.randn_like(y_ref)
        (y * grad_w).sum().backward()
        (y_ref * grad_w).sum().backward()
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

# Graceful mode compiles dynamic 2D pad, 3D pad (fwd+bwd), and dynamic STFT with zero fallbacks.
graceful_fallbacks = {}
for gname, fn_g, shape, do_bwd in (
    (
        "pad_2d",
        lambda x: F.pad(x * 2.0, (3, 2, 4, 1), mode="reflect").relu(),
        (2, 4, 12, 10),
        True,
    ),
    (
        "pad_3d",
        lambda x: F.pad(x * 2.0, (2, 1, 3, 2, 1, 2), mode="reflect").relu(),
        (1, 4, 6, 8, 7),
        True,
    ),
):
    torch._dynamo.reset()
    rec = FallbackRecorder()
    graceful = functools.partial(
        ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
    )
    xg = torch.randn(shape, device="cuda", requires_grad=do_bwd)
    yg = torch.compile(fn_g, backend=graceful, dynamic=True)(xg)
    if do_bwd:
        (yg * torch.randn_like(yg)).sum().backward()
    graceful_fallbacks[gname] = [
        e.category
        for e in rec.accepted_events()
        if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
    ]

torch._dynamo.reset()
rec_stft = FallbackRecorder()
graceful_stft = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec_stft
)
win_g = torch.hann_window(256, device="cuda")
fn_stft_g = lambda x: torch.stft(
    x,
    n_fft=256,
    hop_length=64,
    win_length=256,
    window=win_g,
    return_complex=False,
    center=True,
    pad_mode="reflect",
)
wav_g = torch.randn(2, 1024, device="cuda")
out_stft_g = torch.compile(fn_stft_g, backend=graceful_stft, dynamic=True)(wav_g)
assert torch.allclose(out_stft_g, fn_stft_g(wav_g), atol=1e-4, rtol=1e-4)
graceful_fallbacks["stft_dyn"] = [
    e.category
    for e in rec_stft.accepted_events()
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
    for name, fbs in result["graceful_fallbacks"].items():
        assert fbs == [], f"graceful {name} had fallbacks: {fbs}"
    assert result["gil"] is False
    assert result["triton_loaded"] is False


@NEEDS_CUDA
@pytest.mark.skipif(
    not TRITON_PYTHON.exists(), reason="pinned Triton reference venv not installed"
)
def test_triton_differential_parity(cache_dir, tmp_path):
    """Differential parity against pinned Inductor+Triton on dynamic interpolate, reflect pad, and STFT."""
    triton_out = tmp_path / "triton_ref.pt"
    cubecl_out = tmp_path / "cubecl_out.pt"

    workload = """
import torch
import torch.nn.functional as F

def run_all(compile_fn):
    results = {}
    cases = [
        ("nearest_exact", lambda x: F.interpolate(x, size=(25, 19), mode="nearest-exact"), (2, 8, 13, 19), True),
        ("bilinear_f", lambda x: F.interpolate(x, size=(25, 19), mode="bilinear", align_corners=False), (2, 8, 13, 19), True),
        ("bicubic_f", lambda x: F.interpolate(x, size=(25, 19), mode="bicubic", align_corners=False), (2, 8, 13, 19), True),
        ("pad_2d", lambda x: F.pad(x, (3, 2, 4, 1), mode="reflect"), (2, 4, 17, 13), True),
        ("pad_3d", lambda x: F.pad(x, (2, 1, 3, 2, 1, 2), mode="reflect"), (1, 4, 6, 8, 7), True),
    ]
    for name, fn, shape, do_bwd in cases:
        torch._dynamo.reset()
        compiled = compile_fn(fn)
        torch.manual_seed(1234 + sum(shape))
        x = torch.randn(shape, device="cuda", requires_grad=do_bwd)
        y = compiled(x)
        if do_bwd:
            torch.manual_seed(5678 + sum(shape))
            w = torch.randn_like(y)
            (y * w).sum().backward()
            results[name] = (y.detach().cpu(), x.grad.detach().cpu())
        else:
            results[name] = (y.detach().cpu(), None)

    torch._dynamo.reset()
    win = torch.hann_window(256, device="cuda")
    fn_stft = lambda x: torch.stft(
        x, n_fft=256, hop_length=64, win_length=256, window=win,
        return_complex=False, center=True, pad_mode="reflect",
    )
    compiled_stft = compile_fn(fn_stft)
    torch.manual_seed(9001)
    wav = torch.randn(2, 1536, device="cuda")
    results["stft"] = (compiled_stft(wav).detach().cpu(), None)
    return results
"""
    # 1. Run pinned Inductor+Triton reference.
    triton_script = (
        workload
        + f"""
out = run_all(lambda fn: torch.compile(fn, backend="inductor", dynamic=True))
torch.save(out, {str(triton_out)!r})
print(json.dumps({{"done": True}}))
"""
    )
    proc = subprocess.run(
        [str(TRITON_PYTHON), "-c", "import json\n" + triton_script],
        cwd=REPO,
        env={k: v for k, v in os.environ.items() if k != "PYTHON_GIL"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Triton ref failed:\n{proc.stderr[-3000:]}"

    # 2. Run strict CubeCL backend.
    cubecl_script = (
        "import functools\n"
        + workload
        + f"""
strict = functools.partial(ci.compile_backend, tuning="baseline", fallback="strict")
out = run_all(lambda fn: torch.compile(fn, backend=strict, dynamic=True))
torch.save(out, {str(cubecl_out)!r})
print(json.dumps({{"done": True}}))
"""
    )
    run_python(cubecl_script, cache_dir)

    t_res = torch.load(triton_out, weights_only=True)
    c_res = torch.load(cubecl_out, weights_only=True)
    for name in ("nearest_exact", "pad_2d", "pad_3d", "stft"):
        cy, cg = c_res[name]
        ty, tg = t_res[name]
        assert torch.allclose(cy, ty, atol=1e-5, rtol=1e-5), (
            f"{name} fwd max diff {(cy - ty).abs().max().item()}"
        )
        if cg is not None:
            assert torch.allclose(cg, tg, atol=1e-4, rtol=1e-4), (
                f"{name} bwd max diff {(cg - tg).abs().max().item()}"
            )
    for name in ("bilinear_f", "bicubic_f"):
        cy, cg = c_res[name]
        ty, tg = t_res[name]
        assert torch.allclose(cy, ty, atol=1e-5, rtol=1e-5), (
            f"{name} fwd max diff {(cy - ty).abs().max().item()}"
        )
        assert torch.allclose(cg, tg, atol=1e-4, rtol=1e-4), (
            f"{name} bwd max diff {(cg - tg).abs().max().item()}"
        )
