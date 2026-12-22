"""Checkpoint 3 qualification suite: argmax/argmin reduction family (4x9.8).

Covers all six reduction types (`argmax`, `argmin`, `argmax_value`,
`argmin_value`, `argmax_with_value`, `argmin_with_value`) across float,
integer, and bool dtypes on both `COMPOSED_REDUCE` and forced native physical
plans, verifying F02 (validity-aware padding, ragged negative/positive/bound
rows, ties, signed zeros, first-NaN), F03 (dynamic empty-reduction refusal),
F05 (`f32`/`f64` exact NaN payload bits; `f16`/`bf16` NaN canonicalization
documented under `ddu`), single-pass multi-output lowering, mixed barriers,
56 B/unit shared-memory launch, strided columns, 2-tuple logical-index refusal,
and the `<= 1_048_576` unsplit extent boundary.
"""

import pytest
import torch

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor import admission, legality, tuning
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


# ---------------------------------------------------------------------------
# 1. Dynamic Empty-Reduction Refusal (F03) for all 6 arg* combiners
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rtype", "val_ty", "out_ty", "is_with_value"),
    [
        ("argmax", "float32", "int64", False),
        ("argmin", "int32", "int64", False),
        ("argmax_value", "float32", "float32", False),
        ("argmin_value", "int64", "int64", False),
        ("argmax_with_value", "float32", "float32", True),
        ("argmin_with_value", "int32", "int32", True),
    ],
)
def test_empty_reduction_binding_refuses_all_arg_combiners(
    tmp_path, rtype, val_ty, out_ty, is_with_value
):
    """F03: Dynamic reduction_extent == 0 MUST raise LaunchContractError for every arg* type."""
    buffers = [
        {
            "access": "read",
            "dtype": val_ty,
            "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
            "stride": [
                {"op": "scalar", "slot": 1},
                {"op": "constant", "value": 1},
            ],
            "offset": {"op": "constant", "value": 0},
        },
        {
            "access": "write",
            "dtype": out_ty,
            "size": [{"op": "scalar", "slot": 0}],
            "stride": [{"op": "constant", "value": 1}],
            "offset": {"op": "constant", "value": 0},
        },
    ]
    ops = [
        {
            "op": "load",
            "id": "x",
            "args": [],
            "buffer": 0,
            "dtype": val_ty,
            "semantic_dtype": val_ty,
            "index": {
                "op": "add",
                "args": [
                    {
                        "op": "mul",
                        "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}],
                    },
                    {"op": "reduction"},
                ],
            },
        },
        {
            "op": "reduction",
            "id": "r",
            "args": ["x"],
            "dtype": out_ty,
            "semantic_dtype": out_ty,
            "source_dtype": val_ty,
            "accumulator_dtype": val_ty,
            "reduction_type": rtype,
        },
    ]
    if is_with_value:
        buffers.append(
            {
                "access": "write",
                "dtype": "int64",
                "size": [{"op": "scalar", "slot": 0}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0},
            }
        )
        ops += [
            {
                "op": "reduction_component",
                "id": "rv",
                "args": ["r"],
                "index": 0,
                "dtype": val_ty,
                "semantic_dtype": val_ty,
            },
            {
                "op": "reduction_component",
                "id": "ri",
                "args": ["r"],
                "index": 1,
                "dtype": "int64",
                "semantic_dtype": "int64",
            },
            {
                "op": "store",
                "args": ["rv"],
                "buffer": 1,
                "dtype": val_ty,
                "semantic_dtype": val_ty,
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "args": ["ri"],
                "buffer": 2,
                "dtype": "int64",
                "semantic_dtype": "int64",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ]
    else:
        ops.append(
            {
                "op": "store",
                "args": ["r"],
                "buffer": 1,
                "dtype": out_ty,
                "semantic_dtype": out_ty,
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            }
        )
    semantic = {
        "schema": 3,
        "index_dtype": "int64",
        "buffers": buffers,
        "numel": {"op": "scalar", "slot": 0},
        "outer": {"op": "scalar", "slot": 0},
        "reduction_extent": {"op": "scalar", "slot": 1},
        "scalars": [
            {"dtype": "int64", "id": 0, "positive": True},
            {"dtype": "int64", "id": 1, "positive": False},
        ],
        "ops": ops,
    }
    plan = PhysicalCandidate("shared_tree_reduction_baseline").to_dict()
    art = compile_descriptor(
        semantic, plan, 0, cache=ArtifactCache(tmp_path / f"empty_{rtype}")
    ).artifact
    kern = LoadedKernel(art)
    x_empty = torch.empty(
        (4, 0), device="cuda:0", dtype=getattr(torch, val_ty)
    ).as_strided((4, 0), (0, 1))
    y0 = torch.empty((4,), device="cuda:0", dtype=getattr(torch, out_ty))
    args = (
        (x_empty, y0, torch.empty((4,), device="cuda:0", dtype=torch.int64))
        if is_with_value
        else (x_empty, y0)
    )
    with pytest.raises(LaunchContractError, match="empty reduction"):
        kern((4, 0), *args)


# ---------------------------------------------------------------------------
# 2. All 6 arg* types across all 10 dtypes + single-pass max(dim)/min(dim)
# ---------------------------------------------------------------------------


def test_single_pass_max_min_dim_and_all_dtypes_compiled(tmp_path):
    """Verify single-pass argmax_with_value/argmin_with_value lowering, single
    reduction op deduplication, value-only argmax_value/argmin_value, and exact
    parity across all 9 non-bool dtypes plus bool."""
    code = """
from cubecl_torch.inductor import tuning

def bit_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if not a.dtype.is_floating_point:
        return bool(torch.equal(a, b))
    bits = {torch.float32: torch.int32, torch.float64: torch.int64,
            torch.float16: torch.int16, torch.bfloat16: torch.int16}[a.dtype]
    a_c, b_c = a.contiguous(), b.contiguous()
    nan = torch.isnan(a_c)
    if not torch.equal(nan, torch.isnan(b_c)):
        return False
    return bool(((a_c.view(bits) == b_c.view(bits)) | nan).all().item())

out = {}

# 1. Verify x.max(dim=-1) and x.min(dim=-1) emit ONE arg*_with_value reduction op.
for name, fn, expected_rt in [
    ("max_both", lambda x: x.max(dim=-1), "argmax_with_value"),
    ("min_both", lambda x: x.min(dim=-1), "argmin_with_value"),
    ("max_val_only", lambda x: x.max(dim=-1).values, "argmax_value"),
    ("min_val_only", lambda x: x.min(dim=-1).values, "argmin_value"),
    ("max_idx_only", lambda x: x.max(dim=-1).indices, "argmax"),
    ("min_idx_only", lambda x: x.min(dim=-1).indices, "argmin"),
]:
    tuning.CACHE.clear(); torch._dynamo.reset()
    x = torch.randn(16, 257, device="cuda:1", dtype=torch.float32)
    compiled = torch.compile(fn, backend=ci.compile_backend)
    y = compiled(x)
    ref = fn(x)
    red_kernels = [k for k in tuning.CACHE.values() if k.semantic["schema"] == 3]
    red_ops = [
        op["reduction_type"]
        for k in red_kernels
        for op in k.semantic["ops"]
        if op["op"] == "reduction"
    ]
    if isinstance(ref, tuple):
        ok = bit_equal(y[0], ref[0]) and torch.equal(y[1], ref[1])
    else:
        ok = bit_equal(y, ref)
    out[name] = {"ok": ok, "kernels": len(red_kernels), "red_ops": red_ops, "expected": [expected_rt]}

# 2. All 9 non-bool dtypes + bool across argmax, argmin, max(dim=-1), min(dim=-1).
gen = torch.Generator(device="cuda:1").manual_seed(2026)
dtype_specs = [
    ("float32", torch.float32),
    ("float64", torch.float64),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
    ("int8", torch.int8),
    ("int16", torch.int16),
    ("int32", torch.int32),
    ("int64", torch.int64),
    ("uint8", torch.uint8),
    ("bool", torch.bool),
]
dtype_results = {}
for dname, dt in dtype_specs:
    if dt.is_floating_point:
        x = torch.randn((16, 257), device="cuda:1", dtype=dt, generator=gen)
        # Inject ties across rows so lowest-index tie-breaking is exercised.
        x[0, 17] = x[0, 129] = x[0, 256] = 99.0
        x[1, 33] = x[1, 130] = -99.0
    elif dt == torch.bool:
        x = torch.zeros((16, 257), device="cuda:1", dtype=torch.bool)
        x[0, 13] = True
        x[0, 200] = True
        x[1, :] = True
        x[2, :] = False
        x[3, 256] = True
        x[4:, :] = torch.randint(0, 2, (12, 257), device="cuda:1", generator=gen).bool()
    elif dt == torch.int64:
        x = torch.randint(-(1 << 60), 1 << 60, (16, 257), device="cuda:1", dtype=dt, generator=gen)
        x[0, 5] = torch.iinfo(dt).min
        x[0, 256] = torch.iinfo(dt).max
        x[1, :] = torch.iinfo(dt).min
        x[2, :] = torch.iinfo(dt).max
    else:
        info = torch.iinfo(dt)
        x = torch.randint(info.min, info.max + 1, (16, 257), device="cuda:1", dtype=dt, generator=gen)
        x[0, :] = info.min
        x[1, :] = info.max
    torch._dynamo.reset()
    c_max_v, c_max_i = torch.compile(lambda t: t.max(dim=-1), backend=ci.compile_backend)(x)
    c_min_v, c_min_i = torch.compile(lambda t: t.min(dim=-1), backend=ci.compile_backend)(x)
    r_max_v, r_max_i = x.max(dim=-1)
    r_min_v, r_min_i = x.min(dim=-1)
    if dt == torch.bool:
        # PyTorch eager argmax/argmin does not support bool; max(dim)/min(dim) does.
        dtype_results[dname] = {
            "max_v": bit_equal(c_max_v, r_max_v),
            "max_i": bool(torch.equal(c_max_i, r_max_i)),
            "min_v": bit_equal(c_min_v, r_min_v),
            "min_i": bool(torch.equal(c_min_i, r_min_i)),
        }
    else:
        c_amax = torch.compile(lambda t: t.argmax(dim=-1), backend=ci.compile_backend)(x)
        c_amin = torch.compile(lambda t: t.argmin(dim=-1), backend=ci.compile_backend)(x)
        dtype_results[dname] = {
            "argmax": bool(torch.equal(c_amax, x.argmax(dim=-1))),
            "argmin": bool(torch.equal(c_amin, x.argmin(dim=-1))),
            "max_v": bit_equal(c_max_v, r_max_v),
            "max_i": bool(torch.equal(c_max_i, r_max_i)),
            "min_v": bit_equal(c_min_v, r_min_v),
            "min_i": bool(torch.equal(c_min_i, r_min_i)),
        }

out["dtypes"] = dtype_results
print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    for name in (
        "max_both",
        "min_both",
        "max_val_only",
        "min_val_only",
        "max_idx_only",
        "min_idx_only",
    ):
        entry = result[name]
        assert entry["ok"], (name, entry)
        assert entry["kernels"] == 1, (name, entry)
        assert entry["red_ops"] == entry["expected"], (name, entry)
    for dname, res in result["dtypes"].items():
        assert all(res.values()), (dname, res)


# ---------------------------------------------------------------------------
# 3. F02 + F05: Ragged extents, negative/positive/type-bound rows, signed zero, NaN
# ---------------------------------------------------------------------------


def test_ragged_extents_padding_signed_zero_and_nan_semantics(tmp_path):
    """F02 & F05: Ragged extents (1..4096), negative-only argmax, positive-only
    argmin, type-bound identities, ties, [-0.0, +0.0] vs [+0.0, -0.0] exact
    sign bits, and first-NaN index (+ exact NaN payload on f32/f64; f16/bf16
    NaN canonicalization recorded under ddu)."""
    code = """
import struct

out = {"ragged_failures": [], "float_edge_failures": [], "half_nan_ok": True}

# 1. Ragged extent sweep across unrolled (<8), PlaneHeld, CubeHeld, CubeStreaming.
extents = [1, 5, 17, 31, 33, 37, 65, 255, 257, 1024, 4096]
for ext in extents:
    # Negative-only float32 argmax & positive-only float32 argmin + -inf/+inf bounds
    x = torch.full((6, ext), -100.0, device="cuda:1", dtype=torch.float32)
    x[0, ext - 1] = -0.5  # negative winner at last ragged lane
    x[1, :] = float("-inf")  # all -inf: index 0 must win, never padding!
    x[2, :] = 100.0
    x[2, ext - 1] = 0.5  # positive min winner at last ragged lane
    x[3, :] = float("inf")  # all +inf: index 0 must win, never padding!
    x[4, :] = -1.0
    if ext > 2:
        x[4, 1] = -0.25
        x[4, ext - 1] = -0.25  # tie: index 1 must win
    x[5, :] = 1.0
    if ext > 3:
        x[5, 2] = float("nan")
        x[5, ext - 1] = float("nan")  # multiple NaNs: index 2 must win

    torch._dynamo.reset()
    mv, mi = torch.compile(lambda t: t.max(dim=-1), backend=ci.compile_backend)(x)
    nv, ni = torch.compile(lambda t: t.min(dim=-1), backend=ci.compile_backend)(x)
    rmv, rmi = x.max(dim=-1)
    rnv, rni = x.min(dim=-1)
    if not (torch.equal(mi, rmi) and torch.equal(ni, rni)):
        out["ragged_failures"].append({"ext": ext, "kind": "f32_idx", "mi": mi.tolist(), "rmi": rmi.tolist(), "ni": ni.tolist(), "rni": rni.tolist()})
    if not (torch.equal(torch.isnan(mv), torch.isnan(rmv)) and ((mv.view(torch.int32) == rmv.view(torch.int32)) | torch.isnan(rmv)).all().item()):
        out["ragged_failures"].append({"ext": ext, "kind": "f32_max_val"})
    if not (torch.equal(torch.isnan(nv), torch.isnan(rnv)) and ((nv.view(torch.int32) == rnv.view(torch.int32)) | torch.isnan(rnv)).all().item()):
        out["ragged_failures"].append({"ext": ext, "kind": "f32_min_val"})

    # Narrow signed int8 type-bound rows (all -128 for argmax, all +127 for argmin)
    xi = torch.full((4, ext), -128, device="cuda:1", dtype=torch.int8)
    xi[1, ext - 1] = -127
    xi[2, :] = 127
    xi[3, :] = 127
    xi[3, ext - 1] = 126
    torch._dynamo.reset()
    imv, imi = torch.compile(lambda t: t.max(dim=-1), backend=ci.compile_backend)(xi)
    inv, ini = torch.compile(lambda t: t.min(dim=-1), backend=ci.compile_backend)(xi)
    rimv, rimi = xi.max(dim=-1)
    rinv, rini = xi.min(dim=-1)
    if not (torch.equal(imv, rimv) and torch.equal(imi, rimi) and torch.equal(inv, rinv) and torch.equal(ini, rini)):
        out["ragged_failures"].append({"ext": ext, "kind": "i8"})

# 2. Signed-zero [-0.0, +0.0] vs [+0.0, -0.0] & NaN payload tests across float dtypes.
bits_map = {
    torch.float32: torch.int32,
    torch.float64: torch.int64,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
}
for dname, dt in [("float32", torch.float32), ("float64", torch.float64), ("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
    cols = 131
    x = torch.zeros((6, cols), device="cuda:1", dtype=dt)
    # Row 0: [-0.0, +0.0, -1.0, ...] -> max wins index 0 with exact -0.0!
    x[0, :] = -1.0
    x[0, 0] = -0.0
    x[0, 1] = 0.0
    # Row 1: [+0.0, -0.0, -1.0, ...] -> max wins index 0 with exact +0.0!
    x[1, :] = -1.0
    x[1, 0] = 0.0
    x[1, 1] = -0.0
    # Row 2: [-0.0, +0.0, +1.0, ...] -> min wins index 0 with exact -0.0!
    x[2, :] = 1.0
    x[2, 0] = -0.0
    x[2, 1] = 0.0
    # Row 3: [+0.0, -0.0, +1.0, ...] -> min wins index 0 with exact +0.0!
    x[3, :] = 1.0
    x[3, 0] = 0.0
    x[3, 1] = -0.0
    # Row 4: all -0.0 except +0.0 at lane 65 (across warp boundary) -> max & min win 0 with -0.0
    x[4, :] = -0.0
    x[4, 65] = 0.0
    # Row 5: multiple NaNs at indices 17, 32, 99 -> index 17 MUST win for both max and min!
    x[5, :] = 3.0
    if dt == torch.float32:
        nan1 = torch.tensor([0x7FC01234], dtype=torch.int32).view(torch.float32).item()
        nan2 = torch.tensor([0x7FC05678], dtype=torch.int32).view(torch.float32).item()
        x[5, 17] = nan1
        x[5, 32] = nan2
        x[5, 99] = float("nan")
    elif dt == torch.float64:
        nan1 = torch.tensor([0x7FF8000000001234], dtype=torch.int64).view(torch.float64).item()
        nan2 = torch.tensor([0x7FF8000000005678], dtype=torch.int64).view(torch.float64).item()
        x[5, 17] = nan1
        x[5, 32] = nan2
        x[5, 99] = float("nan")
    else:
        x[5, 17] = float("nan")
        x[5, 32] = float("nan")
        x[5, 99] = float("nan")

    torch._dynamo.reset()
    mv, mi = torch.compile(lambda t: t.max(dim=-1), backend=ci.compile_backend)(x)
    nv, ni = torch.compile(lambda t: t.min(dim=-1), backend=ci.compile_backend)(x)
    rmv, rmi = x.max(dim=-1)
    rnv, rni = x.min(dim=-1)
    bdt = bits_map[dt]
    if not (torch.equal(mi, rmi) and torch.equal(ni, rni)):
        out["float_edge_failures"].append({"dtype": dname, "kind": "idx", "mi": mi.tolist(), "rmi": rmi.tolist(), "ni": ni.tolist(), "rni": rni.tolist()})
    # Exact signed-zero & finite bit equality on rows 0..4
    if not (torch.equal(mv[:5].view(bdt), rmv[:5].view(bdt)) and torch.equal(nv[:5].view(bdt), rnv[:5].view(bdt))):
        out["float_edge_failures"].append({"dtype": dname, "kind": "signed_zero_bits", "mv": mv[:5].view(bdt).tolist(), "rmv": rmv[:5].view(bdt).tolist(), "nv": nv[:5].view(bdt).tolist(), "rnv": rnv[:5].view(bdt).tolist()})
    # Row 5: index MUST be 17 and value MUST be NaN
    if int(mi[5]) != 17 or int(ni[5]) != 17 or not (torch.isnan(mv[5]) and torch.isnan(nv[5])):
        out["float_edge_failures"].append({"dtype": dname, "kind": "nan_row5", "mi5": int(mi[5]), "ni5": int(ni[5])})
    # F05: Exact winning NaN payload bits on float32 and float64 (f16/bf16 NaN canonicalization is tracked under ddu).
    if dt in (torch.float32, torch.float64):
        expected_bits = x[5, 17].view(bdt).item()
        if mv[5].view(bdt).item() != expected_bits or nv[5].view(bdt).item() != expected_bits:
            out["float_edge_failures"].append({"dtype": dname, "kind": "nan_payload_bits", "got_max": hex(mv[5].view(bdt).item()), "got_min": hex(nv[5].view(bdt).item()), "want": hex(expected_bits)})

print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    assert result["ragged_failures"] == [], result["ragged_failures"]
    assert result["float_edge_failures"] == [], result["float_edge_failures"]


# ---------------------------------------------------------------------------
# 4. Mixed barriers, fused per-output exactness, strided columns, 56 B/unit launch
# ---------------------------------------------------------------------------


def test_mixed_barriers_strided_columns_and_per_output_exactness(tmp_path):
    """Verify sum(f32) + argmax(f32) fused on COMPOSED_REDUCE, strided dim=0
    argmax/argmin/max/min, dynamic shapes, and per-output exactness in tuning."""
    code = """
from cubecl_torch.inductor import tuning
out = {}

# 1. Mixed barrier: sum(f32) + argmax(f32) + max(f32) in one fused kernel.
x = torch.randn(32, 513, device="cuda:1", dtype=torch.float32)
def fused_sum_and_arg(t):
    s = t.sum(dim=-1)
    mv, mi = t.max(dim=-1)
    return s, mv, mi

tuning.CACHE.clear(); torch._dynamo.reset()
cs, cmv, cmi = torch.compile(fused_sum_and_arg, backend=ci.compile_backend)(x)
rs, rmv, rmi = fused_sum_and_arg(x)
red_kernels = [k for k in tuning.CACHE.values() if k.semantic["schema"] == 3]
out["mixed_barrier"] = {
    "kernels": len(red_kernels),
    "sum_close": bool(torch.allclose(cs, rs, rtol=1e-4, atol=1e-4)),
    "max_v_eq": bool(torch.equal(cmv, rmv)),
    "max_i_eq": bool(torch.equal(cmi, rmi)),
}

# 2. Strided column reductions (dim=0) across float32, bfloat16, int64.
strided = {}
for dname, dt in [("float32", torch.float32), ("bfloat16", torch.bfloat16), ("int64", torch.int64)]:
    if dt.is_floating_point:
        t = torch.randn(257, 64, device="cuda:1", dtype=dt)
    else:
        t = torch.randint(-10000, 10000, (257, 64), device="cuda:1", dtype=dt)
    torch._dynamo.reset()
    c_ai = torch.compile(lambda a: a.argmax(dim=0), backend=ci.compile_backend)(t)
    c_mv, c_mi = torch.compile(lambda a: a.max(dim=0), backend=ci.compile_backend)(t)
    c_nv, c_ni = torch.compile(lambda a: a.min(dim=0), backend=ci.compile_backend)(t)
    r_mv, r_mi = t.max(dim=0)
    r_nv, r_ni = t.min(dim=0)
    strided[dname] = (
        bool(torch.equal(c_ai, t.argmax(dim=0)))
        and bool(torch.equal(c_mv, r_mv))
        and bool(torch.equal(c_mi, r_mi))
        and bool(torch.equal(c_nv, r_nv))
        and bool(torch.equal(c_ni, r_ni))
    )
out["strided_dim0"] = strided

# 3. Dynamic shapes (compiled once, run on multiple ragged shapes).
torch._dynamo.reset()
dyn_fn = torch.compile(lambda t: t.max(dim=-1), backend=ci.compile_backend, dynamic=True)
dyn_ok = True
for shape in ((8, 33), (17, 257), (4, 1025)):
    t = torch.randn(shape, device="cuda:1", dtype=torch.float32)
    t[0] = -10.0 - torch.arange(shape[1], device="cuda:1", dtype=torch.float32) * 0.01
    cv, ci_ = dyn_fn(t)
    rv, ri = t.max(dim=-1)
    if not (torch.equal(cv, rv) and torch.equal(ci_, ri)):
        dyn_ok = False
out["dynamic_ok"] = dyn_ok

print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    assert result["mixed_barrier"]["kernels"] == 1, result["mixed_barrier"]
    assert result["mixed_barrier"]["sum_close"], result["mixed_barrier"]
    assert result["mixed_barrier"]["max_v_eq"], result["mixed_barrier"]
    assert result["mixed_barrier"]["max_i_eq"], result["mixed_barrier"]
    assert all(result["strided_dim0"].values()), result["strided_dim0"]
    assert result["dynamic_ok"]


def test_forced_native_plans_and_worst_case_56b_shared_memory_launch(tmp_path):
    """Verify forced native plans (tree, plane_shared scalar/vector, independent_planes)
    on GPU across both argmax_with_value and argmin_with_value for float32 and float64
    with the full exceptional-value corpus (including exact winning NaN bit encodings),
    AND launch the worst-case 4-reduction 56 B/unit shared-memory descriptor
    (welford f64 24B + argmax i64 16B + welford f32 12B + sum i32 4B = 56 B/unit)."""
    rows, cols = 8, 256
    for dt_name, dtype, bits_dt, nan_a, nan_b, vec_w in [
        ("float32", torch.float32, torch.int32, 0x7FC12345, -0x003ABCDE, 4),
        (
            "float64",
            torch.float64,
            torch.int64,
            0x7FF8123456789ABC,
            -0x00070123456789AB,
            2,
        ),
    ]:
        g = torch.Generator(device="cpu").manual_seed(42)
        x = torch.randn(rows, cols, generator=g, dtype=dtype).to("cuda:0")
        # Row 0: negative-only (argmax padding must never win).
        x[0] = -100.0 + (torch.arange(cols, device="cuda:0", dtype=dtype) % 13) * 0.5
        # Row 1: positive-only (argmin padding must never win).
        x[1] = 100.0 - (torch.arange(cols, device="cuda:0", dtype=dtype) % 13) * 0.5
        # Row 2: [-0.0, +0.0, ...] -> winner must be (-0.0, 0) for both argmax & argmin.
        x[2, 0::2] = -0.0
        x[2, 1::2] = 0.0
        # Row 3: [+0.0, -0.0, ...] -> winner must be (+0.0, 0) for both argmax & argmin.
        x[3, 0::2] = 0.0
        x[3, 1::2] = -0.0
        # Row 4: two distinct custom NaN bit encodings -> first NaN (col 19) MUST win
        # with exact sign and payload preserved!
        x[4] = torch.arange(cols, device="cuda:0", dtype=dtype)
        xb = x.view(bits_dt)
        xb[4, 19] = nan_a
        xb[4, 100] = nan_b
        # Row 5: all -inf; Row 6: all +inf; Row 7: interior ties (lowest index wins).
        x[5] = float("-inf")
        x[6] = float("inf")
        x[7] = ((torch.arange(cols, device="cuda:0") * 5) % 9).to(dtype) - 4.0

        for rtype in ("argmax_with_value", "argmin_with_value"):
            ref_v, ref_i = (
                x.max(dim=-1) if rtype == "argmax_with_value" else x.min(dim=-1)
            )
            # Confirm row 4 expected reference preserves exact first-NaN bits.
            assert ref_i[4].item() == 19
            assert ref_v.view(bits_dt)[4].item() == nan_a

            semantic = {
                "schema": 3,
                "index_dtype": "int64",
                "buffers": [
                    {
                        "access": "read",
                        "dtype": dt_name,
                        "size": [
                            {"op": "constant", "value": rows},
                            {"op": "constant", "value": cols},
                        ],
                        "stride": [
                            {"op": "constant", "value": cols},
                            {"op": "constant", "value": 1},
                        ],
                        "offset": {"op": "constant", "value": 0},
                    },
                    {
                        "access": "write",
                        "dtype": dt_name,
                        "size": [{"op": "constant", "value": rows}],
                        "stride": [{"op": "constant", "value": 1}],
                        "offset": {"op": "constant", "value": 0},
                    },
                    {
                        "access": "write",
                        "dtype": "int64",
                        "size": [{"op": "constant", "value": rows}],
                        "stride": [{"op": "constant", "value": 1}],
                        "offset": {"op": "constant", "value": 0},
                    },
                ],
                "numel": {"op": "constant", "value": rows},
                "outer": {"op": "constant", "value": rows},
                "reduction_extent": {"op": "constant", "value": cols},
                "scalars": [],
                "ops": [
                    {
                        "op": "load",
                        "id": "x",
                        "args": [],
                        "buffer": 0,
                        "dtype": dt_name,
                        "semantic_dtype": dt_name,
                        "index": {
                            "op": "add",
                            "args": [
                                {
                                    "op": "mul",
                                    "args": [
                                        {"op": "linear"},
                                        {"op": "constant", "value": cols},
                                    ],
                                },
                                {"op": "reduction"},
                            ],
                        },
                    },
                    {
                        "op": "reduction",
                        "id": "r",
                        "args": ["x"],
                        "dtype": dt_name,
                        "semantic_dtype": dt_name,
                        "source_dtype": dt_name,
                        "accumulator_dtype": dt_name,
                        "reduction_type": rtype,
                    },
                    {
                        "op": "reduction_component",
                        "id": "rv",
                        "args": ["r"],
                        "index": 0,
                        "dtype": dt_name,
                        "semantic_dtype": dt_name,
                    },
                    {
                        "op": "reduction_component",
                        "id": "ri",
                        "args": ["r"],
                        "index": 1,
                        "dtype": "int64",
                        "semantic_dtype": "int64",
                    },
                    {
                        "op": "store",
                        "args": ["rv"],
                        "buffer": 1,
                        "dtype": dt_name,
                        "semantic_dtype": dt_name,
                        "index": {"op": "linear"},
                        "iteration_scope": "outer",
                    },
                    {
                        "op": "store",
                        "args": ["ri"],
                        "buffer": 2,
                        "dtype": "int64",
                        "semantic_dtype": "int64",
                        "index": {"op": "linear"},
                        "iteration_scope": "outer",
                    },
                ],
            }
            for name, cand in [
                ("tree", PhysicalCandidate("shared_tree_reduction_baseline")),
                (
                    "plane_s1",
                    PhysicalCandidate(
                        "plane_shared", workgroup=(128, 1, 1), plane_width=32
                    ),
                ),
                (
                    f"plane_v{vec_w}",
                    PhysicalCandidate(
                        "plane_shared",
                        workgroup=(128, 1, 1),
                        plane_width=32,
                        vector_width=vec_w,
                    ),
                ),
                (
                    "indep",
                    PhysicalCandidate(
                        "independent_planes",
                        workgroup=(32, 4, 1),
                        plane_width=32,
                        outputs_per_workgroup=4,
                    ),
                ),
            ]:
                art = compile_descriptor(
                    semantic,
                    cand.to_dict(),
                    0,
                    cache=ArtifactCache(tmp_path / f"native_{dt_name}_{rtype}_{name}"),
                ).artifact
                kern = LoadedKernel(art)
                yv = torch.empty((rows,), device="cuda:0", dtype=dtype)
                yi = torch.empty((rows,), device="cuda:0", dtype=torch.int64)
                kern((), x, yv, yi)
                assert torch.equal(yi, ref_i), (dt_name, rtype, name, yi, ref_i)
                # Exact encoded-bit equality including custom NaN sign + payload!
                assert torch.equal(yv.view(bits_dt), ref_v.view(bits_dt)), (
                    dt_name,
                    rtype,
                    name,
                    yv.view(bits_dt),
                    ref_v.view(bits_dt),
                )

    # Worst-case 4-reduction 56 B/unit shared-memory descriptor:
    # - shared_tree_reduction_baseline (256 units) allocates 256 * 56 = 14,336 B (14 KiB),
    #   exceeding the old 36 B/unit (9,216 B) launcher.c guard.
    # - plane_shared (512 units, 16 planes) allocates per-plane scratch (16 * 56 = 896 B).
    w_rows, w_cols = 4, 512
    x_f64 = torch.randn(w_rows, w_cols, device="cuda:0", dtype=torch.float64)
    x_i64 = torch.randint(
        -10000, 10000, (w_rows, w_cols), device="cuda:0", dtype=torch.int64
    )
    x_f32 = torch.randn(w_rows, w_cols, device="cuda:0", dtype=torch.float32)
    x_i32 = torch.randint(
        -100, 100, (w_rows, w_cols), device="cuda:0", dtype=torch.int32
    )

    idx_expr = {
        "op": "add",
        "args": [
            {
                "op": "mul",
                "args": [{"op": "linear"}, {"op": "constant", "value": w_cols}],
            },
            {"op": "reduction"},
        ],
    }
    worst_desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": w_rows},
        "outer": {"op": "constant", "value": w_rows},
        "reduction_extent": {"op": "constant", "value": w_cols},
        "scalars": [],
        "buffers": [
            {
                "access": "read",
                "dtype": "float64",
                "size": [
                    {"op": "constant", "value": w_rows},
                    {"op": "constant", "value": w_cols},
                ],
                "stride": [
                    {"op": "constant", "value": w_cols},
                    {"op": "constant", "value": 1},
                ],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "read",
                "dtype": "int64",
                "size": [
                    {"op": "constant", "value": w_rows},
                    {"op": "constant", "value": w_cols},
                ],
                "stride": [
                    {"op": "constant", "value": w_cols},
                    {"op": "constant", "value": 1},
                ],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "read",
                "dtype": "float32",
                "size": [
                    {"op": "constant", "value": w_rows},
                    {"op": "constant", "value": w_cols},
                ],
                "stride": [
                    {"op": "constant", "value": w_cols},
                    {"op": "constant", "value": 1},
                ],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "read",
                "dtype": "int32",
                "size": [
                    {"op": "constant", "value": w_rows},
                    {"op": "constant", "value": w_cols},
                ],
                "stride": [
                    {"op": "constant", "value": w_cols},
                    {"op": "constant", "value": 1},
                ],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "write",
                "dtype": "float64",
                "size": [{"op": "constant", "value": w_rows}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "write",
                "dtype": "int64",
                "size": [{"op": "constant", "value": w_rows}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "write",
                "dtype": "float32",
                "size": [{"op": "constant", "value": w_rows}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "write",
                "dtype": "int32",
                "size": [{"op": "constant", "value": w_rows}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0},
            },
        ],
        "ops": [
            {
                "op": "load",
                "id": "a",
                "args": [],
                "buffer": 0,
                "dtype": "float64",
                "semantic_dtype": "float64",
                "index": idx_expr,
            },
            {
                "op": "load",
                "id": "b",
                "args": [],
                "buffer": 1,
                "dtype": "int64",
                "semantic_dtype": "int64",
                "index": idx_expr,
            },
            {
                "op": "load",
                "id": "c",
                "args": [],
                "buffer": 2,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": idx_expr,
            },
            {
                "op": "load",
                "id": "d",
                "args": [],
                "buffer": 3,
                "dtype": "int32",
                "semantic_dtype": "int32",
                "index": idx_expr,
            },
            {
                "op": "reduction",
                "id": "r0",
                "args": ["a"],
                "dtype": "float64",
                "semantic_dtype": "float64",
                "source_dtype": "float64",
                "accumulator_dtype": "float64",
                "reduction_type": "welford_reduce",
            },
            {
                "op": "reduction_component",
                "id": "r0m",
                "args": ["r0"],
                "index": 0,
                "dtype": "float64",
                "semantic_dtype": "float64",
            },
            {
                "op": "reduction",
                "id": "r1",
                "args": ["b"],
                "dtype": "int64",
                "semantic_dtype": "int64",
                "source_dtype": "int64",
                "accumulator_dtype": "int64",
                "reduction_type": "argmax",
            },
            {
                "op": "reduction",
                "id": "r2",
                "args": ["c"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
                "reduction_type": "welford_reduce",
            },
            {
                "op": "reduction_component",
                "id": "r2m",
                "args": ["r2"],
                "index": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "reduction",
                "id": "r3",
                "args": ["d"],
                "dtype": "int32",
                "semantic_dtype": "int32",
                "source_dtype": "int32",
                "accumulator_dtype": "int32",
                "reduction_type": "sum",
            },
            {
                "op": "store",
                "args": ["r0m"],
                "buffer": 4,
                "dtype": "float64",
                "semantic_dtype": "float64",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "args": ["r1"],
                "buffer": 5,
                "dtype": "int64",
                "semantic_dtype": "int64",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "args": ["r2m"],
                "buffer": 6,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "args": ["r3"],
                "buffer": 7,
                "dtype": "int32",
                "semantic_dtype": "int32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }
    for label, plan_cand in [
        ("tree_256", PhysicalCandidate("shared_tree_reduction_baseline")),
        (
            "plane_512",
            PhysicalCandidate("plane_shared", workgroup=(512, 1, 1), plane_width=32),
        ),
    ]:
        art_w = compile_descriptor(
            worst_desc,
            plan_cand.to_dict(),
            0,
            cache=ArtifactCache(tmp_path / f"worst_56b_{label}"),
        ).artifact
        kern_w = LoadedKernel(art_w)
        o0 = torch.empty((w_rows,), device="cuda:0", dtype=torch.float64)
        o1 = torch.empty((w_rows,), device="cuda:0", dtype=torch.int64)
        o2 = torch.empty((w_rows,), device="cuda:0", dtype=torch.float32)
        o3 = torch.empty((w_rows,), device="cuda:0", dtype=torch.int32)
        kern_w((), x_f64, x_i64, x_f32, x_i32, o0, o1, o2, o3)
        torch.testing.assert_close(o0, x_f64.mean(dim=-1), rtol=1e-11, atol=1e-11)
        assert torch.equal(o1, x_i64.argmax(dim=-1)), label
        torch.testing.assert_close(o2, x_f32.mean(dim=-1), rtol=1e-5, atol=1e-5)
        assert torch.equal(o3, x_i32.sum(dim=-1, dtype=torch.int32)), label


# ---------------------------------------------------------------------------
# 5. Boundaries: 2-tuple logical-index refusal & <= 1_048_576 extent boundary
# ---------------------------------------------------------------------------


def test_arg_boundaries_tuple_refusal_and_extent_limit(tmp_path):
    """Verify 2-tuple logical-index arg* is refused cleanly (4z8.7) and the
    unsplit <= 1_048_576 reduction extent boundary is enforced."""
    # Direct admission check: 2-tuple value_dtypes rejected for all 6 arg* types.
    for rt in admission.ARG_REDUCTIONS:
        assert not admission.reduction_supported(
            torch.int64 if rt in admission.ARG_INDEX_REDUCTIONS else torch.float32,
            torch.float32,
            rt,
            [torch.float32, torch.int64],
        )

    code = """
from cubecl_torch.inductor import UnsupportedCubeCL
out = {}

# 1. Exact 1_048_576 extent succeeds.
x_max = torch.randn(1, 1_048_576, device="cuda:1", dtype=torch.float32)
x_max[0, 1_048_575] = 1e6
torch._dynamo.reset()
y_max = torch.compile(lambda t: t.argmax(dim=-1), backend=ci.compile_backend)(x_max)
out["at_limit_ok"] = bool(torch.equal(y_max, x_max.argmax(dim=-1)))

# 2. 1_048_577 extent is cleanly refused (split arg* out of scope).
x_over = torch.empty((1, 1_048_577), device="cuda:1", dtype=torch.float32)
torch._dynamo.reset()
try:
    torch.compile(lambda t: t.argmax(dim=-1), backend=ci.compile_backend)(x_over)
    out["over_limit"] = "accepted"
except Exception as err:
    cur = err
    while cur is not None and not isinstance(cur, UnsupportedCubeCL):
        cur = getattr(cur, "inner_exception", None) or cur.__cause__
    out["over_limit"] = str(cur)

print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    assert result["at_limit_ok"], result
    assert "1048576" in result["over_limit"], result


def test_per_output_exactness_in_tuning_for_fused_sum_and_argmax():
    """Verify tuning.output_semantic isolates an int64 argmax output as exact
    even when fused with a non-exact float32 sum output in the same kernel."""
    semantic = {
        "schema": 3,
        "buffers": [
            {"access": "read", "dtype": "float32"},
            {"access": "write", "dtype": "float32"},
            {"access": "write", "dtype": "int64"},
        ],
        "ops": [
            {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": "float32"},
            {
                "op": "reduction",
                "id": "s",
                "args": ["x"],
                "reduction_type": "sum",
                "dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "op": "reduction",
                "id": "a",
                "args": ["x"],
                "reduction_type": "argmax",
                "dtype": "int64",
                "accumulator_dtype": "float32",
            },
            {"op": "store", "args": ["s"], "buffer": 1, "dtype": "float32"},
            {"op": "store", "args": ["a"], "buffer": 2, "dtype": "int64"},
        ],
    }
    assert not legality.exact_reduction(semantic)
    sum_proj = tuning.output_semantic(semantic, 1)
    arg_proj = tuning.output_semantic(semantic, 2)
    assert not legality.exact_reduction(sum_proj)
    assert legality.exact_reduction(arg_proj)


def test_tuning_compare_enforces_exact_nan_bits_for_fp32_fp64_arg_values():
    """Review 3/5 F02: Directly stored FP32/FP64 indexed winning values must
    match exact NaN bit encodings across candidates, while FP16/BF16 retain the
    known ddu half-NaN limitation and plain max/min keep NaN-payload masking."""
    for dt_name, dtype, bits_dt, nan_a, nan_b, nan_neg in [
        ("float32", torch.float32, torch.int32, 0x7FC12345, 0x7FC00001, -0x003EDBBB),
        (
            "float64",
            torch.float64,
            torch.int64,
            0x7FF8123456789ABC,
            0x7FF8000000000001,
            -0x0007EDCBA9876544,
        ),
    ]:
        arg_val_sem = {
            "schema": 3,
            "ops": [
                {
                    "op": "reduction",
                    "id": "r",
                    "args": ["x"],
                    "reduction_type": "argmax_with_value",
                    "source_dtype": dt_name,
                    "accumulator_dtype": dt_name,
                    "dtype": dt_name,
                },
                {
                    "op": "reduction_component",
                    "id": "rv",
                    "args": ["r"],
                    "index": 0,
                    "dtype": dt_name,
                },
                {"op": "store", "args": ["rv"], "buffer": 1, "dtype": dt_name},
            ],
        }
        assert legality.direct_arg_value_output(arg_val_sem)
        a = torch.tensor([nan_a, 0], dtype=bits_dt, device="cuda").view(dtype)
        same = a.clone()
        diff_payload = torch.tensor([nan_b, 0], dtype=bits_dt, device="cuda").view(
            dtype
        )
        diff_sign = torch.tensor([nan_neg, 0], dtype=bits_dt, device="cuda").view(dtype)
        tuning.compare(same, a, arg_val_sem)
        with pytest.raises(AssertionError):
            tuning.compare(diff_payload, a, arg_val_sem)
        with pytest.raises(AssertionError):
            tuning.compare(diff_sign, a, arg_val_sem)

        # Plain max retains NaN-payload masking.
        plain_max_sem = {
            "schema": 3,
            "ops": [
                {
                    "op": "reduction",
                    "id": "r",
                    "args": ["x"],
                    "reduction_type": "max",
                    "source_dtype": dt_name,
                    "accumulator_dtype": dt_name,
                    "dtype": dt_name,
                },
                {"op": "store", "args": ["r"], "buffer": 1, "dtype": dt_name},
            ],
        }
        assert legality.direct_exact_reduction_output(plain_max_sem)
        assert not legality.direct_arg_value_output(plain_max_sem)
        tuning.compare(diff_payload, a, plain_max_sem)

    # FP16/BF16 indexed winning values retain the known ddu half-NaN limitation
    # (different NaN payloads pass, while finite/signed-zero bits stay exact).
    for dt_name, dtype, bits_dt, nan_a, nan_b in [
        ("float16", torch.float16, torch.int16, 0x7E12, 0x7E01),
        ("bfloat16", torch.bfloat16, torch.int16, 0x7FC5, 0x7FC1),
    ]:
        half_sem = {
            "schema": 3,
            "ops": [
                {
                    "op": "reduction",
                    "id": "r",
                    "args": ["x"],
                    "reduction_type": "argmin_with_value",
                    "source_dtype": dt_name,
                    "accumulator_dtype": "float32",
                    "dtype": "float32",
                },
                {
                    "op": "reduction_component",
                    "id": "rv",
                    "args": ["r"],
                    "index": 0,
                    "dtype": "float32",
                },
                {"op": "cast", "id": "c", "args": ["rv"], "dtype": dt_name},
                {"op": "store", "args": ["c"], "buffer": 1, "dtype": dt_name},
            ],
        }
        assert legality.direct_exact_reduction_output(half_sem)
        assert not legality.direct_arg_value_output(half_sem)
        a = torch.tensor([nan_a, 0], dtype=bits_dt, device="cuda").view(dtype)
        b = torch.tensor([nan_b, 0], dtype=bits_dt, device="cuda").view(dtype)
        tuning.compare(b, a, half_sem)
        neg_zero = torch.tensor([nan_a, -0x8000], dtype=bits_dt, device="cuda").view(
            dtype
        )
        with pytest.raises(AssertionError):
            tuning.compare(neg_zero, a, half_sem)
