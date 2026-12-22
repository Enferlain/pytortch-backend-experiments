"""Checkpoint 2 qualification suite: integer/bool sum/max/min (4x9.18) and
any/prod/xor_sum (4x9.9), including the independent floating-point prod
numerical qualification domain (F04) and empty-reduction runtime boundary (F03).
"""

import pytest
import torch

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor import diagnostics, legality, reduction_policy, tuning
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


# ---------------------------------------------------------------------------
# 1. Policy & Binding Contracts (F03, F04)
# ---------------------------------------------------------------------------


def test_prod_excluded_from_fp32_sum_qualified_for_runtime_and_uses_dedicated_guard():
    """F04 + Review 2/5 F01: Floating-point prod must NEVER inherit FP32 sum's
    coarse 2.0 + 0.01*mag guard OR ordinary additive atol (2e-5 in FP32, larger
    in FP16/BF16); small normal nonzero products vs +0.0 must fail while
    permitted subnormal/underflow rounding passes."""
    prod_sem = {
        "schema": 3,
        "ops": [
            {
                "op": "reduction",
                "id": "r",
                "args": ["x"],
                "reduction_type": "prod",
                "accumulator_dtype": "float32",
                "dtype": "float32",
                "source_dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "args": ["r"],
                "buffer": 1,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }
    for strat in (
        "shared_tree_compensated",
        "cubek_reduce",
        "cubek_fused_reduce",
        "cubek_composed_reduce",
    ):
        plan = PhysicalCandidate(strat)
        assert not reduction_policy.qualified_for_runtime(prod_sem, plan)
    assert legality.prod_reduction(prod_sem)
    assert legality.direct_fp_prod_output(prod_sem)
    assert not legality.exact_reduction(prod_sem)

    a = torch.tensor([1.0, 1e-4, -0.0, float("inf"), float("nan")], device="cuda")
    b = torch.tensor([1.0, 1e-4, -0.0, float("inf"), float("nan")], device="cuda")
    with diagnostics.detailed_trace():
        tuning.compare(a, b, prod_sem)
        events = [e for e in tuning.EVENTS if e.get("event") == "reduction_comparison"]
    assert events
    assert events[-1]["corruption_guard"] == tuning.FP_PROD_GUARD_VERSION

    # Sign mismatch on -0.0 vs +0.0 fails prod guard.
    bad_sign = a.clone()
    bad_sign[2] = 0.0
    with pytest.raises(AssertionError, match="signbit"):
        tuning.compare(bad_sign, b, prod_sem)

    # Corrupting 1e-4 to 1.0 (diff ~1.0, under sum's 2.0) MUST fail prod guard.
    bad_val = a.clone()
    bad_val[1] = 1.0
    with pytest.raises(AssertionError, match="prod candidate exceeded"):
        tuning.compare(bad_val, b, prod_sem)

    rec = tuning.exclusion(bad_val, b, prod_sem, AssertionError("prod failed"))
    assert rec["guard_version"] == tuning.FP_PROD_GUARD_VERSION

    # Review 2/5 F01: Small normal nonzero products vs incorrect +0.0 MUST fail
    # across every floating dtype (100% relative error cannot hide under sum atol).
    for dt, small_normal in (
        (torch.float32, 1e-8),
        (torch.float32, 1e-35),
        (torch.float64, 1e-100),
        (torch.float16, 1e-4),
        (torch.bfloat16, 1e-8),
    ):
        exp = torch.tensor([small_normal], device="cuda", dtype=dt)
        wrong_zero = torch.tensor([0.0], device="cuda", dtype=dt)
        with pytest.raises(AssertionError, match="prod candidate exceeded") as exc:
            tuning.compare(wrong_zero, exp, prod_sem)
        ex = tuning.exclusion(wrong_zero, exp, prod_sem, exc.value)
        assert ex["guard_version"] == tuning.FP_PROD_GUARD_VERSION
        assert ex["offending_abs_difference"] > ex["guard"]

    # Permitted underflow/subnormal rounding with matching sign still passes.
    f32_sub = torch.tensor([1e-44, -0.0, 0.0], device="cuda", dtype=torch.float32)
    f32_zero = torch.tensor([0.0, -0.0, 0.0], device="cuda", dtype=torch.float32)
    tuning.compare(f32_zero, f32_sub, prod_sem)
    f16_sub_step = torch.finfo(torch.float16).tiny * torch.finfo(torch.float16).eps
    tuning.compare(
        torch.tensor([f16_sub_step], device="cuda", dtype=torch.float16),
        torch.tensor([2.0 * f16_sub_step], device="cuda", dtype=torch.float16),
        prod_sem,
    )


def test_tuning_output_semantics_distinguishes_direct_consumers_and_mixed_domains():
    """Review 2/5 F02: Distinguish direct reduction results from computed
    consumers (prod(x) - 1, exp(amax(x))) and mixed domains (welford + prod)."""
    # 1. Computed consumer of FP prod: prod(x) - 1.0 must NOT enforce signbit
    #    near zero where legitimate rounding flips sign (+1e-7 vs -1e-7), yet
    #    must reject gross corruption (1.0) without inheriting sum's 2.0 guard.
    prod_sub_sem = {
        "schema": 3,
        "ops": [
            {
                "op": "reduction",
                "id": "r",
                "args": ["x"],
                "reduction_type": "prod",
                "accumulator_dtype": "float32",
                "dtype": "float32",
            },
            {"op": "constant", "id": "c1", "value": 1.0, "dtype": "float32"},
            {"op": "sub", "id": "d", "args": ["r", "c1"], "dtype": "float32"},
            {"op": "store", "args": ["d"], "buffer": 1, "dtype": "float32"},
        ],
    }
    assert legality.prod_reduction(prod_sub_sem)
    assert not legality.direct_fp_prod_output(prod_sub_sem)
    pos_tiny = torch.tensor([1e-7, 2.0], device="cuda", dtype=torch.float32)
    neg_tiny = torch.tensor([-1e-7, 2.0], device="cuda", dtype=torch.float32)
    with diagnostics.detailed_trace():
        tuning.compare(
            pos_tiny,
            neg_tiny,
            prod_sub_sem,
            plan=PhysicalCandidate("cubek_composed_reduce"),
        )
        events = [e for e in tuning.EVENTS if e.get("event") == "reduction_comparison"]
    assert events[-1]["corruption_guard"] == tuning.FP_PROD_CONSUMER_GUARD_VERSION
    bad_sub = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32)
    with pytest.raises(AssertionError, match="prod consumer candidate exceeded") as exc:
        tuning.compare(
            bad_sub,
            neg_tiny,
            prod_sub_sem,
            plan=PhysicalCandidate("cubek_composed_reduce"),
        )
    rec_sub = tuning.exclusion(bad_sub, neg_tiny, prod_sub_sem, exc.value)
    assert rec_sub["guard_version"] == tuning.FP_PROD_CONSUMER_GUARD_VERSION

    # 2. Mixed Welford + FP prod output must NOT enter Welford's loose 1%
    #    global-scale branch and bypass product guards.
    welford_plus_prod_sem = {
        "schema": 3,
        "ops": [
            {
                "op": "reduction",
                "id": "w",
                "args": ["x"],
                "reduction_type": "welford_reduce",
                "accumulator_dtype": "float32",
                "dtype": "float32",
            },
            {
                "op": "reduction_component",
                "id": "wm",
                "args": ["w"],
                "index": 0,
                "dtype": "float32",
            },
            {
                "op": "reduction",
                "id": "p",
                "args": ["x"],
                "reduction_type": "prod",
                "accumulator_dtype": "float32",
                "dtype": "float32",
            },
            {"op": "add", "id": "y", "args": ["wm", "p"], "dtype": "float32"},
            {"op": "store", "args": ["y"], "buffer": 1, "dtype": "float32"},
        ],
    }
    assert legality.welford_reduction(welford_plus_prod_sem)
    assert legality.prod_reduction(welford_plus_prod_sem)
    assert not legality.direct_fp_prod_output(welford_plus_prod_sem)
    mixed_exp = torch.tensor([100.0, 1.0], device="cuda", dtype=torch.float32)
    # 0.5 error on 1.0 would have passed Welford's 0.01 * 100 = 1.0 guard!
    mixed_bad = torch.tensor([100.0, 1.5], device="cuda", dtype=torch.float32)
    with pytest.raises(AssertionError, match="prod consumer candidate exceeded") as exc:
        tuning.compare(mixed_bad, mixed_exp, welford_plus_prod_sem)
    rec_mix = tuning.exclusion(mixed_bad, mixed_exp, welford_plus_prod_sem, exc.value)
    assert rec_mix["guard_version"] == tuning.FP_PROD_CONSUMER_GUARD_VERSION
    tuning.compare(
        torch.tensor([100.0 + 1e-4, 1.0 + 1e-6], device="cuda", dtype=torch.float32),
        mixed_exp,
        welford_plus_prod_sem,
    )

    # 3. Computed floating consumer of an exact combiner (exp(amax(x))) must NOT
    #    require bit-exactness AND must NOT inherit qualified_for_runtime's 2.0.
    exact_consumer_sem = {
        "schema": 3,
        "ops": [
            {
                "op": "reduction",
                "id": "m",
                "args": ["x"],
                "reduction_type": "max",
                "accumulator_dtype": "float32",
                "dtype": "float32",
            },
            {"op": "exp", "id": "e", "args": ["m"], "dtype": "float32"},
            {"op": "store", "args": ["e"], "buffer": 1, "dtype": "float32"},
        ],
    }
    assert legality.exact_reduction(exact_consumer_sem)
    assert not legality.direct_exact_reduction_output(exact_consumer_sem)
    base_e = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32)
    ulp_e = torch.tensor([1.0 + 1e-6, 2.0], device="cuda", dtype=torch.float32)
    with diagnostics.detailed_trace():
        tuning.compare(
            ulp_e,
            base_e,
            exact_consumer_sem,
            plan=PhysicalCandidate("cubek_composed_reduce"),
        )
        events = [e for e in tuning.EVENTS if e.get("event") == "reduction_comparison"]
    assert events[-1]["corruption_guard"] == tuning.EXACT_CONSUMER_GUARD_VERSION
    bad_e = torch.tensor([2.0, 2.0], device="cuda", dtype=torch.float32)
    with pytest.raises(
        AssertionError, match="exact-combiner consumer candidate exceeded"
    ) as exc:
        tuning.compare(
            bad_e,
            base_e,
            exact_consumer_sem,
            plan=PhysicalCandidate("cubek_composed_reduce"),
        )
    rec_ex = tuning.exclusion(bad_e, base_e, exact_consumer_sem, exc.value)
    assert rec_ex["guard_version"] == tuning.EXACT_CONSUMER_GUARD_VERSION


def test_empty_reduction_binding_boundary_for_max_min_vs_identity_combiners(tmp_path):
    """F03: Dynamic extent == 0 must raise LaunchContractError for max/min while
    sum/prod/any/xor_sum preserve min=0 and return their exact identity."""
    for rtype, ty, expected_id in [
        ("sum", "int64", 0),
        ("prod", "int64", 1),
        ("any", "bool", False),
        ("xor_sum", "int32", 0),
        ("max", "int32", None),
        ("min", "float32", None),
    ]:
        semantic = {
            "schema": 3,
            "index_dtype": "int64",
            "buffers": [
                {
                    "access": "read",
                    "dtype": ty,
                    "size": [
                        {"op": "scalar", "slot": 0},
                        {"op": "scalar", "slot": 1},
                    ],
                    "stride": [
                        {"op": "scalar", "slot": 1},
                        {"op": "constant", "value": 1},
                    ],
                    "offset": {"op": "constant", "value": 0},
                },
                {
                    "access": "write",
                    "dtype": ty,
                    "size": [{"op": "scalar", "slot": 0}],
                    "stride": [{"op": "constant", "value": 1}],
                    "offset": {"op": "constant", "value": 0},
                },
            ],
            "numel": {"op": "scalar", "slot": 0},
            "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [
                {"dtype": "int64", "id": 0, "positive": True},
                {"dtype": "int64", "id": 1, "positive": False},
            ],
            "ops": [
                {
                    "op": "load",
                    "id": "x",
                    "args": [],
                    "buffer": 0,
                    "dtype": ty,
                    "semantic_dtype": ty,
                    "index": {
                        "op": "add",
                        "args": [
                            {
                                "op": "mul",
                                "args": [
                                    {"op": "linear"},
                                    {"op": "scalar", "slot": 1},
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
                    "dtype": ty,
                    "semantic_dtype": ty,
                    "source_dtype": ty,
                    "accumulator_dtype": ty,
                    "reduction_type": rtype,
                },
                {
                    "op": "store",
                    "args": ["r"],
                    "buffer": 1,
                    "dtype": ty,
                    "semantic_dtype": ty,
                    "index": {"op": "linear"},
                    "iteration_scope": "outer",
                },
            ],
        }
        plan = PhysicalCandidate("shared_tree_reduction_baseline").to_dict()
        art = compile_descriptor(
            semantic, plan, 0, cache=ArtifactCache(tmp_path / f"{rtype}_{ty}")
        ).artifact
        kern = LoadedKernel(art)
        torch_dt = getattr(torch, ty)
        x_empty = torch.empty((4, 0), device="cuda:0", dtype=torch_dt).as_strided(
            (4, 0), (0, 1)
        )
        y = torch.full(
            (4,),
            7 if torch_dt != torch.bool else True,
            device="cuda:0",
            dtype=torch_dt,
        )
        if expected_id is None:
            with pytest.raises(LaunchContractError, match="empty reduction"):
                kern((4, 0), x_empty, y)
        else:
            kern((4, 0), x_empty, y)
            expected = torch.full((4,), expected_id, device="cuda:0", dtype=torch_dt)
            assert torch.equal(y, expected), (rtype, ty, y)


def test_integer_wrapping_across_forced_native_plans(tmp_path):
    """Verify UB-free modular signed wrapping across native vector/plane/tree plans."""
    rows, cols = 4, 256
    x_i8 = torch.full((rows, cols), 111, device="cuda", dtype=torch.int8)
    x_i8[1] = -111
    x_i8[2, ::2] = 127
    x_i8[2, 1::2] = -128
    ref = x_i8.sum(-1, dtype=torch.int8)
    semantic = {
        "schema": 3,
        "index_dtype": "int64",
        "buffers": [
            {
                "access": "read",
                "dtype": "int8",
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
                "dtype": "int8",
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
                "dtype": "int8",
                "semantic_dtype": "int8",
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
                "dtype": "int8",
                "semantic_dtype": "int8",
                "source_dtype": "int8",
                "accumulator_dtype": "int8",
                "reduction_type": "sum",
            },
            {
                "op": "store",
                "args": ["r"],
                "buffer": 1,
                "dtype": "int8",
                "semantic_dtype": "int8",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }
    for i, plan in enumerate(
        [
            PhysicalCandidate("shared_tree_reduction_baseline"),
            PhysicalCandidate(
                "plane_shared", (256, 1, 1), vector_width=1, plane_width=32
            ),
            PhysicalCandidate(
                "plane_shared", (128, 1, 1), vector_width=2, plane_width=32
            ),
            PhysicalCandidate(
                "plane_shared", (128, 1, 1), vector_width=4, plane_width=32
            ),
            PhysicalCandidate(
                "plane_shared", (128, 1, 1), vector_width=8, plane_width=32
            ),
            PhysicalCandidate(
                "independent_planes",
                (32, 4, 1),
                vector_width=1,
                outputs_per_workgroup=4,
                plane_width=32,
            ),
        ]
    ):
        art = compile_descriptor(
            semantic, plan.to_dict(), 0, cache=ArtifactCache(tmp_path / f"i8_plan_{i}")
        ).artifact
        y = torch.empty(rows, device="cuda", dtype=torch.int8)
        LoadedKernel(art)((), x_i8, y)
        assert torch.equal(y, ref), plan.identity


# ---------------------------------------------------------------------------
# 2. 4x9.18: Integer & Bool sum / max / min (wrapping, promotion, bounds, split)
# ---------------------------------------------------------------------------


def test_integer_sum_max_min_wrapping_bounds_split_and_cosyvoice3(tmp_path):
    """4x9.18: Default int64 promotion, explicit narrow wrapping, signed/unsigned
    bounds, strided dim=0, split (extent=70000), bool sum >= 256 Trues, and
    CosyVoice3 label-count/length patterns across all available CUDA devices."""
    code = """
from cubecl_torch.inductor import tuning

devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
checked = 0

def run_check(fn, *args):
    global checked
    torch._dynamo.reset()
    tuning.CACHE.clear()
    got = torch.compile(fn, backend=ci.compile_backend)(*args)
    ref = fn(*args)
    if isinstance(ref, tuple):
        for g, r in zip(got, ref, strict=True):
            assert g.dtype == r.dtype and torch.equal(g, r)
    else:
        assert got.dtype == ref.dtype and torch.equal(got, ref)
    checked += 1

for device in devices:
    for dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        info = torch.iinfo(dtype)
        for rows, cols in ((4, 37), (8, 256), (4, 2051)):
            g = torch.Generator(device="cpu").manual_seed(17 + rows * 31 + cols)
            if dtype == torch.int64:
                raw = torch.randint(-(1 << 60), 1 << 60, (rows, cols), generator=g, dtype=torch.int64)
            else:
                raw = torch.randint(info.min, info.max + 1, (rows, cols), generator=g, dtype=torch.int64)
            if dtype.is_signed:
                raw[0] = info.max - (torch.arange(cols) % 5)
                raw[1] = info.min + (torch.arange(cols) % 5)
                raw[2] = -(torch.arange(cols) % 13 + 1)
                raw[3] = torch.arange(cols) % 13 + 1
            else:
                raw[0] = 250 + (torch.arange(cols) % 6)
                raw[1] = 200 + (torch.arange(cols) % 56)
            x = raw.to(dtype=dtype, device=device)
            run_check(lambda t: t.sum(-1), x)
            run_check(lambda t, dt=dtype: t.sum(-1, dtype=dt), x)
            run_check(lambda t: t.amax(-1), x)
            run_check(lambda t: t.amin(-1), x)

# Split reduction (extent = 70000) & strided column reduction (dim=0).
x_split = torch.full((2, 70000), 100, device="cuda", dtype=torch.int8)
x_split[1] = -100
run_check(lambda t: t.sum(-1), x_split)
run_check(lambda t: t.sum(-1, dtype=torch.int8), x_split)
run_check(lambda t: t.amax(-1), x_split)
run_check(lambda t: t.amin(-1), x_split)

x_col = torch.randint(-128, 128, (259, 64), device="cuda", dtype=torch.int8)
run_check(lambda t: t.sum(0), x_col)
run_check(lambda t: t.sum(0, dtype=torch.int8), x_col)
run_check(lambda t: t.amax(0), x_col)
run_check(lambda t: t.amin(0), x_col)

# Bool sum with >= 256 Trues + CosyVoice3 label counts/lengths.
b = torch.zeros((4, 1024), device="cuda", dtype=torch.bool)
b[0, :513] = True
b[1, :256] = True
b[3, :] = True
run_check(lambda t: t.sum(-1), b)
run_check(lambda t: t.sum(-1, dtype=torch.bool), b)
run_check(lambda t: t.amax(-1), b)
run_check(lambda t: t.amin(-1), b)

labels = torch.randint(-1, 50, (16, 513), device="cuda", dtype=torch.int64)
labels[labels < 0] = -100
run_check(lambda lbl: ((lbl != -100).sum(-1), lbl.amax(-1), lbl.amin(-1)), labels)

print(json.dumps({"checked": checked, "devices": devices}))
"""
    res = run_python(code, tmp_path)
    assert res["checked"] >= 70


# ---------------------------------------------------------------------------
# 3. 4x9.9: any / all / GradScaler isfinite / ragged bool prod / int prod / xor_sum
# ---------------------------------------------------------------------------


def test_any_all_gradscaler_ragged_bool_and_int_prod(tmp_path):
    """4x9.9 + F01 + F03: any/all/GradScaler isfinite, ragged bool prod/min
    padding with 1, integer prod wrapping & zero-absorption, mixed accumulator fallback."""
    code = """
from cubecl_torch.inductor import tuning

devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
checked = 0

def run_check(fn, *args, fp_close=False):
    global checked
    torch._dynamo.reset()
    tuning.CACHE.clear()
    got = torch.compile(fn, backend=ci.compile_backend)(*args)
    ref = fn(*args)
    if isinstance(ref, tuple):
        for g, r in zip(got, ref, strict=True):
            assert g.dtype == r.dtype
            if fp_close and r.dtype.is_floating_point:
                torch.testing.assert_close(g, r)
            else:
                assert torch.equal(g, r)
    else:
        assert got.dtype == ref.dtype and torch.equal(got, ref)
    checked += 1

# 1. Ragged bool any / all / prod(bool) / prod(int64) / amin / amax across devices.
for device in devices:
    for cols in (1, 5, 17, 31, 33, 37, 65, 255, 257, 1024):
        rows = 6
        x = torch.zeros((rows, cols), device=device, dtype=torch.bool)
        x[1, :] = True
        x[2, -1] = True
        x[3, :] = True
        x[3, cols // 2] = False
        x[4, 0] = True
        if cols > 1:
            x[4, -1] = True
        x[5, ::3] = True
        run_check(lambda t: (t.any(-1), t.all(-1), t.prod(-1, dtype=torch.bool), t.prod(-1), t.amin(-1), t.amax(-1)), x)

# 2. GradScaler isfinite().all() / (~isfinite()).any() across dtypes + split (70000).
for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
    for cols in (129, 70000):
        x = torch.randn((4, cols), device="cuda", dtype=dtype)
        x[1, cols - 1] = float("nan")
        x[2, cols // 2] = float("inf")
        x[3, 0] = float("-inf")
        run_check(lambda t: (torch.isfinite(t).all(-1), (~torch.isfinite(t)).any(-1)), x)

# 3. Integer prod wrapping, zero absorption, strided dim=0, and split (70000).
for device in devices:
    for dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        rows, cols = 6, 37
        x = torch.ones((rows, cols), device=device, dtype=dtype)
        if dtype.is_signed:
            x[0, :] = 3
            x[1, :] = -3
            x[2, :] = -1
            x[3, :] = 5
            x[3, 19] = 0
            x[4, :5] = torch.tensor([127, -128, 3, -5, 7], dtype=torch.int64).to(dtype)
            x[5, ::2] = -2
        else:
            x[0, :] = 3
            x[1, :] = 5
            x[1, 17] = 0
            x[2, :] = 255
            x[3, :4] = torch.tensor([255, 253, 17, 19], dtype=torch.uint8)
            x[4, :] = 1
            x[5, ::3] = 7
        run_check(lambda t: t.prod(-1), x)
        run_check(lambda t, dt=dtype: t.prod(-1, dtype=dt), x)
        x_col = x.transpose(0, 1).contiguous()
        run_check(lambda t, dt=dtype: t.prod(0, dtype=dt), x_col)

for dtype in (torch.int8, torch.int64):
    x_big = torch.ones((2, 70000), device="cuda", dtype=dtype)
    x_big[0, :15] = 3
    x_big[1, 35001] = 0
    run_check(lambda t, dt=dtype: t.prod(-1, dtype=dt), x_big)

# 4. Mixed accumulator fused kernel (int64 sum + bool any + float32 sum) -> native fallback.
x_f = torch.randn((8, 128), device="cuda", dtype=torch.float32)
x_i = torch.randint(-1000, 1000, (8, 128), device="cuda", dtype=torch.int64)
run_check(lambda f, i: (f.sum(-1), i.sum(-1), (i > 500).any(-1)), x_f, x_i, fp_close=True)

print(json.dumps({"checked": checked, "devices": devices}))
"""
    res = run_python(code, tmp_path)
    assert res["checked"] >= 45


def test_xor_sum_bit_exact_against_reference_across_devices_and_splits(tmp_path):
    """4x9.9: prims.xor_sum across all integer dtypes + bool, ragged/aligned/split/strided."""
    code = """
from torch._prims import xor_sum as prim_xor_sum
from cubecl_torch.inductor import tuning

def exact_xor_ref(x, dim):
    x_cpu = x.cpu()
    d = dim % x_cpu.ndim
    shape = [s for i, s in enumerate(x_cpu.shape) if i != d]
    acc = torch.zeros(shape, dtype=x_cpu.dtype)
    op = torch.logical_xor if x_cpu.dtype == torch.bool else torch.bitwise_xor
    for i in range(x_cpu.shape[d]):
        acc = op(acc, x_cpu.select(d, i))
    return acc

devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
checked = 0
for device in devices:
    for dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool):
        for cols in (1, 37, 256, 70000):
            rows = 4
            g = torch.Generator(device="cpu").manual_seed(99 + cols)
            if dtype == torch.bool:
                x = (torch.randint(0, 2, (rows, cols), generator=g) == 1).to(device)
            elif dtype == torch.int64:
                x = torch.randint(-(1 << 60), 1 << 60, (rows, cols), generator=g, dtype=torch.int64).to(device)
            else:
                info = torch.iinfo(dtype)
                x = torch.randint(info.min, info.max + 1, (rows, cols), generator=g, dtype=torch.int64).to(dtype=dtype, device=device)
            torch._dynamo.reset()
            tuning.CACHE.clear()
            got = torch.compile(lambda t: prim_xor_sum(t, dims=[1]), backend=ci.compile_backend)(x)
            ref = exact_xor_ref(x, 1).to(device)
            assert got.dtype == ref.dtype and torch.equal(got, ref), (device, dtype, cols)
            checked += 1
            if cols == 37:
                torch._dynamo.reset()
                tuning.CACHE.clear()
                got_c = torch.compile(lambda t: prim_xor_sum(t, dims=[0]), backend=ci.compile_backend)(x)
                ref_c = exact_xor_ref(x, 0).to(device)
                assert torch.equal(got_c, ref_c), (device, dtype, "col")
                checked += 1

print(json.dumps({"checked": checked, "devices": devices}))
"""
    res = run_python(code, tmp_path)
    assert res["checked"] >= 30


# ---------------------------------------------------------------------------
# 4. F04: Independent Floating-Point prod Numerical Qualification Domain
# ---------------------------------------------------------------------------


def test_float_prod_independent_numerical_qualification_and_exceptionals(tmp_path):
    """F04: Bounded well-conditioned finite float prod verified against an
    independent 80-digit Decimal reference + explicit exceptional classifications
    (0*inf->NaN, NaN, -0.0/+0.0 signs, definite overflow/underflow signs)
    across composed, native strided, and split plans."""
    code = """
import math
from decimal import Decimal, localcontext
from cubecl_torch.inductor import tuning

def decimal_prod_rows(x):
    rows = x.detach().cpu().double().tolist()
    out = []
    with localcontext() as ctx:
        ctx.prec = 80
        for row in rows:
            p = Decimal(1)
            for v in row:
                p *= Decimal(v)
            out.append(float(p))
    return out

devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
checked = 0

# 1. Well-conditioned finite products vs 80-digit Decimal reference.
for device in devices:
    for dtype, max_rel in (
        (torch.float64, 1e-12),
        (torch.float32, 1e-4),
        (torch.float16, 1e-2),
        (torch.bfloat16, 3e-2),
    ):
        for cols in (17, 128, 1024):
            rows = 8
            g = torch.Generator(device="cpu").manual_seed(1234 + cols)
            span = 0.002 if cols >= 1024 else 0.02
            vals = 1.0 + (torch.rand((rows, cols), generator=g, dtype=torch.float64) * 2 - 1) * span
            signs = torch.where(torch.randint(0, 2, (rows, cols), generator=g) == 0, 1.0, -1.0)
            x = (vals * signs).to(dtype=dtype, device=device)

            torch._dynamo.reset()
            tuning.CACHE.clear()
            got = torch.compile(lambda t: t.prod(-1), backend=ci.compile_backend)(x)
            ref_eager = x.prod(-1)
            ref_dec = decimal_prod_rows(x)
            assert got.dtype == dtype
            got_f64 = got.detach().cpu().double().tolist()
            eager_f64 = ref_eager.detach().cpu().double().tolist()
            for r in range(rows):
                truth = ref_dec[r]
                assert math.isfinite(got_f64[r]) and math.isfinite(truth)
                assert math.copysign(1.0, got_f64[r]) == math.copysign(1.0, truth)
                rel_got = abs(got_f64[r] - truth) / max(abs(truth), 1e-30)
                rel_eager = abs(eager_f64[r] - truth) / max(abs(truth), 1e-30)
                assert rel_got <= max(max_rel, 2.0 * rel_eager + 1e-12), (
                    device, dtype, cols, r, got_f64[r], truth, rel_got, rel_eager
                )
            checked += 1

# 2. Explicit exceptional classifications across composed, fused strided, native,
#    and split plans, capturing and asserting selected physical realizations.
from cubecl_torch.inductor import diagnostics

NATIVE_STRATEGIES = {
    "shared_tree_reduction_baseline",
    "plane_shared",
    "independent_planes",
    "coalesced_columns",
}
selected_row = set()
selected_col = set()
selected_split_stages = []
selected_native = set()

def capture_plans(fn, *args):
    torch._dynamo.reset()
    tuning.CACHE.clear()
    with diagnostics.detailed_trace():
        out = torch.compile(fn, backend=ci.compile_backend)(*args)
        ev = [
            e["winner"]["strategy"]
            for e in tuning.EVENTS
            if e.get("event") in ("tune", "tuning_cache_hit", "tuning_bypass")
        ]
    return out, ev

for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
    cols = 65
    x = torch.ones((8, cols), device="cuda", dtype=dtype)
    x[0, 3] = 0.0
    x[0, 50] = float("inf")
    x[1, 31] = float("nan")
    x[2, 5] = -0.0
    x[3, 5] = -0.0
    x[3, 40] = -1.0
    big = 1e3 if dtype == torch.float16 else 1e10
    x[4, :] = big
    x[5, :] = big
    x[5, 0] = -big
    tiny = 1e-2 if dtype == torch.float16 else 1e-10
    x[6, :] = tiny
    x[7, :] = tiny
    x[7, 0] = -tiny

    def check_rows(got):
        assert torch.isnan(got[0]).item()
        assert torch.isnan(got[1]).item()
        assert got[2].item() == 0.0 and torch.signbit(got[2]).item() is True
        assert got[3].item() == 0.0 and torch.signbit(got[3]).item() is False
        assert torch.isinf(got[4]).item() and torch.signbit(got[4]).item() is False
        assert torch.isinf(got[5]).item() and torch.signbit(got[5]).item() is True
        assert got[6].item() == 0.0 and torch.signbit(got[6]).item() is False
        assert got[7].item() == 0.0 and torch.signbit(got[7]).item() is True

    got_row, ev_row = capture_plans(lambda t: t.prod(-1), x)
    check_rows(got_row)
    selected_row.update(ev_row)
    checked += 1

    got_col, ev_col = capture_plans(lambda t: t.prod(0), x.transpose(0, 1).contiguous())
    check_rows(got_col)
    selected_col.update(ev_col)
    checked += 1

    if dtype in (torch.float32, torch.float64):
        x_big = torch.ones((4, 70000), device="cuda", dtype=dtype)
        x_big[0, 10] = 0.0
        x_big[0, 69990] = float("inf")
        x_big[1, 35000] = -0.0
        x_big[2, 35000] = -0.0
        x_big[2, 69999] = -1.0
        x_big[3, 12345] = float("nan")
        got_big, ev_big = capture_plans(lambda t: t.prod(-1), x_big)
        assert torch.isnan(got_big[0]).item()
        assert got_big[1].item() == 0.0 and torch.signbit(got_big[1]).item() is True
        assert got_big[2].item() == 0.0 and torch.signbit(got_big[2]).item() is False
        assert torch.isnan(got_big[3]).item()
        selected_split_stages.append(ev_big)
        selected_native.update(s for s in ev_big if s in NATIVE_STRATEGIES)
        checked += 1

# Explicit native-only fused mixed-accumulator prod + f64 sum realization:
x_mix = torch.ones((8, 65), device="cuda", dtype=torch.float32)
x_mix[0, 3] = 0.0
x_mix[0, 50] = float("inf")
x_mix[1, 31] = float("nan")
x_mix[2, 5] = -0.0
x_mix[3, 5] = -0.0
x_mix[3, 40] = -1.0
x_mix[4, :] = 1e10
x_mix[5, :] = 1e10
x_mix[5, 0] = -1e10
x_mix[6, :] = 1e-10
x_mix[7, :] = 1e-10
x_mix[7, 0] = -1e-10
(got_mix_prod, _), ev_mix = capture_plans(lambda t: (t.prod(-1), t.double().sum(-1)), x_mix)
assert torch.isnan(got_mix_prod[0]).item()
assert torch.isnan(got_mix_prod[1]).item()
assert got_mix_prod[2].item() == 0.0 and torch.signbit(got_mix_prod[2]).item() is True
assert got_mix_prod[3].item() == 0.0 and torch.signbit(got_mix_prod[3]).item() is False
assert torch.isinf(got_mix_prod[4]).item() and torch.signbit(got_mix_prod[4]).item() is False
assert torch.isinf(got_mix_prod[5]).item() and torch.signbit(got_mix_prod[5]).item() is True
assert got_mix_prod[6].item() == 0.0 and torch.signbit(got_mix_prod[6]).item() is False
assert got_mix_prod[7].item() == 0.0 and torch.signbit(got_mix_prod[7]).item() is True
selected_native.update(s for s in ev_mix if s in NATIVE_STRATEGIES)
checked += 1

assert "cubek_composed_reduce" in selected_row, selected_row
assert "cubek_fused_reduce" in selected_col, selected_col
assert any(len(ev) >= 2 for ev in selected_split_stages), selected_split_stages
assert selected_native, (selected_split_stages, ev_mix)

# 3. Review 2/5 F03: Reassociation-sensitive intermediate overflow/underflow
#    (2^100, 2^100, 2^-100, 2^-100 in FP32 vs exact 1.0 in FP64).
#    Each row has total positive exponent <= 800 (< 1024), so EVERY possible
#    binary64 parenthesization is exact 1.0, while binary32 (max ~2^128)
#    overflows/underflows whenever two 2^100 or two 2^-100 factors pair first.
reassoc_rows = [
    [2.0**100] * 4 + [2.0**-100] * 4 + [1.0] * 56,
    [2.0**100, 2.0**-100] * 4 + [1.0] * 56,
    [2.0**100, 2.0**100, 2.0**-100, 2.0**-100] * 2 + [1.0] * 56,
]
x_r64 = torch.tensor(reassoc_rows, device="cuda", dtype=torch.float64)
got_r64_row, ev_r64_row = capture_plans(lambda t: t.prod(-1), x_r64)
got_r64_col, ev_r64_col = capture_plans(lambda t: t.prod(0), x_r64.transpose(0, 1).contiguous())
assert "cubek_composed_reduce" in ev_r64_row, ev_r64_row
assert "cubek_fused_reduce" in ev_r64_col, ev_r64_col
assert torch.equal(got_r64_row, torch.ones(3, device="cuda", dtype=torch.float64))
assert torch.equal(got_r64_col, torch.ones(3, device="cuda", dtype=torch.float64))

x_r32 = x_r64.float()
got_r32_row, ev_r32_row = capture_plans(lambda t: t.prod(-1), x_r32)
got_r32_col, ev_r32_col = capture_plans(lambda t: t.prod(0), x_r32.transpose(0, 1).contiguous())
assert "cubek_composed_reduce" in ev_r32_row, ev_r32_row
assert "cubek_fused_reduce" in ev_r32_col, ev_r32_col
# All inputs are positive powers of two; reassociation may yield 1.0, +inf, +0.0,
# or NaN (from +inf * +0.0), but never a negative value or arbitrary finite number.
for label, vals in (("row", got_r32_row), ("col", got_r32_col)):
    for r in range(3):
        v = vals[r]
        if not torch.isnan(v).item():
            assert torch.signbit(v).item() is False, (label, r, v.item())
            assert v.item() in (0.0, 1.0, float("inf")), (label, r, v.item())
# Interleaved [2^100, 2^-100]*32 pairs cleanly to 1.0 under vectorized row reduction:
assert got_r32_row[1].item() == 1.0
# Classic 4-element [2^100, 2^100, 2^-100, 2^-100] also runs without crashing and
# yields a valid positive/NaN reassociation class.
x_r4 = torch.tensor([[2.0**100, 2.0**100, 2.0**-100, 2.0**-100]], device="cuda", dtype=torch.float32)
got_r4, _ = capture_plans(lambda t: t.prod(-1), x_r4)
if not torch.isnan(got_r4[0]).item():
    assert torch.signbit(got_r4[0]).item() is False
    assert got_r4[0].item() in (0.0, 1.0, float("inf"))
checked += 1

print(json.dumps({
    "checked": checked,
    "devices": devices,
    "selected_row": sorted(selected_row),
    "selected_col": sorted(selected_col),
    "selected_split_stages": selected_split_stages,
    "selected_native": sorted(selected_native),
}))
"""
    res = run_python(code, tmp_path)
    assert res["checked"] >= 24
    assert "cubek_composed_reduce" in res["selected_row"]
    assert "cubek_fused_reduce" in res["selected_col"]
    assert any(len(ev) >= 2 for ev in res["selected_split_stages"])
    assert res["selected_native"]


def test_dynamic_shape_integer_bool_and_prod_transitions(tmp_path):
    """Dynamic shapes exercise CubeK composed rule transitions across unseen extents."""
    code = """
from cubecl_torch.inductor import tuning
out = {}
for name, fn, dtype in [
    ("int64_sum", lambda t: t.sum(-1), torch.int64),
    ("bool_any", lambda t: t.any(-1), torch.bool),
    ("bool_all", lambda t: t.all(-1), torch.bool),
    ("f32_prod", lambda t: t.prod(-1), torch.float32),
]:
    torch._dynamo.reset()
    tuning.CACHE.clear()
    compiled = torch.compile(fn, backend=ci.compile_backend, dynamic=True)
    ok = True
    for cols in (17, 64, 513, 2048):
        if dtype == torch.bool:
            x = torch.ones((6, cols), device="cuda", dtype=torch.bool)
            x[0, :] = False
            x[1, -1] = False
        elif dtype == torch.int64:
            x = torch.randint(-100, 100, (6, cols), device="cuda", dtype=torch.int64)
        else:
            x = torch.full((6, cols), 1.0001, device="cuda", dtype=torch.float32)
        got = compiled(x)
        ref = fn(x)
        if dtype.is_floating_point:
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
        else:
            assert torch.equal(got, ref), (name, cols)
    out[name] = ok
print(json.dumps(out))
"""
    res = run_python(code, tmp_path)
    assert all(res.values()), res
