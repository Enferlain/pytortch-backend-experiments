"""End-to-end GPU qualification tests for the rng coverage family (4x9.5).

Covers ops.rand (quad-indexed philox4x32_10_4x_top24), ops.randn (quad-indexed
open-interval Box-Muller philox4x32_10_4x_box_muller), ops.randint64
(pair-indexed UB-free philox4x32_10_2x_mod_u64), width-invariant zero-tuning
vectorized execution, distribution decompositions, graceful zero-fallback, and
explicit refusal boundaries (including align_random_eager).
"""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("rng-coverage-cache")


HELPERS = """
import functools
import sys
from cubecl_torch.inductor import kernels, tuning
from cubecl_torch.runtime import trace
from cubecl_torch.testing import philox
torch._dynamo.config.recompile_limit = 128

def compiled(fn, *, tuning_mode="first_use", policy="generated", dynamic=True, fallback="strict", provenance=None):
    return torch.compile(
        fn,
        backend=functools.partial(
            ci.compile_backend,
            tuning=tuning_mode,
            rng_policy=policy,
            fallback=fallback,
            provenance=provenance,
        ),
        fullgraph=True,
        dynamic=dynamic,
    )

def seeds_from_state(state, count):
    torch.cuda.set_rng_state(state)
    bounds = torch.iinfo(torch.int64)
    result = torch.randint(bounds.min, bounds.max, (count,), device="cuda", dtype=torch.int64)
    return list(map(int, result.cpu())), torch.cuda.get_rng_state().clone()
"""


def run(code, cache_dir, **kwargs):
    return run_python(HELPERS + code, cache_dir, **kwargs)


def test_rand_quad_indexed_vector_scalar_invariance_and_dtypes(cache_dir):
    code = """
for dtype, expected_w in (
    (torch.float32, 4),
    (torch.float16, 8),
    (torch.bfloat16, 8),
    (torch.float64, 2),
):
    f_vec = compiled(lambda x: torch.rand_like(x), tuning_mode="first_use", dynamic=True)
    f_sca = compiled(lambda x: torch.rand_like(x), tuning_mode="baseline", dynamic=True)
    seen_vec_plan = None
    for n in (0, 1, 2, 3, 4, 7, 15, 255, 256, 257, 4099):
        x = torch.empty(n, device="cuda", dtype=dtype)
        torch.manual_seed(101 + n)
        st = torch.cuda.get_rng_state().clone()
        with trace.scoped():
            start = len(trace.EVENTS)
            y_vec = f_vec(x)
            evts = list(trace.EVENTS)[start:]
        st_after = torch.cuda.get_rng_state().clone()
        torch.cuda.set_rng_state(st)
        y_sca = f_sca(x)
        assert torch.equal(st_after, torch.cuda.get_rng_state()), (dtype, n)
        assert torch.equal(y_vec, y_sca), f"vec!=scalar for rand {dtype} n={n}"
        if n > 0:
            seeds, exp_st = seeds_from_state(st, 1)
            assert torch.equal(st_after, exp_st)
            m = min(n, 512)
            ref = torch.tensor(
                [philox.uniform(seeds[0], i) for i in range(m)],
                device="cuda",
                dtype=torch.float32,
            ).to(dtype)
            assert torch.equal(y_vec[:m], ref), f"ref mismatch for rand {dtype} n={n}"
            assert bool(((y_vec >= 0) & (y_vec <= 1)).all())
            if dtype == torch.float32:
                assert bool((y_vec < 1.0).all())
        for e in evts:
            if e.get("event") == "tuning_bypass" and e["winner"]["strategy"] == "vector_pointwise":
                seen_vec_plan = e["winner"]
    assert seen_vec_plan is not None, f"expected vector_pointwise bypass for rand {dtype}"
    assert seen_vec_plan["vector_width"] == expected_w, (dtype, seen_vec_plan)
    # Misaligned view safely falls back to scalar plan and stays bit-identical,
    # and a fresh misaligned-first -> aligned-second transition upgrades to vector_pointwise.
    backing = torch.empty(260, device="cuda", dtype=dtype)
    view = backing[1:258]
    torch.manual_seed(999)
    st = torch.cuda.get_rng_state().clone()
    yv = f_vec(view)
    torch.cuda.set_rng_state(st)
    ys = f_sca(view)
    assert torch.equal(yv, ys)
    f_m2a = compiled(lambda x: torch.rand_like(x) + x, tuning_mode="first_use", dynamic=True)
    with trace.scoped():
        start = len(trace.EVENTS)
        _ = f_m2a(view)
        m_evts = list(trace.EVENTS)[start:]
        start2 = len(trace.EVENTS)
        _ = f_m2a(torch.ones(256, device="cuda", dtype=dtype))
        a_evts = list(trace.EVENTS)[start2:]
    assert any(
        e.get("event") == "tuning_bypass" and e["winner"]["strategy"] == "scalar_pointwise_baseline"
        for e in m_evts
    )
    assert any(
        e.get("event") == "tuning_bypass"
        and e["winner"]["strategy"] == "vector_pointwise"
        and e["winner"]["vector_width"] == expected_w
        for e in a_evts
    )
print(json.dumps({"ok": True, "gil": sys._is_gil_enabled()}))
"""
    assert run(code, cache_dir) == {"ok": True, "gil": False}


def test_randn_reference_moments_finiteness_and_vector_invariance(cache_dir):
    code = """
for dtype, expected_w in (
    (torch.float32, 4),
    (torch.float16, 8),
    (torch.bfloat16, 8),
    (torch.float64, 2),
):
    f_vec = compiled(lambda x: torch.randn_like(x), tuning_mode="first_use", dynamic=True)
    f_sca = compiled(lambda x: torch.randn_like(x), tuning_mode="baseline", dynamic=True)
    seen_vec_plan = None
    for n in (0, 1, 2, 3, 4, 7, 15, 255, 256, 257, 4099):
        x = torch.empty(n, device="cuda", dtype=dtype)
        torch.manual_seed(202 + n)
        st = torch.cuda.get_rng_state().clone()
        with trace.scoped():
            start = len(trace.EVENTS)
            y_vec = f_vec(x)
            evts = list(trace.EVENTS)[start:]
        st_after = torch.cuda.get_rng_state().clone()
        torch.cuda.set_rng_state(st)
        y_sca = f_sca(x)
        assert torch.equal(st_after, torch.cuda.get_rng_state())
        assert torch.equal(y_vec, y_sca), f"vec!=scalar for randn {dtype} n={n}"
        assert bool(torch.isfinite(y_vec).all()), f"non-finite randn {dtype} n={n}"
        if n > 0:
            seeds, exp_st = seeds_from_state(st, 1)
            assert torch.equal(st_after, exp_st)
            m = min(n, 512)
            ref = torch.tensor(
                [philox.normal(seeds[0], i) for i in range(m)],
                device="cuda",
                dtype=torch.float32,
            ).to(dtype)
            # CUDA logf/sinf/cosf can differ from Python libm by 1-2 ULPs in f32.
            if dtype == torch.float32:
                torch.testing.assert_close(y_vec[:m], ref, rtol=2e-6, atol=2e-6)
            elif dtype == torch.float64:
                torch.testing.assert_close(y_vec[:m], ref, rtol=2e-6, atol=2e-6)
            elif dtype == torch.float16:
                torch.testing.assert_close(y_vec[:m], ref, rtol=2e-3, atol=2e-3)
            else:
                torch.testing.assert_close(y_vec[:m], ref, rtol=2e-2, atol=2e-2)
        for e in evts:
            if e.get("event") == "tuning_bypass" and e["winner"]["strategy"] == "vector_pointwise":
                seen_vec_plan = e["winner"]
    assert seen_vec_plan is not None, f"expected vector_pointwise bypass for randn {dtype}"
    assert seen_vec_plan["vector_width"] == expected_w, (dtype, seen_vec_plan)

# Large-sample moment check for float32 N(0, 1).
f_big = compiled(lambda x: torch.randn_like(x), tuning_mode="first_use", dynamic=False)
torch.manual_seed(777)
big = f_big(torch.empty(262144, device="cuda", dtype=torch.float32))
assert bool(torch.isfinite(big).all())
mean = big.mean().item()
var = big.var().item()
assert abs(mean) < 0.02, f"mean={mean}"
assert abs(var - 1.0) < 0.03, f"var={var}"
# Verify Box-Muller boundary uint32 words 0 and 0xFFFFFFFF are finite in both reference and GPU math.
import math
u_min = philox._word_to_open01_f32(0)
u_max = philox._word_to_open01_f32(0xFFFFFFFF)
assert abs(u_min - 2**-33) < 1e-16 and u_max == 1.0
r_min = math.sqrt(-2.0 * math.log(u_min))
r_max = math.sqrt(-2.0 * math.log(u_max))
assert math.isfinite(r_min) and r_min < 6.77 and r_max == 0.0
f_bm_edge = compiled(lambda u: torch.sqrt(-2.0 * torch.log(u)), tuning_mode="baseline", dynamic=False)
bm_gpu = f_bm_edge(torch.tensor([u_min, u_max], device="cuda", dtype=torch.float32))
assert bool(torch.isfinite(bm_gpu).all()) and bm_gpu[0].item() < 6.77 and bm_gpu[1].item() == 0.0
print(json.dumps({"ok": True, "mean": mean, "var": var, "gil": sys._is_gil_enabled()}))
"""
    res = run(code, cache_dir)
    assert res["ok"] is True
    assert res["gil"] is False


def test_randint64_exact_ranges_dynamic_dtypes_and_zero_guard(cache_dir):
    code = """
# 1. Exact bit-for-bit match and scalar-vs-vector invariance across wide, signed, and narrow ranges.
ranges = [
    (0, 1),
    (0, 10),
    (5, 17),
    (-100, -10),
    (-50, 50),
    (-(1 << 62), 1 << 62),
    (-(1 << 63), (1 << 63) - 1),
]
for low, high in ranges:
    f_vec = compiled(
        lambda x, lo=low, hi=high: torch.randint_like(x, lo, hi),
        tuning_mode="first_use",
        dynamic=True,
    )
    f_sca = compiled(
        lambda x, lo=low, hi=high: torch.randint_like(x, lo, hi),
        tuning_mode="baseline",
        dynamic=True,
    )
    seen_ri_vec = None
    for n in (0, 1, 2, 3, 255, 256, 257):
        x = torch.empty(n, device="cuda", dtype=torch.int64)
        torch.manual_seed(303 + n)
        st = torch.cuda.get_rng_state().clone()
        with trace.scoped():
            start = len(trace.EVENTS)
            y_vec = f_vec(x)
            evts = list(trace.EVENTS)[start:]
        st_after = torch.cuda.get_rng_state().clone()
        torch.cuda.set_rng_state(st)
        y_sca = f_sca(x)
        assert torch.equal(st_after, torch.cuda.get_rng_state())
        assert torch.equal(y_vec, y_sca), f"vec!=scalar randint64 [{low},{high}) n={n}"
        for e in evts:
            if (
                e.get("event") == "tuning_bypass"
                and e["winner"]["strategy"] == "vector_pointwise"
            ):
                seen_ri_vec = e["winner"]
        if n > 0:
            seeds, exp_st = seeds_from_state(st, 1)
            assert torch.equal(st_after, exp_st)
            ref = torch.tensor(
                [philox.randint64(seeds[0], i, low, high) for i in range(n)],
                device="cuda",
                dtype=torch.int64,
            )
            assert torch.equal(y_vec, ref), f"ref mismatch randint64 [{low},{high})"
            assert bool(((y_vec >= low) & (y_vec < high)).all())
    if (low, high) == (0, 10):
        assert seen_ri_vec is not None and seen_ri_vec["vector_width"] == 2, seen_ri_vec

# 2. Multi-dtype randint_like outputs (including narrow int, uint8, bool, float).
for dt, lo, hi in (
    (torch.int32, -1000, 1000),
    (torch.int16, -200, 200),
    (torch.int8, -50, 50),
    (torch.uint8, 0, 200),
    (torch.bool, 0, 2),
    (torch.float32, -10, 10),
    (torch.bfloat16, 0, 16),
):
    fv = compiled(lambda x, l=lo, h=hi: torch.randint_like(x, l, h), tuning_mode="first_use")
    fs = compiled(lambda x, l=lo, h=hi: torch.randint_like(x, l, h), tuning_mode="baseline")
    x = torch.empty(257, device="cuda", dtype=dt)
    torch.manual_seed(404)
    st = torch.cuda.get_rng_state().clone()
    yv = fv(x)
    torch.cuda.set_rng_state(st)
    ys = fs(x)
    assert yv.dtype == dt and torch.equal(yv, ys)
    seeds, _ = seeds_from_state(st, 1)
    ref = torch.tensor(
        [philox.randint64(seeds[0], i, lo, hi) for i in range(257)],
        device="cuda",
        dtype=torch.int64,
    ).to(dt)
    assert torch.equal(yv, ref), f"dtype {dt} mismatch"

# 3. Dynamic shape reuse without recompiling + varying bounds.
f_dyn_shape = compiled(
    lambda x: torch.randint_like(x, -20, 30),
    tuning_mode="first_use",
    dynamic=True,
)
base_compiles = None
for idx, n in enumerate((257, 513, 1024, 4099)):
    x_dyn = torch.empty(n, device="cuda", dtype=torch.int64)
    torch.manual_seed(505 + idx)
    st = torch.cuda.get_rng_state().clone()
    y = f_dyn_shape(x_dyn)
    seeds, _ = seeds_from_state(st, 1)
    ref = torch.tensor(
        [philox.randint64(seeds[0], i, -20, 30) for i in range(n)],
        device="cuda",
        dtype=torch.int64,
    )
    assert torch.equal(y, ref)
    if idx == 0:
        base_compiles = kernels.COMPILER_INVOCATIONS
    else:
        assert kernels.COMPILER_INVOCATIONS == base_compiles

# 4. Statistical uniformity check over [0, 16).
f_stat = compiled(lambda x: torch.randint_like(x, 0, 16), tuning_mode="first_use", dynamic=False)
torch.manual_seed(606)
samples = f_stat(torch.empty(262144, device="cuda", dtype=torch.int64))
counts = torch.bincount(samples, minlength=16).float()
expected = 262144 / 16.0
max_rel = ((counts - expected).abs() / expected).max().item()
assert max_rel < 0.05, f"non-uniform frequencies: max_rel={max_rel}"

# 5. Direct runtime-scalar low/high descriptor (covers dynamic scalar bounds + zero-range guard).
from cubecl_torch.compiler.plan import PhysicalCandidate
desc = {
    "schema": 4,
    "index_dtype": "int64",
    "effects": {"rng": "explicit_seed_counter", "mutation": False},
    "buffers": [
        {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": 1}], "stride": [{"op": "constant", "value": 1}]},
        {"access": "write", "dtype": "int64", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
    ],
    "numel": {"op": "scalar", "slot": 0},
    "scalars": [
        {"dtype": "int64", "id": 0, "positive": True},
        {"dtype": "int64", "id": 1, "positive": False},
        {"dtype": "int64", "id": 2, "positive": False},
    ],
    "ops": [
        {"op": "load", "id": "s", "args": [], "buffer": 0, "dtype": "int64",
         "semantic_dtype": "int64", "index": {"op": "constant", "value": 0}},
        {"op": "index", "id": "i", "args": [], "dtype": "int64",
         "semantic_dtype": "int64", "index": {"op": "linear"}},
        {"op": "cast", "id": "c", "args": ["i"], "dtype": "int32", "semantic_dtype": "int32"},
        {"op": "index", "id": "lo", "args": [], "dtype": "int64",
         "semantic_dtype": "int64", "index": {"op": "scalar", "slot": 1}},
        {"op": "index", "id": "hi", "args": [], "dtype": "int64",
         "semantic_dtype": "int64", "index": {"op": "scalar", "slot": 2}},
        {"op": "randint64", "id": "r", "args": ["s", "c", "lo", "hi"], "dtype": "int64",
         "semantic_dtype": "int64", "algorithm": "philox4x32_10_2x_mod_u64"},
        {"op": "store", "args": ["r"], "buffer": 1, "dtype": "int64",
         "semantic_dtype": "int64", "index": {"op": "linear"}},
    ],
}
for strat, w in (("scalar_pointwise_baseline", 1), ("vector_pointwise", 2)):
    cand = PhysicalCandidate(strat, (256, 1, 1), vector_width=w)
    k = kernels.CompiledKernel(desc, torch.device("cuda"), cand.to_dict())
    seed_t = torch.tensor([12345], device="cuda", dtype=torch.int64)
    for lo_v, hi_v in ((42, 42), (-500, 500), (-(1 << 63) + 1, (1 << 63) - 1)):
        out = torch.zeros(17, device="cuda", dtype=torch.int64)
        k((17, lo_v, hi_v), seed_t, out)
        torch.cuda.synchronize()
        ref = torch.tensor(
            [philox.randint64(12345, i, lo_v, hi_v) for i in range(17)],
            device="cuda",
            dtype=torch.int64,
        )
        assert torch.equal(out, ref), f"runtime scalar randint64 failed for {strat} [{lo_v},{hi_v})"

# 6. u32 counter wraparound bit-exactness across multi-chunk vectors (k=-4 w=8 rand, k=-2 w=4 randint64).
wrap_rand_desc = {
    "schema": 4,
    "index_dtype": "int64",
    "effects": {"rng": "explicit_seed_counter", "mutation": False},
    "buffers": [
        {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": 1}], "stride": [{"op": "constant", "value": 1}]},
        {"access": "write", "dtype": "bfloat16", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
    ],
    "numel": {"op": "scalar", "slot": 0},
    "scalars": [{"dtype": "int64", "id": 0, "positive": True}],
    "ops": [
        {"op": "load", "id": "s", "args": [], "buffer": 0, "dtype": "int64",
         "semantic_dtype": "int64", "index": {"op": "constant", "value": 0}},
        {"op": "index", "id": "i", "args": [], "dtype": "int64",
         "semantic_dtype": "int64",
         "index": {"op": "add", "args": [{"op": "linear"}, {"op": "constant", "value": -4}]}},
        {"op": "cast", "id": "c", "args": ["i"], "dtype": "int32", "semantic_dtype": "int32"},
        {"op": "rand", "id": "r", "args": ["s", "c"], "dtype": "float32",
         "semantic_dtype": "float32", "algorithm": "philox4x32_10_4x_top24"},
        {"op": "cast", "id": "rb", "args": ["r"], "dtype": "bfloat16", "semantic_dtype": "bfloat16"},
        {"op": "store", "args": ["rb"], "buffer": 1, "dtype": "bfloat16",
         "semantic_dtype": "bfloat16", "index": {"op": "linear"}},
    ],
}
k_wr_sca = kernels.CompiledKernel(
    wrap_rand_desc, torch.device("cuda"), PhysicalCandidate("scalar_pointwise_baseline").to_dict()
)
k_wr_vec = kernels.CompiledKernel(
    wrap_rand_desc, torch.device("cuda"), PhysicalCandidate("vector_pointwise", (256, 1, 1), 8).to_dict()
)
seed_w = torch.tensor([98765], device="cuda", dtype=torch.int64)
out_ws = torch.empty(16, device="cuda", dtype=torch.bfloat16)
out_wv = torch.empty(16, device="cuda", dtype=torch.bfloat16)
k_wr_sca((16,), seed_w, out_ws)
k_wr_vec((16,), seed_w, out_wv)
assert torch.equal(out_ws, out_wv), "u32 wraparound mismatch on rand w=8 k=-4"

wrap_ri_desc = {
    "schema": 4,
    "index_dtype": "int64",
    "effects": {"rng": "explicit_seed_counter", "mutation": False},
    "buffers": [
        {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": 1}], "stride": [{"op": "constant", "value": 1}]},
        {"access": "write", "dtype": "int32", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
    ],
    "numel": {"op": "scalar", "slot": 0},
    "scalars": [{"dtype": "int64", "id": 0, "positive": True}],
    "ops": [
        {"op": "load", "id": "s", "args": [], "buffer": 0, "dtype": "int64",
         "semantic_dtype": "int64", "index": {"op": "constant", "value": 0}},
        {"op": "index", "id": "i", "args": [], "dtype": "int64",
         "semantic_dtype": "int64",
         "index": {"op": "add", "args": [{"op": "linear"}, {"op": "constant", "value": -2}]}},
        {"op": "cast", "id": "c", "args": ["i"], "dtype": "int32", "semantic_dtype": "int32"},
        {"op": "constant", "id": "lo", "args": [], "dtype": "int64", "semantic_dtype": "int64", "value": -50},
        {"op": "constant", "id": "hi", "args": [], "dtype": "int64", "semantic_dtype": "int64", "value": 50},
        {"op": "randint64", "id": "r", "args": ["s", "c", "lo", "hi"], "dtype": "int64",
         "semantic_dtype": "int64", "algorithm": "philox4x32_10_2x_mod_u64"},
        {"op": "cast", "id": "r32", "args": ["r"], "dtype": "int32", "semantic_dtype": "int32"},
        {"op": "store", "args": ["r32"], "buffer": 1, "dtype": "int32",
         "semantic_dtype": "int32", "index": {"op": "linear"}},
    ],
}
k_ri_sca = kernels.CompiledKernel(
    wrap_ri_desc, torch.device("cuda"), PhysicalCandidate("scalar_pointwise_baseline").to_dict()
)
k_ri_vec = kernels.CompiledKernel(
    wrap_ri_desc, torch.device("cuda"), PhysicalCandidate("vector_pointwise", (256, 1, 1), 4).to_dict()
)
out_ris = torch.empty(16, device="cuda", dtype=torch.int32)
out_riv = torch.empty(16, device="cuda", dtype=torch.int32)
k_ri_sca((16,), seed_w, out_ris)
k_ri_vec((16,), seed_w, out_riv)
assert torch.equal(out_ris, out_riv), "u32 wraparound mismatch on randint64 w=4 k=-2"

print(json.dumps({"ok": True, "max_rel": max_rel, "gil": sys._is_gil_enabled()}))
"""
    res = run(code, cache_dir)
    assert res["ok"] is True
    assert res["gil"] is False


def test_rng_distributions_graceful_zero_fallback_and_refusals(cache_dir):
    code = """
from torch._inductor import config as inductor_config
from torch._subclasses.fake_tensor import FakeTensorMode
from cubecl_torch.compiler.errors import UnsupportedPolicyContract
from cubecl_torch.inductor.fallback import FallbackRecorder

# 1. Distribution ops (including rrelu_with_noise and dropout) compile natively under BOTH
#    strict and graceful (0 fallbacks, GIL=False, no triton).
def fn_distributions(x, xi):
    a = torch.randn_like(x)
    b = torch.normal(mean=2.0, std=0.5, size=x.shape, device=x.device, dtype=x.dtype)
    c = torch.randint_like(xi, -10, 10).to(x.dtype)
    d = torch.ops.aten.cauchy.default(x, 0.0, 1.0)
    e = torch.ops.aten.geometric.default(x, 0.25)
    f = torch.ops.aten.log_normal.default(x, 0.0, 0.5)
    g = torch.ops.aten.uniform.default(x, -2.0, 3.0)
    h = torch.nn.functional.rrelu(x, lower=0.1, upper=0.3, training=True)
    k = torch.nn.functional.dropout(x, p=0.25, training=True)
    return a, b, c, d, e, f, g, h, k

x = torch.linspace(-1.0, 1.0, 16384, device="cuda", dtype=torch.float32)
xi = torch.empty(16384, device="cuda", dtype=torch.int64)

rec = FallbackRecorder()
before = kernels.COMPILER_INVOCATIONS
fn_g = compiled(fn_distributions, tuning_mode="first_use", fallback="graceful", provenance=rec, dynamic=False)
torch.manual_seed(808)
a, b, c, d, e, f, g, h, k = fn_g(x, xi)
compiled_count = kernels.COMPILER_INVOCATIONS - before

# Verify statistical sanity of each distribution.
assert bool(torch.isfinite(a).all()) and abs(a.mean().item()) < 0.05
assert bool(torch.isfinite(b).all()) and abs(b.mean().item() - 2.0) < 0.05 and abs(b.std().item() - 0.5) < 0.05
assert bool(((c >= -10) & (c < 10)).all())
assert bool(torch.isfinite(d).all())
assert bool((e >= 1.0).all()) and abs(e.mean().item() - 4.0) < 0.25
assert bool((f > 0.0).all()) and bool(torch.isfinite(f).all())
assert bool(((g >= -2.0) & (g <= 3.0)).all()) and abs(g.mean().item() - 0.5) < 0.1
assert bool(torch.isfinite(h).all()) and bool(((h[x < 0] <= 0.1 * x[x < 0] + 1e-6) & (h[x < 0] >= 0.3 * x[x < 0] - 1e-6)).all())
assert bool(torch.isfinite(k).all()) and abs((k != 0).float().mean().item() - 0.75) < 0.03

fb_cats = [
    ev.category
    for ev in rec.accepted_events()
    if ev.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
]
assert fb_cats == [], f"unexpected fallbacks: {rec.accepted_events()}"
assert compiled_count >= 9

# Strict mode also compiles the exact same distributions cleanly.
fn_s = compiled(fn_distributions, tuning_mode="first_use", fallback="strict", dynamic=False)
outs_s = fn_s(x, xi)
assert len(outs_s) == 9

# 2. Explicit align_random_eager remains UnsupportedPolicyContract in strict and graceful modes.
for fb_mode in ("strict", "graceful"):
    with inductor_config.patch({"align_random_eager": True}):
        torch._dynamo.reset()
        try:
            compiled(lambda t: torch.rand_like(t), fallback=fb_mode)(x[:16])
            raise AssertionError("align_random_eager should have failed")
        except Exception as exc:
            inner = getattr(exc, "inner_exception", exc)
            assert isinstance(inner, UnsupportedPolicyContract), type(inner)

# 3. Oversized extent (>= 2^31) still rejected without compiling for randn and randint64.
torch.cuda.init()
with FakeTensorMode():
    fake_f = torch.empty(1 << 31, device="cuda", dtype=torch.float32)
    fake_i = torch.empty(1 << 31, device="cuda", dtype=torch.int64)
    for label, fn, inp in [
        ("randn", lambda t: torch.randn_like(t), fake_f),
        ("randint64", lambda t: torch.randint_like(t, 0, 10), fake_i),
    ]:
        before = kernels.COMPILER_INVOCATIONS
        try:
            compiled(fn)(inp)
            raise AssertionError(f"{label} 2^31 should have been rejected")
        except Exception as exc:
            assert "unsupported RNG physical extent" in str(exc), str(exc)
            assert kernels.COMPILER_INVOCATIONS == before

# 4. rng_policy="aten_extern" stays on ATen extern for randn and randint.
rec_ext = FallbackRecorder()
fn_ext = compiled(
    lambda t: torch.randn_like(t) + torch.randint_like(t, 0, 5),
    policy="aten_extern",
    fallback="graceful",
    provenance=rec_ext,
)
_ = fn_ext(x[:64])
ext_cats = [ev.category for ev in rec_ext.accepted_events()]
assert "inductor_extern" in ext_cats and "node_fallback" not in ext_cats

print(json.dumps({
    "ok": True,
    "compiled_count": compiled_count,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
"""
    res = run(code, cache_dir)
    assert res["ok"] is True
    assert res["gil"] is False
    assert res["triton_loaded"] is False


def test_rng_same_domain_pointwise_fusion_safety(cache_dir):
    """Verify safe same-domain RNG fusion (no duplicate replay) and refusal across reductions/non-linear consumers."""
    code = """
# 1. Dual output sharing one RNG draw: both outputs must see the exact same Philox draw.
def fn_shared_draw(x):
    r = torch.rand_like(x)
    return r, r * 3.0 + x

x = torch.linspace(-1.0, 1.0, 257, device="cuda", dtype=torch.float32)
f_shared = compiled(fn_shared_draw, tuning_mode="first_use", dynamic=False)
torch.manual_seed(901)
st = torch.cuda.get_rng_state().clone()
r_out, y_out = f_shared(x)
seeds, exp_st = seeds_from_state(st, 1)
assert torch.equal(torch.cuda.get_rng_state(), exp_st)
ref_r = torch.tensor([philox.uniform(seeds[0], i) for i in range(257)], device="cuda", dtype=torch.float32)
assert torch.equal(r_out, ref_r)
# Fused r * 3.0 + x contracts via FMA (up to 1 ULP from unfused mul+add).
torch.testing.assert_close(y_out, ref_r * 3.0 + x, rtol=2e-7, atol=2e-7)

# 2a. Standalone cross-element non-linear consumer (flip) without reduction must not mis-fuse.
def fn_flip_only(x):
    r = torch.rand_like(x)
    return r + r.flip(0)

f_flip = compiled(fn_flip_only, tuning_mode="first_use", dynamic=False)
torch.manual_seed(903)
st_flip = torch.cuda.get_rng_state().clone()
y_flip_only = f_flip(x)
seeds_flip, exp_st_flip = seeds_from_state(st_flip, 1)
assert torch.equal(torch.cuda.get_rng_state(), exp_st_flip)
ref_flip = torch.tensor([philox.uniform(seeds_flip[0], i) for i in range(257)], device="cuda", dtype=torch.float32)
torch.testing.assert_close(y_flip_only, ref_flip + ref_flip.flip(0), rtol=0, atol=0)

# 2b. Cross-element non-linear consumer (flip) and reduction consumer (sum) keep exact single-draw semantics.
def fn_flip_and_sum(x):
    r = torch.rand_like(x)
    return r + r.flip(0), r.sum()

f_fs = compiled(fn_flip_and_sum, tuning_mode="first_use", dynamic=False)
torch.manual_seed(902)
st2 = torch.cuda.get_rng_state().clone()
y_flip, y_sum = f_fs(x)
seeds2, exp_st2 = seeds_from_state(st2, 1)
assert torch.equal(torch.cuda.get_rng_state(), exp_st2)
ref_r2 = torch.tensor([philox.uniform(seeds2[0], i) for i in range(257)], device="cuda", dtype=torch.float32)
torch.testing.assert_close(y_flip, ref_r2 + ref_r2.flip(0), rtol=0, atol=0)
torch.testing.assert_close(y_sum, ref_r2.sum(), rtol=1e-5, atol=1e-5)

# 3. Fused bf16 cast emits 1 generated kernel (not 2) with width=8 vectorization.
f_bf16 = compiled(lambda t: torch.rand_like(t), tuning_mode="first_use", dynamic=False)
xb = torch.empty(1024, device="cuda", dtype=torch.bfloat16)
_ = f_bf16(xb)
with trace.scoped():
    start = len(trace.EVENTS)
    _ = f_bf16(xb)
    launches = [e for e in list(trace.EVENTS)[start:] if e.get("event") == "launch"]
assert len(launches) == 1, f"expected 1 fused bf16 rand kernel, got {len(launches)}"

print(json.dumps({"ok": True, "launches": len(launches), "gil": sys._is_gil_enabled()}))
"""
    res = run(code, cache_dir)
    assert res == {"ok": True, "launches": 1, "gil": False}
