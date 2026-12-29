"""Online softmax reductions, fmax, and fmaximum: openspec online-softmax-reductions.

Covers the pinned post_grad overlay toggle, ops.fmaximum, fmax (NaN identity),
1-/2-operand online_softmax_reduce raw (max, sum) truth table across topologies
and split stages, forward + backward F.softmax / F.log_softmax across dtypes
and dynamic shapes, probability-mass & small-probability numerics, empty-tensor
graph vs empty-descriptor refusal, component-aware comparison, and graceful
fallback compatibility.
"""

import copy

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_overlay_prepare_softmax_online_toggle(tmp_path):
    """Overlay activates prepare_softmax_online when enabled and respects config.online_softmax=False."""
    code = """
import importlib.util, sys
from torch._inductor import config
from cubecl_torch.inductor import diagnostics
from cubecl_torch.runtime import trace

def capture_reductions(fn, x, *, online_softmax):
    torch._dynamo.reset()
    trace.EVENTS.clear()
    with config.patch(online_softmax=online_softmax), diagnostics.detailed_trace():
        compiled = torch.compile(fn, backend=ci.compile_backend)
        y = compiled(x)
        log = list(trace.EVENTS)
    rtypes = []
    kernel_count = 0
    for ev in log:
        if ev.get("event") == "kernel":
            kernel_count += 1
            for op in ev["descriptor"]["ops"]:
                if op.get("op") == "reduction":
                    rtypes.append(op["reduction_type"])
    return y, rtypes, kernel_count

out = {
    "triton_absent": importlib.util.find_spec("triton") is None,
    "gil_enabled": sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else None,
}
for name, fn, shape in [
    ("softmax_short", lambda x: torch.softmax(x, -1), (16, 128)),
    ("softmax_stream", lambda x: torch.softmax(x, -1), (16, 2048)),
    ("softmax_split", lambda x: torch.softmax(x, -1), (4, 65539)),
    ("log_softmax_stream", lambda x: torch.log_softmax(x, -1), (16, 2048)),
]:
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    y_on, rt_on, kc_on = capture_reductions(fn, x, online_softmax=True)
    y_off, rt_off, kc_off = capture_reductions(fn, x, online_softmax=False)
    ref = fn(x.double()).float()
    out[name] = {
        "rt_on": rt_on,
        "kc_on": kc_on,
        "rt_off": rt_off,
        "kc_off": kc_off,
        "ok_on": bool(torch.allclose(y_on, ref, rtol=1e-5, atol=1e-6)),
        "ok_off": bool(torch.allclose(y_off, ref, rtol=1e-5, atol=1e-6)),
    }
print(json.dumps(out))
"""
    res = run_python(code, tmp_path)
    assert res["triton_absent"] is True
    if res["gil_enabled"] is not None:
        assert res["gil_enabled"] is False
    # Persistent short row lowers through prepare_softmax_twopass_fallback (fmax + sum).
    assert "fmax" in res["softmax_short"]["rt_on"]
    assert "online_softmax_reduce" not in res["softmax_short"]["rt_off"]
    assert "fmax" not in res["softmax_short"]["rt_off"]
    assert res["softmax_short"]["ok_on"] and res["softmax_short"]["ok_off"]
    # Streaming and split rows use coupled online_softmax_reduce when enabled,
    # and max + sum when disabled (split drops from 5 kernels to 3!).
    for name in ("softmax_stream", "softmax_split", "log_softmax_stream"):
        assert "online_softmax_reduce" in res[name]["rt_on"], (name, res[name])
        assert "online_softmax_reduce" not in res[name]["rt_off"], (name, res[name])
        assert "max" in res[name]["rt_off"], (name, res[name])
        assert res[name]["ok_on"] and res[name]["ok_off"], (name, res[name])
    assert res["softmax_split"]["kc_on"] < res["softmax_split"]["kc_off"]


def test_fmaximum_and_fmax_semantics(tmp_path):
    """Pointwise ops.fmaximum and fmax reduction across f32/f64/f16/bf16 and ragged all-NaN rows."""
    code = (
        f"CACHE_DIR = {str(tmp_path)!r}\n"
        + """
import math
from pathlib import Path
from cubecl_torch.compiler import build as compiler_build, plan
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LoadedKernel

cache = ArtifactCache(Path(CACHE_DIR) / "fmax_cache")
out = {}

# 1. Direct pointwise schema-4 descriptor exercising ops.fmaximum on f32/f64/f16/bf16.
for name, dt in [("f32", torch.float32), ("f64", torch.float64), ("f16", torch.float16), ("bf16", torch.bfloat16)]:
    dname = str(dt).removeprefix("torch.")
    comp = "float64" if dt == torch.float64 else "float32"
    ops = [
        {
        "id": "a0", "op": "load", "args": [], "buffer": 0, "dtype": dname, "semantic_dtype": dname, "index": {
            "op": "linear"}},
        {
        "id": "b0", "op": "load", "args": [], "buffer": 1, "dtype": dname, "semantic_dtype": dname, "index": {
            "op": "linear"}},
    ]
    a_id, b_id = "a0", "b0"
    if comp != dname:
        ops.append({
        "id": "ac", "op": "cast", "args": ["a0"], "dtype": comp, "semantic_dtype": dname})
        ops.append({
        "id": "bc", "op": "cast", "args": ["b0"], "dtype": comp, "semantic_dtype": dname})
        a_id, b_id = "ac", "bc"
    ops.append({
        "id": "r", "op": "fmaximum", "args": [a_id, b_id], "dtype": comp, "semantic_dtype": dname})
    r_id = "r"
    if comp != dname:
        ops.append({
        "id": "rc", "op": "cast", "args": ["r"], "dtype": dname, "semantic_dtype": dname})
        r_id = "rc"
    ops.append({
        "op": "store", "args": [r_id], "buffer": 2, "dtype": dname, "semantic_dtype": dname, "index": {
            "op": "linear"}})
    n = 10
    desc = {
        "schema": 4, "index_dtype": "int64",
        "numel": {"op": "constant", "value": n},
        "effects": {"rng": None, "mutation": False},
        "scalars": [],
        "buffers": [
            {"access": "read", "dtype": dname, "size": [{"op": "constant", "value": n}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
            {"access": "read", "dtype": dname, "size": [{"op": "constant", "value": n}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
            {"access": "write", "dtype": dname, "size": [{"op": "constant", "value": n}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        ],
        "ops": ops,
    }
    kernel = LoadedKernel(compiler_build.compile_descriptor(desc, plan.PhysicalCandidate("scalar_pointwise_baseline").to_dict(), 0, cache=cache).artifact)
    a = torch.tensor([float("nan"), 2.0, float("nan"), -0.0, -0.0, 0.0, float("-inf"), float("inf"), float("inf"), 1.0], device="cuda", dtype=dt)
    b = torch.tensor([3.0, float("nan"), float("nan"), -0.0, 0.0, -0.0, float("nan"), float("nan"), -1.0, 2.0], device="cuda", dtype=dt)
    y = torch.empty_like(a)
    kernel((), a, b, y)
    vals = [float(v) for v in y.cpu()]
    ok = (
        vals[0] == 3.0
        and vals[1] == 2.0
        and math.isnan(vals[2])
        and vals[3] == 0.0 and math.copysign(1.0, vals[3]) < 0
        and vals[4] == 0.0 and math.copysign(1.0, vals[4]) > 0
        and vals[5] == 0.0 and math.copysign(1.0, vals[5]) > 0
        and vals[6] == float("-inf")
        and vals[7] == float("inf")
        and vals[8] == float("inf")
        and vals[9] == 2.0
    )
    out[f"fmaximum_{name}"] = ok

# 2. Direct fmax reduction schema-3 across D = 1, 8, 13, 37, 128 on f32/f64/f16/bf16.
for name, dt in [("f32", torch.float32), ("f64", torch.float64), ("f16", torch.float16), ("bf16", torch.bfloat16)]:
    dname = str(dt).removeprefix("torch.")
    acc = "float64" if dt == torch.float64 else "float32"
    for cols in (1, 8, 13, 37, 128):
        rows = 6
        x = torch.zeros((rows, cols), device="cuda", dtype=dt)
        x[0].fill_(float("nan"))                  # all NaN -> NaN (even on ragged D=13, 37!)
        x[1].fill_(2.5); x[1, 0] = float("nan")   # one NaN + finite -> 2.5 (if cols>1) else NaN
        x[2].fill_(float("-inf"))                 # all -inf -> -inf
        x[3].fill_(-0.0)                          # all -0.0 -> -0.0 bit-exact
        x[4].fill_(-0.0); x[4, cols - 1] = 0.0    # mixed +-0.0 -> +0.0
        x[5] = torch.arange(cols, device="cuda", dtype=dt) - 5.0
        ops = [
            {"id": "x0", "op": "load", "args": [], "buffer": 0, "dtype": dname, "semantic_dtype": dname, "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": cols}]}, {"op": "reduction"}]}},
        ]
        x_in = "x0"
        if acc != dname:
            ops.append({"id": "xc", "op": "cast", "args": ["x0"], "dtype": acc, "semantic_dtype": dname})
            x_in = "xc"
        ops.append({"id": "m", "op": "reduction", "reduction_type": "fmax", "args": [x_in], "dtype": acc, "semantic_dtype": dname, "source_dtype": dname, "accumulator_dtype": acc})
        m_out = "m"
        if acc != dname:
            ops.append({"id": "mc", "op": "cast", "args": ["m"], "dtype": dname, "semantic_dtype": dname})
            m_out = "mc"
        ops.append({"op": "store", "args": [m_out], "buffer": 1, "dtype": dname, "semantic_dtype": dname, "index": {"op": "linear"}, "iteration_scope": "outer"})
        desc = {
            "schema": 3, "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "scalars": [],
            "buffers": [
                {"access": "read", "dtype": dname, "size": [{"op": "constant", "value": rows}, {"op": "constant", "value": cols}], "stride": [{"op": "constant", "value": cols}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
                {"access": "write", "dtype": dname, "size": [{"op": "constant", "value": rows}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
            ],
            "ops": ops,
        }
        kernel = LoadedKernel(compiler_build.compile_descriptor(desc, plan.PhysicalCandidate("plane_shared", workgroup=(128, 1, 1), plane_width=32).to_dict(), 0, cache=cache).artifact)
        y = torch.empty((rows,), device="cuda", dtype=dt)
        kernel((), x, y)
        vals = [float(v) for v in y.cpu()]
        ok = (
            math.isnan(vals[0])
            and (math.isnan(vals[1]) if cols == 1 else vals[1] == 2.5)
            and vals[2] == float("-inf")
            and vals[3] == 0.0 and math.copysign(1.0, vals[3]) < 0
            and vals[4] == 0.0 and math.copysign(1.0, vals[4]) > 0
            and vals[5] == float(cols - 1 - 5.0)
        )
        out[f"fmax_{name}_{cols}"] = ok

print(json.dumps(out))
"""
    )
    res = run_python(code, tmp_path)
    assert all(res.values()), {k: v for k, v in res.items() if not v}


def test_prepare_softmax_online_truth_table(tmp_path):
    """Raw (max, sum) truth table via inductor_prims.prepare_softmax_online across D=1..65539 and dim=0."""
    code = """
import math
from torch._inductor.inductor_prims import prepare_softmax_online

def check_rows(m_t, s_t, cols, *, is_twopass):
    m = [float(v) for v in m_t.reshape(-1).cpu()]
    s = [float(v) for v in s_t.reshape(-1).cpu()]
    causal_n = sum(1 for c in range(cols) if c % 3 == 0)
    # Row 0: finite constant 1.5 -> (1.5, cols)
    assert m[0] == 1.5 and abs(s[0] - cols) <= max(1e-3, 1e-4 * cols), (cols, m[0], s[0])
    # Row 1: all NaN -> (NaN, NaN)
    assert math.isnan(m[1]) and math.isnan(s[1]), (cols, m[1], s[1])
    # Row 2: single NaN at index 0 -> (NaN, NaN) on online_softmax_reduce;
    # on two-pass persistent fmax + sum, fmax ignores NaN if cols>1 while sum is still NaN!
    if is_twopass and cols > 1:
        assert m[2] == 1.0 and math.isnan(s[2]), (cols, m[2], s[2])
    else:
        assert math.isnan(m[2]) and math.isnan(s[2]), (cols, m[2], s[2])
    # Row 3: +inf + finite -> (+inf, NaN)
    assert m[3] == float("inf") and math.isnan(s[3]), (cols, m[3], s[3])
    # Row 4: +inf + -inf -> (+inf, NaN)
    assert m[4] == float("inf") and math.isnan(s[4]), (cols, m[4], s[4])
    # Row 5: all -inf -> (-inf, cols) on online_softmax_reduce; on two-pass fmax + sum,
    # exp(-inf - (-inf)) = exp(NaN) = NaN (exact Triton prepare_softmax_twopass_fallback semantics!).
    if is_twopass:
        assert m[5] == float("-inf") and math.isnan(s[5]), (cols, m[5], s[5])
    else:
        assert m[5] == float("-inf") and s[5] == float(cols), (cols, m[5], s[5])
    # Row 6: causal -inf + finite 2.0 -> (2.0, causal_n)
    assert m[6] == 2.0 and abs(s[6] - causal_n) <= max(1e-3, 1e-4 * causal_n), (cols, m[6], s[6])
    # Row 7: all -0.0 -> (-0.0, cols) bit-exact
    assert m[7] == 0.0 and math.copysign(1.0, m[7]) < 0 and s[7] == float(cols), (cols, m[7], s[7])
    # Row 8: mixed -0.0 and +0.0 -> (+0.0, cols) bit-exact
    assert m[8] == 0.0 and math.copysign(1.0, m[8]) > 0 and s[8] == float(cols), (cols, m[8], s[8])
    # Row 9: all +inf -> (+inf, NaN)
    assert m[9] == float("inf") and math.isnan(s[9]), (cols, m[9], s[9])

def make_table(cols, dt):
    x = torch.empty((10, cols), device="cuda", dtype=dt)
    x[0].fill_(1.5)
    x[1].fill_(float("nan"))
    x[2].fill_(1.0); x[2, 0] = float("nan")
    x[3].fill_(-1.0); x[3, 0] = float("inf")
    x[4].fill_(float("-inf")); x[4, 0] = float("inf")
    x[5].fill_(float("-inf"))
    x[6].fill_(float("-inf")); x[6, ::3] = 2.0
    x[7].fill_(-0.0)
    x[8].fill_(-0.0); x[8, cols - 1] = 0.0
    x[9].fill_(float("inf"))
    return x

out = {}
for dt_name, dt in [("f32", torch.float32), ("f64", torch.float64)]:
    for cols in (1, 8, 13, 128, 2048, 2049, 65539):
        torch._dynamo.reset()
        x = make_table(cols, dt)
        fn = torch.compile(lambda t: prepare_softmax_online(t, -1), backend=ci.compile_backend)
        m, s = fn(x)
        # D < 8 lowers via Inductor's unrolled amax + exp + sum; persistent rows
        # (8 <= D <= 1024) lower via prepare_softmax_twopass_fallback (fmax + sum).
        is_twopass = 8 <= cols <= 1024
        if cols < 8:
            assert m[0].item() == 1.5 and abs(s[0].item() - cols) <= 1e-4
            assert math.isnan(m[1].item()) and math.isnan(s[1].item())
            assert m[5].item() == float("-inf") and math.isnan(s[5].item())
            assert m[9].item() == float("inf") and math.isnan(s[9].item())
        else:
            check_rows(m, s, cols, is_twopass=is_twopass)
        out[f"{dt_name}_{cols}"] = True

# Strided column reduction (dim=0): 128x9 transposed input -> non-persistent online_softmax_reduce!
torch._dynamo.reset()
x_col = make_table(128, torch.float32).t().contiguous()
fn_col = torch.compile(lambda t: prepare_softmax_online(t, 0), backend=ci.compile_backend)
mc, sc = fn_col(x_col)
check_rows(mc, sc, 128, is_twopass=False)
out["f32_col_128"] = True

# Strided column streaming (dim=0, D=2048) -> coupled online_softmax_reduce on native path!
torch._dynamo.reset()
x_col2 = make_table(2048, torch.float32).t().contiguous()
fn_col2 = torch.compile(lambda t: prepare_softmax_online(t, 0), backend=ci.compile_backend)
mc2, sc2 = fn_col2(x_col2)
check_rows(mc2, sc2, 2048, is_twopass=False)
out["f32_col_2048"] = True

print(json.dumps(out))
"""
    res = run_python(code, tmp_path)
    assert all(res.values()), res


def test_softmax_and_log_softmax_fwd_bwd_and_numerics(tmp_path):
    """Forward & backward softmax/log_softmax across dtypes, topologies, dynamic shapes, and small probs."""
    code = """
import torch.nn.functional as F

out = {}

# 1. Forward + backward across dtypes & shapes (persistent, ragged, streaming, split, strided dim=0).
cases = [
    ("f32_short_ragged", (16, 13), -1, torch.float32, 1e-5, 1e-6),
    ("f32_short", (16, 128), -1, torch.float32, 1e-5, 1e-6),
    ("f32_stream", (32, 2048), -1, torch.float32, 1e-5, 1e-6),
    ("f32_stream_ragged", (16, 2049), -1, torch.float32, 1e-5, 1e-6),
    ("f32_split_even", (4, 131072), -1, torch.float32, 1e-5, 1e-6),
    ("f32_split_ragged", (4, 65539), -1, torch.float32, 1e-5, 1e-6),
    ("f32_col", (128, 64), 0, torch.float32, 1e-5, 1e-6),
    ("f64_stream", (16, 2048), -1, torch.float64, 1e-12, 1e-12),
    ("f16_stream", (16, 2048), -1, torch.float16, 2e-3, 1e-3),
    ("bf16_stream", (16, 2048), -1, torch.bfloat16, 2e-2, 1e-2),
    ("bf16_split", (4, 65539), -1, torch.bfloat16, 2e-2, 1e-2),
]

for label, shape, dim, dt, rtol, atol in cases:
    g = torch.Generator(device="cuda").manual_seed(42)
    x0 = torch.randn(shape, device="cuda", dtype=dt, generator=g) * 3.0
    grad_out = torch.randn(shape, device="cuda", dtype=dt, generator=g)
    for op_name, fn in [("softmax", F.softmax), ("log_softmax", F.log_softmax)]:
        torch._dynamo.reset()
        xc = x0.detach().clone().requires_grad_(True)
        compiled = torch.compile(lambda t: fn(t, dim=dim), backend=ci.compile_backend)
        yc = compiled(xc)
        yc.backward(grad_out)

        xr = x0.detach().double().requires_grad_(True)
        yr = fn(xr, dim=dim)
        yr.backward(grad_out.double())

        xe = x0.detach().clone().requires_grad_(True)
        ye = fn(xe, dim=dim)
        ye.backward(grad_out)

        # Verify against independent float64 reference; for bf16 log_softmax over
        # huge vocabularies where outputs reach ~-20 (1 bf16 ULP ~ 0.125), also
        # assert tight parity with eager CUDA.
        op_atol = max(atol, 0.15) if (dt == torch.bfloat16 and op_name == "log_softmax") else atol
        fwd_ok = bool(torch.allclose(yc.double(), yr, rtol=rtol, atol=op_atol))
        bwd_ok = bool(torch.allclose(xc.grad.double(), xr.grad, rtol=rtol, atol=op_atol))
        if dt == torch.bfloat16 and op_name == "log_softmax":
            fwd_ok = fwd_ok and bool(torch.allclose(yc, ye, rtol=rtol, atol=atol))
            bwd_ok = bwd_ok and bool(torch.allclose(xc.grad, xe.grad, rtol=rtol, atol=atol))
        mass_ok = True
        if op_name == "softmax":
            mass = yc.double().sum(dim=dim)
            mass_tol = 1e-5 if dt == torch.float32 else (1e-12 if dt == torch.float64 else (5e-3 if dt == torch.float16 else 5e-2))
            mass_ok = bool((mass - 1.0).abs().max().item() <= mass_tol)
        out[f"{label}_{op_name}"] = fwd_ok and bwd_ok and mass_ok

# 2. Causal -inf, all -inf, +inf, NaN, signed-zero edge cases on F.softmax and F.log_softmax.
for cols in (1, 13, 2049, 65539):
    x = torch.randn((6, cols), device="cuda", dtype=torch.float32)
    if cols > 1:
        x[0, cols // 2:] = float("-inf")    # causal mask
    x[1].fill_(float("-inf"))           # all -inf -> NaN
    x[2, 3 % cols] = float("inf")       # +inf -> NaN
    x[3, 5 % cols] = float("nan")       # NaN -> NaN
    x[4].fill_(-0.0)                    # all -0.0 -> uniform 1/cols
    x[5].fill_(-0.0); x[5, 0] = 0.0     # mixed +-0.0 -> uniform 1/cols
    torch._dynamo.reset()
    ys = torch.compile(lambda t: F.softmax(t, dim=-1), backend=ci.compile_backend)(x)
    yl = torch.compile(lambda t: F.log_softmax(t, dim=-1), backend=ci.compile_backend)(x)
    rs = F.softmax(x, dim=-1)
    rl = F.log_softmax(x, dim=-1)
    causal_zero_ok = True if cols == 1 else bool((ys[0, cols // 2:] == 0.0).all().item())
    causal_mass_ok = bool(abs(ys[0].double().sum().item() - 1.0) < 1e-5)
    out[f"special_softmax_{cols}"] = (
        bool(torch.allclose(ys, rs, rtol=1e-5, atol=1e-6, equal_nan=True))
        and bool(torch.allclose(yl, rl, rtol=1e-5, atol=1e-6, equal_nan=True))
        and causal_zero_ok
        and causal_mass_ok
    )

# 3. Wide logit spread preserving small nonzero probabilities (~2e-9 in f32, ~1e-30 in f64).
for name, dt, spread, rtol in [("f32", torch.float32, 20.0, 1e-5), ("f64", torch.float64, 70.0, 1e-12)]:
    torch._dynamo.reset()
    x = torch.linspace(0.0, -spread, 2048, device="cuda", dtype=dt).unsqueeze(0).repeat(4, 1)
    y = torch.compile(lambda t: F.softmax(t, dim=-1), backend=ci.compile_backend)(x)
    ref = F.softmax(x.double(), dim=-1)
    rel_err = ((y.double() - ref).abs() / ref.clamp_min(1e-300)).max().item()
    out[f"small_prob_{name}"] = bool(y.min().item() > 0.0 and rel_err < rtol)

# 4. Dynamic shapes transitioning across persistent (128) -> streaming (2048) -> wide (4096) -> split (65539).
for op_name, fn in [("softmax", F.softmax), ("log_softmax", F.log_softmax)]:
    torch._dynamo.reset()
    dyn_fn = torch.compile(lambda t: fn(t, dim=-1), backend=ci.compile_backend, dynamic=True)
    dyn_ok = True
    for cols in (128, 2048, 4096, 65539):
        x = torch.randn((4, cols), device="cuda", dtype=torch.float32)
        y = dyn_fn(x)
        dyn_ok = dyn_ok and bool(torch.allclose(y, fn(x.double(), dim=-1).float(), rtol=1e-5, atol=1e-5))
    out[f"dynamic_transitions_{op_name}"] = dyn_ok

print(json.dumps(out))
"""
    res = run_python(code, tmp_path)
    assert all(res.values()), {k: v for k, v in res.items() if not v}


def test_empty_malformed_and_component_aware_compare(tmp_path):
    """Empty-tensor graph succeeds, empty descriptor refused, component-aware compare, graceful fallback."""
    from cubecl_torch.compiler import binding, plan
    from cubecl_torch.compiler import build as compiler_build
    from cubecl_torch.inductor import (
        admission,
        bridge_legality,
        compare,
        reduction_predicates,
    )
    from cubecl_torch.runtime.cache import ArtifactCache
    from cubecl_torch.runtime.launch import LoadedKernel

    # 1. Component-aware comparison: exact max vs non-negative sum vs consumer (no coarse sum guard).
    os_desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": 4},
        "outer": {"op": "constant", "value": 4},
        "reduction_extent": {"op": "constant", "value": 64},
        "scalars": [],
        "buffers": [
            {
                "access": "read",
                "dtype": "float32",
                "size": [
                    {"op": "constant", "value": 4},
                    {"op": "constant", "value": 64},
                ],
                "stride": [
                    {"op": "constant", "value": 64},
                    {"op": "constant", "value": 1},
                ],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "write",
                "dtype": "float32",
                "size": [{"op": "constant", "value": 4}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "write",
                "dtype": "float32",
                "size": [{"op": "constant", "value": 4}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0},
            },
        ],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {
                    "op": "add",
                    "args": [
                        {
                            "op": "mul",
                            "args": [{"op": "linear"}, {"op": "constant", "value": 64}],
                        },
                        {"op": "reduction"},
                    ],
                },
            },
            {
                "id": "os",
                "op": "reduction",
                "reduction_type": "online_softmax_reduce",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "id": "om",
                "op": "reduction_component",
                "args": ["os"],
                "index": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "osum",
                "op": "reduction_component",
                "args": ["os"],
                "index": 1,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "args": ["om"],
                "buffer": 1,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "args": ["osum"],
                "buffer": 2,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }
    max_sem = compare.output_semantic(os_desc, 1)
    sum_sem = compare.output_semantic(os_desc, 2)
    assert reduction_predicates.direct_online_softmax_max_output(max_sem)
    assert not reduction_predicates.direct_online_softmax_sum_output(max_sem)
    assert reduction_predicates.direct_online_softmax_sum_output(sum_sem)
    assert not reduction_predicates.direct_online_softmax_max_output(sum_sem)

    # Max component must be bit-exact: 1-ULP perturbation is rejected!
    ref_m = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    bad_m = torch.tensor([1.0, 2.0 + 1e-6, 3.0, 4.0], dtype=torch.float32)
    compare.compare(ref_m, ref_m, max_sem)
    with pytest.raises(AssertionError):
        compare.compare(bad_m, ref_m, max_sem)

    # Sum component uses elementwise tolerance (not coarse 2.0 + 0.01*max guard!):
    # 1.0 vs 1.05 alongside a 1e6 row MUST be rejected!
    ref_s = torch.tensor([1.0, 1e6, 2.0, 3.0], dtype=torch.float32)
    bad_s = torch.tensor([1.05, 1e6, 2.0, 3.0], dtype=torch.float32)
    with pytest.raises(AssertionError, match="online-softmax sum") as exc_s:
        compare.compare(bad_s, ref_s, sum_sem)
    assert (
        compare.exclusion(bad_s, ref_s, sum_sem, exc_s.value)["guard_version"]
        == compare.ONLINE_SOFTMAX_SUM_GUARD_VERSION
    )

    # Computed online_softmax consumer (e.g. softmax probabilities) also uses elementwise guard:
    # zeroing a small probability 1e-4 next to 1.0 MUST be rejected!
    cons_sem = copy.deepcopy(os_desc)
    cons_sem["buffers"] = [os_desc["buffers"][0], os_desc["buffers"][1]]
    cons_sem["ops"] = [
        os_desc["ops"][0],
        os_desc["ops"][1],
        os_desc["ops"][2],
        os_desc["ops"][3],
        {
            "id": "p",
            "op": "truediv",
            "args": ["om", "osum"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "op": "store",
            "args": ["p"],
            "buffer": 1,
            "dtype": "float32",
            "semantic_dtype": "float32",
            "index": {"op": "linear"},
            "iteration_scope": "outer",
        },
    ]
    ref_p = torch.tensor([1.0, 1e-4, 0.5, 0.25], dtype=torch.float32)
    bad_p = torch.tensor([1.0, 0.0, 0.5, 0.25], dtype=torch.float32)
    with pytest.raises(AssertionError, match="online-softmax consumer") as exc_p:
        compare.compare(bad_p, ref_p, cons_sem)
    assert (
        compare.exclusion(bad_p, ref_p, cons_sem, exc_p.value)["guard_version"]
        == compare.ONLINE_SOFTMAX_CONSUMER_GUARD_VERSION
    )

    # 1b. Persistent two-pass realization (fmax + sum(exp(x - vmax))) preserves
    # the same component-aware numerical contract without broadly reclassifying
    # unrelated sums.
    twopass_desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "constant", "value": 2},
        "outer": {"op": "constant", "value": 2},
        "reduction_extent": {"op": "constant", "value": 512},
        "scalars": [],
        "buffers": [
            {
                "access": "read",
                "dtype": "float32",
                "size": [
                    {"op": "constant", "value": 2},
                    {"op": "constant", "value": 512},
                ],
                "stride": [
                    {"op": "constant", "value": 512},
                    {"op": "constant", "value": 1},
                ],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "write",
                "dtype": "float32",
                "size": [{"op": "constant", "value": 2}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0},
            },
            {
                "access": "write",
                "dtype": "float32",
                "size": [{"op": "constant", "value": 2}],
                "stride": [{"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0},
            },
        ],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {
                    "op": "add",
                    "args": [
                        {
                            "op": "mul",
                            "args": [
                                {"op": "linear"},
                                {"op": "constant", "value": 512},
                            ],
                        },
                        {"op": "reduction"},
                    ],
                },
            },
            {
                "id": "vmax",
                "op": "reduction",
                "reduction_type": "fmax",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "id": "sub",
                "op": "sub",
                "args": ["x", "vmax"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "ex",
                "op": "exp",
                "args": ["sub"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "vsum",
                "op": "reduction",
                "reduction_type": "sum",
                "args": ["ex"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "op": "store",
                "args": ["vmax"],
                "buffer": 1,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "args": ["vsum"],
                "buffer": 2,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }
    tp_max_sem = compare.output_semantic(twopass_desc, 1)
    tp_sum_sem = compare.output_semantic(twopass_desc, 2)
    assert reduction_predicates.direct_exact_reduction_output(tp_max_sem)
    assert not reduction_predicates.direct_online_softmax_sum_output(tp_max_sem)
    assert reduction_predicates.direct_online_softmax_sum_output(tp_sum_sem)
    assert reduction_predicates.online_softmax_reduction(tp_sum_sem)

    # Focused F01 regression check: [512, 1] vs [512, 1.005] would pass FP32
    # global-magnitude sum_guard (0.005 <= 2e-5 + 2e-5*512 = 0.01026), so the
    # persistent normalization sum MUST reject it under the elementwise guard.
    ref_tp_s = torch.tensor([512.0, 1.0], dtype=torch.float32)
    bad_tp_s = torch.tensor([512.0, 1.005], dtype=torch.float32)
    with pytest.raises(AssertionError, match="online-softmax sum") as exc_tp_s:
        compare.compare(bad_tp_s, ref_tp_s, tp_sum_sem)
    assert (
        compare.exclusion(bad_tp_s, ref_tp_s, tp_sum_sem, exc_tp_s.value)[
            "guard_version"
        ]
        == compare.ONLINE_SOFTMAX_SUM_GUARD_VERSION
    )

    # Persistent two-pass consumer (e.g. softmax output exp(x - vmax) / vsum)
    # also stays on ONLINE_SOFTMAX_CONSUMER_GUARD_VERSION.
    tp_cons_sem = copy.deepcopy(twopass_desc)
    tp_cons_sem["buffers"] = [twopass_desc["buffers"][0], twopass_desc["buffers"][1]]
    tp_cons_sem["ops"] = [
        *twopass_desc["ops"][:5],
        {
            "id": "prob",
            "op": "truediv",
            "args": ["ex", "vsum"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "op": "store",
            "args": ["prob"],
            "buffer": 1,
            "dtype": "float32",
            "semantic_dtype": "float32",
            "index": {"op": "linear"},
            "iteration_scope": "outer",
        },
    ]
    assert not reduction_predicates.direct_online_softmax_sum_output(tp_cons_sem)
    assert reduction_predicates.online_softmax_reduction(tp_cons_sem)
    with pytest.raises(AssertionError, match="online-softmax consumer") as exc_tp_p:
        compare.compare(bad_p, ref_p, tp_cons_sem)
    assert (
        compare.exclusion(bad_p, ref_p, tp_cons_sem, exc_tp_p.value)["guard_version"]
        == compare.ONLINE_SOFTMAX_CONSUMER_GUARD_VERSION
    )

    # Negative controls: unrelated sums (ordinary sum, sum(exp(x)), and
    # non-fmax max -> sub -> exp -> sum) must NOT be reclassified.
    plain_sum_sem = copy.deepcopy(tp_sum_sem)
    plain_sum_sem["ops"] = [
        twopass_desc["ops"][0],
        {
            "id": "s",
            "op": "reduction",
            "reduction_type": "sum",
            "args": ["x"],
            "dtype": "float32",
            "semantic_dtype": "float32",
            "source_dtype": "float32",
            "accumulator_dtype": "float32",
        },
        {
            "op": "store",
            "args": ["s"],
            "buffer": 2,
            "dtype": "float32",
            "semantic_dtype": "float32",
            "index": {"op": "linear"},
            "iteration_scope": "outer",
        },
    ]
    assert not reduction_predicates.direct_online_softmax_sum_output(plain_sum_sem)
    assert not reduction_predicates.online_softmax_reduction(plain_sum_sem)
    compare.compare(bad_tp_s, ref_tp_s, plain_sum_sem)

    max_sum_sem = copy.deepcopy(tp_sum_sem)
    max_sum_sem["ops"][1]["reduction_type"] = "max"
    assert not reduction_predicates.direct_online_softmax_sum_output(max_sum_sem)
    assert not reduction_predicates.online_softmax_reduction(max_sum_sem)
    compare.compare(bad_tp_s, ref_tp_s, max_sum_sem)

    exp_sum_sem = copy.deepcopy(tp_sum_sem)
    exp_sum_sem["ops"] = [
        twopass_desc["ops"][0],
        {
            "id": "ex",
            "op": "exp",
            "args": ["x"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "vsum",
            "op": "reduction",
            "reduction_type": "sum",
            "args": ["ex"],
            "dtype": "float32",
            "semantic_dtype": "float32",
            "source_dtype": "float32",
            "accumulator_dtype": "float32",
        },
        twopass_desc["ops"][6],
    ]
    assert not reduction_predicates.direct_online_softmax_sum_output(exp_sum_sem)
    assert not reduction_predicates.online_softmax_reduction(exp_sum_sem)
    compare.compare(bad_tp_s, ref_tp_s, exp_sum_sem)

    # 2. Malformed descriptors & ops.fmaximum non-float dtypes refused across admission & bridge_legality.
    assert admission.OP_RULES["fmaximum"][0] == admission.FLOATS
    for bad_dt in (torch.int32, torch.int64, torch.bool, torch.float8_e4m3fn):
        assert bad_dt not in admission.OP_RULES["fmaximum"][0]
    assert not admission.reduction_supported(torch.int32, torch.int32, "fmax")
    assert not admission.reduction_supported(
        torch.int32, torch.int32, "online_softmax_reduce"
    )
    assert not admission.reduction_supported(
        torch.float16, torch.float16, "online_softmax_reduce"
    )
    assert not admission.reduction_supported(
        torch.float32, torch.float32, "online_softmax_reduce", [torch.float32] * 3
    )
    lay = {
        "x": {
            "outer": {"dims": [4], "strides": [64]},
            "reduction": {"dims": [64], "strides": [1]},
        }
    }
    bad_arity = copy.deepcopy(os_desc)
    bad_arity["ops"][1]["args"] = ["x", "x", "x"]
    assert "takes 1 or 2 operand(s)" in bridge_legality.composed_reduce_reason(
        bad_arity, lay
    )
    bad_comp_idx = copy.deepcopy(os_desc)
    bad_comp_idx["ops"][3]["index"] = 2
    assert "out of range" in bridge_legality.composed_reduce_reason(bad_comp_idx, lay)
    bad_comp_dt = copy.deepcopy(os_desc)
    bad_comp_dt["ops"][3]["dtype"] = "float64"
    assert "reduction_component dtype" in bridge_legality.composed_reduce_reason(
        bad_comp_dt, lay
    )
    bad_acc = copy.deepcopy(os_desc)
    bad_acc["ops"][1]["accumulator_dtype"] = "int32"
    bad_acc["ops"][1]["dtype"] = "int32"
    assert "float32/float64" in bridge_legality.composed_reduce_reason(bad_acc, lay)
    bad_src = copy.deepcopy(os_desc)
    bad_src["ops"][1]["source_dtype"] = "int32"
    assert "float32/float64" in bridge_legality.composed_reduce_reason(bad_src, lay)

    # 3. Runtime empty-descriptor refusal for fmax and online_softmax_reduce vs valid empty-tensor graph.
    for rtype in ("fmax", "online_softmax_reduce"):
        assert rtype in binding.NON_EMPTY_REDUCTION_TYPES
        dyn_desc = {
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": 4},
            "outer": {"op": "constant", "value": 4},
            "reduction_extent": {"op": "scalar", "slot": 0},
            "scalars": [{"id": 0, "dtype": "int64", "positive": False}],
            "buffers": [
                {
                    "access": "read",
                    "dtype": "float32",
                    "size": [
                        {"op": "constant", "value": 4},
                        {"op": "scalar", "slot": 0},
                    ],
                    "stride": [
                        {"op": "scalar", "slot": 0},
                        {"op": "constant", "value": 1},
                    ],
                    "offset": {"op": "constant", "value": 0},
                },
                {
                    "access": "write",
                    "dtype": "float32",
                    "size": [{"op": "constant", "value": 4}],
                    "stride": [{"op": "constant", "value": 1}],
                    "offset": {"op": "constant", "value": 0},
                },
            ],
            "ops": [
                {
                    "id": "x",
                    "op": "load",
                    "args": [],
                    "buffer": 0,
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "index": {
                        "op": "add",
                        "args": [
                            {
                                "op": "mul",
                                "args": [{"op": "linear"}, {"op": "scalar", "slot": 0}],
                            },
                            {"op": "reduction"},
                        ],
                    },
                },
                {
                    "id": "r",
                    "op": "reduction",
                    "reduction_type": rtype,
                    "args": ["x"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "source_dtype": "float32",
                    "accumulator_dtype": "float32",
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
        k = LoadedKernel(
            compiler_build.compile_descriptor(
                dyn_desc,
                plan.PhysicalCandidate(
                    "plane_shared", workgroup=(128, 1, 1), plane_width=32
                ).to_dict(),
                0,
                cache=ArtifactCache(tmp_path / f"empty_{rtype}"),
            ).artifact
        )

        with pytest.raises(Exception, match="empty reduction"):
            k(
                (0,),
                torch.empty((4, 0), device="cuda", dtype=torch.float32),
                torch.empty((4,), device="cuda", dtype=torch.float32),
            )

    # 4. Graph-level empty-tensor softmax/log_softmax and graceful fallback with unsupported op.
    code = """
import torch.nn.functional as F

empty = torch.empty((4, 0), device="cuda", dtype=torch.float32)
torch._dynamo.reset()
ys = torch.compile(lambda t: F.softmax(t, dim=-1), backend=ci.compile_backend)(empty)
torch._dynamo.reset()
yl = torch.compile(lambda t: F.log_softmax(t, dim=-1), backend=ci.compile_backend)(empty)

# Graceful fallback compatibility: softmax + unsupported sort in one graph.
x = torch.randn((8, 64), device="cuda", dtype=torch.float32)
torch._dynamo.reset()
def mixed(t):
    p = F.softmax(t, dim=-1)
    return torch.sort(p, dim=-1).values
ym = torch.compile(mixed, backend=ci.compile_backend)(x)
rm = mixed(x)
print(json.dumps({
    "empty_softmax_shape": list(ys.shape),
    "empty_log_softmax_shape": list(yl.shape),
    "mixed_ok": bool(torch.allclose(ym, rm, rtol=1e-5, atol=1e-6)),
}))
"""
    res = run_python(code, tmp_path)
    assert res == {
        "empty_softmax_shape": [4, 0],
        "empty_log_softmax_shape": [4, 0],
        "mixed_ok": True,
    }, res
