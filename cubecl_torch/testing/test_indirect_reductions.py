"""Qualification tests for bounds-checked indirect indexing inside reductions
and masked subblocks (bead pytortch-backend-experiments-4z8.25).

Uses subprocess isolation via ``cubecl_torch.testing.fixtures.run_python`` so
the Inductor overlay is installed cleanly before ``torch._inductor`` is imported,
safe under ``pytest -n 4`` xdist workers.
"""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("indirect-reductions-cache")


HELPERS = """
import functools
import json
import sys
import torch
import torch.nn.functional as F
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor import diagnostics, kernels, legality, tuning
from cubecl_torch.inductor.fallback import FallbackRecorder

torch._dynamo.config.recompile_limit = 128

def pick_device():
    for idx in range(torch.cuda.device_count()):
        if "3080" in torch.cuda.get_device_name(idx):
            return torch.device(f"cuda:{idx}")
    return torch.device("cuda:0")

DEVICE = pick_device()

def compile_strict(fn, *, tuning_policy="first_use", dynamic=False):
    return torch.compile(
        fn,
        backend=functools.partial(
            ci.compile_backend,
            fallback="strict",
            tuning=tuning_policy,
        ),
        fullgraph=True,
        dynamic=dynamic,
    )
"""


def run(code: str, cache_dir, **kwargs):
    return run_python(HELPERS + code, cache_dir, **kwargs)


def test_table_gather_sum_dtypes_and_negative_indices(cache_dir):
    code = """
results = {}
for name, dt, atol, rtol in [
    ("float32", torch.float32, 1e-4, 1e-4),
    ("float16", torch.float16, 2e-2, 2e-2),
    ("bfloat16", torch.bfloat16, 4e-2, 2e-2),
    ("float64", torch.float64, 1e-10, 1e-10),
]:
    for idx_name, idx_dt in [("int64", torch.int64), ("int32", torch.int32)]:
        torch._dynamo.reset()
        torch.manual_seed(0)
        table = torch.randn(96, 256, device=DEVICE, dtype=dt)
        idx = torch.randint(-96, 96, (32, 16), device=DEVICE, dtype=idx_dt)
        fn = lambda t, i: t[i].sum(-1)
        out = compile_strict(fn)(table, idx)
        ref = fn(table, idx)
        ok = bool(out.dtype == ref.dtype and torch.allclose(out, ref, atol=atol, rtol=rtol))
        results[f"{name}_{idx_name}"] = ok
print(json.dumps(results))
"""
    res = run(code, cache_dir)
    assert all(res.values()), res


def test_indirect_reduction_combiners_and_xor_sum(cache_dir):
    code = """
results = {}
for kind in ["sum", "max", "min", "max_with_val", "min_with_val", "prod", "argmax", "argmin", "var", "any"]:
    torch._dynamo.reset()
    torch.manual_seed(1)
    if kind == "any":
        table = torch.rand(64, 128, device=DEVICE) > 0.92
    elif kind == "prod":
        table = torch.empty(64, 16, device=DEVICE).uniform_(0.85, 1.15)
    else:
        table = torch.randn(64, 128, device=DEVICE)
    idx = torch.randint(0, 64, (24, 8), device=DEVICE, dtype=torch.int64)
    fns = {
        "sum": lambda t, i: t[i].sum(-1),
        "max": lambda t, i: t[i].amax(-1),
        "min": lambda t, i: t[i].amin(-1),
        "max_with_val": lambda t, i: t[i].max(-1),
        "min_with_val": lambda t, i: t[i].min(-1),
        "prod": lambda t, i: t[i].prod(-1),
        "argmax": lambda t, i: t[i].argmax(-1),
        "argmin": lambda t, i: t[i].argmin(-1),
        "var": lambda t, i: t[i].var(-1),
        "any": lambda t, i: t[i].any(-1),
    }
    fn = fns[kind]
    out = compile_strict(fn)(table, idx)
    ref = fn(table, idx)
    if kind in ("max_with_val", "min_with_val"):
        ok = bool(
            torch.allclose(out.values, ref.values, atol=1e-6, rtol=1e-6)
            and torch.equal(out.indices, ref.indices)
        )
    elif kind in ("argmax", "argmin", "any"):
        ok = bool(torch.equal(out, ref))
    else:
        ok = bool(torch.allclose(out, ref, atol=1e-4, rtol=1e-4))
    results[kind] = ok

# Direct descriptor GPU check for xor_sum indirect reduction.
torch.manual_seed(12)
outer_n, red_n, tbl_rows = 16, 64, 32
table = torch.randint(0, 100000, (tbl_rows, red_n), device=DEVICE, dtype=torch.int32)
idx = torch.randint(0, tbl_rows, (outer_n,), device=DEVICE, dtype=torch.int64)
out_xor = torch.empty(outer_n, device=DEVICE, dtype=torch.int32)
expected = torch.zeros(outer_n, device=DEVICE, dtype=torch.int32)
gathered = table[idx]
for col in range(red_n):
    expected = torch.bitwise_xor(expected, gathered[:, col])
desc = {
    "schema": 3, "index_dtype": "int64", "entrypoint": "cubecl5_indirect_xor_sum_test",
    "buffers": [
        {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": outer_n}], "stride": [{"op": "constant", "value": 1}]},
        {"access": "read", "dtype": "int32", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": tbl_rows}, {"op": "constant", "value": red_n}],
         "stride": [{"op": "constant", "value": red_n}, {"op": "constant", "value": 1}]},
        {"access": "write", "dtype": "int32", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": outer_n}], "stride": [{"op": "constant", "value": 1}]},
    ],
    "numel": {"op": "constant", "value": outer_n},
    "outer": {"op": "constant", "value": outer_n},
    "reduction_extent": {"op": "constant", "value": red_n},
    "scalars": [],
    "ops": [
        {"op": "load", "id": "raw_idx", "args": [], "buffer": 0, "dtype": "int64",
         "semantic_dtype": "int64", "index": {"op": "linear"}},
        {"op": "indirect", "id": "chk_idx", "args": ["raw_idx"], "dtype": "int64",
         "semantic_dtype": "int64", "bounds": "require_in_range",
         "size": {"op": "constant", "value": tbl_rows}},
        {"op": "load", "id": "val", "args": [], "buffer": 1, "dtype": "int32",
         "semantic_dtype": "int32",
         "index": {"op": "add", "args": [
             {"op": "mul", "args": [{"op": "value", "id": "chk_idx"}, {"op": "constant", "value": red_n}]},
             {"op": "reduction"}]}},
        {"op": "reduction", "id": "red", "args": ["val"], "dtype": "int32",
         "semantic_dtype": "int32", "source_dtype": "int32",
         "accumulator_dtype": "int32", "reduction_type": "xor_sum"},
        {"op": "store", "args": ["red"], "buffer": 2, "dtype": "int32",
         "semantic_dtype": "int32", "index": {"op": "linear"}, "iteration_scope": "outer"},
    ],
}
cand = PhysicalCandidate("independent_planes", workgroup=(32, 4, 1), outputs_per_workgroup=4, plane_width=32)
rk = kernels.CompiledKernel(desc, DEVICE, cand.to_dict())
rk((), idx, table, out_xor)
torch.cuda.synchronize(DEVICE)
results["xor_sum"] = bool(torch.equal(out_xor, expected))
print(json.dumps(results))
"""
    res = run(code, cache_dir)
    assert all(res.values()), res


def test_gather_multidim_cross_entropy_rms_norm_token_mse_and_split(cache_dir):
    code = """
results = {}
torch.manual_seed(2)

# 1. x.gather(-1, gidx).sum(-1)
x = torch.randn(64, 512, device=DEVICE)
gidx = torch.randint(0, 512, (64, 128), device=DEVICE)
fn_g = lambda a, i: a.gather(-1, i).sum(-1)
results["gather_sum"] = bool(torch.allclose(compile_strict(fn_g)(x, gidx), fn_g(x, gidx), atol=1e-4, rtol=1e-4))

# 2. Multi-dim indirect reduction [B, M, D] -> [B]
table = torch.randn(128, 64, device=DEVICE)
idx2d = torch.randint(0, 128, (16, 12), device=DEVICE)
fn_md = lambda t, i: t[i].sum(dim=(-2, -1))
results["multidim_sum"] = bool(torch.allclose(compile_strict(fn_md)(table, idx2d), fn_md(table, idx2d), atol=1e-3, rtol=1e-4))

# 3. F.cross_entropy fwd+bwd including out-of-range ignore_index sentinels (-100 and 999999 on vocab=10)
for vocab, ign in [(1024, -100), (10, -100), (10, 999999)]:
    torch._dynamo.reset()
    torch.manual_seed(3)
    logits = torch.randn(128, vocab, device=DEVICE, requires_grad=True)
    target = torch.randint(0, vocab, (128,), device=DEVICE)
    target[::5] = ign
    fn_ce = lambda l, t, ign=ign: F.cross_entropy(l, t, ignore_index=ign)
    loss_c = compile_strict(fn_ce)(logits, target)
    loss_c.backward()
    grad_c = logits.grad.clone()
    logits.grad = None
    loss_e = fn_ce(logits, target)
    loss_e.backward()
    results[f"ce_{vocab}_{ign}"] = bool(
        torch.allclose(loss_c, loss_e, atol=1e-5, rtol=1e-5)
        and torch.allclose(grad_c, logits.grad, atol=1e-5, rtol=1e-5)
    )

# 4. rms_norm_mod & token_mse fwd+bwd in f32 and bf16
def rms_norm_mod(x, scale, shift, sample_idx):
    rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)
    return x * rms * (1.0 + scale[sample_idx]) + shift[sample_idx]

def token_mse(pred, target, weight, sample_idx):
    return ((pred - target).pow(2) * weight[sample_idx].unsqueeze(-1)).mean()

for name, dt, atol, rtol in [("f32", torch.float32, 1e-4, 1e-4), ("bf16", torch.bfloat16, 6e-2, 3e-2)]:
    torch._dynamo.reset()
    torch.manual_seed(4)
    x = torch.randn(128, 512, device=DEVICE, dtype=dt, requires_grad=True)
    sc = torch.randn(16, 512, device=DEVICE, dtype=dt, requires_grad=True)
    sh = torch.randn(16, 512, device=DEVICE, dtype=dt, requires_grad=True)
    sidx = torch.randint(0, 16, (128,), device=DEVICE)
    yc = compile_strict(rms_norm_mod)(x, sc, sh, sidx)
    yc.sum().backward()
    gc = (x.grad.clone(), sc.grad.clone(), sh.grad.clone())
    x.grad = sc.grad = sh.grad = None
    ye = rms_norm_mod(x, sc, sh, sidx)
    ye.sum().backward()
    results[f"rms_norm_mod_{name}"] = bool(
        torch.allclose(yc, ye, atol=atol, rtol=rtol)
        and torch.allclose(gc[0], x.grad, atol=atol, rtol=rtol)
        and torch.allclose(gc[1], sc.grad, atol=atol * 2.5, rtol=rtol * 2)
        and torch.allclose(gc[2], sh.grad, atol=atol * 2.5, rtol=rtol * 2)
    )

    torch._dynamo.reset()
    p = torch.randn(128, 512, device=DEVICE, dtype=dt, requires_grad=True)
    t = torch.randn(128, 512, device=DEVICE, dtype=dt)
    w = torch.rand(16, device=DEVICE, dtype=dt, requires_grad=True)
    lc = compile_strict(token_mse)(p, t, w, sidx)
    lc.backward()
    gpc, gwc = p.grad.clone(), w.grad.clone()
    p.grad = w.grad = None
    le = token_mse(p, t, w, sidx)
    le.backward()
    results[f"token_mse_{name}"] = bool(
        torch.allclose(lc, le, atol=atol, rtol=rtol)
        and torch.allclose(gpc, p.grad, atol=atol, rtol=rtol)
        and torch.allclose(gwc, w.grad, atol=atol, rtol=rtol)
    )

# 5. Split gather-then-reduce (D=65539, masked Stage-0)
torch._dynamo.reset()
torch.manual_seed(5)
tbl_s = torch.randn(64, 65539, device=DEVICE, dtype=torch.float32)
idx_s = torch.randint(0, 64, (8,), device=DEVICE, dtype=torch.int64)
fn_s = lambda t, i: t[i].sum(-1)
results["split_65539"] = bool(torch.allclose(compile_strict(fn_s)(tbl_s, idx_s), fn_s(tbl_s, idx_s), atol=1e-3, rtol=1e-4))
print(json.dumps(results))
"""
    res = run(code, cache_dir)
    assert all(res.values()), res


def test_masked_sentinel_safety_zero_tuning_selection_and_refusals(cache_dir):
    code = """
results = {}

# 1. Direct schema-3 & schema-4 masked indirect descriptors with out-of-range sentinels (-999999, 999999).
torch.manual_seed(6)
outer_n, red_n, tbl_rows = 16, 64, 32
table = torch.randn(tbl_rows, red_n, device=DEVICE, dtype=torch.float32)
mask = torch.rand(outer_n, red_n, device=DEVICE) > 0.35
idx = torch.randint(0, tbl_rows, (outer_n, red_n), device=DEVICE, dtype=torch.int64)
idx[~mask] = 999999
mask[0, 0] = False
idx[0, 0] = -999999
out_red = torch.empty(outer_n, device=DEVICE, dtype=torch.float32)

safe_idx = torch.where(mask, idx, torch.zeros_like(idx))
cols = torch.arange(red_n, device=DEVICE).unsqueeze(0).expand(outer_n, red_n)
expected_elem = torch.where(mask, table[safe_idx, cols], torch.zeros_like(table[:outer_n]))
expected_red = expected_elem.sum(-1)

red_desc = {
    "schema": 3, "index_dtype": "int64", "entrypoint": "cubecl5_masked_indirect_sentinel_red",
    "buffers": [
        {"access": "read", "dtype": "bool", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": outer_n}, {"op": "constant", "value": red_n}],
         "stride": [{"op": "constant", "value": red_n}, {"op": "constant", "value": 1}]},
        {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": outer_n}, {"op": "constant", "value": red_n}],
         "stride": [{"op": "constant", "value": red_n}, {"op": "constant", "value": 1}]},
        {"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": tbl_rows}, {"op": "constant", "value": red_n}],
         "stride": [{"op": "constant", "value": red_n}, {"op": "constant", "value": 1}]},
        {"access": "write", "dtype": "float32", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": outer_n}], "stride": [{"op": "constant", "value": 1}]},
    ],
    "numel": {"op": "constant", "value": outer_n},
    "outer": {"op": "constant", "value": outer_n},
    "reduction_extent": {"op": "constant", "value": red_n},
    "scalars": [],
    "ops": [
        {"op": "load", "id": "m", "args": [], "buffer": 0, "dtype": "bool", "semantic_dtype": "bool",
         "index": {"op": "add", "args": [
             {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": red_n}]},
             {"op": "reduction"}]}},
        {"op": "masked", "id": "mv", "args": ["m"], "dtype": "float32", "semantic_dtype": "float32",
         "other": 0.0, "result": "val",
         "body": [
             {"op": "load", "id": "raw_idx", "args": [], "buffer": 1, "dtype": "int64", "semantic_dtype": "int64",
              "index": {"op": "add", "args": [
                  {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": red_n}]},
                  {"op": "reduction"}]}},
             {"op": "indirect", "id": "chk_idx", "args": ["raw_idx"], "dtype": "int64", "semantic_dtype": "int64",
              "bounds": "require_in_range", "size": {"op": "constant", "value": tbl_rows}},
             {"op": "load", "id": "val", "args": [], "buffer": 2, "dtype": "float32", "semantic_dtype": "float32",
              "index": {"op": "add", "args": [
                  {"op": "mul", "args": [{"op": "value", "id": "chk_idx"}, {"op": "constant", "value": red_n}]},
                  {"op": "reduction"}]}},
         ]},
        {"op": "reduction", "id": "red", "args": ["mv"], "dtype": "float32", "semantic_dtype": "float32",
         "source_dtype": "float32", "accumulator_dtype": "float32", "reduction_type": "sum"},
        {"op": "store", "args": ["red"], "buffer": 3, "dtype": "float32", "semantic_dtype": "float32",
         "index": {"op": "linear"}, "iteration_scope": "outer"},
    ],
}
cand = PhysicalCandidate("independent_planes", workgroup=(32, 4, 1), outputs_per_workgroup=4, plane_width=32)
rk = kernels.CompiledKernel(red_desc, DEVICE, cand.to_dict())
rk((), mask, idx, table, out_red)
torch.cuda.synchronize(DEVICE)
results["masked_red_sentinel"] = bool(torch.allclose(out_red, expected_red, atol=1e-4, rtol=1e-4))

# Vector width > 1 refused in both legality and CompiledKernel.
vec_cand = PhysicalCandidate("plane_shared", workgroup=(256, 1, 1), vector_width=4, plane_width=32)
results["vec_legality_refused"] = (
    legality.structural_reason(vec_cand, red_desc, (), (mask, idx, table, out_red), rk.kernel.resources)
    is not None
)
try:
    kernels.CompiledKernel(red_desc, DEVICE, vec_cand.to_dict())
    results["vec_native_refused"] = False
except (RuntimeError, ValueError, UnsupportedCubeCL):
    results["vec_native_refused"] = True

# Schema-4 masked indirect pointwise sentinel test.
total = outer_n * red_n
out_pw = torch.empty(outer_n, red_n, device=DEVICE, dtype=torch.float32)
pw_desc = {
    "schema": 4, "index_dtype": "int64", "entrypoint": "cubecl5_masked_indirect_sentinel_pw",
    "effects": {"rng": None, "mutation": False},
    "buffers": [
        {"access": "read", "dtype": "bool", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": total}], "stride": [{"op": "constant", "value": 1}]},
        {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": total}], "stride": [{"op": "constant", "value": 1}]},
        {"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": tbl_rows}, {"op": "constant", "value": red_n}],
         "stride": [{"op": "constant", "value": red_n}, {"op": "constant", "value": 1}]},
        {"access": "write", "dtype": "float32", "offset": {"op": "constant", "value": 0},
         "size": [{"op": "constant", "value": total}], "stride": [{"op": "constant", "value": 1}]},
    ],
    "numel": {"op": "constant", "value": total},
    "scalars": [],
    "ops": [
        {"op": "load", "id": "m", "args": [], "buffer": 0, "dtype": "bool", "semantic_dtype": "bool", "index": {"op": "linear"}},
        {"op": "masked", "id": "mv", "args": ["m"], "dtype": "float32", "semantic_dtype": "float32",
         "other": 0.0, "result": "val",
         "body": [
             {"op": "load", "id": "raw_idx", "args": [], "buffer": 1, "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}},
             {"op": "indirect", "id": "chk_idx", "args": ["raw_idx"], "dtype": "int64", "semantic_dtype": "int64",
              "bounds": "require_in_range", "size": {"op": "constant", "value": tbl_rows}},
             {"op": "load", "id": "val", "args": [], "buffer": 2, "dtype": "float32", "semantic_dtype": "float32",
              "index": {"op": "add", "args": [
                  {"op": "mul", "args": [{"op": "value", "id": "chk_idx"}, {"op": "constant", "value": red_n}]},
                  {"op": "mod", "args": [{"op": "linear"}, {"op": "constant", "value": red_n}]}]}},
         ]},
        {"op": "store", "args": ["mv"], "buffer": 3, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}},
    ],
}
pk = kernels.CompiledKernel(pw_desc, DEVICE, PhysicalCandidate("scalar_pointwise_baseline").to_dict())
pk((), mask.reshape(-1), idx.reshape(-1), table, out_pw.reshape(-1))
torch.cuda.synchronize(DEVICE)
results["masked_pw_sentinel"] = bool(torch.allclose(out_pw, expected_elem, atol=1e-6, rtol=1e-6))

# 2. Dynamic shapes & deterministic zero-tuning scalar selection vs baseline isolation.
torch._dynamo.reset()
torch.manual_seed(7)
fn = lambda t, i: t[i].sum(-1)
with diagnostics.detailed_trace():
    before_det = len(list(tuning.EVENTS))
    compiled_det = compile_strict(fn, tuning_policy="first_use", dynamic=True)
    dyn_ok = True
    for outer, extent in [(16, 64), (2, 64), (16, 512), (8, 4096), (8, 8192)]:
        tbl = torch.randn(32, extent, device=DEVICE)
        ii = torch.randint(0, 32, (outer,), device=DEVICE)
        dyn_ok = dyn_ok and bool(torch.allclose(compiled_det(tbl, ii), fn(tbl, ii), atol=1e-3, rtol=1e-4))
    det_slice = list(tuning.EVENTS)[before_det:]

det_events = [
    e for e in det_slice
    if e.get("event") == "tuning_bypass"
    and e.get("reason") == "indirect reduction deterministic scalar plan"
]
strategies = [e["winner"]["strategy"] for e in det_events]
results["dynamic_ok"] = dyn_ok
results["strategies_ok"] = (
    "independent_planes" in strategies
    and "plane_shared" in strategies
    and "shared_tree_compensated" in strategies
)
results["no_empirical_tune"] = not any(
    e.get("event") in ("tune", "candidate_excluded") for e in det_slice
)

torch._dynamo.reset()
with diagnostics.detailed_trace():
    before_base = len(list(tuning.EVENTS))
    compiled_base = compile_strict(fn, tuning_policy="baseline", dynamic=False)
    tbl = torch.randn(32, 64, device=DEVICE)
    ii = torch.randint(0, 32, (16,), device=DEVICE)
    results["baseline_ok"] = bool(torch.allclose(compiled_base(tbl, ii), fn(tbl, ii), atol=1e-4, rtol=1e-4))
    base_slice = list(tuning.EVENTS)[before_base:]
results["baseline_strategy_ok"] = any(
    e.get("event") == "tuning_bypass" and e["winner"]["strategy"] == "shared_tree_reduction_baseline"
    for e in base_slice
)

# 3. Explicit refusals: FP8 indirect reduction, atomic_add in reduction, indirect floor_div.
torch._dynamo.reset()
tbl_fp8 = torch.randn(32, 64, device=DEVICE).to(torch.float8_e4m3fn)
idx8 = torch.randint(0, 32, (8,), device=DEVICE)
try:
    compile_strict(lambda t, i: t[i].float().sum(-1))(tbl_fp8, idx8)
    results["fp8_refused"] = False
except (UnsupportedCubeCL, torch._dynamo.exc.BackendCompilerFailed) as exc:
    results["fp8_refused"] = "float8_e4m3fn" in str(exc)

plan_dict = PhysicalCandidate("shared_tree_reduction_baseline").to_dict()
atomic_desc = json.loads(json.dumps(red_desc))
atomic_desc["ops"][3]["op"] = "atomic_add"
atomic_desc["ops"][3]["effect"] = "atomic_rmw"
try:
    kernels.CompiledKernel(atomic_desc, DEVICE, plan_dict)
    results["atomic_refused"] = False
except (RuntimeError, ValueError):
    results["atomic_refused"] = True

div_desc = json.loads(json.dumps(red_desc))
div_desc["ops"][1]["body"][2]["index"] = {
    "op": "floor_div",
    "args": [{"op": "value", "id": "chk_idx"}, {"op": "constant", "value": 2}],
}
try:
    kernels.CompiledKernel(div_desc, DEVICE, plan_dict)
    results["div_refused"] = False
except (RuntimeError, ValueError):
    results["div_refused"] = True

# Indirect store addresses in schema-3 reductions (outer-invariant and reduction-scope)
# are rejected by both Python descriptor validation and Rust native validation (F03).
from cubecl_torch.compiler import descriptor as desc_mod
from cubecl_torch.compiler.errors import MalformedDescriptor

for scope_name, store_scope, store_idx in [
    ("outer_indirect_store", "outer", {"op": "value", "id": "chk_idx"}),
    (
        "reduction_indirect_store",
        "reduction",
        {
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "value", "id": "chk_idx"}, {"op": "constant", "value": red_n}]},
                {"op": "reduction"},
            ],
        },
    ),
]:
    ind_store_desc = {
        "schema": 3, "index_dtype": "int64", "entrypoint": f"cubecl5_{scope_name}_refused",
        "buffers": [
            {"access": "read", "dtype": "int64", "offset": {"op": "constant", "value": 0},
             "size": [{"op": "constant", "value": outer_n}], "stride": [{"op": "constant", "value": 1}]},
            {"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
             "size": [{"op": "constant", "value": tbl_rows}, {"op": "constant", "value": red_n}],
             "stride": [{"op": "constant", "value": red_n}, {"op": "constant", "value": 1}]},
            {"access": "write", "dtype": "float32", "offset": {"op": "constant", "value": 0},
             "size": [{"op": "constant", "value": tbl_rows}, {"op": "constant", "value": red_n}],
             "stride": [{"op": "constant", "value": red_n}, {"op": "constant", "value": 1}]},
        ],
        "numel": {"op": "constant", "value": outer_n},
        "outer": {"op": "constant", "value": outer_n},
        "reduction_extent": {"op": "constant", "value": red_n},
        "scalars": [],
        "ops": [
            {"op": "load", "id": "raw_idx", "args": [], "buffer": 0, "dtype": "int64",
             "semantic_dtype": "int64", "index": {"op": "linear"}},
            {"op": "indirect", "id": "chk_idx", "args": ["raw_idx"], "dtype": "int64",
             "semantic_dtype": "int64", "bounds": "require_in_range",
             "size": {"op": "constant", "value": tbl_rows}},
            {"op": "load", "id": "val", "args": [], "buffer": 1, "dtype": "float32",
             "semantic_dtype": "float32",
             "index": {"op": "add", "args": [
                 {"op": "mul", "args": [{"op": "value", "id": "chk_idx"}, {"op": "constant", "value": red_n}]},
                 {"op": "reduction"}]}},
            {"op": "reduction", "id": "red", "args": ["val"], "dtype": "float32",
             "semantic_dtype": "float32", "source_dtype": "float32",
             "accumulator_dtype": "float32", "reduction_type": "sum"},
            {"op": "store", "args": ["red"], "buffer": 2, "dtype": "float32",
             "semantic_dtype": "float32", "index": store_idx, "iteration_scope": store_scope},
        ],
    }
    try:
        desc_mod.validate(ind_store_desc)
        results[f"{scope_name}_py_refused"] = False
    except MalformedDescriptor as exc:
        results[f"{scope_name}_py_refused"] = "indirect store index" in str(exc)
    try:
        kernels.CompiledKernel(ind_store_desc, DEVICE, plan_dict)
        results[f"{scope_name}_rs_refused"] = False
    except (RuntimeError, ValueError, MalformedDescriptor):
        results[f"{scope_name}_rs_refused"] = True

print(json.dumps(results))
"""
    res = run(code, cache_dir)
    assert all(res.values()), res


def test_graceful_zero_fallback_gil_free_and_no_triton(tmp_path):
    code = """
torch.manual_seed(11)

def run_check(fn, *args, backward=False, dynamic=False):
    rec = FallbackRecorder()
    be = functools.partial(ci.compile_backend, fallback="graceful", tuning="first_use", provenance=rec)
    before = kernels.COMPILER_INVOCATIONS
    compiled = torch.compile(fn, backend=be, dynamic=dynamic)
    out = compiled(*args)
    if backward:
        (out if out.ndim == 0 else out.sum()).backward()
    compiled_count = kernels.COMPILER_INVOCATIONS - before
    cats = [
        e.category for e in rec.accepted_events()
        if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
    ]
    return compiled_count, cats

tbl = torch.randn(64, 128, device=DEVICE)
idx = torch.randint(0, 64, (16, 8), device=DEVICE)
c1, fb1 = run_check(lambda t, i: t[i].sum(-1), tbl, idx, dynamic=True)

logits = torch.randn(64, 512, device=DEVICE, requires_grad=True)
target = torch.randint(0, 512, (64,), device=DEVICE)
target[::8] = -100
c2, fb2 = run_check(lambda l, t: F.cross_entropy(l, t, ignore_index=-100), logits, target, backward=True)

def rms_norm_mod(x, scale, shift, sidx):
    rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)
    return x * rms * (1.0 + scale[sidx]) + shift[sidx]

x = torch.randn(64, 256, device=DEVICE, dtype=torch.float32, requires_grad=True)
sc = torch.randn(8, 256, device=DEVICE, dtype=torch.float32, requires_grad=True)
sh = torch.randn(8, 256, device=DEVICE, dtype=torch.float32, requires_grad=True)
sidx = torch.randint(0, 8, (64,), device=DEVICE)
c3, fb3 = run_check(rms_norm_mod, x, sc, sh, sidx, backward=True)

def token_mse(p, t, w, sidx):
    return ((p - t).pow(2) * w[sidx].unsqueeze(-1)).mean()

p = torch.randn(64, 256, device=DEVICE, requires_grad=True)
t = torch.randn(64, 256, device=DEVICE)
w = torch.rand(8, device=DEVICE, requires_grad=True)
c4, fb4 = run_check(token_mse, p, t, w, sidx, backward=True)

print(json.dumps({
    "compiled": [c1, c2, c3, c4],
    "fallbacks": [fb1, fb2, fb3, fb4],
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
"""
    res = run(code, tmp_path)
    assert all(c > 0 for c in res["compiled"]), res
    assert res["fallbacks"] == [[], [], [], []], res
    assert res["gil"] is False
    assert res["triton_loaded"] is False


def test_indirect_reduction_active_invalid_index_traps_strict_and_graceful(tmp_path):
    """F04: An active out-of-range index in an indirect reduction triggers the on-device
    bounds check trap in both strict and graceful modes, and graceful mode neither falls
    back nor swallows the execution-time failure (isolated subprocesses per mode)."""
    for mode in ("strict", "graceful"):
        code = f"""
rec = FallbackRecorder()
be = functools.partial(ci.compile_backend, fallback={mode!r}, tuning="first_use", provenance=rec)
compiled = torch.compile(lambda t, i: t[i].sum(-1), backend=be, fullgraph=True)
table = torch.randn(32, 64, device=DEVICE, dtype=torch.float32)
bad_idx = torch.tensor([0, 999999, 2, 3], device=DEVICE, dtype=torch.int64)
trapped = False
try:
    out = compiled(table, bad_idx)
    torch.cuda.synchronize(DEVICE)
except RuntimeError:
    trapped = True
cats = [
    e.category for e in rec.accepted_events()
    if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
]
print(json.dumps({{"trapped": trapped, "fallbacks": cats}}))
"""
        res = run(code, tmp_path / mode)
        assert res["trapped"] is True, (mode, res)
        assert res["fallbacks"] == [], (mode, res)
