"""Composed ecosystem reductions in default first-use selection (Stage 4 qualified):

1. In default selection, RMSNorm forward and input-gradient row kernels select
   CubeK's zero-tuning ``ComposeCandidate::select_by_rule`` via ``tuning_bypass``
   (``len(plans) == 1``, zero runtime autotuning), while weight-gradient column
   kernels continue to select ``cubek_fused_reduce`` (zero tuning) and
   ``cubek_fused_reduce`` continues to refuse reduction-scope stores.
2. When qualification is held out for ``cubek_composed_reduce``, row kernels
   fall back cleanly to legacy native plans and match float64.
3. Varied non-normalization composed workloads (row-centering, L2 norm, gated
   RMS, multi-output dual-scope stores, mixed dtypes) run through default
   zero-tuning ``cubek_composed_reduce`` selection.
4. Ordinary ``AutotunedKernel`` dynamic-shape ``CUBEK_RULE`` launches resolve
   per runtime geometry across ``HeldRow`` <-> ``Streaming`` transitions, handle
   supported -> unsupported (agreeing-but-noncontiguous) -> supported (extent-1
   & contiguous) layouts without legality-cache poisoning, and enforce live
   qualification in ``ComposedKernel._resolve_candidate``.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

RMSNORM_SCRIPT = r"""
import json, sys
import cubecl_torch.inductor as ci
ci.install()
import torch
from cubecl_torch.inductor import legality, tuning

rows, cols, dtype, hold_out_composed = json.loads(sys.argv[1])
if hold_out_composed:
    orig_qual = legality.cubek_qualification_reason
    def _qual(plan, semantic, scalars):
        if plan.strategy == legality.COMPOSED_REDUCE:
            return "held out for test"
        return orig_qual(plan, semantic, scalars)
    legality.cubek_qualification_reason = _qual

seen = []
orig_candidates = tuning.candidates
def record(semantic, scalars, tensors, target, **kw):
    plans, rejected = orig_candidates(semantic, scalars, tensors, target, **kw)
    if semantic.get("schema") == 3:
        seen.append({
            "outer": semantic["outer"].get("value"),
            "extent": semantic["reduction_extent"].get("value"),
            "plans": [(p.strategy, p.candidate) for p in plans],
            "composed": sorted(p.candidate for p in plans if p.strategy == "cubek_composed_reduce"),
            "fused": sorted(p.candidate for p in plans if p.strategy == "cubek_fused_reduce"),
            "fused_refused": sorted({r["reason"] for r in rejected
                                     if r["plan"]["strategy"] == "cubek_fused_reduce"}),
        })
    return plans, rejected
tuning.candidates = record

select_calls = []
orig_select = tuning.AutotunedKernel.select
def count_select(self, key, key_data, plans, rejected, *args):
    if self.semantic.get("schema") == 3:
        select_calls.append((self.semantic["outer"].get("value"), self.semantic["reduction_extent"].get("value")))
    return orig_select(self, key, key_data, plans, rejected, *args)
tuning.AutotunedKernel.select = count_select

dtype = getattr(torch, dtype)
def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
g = torch.Generator(device="cuda").manual_seed(0)
x = torch.randn(rows, cols, device="cuda", dtype=dtype, generator=g).requires_grad_()
w = torch.randn(cols, device="cuda", dtype=dtype, generator=g).requires_grad_()
torch.compile(rms, backend=ci.compile_backend, dynamic=False)(x, w).sum().backward()
xr = x.detach().double().requires_grad_()
wr = w.detach().double().requires_grad_()
rms(xr, wr).sum().backward()
torch.cuda.synchronize()
error = {name: ((a.grad.double() - b.grad).abs().max() / b.grad.abs().max()).item()
         for name, a, b in (("x", x, xr), ("w", w, wr))}
print(json.dumps({"kernels": seen, "select_calls": select_calls, "error": error}))
"""


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("rows, cols", [(64, 1024), (8192, 1280)])
def test_rmsnorm_default_selects_cubek_composed_and_fused_zero_tuning(
    tmp_path, rows, cols, dtype
):
    out = subprocess.run(
        [sys.executable, "-c", RMSNORM_SCRIPT, json.dumps([rows, cols, dtype, False])],
        cwd=REPO,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO),
            "CUBECL_TORCH_CACHE_DIR": str(tmp_path / "cache"),
            "CUBECL_TORCH_STRICT_CANDIDATES": "1",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    row = [k for k in result["kernels"] if (k["outer"], k["extent"]) == (rows, cols)]
    column = [k for k in result["kernels"] if k not in row]
    assert len(row) == 2 and all(
        len(k["plans"]) == 1
        and len(k["composed"]) == 1
        and not k["fused"]
        and any("reduction-scope store" in r for r in k["fused_refused"])
        for k in row
    ), row
    assert column and all(
        len(k["plans"]) == 1 and len(k["fused"]) == 1 for k in column
    ), column
    # Zero runtime autotuning for both row (composed) and column (fused) kernels.
    assert result["select_calls"] == [], result["select_calls"]
    limit = {"float32": 1e-5, "bfloat16": 2e-2}[dtype]
    assert max(result["error"].values()) < limit, result["error"]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_rmsnorm_composed_falls_back_when_qualification_held_out(tmp_path, dtype):
    rows, cols = 64, 1024
    out = subprocess.run(
        [sys.executable, "-c", RMSNORM_SCRIPT, json.dumps([rows, cols, dtype, True])],
        cwd=REPO,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO),
            "CUBECL_TORCH_CACHE_DIR": str(tmp_path / "cache"),
            "CUBECL_TORCH_STRICT_CANDIDATES": "1",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    row = [k for k in result["kernels"] if (k["outer"], k["extent"]) == (rows, cols)]
    assert len(row) == 2 and all(not k["composed"] for k in row), row
    limit = {"float32": 1e-5, "bfloat16": 2e-2}[dtype]
    assert max(result["error"].values()) < limit, result["error"]


VARIED_COMPOSED_SCRIPT = r"""
import json
import torch
import torch.nn.functional as F
from cubecl_torch.runtime import bridge, guard

guard.install()
import cubecl_torch.inductor as ci

ci.install()
from cubecl_torch.inductor import tuning

select_calls = []
orig_select = tuning.AutotunedKernel.select
def count_select(self, key, key_data, plans, rejected, *args):
    if self.semantic.get("schema") == 3:
        select_calls.append(self.name)
    return orig_select(self, key, key_data, plans, rejected, *args)
tuning.AutotunedKernel.select = count_select

g = torch.Generator(device="cpu").manual_seed(7)
def rn(*sh, dt=torch.float32):
    return torch.randn(sh, generator=g, dtype=torch.float32).to(device="cuda", dtype=dt)

def row_center(x):
    return x - x.mean(dim=-1, keepdim=True)

def l2_norm(x):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)

def gated_rms(x, gate, w):
    rstd = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)
    return x * rstd * w * F.silu(gate)

def multi_output(x, w):
    rstd = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)
    y_norm = x * rstd
    y_scaled = y_norm * w
    return y_norm, y_scaled, rstd.squeeze(-1)

def mixed_dtype(x, w):
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    return xf * rstd * w

cases = [
    ("row_center_f32", row_center, (rn(64, 1024),), 1e-5),
    ("l2_norm_bf16", l2_norm, (rn(64, 1024, dt=torch.bfloat16),), 2e-2),
    ("gated_rms_f32", gated_rms, (rn(64, 2048), rn(64, 2048), rn(2048)), 1e-5),
    ("multi_output_f32", multi_output, (rn(64, 1024), rn(1024)), 1e-5),
    ("mixed_dtype_bf16_f32", mixed_dtype, (rn(64, 1024, dt=torch.bfloat16), rn(1024)), 1e-5),
]
results = {}
for name, fn, args, tol in cases:
    torch._dynamo.reset()
    tuning.CACHE.clear()
    before = bridge.launch_count()
    got = torch.compile(fn, backend=ci.compile_backend, dynamic=False)(*args)
    torch.cuda.synchronize()
    launches = bridge.launch_count() - before
    ref = fn(*[a.double() if a.is_floating_point() else a for a in args])
    got_t = got if isinstance(got, tuple) else (got,)
    ref_t = ref if isinstance(ref, tuple) else (ref,)
    max_rel = 0.0
    for a, b in zip(got_t, ref_t, strict=True):
        diff = (a.double() - b).abs().max().item()
        max_rel = max(max_rel, diff / max(b.abs().max().item(), 1e-12))
    results[name] = {"bridge_launches": launches, "rel": max_rel, "tol": tol}
print(json.dumps({"results": results, "select_calls": select_calls}))
"""


def test_varied_non_normalization_composed_workloads_default_selection(tmp_path):
    out = subprocess.run(
        [sys.executable, "-c", VARIED_COMPOSED_SCRIPT],
        cwd=REPO,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO),
            "CUBECL_TORCH_CACHE_DIR": str(tmp_path / "cache"),
            "CUBECL_TORCH_STRICT_CANDIDATES": "1",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(out.stdout.strip().splitlines()[-1])
    assert payload["select_calls"] == [], payload["select_calls"]
    for name, row in payload["results"].items():
        assert row["bridge_launches"] == 1, (name, row)
        assert row["rel"] < row["tol"], (name, row)


DYNAMIC_AUTOTUNED_SCRIPT = r"""
import json
import torch
import cubecl_torch.inductor as ci
ci.install()
from cubecl_torch.inductor import bridged, legality, tuning
from cubecl_torch.inductor.tuning import AutotunedKernel
from cubecl_torch.runtime import bridge
from cubecl_torch.testing.harnesses.composed_qualify import _run_dynamic_transition_check

# 1. Verify full AutotunedKernel dynamic HeldRow <-> Streaming transitions AND
#    supported (contig) -> unsupported (agreeing noncontig) -> supported (extent-1)
#    -> supported (contig) fallback without legality-cache poisoning.
dyn_res = _run_dynamic_transition_check(torch)
assert dyn_res["status"] == "pass", dyn_res

# 2. Verify ComposedKernel._resolve_candidate enforces live qualification on CUBEK_RULE.
from cubecl_torch.compiler.plan import COMPOSED_REDUCE, CUBEK_RULE, PhysicalCandidate
c = lambda v: {"op": "constant", "value": v}
sym_desc = {
    "schema": 3,
    "index_dtype": "int64",
    "numel": {"op": "scalar", "slot": 0},
    "outer": {"op": "scalar", "slot": 0},
    "reduction_extent": {"op": "scalar", "slot": 1},
    "scalars": [
        {"id": 0, "dtype": "int64", "positive": True},
        {"id": 1, "dtype": "int64", "positive": True},
    ],
    "buffers": [
        {"dtype": "float32", "access": "read", "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}], "stride": [{"op": "scalar", "slot": 1}, c(1)], "offset": c(0)},
        {"dtype": "float32", "access": "write", "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}], "stride": [{"op": "scalar", "slot": 1}, c(1)], "offset": c(0)},
    ],
    "ops": [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}},
        {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
        {"id": "y", "op": "sub", "args": ["x", "s"], "dtype": "float32", "semantic_dtype": "float32"},
        {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}, "iteration_scope": "reduction"},
    ],
}
sym_layout = {
    "outer": {"dims": [{"op": "scalar", "slot": 0}], "strides": [{"op": "scalar", "slot": 1}]},
    "reduction": {"dims": [{"op": "scalar", "slot": 1}], "strides": [c(1)]},
    "offset": c(0),
    "symbolic": True,
}
ak = AutotunedKernel(
    sym_desc,
    torch.device("cuda:0"),
    "first_use",
    layouts={"x": sym_layout, "store:1": sym_layout},
)
ck = ak.compile(PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE))
x = torch.randn(4, 64, device="cuda:0", dtype=torch.float32)
out = torch.empty_like(x)
orig_qual = legality.cubek_qualification_reason
legality.cubek_qualification_reason = lambda *a, **k: "runtime holdout"
rejected_live = False
try:
    ck((4, 64), x, out)
except bridge.BridgeError as e:
    rejected_live = "runtime holdout" in str(e)
finally:
    legality.cubek_qualification_reason = orig_qual
assert rejected_live, "CUBEK_RULE failed to enforce live qualification"
print(json.dumps({"dyn": dyn_res, "rejected_live": rejected_live}))
"""


def test_dynamic_autotuned_kernel_composed_rule_transitions_and_noncontig_fallback(
    tmp_path,
):
    out = subprocess.run(
        [sys.executable, "-c", DYNAMIC_AUTOTUNED_SCRIPT],
        cwd=REPO,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO),
            "CUBECL_TORCH_CACHE_DIR": str(tmp_path / "cache"),
            "CUBECL_TORCH_STRICT_CANDIDATES": "1",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(out.stdout.strip().splitlines()[-1])
    assert payload["dyn"]["status"] == "pass"
    assert payload["rejected_live"] is True
