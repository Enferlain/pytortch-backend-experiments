"""Fused ecosystem reduce in first-use selection (Stage 3 qualified):

1. In default selection, RMSNorm's forward and input-gradient row kernels
   refuse ``cubek_fused_reduce`` with the semantic reason
   (``reduction-scope store``), while weight-gradient kernels (both single-stage
   and Inductor split-reduction stages) select CubeK's zero-tuning ``select.rs``
   rule candidate via ``tuning_bypass`` (zero runtime autotuning), hold out
   atomics, and match float64 reference.
2. When qualification is explicitly held out, weight-gradient kernels fall back
   cleanly to legacy native plans with zero fused CubeK candidates admitted.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

SCRIPT = r"""
import json, sys
import cubecl_torch.inductor as ci
ci.install()
import torch
from cubecl_torch.inductor import legality, tuning

rows, cols, dtype, hold_out = json.loads(sys.argv[1])
if hold_out:
    legality.cubek_qualification_reason = lambda plan, *a: "held out for test"

seen = []
orig_candidates = tuning.candidates
def record(semantic, scalars, tensors, target, **kw):
    plans, rejected = orig_candidates(semantic, scalars, tensors, target, **kw)
    if semantic.get("schema") == 3:
        seen.append({
            "outer": semantic["outer"].get("value"),
            "extent": semantic["reduction_extent"].get("value"),
            "plans": [(p.strategy, p.candidate) for p in plans],
            "fused": sorted(p.candidate for p in plans if p.strategy == "cubek_fused_reduce"),
            "refused": sorted({r["reason"] for r in rejected
                               if r["plan"]["strategy"] == "cubek_fused_reduce"}),
            "atomics_held": sorted(r["plan"]["candidate"] for r in rejected
                                   if r["plan"]["strategy"] == "cubek_fused_reduce"
                                   and r["reason"] == legality.ATOMIC_HOLD_OUT_REASON),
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
def test_rmsnorm_backward_default_selects_cubek_fused_zero_tuning(
    tmp_path, rows, cols, dtype
):
    """Default Stage 3 selection chooses CubeK's zero-tuning ``select.rs`` rule
    candidate on weight-gradient kernels (including split stages) without
    invoking runtime autotuning, holds out atomics, and matches float64."""
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT, json.dumps([rows, cols, dtype, False])],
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
        not k["fused"] and any("reduction-scope store" in r for r in k["refused"])
        for k in row
    ), row
    assert column and all(
        len(k["plans"]) == 1 and len(k["fused"]) == 1 and "atomic" not in k["fused"][0]
        for k in column
    ), column
    # Weight-gradient kernels bypass runtime tuning completely (len(plans) == 1).
    column_shapes = {(k["outer"], k["extent"]) for k in column}
    assert not any(tuple(s) in column_shapes for s in result["select_calls"]), result[
        "select_calls"
    ]
    limit = {"float32": 1e-5, "bfloat16": 2e-2}[dtype]
    assert max(result["error"].values()) < limit, result["error"]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("rows, cols", [(64, 1024), (8192, 1280)])
def test_rmsnorm_backward_falls_back_when_qualification_held_out(
    tmp_path, rows, cols, dtype
):
    """When qualification holds out fused CubeK candidates, weight-gradient
    kernels fall back cleanly to legacy native plans and match float64."""
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT, json.dumps([rows, cols, dtype, True])],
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
        not k["fused"] and any("reduction-scope store" in r for r in k["refused"])
        for k in row
    ), row
    assert column and all(not k["fused"] for k in column), column
    limit = {"float32": 1e-5, "bfloat16": 2e-2}[dtype]
    assert max(result["error"].values()) < limit, result["error"]


VARIED_FUSED_SCRIPT = """
import json
import torch
import torch.nn.functional as F
from cubecl_torch.runtime import bridge, guard

guard.install()
import cubecl_torch.inductor as ci

ci.install()
from cubecl_torch.inductor import tuning

g = torch.Generator(device="cpu").manual_seed(42)
def rn(*sh, dt=torch.float32):
    return torch.randn(sh, generator=g, dtype=torch.float32).to(device="cuda", dtype=dt)

cases = [
    ("affine_3in_row_f32", lambda a, b, c: (a * b + c).sum(dim=-1), (rn(128, 1024), rn(128, 1024), rn(128, 1024)), 1e-5),
    ("mse_col_split_f32", lambda x, y: ((x - y) ** 2).sum(dim=0), (rn(4096, 512), rn(4096, 512)), 1e-5),
    ("silu_mul_row_f32", lambda x, y: (F.silu(x) * y).sum(dim=-1), (rn(128, 1024), rn(128, 1024)), 1e-5),
    ("bcast_pro_epi_cast_bf16", lambda x, rs, cb, os_, ob: ((x * rs[:, None] + cb[None, :]).sum(dim=-1) * os_ + ob).to(torch.bfloat16), (rn(128, 1024), rn(128), rn(1024), rn(128), rn(128)), 2e-2),
    ("rsqrt_epilogue_f32", lambda x: torch.rsqrt((x * x).sum(dim=-1) * (1.0 / 1024.0) + 1e-5), (rn(128, 1024),), 1e-5),
    ("3d_mid_axis_f32", lambda x, w: (x * w).sum(dim=1), (rn(8, 128, 256), rn(8, 128, 256)), 1e-5),
    ("3d_multi_axis_f32", lambda x, g_: (x * g_).sum(dim=(0, 1)), (rn(16, 64, 256), rn(16, 64, 256)), 1e-5),
    ("mixed_dtype_bf16_f32", lambda x, y: (x.float() * y).sum(dim=-1), (rn(128, 1024, dt=torch.bfloat16), rn(128, 1024, dt=torch.float32)), 1e-5),
    ("odd_abs_mul_f32", lambda x, y, w: ((x - y).abs() * w).sum(dim=-1), (rn(67, 1027), rn(67, 1027), rn(67, 1027)), 1e-5),
]
results = {}
for name, fn, args, tol in cases:
    torch._dynamo.reset()
    tuning.CACHE.clear()
    before = bridge.launch_count()
    got = torch.compile(fn, backend=ci.compile_backend, dynamic=False)(*args)
    torch.cuda.synchronize()
    launches = bridge.launch_count() - before
    ref = fn(*args)
    max_diff = (got.double() - ref.double()).abs().max().item()
    rel = max_diff / max(ref.double().abs().max().item(), 1e-12)
    results[name] = {"bridge_launches": launches, "rel": rel, "tol": tol}
print(json.dumps(results))
"""


def test_varied_non_rmsnorm_fused_prologues_and_epilogues(tmp_path):
    """Generic TileOperand/DestinationLaunch fused reduction adapters work
    across varied non-RMSNorm prologues, epilogues, broadcasts, 3D/multi-axis
    reductions, mixed dtypes, split stages, and odd shapes."""
    out = subprocess.run(
        [sys.executable, "-c", VARIED_FUSED_SCRIPT],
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
    results = json.loads(out.stdout.strip().splitlines()[-1])
    for name, row in results.items():
        assert row["bridge_launches"] >= 1, (name, row)
        assert row["rel"] < row["tol"], (name, row)
    assert results["mse_col_split_f32"]["bridge_launches"] == 2, results
    assert results["3d_multi_axis_f32"]["bridge_launches"] == 2, results
