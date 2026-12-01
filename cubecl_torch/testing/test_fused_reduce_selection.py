"""Fused ecosystem reduce in first-use selection:

1. In Stage 2 default selection, RMSNorm's forward and input-gradient row
   kernels refuse ``cubek_fused_reduce`` with the semantic reason
   (``reduction-scope store``), while weight-gradient kernels discover CubeK's
   generic candidates and hold them out pending Stage 3 qualification (never
   enabling unqualified candidates by default).
2. When qualification is explicitly lifted for testing, weight-gradient kernels
   (including Inductor split-reduction stages) receive CubeK's generic
   applicable non-atomic candidates (without atomic hold-outs) and produce
   accurate gradients matching float64 reference.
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

rows, cols, dtype, lift = json.loads(sys.argv[1])
if lift:
    legality.cubek_qualification_reason = lambda plan, *a: None

seen = []
select = tuning.AutotunedKernel.select
def record(self, key, key_data, plans, rejected, *args):
    winner = select(self, key, key_data, plans, rejected, *args)
    if self.semantic.get("schema") == 3:
        seen.append({
            "outer": self.semantic["outer"].get("value"),
            "extent": self.semantic["reduction_extent"].get("value"),
            "fused": sorted(p.candidate for p in plans if p.strategy == "cubek_fused_reduce"),
            "refused": sorted({r["reason"] for r in rejected
                               if r["plan"]["strategy"] == "cubek_fused_reduce"}),
            "held_out": sorted(r["plan"]["candidate"] for r in rejected
                               if r["plan"]["strategy"] == "cubek_fused_reduce"
                               and r["reason"] == legality.STAGE2_UNQUALIFIED_REASON),
        })
    return winner
tuning.AutotunedKernel.select = record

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
print(json.dumps({"kernels": seen, "error": error}))
"""


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("rows, cols", [(64, 1024), (8192, 1280)])
def test_rmsnorm_backward_default_holds_out_unqualified_fused(
    tmp_path, rows, cols, dtype
):
    """Default Stage 2 selection discovers CubeK fused candidates on weight
    gradients and holds them out pending Stage 3 qualification."""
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
    assert column and all(not k["fused"] and len(k["held_out"]) >= 3 for k in column), (
        column
    )
    limit = {"float32": 1e-5, "bfloat16": 2e-2}[dtype]
    assert max(result["error"].values()) < limit, result["error"]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("rows, cols", [(64, 1024), (8192, 1280)])
def test_rmsnorm_backward_selection_when_qualification_lifted(
    tmp_path, rows, cols, dtype
):
    """When qualification is lifted for experimental selection, CubeK's generic
    applicable non-atomic fused candidates enter selection on weight-gradient
    kernels (including split stages) and match eager float64."""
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
    assert column and all(len(k["fused"]) >= 3 for k in column), column
    assert all(all("atomic" not in c for c in k["fused"]) for k in column), column
    limit = {"float32": 1e-5, "bfloat16": 2e-2}[dtype]
    assert max(result["error"].values()) < limit, result["error"]
