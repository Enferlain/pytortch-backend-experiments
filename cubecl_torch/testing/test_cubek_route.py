"""Bridged sums through the production ``torch.compile`` route with runtime guard.

Stage 2 verifies that:
1. Unqualified tile-stack CubeK candidates are held out of default selection.
2. When explicitly pinned by opaque CubeK candidate name, every applicable
   non-atomic candidate family runs cleanly through ``torch.compile`` with
   ``guard.install()`` and computes exact/bounded row sums.
"""

import json
import os
import subprocess
import sys

import pytest
import torch

from cubecl_torch.testing.fixtures import REPO

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

SHAPES = [(2048, 8192), (300, 4096), (7, 2049), (64, 31)]

ROUTE = """
import json
import sys
from cubecl_torch.runtime import bridge, guard
guard.install()
import cubecl_torch.inductor as ci
ci.install()
import torch
from cubecl_torch.inductor import tuning
from cubecl_torch.testing.harnesses.cubek_band import pin
from cubecl_torch.testing.harnesses.welford_band import plan_label

# First check that default Stage 3 selection chooses CubeK's ``select.rs`` rule
# candidate with zero runtime tuning.
x0 = torch.randn(64, 1024, device="cuda")
f0 = torch.compile(lambda t: t.sum(-1), backend=ci.compile_backend, dynamic=False)
y0 = f0(x0)
torch.cuda.synchronize()
(k0,) = [k for k in tuning.CACHE.values() if k.semantic["schema"] == 3]
default_selected = sorted({plan_label(p) for p in k0.selections.values()})
info0 = bridge.reduce_candidates(0, (64, 1024), (1024, 1), (64, 1), (1, 1), 1, "float32", "float32", "float32")
assert default_selected == [f"cubek_reduce/{info0['cubek_selected']}"], (default_selected, info0["cubek_selected"])

# Discover one representative applicable non-atomic candidate per routine prefix.
info = bridge.reduce_candidates(0, (300, 4096), (4096, 1), (300, 1), (1, 1), 1, "float32", "float32", "float32")
reps = []
seen = set()
for c in info["candidates"]:
    if not c["applicable"] or c["is_atomic"]:
        continue
    prefix = c["name"].split(" ", 1)[0]
    if prefix not in seen:
        seen.add(prefix)
        reps.append(c["name"])
assert len(reps) >= 3, reps

orig_candidates = tuning.candidates
results = []
for cname in reps:
    tuning.candidates = orig_candidates
    plan = pin(cname)
    for rows, cols in json.loads(sys.argv[1]):
        for dtype in ("float32", "bfloat16"):
            torch._dynamo.reset()
            tuning.CACHE.clear()
            x = torch.randn(rows, cols, generator=torch.Generator().manual_seed(rows + cols))
            x = x.to(getattr(torch, dtype)).cuda()
            f = torch.compile(lambda t: t.sum(-1), backend=ci.compile_backend, dynamic=False)
            y = f(x)
            torch.cuda.synchronize()
            (kernel,) = [k for k in tuning.CACHE.values() if k.semantic["schema"] == 3]
            selected = sorted({plan_label(p) for p in kernel.selections.values()})
            info_case = bridge.reduce_candidates(
                0, (rows, cols), (cols, 1), (rows, 1), (1, 1), 1, dtype, "float32", dtype
            )
            entry = next(c for c in info_case["candidates"] if c["name"] == cname)
            exact = x.double().sum(1)
            bound = 64 * torch.finfo(torch.float32).eps * x.double().abs().sum(1)
            bound += exact.abs() * torch.finfo(y.dtype).eps
            results.append({
                "candidate": cname,
                "case": [rows, cols, dtype],
                "applicable": entry["applicable"],
                "selected": selected,
                "expected": plan_label(plan),
                "within": bool(((y.double() - exact).abs() <= bound).all()),
            })
print("RESULTS", json.dumps({"reps": reps, "results": results}))
"""


def test_generic_cubek_candidates_through_the_route(tmp_path):
    run = subprocess.run(
        [sys.executable, "-c", ROUTE, json.dumps(SHAPES)],
        check=False,
        cwd=REPO,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO),
            "CUBECL_TORCH_CACHE_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    line = next(x for x in run.stdout.splitlines() if x.startswith("RESULTS "))
    payload = json.loads(line.removeprefix("RESULTS "))
    checked = 0
    for result in payload["results"]:
        assert result["within"], result
        if result["applicable"]:
            assert result["selected"] == [result["expected"]], result
            checked += 1
    assert checked >= len(payload["reps"])
