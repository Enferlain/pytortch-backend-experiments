"""Descriptor compilation without Inductor and live plan binding/launch contracts."""

import json
import subprocess
import sys

import pytest
import torch

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.nvrtc import STAGE5
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LoadedKernel
from cubecl_torch.testing.fixtures import REPO, descriptor, tensors_for

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HAND_AUTHORED = """
import json, sys, torch
from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LoadedKernel
from cubecl_torch.testing.fixtures import sin_plus_one_descriptor
compiled = compile_descriptor(
    sin_plus_one_descriptor(), PhysicalCandidate("scalar_pointwise_baseline").to_dict(), 0,
    cache=ArtifactCache(sys.argv[1]),
)
kernel = LoadedKernel(compiled.artifact)
for n in (1, 1000, 70001):
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    kernel((n,), x, y)
    torch.testing.assert_close(y, torch.sin(x) + 1, rtol=0, atol=1e-6)
print(json.dumps(sorted(sys.modules)))
"""


def test_hand_authored_descriptor_without_inductor(tmp_path):
    out = subprocess.run(
        [sys.executable, "-c", HAND_AUTHORED, str(tmp_path)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    loaded = json.loads(out.splitlines()[-1])
    forbidden = (
        "torch._inductor",
        "torch._dynamo",
        "cubecl_torch.inductor",
        "cubecl_torch.ops",
    )
    assert not [m for m in loaded if m.startswith(forbidden)]


def plan(strategy, *args, **fields):
    return PhysicalCandidate(strategy, *args, **fields).to_dict()


CASES = [
    # (descriptor, plan, newly seen scalars)
    ("pointwise_strided", plan("scalar_pointwise_baseline"), (3, 4099)),
    ("pointwise_strided", plan("scalar_pointwise", (64, 1, 1)), (2, 777)),
    ("vector", plan("vector_pointwise", (256, 1, 1), 8), (8200,)),
    ("reduction", plan("shared_tree_reduction_baseline"), (37, 129)),
    ("reduction", plan("shared_tree_compensated"), (5, 5000)),
    ("column", plan("bounded_column_pointwise"), (257, 64)),
    (
        "final9",
        plan(
            "independent_planes_final9",
            (32, 4, 1),
            outputs_per_workgroup=4,
            plane_width=32,
        ),
        (13,),
    ),
]


@pytest.mark.parametrize(
    ("name", "physical", "scalars"),
    CASES,
    ids=[c[0] + "-" + c[1]["strategy"] for c in CASES],
)
def test_binding_compiles_and_launches_plans(tmp_path, name, physical, scalars):
    """Live replacement for retired Stage 5 parity (Stage 5 equivalence was
    retired 2026-10-25 in 7f096e0ea and historic stage0/target binaries are no
    longer built): verifies direct descriptor compilation, launch contract
    validation, block geometry, finite outputs, and bitwise determinism."""
    semantic = descriptor(name)
    tensors = tensors_for(semantic, scalars)
    compiled = compile_descriptor(
        semantic, physical, 0, cache=ArtifactCache(tmp_path), numerics=STAGE5
    )
    kernel = LoadedKernel(compiled.artifact)
    key, n, pointers, grid = kernel._validate(scalars, tensors)
    assert n > 0
    assert len(pointers) == len(tensors)
    assert grid > 0 if isinstance(grid, int) else all(g > 0 for g in grid)
    assert compiled.artifact.launch.block == tuple(physical["workgroup"])
    assert len(key[0]) == len(tensors)
    assert key[1][1 : 1 + len(scalars)] == scalars

    first = torch.full_like(tensors[-1], float("nan"))
    second = torch.full_like(tensors[-1], float("inf"))
    kernel(scalars, *tensors[:-1], first)
    kernel(scalars, *tensors[:-1], second)
    torch.cuda.synchronize()
    assert torch.isfinite(first).all()
    assert torch.equal(first.view(torch.uint8), second.view(torch.uint8))
