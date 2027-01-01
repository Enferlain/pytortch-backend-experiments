"""Producer-independent artifact launch (kernel-runtime spec, task 2.1)."""

import json
import subprocess
import sys

import pytest
import torch

from cubecl_torch.compiler import nvrtc
from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.runtime import rules
from cubecl_torch.runtime.artifact import KernelArtifact, TensorParam
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.runtime.native import NATIVE
from cubecl_torch.testing.fixtures import (
    REPO,
    STAGE0_PTX,
    captured,
    native_launches,
    stage0_sin_plus_one,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_stage0_source_matches_audited_build(tmp_path):
    """The frozen Stage 0 PTX is what the audited build's source compiles to, under
    the frozen artifact's NVRTC flags. The CUDA text may change across CubeCL pins
    (at fed6c0c0 it declares an unused flag local) while the PTX stays the same."""
    compiler = NATIVE / "target/release/cubecl-torch-compiler"
    subprocess.run(
        [str(compiler), str(tmp_path), "cpp"], check=True, capture_output=True
    )
    numerics = nvrtc.Numerics(fp_contract=False, exact_division=True)
    ptx = nvrtc.compile_ptx(
        (tmp_path / "kernel.cu").read_text(), tmp_path, (8, 6), numerics=numerics
    )
    assert ptx == STAGE0_PTX.read_bytes()


def test_non_default_stream_ordering():
    kernel = LoadedKernel(stage0_sin_plus_one())
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Producer, kernel and consumer all on the non-default current stream.
        x = torch.randn(4097, device="cuda").mul_(3)
        y = torch.empty_like(x)
        kernel((x.numel(),), x, y)
        consumer = y * 2
    stream.synchronize()
    torch.testing.assert_close(consumer, (torch.sin(x) + 1) * 2, rtol=0, atol=1e-6)
    assert kernel.launch_count == 1


def test_empty_extent_launches_nothing():
    kernel = LoadedKernel(stage0_sin_plus_one())
    x = torch.empty(0, device="cuda")
    kernel((0,), x, torch.empty_like(x))
    assert kernel.launch_count == 0


def test_contract_round_trip():
    artifact = stage0_sin_plus_one()
    again = type(artifact).from_contract(
        json.loads(artifact.contract_json()), artifact.ptx
    )
    assert again == artifact


LAYER_SCRIPT = """
import json, sys, torch
from cubecl_torch.runtime.launch import LoadedKernel
from cubecl_torch.testing.fixtures import stage0_sin_plus_one
x = torch.randn(1000, device="cuda")
y = torch.empty_like(x)
LoadedKernel(stage0_sin_plus_one())((x.numel(),), x, y)
torch.cuda.synchronize()
assert torch.allclose(y, torch.sin(x) + 1, rtol=0, atol=1e-6)
print(json.dumps(sorted(sys.modules)))
"""


def test_launch_loads_no_upper_layer():
    out = subprocess.run(
        [sys.executable, "-c", LAYER_SCRIPT],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    loaded = json.loads(out.splitlines()[-1])
    forbidden = (
        "torch._inductor",
        "torch._dynamo",
        "cubecl_torch.compiler",
        "cubecl_torch.inductor",
        "cubecl_torch.ops",
    )
    assert not [m for m in loaded if m.startswith(forbidden)]


@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 1_048_583])
def test_tails_and_output_canaries(n):
    kernel = LoadedKernel(stage0_sin_plus_one())
    x = torch.randn(n, device="cuda")
    # Sentinels around an output view detect tail writes beyond logical N.
    backing = torch.full((n + 2,), -1234.0, device="cuda")
    y = backing[1:-1]
    kernel((n,), x, y)
    torch.testing.assert_close(y, torch.sin(x) + 1, rtol=2e-6, atol=2e-6)
    assert backing[[0, n + 1]].tolist() == [-1234.0, -1234.0]


def test_special_values():
    kernel = LoadedKernel(stage0_sin_plus_one())
    special = [float("nan"), float("inf"), -float("inf"), -0.0, 0.0, 1e-30, -1e-30]
    ordinary = [-3.14159265, 3.14159265, -1000, 1000, 1e10, -1e10]
    x = torch.tensor([*special, *ordinary], device="cuda")
    y = torch.empty_like(x)
    kernel((x.numel(),), x, y)
    torch.testing.assert_close(
        y, torch.sin(x) + 1, rtol=2e-6, atol=2e-6, equal_nan=True
    )


@pytest.mark.parametrize(
    ("case_name", "torch_dtype", "width", "expected_align"),
    [
        ("add-float32", torch.float32, 4, 16),
        ("add-float16", torch.float16, 4, 8),
    ],
)
def test_direct_vector_artifact_enforces_alignment_before_enqueue(
    tmp_path, case_name, torch_dtype, width, expected_align
):
    """Direct LoadedKernel launches (no launch_check) enforce mandatory vector alignment."""
    plan = PhysicalCandidate("vector_pointwise", (128, 1, 1), width).to_dict()
    compiled = compile_descriptor(
        captured(case_name), plan, cache=ArtifactCache(tmp_path)
    )
    artifact = compiled.artifact
    assert [t.alignment for t in artifact.tensors] == [expected_align, expected_align]

    # Alignment round-trips cleanly through contract JSON.
    round_trip = KernelArtifact.from_contract(
        json.loads(artifact.contract_json()), artifact.ptx
    )
    assert round_trip == artifact
    assert [t.alignment for t in round_trip.tensors] == [expected_align, expected_align]

    kernel = LoadedKernel(round_trip)
    assert kernel.launch_check is None

    n = 257
    x_buf = torch.randn(n + 8, device="cuda", dtype=torch_dtype)
    y_buf = torch.empty(n + 8, device="cuda", dtype=torch_dtype)
    aligned_x = x_buf[:n]
    aligned_y = y_buf[:n]
    misaligned_x = x_buf[1 : n + 1]
    misaligned_y = y_buf[1 : n + 1]
    assert aligned_x.data_ptr() % expected_align == 0
    assert aligned_y.data_ptr() % expected_align == 0
    assert misaligned_x.data_ptr() % expected_align != 0
    assert misaligned_y.data_ptr() % expected_align != 0

    before_global = native_launches()
    with pytest.raises(LaunchContractError, match="misaligned") as exc_in:
        kernel((n,), misaligned_x, aligned_y)
    assert exc_in.value.kind == "layout"
    assert kernel.launch_count == 0 and native_launches() == before_global

    with pytest.raises(LaunchContractError, match="misaligned") as exc_out:
        kernel((n,), aligned_x, misaligned_y)
    assert exc_out.value.kind == "layout"
    assert kernel.launch_count == 0 and native_launches() == before_global

    kernel((n,), aligned_x, aligned_y)
    torch.cuda.synchronize()
    assert kernel.launch_count == 1
    torch.testing.assert_close(aligned_y, aligned_x + 1, rtol=0, atol=0)


def test_direct_vector_reduction_artifact_enforces_input_alignment_only(tmp_path):
    """Schema-3 vector reduction aligns vectorized row inputs (16 B) while keeping outer outputs scalar (1 B)."""
    plan = PhysicalCandidate(
        "plane_shared", (256, 1, 1), vector_width=4, plane_width=32
    ).to_dict()
    compiled = compile_descriptor(
        captured("row_sum-float32"), plan, cache=ArtifactCache(tmp_path)
    )
    artifact = compiled.artifact
    assert [t.alignment for t in artifact.tensors] == [16, 1]

    kernel = LoadedKernel(artifact)
    assert kernel.launch_check is None

    rows, cols = 8, 64
    x_buf = torch.randn(rows * cols + 4, device="cuda", dtype=torch.float32)
    y_buf = torch.empty(rows + 4, device="cuda", dtype=torch.float32)
    aligned_x = x_buf[: rows * cols].view(rows, cols)
    misaligned_x = x_buf[1 : 1 + rows * cols].view(rows, cols)
    misaligned_y = y_buf[1 : 1 + rows]
    assert aligned_x.data_ptr() % 16 == 0
    assert misaligned_x.data_ptr() % 16 != 0
    assert misaligned_y.data_ptr() % 16 != 0

    before_global = native_launches()
    with pytest.raises(LaunchContractError, match="misaligned") as exc:
        kernel((cols, rows), misaligned_x, misaligned_y)
    assert exc.value.kind == "layout"
    assert kernel.launch_count == 0 and native_launches() == before_global

    # Per-row outer output stays scalar (alignment == 1), so aligned_x + misaligned_y succeeds.
    kernel((cols, rows), aligned_x, misaligned_y)
    torch.cuda.synchronize()
    assert kernel.launch_count == 1
    torch.testing.assert_close(misaligned_y, aligned_x.sum(-1), rtol=1e-5, atol=1e-5)


def test_tensor_param_rejects_invalid_alignment():
    for bad in (0, -4, 3, 6, True, "16"):
        with pytest.raises(ValueError, match="alignment"):
            TensorParam(
                "float32",
                (rules.constant(4),),
                (rules.constant(1),),
                rules.constant(0),
                "read",
                alignment=bad,
            )
