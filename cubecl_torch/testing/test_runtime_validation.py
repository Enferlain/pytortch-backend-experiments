"""Contract-driven launch validation: one refusal per mismatch class (task 2.2)."""

import pytest
import torch

from cubecl_torch.runtime import rules, validation
from cubecl_torch.runtime.artifact import TensorParam
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.testing.fixtures import EXTENT_LIMIT, run_python, stage0_sin_plus_one

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def kernel():
    return LoadedKernel(stage0_sin_plus_one())


def refused(kind, kernel, scalars, *tensors):
    with pytest.raises(LaunchContractError, match=f"{kind} mismatch") as error:
        kernel(scalars, *tensors)
    assert error.value.kind == kind
    assert kernel.launch_count == 0


def test_device(kernel):
    x = torch.randn(64)
    refused("device", kernel, (64,), x, torch.empty(64, device="cuda"))
    if torch.cuda.device_count() > 1:
        x = torch.randn(64, device="cuda:1")
        refused("device", kernel, (64,), x, torch.empty(64, device="cuda"))


def test_dtype(kernel):
    x = torch.randn(64, device="cuda", dtype=torch.float16)
    refused("dtype", kernel, (64,), x, torch.empty(64, device="cuda"))


def test_strides(kernel):
    x = torch.randn(128, device="cuda")[::2]
    refused("layout", kernel, (64,), x, torch.empty(64, device="cuda"))


def test_layout_matches_size_one_and_empty_dims():
    """Bead 8q7: size-1 and empty-tensor strides do not affect addressing."""
    # Exact SDXL R10 view mismatch: size[0] == 1 so dim-0 stride is irrelevant.
    assert validation.layout_matches(
        (1, 1280, 32, 32),
        (1966080, 1024, 32, 1),
        (1, 1280, 32, 32),
        (1310720, 1024, 32, 1),
    )
    assert validation.layout_matches(
        (1, 16, 1, 8), (0, 8, 999, 1), (1, 16, 1, 8), (128, 8, 8, 1)
    )
    # 0-d scalar tensor.
    assert validation.layout_matches((), (), (), ())
    # Empty tensor: any non-negative strides match for identical shape.
    assert validation.layout_matches((4, 0), (0, 1), (4, 0), (1, 1))
    assert not validation.layout_matches((4, 0), (0, 1), (4, 1), (1, 1))
    assert not validation.layout_matches((4, 0), (-1, 1), (4, 0), (1, 1))
    # Any size > 1 stride difference must still be rejected.
    assert not validation.layout_matches(
        (2, 1280, 32, 32),
        (1966080, 1024, 32, 1),
        (2, 1280, 32, 32),
        (1310720, 1024, 32, 1),
    )
    assert not validation.layout_matches(
        (1, 1280, 32, 32),
        (1966080, 2048, 32, 1),
        (1, 1280, 32, 32),
        (1310720, 1024, 32, 1),
    )
    # Negative runtime or expected strides on size-1 dims are still rejected.
    assert not validation.layout_matches((1, 8), (-1, 1), (1, 8), (8, 1))
    assert not validation.layout_matches((1, 8), (8, 1), (1, 8), (-1, 1))


def test_size_one_stride_variation_accepted_in_loaded_kernel_and_compiled_inductor(
    tmp_path,
):
    """Bead 8q7: size-1 dimension stride variation executes cleanly (SDXL R10 pattern)."""
    # 1. Direct LoadedKernel with 4D guard (1, 1280, 32, 32)/(1310720, 1024, 32, 1)
    #    invoked on channel-sliced view with stride (1966080, 1024, 32, 1).
    base_art = stage0_sin_plus_one()
    shape = (1, 1280, 32, 32)
    guard_stride = (1310720, 1024, 32, 1)
    n = 1 * 1280 * 32 * 32
    param = TensorParam(
        "float32",
        tuple(rules.constant(d) for d in shape),
        tuple(rules.constant(s) for s in guard_stride),
        rules.constant(0),
    )
    k4d = LoadedKernel(
        base_art.__class__(**{**base_art.__dict__, "tensors": (param, param)})
    )
    big = torch.randn(1, 1920, 32, 32, device="cuda")
    sliced = big[:, :1280]
    assert tuple(sliced.shape) == shape
    assert tuple(sliced.stride()) == (1966080, 1024, 32, 1)
    out = torch.empty(shape, device="cuda")
    k4d((n,), sliced, out)
    assert torch.allclose(out, torch.sin(sliced) + 1.0, atol=1e-5, rtol=1e-5)

    # Non-unit dim stride mismatch on the same 4D kernel must still be refused.
    bad = torch.randn(1, 1280, 32, 64, device="cuda")[..., ::2]
    with pytest.raises(LaunchContractError) as err:
        k4d((n,), bad, out)
    assert err.value.kind == "layout"

    # 2. End-to-end torch.compile (Inductor -> CubeCL) compiled on contiguous
    #    (1, 64, 16, 16) and called on a channel-sliced view with larger dim-0 stride.
    result = run_python(
        """
import functools

def fn(x):
    return torch.sin(x) + 1.0

backend = functools.partial(ci.compile_backend, tuning="baseline")
compiled = torch.compile(fn, backend=backend)

x_contig = torch.randn(1, 64, 16, 16, device="cuda")
y1 = compiled(x_contig)

big = torch.randn(1, 96, 16, 16, device="cuda")
x_sliced = big[:, :64]
assert tuple(x_sliced.shape) == (1, 64, 16, 16)
assert tuple(x_sliced.stride()) == (96 * 16 * 16, 16 * 16, 16, 1)
y2 = compiled(x_sliced)

print(json.dumps({
    "m1": torch.allclose(y1, fn(x_contig), atol=1e-5, rtol=1e-5),
    "m2": torch.allclose(y2, fn(x_sliced), atol=1e-5, rtol=1e-5),
}))
""",
        tmp_path,
    )
    assert result == {"m1": True, "m2": True}


def test_offset():
    # Contract reads 8 elements past the pointer: a 64-element tensor is too short.
    artifact = stage0_sin_plus_one()
    shifted = TensorParam(
        "float32", (rules.scalar(0),), (rules.constant(1),), rules.constant(8)
    )
    kernel = LoadedKernel(
        artifact.__class__(
            **{**artifact.__dict__, "tensors": (shifted, artifact.tensors[1])}
        )
    )
    x = torch.randn(64, device="cuda")
    refused("layout", kernel, (64,), x, torch.empty(64, device="cuda"))


def test_extent_range(kernel):
    n = EXTENT_LIMIT + 1
    x = torch.empty(n, device="cuda")
    refused("extent", kernel, (n,), x, torch.empty_like(x))


def test_output_extent(kernel):
    x = torch.randn(64, device="cuda")
    # Scalars and the input agree; the output is shorter than the declared numel.
    with pytest.raises(LaunchContractError) as error:
        kernel((64,), x, torch.empty(32, device="cuda"))
    assert error.value.kind == "extent"


def test_alias(kernel):
    x = torch.randn(64, device="cuda")
    refused("alias", kernel, (64,), x, x)
