"""FP8 storage and conversion qualification (OpenSpec fp8-storage, bead 4x9.11.2)."""

import pytest
import torch

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor import tuning
from cubecl_torch.runtime import rules
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel

FP8_DTYPES = (
    ("float8_e4m3fn", torch.float8_e4m3fn),
    ("float8_e5m2", torch.float8_e5m2),
)


def _rtx3080_or_default_device() -> torch.device:
    for i in range(torch.cuda.device_count()):
        if "3080" in torch.cuda.get_device_name(i):
            return torch.device(f"cuda:{i}")
    return torch.device("cuda:0")


def _fp8_copy_descriptor(dtype_name: str) -> dict:
    """Dynamic schema-4 descriptor for ``y = x`` in ``dtype_name``."""
    n = rules.scalar(0)
    buf = {
        "dtype": dtype_name,
        "offset": rules.constant(0),
        "size": [n],
        "stride": [rules.constant(1)],
    }
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n,
        "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
        "buffers": [{"access": "read", **buf}, {"access": "write", **buf}],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": {"op": "linear"},
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
            },
            {
                "op": "store",
                "args": ["x"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
            },
        ],
    }


def _fp8_copy_descriptor_with_offset(dtype_name: str) -> dict:
    """Dynamic schema-4 descriptor where output storage offset is scalar 1."""
    n = rules.scalar(0)
    off = rules.scalar(1)
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n,
        "scalars": [
            {"id": 0, "dtype": "int64", "positive": True},
            {"id": 1, "dtype": "int64", "positive": False},
        ],
        "buffers": [
            {
                "access": "read",
                "dtype": dtype_name,
                "offset": rules.constant(0),
                "size": [n],
                "stride": [rules.constant(1)],
            },
            {
                "access": "write",
                "dtype": dtype_name,
                "offset": off,
                "size": [n],
                "stride": [rules.constant(1)],
            },
        ],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": {"op": "linear"},
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
            },
            {
                "op": "store",
                "args": ["x"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
            },
        ],
    }


@pytest.mark.parametrize(("dtype_name", "torch_dtype"), FP8_DTYPES)
def test_tuning_compare_and_exclusion_on_fp8_tensors(dtype_name, torch_dtype):
    """Direct unit tests of tuning.compare() (contiguous & strided) and tuning.exclusion() on FP8."""
    semantic = {"schema": 4}
    all_codes = torch.arange(256, dtype=torch.uint8).view(torch_dtype)
    other_same = all_codes.clone()
    tuning.compare(all_codes, other_same, semantic)

    # Empty FP8 tensors compare equal without error.
    empty = torch.empty(0, dtype=torch_dtype)
    tuning.compare(empty, empty.clone(), semantic)

    # Non-contiguous (strided/transposed) FP8 tensors compare exact encoded bits.
    grid = all_codes.view(16, 16).t()
    assert not grid.is_contiguous()
    tuning.compare(grid, grid.clone(), semantic)

    # Single-bit discrepancy (+0.0 vs -0.0, or +NaN vs -NaN) MUST fail compare().
    for idx, alt_byte in ((0x00, 0x80), (0x7F, 0xFF), (0x38, 0x39)):
        bad_u8 = torch.arange(256, dtype=torch.uint8)
        bad_u8[idx] = alt_byte
        bad = bad_u8.view(torch_dtype)
        with pytest.raises(AssertionError):
            tuning.compare(bad, all_codes, semantic)
        with pytest.raises(AssertionError):
            tuning.compare(bad.view(16, 16).t(), grid, semantic)

    # Multi-chunk path (monkeypatched chunk limit) catches mismatch in a later chunk.
    orig_chunk = tuning._COMPARE_CHUNK_ELEMS
    try:
        tuning._COMPARE_CHUNK_ELEMS = 64
        tuning.compare(all_codes, other_same, semantic)
        late_u8 = torch.arange(256, dtype=torch.uint8)
        late_u8[200] ^= 0x01
        with pytest.raises(AssertionError):
            tuning.compare(late_u8.view(torch_dtype), all_codes, semantic)
    finally:
        tuning._COMPARE_CHUNK_ELEMS = orig_chunk

    # Mismatched dtype or shape fails compare().
    other_fp8 = (
        torch.float8_e5m2 if torch_dtype == torch.float8_e4m3fn else torch.float8_e4m3fn
    )
    with pytest.raises(AssertionError):
        tuning.compare(all_codes, all_codes.view(torch.uint8).view(other_fp8), semantic)
    with pytest.raises(AssertionError):
        tuning.compare(all_codes, all_codes[:128], semantic)

    # tuning.exclusion() safely computes max_abs_difference on FP8 without crashing.
    a_vals = torch.tensor([1.0, 2.0, float("nan")], dtype=torch.float32).to(torch_dtype)
    b_vals = torch.tensor([1.0, 4.0, float("nan")], dtype=torch.float32).to(torch_dtype)
    rec = tuning.exclusion(a_vals, b_vals, semantic, AssertionError("fp8 mismatch"))
    assert rec["correctness"] is False
    assert rec["excluded"] == tuning.EXCLUDED
    assert rec["max_abs_difference"] == pytest.approx(2.0)
    assert rec["reason"] == "fp8 mismatch"

    # All-NaN exclusion reports max_abs_difference=None cleanly.
    nan_only = torch.tensor([0x7F, 0xFF], dtype=torch.uint8).view(torch_dtype)
    rec_nan = tuning.exclusion(nan_only, nan_only, semantic, AssertionError("nan diff"))
    assert rec_nan["max_abs_difference"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(("dtype_name", "torch_dtype"), FP8_DTYPES)
def test_loaded_kernel_fp8_abi_guards(tmp_path, dtype_name, torch_dtype):
    """Direct LoadedKernel ABI enforcement for FP8 tensors (dtype, alignment, span, alias)."""
    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path)
    other_fp8 = (
        torch.float8_e5m2 if torch_dtype == torch.float8_e4m3fn else torch.float8_e4m3fn
    )

    # 1. Scalar kernel: dtype mismatch, alias refusal, and valid launch.
    scalar_desc = _fp8_copy_descriptor(dtype_name)
    scalar_plan = PhysicalCandidate(
        "scalar_pointwise_baseline", (256, 1, 1), 1
    ).to_dict()
    compiled_scalar = compile_descriptor(
        scalar_desc, scalar_plan, device=dev, cache=cache
    )
    kernel = LoadedKernel(compiled_scalar.artifact, device=dev)

    x_ok = torch.arange(256, dtype=torch.uint8, device=dev).view(torch_dtype)
    y_ok = torch.empty_like(x_ok)
    kernel((256,), x_ok, y_ok)
    torch.cuda.synchronize(dev)
    assert torch.equal(y_ok.view(torch.uint8), x_ok.view(torch.uint8))
    assert kernel.launch_count == 1

    # Wrong 1-byte dtype (other FP8, uint8, int8) refused before enqueue.
    for wrong_dtype in (other_fp8, torch.uint8, torch.int8):
        wrong_in = x_ok.view(torch.uint8).view(wrong_dtype)
        with pytest.raises(LaunchContractError) as exc:
            kernel((256,), wrong_in, y_ok)
        assert exc.value.kind == "dtype"
        wrong_out = y_ok.view(torch.uint8).view(wrong_dtype)
        with pytest.raises(LaunchContractError) as exc:
            kernel((256,), x_ok, wrong_out)
        assert exc.value.kind == "dtype"

    # Output aliasing input refused before enqueue.
    with pytest.raises(LaunchContractError) as exc:
        kernel((256,), x_ok, x_ok)
    assert exc.value.kind == "alias"
    assert kernel.launch_count == 1

    # 2. Vector kernels (width = 2, 4, 8): mandatory TensorParam.alignment enforced pre-enqueue.
    for width in (2, 4, 8):
        vec_plan = PhysicalCandidate("vector_pointwise", (256, 1, 1), width).to_dict()
        compiled_vec = compile_descriptor(
            scalar_desc, vec_plan, device=dev, cache=cache
        )
        assert compiled_vec.artifact.tensors[0].alignment == width
        assert compiled_vec.artifact.tensors[1].alignment == width
        vec_kernel = LoadedKernel(compiled_vec.artifact, device=dev)

        base_in = torch.arange(256 + 16, dtype=torch.uint8, device=dev).view(
            torch_dtype
        )
        base_out = torch.empty_like(base_in)
        # Aligned launch succeeds.
        vec_kernel((256,), base_in[:256], base_out[:256])
        torch.cuda.synchronize(dev)
        assert torch.equal(
            base_out[:256].view(torch.uint8), base_in[:256].view(torch.uint8)
        )
        assert vec_kernel.launch_count == 1

        # Shifted input or output by 1 byte violates alignment and is refused before enqueue.
        misaligned_in = base_in[1 : 1 + 256]
        misaligned_out = base_out[1 : 1 + 256]
        with pytest.raises(LaunchContractError) as exc:
            vec_kernel((256,), misaligned_in, base_out[:256])
        assert exc.value.kind == "layout"
        with pytest.raises(LaunchContractError) as exc:
            vec_kernel((256,), base_in[:256], misaligned_out)
        assert exc.value.kind == "layout"
        assert vec_kernel.launch_count == 1

    # 3. Undersized backing-storage byte span refused before enqueue.
    off_desc = _fp8_copy_descriptor_with_offset(dtype_name)
    compiled_off = compile_descriptor(off_desc, scalar_plan, device=dev, cache=cache)
    off_kernel = LoadedKernel(compiled_off.artifact, device=dev)

    # Create a tensor whose declared logical view claims offset 8 + 16 bytes on a 16-byte storage.
    small_storage = torch.empty(16, dtype=torch.uint8, device=dev).untyped_storage()
    undersized_view = torch.empty(0, dtype=torch_dtype, device=dev).set_(
        small_storage, storage_offset=8, size=(16,), stride=(1,)
    )
    valid_in = torch.arange(16, dtype=torch.uint8, device=dev).view(torch_dtype)
    with pytest.raises(LaunchContractError) as exc:
        off_kernel((16, 8), valid_in, undersized_view)
    assert exc.value.kind == "layout"
    assert off_kernel.launch_count == 0
