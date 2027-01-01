"""FP8 storage and conversion qualification (OpenSpec fp8-storage, bead 4x9.11.2).

Covers Group 2 (Tasks 2.3) and Group 3 (Tasks 3.1 & 3.2):
- Direct unit tests of `tuning.compare()` (contiguous & strided) and `tuning.exclusion()` on FP8
- Direct `LoadedKernel` FP8 ABI refusal tests (dtype, alignment, span, alias)
- Independent raw-bit 16-bit/32-bit `Fraction` oracle + separate `f16`/`bf16 -> f32` widening check
- All 256 FP8 decode codes (`fp8 -> f32/f16/bf16`) with reconciled signed canonical NaN / `ddu` assertions
- All 256 storage-identity/select/masked/constant/bitcast codes (`clone`, `where`, `F.pad`, `full`, bitcasts)
- Exhaustive 65,536-pattern `f16`/`bf16 -> fp8` and symmetric mirrored + all-finite + randomized `f32 -> fp8`
  (both PyTorch defaults and explicit non-PyTorch `e5m2` `saturate_finite`)
- `fp8 <-> bool/int8/uint8/int16/int32/int64` conversions
- Non-atomic indirect gathers/scatters over FP8 tables and RNG-to-FP8 stores
- End-to-end `x.to(fp8).to(f32).sum(-1)` proving `fusion_allowed` keeps transient-FP8 pointwise unfused
- Explicit refusal tests for out-of-scope FP8 ops, reductions, `atomic_add`, and `f64 -> fp8`
- Constant-folded vs. runtime equivalence (including `-NaN` decode to `0xffc00000`)
- Single-kernel dual-policy (`saturate_finite` vs. `overflow_to_inf`) CSE separation & distinct cache keys
- Scalar vs. vectorized (`width = 1, 2, 4, 8`) equivalence across aligned/shifted pointers, tail extents
  with surrounding storage canaries, and mixed-width kernels
- Fused conversion chains (`f32 -> fp8 -> f32`, `f32 -> f16/bf16 -> fp8`, `fp8 -> f16/bf16 -> fp8`,
  `e4m3fn <-> e5m2` round trips) verifying required intermediate rounding barriers
- `torch.compile(..., tuning="first_use")` multi-candidate selection & PTX zero-`cuda_fp8`/zero-`.f64` audit
"""

import re

import pytest
import torch

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor import tuning
from cubecl_torch.runtime import rules
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.testing.fixtures import run_python
from cubecl_torch.testing.harnesses import fp8_probe

FP8_DTYPES = (
    ("float8_e4m3fn", torch.float8_e4m3fn),
    ("float8_e5m2", torch.float8_e5m2),
)

_SUBPROCESS_DEVICE_HELPER = """
from cubecl_torch.testing.fixtures import native_launches

def _pick_device():
    for i in range(torch.cuda.device_count()):
        if "3080" in torch.cuda.get_device_name(i):
            torch.cuda.set_device(i)
            return torch.device(f"cuda:{i}")
    torch.cuda.set_device(0)
    return torch.device("cuda:0")

DEV = _pick_device()

def compile_and_run(fn, *args, tuning="baseline", require_launch=True):
    torch._dynamo.reset()
    backend = (
        ci.compile_backend
        if tuning == "first_use"
        else (lambda gm, inp: ci.compile_backend(gm, inp, tuning=tuning))
    )
    compiled = torch.compile(fn, backend=backend)
    got1 = compiled(*args)
    torch.cuda.synchronize(DEV)
    before = native_launches()
    got2 = compiled(*args)
    torch.cuda.synchronize(DEV)
    launches = native_launches() - before
    if require_launch:
        assert launches > 0, f"expected native CubeCL launch, got {launches}"
    assert got1.dtype == got2.dtype and got1.shape == got2.shape
    if got1.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        assert torch.equal(
            got1.contiguous().view(torch.uint8),
            got2.contiguous().view(torch.uint8),
        )
    elif got1.dtype.is_floating_point:
        bits_dt = torch.int32 if got1.dtype == torch.float32 else torch.int16
        assert torch.equal(
            got1.contiguous().view(bits_dt),
            got2.contiguous().view(bits_dt),
        )
    else:
        assert torch.equal(got1, got2)
    return got1, launches
"""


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


def _f32_to_fp8_descriptor(dtype_name: str, overflow: str) -> dict:
    """Dynamic schema-4 descriptor for ``y = cast(x, dtype_name, overflow)``."""
    n = rules.scalar(0)
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n,
        "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
        "buffers": [
            {
                "access": "read",
                "dtype": "float32",
                "offset": rules.constant(0),
                "size": [n],
                "stride": [rules.constant(1)],
            },
            {
                "access": "write",
                "dtype": dtype_name,
                "offset": rules.constant(0),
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
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "y",
                "op": "cast",
                "args": ["x"],
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
                "overflow": overflow,
            },
            {
                "op": "store",
                "args": ["y"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": dtype_name,
                "semantic_dtype": dtype_name,
            },
        ],
    }


def _fp8_to_f32_descriptor(dtype_name: str) -> dict:
    """Dynamic schema-4 descriptor for ``y = cast(x, float32)``."""
    n = rules.scalar(0)
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n,
        "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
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
                "dtype": "float32",
                "offset": rules.constant(0),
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
                "id": "y",
                "op": "cast",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "args": ["y"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
        ],
    }


def _mixed_width_cast_descriptor(
    src_name: str, dst_name: str, overflow: str = "saturate_finite"
) -> dict:
    """Dynamic schema-4 descriptor casting ``src_name -> dst_name``."""
    n = rules.scalar(0)
    cast_op = {
        "id": "y",
        "op": "cast",
        "args": ["x"],
        "dtype": dst_name,
        "semantic_dtype": dst_name,
    }
    if dst_name in ("float8_e4m3fn", "float8_e5m2"):
        cast_op["overflow"] = overflow
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n,
        "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
        "buffers": [
            {
                "access": "read",
                "dtype": src_name,
                "offset": rules.constant(0),
                "size": [n],
                "stride": [rules.constant(1)],
            },
            {
                "access": "write",
                "dtype": dst_name,
                "offset": rules.constant(0),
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
                "dtype": src_name,
                "semantic_dtype": src_name,
            },
            cast_op,
            {
                "op": "store",
                "args": ["y"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": dst_name,
                "semantic_dtype": dst_name,
            },
        ],
    }


# ---------------------------------------------------------------------------
# Group 2.3: Autotuner comparison & direct LoadedKernel ABI enforcement
# ---------------------------------------------------------------------------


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

    # Multi-chunk path (monkeypatched chunk limit) actually splits into multiple chunks
    # and catches a mismatch in a later chunk (F03).
    orig_chunk = tuning._COMPARE_CHUNK_ELEMS
    try:
        tuning._COMPARE_CHUNK_ELEMS = 64
        assert len(list(tuning._iter_chunks(all_codes, other_same))) == 4
        tuning.compare(all_codes, other_same, semantic)
        late_u8 = torch.arange(256, dtype=torch.uint8)
        late_u8[200] ^= 0x01
        with pytest.raises(AssertionError):
            tuning.compare(late_u8.view(torch_dtype), all_codes, semantic)
    finally:
        tuning._COMPARE_CHUNK_ELEMS = orig_chunk

    # F02: Exact comparison for FP8-decoding output graphs (fp8 -> f16/bf16/f32) catches
    # dropped subnormals and NaN sign flips while preserving normal tolerances when
    # subsequent approximate floating-point arithmetic is present.
    decode_f16_sem = _mixed_width_cast_descriptor(dtype_name, "float16")
    subnormal_f16 = torch.tensor([2.0**-16, 1.0], dtype=torch.float16)
    dropped_subnormal_f16 = torch.tensor([0.0, 1.0], dtype=torch.float16)
    tuning.compare(subnormal_f16, subnormal_f16.clone(), decode_f16_sem)
    with pytest.raises(AssertionError):
        tuning.compare(dropped_subnormal_f16, subnormal_f16, decode_f16_sem)

    decode_f32_sem = _mixed_width_cast_descriptor(dtype_name, "float32")
    pnan_f32 = torch.tensor([0x7FC0_0000], dtype=torch.int32).view(torch.float32)
    nnan_f32 = torch.tensor([-0x40_0000], dtype=torch.int32).view(torch.float32)
    tuning.compare(pnan_f32, pnan_f32.clone(), decode_f32_sem)
    with pytest.raises(AssertionError):
        tuning.compare(nnan_f32, pnan_f32, decode_f32_sem)

    # Subsequent approximate arithmetic (add) keeps normal float tolerances.
    decode_then_add_sem = {
        **decode_f32_sem,
        "ops": [
            *decode_f32_sem["ops"][:-1],
            {
                "id": "z",
                "op": "add",
                "args": ["y", "y"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "args": ["z"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
        ],
    }
    approx_a = torch.tensor([1.0, 2.0], dtype=torch.float32)
    approx_b = torch.tensor([1.0 + 1e-7, 2.0], dtype=torch.float32)
    tuning.compare(approx_a, approx_b, decode_then_add_sem)
    with pytest.raises(AssertionError):
        tuning.compare(approx_a, torch.tensor([1.1, 2.0]), decode_then_add_sem)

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


# ---------------------------------------------------------------------------
# Group 3.1: Exhaustive numerical, storage identity, conversions, indirect/RNG, refusals
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_independent_16bit_oracle_and_widening_qualification():
    """Qualify independent raw u16 binary16/bfloat16 decoders and CUDA widening separately (F03)."""
    dev = _rtx3080_or_default_device()
    summary = fp8_probe.qualify_16bit_widening_to_f32(torch, dev)
    assert summary["float16"]["non_nan_mismatches"] == 0
    assert summary["float16"]["pos_nan_preserved"] == 1023
    # Documented `ddu` behavior: CUDA __half2float canonicalizes all 1,023 negative f16 NaNs to +qNaN.
    assert summary["float16"]["neg_nan_canonicalized_pos"] == 1023
    assert summary["float16"]["neg_nan_preserved"] == 0

    assert summary["bfloat16"]["non_nan_mismatches"] == 0
    assert summary["bfloat16"]["pos_nan_preserved"] == 127
    # bfloat16 -> float32 is a bit-shift and preserves all 127 negative NaN signs.
    assert summary["bfloat16"]["neg_nan_preserved"] == 127
    assert summary["bfloat16"]["neg_nan_canonicalized_pos"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_all_256_decode_and_storage_ops(tmp_path):
    """Exhaustive 256-code FP8 decode (f32/f16/bf16), storage identity, select, masked, constants, and bitcasts."""
    code = (
        _SUBPROCESS_DEVICE_HELPER
        + """
import math
import torch.nn.functional as F
from cubecl_torch.testing.harnesses import fp8_probe

codes_u8 = torch.arange(256, dtype=torch.uint8, device=DEV)

for fmt, fp8_dt in (("e4m3fn", torch.float8_e4m3fn), ("e5m2", torch.float8_e5m2)):
    x = codes_u8.view(fp8_dt)

    # 1. Decode all 256 codes -> float32, float16, bfloat16
    got_f32, _ = compile_and_run(lambda t: t.to(torch.float32), x)
    want_f32 = x.to(torch.float32)
    got_u32 = [v & 0xFFFFFFFF for v in got_f32.view(torch.int32).cpu().tolist()]
    want_u32 = [v & 0xFFFFFFFF for v in want_f32.view(torch.int32).cpu().tolist()]
    for c in range(256):
        sign, kind, _ = fp8_probe.decode_fp8_exact(c, fmt)
        ref_u32 = fp8_probe.decode_fp8_to_f32_bits_ref(c, fmt)
        assert got_u32[c] == ref_u32, f"{fmt}->f32 code {c:#04x}: got={got_u32[c]:#010x} ref={ref_u32:#010x}"
        if kind != "nan":
            assert got_u32[c] == want_u32[c], f"{fmt}->f32 non-NaN code {c:#04x}: got={got_u32[c]:#010x} eager={want_u32[c]:#010x}"
        else:
            # Verify NaN classification and preserved sign (vs eager's 0x7ff00000/0x7fffffff payload).
            assert (got_u32[c] >> 31) == sign and (want_u32[c] >> 31) == sign
            assert (got_u32[c] & 0x7FFFFFFF) == 0x7FC00000

    for dst_dt in (torch.float16, torch.bfloat16):
        got_16, _ = compile_and_run(lambda t, d=dst_dt: t.to(d), x)
        want_16 = x.to(dst_dt)
        got_u16 = [v & 0xFFFF for v in got_16.view(torch.int16).cpu().tolist()]
        want_u16 = [v & 0xFFFF for v in want_16.view(torch.int16).cpu().tolist()]
        for c in range(256):
            _, kind, _ = fp8_probe.decode_fp8_exact(c, fmt)
            if kind != "nan":
                assert got_u16[c] == want_u16[c], f"{fmt}->{dst_dt} code {c:#04x}: got={got_u16[c]:#06x} eager={want_u16[c]:#06x}"
            else:
                assert torch.isnan(got_16[c]).item() and torch.isnan(want_16[c]).item()
                # ddu narrowing to f16/bf16 canonicalizes NaN sign to positive on both CubeCL and eager.
                assert (got_u16[c] >> 15) == 0 and (want_u16[c] >> 15) == 0

    # 2. Storage identity: clone preserves all 256 raw bit patterns exactly.
    got_clone, _ = compile_and_run(lambda t: t.clone(), x)
    assert torch.equal(got_clone.view(torch.uint8), codes_u8)

    # 3. Same-dtype FP8 select (torch.where) preserves all 256 codes on both branches.
    y = codes_u8.flip(0).view(fp8_dt)
    mask = (codes_u8 % 3 == 0)
    got_where, _ = compile_and_run(lambda m, a, b: torch.where(m, a, b), mask, x, y)
    want_where = torch.where(mask, x, y)
    assert torch.equal(got_where.view(torch.uint8), want_where.view(torch.uint8))

    # 4. Masked region (F.pad) with finite, -0.0, +NaN, -NaN, and e5m2 ±inf fills.
    pad_cases = [
        (0.0, 0x00),
        (-0.0, 0x80),
        (1.5, 0x3C if fmt == "e4m3fn" else 0x3E),
        (float("nan"), fp8_probe.CUBECL_FP8_NAN_CODE[fmt]),
        (-float("nan"), 0x80 | fp8_probe.CUBECL_FP8_NAN_CODE[fmt]),
    ]
    if fmt == "e5m2":
        pad_cases.extend([(float("inf"), 0x7C), (float("-inf"), 0xFC)])
    else:
        pad_cases.extend([(500.0, 0x7E), (-500.0, 0xFE)])
    for pad_val, expected_fill_byte in pad_cases:
        got_pad, _ = compile_and_run(lambda t, v=pad_val: F.pad(t, (3, 5), value=v), x)
        got_bytes = got_pad.view(torch.uint8)
        assert torch.equal(got_bytes[3:259], codes_u8)
        assert (got_bytes[:3] == expected_fill_byte).all().item(), (fmt, pad_val, got_bytes[:3].tolist())
        assert (got_bytes[259:] == expected_fill_byte).all().item(), (fmt, pad_val, got_bytes[259:].tolist())

    # 5. Sign-preserving FP8 constant materialization (torch.full).
    for fill_val, expected_byte in pad_cases:
        got_full, _ = compile_and_run(
            lambda ref, v=fill_val, d=fp8_dt: torch.full_like(ref, v, dtype=d), x
        )
        assert (got_full.view(torch.uint8) == expected_byte).all().item(), (
            fmt, fill_val, expected_byte, got_full.view(torch.uint8)[:4].tolist()
        )

    # 6. Direct 1-byte bitcasts (fp8 <-> uint8, int8, other_fp8): exact 256/256 bytes.
    # Use a non-trivial pointwise expression (flip/where) so Inductor lowers through
    # generated CubeCL `to_dtype_bitcast` rather than an ATen memcpy fallback.
    other_fp8 = torch.float8_e5m2 if fp8_dt == torch.float8_e4m3fn else torch.float8_e4m3fn
    for mid_dt in (torch.uint8, torch.int8, other_fp8):
        got_bc, _ = compile_and_run(
            lambda t, m=mid_dt, d=fp8_dt: t.view(m).flip(0).view(d), x
        )
        assert torch.equal(got_bc.view(torch.uint8), codes_u8.flip(0))
        got_to_mid, _ = compile_and_run(lambda t, m=mid_dt: t.view(m).flip(0), x)
        assert torch.equal(got_to_mid.view(torch.uint8), codes_u8.flip(0))
        got_from_mid, _ = compile_and_run(
            lambda t, d=fp8_dt: t.flip(0).view(d), x.view(mid_dt)
        )
        assert torch.equal(got_from_mid.view(torch.uint8), codes_u8.flip(0))

print(json.dumps({"ok": True}))
"""
    )
    assert run_python(code, tmp_path)["ok"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_exhaustive_16bit_and_symmetric_f32_encodes(tmp_path):
    """Exhaustive 65,536 f16/bf16 -> fp8 and symmetric+all-finite+randomized f32 -> fp8."""
    # Part 1: torch.compile default PyTorch policies (e4m3fn saturate_finite, e5m2 overflow_to_inf).
    code = (
        _SUBPROCESS_DEVICE_HELPER
        + """
from cubecl_torch.testing.harnesses import fp8_probe

all16_u16 = torch.arange(65536, device=DEV, dtype=torch.int32).to(torch.uint16)

for src_name, src_dt, exact_fn, ref_enc_fn in (
    ("float16", torch.float16, fp8_probe.f16_bits_to_exact, fp8_probe.encode_f16_bits_ref),
    ("bfloat16", torch.bfloat16, fp8_probe.bf16_bits_to_exact, fp8_probe.encode_bf16_bits_ref),
):
    src = all16_u16.view(src_dt)
    for fmt, fp8_dt, ov in (
        ("e4m3fn", torch.float8_e4m3fn, "saturate_finite"),
        ("e5m2", torch.float8_e5m2, "overflow_to_inf"),
    ):
        got, _ = compile_and_run(lambda t, d=fp8_dt: t.to(d), src)
        want = src.to(fp8_dt)
        got_b = got.view(torch.uint8).cpu().tolist()
        want_b = want.view(torch.uint8).cpu().tolist()
        cubecl_nan = fp8_probe.CUBECL_FP8_NAN_CODE[fmt]
        for u16 in range(65536):
            sign, kind, _ = exact_fn(u16)
            ref_byte = ref_enc_fn(u16, fmt, overflow=ov, nan_code=cubecl_nan)
            if kind != "nan":
                assert got_b[u16] == ref_byte, (
                    f"{src_name}->{fmt} u16={u16:#06x}: got={got_b[u16]:#04x} ref={ref_byte:#04x}"
                )
                assert got_b[u16] == want_b[u16], (
                    f"{src_name}->{fmt} u16={u16:#06x}: got={got_b[u16]:#04x} eager={want_b[u16]:#04x}"
                )
            else:
                if src_name == "float16":
                    # ddu: f16->f32 widening canonicalizes all negative f16 NaNs to +qNaN.
                    assert got_b[u16] == cubecl_nan, (
                        f"f16->{fmt} NaN u16={u16:#06x}: got={got_b[u16]:#04x} expected={cubecl_nan:#04x}"
                    )
                    if fmt == "e4m3fn":
                        assert got_b[u16] == want_b[u16]
                else:
                    # bf16->f32 preserves NaN sign on all 254 NaNs.
                    expected_nan = (sign << 7) | cubecl_nan
                    assert got_b[u16] == expected_nan, (
                        f"bf16->{fmt} NaN u16={u16:#06x}: got={got_b[u16]:#04x} expected={expected_nan:#04x}"
                    )
                    if fmt == "e4m3fn":
                        assert got_b[u16] == want_b[u16]
                    else:
                        # Same NaN sign & classification as eager (0x7e/0xfe vs eager 0x7f/0xff).
                        assert (got_b[u16] >> 7) == (want_b[u16] >> 7)

# Symmetric mirrored + all-finite + 2048 seeded randomized f32 -> fp8 cases.
counts = {}
for fmt, fp8_dt, ov in (
    ("e4m3fn", torch.float8_e4m3fn, "saturate_finite"),
    ("e5m2", torch.float8_e5m2, "overflow_to_inf"),
):
    cases = fp8_probe.generate_f32_cases(fmt)
    counts[fmt] = len(cases)
    u32s = [c["u32"] for c in cases]
    i32s = [u - (1 << 32) if u >= (1 << 31) else u for u in u32s]
    src = torch.tensor(i32s, dtype=torch.int32, device=DEV).view(torch.float32)
    got, _ = compile_and_run(lambda t, d=fp8_dt: t.to(d), src)
    want = src.to(fp8_dt)
    got_b = got.view(torch.uint8).cpu().tolist()
    want_b = want.view(torch.uint8).cpu().tolist()
    cubecl_nan = fp8_probe.CUBECL_FP8_NAN_CODE[fmt]
    for idx, c in enumerate(cases):
        ref_byte = fp8_probe.encode_f32_bits_ref(c["u32"], fmt, overflow=ov, nan_code=cubecl_nan)
        assert got_b[idx] == ref_byte, (
            f"f32->{fmt} {c['label']} ({c['u32_hex']}): got={got_b[idx]:#04x} ref={ref_byte:#04x}"
        )
        if c["kind"] != "nan":
            assert got_b[idx] == want_b[idx], (
                f"f32->{fmt} {c['label']} ({c['u32_hex']}): got={got_b[idx]:#04x} eager={want_b[idx]:#04x}"
            )
        else:
            assert (got_b[idx] >> 7) == (want_b[idx] >> 7)

print(json.dumps({"ok": True, "f32_counts": counts}))
"""
    )
    res = run_python(code, tmp_path)
    assert res["ok"] is True
    assert res["f32_counts"]["e4m3fn"] > 2500
    assert res["f32_counts"]["e5m2"] > 2500

    # Part 2: Explicit non-PyTorch `e5m2` `saturate_finite` via direct descriptor API
    # qualified against the `saturate_finite` Fraction oracle (NOT eager CUDA).
    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path / "e5m2_sat")
    desc = _f32_to_fp8_descriptor("float8_e5m2", "saturate_finite")
    plan = PhysicalCandidate("scalar_pointwise_baseline", (256, 1, 1), 1).to_dict()
    compiled = compile_descriptor(desc, plan, device=dev, cache=cache)
    kernel = LoadedKernel(compiled.artifact, device=dev)

    cases = fp8_probe.generate_f32_cases("e5m2")
    u32s = [c["u32"] for c in cases]
    i32s = [u - (1 << 32) if u >= (1 << 31) else u for u in u32s]
    src = torch.tensor(i32s, dtype=torch.int32, device=dev).view(torch.float32)
    out = torch.empty(len(cases), dtype=torch.float8_e5m2, device=dev)
    kernel((len(cases),), src, out)
    torch.cuda.synchronize(dev)
    got_b = out.view(torch.uint8).cpu().tolist()
    cubecl_nan = fp8_probe.CUBECL_FP8_NAN_CODE["e5m2"]
    for idx, c in enumerate(cases):
        ref_byte = fp8_probe.encode_f32_bits_ref(
            c["u32"], "e5m2", overflow="saturate_finite", nan_code=cubecl_nan
        )
        assert got_b[idx] == ref_byte, (
            f"f32->e5m2(saturate_finite) {c['label']} ({c['u32_hex']}): "
            f"got={got_b[idx]:#04x} ref={ref_byte:#04x}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_bool_integer_indirect_rng_and_unfused_reduction(tmp_path):
    """FP8 <-> bool/ints, indirect gather/scatter, RNG-to-FP8 store, and unfused transient-FP8 reduction."""
    code = (
        _SUBPROCESS_DEVICE_HELPER
        + """
codes_u8 = torch.arange(256, dtype=torch.uint8, device=DEV)

for fmt, fp8_dt in (("e4m3fn", torch.float8_e4m3fn), ("e5m2", torch.float8_e5m2)):
    x_all = codes_u8.view(fp8_dt)

    # 1. fp8 -> bool (all 256 codes: ±0.0 -> False, all nonzero/inf/NaN -> True)
    got_bool, _ = compile_and_run(lambda t: t.to(torch.bool), x_all)
    want_bool = x_all.to(torch.bool)
    assert torch.equal(got_bool, want_bool), f"{fmt}->bool mismatch"
    assert not got_bool[0x00].item() and not got_bool[0x80].item()
    assert got_bool[0x7F].item() and got_bool[0xFF].item()

    # 2. bool -> fp8
    b_in = torch.tensor([False, True, True, False] * 16, dtype=torch.bool, device=DEV)
    got_from_b, _ = compile_and_run(lambda t, d=fp8_dt: t.to(d), b_in)
    assert torch.equal(got_from_b.view(torch.uint8), b_in.to(fp8_dt).view(torch.uint8))

    # 3. fp8 -> signed/unsigned integers (in-range finite values + uint8 wrapping)
    in_range_f32 = torch.tensor(
        [-128.0, -64.0, -1.5, -0.0, 0.0, 0.5, 1.5, 16.0, 64.0, 120.0],
        dtype=torch.float32,
        device=DEV,
    ).to(fp8_dt)
    for int_dt in (torch.int8, torch.int16, torch.int32, torch.int64):
        got_i, _ = compile_and_run(lambda t, d=int_dt: t.to(d), in_range_f32)
        assert torch.equal(got_i, in_range_f32.to(int_dt)), f"{fmt}->{int_dt}"
    # uint8: test nonnegative + negative wrapping (via f32 -> i64 -> u8 matching eager CUDA).
    u8_src = torch.tensor(
        [-16.0, -1.0, -0.0, 0.0, 1.0, 42.0, 240.0], dtype=torch.float32, device=DEV
    ).to(fp8_dt)
    got_u8, _ = compile_and_run(lambda t: t.to(torch.uint8), u8_src)
    assert torch.equal(got_u8, u8_src.to(torch.uint8)), f"{fmt}->uint8"

    # 4. signed/unsigned integers -> fp8 (all 256 int8/uint8 + wide int boundaries)
    for int_dt, tensor in (
        (torch.int8, torch.arange(-128, 128, dtype=torch.int8, device=DEV)),
        (torch.uint8, torch.arange(0, 256, dtype=torch.uint8, device=DEV)),
        (
            torch.int16,
            torch.tensor(
                [-32768, -500, -448, -1, 0, 1, 17, 448, 500, 32767],
                dtype=torch.int16,
                device=DEV,
            ),
        ),
        (
            torch.int32,
            torch.tensor(
                [-100000, -61440, -57344, -448, -1, 0, 1, 448, 57344, 60000, 61440, 100000],
                dtype=torch.int32,
                device=DEV,
            ),
        ),
        (
            torch.int64,
            torch.tensor(
                [-1000000, -61440, -448, -1, 0, 1, 448, 60000, 61440, 1000000],
                dtype=torch.int64,
                device=DEV,
            ),
        ),
    ):
        got_fp8, _ = compile_and_run(lambda t, d=fp8_dt: t.to(d), tensor)
        want_fp8 = tensor.to(fp8_dt)
        assert torch.equal(
            got_fp8.view(torch.uint8), want_fp8.view(torch.uint8)
        ), f"{int_dt}->{fmt} mismatch"

    # 5. Non-atomic indirect gather over FP8 table (all 256 codes preserved bit-exact).
    idx = torch.tensor(
        [(i * 73 + 19) % 256 for i in range(512)], dtype=torch.int64, device=DEV
    )
    got_gather, _ = compile_and_run(lambda table, ix: table[ix], x_all, idx)
    assert torch.equal(
        got_gather.view(torch.uint8), x_all[idx].view(torch.uint8)
    ), f"{fmt} indirect gather mismatch"

    # 6. Non-atomic indirect scatter (unique indices) into FP8 buffer.
    perm = torch.randperm(256, device=DEV, dtype=torch.int64)
    def scatter_fn(base, ix, vals):
        return base.index_put((ix,), vals, accumulate=False)
    base = torch.zeros(256, dtype=torch.uint8, device=DEV).view(fp8_dt)
    got_scatter, _ = compile_and_run(scatter_fn, base, perm, x_all)
    want_scatter = scatter_fn(base, perm, x_all)
    assert torch.equal(
        got_scatter.view(torch.uint8), want_scatter.view(torch.uint8)
    ), f"{fmt} indirect scatter mismatch"

    # 7. RNG-to-FP8 store.
    def rng_fp8(n_ref, d=fp8_dt):
        return torch.rand_like(n_ref, dtype=torch.float32).to(d)
    ref_t = torch.empty(1024, dtype=torch.float32, device=DEV)
    torch._dynamo.reset()
    compiled_rng = torch.compile(rng_fp8, backend=ci.compile_backend)
    before = native_launches()
    got_rng = compiled_rng(ref_t)
    torch.cuda.synchronize(DEV)
    assert native_launches() > before
    assert got_rng.dtype == fp8_dt and got_rng.shape == (1024,)
    rng_f32 = got_rng.to(torch.float32)
    assert torch.isfinite(rng_f32).all().item()
    assert (rng_f32 >= 0.0).all().item() and (rng_f32 <= 1.0).all().item()

    # 8. Transient-FP8 producer feeding reduction (F05):
    # (a) When Inductor inlines `t.to(fp8).to(f32)` into the reduction SchedulerNode,
    #     pre_fusion cleanly refuses transient FP8 inside schema-3 reduction.
    x_mat = torch.linspace(-4.0, 4.0, 64 * 128, dtype=torch.float32, device=DEV).view(64, 128)
    torch._dynamo.reset()
    inlined_fn = torch.compile(
        lambda t, d=fp8_dt: t.to(d).to(torch.float32).sum(-1),
        backend=ci.compile_backend,
    )
    inlined_rejected = False
    try:
        inlined_fn(x_mat)
    except Exception as exc:
        inlined_rejected = "UnsupportedCubeCL" in f"{type(exc).__name__}: {exc}"
    assert inlined_rejected, f"expected pre_fusion rejection for inlined transient {fmt} reduction"

    # (b) When the transient-FP8 pointwise producer is a separate SchedulerNode (e.g., also
    #     returned as an output), `fusion_allowed` keeps it unfused from the reduction cleanly
    #     (>= 2 native launches) and matches eager CUDA.
    def separate_producer_and_sum(t, d=fp8_dt):
        q = t.to(d).to(torch.float32)
        return q, q.sum(-1)
    torch._dynamo.reset()
    compiled_sep = torch.compile(
        separate_producer_and_sum,
        backend=lambda gm, inp: ci.compile_backend(gm, inp, tuning="baseline"),
    )
    got_q, got_sum = compiled_sep(x_mat)
    torch.cuda.synchronize(DEV)
    before = native_launches()
    got_q2, got_sum2 = compiled_sep(x_mat)
    torch.cuda.synchronize(DEV)
    launches = native_launches() - before
    assert launches >= 2, f"expected unfused pointwise + reduction (>=2 launches), got {launches}"
    want_q, want_sum = separate_producer_and_sum(x_mat)
    assert torch.equal(got_q.view(torch.int32), want_q.view(torch.int32))
    assert torch.equal(got_q2.view(torch.int32), want_q.view(torch.int32))
    torch.testing.assert_close(got_sum, want_sum, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_sum2, want_sum, rtol=1e-5, atol=1e-5)

print(json.dumps({"ok": True}))
"""
    )
    assert run_python(code, tmp_path)["ok"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_out_of_scope_refusals(tmp_path):
    """Explicit refusal tests for out-of-scope FP8 ops, reductions, atomics, and f64 -> fp8."""
    code = (
        _SUBPROCESS_DEVICE_HELPER
        + """
from cubecl_torch.compiler.errors import UnsupportedCubeCL

def _exception_chain(exc):
    seen = set()
    cur = exc
    out = []
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        out.append(cur)
        cur = (
            getattr(cur, "inner_exception", None)
            or getattr(cur, "__cause__", None)
            or getattr(cur, "__context__", None)
        )
    return out

x_e4 = torch.arange(64, dtype=torch.uint8, device=DEV).view(torch.float8_e4m3fn)
x_e5 = torch.arange(64, dtype=torch.uint8, device=DEV).view(torch.float8_e5m2)
mask = torch.arange(64, device=DEV) % 2 == 0
idx = torch.arange(64, dtype=torch.int64, device=DEV)
x_f64 = torch.linspace(0.0, 1.0, 64, dtype=torch.float64, device=DEV)

# Backend/admission refusals MUST surface UnsupportedCubeCL in their exception chain;
# ops rejected earlier by PyTorch eager/Dynamo meta tracing (e.g. FP8 add/lt/sum)
# MUST raise a recognized PyTorch RuntimeError / NotImplementedError or UnsupportedCubeCL.
refusal_cases = [
    ("fp8_add", lambda a, b: a + b, (x_e4, x_e4), False),
    ("fp8_lt", lambda a, b: a < b, (x_e4, x_e4), False),
    ("fp8_sum_reduction", lambda a: a.sum(-1), (x_e4.view(8, 8),), False),
    ("fp8_max_reduction", lambda a: a.max(-1).values, (x_e5.view(8, 8),), False),
    ("fp8_atomic_add", lambda b, i, v: b.index_put((i,), v, accumulate=True), (x_e4, idx, x_e4), True),
    ("f64_to_fp8", lambda a: a.to(torch.float8_e4m3fn), (x_f64,), True),
    ("where_mixed_fp8", lambda m, a, b: torch.where(m, a, b), (mask, x_e4, x_e5), False),
]

results = {}
for name, fn, args, require_cubecl in refusal_cases:
    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=ci.compile_backend)
    try:
        compiled(*args)
    except Exception as exc:
        chain = _exception_chain(exc)
        has_cubecl = any(isinstance(e, UnsupportedCubeCL) for e in chain)
        has_torch_refusal = any(
            isinstance(e, (RuntimeError, NotImplementedError))
            and not isinstance(e, (AttributeError, NameError, TypeError))
            for e in chain
        )
        if require_cubecl:
            assert has_cubecl, (
                f"{name}: expected UnsupportedCubeCL in chain, got {[type(e).__name__ for e in chain]}: {exc}"
            )
        else:
            assert has_cubecl or has_torch_refusal, (
                f"{name}: unexpected exception type {[type(e).__name__ for e in chain]}: {exc}"
            )
        results[name] = f"{type(exc).__name__} (cubecl={has_cubecl}): {str(exc)[:120]}"
    else:
        raise AssertionError(f"expected refusal for {name}, but it succeeded!")

print(json.dumps({"ok": True, "refusals": results}))
"""
    )
    res = run_python(code, tmp_path)
    assert res["ok"] is True
    assert len(res["refusals"]) == 7


# ---------------------------------------------------------------------------
# Group 3.2: IR-lifecycle, CSE separation, vector canaries, fused chains, first_use, PTX
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_const_folded_vs_runtime_and_dual_policy_cse(tmp_path):
    """Constant-folded vs runtime equivalence (incl. -NaN decode) and single-kernel dual-policy CSE."""
    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path)
    plan = PhysicalCandidate("scalar_pointwise_baseline", (256, 1, 1), 1).to_dict()

    # 1. Constant-folded vs runtime encode across boundary values & both E5M2 policies.
    for dtype_name, torch_dt, policy, literals in (
        (
            "float8_e4m3fn",
            torch.float8_e4m3fn,
            "saturate_finite",
            [0.0, -0.0, 1.0625, 1.1875, 448.0, 500.0, -500.0, "inf", "-inf", "nan"],
        ),
        (
            "float8_e5m2",
            torch.float8_e5m2,
            "saturate_finite",
            [0.0, -0.0, 1.125, 1.375, 57344.0, 61440.0, -61440.0, "inf", "-inf", "nan"],
        ),
        (
            "float8_e5m2",
            torch.float8_e5m2,
            "overflow_to_inf",
            [0.0, -0.0, 1.125, 1.375, 57344.0, 61440.0, -61440.0, "inf", "-inf", "nan"],
        ),
    ):
        rt_desc = _f32_to_fp8_descriptor(dtype_name, policy)
        rt_kernel = LoadedKernel(
            compile_descriptor(rt_desc, plan, device=dev, cache=cache).artifact,
            device=dev,
        )
        f32_vals = [float(v) if isinstance(v, str) else v for v in literals]
        rt_in = torch.tensor(f32_vals, dtype=torch.float32, device=dev)
        rt_out = torch.empty(len(f32_vals), dtype=torch_dt, device=dev)
        rt_kernel((len(f32_vals),), rt_in, rt_out)
        torch.cuda.synchronize(dev)
        rt_bytes = rt_out.view(torch.uint8).cpu().tolist()

        for idx, lit in enumerate(literals):
            cf_desc = {
                "schema": 4,
                "index_dtype": "int64",
                "effects": {"rng": None, "mutation": False},
                "numel": rules.constant(4),
                "scalars": [],
                "buffers": [
                    {
                        "access": "write",
                        "dtype": dtype_name,
                        "offset": rules.constant(0),
                        "size": [rules.constant(4)],
                        "stride": [rules.constant(1)],
                    }
                ],
                "ops": [
                    {
                        "id": "c",
                        "op": "constant",
                        "args": [],
                        "value": lit,
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                    },
                    {
                        "id": "y",
                        "op": "cast",
                        "args": ["c"],
                        "dtype": dtype_name,
                        "semantic_dtype": dtype_name,
                        "overflow": policy,
                    },
                    {
                        "op": "store",
                        "args": ["y"],
                        "buffer": 0,
                        "index": {"op": "linear"},
                        "dtype": dtype_name,
                        "semantic_dtype": dtype_name,
                    },
                ],
            }
            cf_kernel = LoadedKernel(
                compile_descriptor(cf_desc, plan, device=dev, cache=cache).artifact,
                device=dev,
            )
            cf_out = torch.empty(4, dtype=torch_dt, device=dev)
            cf_kernel((), cf_out)
            torch.cuda.synchronize(dev)
            cf_byte = cf_out.view(torch.uint8)[0].item()
            assert cf_byte == rt_bytes[idx], (
                f"{dtype_name} ({policy}) literal {lit!r}: const-folded={cf_byte:#04x} vs runtime={rt_bytes[idx]:#04x}"
            )

    # 2. Constant-folded vs runtime FP8 -NaN decode to f32 (must preserve 0xffc00000!).
    for dtype_name, torch_dt, neg_nan_byte in (
        ("float8_e4m3fn", torch.float8_e4m3fn, 0xFF),
        ("float8_e5m2", torch.float8_e5m2, 0xFE),
    ):
        dec_rt = LoadedKernel(
            compile_descriptor(
                _fp8_to_f32_descriptor(dtype_name), plan, device=dev, cache=cache
            ).artifact,
            device=dev,
        )
        rt_in = torch.tensor([neg_nan_byte], dtype=torch.uint8, device=dev).view(
            torch_dt
        )
        rt_out = torch.empty(1, dtype=torch.float32, device=dev)
        dec_rt((1,), rt_in, rt_out)
        torch.cuda.synchronize(dev)
        rt_bits = rt_out.view(torch.int32).item() & 0xFFFFFFFF
        assert rt_bits == 0xFFC00000

        dec_cf_desc = {
            "schema": 4,
            "index_dtype": "int64",
            "effects": {"rng": None, "mutation": False},
            "numel": rules.constant(4),
            "scalars": [],
            "buffers": [
                {
                    "access": "write",
                    "dtype": "float32",
                    "offset": rules.constant(0),
                    "size": [rules.constant(4)],
                    "stride": [rules.constant(1)],
                }
            ],
            "ops": [
                {
                    "id": "c",
                    "op": "constant",
                    "args": [],
                    "value": "-nan",
                    "dtype": dtype_name,
                    "semantic_dtype": dtype_name,
                },
                {
                    "id": "y",
                    "op": "cast",
                    "args": ["c"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                },
                {
                    "op": "store",
                    "args": ["y"],
                    "buffer": 0,
                    "index": {"op": "linear"},
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                },
            ],
        }
        dec_cf = LoadedKernel(
            compile_descriptor(dec_cf_desc, plan, device=dev, cache=cache).artifact,
            device=dev,
        )
        cf_out = torch.empty(4, dtype=torch.float32, device=dev)
        dec_cf((), cf_out)
        torch.cuda.synchronize(dev)
        cf_bits = cf_out.view(torch.int32)[0].item() & 0xFFFFFFFF
        assert cf_bits == 0xFFC00000, f"{dtype_name} const -NaN decode: {cf_bits:#010x}"

    # 2b. Constant-folded vs runtime cross-FP8 -NaN encode (`e4m3fn(-nan) -> e5m2` and vice versa).
    for src_name, dst_name, dst_dt, ov, expected_byte in (
        ("float8_e4m3fn", "float8_e5m2", torch.float8_e5m2, "overflow_to_inf", 0xFE),
        ("float8_e4m3fn", "float8_e5m2", torch.float8_e5m2, "saturate_finite", 0xFE),
        ("float8_e5m2", "float8_e4m3fn", torch.float8_e4m3fn, "saturate_finite", 0xFF),
    ):
        cross_cf = {
            "schema": 4,
            "index_dtype": "int64",
            "effects": {"rng": None, "mutation": False},
            "numel": rules.constant(4),
            "scalars": [],
            "buffers": [
                {
                    "access": "write",
                    "dtype": dst_name,
                    "offset": rules.constant(0),
                    "size": [rules.constant(4)],
                    "stride": [rules.constant(1)],
                }
            ],
            "ops": [
                {
                    "id": "c",
                    "op": "constant",
                    "args": [],
                    "value": "-nan",
                    "dtype": src_name,
                    "semantic_dtype": src_name,
                },
                {
                    "id": "y",
                    "op": "cast",
                    "args": ["c"],
                    "dtype": dst_name,
                    "semantic_dtype": dst_name,
                    "overflow": ov,
                },
                {
                    "op": "store",
                    "args": ["y"],
                    "buffer": 0,
                    "index": {"op": "linear"},
                    "dtype": dst_name,
                    "semantic_dtype": dst_name,
                },
            ],
        }
        cross_k = LoadedKernel(
            compile_descriptor(cross_cf, plan, device=dev, cache=cache).artifact,
            device=dev,
        )
        cross_out = torch.empty(4, dtype=dst_dt, device=dev)
        cross_k((), cross_out)
        torch.cuda.synchronize(dev)
        assert cross_out.view(torch.uint8)[0].item() == expected_byte

    # 3. Single kernel with BOTH saturate_finite and overflow_to_inf on the SAME SSA value.
    n = rules.scalar(0)
    dual_desc = {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": n,
        "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
        "buffers": [
            {
                "access": "read",
                "dtype": "float32",
                "offset": rules.constant(0),
                "size": [n],
                "stride": [rules.constant(1)],
            },
            {
                "access": "write",
                "dtype": "float8_e5m2",
                "offset": rules.constant(0),
                "size": [n],
                "stride": [rules.constant(1)],
            },
            {
                "access": "write",
                "dtype": "float8_e5m2",
                "offset": rules.constant(0),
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
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "y_sat",
                "op": "cast",
                "args": ["x"],
                "dtype": "float8_e5m2",
                "semantic_dtype": "float8_e5m2",
                "overflow": "saturate_finite",
            },
            {
                "id": "y_inf",
                "op": "cast",
                "args": ["x"],
                "dtype": "float8_e5m2",
                "semantic_dtype": "float8_e5m2",
                "overflow": "overflow_to_inf",
            },
            {
                "op": "store",
                "args": ["y_sat"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": "float8_e5m2",
                "semantic_dtype": "float8_e5m2",
            },
            {
                "op": "store",
                "args": ["y_inf"],
                "buffer": 2,
                "index": {"op": "linear"},
                "dtype": "float8_e5m2",
                "semantic_dtype": "float8_e5m2",
            },
        ],
    }
    dual_compiled = compile_descriptor(dual_desc, plan, device=dev, cache=cache)
    dual_kernel = LoadedKernel(dual_compiled.artifact, device=dev)
    x_dual = torch.tensor(
        [1.5, 57344.0, 61440.0, -61440.0, 1e6, -1e6, float("inf"), float("-inf")],
        dtype=torch.float32,
        device=dev,
    )
    out_sat = torch.empty(x_dual.numel(), dtype=torch.float8_e5m2, device=dev)
    out_inf = torch.empty(x_dual.numel(), dtype=torch.float8_e5m2, device=dev)
    dual_kernel((x_dual.numel(),), x_dual, out_sat, out_inf)
    torch.cuda.synchronize(dev)
    assert out_sat.view(torch.uint8).cpu().tolist() == [
        0x3E,
        0x7B,
        0x7B,
        0xFB,
        0x7B,
        0xFB,
        0x7B,
        0xFB,
    ]
    assert out_inf.view(torch.uint8).cpu().tolist() == [
        0x3E,
        0x7B,
        0x7C,
        0xFC,
        0x7C,
        0xFC,
        0x7C,
        0xFC,
    ]

    # 4. Distinct artifact cache keys and entrypoints for policy-distinct single-output descriptors.
    c_sat = compile_descriptor(
        _f32_to_fp8_descriptor("float8_e5m2", "saturate_finite"),
        plan,
        device=dev,
        cache=cache,
    )
    c_inf = compile_descriptor(
        _f32_to_fp8_descriptor("float8_e5m2", "overflow_to_inf"),
        plan,
        device=dev,
        cache=cache,
    )
    assert c_sat.artifact.entry != c_inf.artifact.entry
    assert c_sat.directory != c_inf.directory


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(("dtype_name", "torch_dtype"), FP8_DTYPES)
def test_fp8_scalar_vs_vector_tails_canaries_and_mixed_width(
    tmp_path, dtype_name, torch_dtype
):
    """Scalar vs vector (width=1,2,4,8) equivalence across tail extents, storage canaries, and mixed widths."""
    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path)
    policy = "saturate_finite" if dtype_name == "float8_e4m3fn" else "overflow_to_inf"
    canary_byte = 0xA5
    pad = 16  # 16-byte aligned guard padding before & after slice

    # 1. Pure 1-byte FP8 copy across widths (1, 2, 4, 8) and non-multiple tail extents.
    copy_desc = _fp8_copy_descriptor(dtype_name)
    copy_kernels = {}
    for w in (1, 2, 4, 8):
        p = PhysicalCandidate(
            "scalar_pointwise_baseline" if w == 1 else "vector_pointwise",
            (256, 1, 1),
            w,
        ).to_dict()
        copy_kernels[w] = LoadedKernel(
            compile_descriptor(copy_desc, p, device=dev, cache=cache).artifact,
            device=dev,
        )

    for extent in (1, 3, 7, 15, 257, 1029):
        in_raw = (
            torch.arange(extent, dtype=torch.int64, device=dev)
            .remainder(256)
            .to(torch.uint8)
        )
        x_in = in_raw.view(torch_dtype)
        # Baseline scalar output
        y_scalar = torch.empty(extent, dtype=torch_dtype, device=dev)
        copy_kernels[1]((extent,), x_in, y_scalar)
        torch.cuda.synchronize(dev)

        for w in (2, 4, 8):
            # Guarded backing storage: [16-byte front canary | extent | 16-byte back canary].
            backing = torch.full(
                (pad + extent + pad,), canary_byte, dtype=torch.uint8, device=dev
            )
            out_slice = backing[pad : pad + extent].view(torch_dtype)
            copy_kernels[w]((extent,), x_in, out_slice)
            torch.cuda.synchronize(dev)
            assert torch.equal(
                out_slice.view(torch.uint8), y_scalar.view(torch.uint8)
            ), f"{dtype_name} copy width={w} extent={extent} mismatch"
            assert (backing[:pad] == canary_byte).all().item(), (
                f"{dtype_name} copy width={w} extent={extent} front canary clobbered!"
            )
            assert (backing[pad + extent :] == canary_byte).all().item(), (
                f"{dtype_name} copy width={w} extent={extent} back canary clobbered!"
            )

    # 2. Mixed-width kernels: f32 -> fp8 (widths 1, 2, 4) and f16 -> fp8 (widths 1, 2, 4, 8).
    for src_name, src_dt, widths in (
        ("float32", torch.float32, (1, 2, 4)),
        ("float16", torch.float16, (1, 2, 4, 8)),
    ):
        desc = _mixed_width_cast_descriptor(src_name, dtype_name, policy)
        kernels = {}
        for w in widths:
            p = PhysicalCandidate(
                "scalar_pointwise_baseline" if w == 1 else "vector_pointwise",
                (256, 1, 1),
                w,
            ).to_dict()
            kernels[w] = LoadedKernel(
                compile_descriptor(desc, p, device=dev, cache=cache).artifact,
                device=dev,
            )
        for extent in (1, 3, 7, 15, 259):
            src = torch.linspace(-700.0, 700.0, extent, dtype=src_dt, device=dev)
            y_ref = torch.empty(extent, dtype=torch_dtype, device=dev)
            kernels[1]((extent,), src, y_ref)
            torch.cuda.synchronize(dev)
            for w in widths[1:]:
                backing = torch.full(
                    (pad + extent + pad,), canary_byte, dtype=torch.uint8, device=dev
                )
                out_slice = backing[pad : pad + extent].view(torch_dtype)
                kernels[w]((extent,), src, out_slice)
                torch.cuda.synchronize(dev)
                assert torch.equal(
                    out_slice.view(torch.uint8), y_ref.view(torch.uint8)
                ), f"{src_name}->{dtype_name} width={w} extent={extent}"
                assert (backing[:pad] == canary_byte).all().item()
                assert (backing[pad + extent :] == canary_byte).all().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_fused_conversion_chains_first_use_and_ptx_audit(tmp_path):
    """Fused conversion chains (rounding barriers), first_use autotuning, and CUDA/PTX audit."""
    code = (
        _SUBPROCESS_DEVICE_HELPER
        + """
# 1. Fused conversion chains verifying single-kernel fusion (`launches == 1`) AND
#    required explicit intermediate rounding barriers (F11).
# Include values that genuinely diverge when rounded through f16/bf16 first vs direct f32->fp8:
#   - 1.1875 - 2**-14: direct e4m3fn -> 1.125 (0x39), via f16 rounds to 1.1875 -> 1.25 (0x3a)
#   - 1.1875 - 2**-10: direct e4m3fn -> 1.125 (0x39), via bf16 rounds to 1.1875 -> 1.25 (0x3a)
#   - 1.375  - 2**-14: direct e5m2   -> 1.25  (0x3d), via f16 rounds to 1.375  -> 1.5  (0x3e)
#   - 1.375  - 2**-10: direct e5m2   -> 1.25  (0x3d), via bf16 rounds to 1.375 -> 1.5  (0x3e)
x_f32 = torch.tensor(
    [
        -65520.0, -61440.0, -500.0, -1.0625, -0.0, 0.0,
        1.00048828125, 1.0625,
        1.1875 - 2.0**-14, 1.1875 - 2.0**-10, 1.1875,
        1.375 - 2.0**-14, 1.375 - 2.0**-10, 1.375,
        448.0, 500.0, 57344.0, 61440.0, 65520.0, 1e6, float("inf"), float("-inf"),
    ],
    dtype=torch.float32,
    device=DEV,
)
for fp8_dt in (torch.float8_e4m3fn, torch.float8_e5m2):
    # f32 -> fp8 -> f32 must round through fp8 in one fused kernel (not collapse to identity!)
    got, launches = compile_and_run(lambda t, d=fp8_dt: t.to(d).to(torch.float32), x_f32)
    assert launches == 1, f"f32->{fp8_dt}->f32 expected 1 fused launch, got {launches}"
    want = x_f32.to(fp8_dt).to(torch.float32)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32)), f"f32->{fp8_dt}->f32"
    assert not torch.equal(got.view(torch.int32), x_f32.view(torch.int32))

    # f32 -> f16 -> fp8 (verifies intermediate f16 rounding barrier differs from direct f32->fp8!)
    direct_fp8 = x_f32.to(fp8_dt)
    got_f16, launches_f16 = compile_and_run(lambda t, d=fp8_dt: t.to(torch.float16).to(d), x_f32)
    assert launches_f16 == 1, f"f32->f16->{fp8_dt} expected 1 fused launch, got {launches_f16}"
    want_f16 = x_f32.to(torch.float16).to(fp8_dt)
    assert torch.equal(got_f16.view(torch.uint8), want_f16.view(torch.uint8)), f"f32->f16->{fp8_dt}"
    assert not torch.equal(got_f16.view(torch.uint8), direct_fp8.view(torch.uint8)), (
        f"f32->f16->{fp8_dt} test inputs must distinguish intermediate f16 rounding"
    )

    # f32 -> bf16 -> fp8 (verifies intermediate bf16 rounding barrier differs from direct f32->fp8!)
    got_bf16, launches_bf16 = compile_and_run(lambda t, d=fp8_dt: t.to(torch.bfloat16).to(d), x_f32)
    assert launches_bf16 == 1, f"f32->bf16->{fp8_dt} expected 1 fused launch, got {launches_bf16}"
    want_bf16 = x_f32.to(torch.bfloat16).to(fp8_dt)
    assert torch.equal(got_bf16.view(torch.uint8), want_bf16.view(torch.uint8)), f"f32->bf16->{fp8_dt}"
    assert not torch.equal(got_bf16.view(torch.uint8), direct_fp8.view(torch.uint8)), (
        f"f32->bf16->{fp8_dt} test inputs must distinguish intermediate bf16 rounding"
    )

    # fp8 -> f16 -> fp8 and fp8 -> bf16 -> fp8 across all non-NaN codes (single fused kernel)
    non_nan_u8 = torch.tensor(
        [c for c in range(256) if not ((c & 0x7F) == 0x7F if fp8_dt == torch.float8_e4m3fn else (c & 0x7F) >= 0x7D)],
        dtype=torch.uint8,
        device=DEV,
    )
    x_fp8 = non_nan_u8.view(fp8_dt)
    for mid_dt in (torch.float16, torch.bfloat16):
        got_rt, launches_rt = compile_and_run(lambda t, m=mid_dt, d=fp8_dt: t.to(m).to(d), x_fp8)
        assert launches_rt == 1, f"{fp8_dt}->{mid_dt}->{fp8_dt} expected 1 fused launch, got {launches_rt}"
        want_rt = x_fp8.to(mid_dt).to(fp8_dt)
        assert torch.equal(got_rt.view(torch.uint8), want_rt.view(torch.uint8)), f"{fp8_dt}->{mid_dt}->{fp8_dt}"

# Cross-FP8-format chains: e4m3fn -> e5m2 -> e4m3fn and e5m2 -> e4m3fn -> e5m2 (non-NaN)
e4_non_nan = torch.tensor(
    [c for c in range(256) if (c & 0x7F) != 0x7F], dtype=torch.uint8, device=DEV
).view(torch.float8_e4m3fn)
e5_non_nan = torch.tensor(
    [c for c in range(256) if (c & 0x7F) < 0x7D], dtype=torch.uint8, device=DEV
).view(torch.float8_e5m2)

got_454, launches_454 = compile_and_run(lambda t: t.to(torch.float8_e5m2).to(torch.float8_e4m3fn), e4_non_nan)
assert launches_454 == 1
want_454 = e4_non_nan.to(torch.float8_e5m2).to(torch.float8_e4m3fn)
assert torch.equal(got_454.view(torch.uint8), want_454.view(torch.uint8))

got_545, launches_545 = compile_and_run(lambda t: t.to(torch.float8_e4m3fn).to(torch.float8_e5m2), e5_non_nan)
assert launches_545 == 1
want_545 = e5_non_nan.to(torch.float8_e4m3fn).to(torch.float8_e5m2)
assert torch.equal(got_545.view(torch.uint8), want_545.view(torch.uint8))

# 2. torch.compile(..., tuning="first_use") multi-candidate selection on FP8 workloads.
from cubecl_torch.inductor import tuning as _tuning

x_big = torch.linspace(-500.0, 500.0, 8192, dtype=torch.float32, device=DEV)
for fp8_dt in (torch.float8_e4m3fn, torch.float8_e5m2):
    got_q, _ = compile_and_run(lambda t, d=fp8_dt: t.to(d), x_big, tuning="first_use")
    assert torch.equal(got_q.view(torch.uint8), x_big.to(fp8_dt).view(torch.uint8))

    got_c, _ = compile_and_run(lambda t: t.clone(), got_q, tuning="first_use")
    assert torch.equal(got_c.view(torch.uint8), got_q.view(torch.uint8))

    got_dq, _ = compile_and_run(lambda t: t.to(torch.float32), got_q, tuning="first_use")
    assert torch.equal(got_dq.view(torch.int32), got_q.to(torch.float32).view(torch.int32))

    # Shifted (unaligned) input under first_use must fall back cleanly to scalar/safe alignment.
    shifted = got_q[1:4097]
    got_sh, _ = compile_and_run(lambda t: t.clone(), shifted, tuning="first_use")
    assert torch.equal(got_sh.view(torch.uint8), shifted.view(torch.uint8))

# Verify multi-candidate first_use selection actually evaluated and populated tuning.CACHE.
multi_cand_entries = [
    k for k in _tuning.CACHE.values() if k.policy == "first_use" and len(k.compiled) > 1
]
assert len(multi_cand_entries) >= 2, (
    f"expected multiple first_use multi-candidate FP8 selections, got {len(multi_cand_entries)}"
)

print(json.dumps({"ok": True, "multi_cand_count": len(multi_cand_entries)}))
"""
    )
    assert run_python(code, tmp_path)["ok"] is True

    # 3. Direct CUDA / PTX audit across FP8 encode, decode, copy, where, and bitcast:
    #    zero `__nv_cvt_*` calls, zero `.f64` instructions, and pure storage kernels have zero float conversion!
    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path / "ptx_audit")
    plan = PhysicalCandidate("scalar_pointwise_baseline", (256, 1, 1), 1).to_dict()
    vec4 = PhysicalCandidate("vector_pointwise", (256, 1, 1), 4).to_dict()

    for dtype_name, ov in (
        ("float8_e4m3fn", "saturate_finite"),
        ("float8_e5m2", "overflow_to_inf"),
        ("float8_e5m2", "saturate_finite"),
    ):
        for p in (plan, vec4):
            enc = compile_descriptor(
                _f32_to_fp8_descriptor(dtype_name, ov), p, device=dev, cache=cache
            )
            cuda_src = (enc.directory / "kernel.cu").read_text()
            ptx_src = enc.artifact.ptx.decode("utf-8", errors="replace")
            assert "__nv_cvt_" not in cuda_src, (
                f"unexpected cuda_fp8 conversion in {dtype_name} ({ov}):\n{cuda_src}"
            )
            assert ".f64" not in ptx_src, (
                f"unexpected .f64 instruction in {dtype_name} ({ov}) PTX"
            )

        for p in (plan, vec4):
            dec = compile_descriptor(
                _fp8_to_f32_descriptor(dtype_name), p, device=dev, cache=cache
            )
            dec_cuda = (dec.directory / "kernel.cu").read_text()
            dec_ptx = dec.artifact.ptx.decode("utf-8", errors="replace")
            assert "__nv_cvt_" not in dec_cuda
            assert ".f64" not in dec_ptx

    # Pure storage copy, where, and bitcast kernels must contain ZERO float conversions in CUDA/PTX.
    n = rules.scalar(0)
    for dtype_name in ("float8_e4m3fn", "float8_e5m2"):
        where_desc = {
            "schema": 4,
            "index_dtype": "int64",
            "effects": {"rng": None, "mutation": False},
            "numel": n,
            "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
            "buffers": [
                {
                    "access": "read",
                    "dtype": "bool",
                    "offset": rules.constant(0),
                    "size": [n],
                    "stride": [rules.constant(1)],
                },
                {
                    "access": "read",
                    "dtype": dtype_name,
                    "offset": rules.constant(0),
                    "size": [n],
                    "stride": [rules.constant(1)],
                },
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
                    "offset": rules.constant(0),
                    "size": [n],
                    "stride": [rules.constant(1)],
                },
            ],
            "ops": [
                {
                    "id": "m",
                    "op": "load",
                    "args": [],
                    "buffer": 0,
                    "index": {"op": "linear"},
                    "dtype": "bool",
                    "semantic_dtype": "bool",
                },
                {
                    "id": "a",
                    "op": "load",
                    "args": [],
                    "buffer": 1,
                    "index": {"op": "linear"},
                    "dtype": dtype_name,
                    "semantic_dtype": dtype_name,
                },
                {
                    "id": "b",
                    "op": "load",
                    "args": [],
                    "buffer": 2,
                    "index": {"op": "linear"},
                    "dtype": dtype_name,
                    "semantic_dtype": dtype_name,
                },
                {
                    "id": "y",
                    "op": "where",
                    "args": ["m", "a", "b"],
                    "dtype": dtype_name,
                    "semantic_dtype": dtype_name,
                },
                {
                    "op": "store",
                    "args": ["y"],
                    "buffer": 3,
                    "index": {"op": "linear"},
                    "dtype": dtype_name,
                    "semantic_dtype": dtype_name,
                },
            ],
        }
        bitcast_desc = {
            "schema": 4,
            "index_dtype": "int64",
            "effects": {"rng": None, "mutation": False},
            "numel": n,
            "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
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
                    "dtype": "uint8",
                    "offset": rules.constant(0),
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
                    "id": "y",
                    "op": "bitcast",
                    "args": ["x"],
                    "dtype": "uint8",
                    "semantic_dtype": "uint8",
                },
                {
                    "op": "store",
                    "args": ["y"],
                    "buffer": 1,
                    "index": {"op": "linear"},
                    "dtype": "uint8",
                    "semantic_dtype": "uint8",
                },
            ],
        }
        for label, desc, plans in (
            ("copy", _fp8_copy_descriptor(dtype_name), (plan, vec4)),
            ("where", where_desc, (plan,)),
            ("bitcast", bitcast_desc, (plan, vec4)),
        ):
            for p in plans:
                compiled_s = compile_descriptor(desc, p, device=dev, cache=cache)
                cuda_s = (compiled_s.directory / "kernel.cu").read_text()
                ptx_s = compiled_s.artifact.ptx.decode("utf-8", errors="replace")
                assert "__nv_cvt_" not in cuda_s
                assert ".f64" not in ptx_s
                assert re.search(r"\bcvt\.[^\n]*\.f(?:16|32|64|8)", ptx_s) is None, (
                    f"pure FP8 {label} kernel must emit zero float conversion instructions:\n{ptx_s}"
                )
                assert "float(" not in cuda_s and "(float)" not in cuda_s, (
                    f"pure FP8 {label} kernel must not widen to float:\n{cuda_s}"
                )


# ---------------------------------------------------------------------------
# Groups 2-4 External Review Follow-ups (F01, F04, F05)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_mismatched_dtype_and_semantic_dtype_descriptors_rejected(tmp_path):
    """F01: Shared semantic::validate_ops rejects dtype != semantic_dtype whenever either is FP8."""
    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path)
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    n = rules.scalar(0)
    base_buf_f32 = {
        "dtype": "float32",
        "offset": rules.constant(0),
        "size": [n],
        "stride": [rules.constant(1)],
    }
    base_buf_fp8 = {
        "dtype": "float8_e4m3fn",
        "offset": rules.constant(0),
        "size": [n],
        "stride": [rules.constant(1)],
    }

    bad_descriptors = [
        # f32 arithmetic declaring semantic_dtype=float8_e4m3fn
        {
            "schema": 4,
            "index_dtype": "int64",
            "effects": {"rng": None, "mutation": False},
            "numel": n,
            "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
            "buffers": [
                {"access": "read", **base_buf_f32},
                {"access": "write", **base_buf_f32},
            ],
            "ops": [
                {
                    "id": "x",
                    "op": "load",
                    "args": [],
                    "buffer": 0,
                    "index": {"op": "linear"},
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                },
                {
                    "id": "y",
                    "op": "add",
                    "args": ["x", "x"],
                    "dtype": "float32",
                    "semantic_dtype": "float8_e4m3fn",
                },
                {
                    "op": "store",
                    "args": ["y"],
                    "buffer": 1,
                    "index": {"op": "linear"},
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                },
            ],
        },
        # FP8 load declaring semantic_dtype=float32
        {
            "schema": 4,
            "index_dtype": "int64",
            "effects": {"rng": None, "mutation": False},
            "numel": n,
            "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
            "buffers": [
                {"access": "read", **base_buf_fp8},
                {"access": "write", **base_buf_fp8},
            ],
            "ops": [
                {
                    "id": "x",
                    "op": "load",
                    "args": [],
                    "buffer": 0,
                    "index": {"op": "linear"},
                    "dtype": "float8_e4m3fn",
                    "semantic_dtype": "float32",
                },
                {
                    "op": "store",
                    "args": ["x"],
                    "buffer": 1,
                    "index": {"op": "linear"},
                    "dtype": "float8_e4m3fn",
                    "semantic_dtype": "float8_e4m3fn",
                },
            ],
        },
        # Cross-FP8 mismatch between dtype and semantic_dtype on cast
        {
            "schema": 4,
            "index_dtype": "int64",
            "effects": {"rng": None, "mutation": False},
            "numel": n,
            "scalars": [{"id": 0, "dtype": "int64", "positive": True}],
            "buffers": [
                {"access": "read", **base_buf_f32},
                {"access": "write", **base_buf_fp8},
            ],
            "ops": [
                {
                    "id": "x",
                    "op": "load",
                    "args": [],
                    "buffer": 0,
                    "index": {"op": "linear"},
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                },
                {
                    "id": "y",
                    "op": "cast",
                    "args": ["x"],
                    "dtype": "float8_e4m3fn",
                    "semantic_dtype": "float8_e5m2",
                    "overflow": "saturate_finite",
                },
                {
                    "op": "store",
                    "args": ["y"],
                    "buffer": 1,
                    "index": {"op": "linear"},
                    "dtype": "float8_e4m3fn",
                    "semantic_dtype": "float8_e4m3fn",
                },
            ],
        },
    ]
    expected_errors = [
        "dtype == semantic_dtype",
        "memory access/type mismatch",
        "dtype == semantic_dtype",
    ]
    for desc, err_pat in zip(bad_descriptors, expected_errors, strict=True):
        with pytest.raises(RuntimeError, match=err_pat):
            compile_descriptor(desc, plan, device=dev, cache=cache)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_exhaustive_domains_across_forced_physical_plans(tmp_path):
    """F04: Qualify forced scalar/vector plans over exhaustive/boundary FP8 domains with storage canaries."""
    dev = _rtx3080_or_default_device()
    cache = ArtifactCache(tmp_path)
    plans_f32 = [
        PhysicalCandidate("scalar_pointwise_baseline").to_dict(),
        PhysicalCandidate("vector_pointwise", vector_width=2).to_dict(),
        PhysicalCandidate("vector_pointwise", vector_width=4).to_dict(),
    ]
    plans_narrow = [
        *plans_f32,
        PhysicalCandidate("vector_pointwise", vector_width=8).to_dict(),
    ]
    pad = 16

    def _u32_to_i32_tensor(vals: list[int]) -> torch.Tensor:
        return torch.tensor(
            [v - (1 << 32) if v >= (1 << 31) else v for v in vals],
            dtype=torch.int32,
        )

    def _run_with_canaries(desc, plan, inp, out_dtype):
        n = inp.numel()
        if out_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            backing = torch.full((n + 2 * pad,), 0xA5, device=dev, dtype=torch.uint8)
            out_view = backing[pad : pad + n].view(out_dtype)
            canary_val = 0xA5
        elif out_dtype == torch.float32:
            backing = torch.full(
                (n + 2 * pad,), 0x5A5A_5A5A, device=dev, dtype=torch.int32
            )
            out_view = backing[pad : pad + n].view(torch.float32)
            canary_val = 0x5A5A_5A5A
        else:
            backing = torch.full((n + 2 * pad,), 0x5A5A, device=dev, dtype=torch.int16)
            out_view = backing[pad : pad + n].view(out_dtype)
            canary_val = 0x5A5A
        compiled = compile_descriptor(desc, plan, device=dev, cache=cache)
        LoadedKernel(compiled.artifact, device=dev)((n,), inp, out_view)
        torch.cuda.synchronize(dev)
        assert (backing[:pad] == canary_val).all(), f"leading canary corrupted ({plan})"
        assert (backing[pad + n :] == canary_val).all(), (
            f"trailing canary corrupted ({plan})"
        )
        return out_view

    # 1. All 256 raw FP8 codes decoded to f32 (w=1,2,4) and f16/bf16 (w=1,2,4,8).
    raw_256 = torch.arange(256, device=dev, dtype=torch.uint8)
    for fmt_name, fp8_dt in FP8_DTYPES:
        fmt_key = "e4m3fn" if fmt_name == "float8_e4m3fn" else "e5m2"
        src = raw_256.view(fp8_dt)
        want_f32_i32 = _u32_to_i32_tensor(
            [fp8_probe.decode_fp8_to_f32_bits_ref(c, fmt_key) for c in range(256)]
        )
        for dst_name, dst_dt, plans in (
            ("float32", torch.float32, plans_f32),
            ("float16", torch.float16, plans_narrow),
            ("bfloat16", torch.bfloat16, plans_narrow),
        ):
            desc = _mixed_width_cast_descriptor(fmt_name, dst_name)
            w1_out = None
            for p in plans:
                got = _run_with_canaries(desc, p, src, dst_dt)
                if dst_dt == torch.float32:
                    assert torch.equal(got.view(torch.int32).cpu(), want_f32_i32), (
                        f"{fmt_name}->f32 mismatch on {p}"
                    )
                else:
                    if w1_out is None:
                        w1_out = got.view(torch.int16).cpu().clone()
                        # Check finite/inf exactness against f32 reference narrowed to dst_dt.
                        ref = want_f32_i32.view(torch.float32).to(dst_dt)
                        fin = ~torch.isnan(ref)
                        assert torch.equal(torch.isnan(got.cpu()), torch.isnan(ref))
                        assert torch.equal(
                            got.cpu().view(torch.int16)[fin],
                            ref.view(torch.int16)[fin],
                        )
                    else:
                        assert torch.equal(got.view(torch.int16).cpu(), w1_out), (
                            f"{fmt_name}->{dst_name} scalar vs {p} mismatch"
                        )

    # 2. Full f32 rounding-boundary + exceptional suite across w=1,2,4 for e4m3fn and both e5m2 policies.
    for dst_name, dst_dt, fmt_key, policy in (
        ("float8_e4m3fn", torch.float8_e4m3fn, "e4m3fn", "saturate_finite"),
        ("float8_e5m2", torch.float8_e5m2, "e5m2", "overflow_to_inf"),
        ("float8_e5m2", torch.float8_e5m2, "e5m2", "saturate_finite"),
    ):
        f32_u32 = [int(case["u32"]) for case in fp8_probe.generate_f32_cases(fmt_key)]
        rem = (-len(f32_u32)) % 4
        if rem:
            f32_u32.extend([0] * rem)
        f32_in = _u32_to_i32_tensor(f32_u32).to(dev).view(torch.float32)
        want_u8 = torch.tensor(
            [
                fp8_probe.encode_f32_bits_ref(
                    b,
                    fmt_key,
                    overflow=policy,
                    preserve_nan_sign=True,
                    nan_code=fp8_probe.CUBECL_FP8_NAN_CODE[fmt_key],
                )
                for b in f32_u32
            ],
            dtype=torch.uint8,
        )
        desc = _mixed_width_cast_descriptor("float32", dst_name, overflow=policy)
        for p in plans_f32:
            got = _run_with_canaries(desc, p, f32_in, dst_dt)
            assert torch.equal(got.view(torch.uint8).cpu(), want_u8), (
                f"f32->{dst_name} ({policy}) mismatch on {p}"
            )

    # 3. Exhaustive 65,536 BF16 codes encoded to e4m3fn and e5m2 across w=1,2,4,8.
    bf16_all = (
        torch.arange(65536, device=dev, dtype=torch.int32)
        .to(torch.uint16)
        .view(torch.bfloat16)
    )
    for dst_name, dst_dt, fmt_key, policy in (
        ("float8_e4m3fn", torch.float8_e4m3fn, "e4m3fn", "saturate_finite"),
        ("float8_e5m2", torch.float8_e5m2, "e5m2", "overflow_to_inf"),
    ):
        want_bf16 = torch.tensor(
            [
                fp8_probe.encode_bf16_bits_ref(
                    c,
                    fmt_key,
                    overflow=policy,
                    preserve_nan_sign=True,
                    nan_code=fp8_probe.CUBECL_FP8_NAN_CODE[fmt_key],
                )
                for c in range(65536)
            ],
            dtype=torch.uint8,
        )
        desc = _mixed_width_cast_descriptor("bfloat16", dst_name, overflow=policy)
        for p in plans_narrow:
            got = _run_with_canaries(desc, p, bf16_all, dst_dt)
            assert torch.equal(got.view(torch.uint8).cpu(), want_bf16), (
                f"bf16->{dst_name} ({policy}) mismatch on {p}"
            )

    # 4. All 256 cross-FP8 conversions across w=1,2,4,8 with storage canaries.
    for src_name, src_dt, dst_name, dst_dt, policy in (
        (
            "float8_e4m3fn",
            torch.float8_e4m3fn,
            "float8_e5m2",
            torch.float8_e5m2,
            "overflow_to_inf",
        ),
        (
            "float8_e4m3fn",
            torch.float8_e4m3fn,
            "float8_e5m2",
            torch.float8_e5m2,
            "saturate_finite",
        ),
        (
            "float8_e5m2",
            torch.float8_e5m2,
            "float8_e4m3fn",
            torch.float8_e4m3fn,
            "saturate_finite",
        ),
    ):
        src_key = "e4m3fn" if src_name == "float8_e4m3fn" else "e5m2"
        dst_key = "e4m3fn" if dst_name == "float8_e4m3fn" else "e5m2"
        want_cross = torch.tensor(
            [
                fp8_probe.encode_f32_bits_ref(
                    fp8_probe.decode_fp8_to_f32_bits_ref(c, src_key),
                    dst_key,
                    overflow=policy,
                    preserve_nan_sign=True,
                    nan_code=fp8_probe.CUBECL_FP8_NAN_CODE[dst_key],
                )
                for c in range(256)
            ],
            dtype=torch.uint8,
        )
        src_t = raw_256.view(src_dt)
        desc = _mixed_width_cast_descriptor(src_name, dst_name, overflow=policy)
        for p in plans_narrow:
            got = _run_with_canaries(desc, p, src_t, dst_dt)
            assert torch.equal(got.view(torch.uint8).cpu(), want_cross), (
                f"{src_name}->{dst_name} ({policy}) mismatch on {p}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_scalar_midpoint_literals_distinguish_single_rounding_from_eager_double_rounding(
    tmp_path,
):
    """F05: Qualify double-rounding-sensitive FP64 scalar literals in torch.full_like and F.pad.

    Explicitly distinguishes:
    - Exact mathematical single rounding from binary64 (implemented by CubeCL's
      round-to-odd `f64 -> f32 -> fp8` constant materializer in `ir.rs`).
    - Pinned PyTorch eager CUDA's `c10::Scalar::to<Float8_*>()` materialization,
      which double-rounds through `float` on these midpoints.
    """
    code = (
        """
import json
from fractions import Fraction
import torch
import torch.nn.functional as F
import cubecl_torch.inductor as ci
from cubecl_torch.testing.harnesses import fp8_probe

ci.install()
"""
        + _SUBPROCESS_DEVICE_HELPER
        + """
cases = [
    # Strictly above E4M3 midpoint 1.0625 (between 1.0=0x38 and 1.125=0x39):
    # single rounding -> 0x39 (1.125); f32 double-rounding -> 1.0625 -> ties to even 0x38 (1.0).
    (torch.float8_e4m3fn, "e4m3fn", "saturate_finite", 1.0625 + 2.0**-26, 0x39, 0x38),
    (torch.float8_e4m3fn, "e4m3fn", "saturate_finite", 1.0625 - 2.0**-26, 0x38, 0x38),
    # Strictly above E5M2 midpoint 1.125 (between 1.0=0x3c and 1.25=0x3d):
    # single rounding -> 0x3d (1.25); f32 double-rounding -> 1.125 -> ties to even 0x3c (1.0).
    (torch.float8_e5m2, "e5m2", "overflow_to_inf", 1.125 + 2.0**-26, 0x3D, 0x3C),
    (torch.float8_e5m2, "e5m2", "overflow_to_inf", 1.125 - 2.0**-26, 0x3C, 0x3C),
]
for fp8_dt, fmt_key, policy, val, want_single, want_eager_double in cases:
    exact_ref = fp8_probe.encode_exact_to_fp8(
        0, "finite", Fraction(val), fmt_key, overflow=policy
    )
    assert exact_ref == want_single
    x = torch.zeros(8, device=DEV, dtype=fp8_dt)

    # Verify pinned eager CUDA's double-rounding scalar materialization contract.
    eager_full = torch.full_like(x, val).view(torch.uint8)[0].item()
    eager_pad = F.pad(x, (1, 1), value=val).view(torch.uint8)[0].item()
    assert eager_full == want_eager_double
    assert eager_pad == want_eager_double

    # Verify CubeCL compiles and materializes exact single-rounded FP8 bits.
    got_full, launches_full = compile_and_run(lambda t, v=val: torch.full_like(t, v), x)
    assert launches_full >= 1
    assert (got_full.view(torch.uint8) == want_single).all()

    got_pad, launches_pad = compile_and_run(lambda t, v=val: F.pad(t, (1, 1), value=v), x)
    assert launches_pad >= 1
    assert got_pad.view(torch.uint8)[0].item() == want_single
    assert got_pad.view(torch.uint8)[-1].item() == want_single
print(json.dumps({"ok": True}))
"""
    )
    out = run_python(code, tmp_path)
    assert out["ok"] is True
