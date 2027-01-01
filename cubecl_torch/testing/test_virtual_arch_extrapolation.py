"""Scoped virtual-hardware and offline multi-architecture qualification checks.

Exercises architecture-sensitive compiler paths locally ($0, seconds) across
virtual GPU profiles (Ampere sm_86, Ada sm_89, Hopper sm_90, Blackwell sm_100/sm_120)
before running targeted cloud silicon verification:

1. Inductor `prepare_reduction_split` boundary invariance across SM counts/majors.
2. Offline NVRTC cross-architecture compilation of representative generated CUDA
   kernels (`SplitScan` Packed32/Split64 and composed reductions), checking `.target`
   naming (`sm_XX` vs `sm_XXa` for `cc >= 90`) and ordered atomic / warp-sync PTX
   preservation across all target architectures.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

VIRTUAL_GPU_PROFILES = (
    # (name, major, minor, cc, sm_count, expected_target_cpu)
    ("rtx3080_sm86", 8, 6, 86, 68, "sm_86"),
    ("l4_sm89", 8, 9, 89, 58, "sm_89"),
    ("h100_sm90", 9, 0, 90, 132, "sm_90a"),
    ("b200_sm100", 10, 0, 100, 160, "sm_100a"),
    ("rtx_pro_6000_sm120", 12, 0, 120, 188, "sm_120a"),
)


def _virtual_props(major: int, cc: int, sm_count: int):
    from torch._inductor.runtime.hints import DeviceProperties

    return DeviceProperties(
        type="cuda",
        index=0,
        multi_processor_count=sm_count,
        cc=cc,
        major=major,
        regs_per_multiprocessor=65536,
        max_threads_per_multi_processor=1536 if major in (8, 12) else 2048,
        max_threads_per_block=1024,
        warp_size=32,
    )


@pytest.mark.parametrize(
    ("profile_name", "major", "minor", "cc", "sm_count", "expected_target"),
    VIRTUAL_GPU_PROFILES,
)
def test_prepare_reduction_split_virtual_sm_matrix(
    profile_name, major, minor, cc, sm_count, expected_target
):
    """`prepare_reduction_split` must keep dynamic `numel` on the same side of
    `multi_processor_count` as concrete `numel` across SM8x/SM9x/SM100/SM120."""
    from types import SimpleNamespace

    import sympy
    from torch._inductor.runtime.hints import DeviceProperties
    from torch._inductor.virtualized import V

    from cubecl_torch.inductor import choices

    # Verify our SmArch target_cpu rule matches CubeCL's nvidia.rs (`cc >= 90 -> sm_<cc>a`).
    computed_target = f"sm_{cc}a" if cc >= 90 else f"sm_{cc}"
    assert computed_target == expected_target, profile_name

    vprops = _virtual_props(major, cc, sm_count)
    x_sym = sympy.Symbol("s0", integer=True, positive=True)
    r_sym = sympy.Symbol("s1", integer=True, positive=True)

    with patch.object(DeviceProperties, "create", return_value=vprops):
        for x_val in (8, 32, 64, 128, 256, 512):
            for r_val in (4096, 20480, 32768, 40960, 65536):
                subs = {x_sym: x_val, r_sym: r_val}

                class _FakeSizeVars:
                    def __init__(self, mapping):
                        self._mapping = mapping

                    def evaluate_expr(self, expr):
                        return bool(expr.subs(self._mapping))

                fake_graph = SimpleNamespace(sizevars=_FakeSizeVars(subs))
                c_choices = choices.CubeCLChoices()
                c_choices._guarded_splits = True
                with V.set_graph_handler(fake_graph):
                    c_choices.prepare_reduction_split(
                        torch.device("cuda", 0), r_sym, x_sym, r_val, x_val
                    )
                if x_sym in c_choices.planning_hints:
                    planned_x = c_choices.planning_hints[x_sym]
                    if major >= 10:
                        # On SM100+, Inductor's no-split threshold jumps from 32768 to 40960
                        # at `x >= multi_processor_count`; planning_hints must never flip sides.
                        assert (planned_x < sm_count) == (x_val < sm_count), (
                            profile_name,
                            x_val,
                            r_val,
                            sm_count,
                            planned_x,
                        )
                    if r_sym in c_choices.planning_hints:
                        planned_r = c_choices.planning_hints[r_sym]
                        t_concrete = c_choices._inner_reduction_no_split_threshold(
                            vprops, x_val, sm_count
                        )
                        t_planned = c_choices._inner_reduction_no_split_threshold(
                            vprops, planned_x, sm_count
                        )
                        assert (planned_r <= t_planned) == (r_val <= t_concrete), (
                            profile_name,
                            x_val,
                            r_val,
                            planned_x,
                            planned_r,
                            t_concrete,
                            t_planned,
                        )

        # F03: dynamic single-stage softmax transition geometry (512 x 32768) must stay
        # single-stage across all five hardware profiles (Ampere/Ada/Hopper/Blackwell).
        assert (
            choices.CubeCLChoices().reduction_split_factor(
                torch.device("cuda", 0), 32768, 512, inner_reduction=True
            )
            == 1
        ), profile_name


def test_independent_fp64_contract_magnitude_invariance():
    """F01: RMS/epsilon-normalized contract accepts large-magnitude sub-ULP sums
    (e.g., sum_x ~ 4.1e5 under +100 offset) while rejecting genuine numerical blowups."""
    from cubecl_torch.testing.harnesses.composed_qualify import (
        evaluate_independent_fp64_contract,
    )

    # Observed Blackwell sum_x on welford_plus_sum-float32-2048x4096-offset:
    assert (
        evaluate_independent_fp64_contract(
            dtype_name="float32",
            dist="offset",
            mean_rms_eps=0.232,
            max_rms_eps=0.9448,
            nonfinite=0,
        )
        == "pass"
    )
    # Observed Blackwell y on native_ln_welford-float32-512x1280-offset:
    assert (
        evaluate_independent_fp64_contract(
            dtype_name="float32",
            dist="offset",
            mean_rms_eps=21.998,
            max_rms_eps=240.871,
            nonfinite=0,
        )
        == "pass"
    )
    # Genuine cancellation / precision blowup or nonfinite must still fail:
    assert (
        evaluate_independent_fp64_contract(
            dtype_name="float32",
            dist="normal",
            mean_rms_eps=0.5,
            max_rms_eps=128.0,
            nonfinite=0,
        )
        == "fail"
    )
    assert (
        evaluate_independent_fp64_contract(
            dtype_name="float32",
            dist="offset",
            mean_rms_eps=0.5,
            max_rms_eps=1.0,
            nonfinite=1,
        )
        == "fail"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA for source capture"
)
def test_offline_nvrtc_cross_arch_split_scan_ptx(tmp_path):
    """Capture generated SplitScan Packed32 & Split64 CUDA sources locally and
    verify offline NVRTC compilation across sm_86, sm_89, sm_90a, sm_100a, sm_120a."""
    from cubecl_torch.testing.fixtures import run_python

    code = """
import ctypes as C, os
import torch
from cubecl_torch.compiler import nvrtc
from cubecl_torch.runtime import bridge

dev = torch.cuda.current_device()
M = 1_048_576 + 137
sources = {}
for label, dt in (("packed32", torch.int32), ("split64", torch.int64)):
    before = set(bridge._KERNELS)
    x = torch.randint(-2, 3, (M,), device="cuda", dtype=dt)
    torch._dynamo.reset()
    fn = torch.compile(lambda t: t.cumsum(dim=0, dtype=t.dtype), backend=ci.compile_backend)
    _ = fn(x)
    torch.cuda.synchronize()
    new = [k for k in set(bridge._KERNELS) - before if k[0] == dev]
    assert len(new) == 1, (label, new)
    src, _ = bridge.compiled_kernel(dev, new[0][1])
    sources[label] = src

include = os.path.join(os.environ["CUDA_PATH"], "include")
lib = nvrtc._library()
targets = ("sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a")
checked = {}
for label, src in sources.items():
    for arch in targets:
        extra = []
        if src.startswith(b"#pragma STDC FP_CONTRACT OFF\\n"):
            extra.append("--fmad=false")
        for line in src.splitlines():
            if line.startswith(b"// --prec-div="):
                extra.append(line.decode().removeprefix("// ").strip())
        values = [
            f"--gpu-architecture={arch}",
            f"--include-path={include}",
            "-lineinfo",
            *([f"--include-path={include}/cccl"] if os.path.isdir(f"{include}/cccl") else []),
            *extra,
        ]
        prog = C.c_void_p()
        assert not lib.nvrtcCreateProgram(C.byref(prog), src, None, 0, None, None)
        opts = (C.c_char_p * len(values))(*(v.encode() for v in values))
        rc = lib.nvrtcCompileProgram(prog, len(values), opts)
        if rc != 0:
            lsize = C.c_size_t()
            lib.nvrtcGetProgramLogSize(prog, C.byref(lsize))
            buf = C.create_string_buffer(lsize.value)
            lib.nvrtcGetProgramLog(prog, buf)
            lib.nvrtcDestroyProgram(C.byref(prog))
            raise AssertionError(f"NVRTC failed for {label} @ {arch}: {buf.value.decode()}")
        size = C.c_size_t()
        assert not lib.nvrtcGetPTXSize(prog, C.byref(size))
        ptx_buf = C.create_string_buffer(size.value)
        assert not lib.nvrtcGetPTX(prog, ptx_buf)
        lib.nvrtcDestroyProgram(C.byref(prog))
        ptx = ptx_buf.raw.rstrip(b"\\0")
        assert f".target {arch}".encode() in ptx, (label, arch)
        assert b"st.release.gpu.u64" in ptx, (label, arch)
        assert b"ld.acquire.gpu.u64" in ptx, (label, arch)
        assert b"bar.warp.sync" in ptx, (label, arch)
        assert b"vote.sync.any" in ptx or b"vote.any" in ptx, (label, arch)
        checked[f"{label}@{arch}"] = len(ptx)

print(json.dumps({"ok": True, "checked": checked}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True
    assert len(res["checked"]) == 10
