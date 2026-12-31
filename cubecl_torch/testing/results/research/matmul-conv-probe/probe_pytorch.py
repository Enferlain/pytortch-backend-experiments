#!/usr/bin/env python3
"""PyTorch reference empirical probe for 4x9.14 (matmul & convolution templates).

Runs in two modes matching our two Python environments:
1. `--mode cublas_cudnn` (`.venv/bin/python`, no Triton):
   - cuBLAS standalone matmuls (all 28 scoreboard cases)
   - cuBLAS + eager unfused epilogues (all fused-epilogue workloads)
   - cuDNN NHWC & NCHW conv2d (fwd, dX, dW; benchmark=False and benchmark=True)
   - Exact FP64 GPU reference errors for every case
2. `--mode triton` (`/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`, Triton 3.8.0):
   - Inductor+Triton matmul templates (`max_autotune_gemm_backends="TRITON"` and `"ATEN,TRITON"`)
   - Inductor+Triton fused epilogues (`bias_add`, `bias_silu`, `bias_gelu_tanh`, `bias_residual`,
     `cast_f32_residual` under both `emulate_precision_casts=False` and `True`)
   - Inductor+Triton conv2d templates (`max_autotune_conv_backends="TRITON"`, NHWC and NCHW)
   - CUPTI kernel census (names & counts per step) to verify true 1-kernel epilogue fusion

Preserves raw timing rounds, cold compile/autotune latency, peak CUDA allocation, and provenance.
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def _run_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(
            cmd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _nvidia_smi_snapshot(gpu_name_substring: str) -> dict[str, Any]:
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,driver_version,clocks.current.graphics,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
    )
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 9 and gpu_name_substring in parts[1]:
            return {
                "nvidia_smi_index": parts[0],
                "name": parts[1],
                "uuid": parts[2],
                "driver_version": parts[3],
                "graphics_clock_mhz": parts[4],
                "sm_clock_mhz": parts[5],
                "mem_clock_mhz": parts[6],
                "temp_c": parts[7],
                "power_w": parts[8],
            }
    return {"raw": out}


def _select_device(gpu_tag: str) -> tuple[torch.device, str]:
    target = "3080" if gpu_tag == "3080" else "3090"
    for idx in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(idx)
        if target in name:
            return torch.device(f"cuda:{idx}"), name
    raise RuntimeError(f"Could not find GPU matching {target!r}")


_WARMER_PAIR: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _warmup_clocks(device: torch.device, iters: int = 20) -> None:
    pair = _WARMER_PAIR.get(device.index)
    if pair is None:
        a = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)
        b = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)
        _WARMER_PAIR[device.index] = (a, b)
    else:
        a, b = pair
    for _ in range(iters):
        _ = a @ b
    torch.cuda.synchronize(device)


def _time_cuda_op(
    device: torch.device,
    fn,
    warmup: int = 3,
    rounds: int = 7,
) -> dict[str, Any]:
    import math

    _warmup_clocks(device, iters=12)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    # Probe duration at boost clocks to choose adaptive inner_reps (~4 ms window)
    s0 = torch.cuda.Event(enable_timing=True)
    e0 = torch.cuda.Event(enable_timing=True)
    s0.record()
    fn()
    e0.record()
    torch.cuda.synchronize(device)
    probe_us = max(s0.elapsed_time(e0) * 1e3, 5.0)
    reps = max(1, min(64, math.ceil(4000.0 / probe_us)))

    _warmup_clocks(device, iters=8)
    for _ in range(2):
        fn()
    torch.cuda.synchronize(device)

    gpu_us: list[float] = []
    wall_us: list[float] = []
    for _ in range(rounds):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        s_ev.record()
        for _ in range(reps):
            fn()
        e_ev.record()
        torch.cuda.synchronize(device)
        wall_us.append((time.perf_counter() - t0) * 1e6 / reps)
        gpu_us.append(s_ev.elapsed_time(e_ev) * 1e3 / reps)

    sg = sorted(gpu_us)
    sw = sorted(wall_us)
    p90_idx = min(len(sg) - 1, round((len(sg) - 1) * 0.9))
    return {
        "warmup_iters": warmup,
        "timed_iters": rounds,
        "inner_reps": reps,
        "gpu_median_us": statistics.median(sg),
        "gpu_min_us": sg[0],
        "gpu_p90_us": sg[p90_idx],
        "wall_median_us": statistics.median(sw),
        "wall_min_us": sw[0],
        "raw_gpu_us": gpu_us,
        "raw_wall_us": wall_us,
    }


def _cupti_kernel_census(device: torch.device, fn) -> list[dict[str, Any]]:
    torch.cuda.synchronize(device)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        fn()
        torch.cuda.synchronize(device)
    kernels: list[dict[str, Any]] = []
    for ev in prof.key_averages():
        if ev.device_type == torch.autograd.DeviceType.CUDA and ev.count > 0:
            dur = getattr(ev, "self_device_time_total", None)
            if dur is None:
                dur = getattr(ev, "self_cuda_time_total", 0.0)
            kernels.append(
                {
                    "name": ev.key,
                    "count": ev.count,
                    "self_device_us": float(dur),
                }
            )
    return kernels


def _accuracy_summary(got: torch.Tensor, ref_fp64: torch.Tensor) -> dict[str, Any]:
    g = got.detach().to(torch.float64)
    r = ref_fp64.detach().to(torch.float64)
    diff = (g - r).abs()
    nan_count = int(torch.isnan(g).sum().item())
    inf_count = int(torch.isinf(g).sum().item())
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = r.abs().clamp(min=1e-6)
    max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
    rmse = float(torch.sqrt((diff * diff).mean()).item()) if diff.numel() > 0 else 0.0
    return {
        "total_elements": int(g.numel()),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "rmse": rmse,
    }


def _set_fp32_policy(dtype_tag: str) -> None:
    if dtype_tag == "f32_tf32":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False


def _torch_dtype(dtype_tag: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "f16": torch.float16,
        "f32_ieee": torch.float32,
        "f32_tf32": torch.float32,
    }[dtype_tag]


@dataclass(frozen=True)
class MatmulCase:
    name: str
    batch: int
    m: int
    n: int
    k: int
    layout: str  # NT, NN, TN, TT, BATCHEDNT, BROADCASTRHSNT
    dtype: str
    triton_subset: bool = True


MATMUL_CASES: list[MatmulCase] = [
    MatmulCase("sdxl_l1_attn_fwd_bf16", 1, 4096, 640, 640, "NT", "bf16"),
    MatmulCase("sdxl_l1_attn_fwd_f16", 1, 4096, 640, 640, "NT", "f16"),
    MatmulCase("sdxl_l1_attn_fwd_f32_ieee", 1, 4096, 640, 640, "NT", "f32_ieee"),
    MatmulCase("sdxl_l1_attn_fwd_f32_tf32", 1, 4096, 640, 640, "NT", "f32_tf32"),
    MatmulCase("sdxl_l2_geglu_fwd_bf16", 1, 1024, 10240, 1280, "NT", "bf16"),
    MatmulCase("sdxl_cross_m77_bf16", 1, 77, 1280, 2048, "NT", "bf16"),
    MatmulCase("anima_mlp_fwd_bf16", 1, 2304, 8192, 2048, "NT", "bf16"),
    MatmulCase("moss_qkv_fwd_bf16", 1, 4352, 9216, 3072, "NT", "bf16"),
    MatmulCase(
        "moss_qkv_fwd_f16", 1, 4352, 9216, 3072, "NT", "f16", triton_subset=False
    ),
    MatmulCase(
        "moss_qkv_fwd_f32_tf32",
        1,
        4352,
        9216,
        3072,
        "NT",
        "f32_tf32",
        triton_subset=False,
    ),
    MatmulCase("minimax_swiglu_fwd_bf16", 1, 3060, 14336, 5376, "NT", "bf16"),
    MatmulCase("krea2_tproj_m1_bf16", 1, 1, 36864, 6144, "NT", "bf16"),
    MatmulCase("minimax_adaln_m2_bf16", 1, 2, 16384, 4096, "NT", "bf16"),
    MatmulCase("cosyvoice_decoder_n6761_bf16", 1, 300, 6761, 896, "NT", "bf16"),
    MatmulCase("moss_dx_nn_bf16", 1, 4352, 3072, 9216, "NN", "bf16"),
    MatmulCase("sdxl_l1_dw_splitk_tn_bf16", 1, 640, 640, 4096, "TN", "bf16"),
    MatmulCase("sdxl_l1_dw_splitk_tn_f32_ieee", 1, 640, 640, 4096, "TN", "f32_ieee"),
    MatmulCase("sdxl_l1_dw_splitk_tn_f32_tf32", 1, 640, 640, 4096, "TN", "f32_tf32"),
    MatmulCase("moss_dw_splitk_tn_bf16", 1, 3072, 3072, 8612, "TN", "bf16"),
    MatmulCase("qwen_patch_dw_skinny_tn_bf16", 1, 64, 4096, 4096, "TN", "bf16"),
    MatmulCase("sdxl_l2_tt_bf16", 1, 1024, 1280, 1280, "TT", "bf16"),
    MatmulCase("ns6_gram_nt_f32_ieee", 1, 1280, 1280, 5120, "NT", "f32_ieee"),
    MatmulCase("ns6_gram_nt_f32_tf32", 1, 1280, 1280, 5120, "NT", "f32_tf32"),
    MatmulCase("ns6_square_nn_f32_ieee", 1, 1280, 1280, 1280, "NN", "f32_ieee"),
    MatmulCase("ns6_square_nn_f32_tf32", 1, 1280, 1280, 1280, "NN", "f32_tf32"),
    MatmulCase("attn_qk_b16_bf16", 16, 1024, 1024, 128, "BATCHEDNT", "bf16"),
    MatmulCase(
        "attn_qk_b16_f16", 16, 1024, 1024, 128, "BATCHEDNT", "f16", triton_subset=False
    ),
    MatmulCase("bmm_broadcast_rhs_bf16", 8, 512, 2048, 1024, "BROADCASTRHSNT", "bf16"),
]


def _make_matmul_inputs(
    case: MatmulCase, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(12345)
    dt = _torch_dtype(case.dtype)
    b, m, n, k = case.batch, case.m, case.n, case.k

    def rand(shape: tuple[int, ...]) -> torch.Tensor:
        return ((torch.rand(shape, generator=g, dtype=torch.float32) - 0.5) * 0.5).to(
            device=device, dtype=dt
        )

    if case.layout == "NT":
        a = rand((m, k))
        w = rand((n, k))
        return a, w.t()
    if case.layout == "NN":
        return rand((m, k)), rand((k, n))
    if case.layout == "TN":
        return rand((k, m)).t(), rand((k, n))
    if case.layout == "TT":
        return rand((k, m)).t(), rand((n, k)).t()
    if case.layout == "BATCHEDNT":
        return rand((b, m, k)), rand((b, n, k)).transpose(-1, -2)
    if case.layout == "BROADCASTRHSNT":
        return rand((b, m, k)), rand((1, n, k)).transpose(-1, -2)
    raise ValueError(case.layout)


@dataclass(frozen=True)
class ConvCase:
    name: str
    direction: str  # forward, backward_data, backward_weight
    n: int
    c_in: int
    h: int
    w: int
    c_out: int
    kh: int
    kw: int
    stride: tuple[int, int]
    padding: tuple[int, int]
    with_bias: bool
    dtype: str
    triton_subset: bool = True


CONV_CASES: list[ConvCase] = [
    ConvCase(
        "sdxl_stem_c4_bf16",
        "forward",
        1,
        4,
        128,
        128,
        320,
        3,
        3,
        (1, 1),
        (1, 1),
        True,
        "bf16",
    ),
    ConvCase(
        "sdxl_l0_res_bf16",
        "forward",
        1,
        320,
        128,
        128,
        320,
        3,
        3,
        (1, 1),
        (1, 1),
        True,
        "bf16",
    ),
    ConvCase(
        "sdxl_l0_res_nobias_bf16",
        "forward",
        1,
        320,
        128,
        128,
        320,
        3,
        3,
        (1, 1),
        (1, 1),
        False,
        "bf16",
    ),
    ConvCase(
        "sdxl_l0_res_f32_ieee",
        "forward",
        1,
        320,
        128,
        128,
        320,
        3,
        3,
        (1, 1),
        (1, 1),
        False,
        "f32_ieee",
        False,
    ),
    ConvCase(
        "sdxl_l0_res_f32_tf32",
        "forward",
        1,
        320,
        128,
        128,
        320,
        3,
        3,
        (1, 1),
        (1, 1),
        False,
        "f32_tf32",
        False,
    ),
    ConvCase(
        "sdxl_l1_down_s2_bf16",
        "forward",
        1,
        320,
        128,
        128,
        320,
        3,
        3,
        (2, 2),
        (1, 1),
        True,
        "bf16",
    ),
    ConvCase(
        "sdxl_l1_1x1_skip_bf16",
        "forward",
        1,
        320,
        64,
        64,
        640,
        1,
        1,
        (1, 1),
        (0, 0),
        True,
        "bf16",
    ),
    ConvCase(
        "sdxl_l2_res_fwd_bf16",
        "forward",
        1,
        640,
        32,
        32,
        1280,
        3,
        3,
        (1, 1),
        (1, 1),
        True,
        "bf16",
    ),
    ConvCase(
        "sdxl_l2_res_fwd_f16",
        "forward",
        1,
        640,
        32,
        32,
        1280,
        3,
        3,
        (1, 1),
        (1, 1),
        False,
        "f16",
        False,
    ),
    ConvCase(
        "sdxl_l2_res_dx_bf16",
        "backward_data",
        1,
        640,
        32,
        32,
        1280,
        3,
        3,
        (1, 1),
        (1, 1),
        False,
        "bf16",
        False,
    ),
    ConvCase(
        "sdxl_l2_res_dw_bf16",
        "backward_weight",
        1,
        640,
        32,
        32,
        1280,
        3,
        3,
        (1, 1),
        (1, 1),
        False,
        "bf16",
        False,
    ),
    ConvCase(
        "sdxl_up_l2_heavy_bf16",
        "forward",
        1,
        1280,
        64,
        64,
        1280,
        3,
        3,
        (1, 1),
        (1, 1),
        True,
        "bf16",
    ),
    ConvCase(
        "sdxl_head_co4_bf16",
        "forward",
        1,
        320,
        128,
        128,
        4,
        3,
        3,
        (1, 1),
        (1, 1),
        True,
        "bf16",
    ),
    ConvCase(
        "cosyvoice_mpd_5x1_bf16",
        "forward",
        2,
        128,
        1387,
        2,
        512,
        5,
        1,
        (3, 1),
        (2, 0),
        True,
        "bf16",
    ),
    ConvCase(
        "cosyvoice_mrsd_3x9_bf16",
        "forward",
        2,
        32,
        209,
        513,
        32,
        3,
        9,
        (1, 2),
        (1, 4),
        True,
        "bf16",
    ),
]


EPILOGUE_SPECS = [
    (
        "sdxl_l1_attn_fwd",
        4096,
        640,
        640,
        "bf16",
        [
            "bias_add",
            "bias_silu",
            "bias_gelu_tanh",
            "bias_residual",
            "cast_f32_residual",
        ],
    ),
    (
        "anima_mlp_fwd",
        2304,
        8192,
        2048,
        "bf16",
        ["bias_add", "bias_gelu_tanh", "bias_residual", "cast_f32_residual"],
    ),
    ("moss_qkv_fwd", 4352, 9216, 3072, "bf16", ["bias_silu", "bias_residual"]),
    ("sdxl_l1_attn_fwd_f16", 4096, 640, 640, "f16", ["bias_silu", "bias_residual"]),
]


def _epilogue_fn(mode: str):
    if mode == "bias_add":
        return lambda a, b, bias, res: torch.addmm(bias, a, b)
    if mode == "bias_silu":
        return lambda a, b, bias, res: F.silu(torch.addmm(bias, a, b))
    if mode == "bias_gelu_tanh":
        return lambda a, b, bias, res: F.gelu(
            torch.addmm(bias, a, b), approximate="tanh"
        )
    if mode == "bias_residual":
        return lambda a, b, bias, res: torch.addmm(bias, a, b) + res
    if mode == "cast_f32_residual":
        return lambda a, b, bias, res: torch.mm(a, b).to(torch.float32) + res
    raise ValueError(mode)


def run_cublas_cudnn(device: torch.device) -> dict[str, Any]:
    matmul_results = []
    for case in MATMUL_CASES:
        print(f"[cublas] {case.name}", file=sys.stderr)
        _set_fp32_policy(case.dtype)
        a, b = _make_matmul_inputs(case, device)
        op = (
            functools.partial(torch.bmm, a, b)
            if case.layout == "BATCHEDNT"
            else functools.partial(torch.matmul, a, b)
        )

        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)
        out = op()
        torch.cuda.synchronize(device)
        peak_extra = (
            torch.cuda.max_memory_allocated(device)
            - base_mem
            - out.numel() * out.element_size()
        )

        ref_fp64 = torch.matmul(a.to(torch.float64), b.to(torch.float64))
        acc = _accuracy_summary(out, ref_fp64)
        timing = _time_cuda_op(device, op, warmup=3, rounds=7)
        census = _cupti_kernel_census(device, op)

        matmul_results.append(
            {
                "name": case.name,
                "batch": case.batch,
                "m": case.m,
                "n": case.n,
                "k": case.k,
                "layout": case.layout,
                "dtype": case.dtype,
                "timing": timing,
                "peak_extra_bytes": int(peak_extra),
                "accuracy_vs_fp64": acc,
                "kernels": census,
            }
        )
        del a, b, out, ref_fp64
        torch.cuda.empty_cache()

    epilogue_results = []
    for name, m, n, k, dtype_tag, modes in EPILOGUE_SPECS:
        _set_fp32_policy(dtype_tag)
        dt = _torch_dtype(dtype_tag)
        g = torch.Generator(device="cpu").manual_seed(54321)
        a = ((torch.rand((m, k), generator=g) - 0.5) * 0.5).to(device=device, dtype=dt)
        b = (
            ((torch.rand((n, k), generator=g) - 0.5) * 0.5)
            .to(device=device, dtype=dt)
            .t()
        )
        mm_fp64 = torch.matmul(a.to(torch.float64), b.to(torch.float64))

        for mode in modes:
            print(f"[cublas_epilogue] {name}_{mode}", file=sys.stderr)
            out_dt = torch.float32 if mode == "cast_f32_residual" else dt
            bias = ((torch.rand((n,), generator=g) - 0.5) * 0.5).to(
                device=device, dtype=out_dt
            )
            res = ((torch.rand((m, n), generator=g) - 0.5) * 0.5).to(
                device=device, dtype=out_dt
            )
            fn = _epilogue_fn(mode)

            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)
            out = fn(a, b, bias, res)
            torch.cuda.synchronize(device)
            peak_alloc = torch.cuda.max_memory_allocated(device) - base_mem
            epilogue_call = functools.partial(fn, a, b, bias, res)
            timing = _time_cuda_op(device, epilogue_call, warmup=3, rounds=7)
            census = _cupti_kernel_census(device, epilogue_call)

            # Compare against BOTH unrounded fp64 and bf16/f16 boundary fp64
            bf = bias.to(torch.float64)
            rf = res.to(torch.float64)
            if mode == "bias_add":
                ref_unr = mm_fp64 + bf
                ref_bnd = ref_unr
            elif mode == "bias_silu":
                ref_unr = F.silu(mm_fp64 + bf)
                ref_bnd = F.silu((mm_fp64 + bf).to(dt).to(torch.float64))
            elif mode == "bias_gelu_tanh":
                ref_unr = F.gelu(mm_fp64 + bf, approximate="tanh")
                ref_bnd = F.gelu(
                    (mm_fp64 + bf).to(dt).to(torch.float64), approximate="tanh"
                )
            elif mode == "bias_residual":
                ref_unr = mm_fp64 + bf + rf
                ref_bnd = (mm_fp64 + bf).to(dt).to(torch.float64) + rf
            else:
                ref_unr = mm_fp64 + rf
                ref_bnd = mm_fp64.to(dt).to(torch.float64) + rf

            epilogue_results.append(
                {
                    "case_name": f"{name}_{mode}",
                    "shape": [m, n, k],
                    "input_dtype": dtype_tag,
                    "mode": mode,
                    "timing": timing,
                    "peak_alloc_bytes": int(peak_alloc),
                    "accuracy_vs_fp64_unrounded": _accuracy_summary(out, ref_unr),
                    "accuracy_vs_fp64_boundary": _accuracy_summary(out, ref_bnd),
                    "kernels": census,
                }
            )
            del bias, res, out
        del a, b, mm_fp64
        torch.cuda.empty_cache()

    conv_results = []
    for case in CONV_CASES:
        print(f"[cudnn] {case.name}", file=sys.stderr)
        _set_fp32_policy(case.dtype)
        dt = _torch_dtype(case.dtype)
        g = torch.Generator(device="cpu").manual_seed(999)
        x_nchw = (
            (torch.rand((case.n, case.c_in, case.h, case.w), generator=g) - 0.5) * 0.5
        ).to(device=device, dtype=dt)
        w_nchw = (
            (torch.rand((case.c_out, case.c_in, case.kh, case.kw), generator=g) - 0.5)
            * 0.5
        ).to(device=device, dtype=dt)
        b_vec = (
            ((torch.rand((case.c_out,), generator=g) - 0.5) * 0.5).to(
                device=device, dtype=dt
            )
            if case.with_bias
            else None
        )
        ho = (case.h + 2 * case.padding[0] - case.kh) // case.stride[0] + 1
        wo = (case.w + 2 * case.padding[1] - case.kw) // case.stride[1] + 1
        dy_nchw = (
            (torch.rand((case.n, case.c_out, ho, wo), generator=g) - 0.5) * 0.5
        ).to(device=device, dtype=dt)

        rec: dict[str, Any] = {
            "name": case.name,
            "direction": case.direction,
            "dtype": case.dtype,
            "with_bias": case.with_bias,
        }

        for bench_flag in (False, True):
            torch.backends.cudnn.benchmark = bench_flag
            tag_b = "bench_on" if bench_flag else "bench_off"
            for mem_fmt_name, is_nhwc in (("nchw", False), ("nhwc", True)):
                if is_nhwc:
                    x = x_nchw.contiguous(memory_format=torch.channels_last)
                    w = w_nchw.contiguous(memory_format=torch.channels_last)
                    dy = dy_nchw.contiguous(memory_format=torch.channels_last)
                else:
                    x, w, dy = x_nchw, w_nchw, dy_nchw

                if case.direction == "forward":
                    op = functools.partial(
                        F.conv2d, x, w, b_vec, stride=case.stride, padding=case.padding
                    )
                elif case.direction == "backward_data":
                    op = functools.partial(
                        torch.nn.grad.conv2d_input,
                        x.shape,
                        w,
                        dy,
                        stride=case.stride,
                        padding=case.padding,
                    )
                else:
                    op = functools.partial(
                        torch.nn.grad.conv2d_weight,
                        x,
                        w.shape,
                        dy,
                        stride=case.stride,
                        padding=case.padding,
                    )

                # First call triggers cuDNN algorithm search when benchmark=True
                t0 = time.perf_counter()
                out = op()
                torch.cuda.synchronize(device)
                first_ms = (time.perf_counter() - t0) * 1e3

                timing = _time_cuda_op(device, op, warmup=3, rounds=7)
                key = f"{mem_fmt_name}_{tag_b}"
                entry: dict[str, Any] = {
                    "first_call_ms": first_ms,
                    "timing": timing,
                }
                if bench_flag and is_nhwc and case.direction == "forward":
                    ref = F.conv2d(
                        x_nchw.to(torch.float64),
                        w_nchw.to(torch.float64),
                        b_vec.to(torch.float64) if b_vec is not None else None,
                        stride=case.stride,
                        padding=case.padding,
                    )
                    entry["accuracy_vs_fp64"] = _accuracy_summary(out, ref)
                    del ref
                rec[key] = entry
                del out

        conv_results.append(rec)
        del x_nchw, w_nchw, b_vec, dy_nchw
        torch.cuda.empty_cache()

    torch.backends.cudnn.benchmark = False
    return {
        "matmul": matmul_results,
        "epilogue": epilogue_results,
        "conv": conv_results,
    }


def _compile_and_measure_triton(
    device: torch.device,
    fn,
    args: tuple[Any, ...],
    inductor_options: dict[str, Any],
) -> dict[str, Any]:
    torch._dynamo.reset()
    torch._inductor.utils.clear_caches()
    with tempfile.TemporaryDirectory(prefix="triton_probe_cache_") as tmpdir:
        old_cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = tmpdir
        try:
            compiled = torch.compile(fn, backend="inductor", options=inductor_options)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = compiled(*args)
            torch.cuda.synchronize(device)
            cold_ms = (time.perf_counter() - t0) * 1e3

            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)
            _ = compiled(*args)
            torch.cuda.synchronize(device)
            peak_alloc = torch.cuda.max_memory_allocated(device) - base_mem

            timing = _time_cuda_op(device, lambda: compiled(*args), warmup=3, rounds=7)
            census = _cupti_kernel_census(device, lambda: compiled(*args))
            return {
                "status": "ok",
                "cold_compile_ms": cold_ms,
                "peak_alloc_bytes": int(peak_alloc),
                "timing": timing,
                "kernels": census,
                "out": out,
            }
        except Exception as exc:  # noqa: BLE001 — research probe records compile/autotune failures per case
            return {
                "status": f"err: {type(exc).__name__}: {exc}",
                "cold_compile_ms": 0.0,
                "peak_alloc_bytes": 0,
                "timing": None,
                "kernels": [],
                "out": None,
            }
        finally:
            if old_cache is None:
                os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
            else:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = old_cache
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()


def run_triton(device: torch.device) -> dict[str, Any]:
    # 1. Standalone Triton matmul templates (TRITON-only vs ATEN,TRITON)
    matmul_results = []
    for case in MATMUL_CASES:
        if not case.triton_subset:
            continue
        print(f"[triton_mm] {case.name}", file=sys.stderr)
        _set_fp32_policy(case.dtype)
        a, b = _make_matmul_inputs(case, device)
        ref_fp64 = torch.matmul(a.to(torch.float64), b.to(torch.float64))

        fn = torch.bmm if case.layout == "BATCHEDNT" else torch.matmul

        res_triton_only = _compile_and_measure_triton(
            device,
            fn,
            (a, b),
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.cudagraphs": False,
                "benchmark_epilogue_fusion": True,
            },
        )
        out_t = res_triton_only.pop("out")
        acc = _accuracy_summary(out_t, ref_fp64) if out_t is not None else None
        del out_t

        res_aten_triton = _compile_and_measure_triton(
            device,
            fn,
            (a, b),
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "ATEN,TRITON",
                "triton.cudagraphs": False,
                "benchmark_epilogue_fusion": True,
            },
        )
        res_aten_triton.pop("out")

        matmul_results.append(
            {
                "name": case.name,
                "batch": case.batch,
                "m": case.m,
                "n": case.n,
                "k": case.k,
                "layout": case.layout,
                "dtype": case.dtype,
                "triton_only": res_triton_only,
                "triton_only_accuracy_vs_fp64": acc,
                "aten_triton": res_aten_triton,
            }
        )
        del a, b, ref_fp64
        torch.cuda.empty_cache()

    # 2. Fused Triton matmul epilogues (both ATEN,TRITON and TRITON, plus emulate_precision_casts check)
    epilogue_results = []
    for name, m, n, k, dtype_tag, modes in EPILOGUE_SPECS:
        _set_fp32_policy(dtype_tag)
        dt = _torch_dtype(dtype_tag)
        g = torch.Generator(device="cpu").manual_seed(54321)
        a = ((torch.rand((m, k), generator=g) - 0.5) * 0.5).to(device=device, dtype=dt)
        b = (
            ((torch.rand((n, k), generator=g) - 0.5) * 0.5)
            .to(device=device, dtype=dt)
            .t()
        )
        mm_fp64 = torch.matmul(a.to(torch.float64), b.to(torch.float64))

        for mode in modes:
            print(f"[triton_epilogue] {name}_{mode}", file=sys.stderr)
            out_dt = torch.float32 if mode == "cast_f32_residual" else dt
            bias = ((torch.rand((n,), generator=g) - 0.5) * 0.5).to(
                device=device, dtype=out_dt
            )
            res = ((torch.rand((m, n), generator=g) - 0.5) * 0.5).to(
                device=device, dtype=out_dt
            )
            fn = _epilogue_fn(mode)

            bf = bias.to(torch.float64)
            rf = res.to(torch.float64)
            if mode == "bias_add":
                ref_unr = mm_fp64 + bf
                ref_bnd = ref_unr
            elif mode == "bias_silu":
                ref_unr = F.silu(mm_fp64 + bf)
                ref_bnd = F.silu((mm_fp64 + bf).to(dt).to(torch.float64))
            elif mode == "bias_gelu_tanh":
                ref_unr = F.gelu(mm_fp64 + bf, approximate="tanh")
                ref_bnd = F.gelu(
                    (mm_fp64 + bf).to(dt).to(torch.float64), approximate="tanh"
                )
            elif mode == "bias_residual":
                ref_unr = mm_fp64 + bf + rf
                ref_bnd = (mm_fp64 + bf).to(dt).to(torch.float64) + rf
            else:
                ref_unr = mm_fp64 + rf
                ref_bnd = mm_fp64.to(dt).to(torch.float64) + rf

            emulate_variants = (
                [False, True] if mode in ("bias_silu", "cast_f32_residual") else [False]
            )
            for emu in emulate_variants:
                r_triton = _compile_and_measure_triton(
                    device,
                    fn,
                    (a, b, bias, res),
                    {
                        "max_autotune": True,
                        "max_autotune_gemm_backends": "TRITON",
                        "triton.cudagraphs": False,
                        "benchmark_epilogue_fusion": True,
                        "emulate_precision_casts": emu,
                    },
                )
                out_t = r_triton.pop("out")
                acc_unr = (
                    _accuracy_summary(out_t, ref_unr) if out_t is not None else None
                )
                acc_bnd = (
                    _accuracy_summary(out_t, ref_bnd) if out_t is not None else None
                )
                del out_t

                r_both = None
                if not emu:
                    r_both = _compile_and_measure_triton(
                        device,
                        fn,
                        (a, b, bias, res),
                        {
                            "max_autotune": True,
                            "max_autotune_gemm_backends": "ATEN,TRITON",
                            "triton.cudagraphs": False,
                            "benchmark_epilogue_fusion": True,
                            "emulate_precision_casts": False,
                        },
                    )
                    r_both.pop("out")

                epilogue_results.append(
                    {
                        "case_name": f"{name}_{mode}" + ("_emu" if emu else ""),
                        "shape": [m, n, k],
                        "input_dtype": dtype_tag,
                        "mode": mode,
                        "emulate_precision_casts": emu,
                        "triton_only": r_triton,
                        "triton_only_acc_unrounded": acc_unr,
                        "triton_only_acc_boundary": acc_bnd,
                        "aten_triton": r_both,
                    }
                )
            del bias, res
        del a, b, mm_fp64
        torch.cuda.empty_cache()

    # 3. Triton Conv2d templates (NHWC and NCHW)
    conv_results = []
    for case in CONV_CASES:
        if not case.triton_subset:
            continue
        print(f"[triton_conv] {case.name}", file=sys.stderr)
        _set_fp32_policy(case.dtype)
        dt = _torch_dtype(case.dtype)
        g = torch.Generator(device="cpu").manual_seed(999)
        x_nchw = (
            (torch.rand((case.n, case.c_in, case.h, case.w), generator=g) - 0.5) * 0.5
        ).to(device=device, dtype=dt)
        w_nchw = (
            (torch.rand((case.c_out, case.c_in, case.kh, case.kw), generator=g) - 0.5)
            * 0.5
        ).to(device=device, dtype=dt)
        b_vec = (
            ((torch.rand((case.c_out,), generator=g) - 0.5) * 0.5).to(
                device=device, dtype=dt
            )
            if case.with_bias
            else None
        )

        stride = case.stride
        padding = case.padding
        if case.with_bias:

            def fn(x, w, b, _s=stride, _p=padding):
                return F.conv2d(x, w, b, stride=_s, padding=_p)
        else:

            def fn(x, w, _s=stride, _p=padding):
                return F.conv2d(x, w, None, stride=_s, padding=_p)

        x_nhwc = x_nchw.contiguous(memory_format=torch.channels_last)
        w_nhwc = w_nchw.contiguous(memory_format=torch.channels_last)

        args_nhwc = (x_nhwc, w_nhwc, b_vec) if case.with_bias else (x_nhwc, w_nhwc)
        args_nchw = (x_nchw, w_nchw, b_vec) if case.with_bias else (x_nchw, w_nchw)

        opts = {
            "max_autotune": True,
            "max_autotune_conv_backends": "TRITON",
            "max_autotune_gemm_backends": "TRITON",
            "triton.cudagraphs": False,
        }
        r_nhwc = _compile_and_measure_triton(device, fn, args_nhwc, opts)
        r_nhwc.pop("out")
        r_nchw = _compile_and_measure_triton(device, fn, args_nchw, opts)
        r_nchw.pop("out")

        conv_results.append(
            {
                "name": case.name,
                "dtype": case.dtype,
                "with_bias": case.with_bias,
                "triton_nhwc": r_nhwc,
                "triton_nchw": r_nchw,
            }
        )
        del x_nchw, w_nchw, x_nhwc, w_nhwc, b_vec
        torch.cuda.empty_cache()

    return {
        "matmul": matmul_results,
        "epilogue": epilogue_results,
        "conv": conv_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", choices=["3080", "3090"], default="3080")
    ap.add_argument("--mode", choices=["cublas_cudnn", "triton"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device, dev_name = _select_device(args.gpu)
    torch.cuda.set_device(device)
    smi_before = _nvidia_smi_snapshot(args.gpu)
    _warmup_clocks(device)

    triton_ver = None
    try:
        import triton  # type: ignore

        triton_ver = triton.__version__
    except ImportError:
        triton_ver = None

    data = (
        run_cublas_cudnn(device) if args.mode == "cublas_cudnn" else run_triton(device)
    )
    smi_after = _nvidia_smi_snapshot(args.gpu)

    payload = {
        "schema_version": 1,
        "gpu": args.gpu,
        "mode": args.mode,
        "provenance": {
            "python_executable": sys.executable,
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "triton_version": triton_ver,
            "gil_enabled": bool(getattr(sys, "_is_gil_enabled", lambda: True)()),
            "device_name": dev_name,
            "device_index": device.index,
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "git_head": _run_cmd(["git", "rev-parse", "HEAD"]),
            "nvidia_smi_before": smi_before,
            "nvidia_smi_after": smi_after,
        },
        **data,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
