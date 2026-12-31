"""Checkpoint 3 dual-GPU Conv2d qualification harness (OpenSpec 4x9.14 Task 3.4).

Compares CubeCL native NHWC Conv2d templates (`default` deferred selection and
`max-autotune-no-cudagraphs`) against:
  (a) cuDNN + compiled CubeCL epilogue (`inductor_extern` + CubeCL pointwise),
  (b) Inductor+Triton (`default` and `max-autotune-no-cudagraphs`, run via
      `/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`) at matched policies.

Also measures standalone `sdxl_l0_res` with vs without vectorized per-channel
bias directly through the CubeK bridge to verify Task 3.1 bias-regression
elimination.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


@dataclasses.dataclass(frozen=True)
class ConvCase:
    name: str
    role: str
    op: str  # "fwd_silu_res" | "fwd_lrelu" | "fwd_silu" | "bwd_dx" | "bwd_dw"
    n: int
    ci: int
    co: int
    h: int
    w: int
    k: int
    stride: int
    pad: int
    dtype: str
    allow_tf32: bool
    channels_last: bool = True


CASES: tuple[ConvCase, ...] = (
    ConvCase(
        "sdxl_stem_c4_bf16",
        "fwd_nhwc_stem",
        "fwd_silu_res",
        1,
        4,
        320,
        128,
        128,
        3,
        1,
        1,
        "bfloat16",
        False,
        True,
    ),
    ConvCase(
        "sdxl_l0_res_bf16",
        "fwd_nhwc_fused",
        "fwd_silu_res",
        1,
        320,
        320,
        64,
        64,
        3,
        1,
        1,
        "bfloat16",
        False,
        True,
    ),
    ConvCase(
        "sdxl_l1_res_bf16",
        "fwd_nhwc_fused",
        "fwd_silu_res",
        1,
        640,
        640,
        32,
        32,
        3,
        1,
        1,
        "bfloat16",
        False,
        True,
    ),
    ConvCase(
        "sdxl_l2_res_bf16",
        "fwd_nhwc_fused",
        "fwd_silu_res",
        1,
        1280,
        1280,
        16,
        16,
        3,
        1,
        1,
        "bfloat16",
        False,
        True,
    ),
    ConvCase(
        "sdxl_down_s2_fp16",
        "fwd_nhwc_s2",
        "fwd_lrelu",
        1,
        320,
        640,
        64,
        64,
        3,
        2,
        1,
        "float16",
        False,
        True,
    ),
    ConvCase(
        "sdxl_l1_tf32",
        "fwd_nhwc_tf32",
        "fwd_silu",
        1,
        320,
        320,
        32,
        32,
        3,
        1,
        1,
        "float32",
        True,
        True,
    ),
    ConvCase(
        "sdxl_l1_ieee",
        "fwd_nhwc_ieee",
        "fwd_silu",
        1,
        320,
        320,
        32,
        32,
        3,
        1,
        1,
        "float32",
        False,
        True,
    ),
    ConvCase(
        "sdxl_l0_dx_s1_bf16",
        "bwd_dx_nhwc",
        "bwd_dx",
        1,
        320,
        320,
        64,
        64,
        3,
        1,
        1,
        "bfloat16",
        False,
        True,
    ),
    ConvCase(
        "sdxl_l0_dw_s1_bf16",
        "bwd_dw_nhwc",
        "bwd_dw",
        1,
        320,
        320,
        64,
        64,
        3,
        1,
        1,
        "bfloat16",
        False,
        True,
    ),
    ConvCase(
        "sdxl_down_dx_s2_bf16",
        "bwd_dx_phased",
        "bwd_dx",
        1,
        320,
        640,
        64,
        64,
        3,
        2,
        1,
        "bfloat16",
        False,
        True,
    ),
    ConvCase(
        "sdxl_l0_nchw_bf16",
        "fwd_nchw_fused",
        "fwd_silu_res",
        1,
        320,
        320,
        64,
        64,
        3,
        1,
        1,
        "bfloat16",
        False,
        False,
    ),
)


def pick_device(gpu_substr: str) -> torch.device:
    for idx in range(torch.cuda.device_count()):
        if gpu_substr.lower() in torch.cuda.get_device_name(idx).lower():
            return torch.device("cuda", idx)
    raise RuntimeError(f"no CUDA GPU matching {gpu_substr!r}")


def warmup_clocks(dev: torch.device) -> None:
    # Run >= 350 ms of sustained compute+bandwidth load so NVIDIA P-state
    # hysteresis reliably ramps graphics & memory clocks from P8/P5 to P2.
    with torch.cuda.device(dev):
        a = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
        b = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.35:
            for _ in range(10):
                _ = a @ b
            torch.cuda.synchronize(dev)


def make_inputs_and_fn(case: ConvCase, dev: torch.device):
    torch.manual_seed(123)
    dt = getattr(torch, case.dtype)
    mf = torch.channels_last if case.channels_last else torch.contiguous_format
    x = (torch.randn(case.n, case.ci, case.h, case.w, device=dev, dtype=dt) * 0.1).to(
        memory_format=mf
    )
    w = (torch.randn(case.co, case.ci, case.k, case.k, device=dev, dtype=dt) * 0.1).to(
        memory_format=mf
    )
    bias = torch.randn(case.co, device=dev, dtype=dt) * 0.1
    ho = (case.h + 2 * case.pad - case.k) // case.stride + 1
    wo = (case.w + 2 * case.pad - case.k) // case.stride + 1
    res = (torch.randn(case.n, case.co, ho, wo, device=dev, dtype=dt) * 0.1).to(
        memory_format=mf
    )
    st, pd = case.stride, case.pad

    if case.op == "fwd_silu_res":
        return (
            lambda inp, wt, bi, r: (
                F.silu(F.conv2d(inp, wt, bi, stride=st, padding=pd)) + r
            ),
            (x, w, bias, res),
        )
    if case.op == "fwd_lrelu":
        return (
            lambda inp, wt, bi: F.leaky_relu(
                F.conv2d(inp, wt, bi, stride=st, padding=pd), 0.1
            ),
            (x, w, bias),
        )
    if case.op == "fwd_silu":
        return (
            lambda inp, wt, bi: F.silu(F.conv2d(inp, wt, bi, stride=st, padding=pd)),
            (x, w, bias),
        )
    if case.op == "bwd_dx":
        go = res

        def fn_dx(grad_out, inp, wt):
            dx, _, _ = torch.ops.aten.convolution_backward(
                grad_out,
                inp,
                wt,
                None,
                [st, st],
                [pd, pd],
                [1, 1],
                False,
                [0, 0],
                1,
                (True, False, False),
            )
            return dx

        return fn_dx, (go, x, w)

    # bwd_dw
    go = res

    def fn_dw(grad_out, inp, wt):
        _, dw, _ = torch.ops.aten.convolution_backward(
            grad_out,
            inp,
            wt,
            None,
            [st, st],
            [pd, pd],
            [1, 1],
            False,
            [0, 0],
            1,
            (False, True, False),
        )
        return dw

    return fn_dw, (go, x, w)


def time_fn(fn, args, dev: torch.device, *, rounds: int = 5) -> dict[str, Any]:
    # Lock P0 clocks right before timing (especially after long compiles).
    warmup_clocks(dev)
    with torch.cuda.device(dev):
        for _ in range(5):
            fn(*args)
        torch.cuda.synchronize(dev)

        # Probe single-call latency for adaptive inner_reps.
        s0 = torch.cuda.Event(enable_timing=True)
        e0 = torch.cuda.Event(enable_timing=True)
        s0.record()
        for _ in range(5):
            fn(*args)
        e0.record()
        torch.cuda.synchronize(dev)
        probe_ms = max(s0.elapsed_time(e0) / 5.0, 0.01)
        inner = max(5, min(40, int(4.0 / probe_ms)))

        # End-to-end rounds (including Python/C++ dispatch).
        e2e_rounds: list[float] = []
        for _ in range(rounds):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(inner):
                fn(*args)
            e.record()
            torch.cuda.synchronize(dev)
            e2e_rounds.append(s.elapsed_time(e) * 1000.0 / inner)

        # Intrinsic GPU kernel latency via 10-op CUDA Graph replay.
        graph_reps = 10
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(graph_reps):
                fn(*args)
        torch.cuda.synchronize(dev)
        g.replay()
        torch.cuda.synchronize(dev)

        gpu_rounds: list[float] = []
        for _ in range(rounds):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            g.replay()
            e.record()
            torch.cuda.synchronize(dev)
            gpu_rounds.append(s.elapsed_time(e) * 1000.0 / graph_reps)

    return {
        "median_us": round(statistics.median(e2e_rounds), 3),
        "gpu_median_us": round(statistics.median(gpu_rounds), 3),
        "rounds_us": [round(x, 3) for x in e2e_rounds],
        "gpu_rounds_us": [round(x, 3) for x in gpu_rounds],
        "inner_reps": inner,
    }


def measure_sdxl_l0_bias_regression_check(dev: torch.device) -> dict[str, Any]:
    """Directly verify Task 3.1: vectorized per-channel bias on sdxl_l0_res."""
    from cubecl_torch.runtime import bridge

    torch.manual_seed(7)
    x = torch.randn((1, 64, 64, 320), device=dev, dtype=torch.bfloat16) * 0.1
    w = torch.randn((320, 3, 3, 320), device=dev, dtype=torch.bfloat16) * 0.1
    b = torch.randn(320, device=dev, dtype=torch.bfloat16) * 0.1
    out = torch.empty_like(x)

    c_no = bridge.conv_candidates(
        dev,
        "forward",
        x.shape,
        x.stride(),
        w.shape,
        w.stride(),
        out.shape,
        out.stride(),
        (1, 1),
        (1, 1),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_bias=False,
    )
    c_bi = bridge.conv_candidates(
        dev,
        "forward",
        x.shape,
        x.stride(),
        w.shape,
        w.stride(),
        out.shape,
        out.stride(),
        (1, 1),
        (1, 1),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_bias=True,
    )
    h_no = bridge.prepare_conv(
        "forward", x, w, out, (1, 1), (1, 1), (1, 1), c_no[0]["name"]
    )
    h_bi = bridge.prepare_conv(
        "forward", x, w, out, (1, 1), (1, 1), (1, 1), c_bi[0]["name"], bias=b
    )
    try:
        t_no = time_fn(
            lambda: bridge.launch_prepared_conv(h_no, x, w, out=out), (), dev
        )
        t_bi = time_fn(
            lambda: bridge.launch_prepared_conv(h_bi, x, w, bias=b, out=out), (), dev
        )
    finally:
        bridge.release_prepared(dev, h_no)
        bridge.release_prepared(dev, h_bi)
    return {
        "no_bias_candidate": c_no[0]["name"],
        "no_bias_out_width": c_no[0]["out_width"],
        "no_bias_gpu_us": t_no["gpu_median_us"],
        "with_bias_candidate": c_bi[0]["name"],
        "with_bias_out_width": c_bi[0]["out_width"],
        "with_bias_gpu_us": t_bi["gpu_median_us"],
        "bias_overhead_ratio": round(t_bi["gpu_median_us"] / t_no["gpu_median_us"], 3),
    }


def run_cubecl_side(gpu_substr: str) -> dict[str, Any]:
    import cubecl_torch.inductor as ci

    ci.install()
    from torch._inductor import config as inductor_config

    from cubecl_torch.inductor import compile_backend
    from cubecl_torch.inductor import conv_runtime as _cr
    from cubecl_torch.inductor.conv_runtime import clear_conv_caches

    _launch_counter = [0]
    _orig_launch = _cr.launch_prepared_conv

    def _counting_launch(*args, **kwargs):
        _launch_counter[0] += 1
        return _orig_launch(*args, **kwargs)

    _cr.launch_prepared_conv = _counting_launch

    dev = pick_device(gpu_substr)
    gpu_name = torch.cuda.get_device_name(dev)
    warmup_clocks(dev)

    bias_check = measure_sdxl_l0_bias_regression_check(dev)
    print(
        f"[{gpu_name} BIAS CHECK] sdxl_l0_res: no_bias={bias_check['no_bias_gpu_us']:.1f}us (w={bias_check['no_bias_out_width']}) | "
        f"with_bias={bias_check['with_bias_gpu_us']:.1f}us (w={bias_check['with_bias_out_width']}) "
        f"ratio={bias_check['bias_overhead_ratio']:.2f}x",
        flush=True,
    )

    results: dict[str, Any] = {}
    for case in CASES:
        prev_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = case.allow_tf32
        try:
            fn, args = make_inputs_and_fn(case, dev)
            ref = fn(*args)
            torch.cuda.synchronize(dev)

            # 1. Baseline: cuDNN extern + compiled CubeCL epilogue
            torch._dynamo.reset()
            clear_conv_caches()
            t0 = time.perf_counter()
            with inductor_config.patch(
                {"test_configs.force_extern_kernel_in_multi_template": True}
            ):
                c_base = torch.compile(fn, backend=compile_backend)
                out_base = c_base(*args)
                torch.cuda.synchronize(dev)
            base_compile_s = time.perf_counter() - t0
            base_err = float((out_base.float() - ref.float()).abs().max().item())
            base_t = time_fn(c_base, args, dev)

            # 2. CubeCL default (deferred selection)
            torch._dynamo.reset()
            clear_conv_caches()
            t0 = time.perf_counter()
            c_def = torch.compile(fn, backend=compile_backend)
            out_def = c_def(*args)
            torch.cuda.synchronize(dev)
            def_compile_s = time.perf_counter() - t0
            def_err = float((out_def.float() - ref.float()).abs().max().item())
            _launch_counter[0] = 0
            def_t = time_fn(c_def, args, dev)
            def_used_tpl = _launch_counter[0] > 0

            # 3. CubeCL max-autotune-no-cudagraphs
            torch._dynamo.reset()
            clear_conv_caches()
            t0 = time.perf_counter()
            c_at = torch.compile(
                fn, backend=compile_backend, mode="max-autotune-no-cudagraphs"
            )
            out_at = c_at(*args)
            torch.cuda.synchronize(dev)
            at_compile_s = time.perf_counter() - t0
            at_err = float((out_at.float() - ref.float()).abs().max().item())
            _launch_counter[0] = 0
            at_t = time_fn(c_at, args, dev)
            at_used_tpl = _launch_counter[0] > 0

            results[case.name] = {
                "role": case.role,
                "op": case.op,
                "shape": [
                    case.n,
                    case.ci,
                    case.co,
                    case.h,
                    case.w,
                    case.k,
                    case.stride,
                ],
                "dtype": case.dtype,
                "allow_tf32": case.allow_tf32,
                "channels_last": case.channels_last,
                "cudnn_plus_cubecl_epilogue": {
                    **base_t,
                    "compile_s": round(base_compile_s, 3),
                    "max_err": base_err,
                },
                "cubecl_default": {
                    **def_t,
                    "compile_s": round(def_compile_s, 3),
                    "max_err": def_err,
                    "used_cubecl_template": def_used_tpl,
                    "speedup_vs_cudnn_epi": round(
                        base_t["gpu_median_us"] / def_t["gpu_median_us"], 4
                    ),
                },
                "cubecl_max_autotune": {
                    **at_t,
                    "compile_s": round(at_compile_s, 3),
                    "max_err": at_err,
                    "used_cubecl_template": at_used_tpl,
                    "speedup_vs_cudnn_epi": round(
                        base_t["gpu_median_us"] / at_t["gpu_median_us"], 4
                    ),
                },
            }
            print(
                f"[{gpu_name}] {case.name:24s} "
                f"GPU: cuDNN+epi={base_t['gpu_median_us']:6.1f}us | "
                f"def={def_t['gpu_median_us']:6.1f}us ({base_t['gpu_median_us'] / def_t['gpu_median_us']:.2f}x, tpl={def_used_tpl}) | "
                f"AT={at_t['gpu_median_us']:6.1f}us ({base_t['gpu_median_us'] / at_t['gpu_median_us']:.2f}x, tpl={at_used_tpl}) "
                f"[e2e: {base_t['median_us']:.0f}/{def_t['median_us']:.0f}/{at_t['median_us']:.0f}us]",
                flush=True,
            )
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32

    return {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "python": platform.python_version(),
        "gil_enabled": bool(sys._is_gil_enabled())
        if hasattr(sys, "_is_gil_enabled")
        else True,
        "sdxl_l0_bias_check": bias_check,
        "cases": results,
    }


def run_triton_side(gpu_substr: str) -> dict[str, Any]:
    dev = pick_device(gpu_substr)
    gpu_name = torch.cuda.get_device_name(dev)
    warmup_clocks(dev)

    results: dict[str, Any] = {}
    for case in CASES:
        prev_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = case.allow_tf32
        try:
            fn, args = make_inputs_and_fn(case, dev)
            ref = fn(*args)
            torch.cuda.synchronize(dev)

            torch._dynamo.reset()
            t0 = time.perf_counter()
            c_def = torch.compile(fn)
            out_def = c_def(*args)
            torch.cuda.synchronize(dev)
            def_compile_s = time.perf_counter() - t0
            def_err = float((out_def.float() - ref.float()).abs().max().item())
            def_t = time_fn(c_def, args, dev)

            torch._dynamo.reset()
            t0 = time.perf_counter()
            c_at = torch.compile(fn, mode="max-autotune-no-cudagraphs")
            out_at = c_at(*args)
            torch.cuda.synchronize(dev)
            at_compile_s = time.perf_counter() - t0
            at_err = float((out_at.float() - ref.float()).abs().max().item())
            at_t = time_fn(c_at, args, dev)

            results[case.name] = {
                "triton_default": {
                    **def_t,
                    "compile_s": round(def_compile_s, 3),
                    "max_err": def_err,
                },
                "triton_max_autotune": {
                    **at_t,
                    "compile_s": round(at_compile_s, 3),
                    "max_err": at_err,
                },
            }
            print(
                f"[{gpu_name} TRITON] {case.name:24s} "
                f"GPU: default={def_t['gpu_median_us']:6.1f}us | "
                f"autotune={at_t['gpu_median_us']:6.1f}us "
                f"[e2e: {def_t['median_us']:.0f}/{at_t['median_us']:.0f}us]",
                flush=True,
            )
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32

    return {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "python": platform.python_version(),
        "cases": results,
    }


def write_summary(out_dir: Path, data_by_gpu: dict[str, dict[str, Any]]) -> None:
    lines = [
        "# Checkpoint 3 Dual-GPU Conv2d Qualification Summary",
        "",
        "Compares CubeCL native NHWC Conv2d templates (`default` deferred selection and `max-autotune-no-cudagraphs`) against:",
        "1. **cuDNN + compiled CubeCL epilogue** (`inductor_extern` cuDNN + CubeCL pointwise epilogue), and",
        "2. **Inductor+Triton** (`default` and `max-autotune-no-cudagraphs`) at matched BF16, FP16, FP32 TF32, and FP32 IEEE policies.",
        "",
    ]
    for label, payload in data_by_gpu.items():
        cube = payload["cubecl"]
        trit = payload.get("triton")
        bc = cube.get("sdxl_l0_bias_check")
        lines.extend([f"## {cube['gpu']} (`{label}`)", ""])
        if bc:
            lines.extend(
                [
                    (
                        f"**Task 3.1 `sdxl_l0_res` vectorized bias check:** "
                        f"no-bias `{bc['no_bias_gpu_us']:.1f} µs` (`out_width={bc['no_bias_out_width']}`) vs "
                        f"with-bias `{bc['with_bias_gpu_us']:.1f} µs` (`out_width={bc['with_bias_out_width']}`), "
                        f"overhead ratio `{bc['bias_overhead_ratio']:.2f}x` (prior scalar-store regression was ~2.5x)."
                    ),
                    "",
                ]
            )
        lines.extend(
            [
                "Intrinsic GPU kernel latency (µs, 10-op CUDA Graph replay at locked P0 clocks; end-to-end Python call times preserved in JSON):",
                "",
                "| Case | Role | Dtype / Policy | cuDNN+CubeCL Epi (µs) | CubeCL Default (µs) | CubeCL Max-Autotune (µs) | Triton Default (µs) | Triton Max-Autotune (µs) | CubeCL-AT vs cuDNN+Epi | CubeCL-AT vs Triton-AT |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cname, cdata in cube["cases"].items():
            pol = (
                f"{cdata['dtype']} (TF32)"
                if cdata["dtype"] == "float32" and cdata["allow_tf32"]
                else (
                    "float32 (IEEE)" if cdata["dtype"] == "float32" else cdata["dtype"]
                )
            )
            base_us = cdata["cudnn_plus_cubecl_epilogue"]["gpu_median_us"]
            def_us = cdata["cubecl_default"]["gpu_median_us"]
            at_us = cdata["cubecl_max_autotune"]["gpu_median_us"]
            def_tag = (
                " (T)" if cdata["cubecl_default"]["used_cubecl_template"] else " (E)"
            )
            at_tag = (
                " (T)"
                if cdata["cubecl_max_autotune"]["used_cubecl_template"]
                else " (E)"
            )
            t_def_us = (
                trit["cases"][cname]["triton_default"]["gpu_median_us"]
                if trit
                else None
            )
            t_at_us = (
                trit["cases"][cname]["triton_max_autotune"]["gpu_median_us"]
                if trit
                else None
            )
            vs_base = base_us / at_us
            vs_trit = (t_at_us / at_us) if t_at_us else None
            lines.append(
                f"| `{cname}` | {cdata['role']} | {pol} | {base_us:.1f} | {def_us:.1f}{def_tag} | {at_us:.1f}{at_tag} | "
                f"{f'{t_def_us:.1f}' if t_def_us is not None else '—'} | "
                f"{f'{t_at_us:.1f}' if t_at_us is not None else '—'} | "
                f"{vs_base:.2f}x | {f'{vs_trit:.2f}x' if vs_trit is not None else '—'} |"
            )
        lines.append("")
        lines.append(
            "*(T) = CubeK Conv2d template selected; (E) = cuDNN `inductor_extern` selected.*"
        )
        lines.append("")
    (out_dir / "checkpoint3-conv-summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cubecl", "triton", "merge"), required=True)
    parser.add_argument("--gpu", default="3080")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "cubecl":
        res = run_cubecl_side(args.gpu)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
    elif args.mode == "triton":
        res = run_triton_side(args.gpu)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
    else:
        out_dir = out_path
        merged: dict[str, dict[str, Any]] = {}
        for tag in ("rtx3080", "rtx3090"):
            c_file = out_dir / f"checkpoint3-conv-{tag}-cubecl.json"
            t_file = out_dir / f"checkpoint3-conv-{tag}-triton.json"
            if c_file.exists():
                merged[tag] = {
                    "cubecl": json.loads(c_file.read_text()),
                    "triton": json.loads(t_file.read_text())
                    if t_file.exists()
                    else None,
                }
        write_summary(out_dir, merged)


if __name__ == "__main__":
    main()
