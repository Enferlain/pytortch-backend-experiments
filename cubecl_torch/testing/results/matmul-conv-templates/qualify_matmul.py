"""Checkpoint 2 Dual-GPU Matmul Qualification Harness (OpenSpec 4x9.14 Task 2.7).

Measures representative scoreboard matmul geometries (fwd, dX, dW, tiny-M
modulation, cast-to-FP32 residual, bias+SiLU+residual, BMM) across BF16, FP16,
FP32 TF32, and FP32 IEEE, comparing:
  1. CubeCL default mode (deferred downstream-fusion-aware selection)
  2. CubeCL max-autotune-no-cudagraphs (top-K=6 shortlist vs cuBLAS+CubeCL epilogue)
  3. Competing baseline A: cuBLAS (`ExternKernelOut`) + compiled CubeCL epilogue
  4. Competing baseline B: Inductor+Triton (`max-autotune-no-cudagraphs`, run via
     the Triton reference venv when `--mode triton` is invoked)

Methodology:
  - Pin GPU by exact name substring (`3080` or `3090`).
  - Sustained P0 boost-clock warm-up (~40 ms GPU load) before timed windows.
  - Adaptive inner repetitions so every CUDA event window spans >= 4.0 ms.
  - 5 timed rounds per case; report median latency (us), raw rounds, and max abs
    error against eager reference at matched TF32/IEEE precision policy.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@dataclass(frozen=True)
class MatmulCase:
    name: str
    role: str
    op: str  # "mm_silu_res", "addmm_silu_res", "mm_fp32_res", "mm_standalone", "bmm_relu"
    shape: tuple[int, ...]  # (M, K, N) or (B, M, K, N)
    dtype: str  # "bfloat16", "float16", "float32"
    allow_tf32: bool = False
    transpose_a: bool = False
    transpose_b: bool = False


CASES: tuple[MatmulCase, ...] = (
    # Tiny-M FewRows modulation (proven standalone & fused win)
    MatmulCase(
        "moss_mod_tiny_m_bf16",
        "fwd_modulation",
        "addmm_silu_res",
        (4, 1536, 3072),
        "bfloat16",
    ),
    MatmulCase(
        "moss_mod_standalone_m4_bf16",
        "fwd_modulation_standalone",
        "mm_standalone",
        (4, 1536, 3072),
        "bfloat16",
    ),
    # Bandwidth/medium fused bias+SiLU+residual
    MatmulCase(
        "sdxl_attn_out_bf16",
        "fwd_fused_epilogue",
        "addmm_silu_res",
        (256, 1280, 1280),
        "bfloat16",
    ),
    MatmulCase(
        "anima_proj_fp16",
        "fwd_fused_epilogue",
        "addmm_silu_res",
        (256, 1024, 1024),
        "float16",
    ),
    # Cast-to-FP32 residual (exact store_output rounding boundary!)
    MatmulCase(
        "krea2_fp32_res_bf16",
        "fwd_fp32_residual",
        "mm_fp32_res",
        (512, 1024, 1024),
        "bfloat16",
    ),
    # Backward dX (NT layout) + epilogue
    MatmulCase(
        "sdxl_dx_nt_bf16",
        "bwd_dx_nt",
        "mm_silu_res",
        (512, 1280, 1280),
        "bfloat16",
        transpose_b=True,
    ),
    # Backward dW skinny split-K (TN layout) + epilogue
    MatmulCase(
        "qwen_dw_skinny_tn_bf16",
        "bwd_dw_splitk_tn",
        "mm_silu_res",
        (64, 4096, 128),
        "bfloat16",
        transpose_a=True,
    ),
    # Large compute-bound standalone GEMM (default mode stays on cuBLAS!)
    MatmulCase(
        "moss_large_ffn_bf16",
        "fwd_large_standalone",
        "mm_standalone",
        (2048, 2048, 2048),
        "bfloat16",
    ),
    # FP32 TF32 vs FP32 IEEE matched policies
    MatmulCase(
        "medium_fp32_tf32",
        "fwd_fp32_tf32",
        "addmm_silu_res",
        (256, 1024, 1024),
        "float32",
        allow_tf32=True,
    ),
    MatmulCase(
        "medium_fp32_ieee",
        "fwd_fp32_ieee",
        "addmm_silu_res",
        (256, 1024, 1024),
        "float32",
        allow_tf32=False,
    ),
    # Batched matmul + epilogue
    MatmulCase(
        "bmm_heads_fp16",
        "fwd_bmm_epilogue",
        "bmm_relu",
        (16, 128, 128, 128),
        "float16",
    ),
)

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def pick_device(gpu_substr: str) -> tuple[torch.device, str]:
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        if gpu_substr.lower() in name.lower():
            return torch.device("cuda", i), name
    raise RuntimeError(f"GPU matching {gpu_substr!r} not found")


def clock_warmup(device: torch.device, target_ms: float = 40.0) -> None:
    """Bring the GPU out of idle P8 into steady P0 boost clocks."""
    a = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
    b = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
    t0 = time.perf_counter()
    with torch.cuda.device(device):
        while (time.perf_counter() - t0) * 1000.0 < target_ms:
            _ = a @ b
        torch.cuda.synchronize(device)


def make_inputs_and_fn(case: MatmulCase, device: torch.device):
    torch.manual_seed(17)
    dt = DTYPES[case.dtype]
    if case.op == "bmm_relu":
        b_dim, m, k, n = case.shape
        x = torch.randn(b_dim, m, k, device=device, dtype=dt) * 0.1
        y = torch.randn(b_dim, k, n, device=device, dtype=dt) * 0.1

        def fn(a, b):
            return F.relu(torch.bmm(a, b))

        return fn, (x, y)

    m, k, n = case.shape
    if case.transpose_a:
        x_base = torch.randn(k, m, device=device, dtype=dt) * 0.05
        x = x_base.t()
    else:
        x = torch.randn(m, k, device=device, dtype=dt) * 0.05
    if case.transpose_b:
        y_base = torch.randn(n, k, device=device, dtype=dt) * 0.05
        y = y_base.t()
    else:
        y = torch.randn(k, n, device=device, dtype=dt) * 0.05

    if case.op == "mm_standalone":
        return (lambda a, b: torch.mm(a, b)), (x, y)
    if case.op == "mm_silu_res":
        res = torch.randn(m, n, device=device, dtype=dt) * 0.1
        return (lambda a, b, r: F.silu(torch.mm(a, b)) + r), (x, y, res)
    if case.op == "addmm_silu_res":
        bias = torch.randn(n, device=device, dtype=dt) * 0.1
        res = torch.randn(m, n, device=device, dtype=dt) * 0.1
        return (lambda bi, a, b, r: F.silu(torch.addmm(bi, a, b)) + r), (
            bias,
            x,
            y,
            res,
        )
    if case.op == "mm_fp32_res":
        res32 = torch.randn(m, n, device=device, dtype=torch.float32) * 0.1
        return (lambda a, b, r: (torch.mm(a, b)).to(torch.float32) + r), (x, y, res32)
    raise ValueError(f"unknown op {case.op}")


def time_fn(
    fn, args, device: torch.device, rounds: int = 5, window_ms: float = 4.0
) -> dict[str, Any]:
    # Re-boost GPU clocks right after any CPU compilation phase before timing.
    clock_warmup(device, target_ms=40.0)
    with torch.cuda.device(device):
        # Warmup
        for _ in range(5):
            out = fn(*args)
        torch.cuda.synchronize(device)

        # 1. End-to-end latency (includes Python/Dynamo/AOT wrapper overhead)
        s0 = torch.cuda.Event(enable_timing=True)
        e0 = torch.cuda.Event(enable_timing=True)
        s0.record()
        fn(*args)
        e0.record()
        torch.cuda.synchronize(device)
        single_ms = max(s0.elapsed_time(e0), 1e-4)
        inner = max(2, min(200, int(window_ms / single_ms) + 1))

        raw_us: list[float] = []
        for _ in range(rounds):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(inner):
                fn(*args)
            e.record()
            torch.cuda.synchronize(device)
            raw_us.append((s.elapsed_time(e) * 1000.0) / inner)

        # 2. Intrinsic GPU kernel duration via CUDA Graph replay (eliminates
        #    host Python/3.14t submit floor so GPU codegen is compared cleanly).
        graph_reps = 20
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(graph_reps):
                _ = fn(*args)
        g.replay()
        torch.cuda.synchronize(device)

        s0.record()
        g.replay()
        e0.record()
        torch.cuda.synchronize(device)
        g_single_ms = max(s0.elapsed_time(e0), 1e-4)
        g_inner = max(2, min(100, int(window_ms / g_single_ms) + 1))

        gpu_raw_us: list[float] = []
        for _ in range(rounds):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(g_inner):
                g.replay()
            e.record()
            torch.cuda.synchronize(device)
            gpu_raw_us.append((s.elapsed_time(e) * 1000.0) / (g_inner * graph_reps))

        return {
            "median_us": statistics.median(raw_us),
            "rounds_us": [round(x, 3) for x in raw_us],
            "inner_reps": inner,
            "gpu_median_us": statistics.median(gpu_raw_us),
            "gpu_rounds_us": [round(x, 3) for x in gpu_raw_us],
            "gpu_inner_reps": g_inner * graph_reps,
            "out": out,
        }


def run_cubecl_side(gpu_substr: str) -> dict[str, Any]:
    import cubecl_torch.inductor as ci

    ci.install()
    from torch._inductor import config as inductor_config

    from cubecl_torch.inductor import compile_backend
    from cubecl_torch.inductor import matmul_runtime as _mr
    from cubecl_torch.inductor.matmul_runtime import clear_matmul_caches

    _launch_counter = [0]
    _orig_launch = _mr.launch_prepared_matmul

    def _counting_launch(*a, **kw):
        _launch_counter[0] += 1
        return _orig_launch(*a, **kw)

    _mr.launch_prepared_matmul = _counting_launch

    device, gpu_name = pick_device(gpu_substr)
    clock_warmup(device)
    results: dict[str, Any] = {}

    for case in CASES:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = case.allow_tf32
        try:
            fn, args = make_inputs_and_fn(case, device)
            ref = fn(*args)
            torch.cuda.synchronize(device)

            # Baseline A: cuBLAS (`ExternKernelOut`) + compiled CubeCL epilogue
            torch._dynamo.reset()
            clear_matmul_caches()
            with inductor_config.patch(
                {"test_configs.force_extern_kernel_in_multi_template": True}
            ):
                t0 = time.perf_counter()
                c_base = torch.compile(fn, backend=compile_backend)
                _ = c_base(*args)
                torch.cuda.synchronize(device)
                base_compile_s = time.perf_counter() - t0
                base_t = time_fn(c_base, args, device)
                base_err = (base_t["out"].float() - ref.float()).abs().max().item()

            # CubeCL Default Mode (deferred downstream-fusion-aware selection)
            torch._dynamo.reset()
            clear_matmul_caches()
            t0 = time.perf_counter()
            c_def = torch.compile(fn, backend=compile_backend)
            _ = c_def(*args)
            torch.cuda.synchronize(device)
            def_compile_s = time.perf_counter() - t0
            _launch_counter[0] = 0
            def_t = time_fn(c_def, args, device)
            def_used_cubecl = _launch_counter[0] > 0
            def_err = (def_t["out"].float() - ref.float()).abs().max().item()

            # CubeCL max-autotune-no-cudagraphs
            torch._dynamo.reset()
            clear_matmul_caches()
            t0 = time.perf_counter()
            c_at = torch.compile(
                fn, backend=compile_backend, mode="max-autotune-no-cudagraphs"
            )
            _ = c_at(*args)
            torch.cuda.synchronize(device)
            at_compile_s = time.perf_counter() - t0
            _launch_counter[0] = 0
            at_t = time_fn(c_at, args, device)
            at_used_cubecl = _launch_counter[0] > 0
            at_err = (at_t["out"].float() - ref.float()).abs().max().item()

            results[case.name] = {
                "role": case.role,
                "op": case.op,
                "shape": list(case.shape),
                "dtype": case.dtype,
                "allow_tf32": case.allow_tf32,
                "cublas_plus_cubecl_epilogue": {
                    "median_us": round(base_t["median_us"], 3),
                    "gpu_median_us": round(base_t["gpu_median_us"], 3),
                    "rounds_us": base_t["rounds_us"],
                    "gpu_rounds_us": base_t["gpu_rounds_us"],
                    "inner_reps": base_t["inner_reps"],
                    "compile_s": round(base_compile_s, 3),
                    "max_err": base_err,
                },
                "cubecl_default": {
                    "median_us": round(def_t["median_us"], 3),
                    "gpu_median_us": round(def_t["gpu_median_us"], 3),
                    "rounds_us": def_t["rounds_us"],
                    "gpu_rounds_us": def_t["gpu_rounds_us"],
                    "inner_reps": def_t["inner_reps"],
                    "compile_s": round(def_compile_s, 3),
                    "max_err": def_err,
                    "used_cubecl_template": def_used_cubecl,
                    "speedup_vs_cublas_epi": round(
                        base_t["gpu_median_us"] / def_t["gpu_median_us"], 4
                    ),
                },
                "cubecl_max_autotune": {
                    "median_us": round(at_t["median_us"], 3),
                    "gpu_median_us": round(at_t["gpu_median_us"], 3),
                    "rounds_us": at_t["rounds_us"],
                    "gpu_rounds_us": at_t["gpu_rounds_us"],
                    "inner_reps": at_t["inner_reps"],
                    "compile_s": round(at_compile_s, 3),
                    "max_err": at_err,
                    "used_cubecl_template": at_used_cubecl,
                    "speedup_vs_cublas_epi": round(
                        base_t["gpu_median_us"] / at_t["gpu_median_us"], 4
                    ),
                },
            }
            print(
                f"[{gpu_name}] {case.name:28s} "
                f"GPU: cuBLAS+epi={base_t['gpu_median_us']:6.1f}us | "
                f"def={def_t['gpu_median_us']:6.1f}us ({base_t['gpu_median_us'] / def_t['gpu_median_us']:.2f}x, tpl={def_used_cubecl}) | "
                f"AT={at_t['gpu_median_us']:6.1f}us ({base_t['gpu_median_us'] / at_t['gpu_median_us']:.2f}x, tpl={at_used_cubecl}) "
                f"[e2e: {base_t['median_us']:.0f}/{def_t['median_us']:.0f}/{at_t['median_us']:.0f}us]",
                flush=True,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "python": platform.python_version(),
        "gil_enabled": bool(sys._is_gil_enabled()),
        "cases": results,
    }


def run_triton_side(gpu_substr: str) -> dict[str, Any]:
    device, gpu_name = pick_device(gpu_substr)
    clock_warmup(device)
    results: dict[str, Any] = {}

    for case in CASES:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = case.allow_tf32
        try:
            fn, args = make_inputs_and_fn(case, device)
            ref = fn(*args)
            torch.cuda.synchronize(device)

            torch._dynamo.reset()
            t0 = time.perf_counter()
            c_def = torch.compile(fn)
            _ = c_def(*args)
            torch.cuda.synchronize(device)
            def_compile_s = time.perf_counter() - t0
            def_t = time_fn(c_def, args, device)
            def_err = (def_t["out"].float() - ref.float()).abs().max().item()

            torch._dynamo.reset()
            t0 = time.perf_counter()
            c_at = torch.compile(
                fn,
                options={
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN,TRITON",
                },
            )
            _ = c_at(*args)
            torch.cuda.synchronize(device)
            at_compile_s = time.perf_counter() - t0
            at_t = time_fn(c_at, args, device)
            at_err = (at_t["out"].float() - ref.float()).abs().max().item()

            results[case.name] = {
                "triton_default": {
                    "median_us": round(def_t["median_us"], 3),
                    "gpu_median_us": round(def_t["gpu_median_us"], 3),
                    "rounds_us": def_t["rounds_us"],
                    "gpu_rounds_us": def_t["gpu_rounds_us"],
                    "inner_reps": def_t["inner_reps"],
                    "compile_s": round(def_compile_s, 3),
                    "max_err": def_err,
                },
                "triton_max_autotune": {
                    "median_us": round(at_t["median_us"], 3),
                    "gpu_median_us": round(at_t["gpu_median_us"], 3),
                    "rounds_us": at_t["rounds_us"],
                    "gpu_rounds_us": at_t["gpu_rounds_us"],
                    "inner_reps": at_t["inner_reps"],
                    "compile_s": round(at_compile_s, 3),
                    "max_err": at_err,
                },
            }
            print(
                f"[{gpu_name} TRITON] {case.name:28s} "
                f"GPU: default={def_t['gpu_median_us']:6.1f}us | "
                f"autotune={at_t['gpu_median_us']:6.1f}us "
                f"[e2e: {def_t['median_us']:.0f}/{at_t['median_us']:.0f}us]",
                flush=True,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "python": platform.python_version(),
        "cases": results,
    }


def write_summary(out_dir: Path, data_by_gpu: dict[str, dict[str, Any]]) -> None:
    lines = [
        "# Checkpoint 2 Dual-GPU Matmul Qualification Summary",
        "",
        "Compares CubeCL matmul templates (`default` deferred selection and `max-autotune-no-cudagraphs`) against:",
        "1. **cuBLAS + compiled CubeCL epilogue** (`ExternKernelOut` + CubeCL pointwise epilogue), and",
        "2. **Inductor+Triton** (`default` and `max_autotune` with `ATEN,TRITON`) at matched FP16, BF16, FP32 TF32, and FP32 IEEE precision policies.",
        "",
    ]
    for label, payload in data_by_gpu.items():
        cube = payload["cubecl"]
        trit = payload.get("triton")
        lines.extend(
            [
                f"## {cube['gpu']} (`{label}`)",
                "",
                "Intrinsic GPU kernel latency (µs, 20-op CUDA Graph replay at locked P0 clocks; end-to-end Python call times preserved in JSON):",
                "",
                "| Case | Role | Dtype / Policy | cuBLAS+CubeCL Epi (µs) | CubeCL Default (µs) | CubeCL Max-Autotune (µs) | Triton Default (µs) | Triton Max-Autotune (µs) | CubeCL-AT vs cuBLAS+Epi | CubeCL-AT vs Triton-AT |",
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
            base_us = cdata["cublas_plus_cubecl_epilogue"]["gpu_median_us"]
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
            "*(T) = CubeK matmul template selected; (E) = cuBLAS `ExternKernelOut` (`inductor_extern`) selected.*"
        )
        lines.append("")
    (out_dir / "checkpoint2-matmul-summary.md").write_text("\n".join(lines) + "\n")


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
            c_file = out_dir / f"checkpoint2-matmul-{tag}-cubecl.json"
            t_file = out_dir / f"checkpoint2-matmul-{tag}-triton.json"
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
