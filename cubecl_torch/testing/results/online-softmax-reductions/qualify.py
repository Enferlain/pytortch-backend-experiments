"""Dual-GPU accuracy and speed qualification for online-softmax-reductions (4x9.10).

Runs identical workloads under:
  - CubeCL (`--backend cubecl` via `.venv/bin/python`, no Triton, free-threaded 3.14t)
  - Inductor+Triton (`--backend triton` via `/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`)

Pinned by GPU device name (`3080` or `3090`), with GPU clock warm-up before
CUDA-event timing and independent `float64` / `decimal.Decimal` accuracy references.
"""

from __future__ import annotations

import argparse
import decimal
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

WORKLOADS = [
    # (name, op, shape, dim, dtype, kind)
    # Short persistent
    ("softmax_64x128_f32", "softmax", (64, 128), -1, "float32", "normal"),
    ("softmax_64x128_bf16", "softmax", (64, 128), -1, "bfloat16", "normal"),
    ("log_softmax_64x128_f32", "log_softmax", (64, 128), -1, "float32", "normal"),
    ("softmax_64x512_f32", "softmax", (64, 512), -1, "float32", "normal"),
    ("softmax_64x512_bf16", "softmax", (64, 512), -1, "bfloat16", "normal"),
    ("log_softmax_64x512_f32", "log_softmax", (64, 512), -1, "float32", "normal"),
    # Medium streaming
    ("softmax_300x4096_f32", "softmax", (300, 4096), -1, "float32", "normal"),
    ("softmax_300x4096_bf16", "softmax", (300, 4096), -1, "bfloat16", "normal"),
    ("log_softmax_300x4096_f32", "log_softmax", (300, 4096), -1, "float32", "normal"),
    # Long streaming
    ("softmax_2048x8192_f32", "softmax", (2048, 8192), -1, "float32", "normal"),
    ("softmax_2048x8192_bf16", "softmax", (2048, 8192), -1, "bfloat16", "normal"),
    ("log_softmax_2048x8192_f32", "log_softmax", (2048, 8192), -1, "float32", "normal"),
    # Split (even + ragged)
    ("softmax_8x131072_f32", "softmax", (8, 131072), -1, "float32", "normal"),
    ("softmax_8x131072_bf16", "softmax", (8, 131072), -1, "bfloat16", "normal"),
    ("log_softmax_8x131072_f32", "log_softmax", (8, 131072), -1, "float32", "normal"),
    ("softmax_8x65539_f32", "softmax", (8, 65539), -1, "float32", "normal"),
    ("softmax_8x65539_bf16", "softmax", (8, 65539), -1, "bfloat16", "normal"),
    ("log_softmax_8x65539_f32", "log_softmax", (8, 65539), -1, "float32", "normal"),
    # Strided column
    ("softmax_col_1024x128_f32", "softmax", (1024, 128), 0, "float32", "normal"),
    (
        "log_softmax_col_1024x128_f32",
        "log_softmax",
        (1024, 128),
        0,
        "float32",
        "normal",
    ),
    # Float64
    ("softmax_1024x4096_f64", "softmax", (1024, 4096), -1, "float64", "normal"),
    ("log_softmax_1024x4096_f64", "log_softmax", (1024, 4096), -1, "float64", "normal"),
    # Wide logit spread (small nonzero probabilities, checked against Decimal)
    ("softmax_wide_16x4096_f32", "softmax", (16, 4096), -1, "float32", "wide_f32"),
    ("softmax_wide_16x4096_f64", "softmax", (16, 4096), -1, "float64", "wide_f64"),
]

DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
}


def pick_device(substring: str) -> torch.device:
    for idx in range(torch.cuda.device_count()):
        if substring.lower() in torch.cuda.get_device_name(idx).lower():
            torch.cuda.set_device(idx)
            return torch.device(f"cuda:{idx}")
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    raise RuntimeError(f"No CUDA device matching {substring!r}; found {names}")


def warmup_clocks(device: torch.device, seconds: float = 0.6) -> None:
    a = torch.randn((2048, 2048), device=device, dtype=torch.float16)
    b = torch.randn((2048, 2048), device=device, dtype=torch.float16)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        _ = a @ b
    torch.cuda.synchronize(device)


def make_inputs(shape, dtype_name: str, kind: str, device: torch.device):
    dt = DTYPES[dtype_name]
    g = torch.Generator(device="cpu").manual_seed(2026)
    if kind == "wide_f32":
        row = torch.linspace(0.0, -20.0, shape[1], dtype=dt)
        x = row.unsqueeze(0).repeat(shape[0], 1).to(device)
    elif kind == "wide_f64":
        row = torch.linspace(0.0, -70.0, shape[1], dtype=dt)
        x = row.unsqueeze(0).repeat(shape[0], 1).to(device)
    else:
        x = (torch.randn(shape, generator=g, dtype=dt) * 3.0).to(device)
    grad_out = torch.randn(shape, generator=g, dtype=dt).to(device)
    return x, grad_out


def decimal_wide_softmax_row(row_cpu: torch.Tensor) -> list[decimal.Decimal]:
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        vals = [decimal.Decimal(float(v)) for v in row_cpu.tolist()]
        m = max(vals)
        exps = [(v - m).exp() for v in vals]
        s = sum(exps)
        return [e / s for e in exps]


def time_cupti_us(
    fn, device: torch.device, warmup: int = 10, iters: int = 30
) -> tuple[float, list[dict]]:
    """Measure intrinsic GPU kernel duration (us/iter) and kernel census via CUPTI.

    Warms GPU boost clocks immediately before profiling so compilation pauses
    between workloads never drop the GPU into P8 idle clocks during microsecond
    kernel runs.
    """
    warmup_clocks(device, seconds=0.15)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)
    kernels = []
    total_us = 0.0
    for evt in prof.key_averages():
        if evt.self_device_time_total > 0 and evt.count > 0:
            us_per_iter = float(evt.self_device_time_total) / iters
            total_us += us_per_iter
            kernels.append(
                {
                    "name": evt.key,
                    "calls_per_iter": round(evt.count / iters, 2),
                    "us_per_iter": round(us_per_iter, 2),
                }
            )
    kernels.sort(key=lambda k: k["us_per_iter"], reverse=True)
    return round(total_us, 2), kernels


def _run_one_workload(
    backend: str,
    compile_backend,
    device: torch.device,
    dev_name: str,
    name: str,
    op_name: str,
    shape: tuple[int, ...],
    dim: int,
    dtype_name: str,
    kind: str,
) -> dict:
    op_fn = F.softmax if op_name == "softmax" else F.log_softmax
    x0, grad_out = make_inputs(shape, dtype_name, kind, device)

    # Reference in float64 (and Decimal for wide-logit rows).
    xr = x0.detach().double().requires_grad_(True)
    yr = op_fn(xr, dim=dim)
    yr.backward(grad_out.double())
    ref_fwd = yr.detach()
    ref_bwd = xr.grad.detach()

    # Forward-only compiled function (for forward timing & accuracy).
    torch._dynamo.reset()

    def _call(t):
        return op_fn(t, dim=dim)

    fwd_compiled = torch.compile(_call, backend=compile_backend)
    y_fwd = fwd_compiled(x0)
    torch.cuda.synchronize(device)
    fwd_us, fwd_kernels = time_cupti_us(lambda: fwd_compiled(x0), device)

    # Forward + backward compiled function (for backward timing & accuracy).
    torch._dynamo.reset()
    x_bwd = x0.detach().clone().requires_grad_(True)
    fb_compiled = torch.compile(_call, backend=compile_backend)

    def run_fwd_bwd():
        x_bwd.grad = None
        out = fb_compiled(x_bwd)
        out.backward(grad_out)
        return out

    y_fb = run_fwd_bwd()
    torch.cuda.synchronize(device)
    dx = x_bwd.grad.detach().clone()
    fwd_bwd_us, fb_kernels = time_cupti_us(run_fwd_bwd, device)

    fwd_abs = float((y_fwd.double() - ref_fwd).abs().max().item())
    fwd_rel = float(
        ((y_fwd.double() - ref_fwd).abs() / ref_fwd.abs().clamp_min(1e-300))
        .max()
        .item()
    )
    bwd_abs = float((dx.double() - ref_bwd).abs().max().item())
    mass_err = (
        float((y_fwd.double().sum(dim=dim) - 1.0).abs().max().item())
        if op_name == "softmax"
        else None
    )
    min_prob = float(y_fwd.min().item()) if op_name == "softmax" else None
    decimal_rel = None
    if kind.startswith("wide_"):
        dec_ref = decimal_wide_softmax_row(x0[0].cpu())
        got_row = y_fwd[0].cpu().tolist()
        decimal_rel = float(
            max(
                abs(decimal.Decimal(float(g)) - r) / r
                for g, r in zip(got_row, dec_ref, strict=True)
            )
        )

    entry = {
        "name": name,
        "op": op_name,
        "shape": list(shape),
        "dim": dim,
        "dtype": dtype_name,
        "kind": kind,
        "fwd_us": fwd_us,
        "fwd_bwd_us": fwd_bwd_us,
        "fwd_kernels": fwd_kernels,
        "fwd_bwd_kernels": fb_kernels,
        "fwd_max_abs_vs_fp64": fwd_abs,
        "fwd_max_rel_vs_fp64": fwd_rel,
        "bwd_max_abs_vs_fp64": bwd_abs,
        "mass_err": mass_err,
        "min_prob": min_prob,
        "decimal_max_rel": decimal_rel,
        "finite": bool(
            torch.isfinite(y_fwd).all().item()
            and torch.isfinite(y_fb).all().item()
            and torch.isfinite(dx).all().item()
        ),
    }
    print(
        f"[{backend}:{dev_name}] {name:30s} fwd={fwd_us:7.1f}us ({len(fwd_kernels)}k)  "
        f"fwd+bwd={fwd_bwd_us:7.1f}us ({len(fb_kernels)}k)  "
        f"fwd_err={fwd_abs:.2e}  bwd_err={bwd_abs:.2e}"
        + (f"  mass={mass_err:.2e}" if mass_err is not None else "")
        + (f"  dec_rel={decimal_rel:.2e}" if decimal_rel is not None else ""),
        flush=True,
    )
    return entry


def run_backend(backend: str, device_substr: str) -> dict:
    if backend == "cubecl":
        from cubecl_torch import inductor as ci

        ci.install()
        compile_backend = ci.compile_backend
    elif backend == "triton":
        compile_backend = "inductor"
    else:
        raise ValueError(f"unknown backend {backend!r}")

    device = pick_device(device_substr)
    dev_name = torch.cuda.get_device_name(device)
    warmup_clocks(device)

    results = [
        _run_one_workload(backend, compile_backend, device, dev_name, *workload)
        for workload in WORKLOADS
    ]
    return {
        "backend": backend,
        "device": dev_name,
        "torch_version": torch.__version__,
        "workloads": results,
    }


def merge_and_summarize(cubecl_path: Path, triton_path: Path, out_path: Path) -> None:
    c = json.loads(cubecl_path.read_text())
    t = json.loads(triton_path.read_text())
    t_by = {w["name"]: w for w in t["workloads"]}
    rows = []
    for cw in c["workloads"]:
        tw = t_by[cw["name"]]
        fwd_ratio = cw["fwd_us"] / tw["fwd_us"] if tw["fwd_us"] > 0 else math.nan
        fb_ratio = (
            cw["fwd_bwd_us"] / tw["fwd_bwd_us"] if tw["fwd_bwd_us"] > 0 else math.nan
        )
        rows.append(
            {
                "name": cw["name"],
                "dtype": cw["dtype"],
                "shape": cw["shape"],
                "dim": cw["dim"],
                "cubecl_fwd_us": cw["fwd_us"],
                "triton_fwd_us": tw["fwd_us"],
                "fwd_ratio_c_over_t": round(fwd_ratio, 3),
                "cubecl_fwd_bwd_us": cw["fwd_bwd_us"],
                "triton_fwd_bwd_us": tw["fwd_bwd_us"],
                "fwd_bwd_ratio_c_over_t": round(fb_ratio, 3),
                "cubecl_fwd_kernels": len(cw["fwd_kernels"]),
                "triton_fwd_kernels": len(tw["fwd_kernels"]),
                "cubecl_fwd_err": cw["fwd_max_abs_vs_fp64"],
                "triton_fwd_err": tw["fwd_max_abs_vs_fp64"],
                "cubecl_bwd_err": cw["bwd_max_abs_vs_fp64"],
                "triton_bwd_err": tw["bwd_max_abs_vs_fp64"],
                "cubecl_mass_err": cw["mass_err"],
                "triton_mass_err": tw["mass_err"],
                "cubecl_dec_rel": cw["decimal_max_rel"],
                "triton_dec_rel": tw["decimal_max_rel"],
            }
        )
    merged = {
        "device": c["device"],
        "cubecl_torch_version": c["torch_version"],
        "triton_torch_version": t["torch_version"],
        "comparison": rows,
        "raw": {"cubecl": c, "triton": t},
    }
    out_path.write_text(json.dumps(merged, indent=2) + "\n")
    print(
        f"\n=== {c['device']} CUPTI Summary (CubeCL / Triton; <1.0 = CubeCL faster) ==="
    )
    for r in rows:
        print(
            f"{r['name']:30s}  fwd: {r['cubecl_fwd_us']:7.1f} vs {r['triton_fwd_us']:7.1f} us ({r['fwd_ratio_c_over_t']:.2f}x)  "
            f"fwd+bwd: {r['cubecl_fwd_bwd_us']:7.1f} vs {r['triton_fwd_bwd_us']:7.1f} us ({r['fwd_bwd_ratio_c_over_t']:.2f}x)"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cubecl", "triton"))
    parser.add_argument("--device", default="3080")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--merge", nargs=2, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge_and_summarize(args.merge[0], args.merge[1], args.out)
        return
    data = run_backend(args.backend, args.device)
    args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
