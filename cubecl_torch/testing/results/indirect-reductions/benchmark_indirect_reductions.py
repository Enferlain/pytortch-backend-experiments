#!/usr/bin/env python3
"""Executable Triton differential parity & dual-GPU CUPTI benchmark harness for
indirect reductions (bead pytortch-backend-experiments-4z8.25).

Runs matched indirect-reduction workloads (gather-then-reduce across short,
medium, long f32/bf16, split D=65539, x.gather.sum, F.cross_entropy fwd+bwd,
rms_norm_mod fwd+bwd, token_mse fwd+bwd) on both CubeCL (.venv/bin/python,
GIL=off, no Triton) and Inductor+Triton (/home/imi/Projects/sd-scripts/.venv-wsl/bin/python),
pinning devices by GPU name with per-round clock warm-up, CUPTI kernel-duration
measurement, and differential numerical parity vs eager and vs Triton.

Usage:
    .venv/bin/python cubecl_torch/testing/results/indirect-reductions/benchmark_indirect_reductions.py
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = Path(__file__).resolve().parent
CUBECL_PY = ROOT / ".venv" / "bin" / "python"
TRITON_PY = Path("/home/imi/Projects/sd-scripts/.venv-wsl/bin/python")

WORKER_SCRIPT = r"""
import functools
import json
import sys

backend_kind = sys.argv[1]
target_gpu_substr = sys.argv[2]

if backend_kind == "cubecl":
    from cubecl_torch import inductor as ci
    ci.install()

import torch
import torch.nn.functional as F

device = None
gpu_name = None
for idx in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(idx)
    if target_gpu_substr in name:
        device = f"cuda:{idx}"
        gpu_name = name
        break
if device is None:
    raise RuntimeError(f"GPU matching {target_gpu_substr!r} not found")

torch.cuda.set_device(device)
spin_a = torch.randn(2048, 2048, device=device)

def warm_clocks():
    a = spin_a
    for _ in range(12):
        a = a @ a / 2048.0
    torch.cuda.synchronize()

def compile_fn(fn):
    if backend_kind == "cubecl":
        return torch.compile(
            fn,
            backend=functools.partial(ci.compile_backend, fallback="strict", tuning="first_use"),
            fullgraph=True,
            dynamic=False,
        )
    return torch.compile(fn, fullgraph=True, dynamic=False)

def make_workloads():
    torch.manual_seed(42)
    workloads = []

    # 1. Short row gather-then-reduce (independent_planes)
    t1 = torch.randn(512, 128, device=device, dtype=torch.float32)
    i1 = torch.randint(0, 512, (2048,), device=device, dtype=torch.int64)
    workloads.append(("table_sum_f32_2048x128", lambda t, i: t[i].sum(-1), (t1, i1), False))

    # 2. Medium row gather-then-reduce (plane_shared 256)
    t2 = torch.randn(512, 512, device=device, dtype=torch.float32)
    i2 = torch.randint(0, 512, (2048,), device=device, dtype=torch.int64)
    workloads.append(("table_sum_f32_2048x512", lambda t, i: t[i].sum(-1), (t2, i2), False))

    # 3. Long row f32 gather-then-reduce (shared_tree_compensated 512)
    t3 = torch.randn(256, 4096, device=device, dtype=torch.float32)
    i3 = torch.randint(0, 256, (1024,), device=device, dtype=torch.int64)
    workloads.append(("table_sum_f32_1024x4096", lambda t, i: t[i].sum(-1), (t3, i3), False))

    # 4. Long row bf16 gather-then-reduce
    t4 = torch.randn(256, 4096, device=device, dtype=torch.bfloat16)
    i4 = torch.randint(0, 256, (1024,), device=device, dtype=torch.int64)
    workloads.append(("table_sum_bf16_1024x4096", lambda t, i: t[i].sum(-1), (t4, i4), False))

    # 5. x.gather(-1, gidx).sum(-1)
    x5 = torch.randn(1024, 512, device=device, dtype=torch.float32)
    g5 = torch.randint(0, 512, (1024, 512), device=device, dtype=torch.int64)
    workloads.append(("gather_sum_f32_1024x512", lambda x, g: x.gather(-1, g).sum(-1), (x5, g5), False))

    # 6. F.cross_entropy(ignore_index=-100) fwd+bwd
    l6 = torch.randn(512, 4096, device=device, dtype=torch.float32, requires_grad=True)
    tgt6 = torch.randint(0, 4096, (512,), device=device, dtype=torch.int64)
    tgt6[::11] = -100
    workloads.append((
        "cross_entropy_fwd_bwd_512x4096",
        lambda l, t: F.cross_entropy(l, t, ignore_index=-100),
        (l6, tgt6),
        True,
    ))

    # 7. rms_norm_mod fwd+bwd (bf16)
    def rms_norm_mod(x, sc, sh, sidx):
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)
        return x * rms * (1.0 + sc[sidx]) + sh[sidx]

    x7 = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)
    sc7 = torch.randn(32, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)
    sh7 = torch.randn(32, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)
    sidx7 = torch.randint(0, 32, (1024,), device=device, dtype=torch.int64)
    workloads.append(("rms_norm_mod_bf16_1024x1024", rms_norm_mod, (x7, sc7, sh7, sidx7), True))

    # 8. token_mse fwd+bwd (f32)
    def token_mse(p, t, w, sidx):
        return ((p - t).pow(2) * w[sidx].unsqueeze(-1)).mean()

    p8 = torch.randn(1024, 1024, device=device, dtype=torch.float32, requires_grad=True)
    t8 = torch.randn(1024, 1024, device=device, dtype=torch.float32)
    w8 = torch.rand(32, device=device, dtype=torch.float32, requires_grad=True)
    workloads.append(("token_mse_f32_1024x1024", token_mse, (p8, t8, w8, sidx7), True))

    # 9. Split gather-then-reduce (D=65539, masked Stage-0)
    t9 = torch.randn(64, 65539, device=device, dtype=torch.float32)
    i9 = torch.randint(0, 64, (16,), device=device, dtype=torch.int64)
    workloads.append(("split_table_sum_f32_16x65539", lambda t, i: t[i].sum(-1), (t9, i9), False))

    return workloads

results = {
    "backend": backend_kind,
    "gpu": gpu_name,
    "device": device,
    "cases": {},
}

for label, fn, args, backward in make_workloads():
    torch._dynamo.reset()
    compiled = compile_fn(fn)

    def run_once(callable_fn):
        for a in args:
            if isinstance(a, torch.Tensor) and a.requires_grad:
                a.grad = None
        out = callable_fn(*args)
        if backward:
            loss = out if out.ndim == 0 else out.sum()
            loss.backward()
        return out

    # Compile + warm-up + accuracy vs eager
    out_c = run_once(compiled).detach().clone()
    grads_c = [a.grad.detach().clone() for a in args if isinstance(a, torch.Tensor) and a.requires_grad]

    out_e = run_once(fn).detach().clone()
    grads_e = [a.grad.detach().clone() for a in args if isinstance(a, torch.Tensor) and a.requires_grad]

    max_out_abs = float((out_c.float() - out_e.float()).abs().max().item())
    max_grad_abs = [
        float((gc.float() - ge.float()).abs().max().item())
        for gc, ge in zip(grads_c, grads_e)
    ]

    for _ in range(5):
        run_once(compiled)
    torch.cuda.synchronize()

    # 5 rounds x 20 iterations CUPTI actual GPU kernel duration across ALL CUDA kernels
    # (CubeCL, CubeK, Triton, ATen) so multi-kernel graphs and repeated launches are exact.
    NUM_ITERS = 20
    round_us = []
    last_matched = []
    for _ in range(5):
        warm_clocks()
        for _ in range(5):
            run_once(compiled)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(NUM_ITERS):
                run_once(compiled)
            torch.cuda.synchronize()
        matched = []
        for evt in prof.key_averages():
            if (
                evt.device_type == torch.autograd.DeviceType.CUDA
                and evt.self_device_time_total > 0
            ):
                matched.append({
                    "kernel": evt.key,
                    "calls": evt.count,
                    "per_iter_us": round(evt.self_device_time_total / NUM_ITERS, 3),
                })
        round_us.append(round(sum(m["per_iter_us"] for m in matched), 3))
        last_matched = matched

    sorted_us = sorted(round_us)
    median_us = sorted_us[len(sorted_us) // 2]
    results["cases"][label] = {
        "kernel_us": median_us,
        "min_round_us": sorted_us[0],
        "max_round_us": sorted_us[-1],
        "round_us": round_us,
        "kernels": last_matched,
        "max_abs_vs_eager": max_out_abs,
        "max_grad_abs_vs_eager": max_grad_abs,
    }
    del out_c, out_e, grads_c, grads_e
    torch.cuda.empty_cache()

results["gil_enabled"] = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
results["triton_loaded"] = "triton" in sys.modules

print("JSON_RESULT:" + json.dumps(results))
"""


def run_worker(py: Path, backend: str, gpu: str) -> dict:
    proc = subprocess.run(
        [str(py), "-c", WORKER_SCRIPT, backend, gpu],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed ({backend} on {gpu}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("JSON_RESULT:"):
            return json.loads(line.removeprefix("JSON_RESULT:"))
    raise RuntimeError(f"No JSON_RESULT from {backend} on {gpu}:\n{proc.stdout}")


def git_rev() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True
    ).strip()


def main() -> None:
    report: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": git_rev(),
        "gpus": {},
    }
    for gpu_tag in ("3080", "3090"):
        print(f"=== Benchmarking RTX {gpu_tag} ===", flush=True)
        cubecl = run_worker(CUBECL_PY, "cubecl", gpu_tag)
        triton = run_worker(TRITON_PY, "triton", gpu_tag)
        comparison = {}
        for label, c_data in cubecl["cases"].items():
            t_data = triton["cases"][label]
            ratio = (
                round(c_data["kernel_us"] / t_data["kernel_us"], 3)
                if t_data["kernel_us"] > 0
                else None
            )
            comparison[label] = {
                "cubecl_us": c_data["kernel_us"],
                "triton_us": t_data["kernel_us"],
                "ratio_cubecl_over_triton": ratio,
                "cubecl_max_abs_vs_eager": c_data["max_abs_vs_eager"],
                "triton_max_abs_vs_eager": t_data["max_abs_vs_eager"],
                "cubecl_max_grad_abs_vs_eager": c_data["max_grad_abs_vs_eager"],
                "triton_max_grad_abs_vs_eager": t_data["max_grad_abs_vs_eager"],
                "cubecl_kernels": c_data["kernels"],
                "triton_kernels": t_data["kernels"],
            }
            print(
                f"  {label:32s}  cubecl={c_data['kernel_us']:7.2f} us  "
                f"triton={t_data['kernel_us']:7.2f} us  ratio={ratio:.3f}x  "
                f"out_err={c_data['max_abs_vs_eager']:.2e} (triton={t_data['max_abs_vs_eager']:.2e})",
                flush=True,
            )
        report["gpus"][f"rtx{gpu_tag}"] = {
            "cubecl": cubecl,
            "triton": triton,
            "comparison": comparison,
        }

    json_path = OUT_DIR / "indirect_reductions_results.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
