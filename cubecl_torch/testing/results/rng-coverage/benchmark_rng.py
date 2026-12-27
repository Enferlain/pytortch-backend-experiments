#!/usr/bin/env python3
"""Executable Triton differential parity & dual-GPU CUPTI RNG benchmark harness (4x9.5).

Runs matched 4M-element RNG workloads (rand_like, randn_like, randint_like,
normal, dropout) across float32, bfloat16, float64, and int64 on both the CubeCL
backend (.venv/bin/python, GIL=off, no Triton) and stock Inductor+Triton
(/home/imi/Projects/sd-scripts/.venv-wsl/bin/python), pinning devices by GPU
name with per-case clock warm-up and CUPTI kernel-duration measurement.

Usage:
    .venv/bin/python cubecl_torch/testing/results/rng-coverage/benchmark_rng.py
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
import os
import sys

backend_kind = sys.argv[1]
target_gpu_substr = sys.argv[2]

if backend_kind == "cubecl":
    from cubecl_torch import inductor as ci
    ci.install()

import torch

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
N = 4 * 1024 * 1024

spin_a = torch.randn(2048, 2048, device=device)

def warm_clocks():
    a = spin_a
    for _ in range(12):
        a = a @ a / 2048.0
    torch.cuda.synchronize()

cases = [
    ("rand_f32_4M", "rand", torch.float32, N),
    ("rand_bf16_4M", "rand", torch.bfloat16, N),
    ("rand_f64_4M", "rand", torch.float64, N),
    ("randn_f32_4M", "randn", torch.float32, N),
    ("randn_bf16_4M", "randn", torch.bfloat16, N),
    ("randn_f64_4M", "randn", torch.float64, N),
    ("randint64_i64_4M", "randint64", torch.int64, N),
    ("randint64_i32_4M", "randint64", torch.int32, N),
    ("normal_f32_4M", "normal", torch.float32, N),
    ("dropout_f32_4M", "dropout", torch.float32, N),
]

def make_fn(kind):
    if kind == "rand":
        return lambda x: torch.rand_like(x)
    if kind == "randn":
        return lambda x: torch.randn_like(x)
    if kind == "randint64":
        return lambda x: torch.randint_like(x, -1000, 1000)
    if kind == "normal":
        return lambda x: torch.normal(mean=x * 2.0, std=0.5)
    if kind == "dropout":
        return lambda x: torch.nn.functional.dropout(x, 0.25, True)
    raise ValueError(kind)

results = {
    "backend": backend_kind,
    "gpu": gpu_name,
    "device": device,
    "cases": {},
}

for label, kind, dtype, n in cases:
    torch._dynamo.reset()
    fn = make_fn(kind)
    inp = torch.ones(n, device=device, dtype=dtype)
    if backend_kind == "cubecl":
        compiled = torch.compile(
            fn,
            backend=functools.partial(ci.compile_backend, tuning="first_use", rng_policy="generated"),
            fullgraph=True,
            dynamic=False,
        )
    else:
        compiled = torch.compile(fn, fullgraph=True, dynamic=False)

    # Compile + warm-up.
    torch.manual_seed(12345)
    out = compiled(inp)
    for _ in range(5):
        _ = compiled(inp)
    torch.cuda.synchronize()

    # Accuracy / distribution sanity on 4M sample.
    out_f = out.float()
    stats = {
        "finite": bool(torch.isfinite(out_f).all()),
        "mean": round(float(out_f.mean().item()), 6),
        "std": round(float(out_f.std().item()), 6),
        "min": round(float(out_f.min().item()), 6),
        "max": round(float(out_f.max().item()), 6),
    }

    # Multi-round CUPTI actual GPU kernel duration (5 rounds x 20 launches,
    # per-round clock warm-up, median across rounds to control noise).
    round_us = []
    last_matched = []
    kernel_prefix = "cubecl" if backend_kind == "cubecl" else "triton_"
    for _ in range(5):
        warm_clocks()
        for _ in range(5):
            _ = compiled(inp)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(20):
                _ = compiled(inp)
            torch.cuda.synchronize()
        matched = []
        for evt in prof.key_averages():
            if kernel_prefix in evt.key:
                matched.append({
                    "kernel": evt.key,
                    "calls": evt.count,
                    "avg_us": round(evt.self_device_time_total / evt.count, 3),
                })
        round_us.append(round(sum(m["avg_us"] for m in matched), 3))
        last_matched = matched
    sorted_us = sorted(round_us)
    median_us = sorted_us[len(sorted_us) // 2]
    results["cases"][label] = {
        "kernel_us": median_us,
        "min_round_us": sorted_us[0],
        "max_round_us": sorted_us[-1],
        "round_us": round_us,
        "kernels": last_matched,
        "stats": stats,
    }
    del inp, out, out_f
    torch.cuda.empty_cache()

# Sample runtime state AFTER running all workloads so Triton/GIL state reflects actual execution.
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
            f"Worker ({backend}, {gpu}) failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("JSON_RESULT:"):
            return json.loads(line.removeprefix("JSON_RESULT:"))
    raise RuntimeError(f"No JSON_RESULT from ({backend}, {gpu}):\n{proc.stdout}")


def main() -> None:
    git_rev = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True
    ).strip()
    git_dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(ROOT), text=True
        ).strip()
    )
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": git_rev,
        "git_dirty": git_dirty,
        "gpus": {},
    }
    for gpu in ("RTX 3080", "RTX 3090"):
        cubecl_res = run_worker(CUBECL_PY, "cubecl", gpu)
        triton_res = run_worker(TRITON_PY, "triton", gpu)
        comparison = {}
        for label, c_data in cubecl_res["cases"].items():
            t_data = triton_res["cases"][label]
            ratio = (
                round(c_data["kernel_us"] / t_data["kernel_us"], 3)
                if t_data["kernel_us"] > 0
                else None
            )
            comparison[label] = {
                "cubecl_us": c_data["kernel_us"],
                "triton_us": t_data["kernel_us"],
                "ratio_cubecl_over_triton": ratio,
                "cubecl_stats": c_data["stats"],
                "triton_stats": t_data["stats"],
            }
        payload["gpus"][gpu] = {
            "cubecl": cubecl_res,
            "triton": triton_res,
            "comparison": comparison,
        }

    json_path = OUT_DIR / "rng_benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {json_path}")
    for gpu, data in payload["gpus"].items():
        print(f"\n=== {gpu} ===")
        for label, row in data["comparison"].items():
            print(
                f"  {label:20s}: CubeCL={row['cubecl_us']:7.2f} us  "
                f"Triton={row['triton_us']:7.2f} us  ratio={row['ratio_cubecl_over_triton']:.3f}x"
            )


if __name__ == "__main__":
    main()
