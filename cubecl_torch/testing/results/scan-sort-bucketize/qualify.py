"""Dual-GPU qualification harness for scan-sort-bucketize (4x9.13).

Compares CubeCL (`.venv/bin/python`, GIL-off, no Triton) against Inductor+Triton
(`/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`) on RTX 3080 and RTX 3090
across forward and representative backward bucketize, searchsorted, cumsum,
cumprod, logcumsumexp, cummax, cummin, fused masked_scatter (with peak VRAM),
sort, and topk.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = Path(__file__).resolve().parent
CUBECL_PY = ROOT / ".venv" / "bin" / "python"
TRITON_PY = Path("/home/imi/Projects/sd-scripts/.venv-wsl/bin/python")


def _select_device(gpu_substr: str) -> tuple[str, str]:
    import torch

    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        if gpu_substr.lower() in name.lower():
            return f"cuda:{i}", name
    raise RuntimeError(f"GPU matching {gpu_substr!r} not found")


def _run_worker(backend_kind: str, gpu_substr: str, out_json: Path) -> None:
    import torch

    if backend_kind == "cubecl":
        import cubecl_torch.inductor as ci
        from cubecl_torch.inductor.fallback import FallbackRecorder

        ci.install()
        rec = FallbackRecorder()
        backend = ci.configure_backend(fallback="graceful", provenance=rec)
        assert sys._is_gil_enabled() is False
        assert "triton" not in sys.modules
    else:
        rec = None
        backend = "inductor"

    from torch._inductor import config
    from torch.profiler import ProfilerActivity, profile

    dev, gpu_name = _select_device(gpu_substr)
    torch.cuda.set_device(dev)
    torch.manual_seed(42)

    # Warm GPU clocks before any timing.
    w = torch.randn(2048, 2048, device=dev)
    for _ in range(30):
        _ = w @ w
    torch.cuda.synchronize()
    del w

    # Prepare deterministic inputs.
    b_bounds = torch.linspace(-5.0, 5.0, 4096, device=dev, dtype=torch.float32)
    b_vals = torch.randn(262_144, device=dev, dtype=torch.float32) * 3.0
    unsorted_b = b_bounds[torch.randperm(4096, device=dev)]
    sorter_b = torch.argsort(unsorted_b)

    x_1024x512 = torch.randn(1024, 512, device=dev, dtype=torch.float32)
    x_cp = torch.rand(512, 256, device=dev, dtype=torch.float32) * 0.04 + 0.98
    x_1m_i32 = torch.randint(-3, 4, (1_048_576,), device=dev, dtype=torch.int32)
    x_1m_i64 = torch.randint(-3, 4, (1_048_576,), device=dev, dtype=torch.int64)
    ms_base = torch.randn(1_048_576, device=dev, dtype=torch.float32)
    ms_mask = torch.rand(1_048_576, device=dev) > 0.5
    ms_src = torch.randn(
        int(ms_mask.sum().item()) + 16, device=dev, dtype=torch.float32
    )
    x_4096x32 = torch.randn(4096, 32, device=dev, dtype=torch.float32)
    x_2048x128 = torch.randn(2048, 128, device=dev, dtype=torch.float32)
    x_1024x512_i64 = torch.randint(
        -1000, 1000, (1024, 512), device=dev, dtype=torch.int64
    )

    fwd_cases = [
        (
            "bucketize_262k_4096",
            lambda: torch.bucketize(b_vals, b_bounds, right=False),
            False,
            50,
            20,
        ),
        (
            "searchsorted_sorter_262k",
            lambda: torch.searchsorted(unsorted_b, b_vals, right=True, sorter=sorter_b),
            False,
            50,
            20,
        ),
        (
            "cumsum_2d_1024x512_f32",
            lambda: x_1024x512.cumsum(dim=-1),
            False,
            50,
            20,
        ),
        (
            "cumsum_1d_1M_i32_split",
            lambda: x_1m_i32.cumsum(dim=0, dtype=torch.int32),
            False,
            50,
            20,
        ),
        (
            "cumsum_1d_1M_i64_split",
            lambda: x_1m_i64.cumsum(dim=0, dtype=torch.int64),
            False,
            50,
            20,
        ),
        (
            "cumprod_2d_512x256_f32",
            lambda: x_cp.cumprod(dim=-1),
            False,
            50,
            20,
        ),
        (
            "logcumsumexp_2d_1024x512_f32",
            lambda: torch.logcumsumexp(x_1024x512, dim=-1),
            False,
            50,
            20,
        ),
        (
            "cummax_2d_1024x512_f32",
            lambda: torch.cummax(x_1024x512, dim=-1),
            False,
            50,
            20,
        ),
        (
            "cummin_2d_1024x512_f32",
            lambda: torch.cummin(x_1024x512, dim=-1),
            False,
            50,
            20,
        ),
        (
            "masked_scatter_1M_f32",
            lambda: ms_base.masked_scatter(ms_mask, ms_src),
            False,
            50,
            20,
        ),
        (
            "sort_4096x32_f32_stable",
            lambda: torch.sort(x_4096x32, dim=-1, stable=True),
            False,
            50,
            20,
        ),
        (
            "sort_2048x128_f32_stable",
            lambda: torch.sort(x_2048x128, dim=-1, stable=True),
            False,
            30,
            10,
        ),
        (
            "sort_1024x512_f32_unstable",
            lambda: torch.sort(x_1024x512, dim=-1, stable=False),
            False,
            20,
            10,
        ),
        (
            "sort_1024x512_f32_stable",
            lambda: torch.sort(x_1024x512, dim=-1, stable=True),
            False,
            20,
            10,
        ),
        (
            "sort_1024x512_i64_stable",
            lambda: torch.sort(x_1024x512_i64, dim=-1, stable=True),
            False,
            20,
            10,
        ),
        (
            "topk_1024x512_k16_decomp",
            lambda: torch.topk(x_1024x512, 16, dim=-1),
            True,
            20,
            10,
        ),
    ]

    # Pre-allocated FP32 matmul buffer for per-case GPU clock warmup (prevents post-compile P8 idle drop).
    _clock_buf = torch.randn((2048, 2048), device=dev, dtype=torch.float32)

    def _warm_gpu_clocks():
        # Run ~50ms of sustained FP32 GPU work so Ampere boosts cleanly from P8 to P0.
        t_end = time.perf_counter() + 0.05
        while time.perf_counter() < t_end:
            for _ in range(8):
                _ = _clock_buf @ _clock_buf
            torch.cuda.synchronize()

    results = {}
    for name, fn, decomp, n_evt, n_prof in fwd_cases:
        with config.patch({"triton.decompose_sort_ops": decomp}):
            torch._dynamo.reset()
            fb_before = len(rec.accepted_events()) if rec is not None else 0
            cfn = torch.compile(fn, backend=backend)
            for _ in range(5):
                _ = cfn()
            torch.cuda.synchronize()

            # Measure peak VRAM delta on steady-state call.
            torch.cuda.reset_peak_memory_stats(dev)
            mem_before = torch.cuda.memory_allocated(dev)
            out_steady = cfn()
            torch.cuda.synchronize()
            peak_delta_mib = (torch.cuda.max_memory_allocated(dev) - mem_before) / (
                1024 * 1024
            )

            # Verify steady-state output against eager reference (all tuple components,
            # exact integer equality without FP32 precision loss, stable index ordering,
            # and unstable value/index gather + permutation correspondence).
            ref = fn()
            if isinstance(out_steady, tuple):
                g_val, g_idx = out_steady[0], out_steady[1]
                r_val, r_idx = ref[0], ref[1]
                if g_val.is_floating_point():
                    max_abs = float(
                        (g_val.double() - r_val.double()).abs().max().item()
                    )
                else:
                    max_abs = float(
                        (g_val.to(torch.int64) - r_val.to(torch.int64))
                        .abs()
                        .max()
                        .item()
                    )
                    assert torch.equal(g_val, r_val), (
                        f"{name} exact integer value mismatch"
                    )
                if name == "sort_1024x512_f32_unstable":
                    # Unstable sort: values must match exactly, indices must be a valid
                    # permutation whose gather reproduces the sorted values.
                    assert torch.equal(g_val, r_val), f"{name} sorted value mismatch"
                    assert torch.equal(torch.gather(x_1024x512, -1, g_idx), g_val), (
                        f"{name} unstable gather correspondence failed"
                    )
                    arange_ref = torch.arange(
                        x_1024x512.shape[-1], device=dev, dtype=g_idx.dtype
                    ).expand_as(g_idx)
                    assert torch.equal(g_idx.sort(dim=-1).values, arange_ref), (
                        f"{name} unstable indices not a valid permutation"
                    )
                    exact = True
                elif name == "topk_1024x512_k16_decomp":
                    # topk: values must match; gathered values from returned indices must match.
                    assert torch.equal(g_val, r_val), f"{name} topk value mismatch"
                    assert torch.equal(torch.gather(x_1024x512, -1, g_idx), g_val), (
                        f"{name} topk index correspondence failed"
                    )
                    exact = bool(
                        torch.equal(g_val, r_val) and torch.equal(g_idx, r_idx)
                    )
                else:
                    # Stable sort, cummax, cummin: both values and indices must match exactly.
                    assert torch.equal(g_idx, r_idx), f"{name} exact index mismatch"
                    exact = bool(
                        torch.equal(g_val, r_val) and torch.equal(g_idx, r_idx)
                    )
            else:
                if out_steady.is_floating_point():
                    max_abs = float(
                        (out_steady.double() - ref.double()).abs().max().item()
                    )
                else:
                    max_abs = float(
                        (out_steady.to(torch.int64) - ref.to(torch.int64))
                        .abs()
                        .max()
                        .item()
                    )
                    assert torch.equal(out_steady, ref), (
                        f"{name} exact integer mismatch"
                    )
                exact = bool(torch.equal(out_steady, ref))
            assert max_abs <= 1e-3, f"{name} accuracy failure: max_abs={max_abs}"
            del out_steady, ref

            _warm_gpu_clocks()
            for _ in range(10):
                _ = cfn()
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(n_evt):
                _ = cfn()
            end.record()
            torch.cuda.synchronize()
            evt_us = start.elapsed_time(end) * 1e3 / n_evt

            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(n_prof):
                    _ = cfn()
                torch.cuda.synchronize()
            gpu_us = (
                sum(
                    e.device_time_total
                    for e in prof.key_averages()
                    if e.device_time_total > 0
                )
                / n_prof
            )
            fb_count = len(rec.accepted_events()) - fb_before if rec is not None else 0
            results[name] = {
                "gpu_us": round(gpu_us, 3),
                "evt_us": round(evt_us, 3),
                "peak_delta_mib": round(peak_delta_mib, 3),
                "max_abs_err": max_abs,
                "exact_match": exact,
                "fallbacks": fb_count,
            }
            print(
                f"[{backend_kind} {gpu_substr}] {name:30s} gpu={gpu_us:7.2f}us "
                f"evt={evt_us:7.2f}us vram={peak_delta_mib:5.2f}MiB err={max_abs:.2e} fb={fb_count}",
                flush=True,
            )

    # Representative backward cases (verify gradient accuracy & steady-state GPU time).
    bwd_cases = [
        (
            "cumsum_bwd_256x256",
            (256, 256),
            lambda t: (t.cumsum(dim=-1) * 0.5).sum(),
            False,
        ),
        (
            "logcumsumexp_bwd_256x256",
            (256, 256),
            lambda t: torch.logcumsumexp(t, dim=-1).sum(),
            False,
        ),
        (
            "sort_bwd_256x128",
            (256, 128),
            lambda t: torch.sort(t, dim=-1, stable=True).values.sum(),
            False,
        ),
        (
            "topk_bwd_256x128",
            (256, 128),
            lambda t: torch.topk(t, 16, dim=-1).values.sum(),
            True,
        ),
    ]
    for name, shape, fn, decomp in bwd_cases:
        with config.patch({"triton.decompose_sort_ops": decomp}):
            torch._dynamo.reset()
            fb_before = len(rec.accepted_events()) if rec is not None else 0
            base_x = torch.randn(shape, device=dev, dtype=torch.float32)
            x_ref = base_x.clone().requires_grad_(True)
            fn(x_ref).backward()
            ref_grad = x_ref.grad.detach().clone()

            cfn = torch.compile(fn, backend=backend)

            def _step(_base_x=base_x, _cfn=cfn):
                x = _base_x.clone().requires_grad_(True)
                loss = _cfn(x)
                loss.backward()
                return x.grad

            for _ in range(3):
                _ = _step()
            torch.cuda.synchronize()
            got_grad = _step()
            torch.cuda.synchronize()
            grad_err = float((got_grad - ref_grad).abs().max().item())
            assert grad_err <= 1e-3, f"{name} grad accuracy failure: {grad_err}"

            _warm_gpu_clocks()
            for _ in range(10):
                _ = _step()
            torch.cuda.synchronize()

            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(20):
                    _ = _step()
                torch.cuda.synchronize()
            gpu_us = (
                sum(
                    e.device_time_total
                    for e in prof.key_averages()
                    if e.device_time_total > 0
                )
                / 20.0
            )
            fb_count = len(rec.accepted_events()) - fb_before if rec is not None else 0
            results[name] = {
                "gpu_us": round(gpu_us, 3),
                "grad_max_abs_err": grad_err,
                "fallbacks": fb_count,
            }
            print(
                f"[{backend_kind} {gpu_substr}] {name:30s} gpu={gpu_us:7.2f}us "
                f"grad_err={grad_err:.2e} fb={fb_count}",
                flush=True,
            )

    payload = {
        "backend": backend_kind,
        "gpu": gpu_name,
        "device": dev,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cases": results,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("cubecl", "triton"), default=None)
    parser.add_argument("--gpu", default="3080")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.worker is not None:
        assert args.out is not None
        _run_worker(args.worker, args.gpu, args.out)
        return

    # Orchestrator mode: run sequentially (one GPU job at a time) on RTX 3080 then RTX 3090.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    for gpu in ("3080", "3090"):
        for kind, py in (("cubecl", CUBECL_PY), ("triton", TRITON_PY)):
            out_path = OUT_DIR / f"rtx{gpu}_{kind}.json"
            cmd = [
                str(py),
                str(Path(__file__).resolve()),
                "--worker",
                kind,
                "--gpu",
                gpu,
                "--out",
                str(out_path),
            ]
            subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
