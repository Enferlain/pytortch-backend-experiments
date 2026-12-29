"""Dual-GPU 4-axis qualification for CUDA graph capture (mode='reduce-overhead').

Compares CubeCL (`.venv/bin/python`, GIL off, no Triton) against Inductor+Triton
(`/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`) across both `mode="default"`
and `mode="reduce-overhead"` on:
  - scoreboard `optimizer` workload (`newton_schulz_6`, `bias_rms`)
  - small-batch pointwise chain (host-overhead-dominated)
  - small-batch LayerNorm + reduction
  - static-address in-place AdamW step
  - online streaming softmax (`(32, 4096)` float32)

Measures four axes separately per workload and mode:
  1. Host dispatch overhead (`host_enqueue_us` back-to-back CPU enqueue time & `wall_minus_gpu_us`)
  2. Steady-state GPU latency (`steady_gpu_us`, CUDA-event median after clock warmup)
  3. Capture cost (`call1_compile_warmup_ms`, `call2_capture_or_warm_ms`)
  4. Incremental peak memory (`peak_alloc_mib`, `peak_reserved_mib`, and delta vs `mode="default"`;
     measures total incremental peak allocation above pre-case baseline rather than isolated
     graph-private pool memory alone)

Note: `error_rel_l2` is computed from call 1 (post-compile warmup output `out1`); captured-replay
correctness is covered by `test_cuda_graph_capture.py` / `test_contracts_runtime.py`. Future
qualification captures should also compare steady-state replay outputs against step-matched
references and separate graph-private pool memory from total incremental peak allocation.

Plus a non-capturing `LoadedKernel` warm-dispatch regression check on CubeCL.

Usage:
  .venv/bin/python cubecl_torch/testing/results/cuda-graph-capture/qualify.py --gpu 3080 --out cubecl_torch/testing/results/cuda-graph-capture/rtx3080.json
  .venv/bin/python cubecl_torch/testing/results/cuda-graph-capture/qualify.py --gpu 3090 --out cubecl_torch/testing/results/cuda-graph-capture/rtx3090.json
"""

from __future__ import annotations

import argparse
import atexit
import gc
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CUBECL_PYTHON = ROOT / ".venv/bin/python"
TRITON_PYTHON = Path("/home/imi/Projects/sd-scripts/.venv-wsl/bin/python")


def pick_device(torch, gpu_filter: str):
    matches = [
        (i, torch.cuda.get_device_name(i))
        for i in range(torch.cuda.device_count())
        if gpu_filter.lower() in torch.cuda.get_device_name(i).lower()
    ]
    if not matches:
        names = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
        raise RuntimeError(f"No CUDA device matching {gpu_filter!r}; available={names}")
    return torch.device("cuda", matches[0][0])


def warm_clocks(torch, device, duration_s: float = 0.25) -> None:
    a = torch.randn(1024, 1024, device=device, dtype=torch.float16)
    b = torch.randn(1024, 1024, device=device, dtype=torch.float16)
    end = time.perf_counter() + duration_s
    while time.perf_counter() < end:
        _ = a @ b
    torch.cuda.synchronize(device)


def query_clocks() -> list[str]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
        return out.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def count_graph_launches_and_kernel_us(torch, device, fn) -> tuple[int, float]:
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        fn()
        torch.cuda.synchronize(device)
    events = prof.profiler.kineto_results.events()
    launches = sum("cudaGraphLaunch" in e.name() for e in events)
    kernel_us = sum(
        (e.end_ns() - e.start_ns()) / 1000.0
        for e in events
        if e.device_type() == torch.autograd.DeviceType.CUDA
        and e.activity_type() == "kernel"
    )
    return launches, kernel_us


def rel_l2(torch, got, ref) -> float:
    a, b = got.float().cpu(), ref.float().cpu()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def measure_case(
    torch,
    device,
    *,
    name: str,
    build_case,
    compile_fn,
    mode: str,
    fullgraph: bool = True,
    warmup_iters: int = 10,
    timed_iters: int = 60,
    enqueue_iters: int = 60,
) -> dict:
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_alloc = torch.cuda.memory_allocated(device)
    base_reserved = torch.cuda.memory_reserved(device)

    case = build_case(device)
    # Eager reference on identical inputs before compilation.
    ref_out = case["eager_ref"]()
    torch.cuda.synchronize(device)

    compiled_step = case["compile"](compile_fn, mode=mode, fullgraph=fullgraph)

    # Call 1: compile + (for reduce-overhead) eager warmup node.
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    torch.compiler.cudagraph_mark_step_begin()
    out1 = compiled_step()
    torch.cuda.synchronize(device)
    call1_ms = (time.perf_counter() - t0) * 1000.0

    err = case["error"](out1, ref_out)
    del out1

    # Call 2: (for reduce-overhead) CUDA graph capture recording; (for default) warm run.
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    torch.compiler.cudagraph_mark_step_begin()
    _ = compiled_step()
    torch.cuda.synchronize(device)
    call2_ms = (time.perf_counter() - t0) * 1000.0

    # Extra warmup so clocks and caches are completely steady (after compile/capture).
    warm_clocks(torch, device, 0.05)
    for _ in range(warmup_iters):
        torch.compiler.cudagraph_mark_step_begin()
        _ = compiled_step()
    torch.cuda.synchronize(device)

    # Axis 1: pure host dispatch overhead (CPU wall time per async enqueue, no sync inside loop).
    t0 = time.perf_counter()
    for _ in range(enqueue_iters):
        torch.compiler.cudagraph_mark_step_begin()
        _ = compiled_step()
    host_enqueue_us = ((time.perf_counter() - t0) * 1e6) / enqueue_iters
    torch.cuda.synchronize(device)

    # Axis 2: steady-state GPU latency & synchronized wall latency (CUDA events).
    gpu_us = []
    wall_us = []
    for _ in range(timed_iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
        wt0 = time.perf_counter()
        s.record()
        torch.compiler.cudagraph_mark_step_begin()
        _ = compiled_step()
        e.record()
        torch.cuda.synchronize(device)
        wall_us.append((time.perf_counter() - wt0) * 1e6)
        gpu_us.append(s.elapsed_time(e) * 1000.0)

    # Axis 4: peak memory while graphs are resident.
    peak_alloc_mib = (torch.cuda.max_memory_allocated(device) - base_alloc) / (
        1024 * 1024
    )
    peak_reserved_mib = (torch.cuda.max_memory_reserved(device) - base_reserved) / (
        1024 * 1024
    )

    def _census_step(fn=compiled_step):
        torch.compiler.cudagraph_mark_step_begin()
        return fn()

    graph_launches, gpu_kernel_us = count_graph_launches_and_kernel_us(
        torch, device, _census_step
    )
    med_gpu = statistics.median(gpu_us)
    med_wall = statistics.median(wall_us)

    # Cleanup before next case.
    del compiled_step, case, ref_out
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    return {
        "name": name,
        "mode": mode,
        "cuda_graph_launches": graph_launches,
        "gpu_kernel_us": gpu_kernel_us,
        "error_rel_l2": err,
        "host_enqueue_us": host_enqueue_us,
        "steady_gpu_us": med_gpu,
        "steady_wall_us": med_wall,
        "wall_minus_gpu_us": med_wall - med_gpu,
        "steady_gpu_p10_us": sorted(gpu_us)[max(0, int(len(gpu_us) * 0.1))],
        "steady_gpu_p90_us": sorted(gpu_us)[
            min(len(gpu_us) - 1, int(len(gpu_us) * 0.9))
        ],
        "call1_compile_warmup_ms": call1_ms,
        "call2_capture_or_warm_ms": call2_ms,
        "peak_alloc_mib": peak_alloc_mib,
        "peak_reserved_mib": peak_reserved_mib,
    }


def build_small_pointwise_chain(torch):
    import torch.nn.functional as F

    def _build(device):
        x = torch.randn(16, 256, device=device, dtype=torch.float32)
        ws = [torch.randn(256, device=device, dtype=torch.float32) for _ in range(8)]
        bs = [torch.randn(256, device=device, dtype=torch.float32) for _ in range(8)]

        def chain_fn(t, *params):
            y = t
            for i in range(8):
                w = params[2 * i]
                b = params[2 * i + 1]
                h = F.layer_norm(y, (256,), w, b)
                y = y + torch.sin(h) * 0.25 + torch.cos(h) * 0.125
            return y

        flat_params = tuple(v for pair in zip(ws, bs, strict=True) for v in pair)

        return {
            "eager_ref": lambda: chain_fn(x, *flat_params).clone(),
            "compile": lambda compile_fn, *, mode, fullgraph: (
                lambda cf=compile_fn(chain_fn, mode=mode, fullgraph=fullgraph): cf(
                    x, *flat_params
                )
            ),
            "error": lambda got, ref: rel_l2(torch, got, ref),
        }

    return _build


def build_small_reduction_layernorm(torch):
    import torch.nn.functional as F

    def _build(device):
        x = torch.randn(32, 512, device=device, dtype=torch.float32)
        w = torch.randn(512, device=device, dtype=torch.float32)
        b = torch.randn(512, device=device, dtype=torch.float32)

        def fn(t, weight, bias):
            h = F.layer_norm(t, (512,), weight, bias)
            return (h * h).sum(dim=-1)

        return {
            "eager_ref": lambda: fn(x, w, b).clone(),
            "compile": lambda compile_fn, *, mode, fullgraph: (
                lambda cf=compile_fn(fn, mode=mode, fullgraph=fullgraph): cf(x, w, b)
            ),
            "error": lambda got, ref: rel_l2(torch, got, ref),
        }

    return _build


def build_adamw_static(torch):
    def _build(device):
        p0 = torch.randn(65536, device=device, dtype=torch.float32)
        g0 = torch.randn(65536, device=device, dtype=torch.float32)
        m0 = torch.zeros_like(p0)
        v0 = torch.zeros_like(p0)

        p = p0.clone()
        g = g0.clone()
        m = m0.clone()
        v = v0.clone()
        for t in (p, g, m, v):
            torch._dynamo.mark_static_address(t)

        def adamw(param, grad, exp_avg, exp_avg_sq):
            exp_avg.mul_(0.9).add_(grad, alpha=0.1)
            exp_avg_sq.mul_(0.999).addcmul_(grad, grad, value=0.001)
            param.mul_(1.0 - 1e-5).addcdiv_(
                exp_avg, exp_avg_sq.sqrt().add_(1e-8), value=-1e-3
            )
            return param

        def eager_ref():
            pr, gr, mr, vr = p0.clone(), g0.clone(), m0.clone(), v0.clone()
            adamw(pr, gr, mr, vr)
            return pr.clone()

        def do_compile(compile_fn, *, mode, fullgraph):
            cf = compile_fn(adamw, mode=mode, fullgraph=fullgraph)

            def run():
                return cf(p, g, m, v)

            return run

        return {
            "eager_ref": eager_ref,
            "compile": do_compile,
            "error": lambda got, ref: rel_l2(torch, got, ref),
        }

    return _build


def build_softmax_streaming(torch):
    import torch.nn.functional as F

    def _build(device):
        x = torch.randn(32, 4096, device=device, dtype=torch.float32)

        def fn(t):
            return F.softmax(t, dim=-1)

        return {
            "eager_ref": lambda: fn(x).clone(),
            "compile": lambda compile_fn, *, mode, fullgraph: (
                lambda cf=compile_fn(fn, mode=mode, fullgraph=fullgraph): cf(x)
            ),
            "error": lambda got, ref: rel_l2(torch, got, ref),
        }

    return _build


def build_optimizer_workload(torch):
    sys.path.insert(0, str(ROOT))
    from scoreboard.workloads import WORKLOADS

    wl = WORKLOADS["optimizer"]

    def _build(device):
        inst = wl.build(device, {})

        def eager_ref():
            inst.step()
            out = inst.step()
            return {k: v.cpu() for k, v in out.items()}

        def do_compile(compile_fn, *, mode, fullgraph):
            for k, fn in list(inst.functions.items()):
                inst.functions[k] = compile_fn(fn, mode=mode, fullgraph=fullgraph)
            return inst.step

        def error_fn(got, ref):
            return max(rel_l2(torch, got[k], ref[k]) for k in ref)

        return {
            "eager_ref": eager_ref,
            "compile": do_compile,
            "error": error_fn,
        }

    return _build


def measure_non_capturing_warm_dispatch(torch, device) -> dict:
    """Confirm zero non-capturing warm-dispatch regression on CubeCL LoadedKernel."""
    from cubecl_torch.inductor import compile_backend, tuning

    torch._dynamo.reset()
    tuning.CACHE.clear()
    x = torch.randn(4096, device=device, dtype=torch.float32)
    fn = torch.compile(lambda t: torch.sin(t) + 1.0, backend=compile_backend)
    for _ in range(20):
        _ = fn(x)
    torch.cuda.synchronize(device)
    iters = 500
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn(x)
    compiled_enqueue_us = ((time.perf_counter() - t0) * 1e6) / iters
    torch.cuda.synchronize(device)

    # Also measure direct LoadedKernel warm launch latency (outside Dynamo/Inductor wrapper).
    tk = next(iter(tuning.CACHE.values()))
    loaded = tk.last.kernel
    out = torch.empty_like(x)
    call_scalars = (4096,) if tk._num_scalars == 1 else ()
    for _ in range(20):
        loaded(call_scalars, x, out)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        loaded(call_scalars, x, out)
    loaded_kernel_us = ((time.perf_counter() - t0) * 1e6) / iters
    torch.cuda.synchronize(device)
    return {
        "compiled_pointwise_4096_enqueue_us": compiled_enqueue_us,
        "direct_loaded_kernel_4096_enqueue_us": loaded_kernel_us,
        "iters": iters,
    }


def run_worker(backend: str, gpu_filter: str) -> dict:
    # Fresh temporary compiler caches cleaned at exit.
    ind_cache = tempfile.mkdtemp(prefix=f"qualify-cg-{backend}-")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = ind_cache
    atexit.register(shutil.rmtree, ind_cache, ignore_errors=True)
    if backend == "cubecl":
        ccl_cache = tempfile.mkdtemp(prefix="qualify-cg-cubecl-")
        os.environ["CUBECL_TORCH_CACHE_DIR"] = ccl_cache
        atexit.register(shutil.rmtree, ccl_cache, ignore_errors=True)
        sys.path.insert(0, str(ROOT))
        from cubecl_torch.runtime import guard

        guard.install()

    import torch

    if backend == "cubecl":
        import cubecl_torch.inductor as ci

        ci.install()
        compile_fn = lambda fn, *, mode, fullgraph: torch.compile(  # noqa: E731
            fn, backend=ci.compile_backend, mode=mode, fullgraph=fullgraph
        )
    else:
        compile_fn = lambda fn, *, mode, fullgraph: torch.compile(  # noqa: E731
            fn, backend="inductor", mode=mode, fullgraph=fullgraph
        )

    device = pick_device(torch, gpu_filter)
    torch.cuda.set_device(device)
    warm_clocks(torch, device)

    clocks_before = query_clocks()
    cases = [
        ("small_pointwise_chain", build_small_pointwise_chain(torch), 10, 60, 100),
        (
            "small_reduction_layernorm",
            build_small_reduction_layernorm(torch),
            10,
            60,
            100,
        ),
        ("adamw_static_step", build_adamw_static(torch), 10, 60, 100),
        ("softmax_streaming", build_softmax_streaming(torch), 10, 60, 100),
        ("optimizer_workload", build_optimizer_workload(torch), 3, 10, 10),
    ]

    results = {}
    for name, builder, w_it, t_it, e_it in cases:
        default_res = measure_case(
            torch,
            device,
            name=name,
            build_case=builder,
            compile_fn=compile_fn,
            mode="default",
            warmup_iters=w_it,
            timed_iters=t_it,
            enqueue_iters=e_it,
        )
        ro_res = measure_case(
            torch,
            device,
            name=name,
            build_case=builder,
            compile_fn=compile_fn,
            mode="reduce-overhead",
            warmup_iters=w_it,
            timed_iters=t_it,
            enqueue_iters=e_it,
        )
        ro_res["delta_alloc_vs_default_mib"] = (
            ro_res["peak_alloc_mib"] - default_res["peak_alloc_mib"]
        )
        ro_res["delta_reserved_vs_default_mib"] = (
            ro_res["peak_reserved_mib"] - default_res["peak_reserved_mib"]
        )
        ro_res["host_enqueue_speedup_vs_default"] = default_res[
            "host_enqueue_us"
        ] / max(ro_res["host_enqueue_us"], 1e-6)
        results[name] = {"default": default_res, "reduce_overhead": ro_res}

    warm_dispatch = (
        measure_non_capturing_warm_dispatch(torch, device)
        if backend == "cubecl"
        else None
    )

    return {
        "backend": backend,
        "device_name": torch.cuda.get_device_name(device),
        "device_index": device.index,
        "python": sys.version,
        "torch": torch.__version__,
        "gil_enabled": sys._is_gil_enabled(),
        "triton_imported": "triton" in sys.modules,
        "clocks_before": clocks_before,
        "clocks_after": query_clocks(),
        "cases": results,
        "non_capturing_warm_dispatch": warm_dispatch,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpu", required=True, help="GPU name substring, e.g. 3080 or 3090"
    )
    parser.add_argument("--out", help="Output JSON path (merged when --backend=both)")
    parser.add_argument(
        "--backend", choices=("both", "cubecl", "triton"), default="both"
    )
    args = parser.parse_args()

    if args.backend != "both":
        payload = run_worker(args.backend, args.gpu)
        text = json.dumps(payload, indent=2)
        if args.out:
            Path(args.out).write_text(text)
        else:
            print(text)
        return

    merged = {"gpu_filter": args.gpu, "backends": {}}
    for backend, py in (("cubecl", CUBECL_PYTHON), ("triton", TRITON_PYTHON)):
        with tempfile.NamedTemporaryFile(
            prefix=f"qualify-{backend}-", suffix=".json", delete=False
        ) as tmp_f:
            tmp_out = tmp_f.name
        try:
            proc = subprocess.run(
                [
                    str(py),
                    str(Path(__file__).resolve()),
                    "--gpu",
                    args.gpu,
                    "--backend",
                    backend,
                    "--out",
                    tmp_out,
                ],
                cwd=ROOT,
                check=False,
            )
            if proc.returncode != 0:
                raise SystemExit(
                    f"{backend} worker failed with exit code {proc.returncode}"
                )
            merged["backends"][backend] = json.loads(Path(tmp_out).read_text())
        finally:
            if os.path.exists(tmp_out):
                os.unlink(tmp_out)

    # Compute side-by-side CubeCL vs Triton ratios under mode="reduce-overhead".
    ratios = {}
    c_cases = merged["backends"]["cubecl"]["cases"]
    t_cases = merged["backends"]["triton"]["cases"]
    for name in c_cases:
        c_ro = c_cases[name]["reduce_overhead"]
        t_ro = t_cases[name]["reduce_overhead"]
        ratios[name] = {
            "host_enqueue_ratio_cubecl_over_triton": c_ro["host_enqueue_us"]
            / max(t_ro["host_enqueue_us"], 1e-6),
            "gpu_kernel_ratio_cubecl_over_triton": c_ro["gpu_kernel_us"]
            / max(t_ro["gpu_kernel_us"], 1e-6),
            "steady_gpu_ratio_cubecl_over_triton": c_ro["steady_gpu_us"]
            / max(t_ro["steady_gpu_us"], 1e-6),
            "steady_wall_ratio_cubecl_over_triton": c_ro["steady_wall_us"]
            / max(t_ro["steady_wall_us"], 1e-6),
            "call2_capture_ratio_cubecl_over_triton": c_ro["call2_capture_or_warm_ms"]
            / max(t_ro["call2_capture_or_warm_ms"], 1e-6),
            "peak_alloc_diff_mib_cubecl_minus_triton": c_ro["peak_alloc_mib"]
            - t_ro["peak_alloc_mib"],
        }
    merged["comparison_reduce_overhead"] = ratios

    out_text = json.dumps(merged, indent=2)
    if args.out:
        Path(args.out).write_text(out_text)
    else:
        print(out_text)


if __name__ == "__main__":
    main()
