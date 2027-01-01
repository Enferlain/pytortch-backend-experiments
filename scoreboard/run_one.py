"""Run one scoreboard workload on one execution path and write a JSON result.

Paths:
  eager   PyTorch eager in the isolated 3.14t environment (GIL must stay off)
  triton  Inductor + Triton with the workload's exact compile settings (GIL is re-enabled)
  cubecl  Inductor + the CubeCL backend (cubecl_torch.inductor), GIL must stay off

CubeCL rejections:
  --on-reject fail      stop at the first rejected region and report it (default)
  --on-reject record    record every rejected region, run it eagerly and continue.
                        Each region is scanned past its first unsupported feature, so
                        it lists every distinct reason found (forward and backward).
                        Inventory only: rejected regions are reported as unsupported,
                        never as CubeCL coverage, and timings are labelled accordingly.
  --on-reject fallback  run with ``fallback="graceful"`` and record structured 5-way
                        provenance (inductor_extern, cpu_execution, node_fallback,
                        inner_graph_fallback, region_fallback) and fallback timings
                        separately from CubeCL coverage.
"""

from __future__ import annotations

import argparse
import atexit
import functools
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--path", choices=("eager", "triton", "cubecl"), required=True)
parser.add_argument("--workload", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--warmup", type=int, default=3)
parser.add_argument("--steps", type=int, default=10)
parser.add_argument(
    "--on-reject", choices=("fail", "record", "fallback"), default="fail"
)
parser.add_argument(
    "--pointwise-tuning",
    choices=("deterministic", "empirical"),
    default="deterministic",
    help="CubeCL pointwise plan policy: deterministic (default) or empirical CUPTI tuning",
)
parser.add_argument("--batch", type=int)
parser.add_argument("--resolution", type=int)
parser.add_argument("--blocks", type=int)
args = parser.parse_args()

# Fresh compiler caches so first-use cost is measured, not a cache hit.
# They are removed at exit: nothing reads them after the run.
os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(
    prefix=f"scoreboard-{args.path}-"
)
if args.path == "cubecl":
    os.environ["CUBECL_TORCH_CACHE_DIR"] = tempfile.mkdtemp(
        prefix="scoreboard-cubecl_torch-"
    )
for _cache in ("TORCHINDUCTOR_CACHE_DIR", "CUBECL_TORCH_CACHE_DIR"):
    if _cache in os.environ:
        atexit.register(shutil.rmtree, os.environ[_cache], ignore_errors=True)
result = {
    "path": args.path,
    "workload": args.workload,
    "on_reject": args.on_reject if args.path == "cubecl" else None,
    "status": "running",
    "environment": {
        "python": sys.version,
        "platform": platform.platform(),
        "timestamp": datetime.now().astimezone().isoformat(),
        "command": list(sys.argv),
        "gil": {},
    },
    "config_deviations": [],
}


def gil(phase):
    result["environment"]["gil"][phase] = sys._is_gil_enabled()


def write():
    Path(args.out).write_text(json.dumps(result, indent=1, default=str))


gil("start")
if args.path == "cubecl":
    from cubecl_torch.runtime import guard

    guard.install()  # Triton must be absent and unimportable.
import torch

FALLBACK_RECORDER = None
if args.path == "cubecl":
    import cubecl_torch.inductor

    # Must precede any torch._inductor import (including cubecl_torch.inductor submodules).
    cubecl_torch.inductor.install()
    from cubecl_torch.inductor import tuning as cubecl_tuning
    from cubecl_torch.inductor.fallback import FallbackRecorder
    from cubecl_torch.runtime import fast_dispatch as cubecl_fast_dispatch

    cubecl_tuning.POINTWISE_DETERMINISTIC = args.pointwise_tuning == "deterministic"
    if args.on_reject == "fallback":
        FALLBACK_RECORDER = FallbackRecorder(nvtx=True)
        cubecl_compile = functools.partial(
            cubecl_torch.inductor.compile_backend,
            fallback="graceful",
            provenance=FALLBACK_RECORDER,
        )
    else:
        # Record mode scans past the first unsupported feature of each region.
        cubecl_compile = functools.partial(
            cubecl_torch.inductor.compile_backend,
            rejections="all" if args.on_reject == "record" else "first",
        )
gil("after_backend_import")

from scoreboard.workloads import WORKLOADS, source_revision, source_tree_state

workload = WORKLOADS[args.workload]
device = torch.device(args.device)
options = {
    k: v
    for k in ("batch", "resolution", "blocks")
    if (v := getattr(args, k)) is not None
}
triton_version = None
if args.path == "triton":
    import triton

    triton_version = getattr(triton, "__version__", None)
sources_lock = None
if args.path == "cubecl":
    lock_path = ROOT / "sources/LOCK.toml"
    if lock_path.is_file():
        sources_lock = {
            k: v.get("revision")
            for k, v in tomllib.loads(lock_path.read_text()).items()
            if isinstance(v, dict)
        }
result["environment"].update(
    torch=torch.__version__,
    cuda=torch.version.cuda,
    triton=triton_version,
    device=torch.cuda.get_device_name(device),
    device_index=device.index,
    cubecl_backend="cubecl_torch.inductor (native release build)"
    if args.path == "cubecl"
    else None,
    pointwise_deterministic=(
        bool(cubecl_tuning.POINTWISE_DETERMINISTIC) if args.path == "cubecl" else None
    ),
    fast_dispatch_available=(
        bool(cubecl_fast_dispatch.AVAILABLE) if args.path == "cubecl" else None
    ),
    sources_lock=sources_lock,
    revisions={
        "experiments": source_revision(ROOT),
        workload.name + "_source": source_revision(workload.source),
    },
    worktree={
        "experiments": source_tree_state(ROOT),
    },
)
result["compile_requested"] = dict(workload.compile)

torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.accumulated_recompile_limit = 4096
if args.path != "eager":
    import torch._functorch.config

    # Lower backward inside the backend call so CubeCL rejections are attributable
    # per region; applied to both compiled paths so first-use costs stay comparable.
    torch._functorch.config.force_non_lazy_backward_lowering = True


def clocks():
    try:
        q = "clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw"
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu=name,{q}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
        return out.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None


# ---- CubeCL region accounting -------------------------------------------------
REGIONS = []


def region_ops(gm):
    return dict(
        Counter(
            str(n.target)
            for n in gm.graph.nodes
            if n.op in ("call_function", "call_method")
        )
    )


def cubecl_backend(gm, inputs, **kwargs):
    kinds = Counter(
        f"{type(x).__name__}:{getattr(x, 'device', '')}:{getattr(x, 'dtype', '')}"
        for x in inputs
    )
    region = {
        "index": len(REGIONS),
        "inputs": dict(kinds),
        "ops": region_ops(gm),
        "status": "compiling",
    }
    REGIONS.append(region)
    try:
        if args.on_reject == "fallback":
            compiled = cubecl_compile(
                gm, inputs, region_index=region["index"], **kwargs
            )
        else:
            compiled = cubecl_compile(gm, inputs, **kwargs)
    except torch._dynamo.exc.RestartAnalysis:
        # Dynamo control flow (e.g. specializing a float the tensorify pass
        # cannot keep symbolic), not a rejection: Dynamo retraces the region.
        region["status"] = "restarted"
        raise
    except Exception as e:  # Every rejection stays visible in the result.
        region.update(status="rejected", reason=f"{type(e).__name__}: {e}"[:2000])
        # Every distinct reason (record mode) with how often it was found.
        region["reasons"] = getattr(e, "reasons", None) or {
            region["reason"].split("\n")[0][:300]: 1
        }
        if args.on_reject in ("fail", "fallback"):
            raise
        return gm.forward
    if args.on_reject == "fallback" and FALLBACK_RECORDER is not None:
        region_events = [
            ev
            for ev in FALLBACK_RECORDER.accepted_events()
            if ev.region_index == region["index"]
        ]
        fb_events = [
            ev
            for ev in region_events
            if ev.category
            in ("region_fallback", "inner_graph_fallback", "node_fallback")
        ]
        if any(ev.category == "region_fallback" for ev in fb_events):
            region["status"] = "region_fallback"
        elif any(ev.category == "inner_graph_fallback" for ev in fb_events):
            region["status"] = "inner_graph_fallback"
        elif any(ev.category == "node_fallback" for ev in fb_events):
            region["status"] = "node_fallback"
        elif not any(
            isinstance(x, torch.Tensor) and x.device.type == "cuda" for x in inputs
        ):
            region["status"] = "cpu_execution"
        else:
            region["status"] = "cubecl"
        if fb_events:
            region["reasons"] = dict(Counter(ev.reason for ev in fb_events))
        return compiled
    region["status"] = "cubecl"
    return compiled


if args.path == "cubecl":
    cubecl_backend.reset = cubecl_torch.inductor.reset_cudagraphs


def compile_kwargs():
    requested = dict(workload.compile)
    if args.path == "triton":
        return {"backend": "inductor", **requested}
    mode = requested.get("mode")
    if mode not in (None, "default", "reduce-overhead"):
        requested.pop("mode", None)
        result["config_deviations"].append(
            f"mode={mode!r} dropped: the CubeCL backend does not support it"
        )
    return {"backend": cubecl_backend, **requested}


# ---- Measurement helpers --------------------------------------------------------
# Attention is split from other vendor kernels so the SDPA implementation actually used
# (flash, memory-efficient, cuDNN, ...) is visible and comparable across paths.
ATTENTION = re.compile(r"flash|fmha|attention|sdpa|attn", re.IGNORECASE)
VENDOR = re.compile(
    r"gemm|cutlass|cublas|xmma|cudnn|conv|wgrad|dgrad|ampere_|sm\d\d_|winograd|implicit",
    re.IGNORECASE,
)


def kernel_class(name):
    if name.startswith("cubecl"):
        return "cubecl"
    if args.path == "cubecl":
        from cubecl_torch.runtime import bridge

        if bridge.compiled_kernel(torch.cuda.current_device(), name) is not None:
            return "cubecl"
    if name.startswith("triton_"):
        return "triton_" + name.split("_")[1]
    if ATTENTION.search(name):
        return "attention"
    if VENDOR.search(name):
        return "vendor_library"
    return "aten_other"  # eager glue outside compiled regions, extern ATen calls, fallbacks


def summarize(values):
    values = sorted(values)
    return {
        "median": statistics.median(values),
        "min": values[0],
        "max": values[-1],
        "p10": values[max(0, int(len(values) * 0.1))],
        "p90": values[min(len(values) - 1, int(len(values) * 0.9))],
        "n": len(values),
    }


def grad_norms(parameters):
    return torch.stack(
        [
            p.grad.float().norm()
            if p.grad is not None
            else torch.zeros((), device=device)
            for p in parameters
        ]
    ).cpu()


def relative(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def timed_steps(step, count):
    gpu, wall, submit = [], [], []
    for _ in range(count):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        start.record()
        step()
        end.record()
        t_submit = time.perf_counter()
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        submit.append((t_submit - t0) * 1000)
        wall.append((t1 - t0) * 1000)
        gpu.append(start.elapsed_time(end))
    return summarize(gpu), summarize(wall), summarize(submit)


def kernel_census(step):
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CUDA]
    correlate_fallback = args.path == "cubecl" and args.on_reject == "fallback"
    if correlate_fallback:
        activities.append(ProfilerActivity.CPU)
    torch.cuda.synchronize(device)
    with profile(activities=activities) as prof:
        step()
        torch.cuda.synchronize(device)
    events = prof.profiler.kineto_results.events()
    fallback_corrs = set()
    if correlate_fallback:
        ranges_by_tid = {}
        for e in events:
            if e.name().startswith("cubecl_fallback:"):
                ranges_by_tid.setdefault(e.start_thread_id(), []).append(
                    (e.start_ns(), e.end_ns())
                )
        if ranges_by_tid:
            for e in events:
                cid = e.correlation_id()
                if cid and e.device_type() == torch.autograd.DeviceType.CPU:
                    t_ranges = ranges_by_tid.get(e.start_thread_id())
                    if t_ranges and any(
                        rs <= e.start_ns() and e.end_ns() <= re for rs, re in t_ranges
                    ):
                        fallback_corrs.add(cid)
    kernels = [
        (
            e.name(),
            (e.end_ns() - e.start_ns()) / 1000,
            e.correlation_id() in fallback_corrs,
        )
        for e in events
        if e.device_type() == torch.autograd.DeviceType.CUDA
        and e.activity_type() == "kernel"
    ]
    # Direct evidence that CUDA graph replay happened (mode="reduce-overhead" alone does not prove it).
    graph_launches = sum("cudaGraphLaunch" in e.name() for e in events)
    by_class, by_name = {}, {}
    for name, us, is_fallback in kernels:
        cls = "fallback" if is_fallback else kernel_class(name)
        c = by_class.setdefault(cls, {"calls": 0, "us": 0.0})
        c["calls"] += 1
        c["us"] += us
        n = by_name.setdefault(name, {"class": cls, "calls": 0, "us": 0.0})
        n["calls"] += 1
        n["us"] += us
    top = sorted(by_name.items(), key=lambda kv: -kv[1]["us"])[:40]
    return {
        "total_us": sum(us for _, us, _ in kernels),
        "kernels": len(kernels),
        "by_class": by_class,
        "cuda_graph_launches": graph_launches,
        "attention_kernels": sorted(
            {k[:200] for k, v in by_name.items() if v["class"] == "attention"}
        ),
        "top_kernels": [{"name": k[:200], **v} for k, v in top],
    }


# ---- Run --------------------------------------------------------------------------
stage = "build"
try:
    torch.cuda.set_device(device)
    instance = workload.build(device, options)
    result["settings"] = instance.settings
    result["clocks_before"] = clocks()
    gil("after_build")

    reference = None
    if args.path != "eager":
        stage = "eager_reference"
        instance.step()  # warm eager (cuDNN/cuBLAS heuristics) before the reference
        outputs = instance.step()
        reference = {
            "outputs": {k: v.cpu() for k, v in outputs.items()},
            "grad_norms": grad_norms(instance.parameters)
            if instance.parameters
            else None,
        }
        del outputs

        stage = "compile"
        kwargs = compile_kwargs()
        result["compile_applied"] = {
            k: (v if isinstance(v, (str, bool, type(None))) else repr(v))
            for k, v in kwargs.items()
        }
        for module in instance.regions:
            module.compile(**kwargs)
        for name, fn in list(instance.functions.items()):
            instance.functions[name] = torch.compile(fn, **kwargs)

    stage = "first_step"
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    outputs = instance.step()
    torch.cuda.synchronize(device)
    result["first_step_s"] = time.perf_counter() - t0
    gil("after_first_step")

    if reference is not None:
        stage = "correctness"
        errors = {
            k: relative(outputs[k].cpu(), v) for k, v in reference["outputs"].items()
        }
        correctness = {
            "output_rel_l2_max": max(errors.values()),
            "output_rel_l2": errors,
            "nonfinite_outputs": sum(
                int((~torch.isfinite(outputs[k])).sum()) for k in reference["outputs"]
            ),
        }
        if reference["grad_norms"] is not None:
            g = grad_norms(instance.parameters)
            rel = (
                (g - reference["grad_norms"]).abs()
                / reference["grad_norms"].clamp_min(1e-30)
            ).tolist()
            correctness.update(
                grad_norm_rel_max=max(rel),
                grad_norm_rel_median=statistics.median(rel),
                nonfinite_grads=int((~torch.isfinite(g)).sum()),
            )
        result["correctness"] = correctness
    del outputs

    stage = "warmup"
    for _ in range(args.warmup):
        instance.step()
    stage = "steady_state"
    pre_steady_alloc = torch.cuda.max_memory_allocated(device)
    pre_steady_reserved = torch.cuda.max_memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    fb_before = (
        FALLBACK_RECORDER.summary()["execution"]
        if FALLBACK_RECORDER is not None
        else None
    )
    (
        result["steady_gpu_ms"],
        result["steady_wall_ms"],
        result["steady_submit_ms"],
    ) = timed_steps(instance.step, args.steps)
    steady_alloc = torch.cuda.max_memory_allocated(device)
    steady_reserved = torch.cuda.max_memory_reserved(device)
    result["steady_peak_memory_gib"] = steady_alloc / 2**30
    result["steady_peak_reserved_gib"] = steady_reserved / 2**30
    result["clocks_steady"] = clocks()
    if FALLBACK_RECORDER is not None and fb_before is not None:
        fb_after = FALLBACK_RECORDER.summary()["execution"]
        result["fallback_steady_per_step"] = {
            cat: {
                "calls": (
                    fb_after[cat]["calls"] - fb_before.get(cat, {}).get("calls", 0)
                )
                / args.steps,
                "host_ms": (
                    fb_after[cat]["host_ms"]
                    - fb_before.get(cat, {}).get("host_ms", 0.0)
                )
                / args.steps,
            }
            for cat in fb_after
        }
    stage = "kernel_census"
    result["gpu_kernels"] = kernel_census(instance.step)
    gpu_med = result["steady_gpu_ms"]["median"]
    kernel_ms = result["gpu_kernels"]["total_us"] / 1000.0
    idle_gap_ms = max(0.0, gpu_med - kernel_ms)
    result["dispatch_overhead"] = {
        "submit_ms_median": result["steady_submit_ms"]["median"],
        "gpu_elapsed_ms_median": gpu_med,
        "kernel_sum_ms": kernel_ms,
        "gpu_idle_gap_ms": idle_gap_ms,
        "gpu_idle_gap_pct": (idle_gap_ms / gpu_med * 100.0) if gpu_med > 0 else 0.0,
        "wall_minus_gpu_ms": result["steady_wall_ms"]["median"] - gpu_med,
    }
    post_alloc = torch.cuda.max_memory_allocated(device)
    post_reserved = torch.cuda.max_memory_reserved(device)
    result["peak_memory_gib"] = max(pre_steady_alloc, steady_alloc, post_alloc) / 2**30
    result["peak_reserved_gib"] = (
        max(pre_steady_reserved, steady_reserved, post_reserved) / 2**30
    )
    result["status"] = "ok"
except Exception as e:  # noqa: BLE001 - any failure is recorded in the result
    result["status"] = "failed"
    result["failure"] = {
        "stage": stage,
        "error": f"{type(e).__name__}: {e}"[:4000],
        "traceback": traceback.format_exc()[-6000:],
    }
finally:
    gil("end")
    result["clocks_after"] = clocks()
    from torch._dynamo.utils import counters

    result["dynamo"] = {
        "unique_graphs": counters["stats"]["unique_graphs"],
        "graph_breaks": {k[:300]: v for k, v in counters["graph_break"].items()},
        "inductor_counters": {
            k: v for k, v in counters["inductor"].items() if "cudagraph" in k
        },
    }
    if args.path == "cubecl":
        if args.on_reject == "fallback" and FALLBACK_RECORDER is not None:
            # Refresh region statuses in case lazy backward fell back after compile_backend returned.
            all_events = FALLBACK_RECORDER.accepted_events()
            for r in REGIONS:
                if r["status"] in ("restarted", "rejected"):
                    continue
                revents = [ev for ev in all_events if ev.region_index == r["index"]]
                fbevents = [
                    ev
                    for ev in revents
                    if ev.category
                    in ("region_fallback", "inner_graph_fallback", "node_fallback")
                ]
                if any(ev.category == "region_fallback" for ev in fbevents):
                    r["status"] = "region_fallback"
                elif any(ev.category == "inner_graph_fallback" for ev in fbevents):
                    r["status"] = "inner_graph_fallback"
                elif any(ev.category == "node_fallback" for ev in fbevents):
                    r["status"] = "node_fallback"
                if fbevents:
                    r["reasons"] = dict(Counter(ev.reason for ev in fbevents))
        statuses = Counter(r["status"] for r in REGIONS)
        # Regions per reason: a region counts once for each reason it was found to have.
        reasons = Counter(
            reason
            for r in REGIONS
            if r["status"]
            in ("rejected", "region_fallback", "inner_graph_fallback", "node_fallback")
            for reason in r.get("reasons", {})
        )
        result["coverage"] = {
            "regions": len(REGIONS),
            "by_status": dict(statuses),
            "rejection_reasons": dict(reasons.most_common()),
            "regions_detail": REGIONS,
        }
        if FALLBACK_RECORDER is not None:
            result["fallback_provenance"] = FALLBACK_RECORDER.summary()
        if args.on_reject == "record" and statuses.get("rejected"):
            result["config_deviations"].append(
                "inventory run: rejected regions executed eagerly; timings are not a CubeCL result"
            )
        if args.on_reject == "fallback" and any(
            statuses.get(k)
            for k in ("region_fallback", "inner_graph_fallback", "node_fallback")
        ):
            result["config_deviations"].append(
                "graceful fallback run: fallback executions are reported separately from CubeCL coverage"
            )
    write()

sys.exit(0 if result["status"] == "ok" else 1)
