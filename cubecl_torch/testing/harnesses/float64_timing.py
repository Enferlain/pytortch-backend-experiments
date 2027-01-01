"""Device time of 2M-element float64 pointwise and reduction kernels under CubeCL
and Inductor+Triton (OpenSpec float64-storage, bead 4x9.11.3 Task 3.1).

Measures two categories at 2M elements (16 MiB per float64 tensor, exceeding
Ampere L2 cache):
1. ``pointwise`` (``N = 1 << 21`` = 2,097,152):
   ``f64_add``, ``f64_mul_add``, ``f64_exp``, ``f64_sin``, ``f64_where``,
   ``f64_to_f32``, ``f32_to_f64``, and ``f64_bitcast_i64``.
2. ``reduction`` (``(2048, 1024)`` = 2,097,152 elements):
   ``f64_sum``, ``f64_amax``, ``f64_var_mean``, ``f64_layer_norm``, and
   ``f64_softmax``.

Follows ``fp8_timing`` / ``extrema_timing``: one process measures one backend
over ``CALLS`` back-to-back calls after clock warm-up; backends alternate over
rounds. Records full provenance (including ``benchmark_script_sha256`` and
clean-tree git status), selected CubeCL/CubeK plans, native + bridge launch
counts, CUDA kernel names/counts, untimed accuracy verification, effective
algorithmic bandwidth, and honest ``slower`` plus high-variance consistent-
disadvantage classifications::

    .venv/bin/python -m cubecl_torch.testing.harnesses.float64_timing run \\
        --rounds 3 --gpu 3080 \\
        --out cubecl_torch/testing/results/coverage-families/float64-storage-3080.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

from cubecl_torch.testing.harnesses import extrema_timing
from cubecl_torch.testing.harnesses.extrema_timing import CALLS, DEVICES, PYTHON, REPO

N = 1 << 21  # 2,097,152 elements (16 MiB per float64 tensor)
RED_ROWS = 2048
RED_COLS = 1024

# Case metadata: (category, algorithmic_bytes_total, accuracy_mode)
# accuracy_mode: "exact_bits" | "f64_pointwise" | "f64_transcendental" | "f64_reduction"
CASE_META = {
    "f64_add": ("pointwise", 24 * N, "f64_pointwise"),
    "f64_mul_add": ("pointwise", 32 * N, "f64_pointwise"),
    "f64_exp": ("pointwise", 16 * N, "f64_transcendental"),
    "f64_sin": ("pointwise", 16 * N, "f64_transcendental"),
    "f64_where": ("pointwise", 25 * N, "exact_bits"),
    "f64_to_f32": ("pointwise", 12 * N, "exact_bits"),
    "f32_to_f64": ("pointwise", 12 * N, "exact_bits"),
    "f64_bitcast_i64": ("pointwise", 16 * N, "exact_bits"),
    "f64_sum": ("reduction", 8 * (RED_ROWS * RED_COLS + RED_ROWS), "f64_reduction"),
    "f64_amax": ("reduction", 8 * (RED_ROWS * RED_COLS + RED_ROWS), "exact_bits"),
    "f64_var_mean": (
        "reduction",
        8 * (RED_ROWS * RED_COLS + 2 * RED_ROWS),
        "f64_reduction",
    ),
    "f64_layer_norm": (
        "reduction",
        8 * (2 * RED_ROWS * RED_COLS + 2 * RED_COLS),
        "f64_reduction",
    ),
    "f64_softmax": ("reduction", 8 * (2 * RED_ROWS * RED_COLS), "f64_reduction"),
}


def graphs(torch):
    import torch.nn.functional as F

    def make_add():
        a = torch.randn(N, dtype=torch.float64, device="cuda")
        b = torch.randn(N, dtype=torch.float64, device="cuda")
        return lambda x, y: x + y, (a, b)

    def make_mul_add():
        a = torch.randn(N, dtype=torch.float64, device="cuda")
        b = torch.randn(N, dtype=torch.float64, device="cuda")
        c = torch.randn(N, dtype=torch.float64, device="cuda")
        return lambda x, y, z: x * y + z, (a, b, c)

    def make_exp():
        x = torch.linspace(-4.0, 4.0, N, dtype=torch.float64, device="cuda")
        return lambda a: torch.exp(a), (x,)

    def make_sin():
        x = torch.linspace(-10.0, 10.0, N, dtype=torch.float64, device="cuda")
        return lambda a: torch.sin(a), (x,)

    def make_where():
        a = torch.randn(N, dtype=torch.float64, device="cuda")
        b = torch.randn(N, dtype=torch.float64, device="cuda")
        m = (torch.arange(N, device="cuda", dtype=torch.int64) % 3 == 0).contiguous()
        return lambda mask, x, y: torch.where(mask, x, y), (m, a, b)

    def make_f64_to_f32():
        x = torch.randn(N, dtype=torch.float64, device="cuda")
        return lambda a: a.to(torch.float32), (x,)

    def make_f32_to_f64():
        x = torch.randn(N, dtype=torch.float32, device="cuda")
        return lambda a: a.to(torch.float64), (x,)

    def make_bitcast_i64():
        x = torch.randn(N, dtype=torch.float64, device="cuda")
        return lambda a: a.view(torch.int64).clone(), (x,)

    def make_sum():
        x = torch.randn(RED_ROWS, RED_COLS, dtype=torch.float64, device="cuda")
        return lambda a: a.sum(-1), (x,)

    def make_amax():
        x = torch.randn(RED_ROWS, RED_COLS, dtype=torch.float64, device="cuda")
        return lambda a: a.amax(-1), (x,)

    def make_var_mean():
        x = torch.randn(RED_ROWS, RED_COLS, dtype=torch.float64, device="cuda") + 100.0
        return lambda a: torch.var_mean(a, dim=-1, correction=0), (x,)

    def make_layer_norm():
        x = torch.randn(RED_ROWS, RED_COLS, dtype=torch.float64, device="cuda")
        w = torch.linspace(0.5, 1.5, RED_COLS, dtype=torch.float64, device="cuda")
        b = torch.linspace(-0.2, 0.2, RED_COLS, dtype=torch.float64, device="cuda")
        return lambda a, wt, bs: F.layer_norm(a, (RED_COLS,), wt, bs, eps=1e-12), (
            x,
            w,
            b,
        )

    def make_softmax():
        x = torch.randn(RED_ROWS, RED_COLS, dtype=torch.float64, device="cuda")
        return lambda a: torch.softmax(a, dim=-1), (x,)

    return {
        "f64_add": make_add,
        "f64_mul_add": make_mul_add,
        "f64_exp": make_exp,
        "f64_sin": make_sin,
        "f64_where": make_where,
        "f64_to_f32": make_f64_to_f32,
        "f32_to_f64": make_f32_to_f64,
        "f64_bitcast_i64": make_bitcast_i64,
        "f64_sum": make_sum,
        "f64_amax": make_amax,
        "f64_var_mean": make_var_mean,
        "f64_layer_norm": make_layer_norm,
        "f64_softmax": make_softmax,
    }


def _git_info():
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    )
    return {"head": head, "dirty": dirty}


def _driver_info(device_name):
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0] == device_name:
            return {"uuid": parts[1], "driver_version": parts[2]}
    return {"uuid": None, "driver_version": None}


def _check_accuracy(torch, got, want, mode: str) -> tuple[bool, float]:
    if isinstance(want, tuple):
        if not isinstance(got, tuple) or len(got) != len(want):
            return False, float("inf")
        oks, errs = [], []
        for g, w in zip(got, want, strict=True):
            ok, err = _check_accuracy(torch, g, w, mode)
            oks.append(ok)
            errs.append(err)
        return all(oks), max(errs)
    if got.dtype != want.dtype or got.shape != want.shape:
        return False, float("inf")
    if mode == "exact_bits":
        bits_dt = {
            torch.float64: torch.int64,
            torch.float32: torch.int32,
            torch.int64: torch.int64,
        }.get(got.dtype)
        if bits_dt is not None:
            ok = bool(
                torch.equal(
                    got.contiguous().view(bits_dt),
                    want.contiguous().view(bits_dt),
                )
            )
            return ok, 0.0 if ok else float("inf")
        ok = bool(torch.equal(got, want))
        return ok, 0.0 if ok else float("inf")
    max_abs = float((got - want).abs().max().item()) if got.numel() else 0.0
    tol = {
        "f64_pointwise": (1e-14, 1e-14),
        "f64_transcendental": (1e-13, 1e-13),
        "f64_reduction": (1e-10, 1e-10),
    }[mode]
    ok = bool(torch.allclose(got, want, rtol=tol[0], atol=tol[1]))
    return ok, max_abs


def _provenance(backend, gpu, torch, device):
    props = torch.cuda.get_device_properties(device)
    info = {
        "backend": backend,
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "gil_enabled": (
            sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
        ),
        "torch_version": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "cuda_version": torch.version.cuda,
        "device_name": DEVICES[gpu],
        "compute_capability": [props.major, props.minor],
        **_driver_info(DEVICES[gpu]),
        "git": _git_info(),
        "benchmark_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "calls": CALLS,
        "pointwise_elements": N,
        "reduction_shape": [RED_ROWS, RED_COLS],
    }
    try:
        from torch._inductor import config as inductor_config

        info["inductor_config"] = {
            "max_autotune": bool(inductor_config.max_autotune),
            "coordinate_descent_tuning": bool(
                inductor_config.coordinate_descent_tuning
            ),
        }
    except Exception:  # noqa: BLE001
        info["inductor_config"] = None
    if backend == "cubecl":
        from cubecl_torch.runtime import native

        info["native_source_state"] = native.source_state()
    else:
        try:
            import triton

            info["triton_version"] = getattr(triton, "__version__", None)
        except Exception:  # noqa: BLE001
            info["triton_version"] = None
    return info


def measure(backend, gpu):
    if backend == "cubecl":
        import cubecl_torch.inductor as ci

        ci.install()
        from cubecl_torch.inductor import tuning
        from cubecl_torch.runtime import bridge, trace
        from cubecl_torch.testing.fixtures import native_launches

        compile_backend = ci.compile_backend
    else:
        tuning = None
        bridge = None
        trace = None
        native_launches = None
        compile_backend = "inductor"
    import torch
    from torch.profiler import ProfilerActivity, profile

    device = next(
        i
        for i in range(torch.cuda.device_count())
        if torch.cuda.get_device_name(i) == DEVICES[gpu]
    )
    torch.cuda.set_device(device)
    prov = _provenance(backend, gpu, torch, device)
    spin = extrema_timing.spin_for(torch)
    spin(3.0)
    results = {}
    details = {}
    for name, make in graphs(torch).items():
        category, alg_bytes_total, acc_mode = CASE_META[name]
        torch._dynamo.reset()
        torch.manual_seed(0)
        fn, args = make()
        want = fn(*args)
        torch.cuda.synchronize()
        f = torch.compile(fn, backend=compile_backend)
        selected_plans = []
        if tuning is not None:
            cache_before = {
                k: getattr(getattr(ak, "last", None), "kernel", None)
                for k, ak in tuning.CACHE.items()
            }
            counts_before = {
                k: getattr(kern, "launch_count", 0)
                for k, kern in cache_before.items()
                if kern is not None
            }
            with trace.scoped():
                ev_start = len(trace.EVENTS)
                got = f(*args)
                torch.cuda.synchronize()
                new_events = list(trace.EVENTS)[ev_start:]
            for ev in new_events:
                if "winner" in ev and ev["winner"] is not None:
                    selected_plans.append(ev["winner"])
            for key, ak in list(tuning.CACHE.items()):
                last = getattr(ak, "last", None)
                kern = getattr(last, "kernel", None)
                plan = getattr(last, "plan", None)
                ran = key not in cache_before or (
                    kern is not None
                    and getattr(kern, "launch_count", 0) > counts_before.get(key, -1)
                )
                if (
                    ran
                    and last is not None
                    and not selected_plans
                    and plan is not None
                    and hasattr(plan, "to_dict")
                ):
                    selected_plans.append(plan.to_dict())
        else:
            got = f(*args)
            torch.cuda.synchronize()

        ok, max_abs_err = _check_accuracy(torch, got, want, acc_mode)
        if not ok:
            raise AssertionError(
                f"untimed accuracy check failed for {backend}/{name} "
                f"(mode={acc_mode}, max_abs_err={max_abs_err})"
            )
        for _ in range(19):
            f(*args)
        torch.cuda.synchronize()

        native_per_call = None
        bridge_per_call = None
        if native_launches is not None and bridge is not None:
            before_n = native_launches()
            before_b = bridge.launch_count()
            f(*args)
            torch.cuda.synchronize()
            native_per_call = int(native_launches() - before_n)
            bridge_per_call = int(bridge.launch_count() - before_b)
            if native_per_call + bridge_per_call < 1:
                raise AssertionError(
                    f"expected >=1 CubeCL/CubeK launch for {name}, "
                    f"got native={native_per_call} bridge={bridge_per_call}"
                )

        spin(0.5)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(CALLS):
                f(*args)
            torch.cuda.synchronize()
        cuda_events = [
            e
            for e in prof.events()
            if e.device_type.name == "CUDA" and e.device_time > 0
        ]
        total = sum(e.device_time for e in cuda_events)
        kernels_per_call = len(cuda_events) / CALLS
        if kernels_per_call < 1.0:
            raise AssertionError(
                f"expected >=1 CUDA kernel per call for {backend}/{name}, "
                f"got {kernels_per_call}"
            )
        us = total / CALLS
        eff_alg_gbps = alg_bytes_total / (us * 1e3)
        results[name] = us
        details[name] = {
            "category": category,
            "accuracy_mode": acc_mode,
            "algorithmic_bytes_total": alg_bytes_total,
            "effective_algorithmic_gbps": round(eff_alg_gbps, 2),
            "correctness_ok": ok,
            "max_abs_err_vs_eager": max_abs_err,
            "kernels_per_call": round(kernels_per_call, 3),
            "kernel_names": sorted({e.name for e in cuda_events}),
            **(
                {
                    "cubecl_native_launches_per_call": native_per_call,
                    "cubecl_bridge_launches_per_call": bridge_per_call,
                    "selected_plans": selected_plans,
                }
                if backend == "cubecl"
                else {}
            ),
        }
    prov["gil_enabled_after_compile"] = (
        sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    )
    return {
        "backend": backend,
        "device": DEVICES[gpu],
        "provenance": prov,
        "us": results,
        "details": details,
    }


def summarize_classified(captures):
    """Extend ``extrema_timing.summarize`` with explicit ratio and high-variance
    consistent-disadvantage classification (per FP8 external review F06)."""
    base = extrema_timing.summarize(captures)
    out = {}
    for case, row in base.items():
        c = [x["us"][case] for x in captures if x["backend"] == "cubecl"]
        t = [x["us"][case] for x in captures if x["backend"] == "triton"]
        c_med = statistics.median(c)
        t_med = statistics.median(t)
        ratio = round(c_med / t_med, 4) if t_med else None
        all_slower = min(c) > max(t)
        all_faster = max(c) < min(t)
        faster = t_med > c_med * (1 + extrema_timing.margin(c, t))
        if row["slower"]:
            classification = "slower"
        elif all_slower:
            classification = "inconclusive_consistent_disadvantage"
        elif faster:
            classification = "faster"
        elif all_faster:
            classification = "inconclusive_consistent_advantage"
        else:
            classification = "within_band"
        out[case] = {
            **row,
            "ratio_c_over_t": ratio,
            "all_cubecl_slower_than_all_triton": all_slower,
            "classification": classification,
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure")
    m.add_argument("backend", choices=sorted(PYTHON))
    m.add_argument("gpu", choices=sorted(DEVICES))
    r = sub.add_parser("run")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--out", required=True)
    r.add_argument("--gpu", choices=sorted(DEVICES), default="3080")
    args = parser.parse_args(argv)
    if args.command == "measure":
        print(json.dumps(measure(args.backend, args.gpu)))
        return 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    extrema_timing.run(
        args.rounds,
        args.out,
        args.gpu,
        module="cubecl_torch.testing.harnesses.float64_timing",
    )
    data = json.loads(Path(args.out).read_text())
    data["summary"] = summarize_classified(data["captures"])
    Path(args.out).write_text(json.dumps(data, indent=2))
    for case, row in data["summary"].items():
        print(case, row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
