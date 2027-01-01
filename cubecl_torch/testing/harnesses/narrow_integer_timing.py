"""Device time of representative 4M-element narrow-integer kernels under CubeCL
and Inductor+Triton (OpenSpec narrow-integer-storage, bead 4x9.11.1 Task 4.1).

Follows ``integer_timing`` / ``extrema_timing``: one process measures one
backend, summing generated CUDA kernel device time per call (PyTorch profiler)
over ``CALLS`` back-to-back calls after clock warm-up; backends alternate over
rounds. Records full interpreter/framework/GPU provenance, per-case untimed
correctness and realization checks, selected CubeCL physical plans, and kernel
counts per call::

    .venv/bin/python -m cubecl_torch.testing.harnesses.narrow_integer_timing run \\
        --rounds 3 --gpu 3080 \\
        --out cubecl_torch/testing/results/coverage-families/narrow-integer-storage-3080.json
"""

import argparse
import json
import subprocess
import sys

from cubecl_torch.testing.harnesses import extrema_timing
from cubecl_torch.testing.harnesses.extrema_timing import CALLS, DEVICES, PYTHON, REPO

N = 1 << 22  # 4M elements


def graphs(torch):
    def int32_add_mul():
        a = torch.randint(-10000, 10000, (N,), device="cuda", dtype=torch.int32)
        b = torch.randint(-10000, 10000, (N,), device="cuda", dtype=torch.int32)
        return lambda x, y: (x + y) * 3, (a, b), "exact"

    def int16_add_mul():
        a = torch.randint(-1000, 1000, (N,), device="cuda", dtype=torch.int16)
        b = torch.randint(-1000, 1000, (N,), device="cuda", dtype=torch.int16)
        return lambda x, y: (x + y) * 3, (a, b), "exact"

    def int8_add_mul():
        a = torch.randint(-50, 50, (N,), device="cuda", dtype=torch.int8)
        b = torch.randint(-50, 50, (N,), device="cuda", dtype=torch.int8)
        return lambda x, y: (x + y) * 3, (a, b), "exact"

    def uint8_add():
        a = torch.randint(0, 200, (N,), device="cuda", dtype=torch.uint8)
        b = torch.randint(0, 200, (N,), device="cuda", dtype=torch.uint8)
        return lambda x, y: x + y, (a, b), "exact"

    def uint8_dequant_f16():
        x = torch.randint(0, 256, (N,), device="cuda", dtype=torch.uint8)
        return (
            lambda t: (t.to(torch.float32) * 0.015625 - 2.0).to(torch.float16),
            (x,),
            "float_close",
        )

    def f32_to_int8_in_range():
        # Strictly within [-127, 127]: common documented truncation semantics
        # where eager CUDA, CubeCL, and Inductor+Triton must agree bit-for-bit.
        x = (torch.randn(N, device="cuda", dtype=torch.float32) * 30.0).clamp(
            -127.0, 127.0
        )
        return lambda t: t.to(torch.int8), (x,), "exact"

    def f32_to_int8_exceptional():
        # Includes out-of-range finite values (> 127 / < -128) plus NaN/+-inf/1e6
        # where CubeCL matches eager CUDA wrapping policy while Triton saturates.
        x = torch.randn(N, device="cuda", dtype=torch.float32) * 50.0
        x[:4] = torch.tensor(
            [float("nan"), float("inf"), float("-inf"), 1e6],
            device="cuda",
            dtype=torch.float32,
        )
        return lambda t: t.to(torch.int8), (x,), "compatibility_policy"

    def frexp_f32_direct():
        x = torch.randn(N, device="cuda", dtype=torch.float32)
        return torch.frexp, (x,), "exact"

    def int8_sum_rows():
        x = torch.randint(-50, 50, (1024, 4096), device="cuda", dtype=torch.int8)
        return lambda t: t.float().sum(-1), (x,), "float_close"

    return {
        "int32_add_mul": int32_add_mul,
        "int16_add_mul": int16_add_mul,
        "int8_add_mul": int8_add_mul,
        "uint8_add": uint8_add,
        "uint8_dequant_f16": uint8_dequant_f16,
        "f32_to_int8_in_range": f32_to_int8_in_range,
        "f32_to_int8_exceptional": f32_to_int8_exceptional,
        "frexp_f32_direct": frexp_f32_direct,
        "int8_sum_rows": int8_sum_rows,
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


def _check_output(torch, got, want, mode, backend, args=()):
    got_t = got if isinstance(got, tuple) else (got,)
    want_t = want if isinstance(want, tuple) else (want,)
    if len(got_t) != len(want_t):
        return False
    if mode == "exact":
        return all(
            g.dtype == w.dtype and g.shape == w.shape and torch.equal(g, w)
            for g, w in zip(got_t, want_t, strict=True)
        )
    if mode == "float_close":
        return all(
            g.dtype == w.dtype
            and g.shape == w.shape
            and torch.allclose(g, w, rtol=1e-5, atol=1e-4, equal_nan=True)
            for g, w in zip(got_t, want_t, strict=True)
        )
    if mode == "compatibility_policy":
        matches_eager = all(
            g.dtype == w.dtype and g.shape == w.shape and torch.equal(g, w)
            for g, w in zip(got_t, want_t, strict=True)
        )
        if backend == "cubecl":
            return matches_eager
        # Triton saturates NaN/+-inf/huge out-of-range float->int8 whereas eager
        # CUDA wraps; verify Triton still matches eager bit-for-bit on every
        # finite in-range element.
        if matches_eager:
            return True
        if len(got_t) != 1 or len(args) != 1:
            return False
        g, w, src = got_t[0], want_t[0], args[0]
        if g.dtype != w.dtype or g.shape != w.shape:
            return False
        info = torch.iinfo(w.dtype)
        trunc = torch.trunc(src)
        in_range = torch.isfinite(src) & (trunc >= info.min) & (trunc <= info.max)
        return bool(in_range.any().item()) and torch.equal(g[in_range], w[in_range])
    raise ValueError(f"unknown check mode {mode!r}")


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
        "calls": CALLS,
        "elements": N,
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
        from cubecl_torch.runtime import trace
        from cubecl_torch.testing.fixtures import native_launches

        compile_backend = ci.compile_backend
    else:
        tuning = None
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
        torch._dynamo.reset()
        torch.manual_seed(0)
        fn, args, mode = make()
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
            if not selected_plans:
                for key, ak in list(tuning.CACHE.items()):
                    last = getattr(ak, "last", None)
                    kern = getattr(last, "kernel", None)
                    plan = getattr(last, "plan", None)
                    ran = key not in cache_before or (
                        kern is not None
                        and getattr(kern, "launch_count", 0)
                        > counts_before.get(key, -1)
                    )
                    if ran and plan is not None and hasattr(plan, "to_dict"):
                        selected_plans.append(plan.to_dict())
        else:
            got = f(*args)
            torch.cuda.synchronize()
        ok = _check_output(torch, got, want, mode, backend, args)
        if not ok:
            raise AssertionError(
                f"untimed correctness check failed for {backend}/{name} (mode={mode})"
            )
        exact_eager = all(
            torch.equal(g, w)
            for g, w in zip(
                got if isinstance(got, tuple) else (got,),
                want if isinstance(want, tuple) else (want,),
                strict=True,
            )
        )
        for _ in range(19):  # remaining warm-up (20 total including correctness run)
            f(*args)
        torch.cuda.synchronize()
        launches_per_call = None
        if native_launches is not None:
            before_l = native_launches()
            f(*args)
            torch.cuda.synchronize()
            launches_per_call = int(native_launches() - before_l)
            if launches_per_call < 1:
                raise AssertionError(
                    f"expected native CubeCL launch for {name}, got {launches_per_call}"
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
                f"expected >=1 CUDA kernel per call for {backend}/{name}, got {kernels_per_call}"
            )
        results[name] = total / CALLS
        details[name] = {
            "check_mode": mode,
            "correctness_ok": ok,
            "matches_eager_exact": exact_eager,
            "kernels_per_call": round(kernels_per_call, 3),
            "kernel_names": sorted({e.name for e in cuda_events}),
            **(
                {
                    "cubecl_launches_per_call": launches_per_call,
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
    summary = extrema_timing.run(
        args.rounds,
        args.out,
        args.gpu,
        module="cubecl_torch.testing.harnesses.narrow_integer_timing",
    )
    for case, row in summary.items():
        print(case, row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
