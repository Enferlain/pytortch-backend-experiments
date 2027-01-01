"""Device time of 4M-element FP8 pure-storage and conversion kernels under CubeCL
and Inductor+Triton (OpenSpec fp8-storage, bead 4x9.11.2 Task 4.1).

Separates two distinct benchmark categories (Decision 4 / F08):
1. ``pure_storage``: ``clone``, ``where``, and ``bitcast`` (``fp8 -> uint8``),
   asserting zero floating-point conversion instructions in CubeCL's generated
   CUDA/PTX and comparing against 1-byte Inductor+Triton storage baselines.
2. ``conversion``: ``fp8 -> f32`` dequant, ``f32 -> fp8`` quant, ``f16 -> fp8``
   quant, and fused ``f32 -> fp8 -> f32`` for ``e4m3fn`` and ``e5m2`` on
   verified common-semantics inputs (framed as evidence-gathering and
   material-regression tracking without requiring parity against numerically
   incompatible Triton conversions or ATen ``e4m3fn`` fallbacks on ``sm_86``).

Follows ``narrow_integer_timing`` / ``extrema_timing``: one process measures one
backend over ``CALLS`` back-to-back calls after clock warm-up; backends alternate
over rounds. Records full provenance, selected plans, kernel names/counts,
untimed exact-bit correctness checks, and effective algorithmic bandwidth::

    .venv/bin/python -m cubecl_torch.testing.harnesses.fp8_timing run \\
        --rounds 3 --gpu 3080 \\
        --out cubecl_torch/testing/results/coverage-families/fp8-storage-3080.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from cubecl_torch.testing.harnesses import extrema_timing
from cubecl_torch.testing.harnesses.extrema_timing import CALLS, DEVICES, PYTHON, REPO

N = 1 << 22  # 4M elements

# Case metadata: (category, algorithmic_bytes_per_element)
CASE_META = {
    "e4m3fn_clone": ("pure_storage", 2),
    "e5m2_clone": ("pure_storage", 2),
    "e4m3fn_where": ("pure_storage", 4),
    "e5m2_where": ("pure_storage", 4),
    "e4m3fn_bitcast_u8": ("pure_storage", 2),
    "e5m2_bitcast_u8": ("pure_storage", 2),
    "e4m3fn_dequant_f32": ("conversion", 5),
    "e5m2_dequant_f32": ("conversion", 5),
    "f32_to_e4m3fn": ("conversion", 5),
    "f32_to_e5m2": ("conversion", 5),
    "f16_to_e4m3fn": ("conversion", 3),
    "f16_to_e5m2": ("conversion", 3),
    "fused_f32_e4m3fn_f32": ("conversion", 8),
    "fused_f32_e5m2_f32": ("conversion", 8),
}


def _verified_common_semantics_values(torch, dtype):
    """4M finite inputs where untimed exact-bit correctness confirms eager CUDA,
    CubeCL, and Triton agree bit-for-bit (note: values such as -7.5 and 240.0
    are E5M2 midpoints where all three implementations agree)."""
    base = torch.tensor(
        [
            -240.0,
            -137.2,
            -32.0,
            -7.5,
            -3.1,
            -1.05,
            -0.5,
            0.0,
            0.25,
            1.05,
            3.1,
            14.0,
            19.3,
            112.0,
            180.4,
            240.0,
        ],
        dtype=dtype,
        device="cuda",
    )
    idx = torch.arange(N, device="cuda", dtype=torch.int64) & 15
    return base[idx].contiguous()


def _finite_fp8_tensor(torch, fp8_dtype):
    """4M valid non-NaN FP8 bytes (covering all finite codes, avoiding Triton's NaN bug)."""
    if fp8_dtype == torch.float8_e4m3fn:
        valid = [c for c in range(256) if (c & 0x7F) != 0x7F]
    else:
        valid = [c for c in range(256) if (c & 0x7F) < 0x7C]
    table = torch.tensor(valid, dtype=torch.uint8, device="cuda")
    idx = torch.arange(N, device="cuda", dtype=torch.int64) % len(valid)
    return table[idx].contiguous().view(fp8_dtype)


def graphs(torch):
    def make_clone(fp8_dt):
        def _build():
            x = _finite_fp8_tensor(torch, fp8_dt)
            return lambda t: t.clone(), (x,)

        return _build

    def make_where(fp8_dt):
        def _build():
            a = _finite_fp8_tensor(torch, fp8_dt)
            b = a.flip(0).contiguous()
            m = (
                torch.arange(N, device="cuda", dtype=torch.int64) % 3 == 0
            ).contiguous()
            return lambda mask, x, y: torch.where(mask, x, y), (m, a, b)

        return _build

    def make_bitcast_u8(fp8_dt):
        def _build():
            x = _finite_fp8_tensor(torch, fp8_dt)
            return lambda t: t.view(torch.uint8).clone(), (x,)

        return _build

    def make_dequant_f32(fp8_dt):
        def _build():
            x = _finite_fp8_tensor(torch, fp8_dt)
            return lambda t: t.to(torch.float32), (x,)

        return _build

    def make_quant(src_dt, fp8_dt):
        def _build():
            x = _verified_common_semantics_values(torch, src_dt)
            return lambda t: t.to(fp8_dt), (x,)

        return _build

    def make_fused(fp8_dt):
        def _build():
            x = _verified_common_semantics_values(torch, torch.float32)
            return lambda t: t.to(fp8_dt).to(torch.float32), (x,)

        return _build

    return {
        "e4m3fn_clone": make_clone(torch.float8_e4m3fn),
        "e5m2_clone": make_clone(torch.float8_e5m2),
        "e4m3fn_where": make_where(torch.float8_e4m3fn),
        "e5m2_where": make_where(torch.float8_e5m2),
        "e4m3fn_bitcast_u8": make_bitcast_u8(torch.float8_e4m3fn),
        "e5m2_bitcast_u8": make_bitcast_u8(torch.float8_e5m2),
        "e4m3fn_dequant_f32": make_dequant_f32(torch.float8_e4m3fn),
        "e5m2_dequant_f32": make_dequant_f32(torch.float8_e5m2),
        "f32_to_e4m3fn": make_quant(torch.float32, torch.float8_e4m3fn),
        "f32_to_e5m2": make_quant(torch.float32, torch.float8_e5m2),
        "f16_to_e4m3fn": make_quant(torch.float16, torch.float8_e4m3fn),
        "f16_to_e5m2": make_quant(torch.float16, torch.float8_e5m2),
        "fused_f32_e4m3fn_f32": make_fused(torch.float8_e4m3fn),
        "fused_f32_e5m2_f32": make_fused(torch.float8_e5m2),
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


def _exact_equal(torch, got, want) -> bool:
    if got.dtype != want.dtype or got.shape != want.shape:
        return False
    if got.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return bool(
            torch.equal(
                got.contiguous().view(torch.uint8),
                want.contiguous().view(torch.uint8),
            )
        )
    if got.dtype == torch.float32:
        return bool(
            torch.equal(
                got.contiguous().view(torch.int32),
                want.contiguous().view(torch.int32),
            )
        )
    return bool(torch.equal(got, want))


def _verify_zero_fp_conversion_artifact(compiled_obj) -> dict:
    """Inspect a pure-storage CompiledKernel artifact for zero float conversions."""
    art = getattr(compiled_obj, "artifact", None)
    if art is None:
        return {"verified": False, "reason": "no artifact"}
    ptx = art.ptx.decode("utf-8", errors="replace")
    has_f64 = ".f64" in ptx
    has_fp_cvt = (
        re.search(r"\bcvt\.[^\n]*\.(?:f(?:16|32|64|8)|bf16|e4m3|e5m2)", ptx) is not None
    )
    return {
        "verified": (not has_f64) and (not has_fp_cvt),
        "entry": art.entry,
        "has_f64": has_f64,
        "has_fp_cvt": has_fp_cvt,
    }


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
        category, alg_bytes = CASE_META[name]
        torch._dynamo.reset()
        torch.manual_seed(0)
        fn, args = make()
        want = fn(*args)
        torch.cuda.synchronize()
        f = torch.compile(fn, backend=compile_backend)
        selected_plans = []
        pure_storage_audit = None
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
            ran_kernels = []
            for key, ak in list(tuning.CACHE.items()):
                last = getattr(ak, "last", None)
                kern = getattr(last, "kernel", None)
                plan = getattr(last, "plan", None)
                ran = key not in cache_before or (
                    kern is not None
                    and getattr(kern, "launch_count", 0) > counts_before.get(key, -1)
                )
                if ran and last is not None:
                    ran_kernels.append(last)
                    if (
                        not selected_plans
                        and plan is not None
                        and hasattr(plan, "to_dict")
                    ):
                        selected_plans.append(plan.to_dict())
            if category == "pure_storage":
                audits = [
                    _verify_zero_fp_conversion_artifact(last.kernel)
                    for last in ran_kernels
                    if getattr(last, "kernel", None) is not None
                ]
                if not audits or not all(a["verified"] for a in audits):
                    raise AssertionError(
                        f"pure_storage zero-conversion PTX check failed for {name}: {audits}"
                    )
                pure_storage_audit = audits
        else:
            got = f(*args)
            torch.cuda.synchronize()

        ok = _exact_equal(torch, got, want)
        if not ok:
            raise AssertionError(
                f"untimed exact correctness check failed for {backend}/{name}"
            )
        for _ in range(19):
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
        us = total / CALLS
        eff_alg_gbps = (alg_bytes * N) / (us * 1e3)
        results[name] = us
        details[name] = {
            "category": category,
            "algorithmic_bytes_per_elem": alg_bytes,
            "effective_algorithmic_gbps": round(eff_alg_gbps, 2),
            "correctness_ok": ok,
            "matches_eager_exact": ok,
            "kernels_per_call": round(kernels_per_call, 3),
            "kernel_names": sorted({e.name for e in cuda_events}),
            **(
                {
                    "cubecl_launches_per_call": launches_per_call,
                    "selected_plans": selected_plans,
                    **(
                        {"pure_storage_ptx_audit": pure_storage_audit}
                        if pure_storage_audit is not None
                        else {}
                    ),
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
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    summary = extrema_timing.run(
        args.rounds,
        args.out,
        args.gpu,
        module="cubecl_torch.testing.harnesses.fp8_timing",
    )
    for case, row in summary.items():
        print(case, row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
