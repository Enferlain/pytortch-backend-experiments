#!/usr/bin/env python3
"""Non-interactive cloud & local-container qualification runner for cubecl_torch.

Designed for zero-waste ephemeral GPU execution (Cloud Run Jobs with GPU,
Spot Compute Engine VMs, and local RTX 3080 container dry-runs):

1. Captures full GPU / driver / CUDA / glibc / source-state provenance.
2. Optionally locks GPU clocks on native Linux VMs (``--lock-clocks``) and
   restores them on exit.
3. Auto-detects whether ``ncu`` hardware counters are permitted on the host
   (passing ``--skip-ncu`` automatically on Cloud Run / restricted hosts while
   collecting full ``ncu`` counters on bare/Spot VMs).
4. Runs selected phases:
   - ``pytest``: core GPU correctness suite (reductions, composed/Welford,
     online softmax, scan/sort, CUDA graphs, matmul/conv templates, effects).
   - ``sanitizer``: ``compute-sanitizer --tool memcheck`` across representative
     CubeCL/CubeK kernels (plus live ``sm_90+`` ``bfloat16`` ``atomic_add``).
   - ``composed``: composed reduction accuracy band + timing vs Inductor+Triton.
   - ``stage3``: plain & varied-fused reduction checks vs Inductor+Triton.
   - ``matmul``: matmul template qualification vs cuBLAS & Inductor+Triton.
   - ``conv``: NHWC Conv2d template qualification vs cuDNN & Inductor+Triton.
   - ``softmax``: online-softmax qualification vs Inductor+Triton.
   - ``scan_sort``: scan/sort/bucketize qualification vs Inductor+Triton.
5. Writes ``provenance.json``, ``summary.json``, ``summary.md``, raw artifacts,
   and a compressed tarball into ``--out`` (and optionally uploads to GCS via
   ``--gcs-uri`` / ``CLOUD_QUAL_GCS_URI``).
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ALL_PHASES = (
    "pytest",
    "sanitizer",
    "composed",
    "stage3",
    "matmul",
    "conv",
    "softmax",
    "scan_sort",
)

CORE_PYTEST_FILES = (
    "cubecl_torch/testing/test_runtime_trace_gil.py",
    "cubecl_torch/testing/test_bridge.py",
    "cubecl_torch/testing/test_cubek_bridged.py",
    "cubecl_torch/testing/test_composed_reduce_bridge.py",
    "cubecl_torch/testing/test_welford_compose.py",
    "cubecl_torch/testing/test_online_softmax.py",
    "cubecl_torch/testing/test_scan.py",
    "cubecl_torch/testing/test_sort.py",
    "cubecl_torch/testing/test_cuda_graph_capture.py",
    "cubecl_torch/testing/test_bridge_matmul.py",
    "cubecl_torch/testing/test_matmul_templates.py",
    "cubecl_torch/testing/test_bridge_conv.py",
    "cubecl_torch/testing/test_conv_templates.py",
    "cubecl_torch/testing/test_contracts_effects.py",
)

SMOKE_PYTEST_FILES = (
    "cubecl_torch/testing/test_runtime_trace_gil.py",
    "cubecl_torch/testing/test_online_softmax.py",
    "cubecl_torch/testing/test_bridge_matmul.py",
    "cubecl_torch/testing/test_bridge_conv.py",
    "cubecl_torch/testing/test_contracts_effects.py",
)

SMOKE_COMPOSED_CASES = (
    "rmsnorm_fwd-bfloat16-2048x4096-normal",
    "layernorm_fwd-float32-2048x1024-normal",
    "softmax_fwd-bfloat16-2048x4096-normal",
    "native_ln_welford-bfloat16-2048x4096-normal",
)

SMOKE_STAGE3_PLAIN_CASES = (
    "row_sum-float32-300x4096-normal",
    "row_sum-bfloat16-2048x8192-normal",
)

# Standalone probe executed under ``compute-sanitizer --tool memcheck``
# without CUPTI active (see bd memory pin-and-sanitizer-check-2026-12-23).
SANITIZER_PROBE_CODE = r"""
import json
import sys
import torch
import torch.nn.functional as F
import cubecl_torch.inductor as ci
from cubecl_torch.testing.extrema_timing import resolve_cuda_device

gpu_spec = sys.argv[1]
ci.install()
dev_idx = resolve_cuda_device(torch, gpu_spec)
torch.cuda.set_device(dev_idx)
device = torch.device("cuda", dev_idx)
major, minor = torch.cuda.get_device_capability(dev_idx)
sm = major * 10 + minor
results = {"device": torch.cuda.get_device_name(dev_idx), "sm": sm, "checks": {}}

def check_fn(name, fn, args, *, atol=3e-2, rtol=3e-2, mode="default"):
    torch._dynamo.reset()
    ref = fn(*args)
    compiled = torch.compile(fn, backend=ci.compile_backend, mode=mode)
    out = compiled(*args)
    torch.cuda.synchronize(device)
    if isinstance(ref, tuple):
        max_err = max((a.float() - b.float()).abs().max().item() for a, b in zip(out, ref))
        ok = all(torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol) for a, b in zip(out, ref))
    else:
        max_err = (out.float() - ref.float()).abs().max().item()
        ok = torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol)
    results["checks"][name] = {"ok": bool(ok), "max_abs_err": round(max_err, 6)}
    assert ok, f"{name} mismatch: max_abs_err={max_err}"

torch.manual_seed(0)

# 1. Pointwise fused
x_pw = torch.randn((512, 1024), device=device, dtype=torch.bfloat16)
y_pw = torch.randn((512, 1024), device=device, dtype=torch.bfloat16)
check_fn("pointwise_fused_bf16", lambda a, b: F.silu(a) * b + a, (x_pw, y_pw), atol=2e-2, rtol=2e-2)

# 2. Composed reduction: RMSNorm + LayerNorm Welford
x_rn = torch.randn((256, 2048), device=device, dtype=torch.bfloat16)
w_rn = torch.randn((2048,), device=device, dtype=torch.bfloat16)
check_fn(
    "composed_rmsnorm_bf16",
    lambda x, w: (x.float() * torch.rsqrt((x.float() * x.float()).mean(-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype),
    (x_rn, w_rn),
)
b_rn = torch.randn((2048,), device=device, dtype=torch.bfloat16)
check_fn(
    "composed_layernorm_welford_bf16",
    lambda x, w, b: F.layer_norm(x, (x.shape[-1],), w, b, 1e-5),
    (x_rn, w_rn, b_rn),
)

# 3. Online softmax
x_sm = torch.randn((128, 2048), device=device, dtype=torch.bfloat16)
check_fn("online_softmax_bf16", lambda x: torch.softmax(x, dim=-1), (x_sm,))

# 4. Scan + Sort
x_sc = torch.randn((32, 512), device=device, dtype=torch.float32)
check_fn("cumsum_f32", lambda x: torch.cumsum(x, dim=-1), (x_sc,), atol=1e-3, rtol=1e-3)
check_fn("sort_f32", lambda x: torch.sort(x, dim=-1).values, (x_sc,), atol=0.0, rtol=0.0)

# 5. Bridged matmul + fused epilogue
a_mm = torch.randn((128, 512), device=device, dtype=torch.bfloat16) * 0.1
b_mm = torch.randn((512, 512), device=device, dtype=torch.bfloat16) * 0.1
bias_mm = torch.randn((512,), device=device, dtype=torch.bfloat16) * 0.1
res_mm = torch.randn((128, 512), device=device, dtype=torch.bfloat16) * 0.1
check_fn(
    "matmul_fused_epilogue_bf16",
    lambda a, b, bias, r: F.silu(torch.addmm(bias, a, b)) + r,
    (a_mm, b_mm, bias_mm, res_mm),
    atol=3e-2,
    rtol=3e-2,
)

# 6. Bridged NHWC conv2d + fused epilogue
x_cv = torch.randn((1, 64, 32, 32), device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.1
w_cv = torch.randn((64, 64, 3, 3), device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.1
b_cv = torch.randn((64,), device=device, dtype=torch.bfloat16) * 0.1
r_cv = torch.randn((1, 64, 32, 32), device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last) * 0.1
check_fn(
    "conv2d_nhwc_fused_bf16",
    lambda x, w, b, r: F.silu(F.conv2d(x, w, b, stride=1, padding=1)) + r,
    (x_cv, w_cv, b_cv, r_cv),
    atol=4e-2,
    rtol=4e-2,
)

# 7. sm_90+ live bfloat16 atomic_add check (Hopper / Blackwell)
if sm >= 90:
    idx = torch.randint(0, 64, (256,), device=device, dtype=torch.int64)
    src = torch.randn((256, 32), device=device, dtype=torch.bfloat16) * 0.1
    def atomic_bf16(i, s):
        out = torch.zeros((64, 32), device=s.device, dtype=torch.bfloat16)
        return out.index_add(0, i, s)
    check_fn("sm90_bf16_atomic_add", atomic_bf16, (idx, src), atol=5e-2, rtol=5e-2)
else:
    results["checks"]["sm90_bf16_atomic_add"] = {"ok": True, "skipped": f"sm_{sm} < sm_90"}

print("SANITIZER_PROBE_JSON:" + json.dumps(results))
"""


def _now_utc() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "gpu"


def _run_cmd(
    cmd: list[str],
    *,
    log_path: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    cwd: Path = REPO,
) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        rc = proc.returncode
        out = proc.stdout
    except subprocess.TimeoutExpired as exc:
        rc = -124
        partial = exc.stdout or ""
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", errors="replace")
        out = f"{partial}\n[cloud_qualify] TIMEOUT after {timeout}s: {' '.join(cmd)}\n"
    elapsed = time.perf_counter() - t0
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(out)
    return rc, out, elapsed


def _nvidia_smi_snapshot() -> list[dict[str, str]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    fields = [
        "index",
        "name",
        "uuid",
        "driver_version",
        "clocks.sm",
        "clocks.max.sm",
        "clocks.mem",
        "power.draw",
        "temperature.gpu",
        "memory.total",
    ]
    proc = subprocess.run(
        [smi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    rows = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == len(fields):
            rows.append(dict(zip(fields, parts, strict=True)))
    return rows


def _probe_ncu(cubecl_python: str, gpu_name: str) -> dict[str, Any]:
    ncu = shutil.which("ncu")
    if not ncu:
        return {"available": False, "usable": False, "reason": "ncu not found on PATH"}
    ver_proc = subprocess.run(
        [ncu, "--version"], capture_output=True, text=True, check=False
    )
    version = (
        ver_proc.stdout.strip().splitlines()[-1] if ver_proc.stdout.strip() else ""
    )
    probe = (
        "import torch; "
        "from cubecl_torch.testing.extrema_timing import resolve_cuda_device; "
        f"d = resolve_cuda_device(torch, {gpu_name!r}); "
        "torch.cuda.set_device(d); "
        "x = torch.ones(1024, device='cuda'); _ = (x + x).sum(); torch.cuda.synchronize()"
    )
    rc, out, _ = _run_cmd(
        [
            ncu,
            "--csv",
            "--metrics",
            "gpu__time_duration.sum",
            "--launch-count",
            "1",
            cubecl_python,
            "-c",
            probe,
        ],
        timeout=90,
    )
    usable = (
        rc == 0 and "gpu__time_duration.sum" in out and "ERR_NVGPUCTRPERM" not in out
    )
    reason = (
        "ok"
        if usable
        else (out.strip().splitlines()[-1] if out.strip() else f"rc={rc}")
    )
    return {
        "available": True,
        "path": ncu,
        "version": version,
        "usable": usable,
        "reason": reason,
    }


def _try_lock_clocks(gpu_uuid: str | None) -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"attempted": False, "locked": False, "reason": "nvidia-smi missing"}
    target = ["-i", gpu_uuid] if gpu_uuid else []
    q = subprocess.run(
        [smi, *target, "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if q.returncode != 0 or not q.stdout.strip():
        return {
            "attempted": True,
            "locked": False,
            "reason": q.stderr.strip() or "max clock query failed",
        }
    max_mhz = q.stdout.strip().splitlines()[0].strip()
    subprocess.run(
        [smi, *target, "-pm", "1"], capture_output=True, text=True, check=False
    )
    res = subprocess.run(
        [smi, *target, "-lgc", f"{max_mhz},{max_mhz}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0:
        return {"attempted": True, "locked": True, "sm_mhz": max_mhz}
    return {
        "attempted": True,
        "locked": False,
        "reason": (res.stderr or res.stdout).strip()[:240],
    }


def _unlock_clocks(gpu_uuid: str | None) -> None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return
    target = ["-i", gpu_uuid] if gpu_uuid else []
    subprocess.run([smi, *target, "-rgc"], capture_output=True, text=True, check=False)


def _collect_provenance(
    gpu_spec: str,
    cubecl_python: str,
    triton_python: str,
    *,
    probe_ncu: bool,
) -> dict[str, Any]:
    import torch

    from cubecl_torch.compiler import source as src_mod
    from cubecl_torch.testing.extrema_timing import resolve_cuda_device

    dev_idx = resolve_cuda_device(torch, gpu_spec)
    props = torch.cuda.get_device_properties(dev_idx)
    gpu_name = torch.cuda.get_device_name(dev_idx)
    sm = f"sm_{props.major}{props.minor}"

    source_state = src_mod.check()
    container_prov_path = REPO / ".cloud_qual_provenance.json"
    container_prov = (
        json.loads(container_prov_path.read_text())
        if container_prov_path.is_file()
        else {}
    )

    triton_ver = "missing"
    if Path(triton_python).exists():
        rc, out, _ = _run_cmd(
            [
                triton_python,
                "-c",
                "import torch, triton; print(f'torch={torch.__version__} triton={triton.__version__}')",
            ],
            timeout=60,
        )
        triton_ver = (
            out.strip().splitlines()[-1]
            if rc == 0 and out.strip()
            else f"error(rc={rc})"
        )

    san_path = shutil.which("compute-sanitizer")
    san_ver = None
    if san_path:
        rc, out, _ = _run_cmd([san_path, "--version"], timeout=30)
        san_ver = (
            out.strip().splitlines()[-1] if rc == 0 and out.strip() else f"rc={rc}"
        )

    smi_rows = _nvidia_smi_snapshot()
    matched_uuid = None
    for row in smi_rows:
        if row["name"] == gpu_name:
            matched_uuid = row["uuid"]
            break

    ncu_info = (
        _probe_ncu(cubecl_python, gpu_name)
        if probe_ncu
        else {
            "available": bool(shutil.which("ncu")),
            "usable": False,
            "reason": "skipped_by_flag",
        }
    )

    return {
        "timestamp_utc": _now_utc(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "glibc": ".".join(platform.libc_ver()),
        "python": sys.version,
        "gil_enabled": bool(sys._is_gil_enabled()),
        "triton_in_cubecl_venv": importlib.util.find_spec("triton") is not None,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "triton_env": {"python": triton_python, "versions": triton_ver},
        "gpu": {
            "requested_spec": gpu_spec,
            "cuda_index": dev_idx,
            "name": gpu_name,
            "uuid": matched_uuid,
            "sm": sm,
            "major": props.major,
            "minor": props.minor,
            "multi_processor_count": props.multi_processor_count,
            "total_memory_mib": round(props.total_memory / (1024 * 1024), 1),
            "warp_size": getattr(props, "warp_size", 32),
            "shared_memory_per_block": getattr(props, "shared_memory_per_block", None),
            "shared_memory_per_block_optin": getattr(
                props, "shared_memory_per_block_optin", None
            ),
        },
        "nvidia_smi_before": smi_rows,
        "source_state": source_state,
        "container_provenance": container_prov,
        "compute_sanitizer": {"path": san_path, "version": san_ver},
        "ncu": ncu_info,
    }


def _phase_pytest(
    cubecl_python: str,
    profile: str,
    cuda_index: int,
    artifacts_dir: Path,
) -> dict[str, Any]:
    files = list(SMOKE_PYTEST_FILES if profile == "smoke" else CORE_PYTEST_FILES)
    workers = "2" if profile == "smoke" else "4"
    env = os.environ.copy()
    # Pin single GPU for subprocess pytest so multi-GPU hosts test the exact requested GPU.
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_index)
    cmd = [cubecl_python, "-m", "pytest", "-v", "-n", workers, "--tb=short", *files]
    if profile == "smoke":
        cmd.extend(["-k", "not slow and not graph_tree"])
    log_path = artifacts_dir / "pytest.log"
    rc, out, elapsed = _run_cmd(cmd, log_path=log_path, env=env, timeout=1800)
    tail = out.strip().splitlines()[-3:] if out.strip() else []
    return {
        "status": "pass" if rc == 0 else "fail",
        "returncode": rc,
        "elapsed_s": round(elapsed, 2),
        "files": len(files),
        "summary_tail": tail,
        "log": str(log_path.relative_to(artifacts_dir.parent)),
    }


def _phase_sanitizer(
    cubecl_python: str,
    gpu_name: str,
    artifacts_dir: Path,
) -> dict[str, Any]:
    san = shutil.which("compute-sanitizer")
    if not san:
        return {"status": "skipped", "reason": "compute-sanitizer not on PATH"}
    with tempfile.TemporaryDirectory(prefix="cloud_qual_san_") as tmp_dir:
        probe_path = Path(tmp_dir) / "sanitizer_probe.py"
        probe_path.write_text(SANITIZER_PROBE_CODE)
        env = os.environ.copy()
        env["CUBECL_TORCH_CACHE_DIR"] = str(Path(tmp_dir) / "cubecl_cache")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(Path(tmp_dir) / "inductor_cache")
        # Warm/compile once outside compute-sanitizer so first-use CUPTI
        # physical-plan selection caches cleanly without contending with
        # compute-sanitizer's own CUPTI subscriber.
        warm_log = artifacts_dir / "sanitizer-warmup.log"
        rc_warm, _, el_warm = _run_cmd(
            [cubecl_python, str(probe_path), gpu_name],
            log_path=warm_log,
            env=env,
            timeout=600,
        )
        if rc_warm != 0:
            return {
                "status": "fail",
                "returncode": rc_warm,
                "elapsed_s": round(el_warm, 2),
                "error_summary": "sanitizer warmup failed",
                "checks": {},
                "log": str(warm_log.relative_to(artifacts_dir.parent)),
            }

        log_path = artifacts_dir / "sanitizer.log"
        cmd = [
            san,
            "--tool",
            "memcheck",
            "--error-exitcode",
            "1",
            cubecl_python,
            str(probe_path),
            gpu_name,
        ]
        rc, out, elapsed = _run_cmd(cmd, log_path=log_path, env=env, timeout=900)
        parsed = None
        for line in out.splitlines():
            if line.startswith("SANITIZER_PROBE_JSON:"):
                parsed = json.loads(line.split("SANITIZER_PROBE_JSON:", 1)[1])
        error_summary = next(
            (line for line in reversed(out.splitlines()) if "ERROR SUMMARY" in line),
            None,
        )
        return {
            "status": "pass" if rc == 0 and parsed is not None else "fail",
            "returncode": rc,
            "elapsed_s": round(el_warm + elapsed, 2),
            "error_summary": error_summary,
            "checks": parsed["checks"] if parsed else {},
            "log": str(log_path.relative_to(artifacts_dir.parent)),
        }


def _phase_composed(
    cubecl_python: str,
    gpu_name: str,
    profile: str,
    skip_ncu: bool,
    artifacts_dir: Path,
) -> dict[str, Any]:
    band_out = artifacts_dir / "composed-band.json"
    time_out = artifacts_dir / "composed-timing.json"
    suite = "all" if profile == "full" else "m2b"

    band_cmd = [
        cubecl_python,
        "-m",
        "cubecl_torch.testing.composed_qualify",
        "band",
        "--gpu",
        gpu_name,
        "--suite",
        suite,
        "--out",
        str(band_out),
    ]
    time_cmd = [
        cubecl_python,
        "-m",
        "cubecl_torch.testing.composed_qualify",
        "timing",
        "--gpu",
        gpu_name,
        "--suite",
        suite,
        "--out",
        str(time_out),
    ]
    if skip_ncu:
        time_cmd.append("--skip-ncu")
    if profile == "smoke":
        band_cmd.append("--skip-special")
        band_cmd.extend(SMOKE_COMPOSED_CASES)
        time_cmd.extend(SMOKE_COMPOSED_CASES)

    rc_b, _, el_b = _run_cmd(
        band_cmd, log_path=artifacts_dir / "composed-band.log", timeout=1800
    )
    rc_t, _, el_t = _run_cmd(
        time_cmd, log_path=artifacts_dir / "composed-timing.log", timeout=1800
    )

    ratios = []
    if time_out.is_file():
        data = json.loads(time_out.read_text())
        for row in data.get("cases", {}).values():
            r = row.get("ncu_ratio_vs_triton")
            if r is None:
                ct = (row.get("cupti_triton") or {}).get("complete_device_us")
                cc = (row.get("cupti_cubek_rule") or {}).get("complete_device_us")
                if ct and cc:
                    r = cc / ct
            if r is not None:
                ratios.append(r)

    return {
        "status": "pass" if rc_b == 0 and rc_t == 0 else "fail",
        "band_rc": rc_b,
        "timing_rc": rc_t,
        "elapsed_s": round(el_b + el_t, 2),
        "cases_timed": len(ratios),
        "median_ratio_vs_triton": round(statistics.median(ratios), 3)
        if ratios
        else None,
        "max_ratio_vs_triton": round(max(ratios), 3) if ratios else None,
        "band_json": str(band_out.relative_to(artifacts_dir.parent))
        if band_out.is_file()
        else None,
        "timing_json": str(time_out.relative_to(artifacts_dir.parent))
        if time_out.is_file()
        else None,
    }


def _phase_stage3(
    cubecl_python: str,
    gpu_name: str,
    profile: str,
    skip_ncu: bool,
    artifacts_dir: Path,
) -> dict[str, Any]:
    bp_out = artifacts_dir / "stage3-band-plain.json"
    vf_out = artifacts_dir / "stage3-varied-fused.json"
    bp_cmd = [
        cubecl_python,
        "-m",
        "cubecl_torch.testing.stage3_qualify",
        "band-plain",
        "--gpu",
        gpu_name,
        "--rule-only",
        "--out",
        str(bp_out),
    ]
    if profile == "smoke":
        bp_cmd.extend(SMOKE_STAGE3_PLAIN_CASES)
    rc_bp, _, el_bp = _run_cmd(
        bp_cmd, log_path=artifacts_dir / "stage3-band-plain.log", timeout=1200
    )

    rc_vf, el_vf = 0, 0.0
    vf_ratios = []
    if profile != "smoke":
        vf_cmd = [
            cubecl_python,
            "-m",
            "cubecl_torch.testing.stage3_qualify",
            "varied-fused",
            "--gpu",
            gpu_name,
            "--out",
            str(vf_out),
        ]
        rc_vf, _, el_vf = _run_cmd(
            vf_cmd, log_path=artifacts_dir / "stage3-varied-fused.log", timeout=1200
        )
        if vf_out.is_file():
            for row in json.loads(vf_out.read_text()).get("cases", {}).values():
                if row.get("speed_ratio") is not None:
                    vf_ratios.append(row["speed_ratio"])

    rc_t, el_t = 0, 0.0
    if profile == "full":
        t_out = artifacts_dir / "stage3-timing-plain.json"
        t_cmd = [
            cubecl_python,
            "-m",
            "cubecl_torch.testing.stage3_qualify",
            "timing",
            "--gpu",
            gpu_name,
            "--mode",
            "plain",
            "--rule-only",
            "--out",
            str(t_out),
        ]
        if skip_ncu:
            t_cmd.append("--skip-ncu")
        rc_t, _, el_t = _run_cmd(
            t_cmd, log_path=artifacts_dir / "stage3-timing-plain.log", timeout=1800
        )

    return {
        "status": "pass" if rc_bp == 0 and rc_vf == 0 and rc_t == 0 else "fail",
        "band_plain_rc": rc_bp,
        "varied_fused_rc": rc_vf,
        "timing_plain_rc": rc_t,
        "elapsed_s": round(el_bp + el_vf + el_t, 2),
        "varied_fused_median_ratio": (
            round(statistics.median(vf_ratios), 3) if vf_ratios else None
        ),
    }


def _summarize_matmul_or_conv(
    kind: str,
    gpu_name: str,
    c_json: Path,
    t_json: Path,
    out_md: Path,
) -> tuple[int, float | None, float | None]:
    cd = json.loads(c_json.read_text())
    td = json.loads(t_json.read_text())
    c_cases = cd.get("cases", {})
    t_cases = td.get("cases", {})
    if not isinstance(c_cases, dict) or not isinstance(t_cases, dict):
        return 0, None, None

    def _fmt(v: Any) -> str:
        return f"{v:.2f}" if isinstance(v, (int, float)) else "-"

    ratios_at: list[float] = []
    ratios_def: list[float] = []
    lines = [
        f"# {kind.capitalize()} Qualification — {gpu_name}",
        "",
        "| Case | CubeCL Def (us) | CubeCL AT (us) | Triton Def (us) | Triton AT (us) | AT Ratio (C/T) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, cr in c_cases.items():
        tr = t_cases.get(name, {})
        c_def = (cr.get("cubecl_default") or {}).get("gpu_median_us")
        c_at = (cr.get("cubecl_max_autotune") or {}).get("gpu_median_us")
        t_def = (tr.get("triton_default") or {}).get("gpu_median_us")
        t_at = (tr.get("triton_max_autotune") or {}).get("gpu_median_us")
        r_at = (c_at / t_at) if (c_at and t_at) else None
        r_def = (c_def / t_def) if (c_def and t_def) else None
        if r_at is not None:
            ratios_at.append(r_at)
        if r_def is not None:
            ratios_def.append(r_def)
        r_str = f"{r_at:.3f}x" if r_at is not None else "-"
        lines.append(
            f"| `{name}` | {_fmt(c_def)} | {_fmt(c_at)} | {_fmt(t_def)} | {_fmt(t_at)} | {r_str} |"
        )
    lines.append("")
    out_md.write_text("\n".join(lines))
    med_at = round(statistics.median(ratios_at), 3) if ratios_at else None
    med_def = round(statistics.median(ratios_def), 3) if ratios_def else None
    return len(ratios_at), med_at, med_def


def _phase_matmul_or_conv(
    kind: str,
    script_rel: str,
    cubecl_python: str,
    triton_python: str,
    gpu_name: str,
    artifacts_dir: Path,
) -> dict[str, Any]:
    script = REPO / script_rel
    c_json = artifacts_dir / f"{kind}-cubecl.json"
    t_json = artifacts_dir / f"{kind}-triton.json"
    m_md = artifacts_dir / f"{kind}-summary.md"

    rc_c, _, el_c = _run_cmd(
        [
            cubecl_python,
            str(script),
            "--mode",
            "cubecl",
            "--gpu",
            gpu_name,
            "--out",
            str(c_json),
        ],
        log_path=artifacts_dir / f"{kind}-cubecl.log",
        timeout=1800,
    )
    rc_t, _, el_t = _run_cmd(
        [
            triton_python,
            str(script),
            "--mode",
            "triton",
            "--gpu",
            gpu_name,
            "--out",
            str(t_json),
        ],
        log_path=artifacts_dir / f"{kind}-triton.log",
        timeout=1800,
    )
    compared, med_at, med_def = (0, None, None)
    if rc_c == 0 and rc_t == 0 and c_json.is_file() and t_json.is_file():
        compared, med_at, med_def = _summarize_matmul_or_conv(
            kind, gpu_name, c_json, t_json, m_md
        )

    return {
        "status": "pass" if rc_c == 0 and rc_t == 0 else "fail",
        "cubecl_rc": rc_c,
        "triton_rc": rc_t,
        "elapsed_s": round(el_c + el_t, 2),
        "cases_compared": compared,
        "median_ratio_vs_triton": med_at,
        "default_median_ratio_vs_triton": med_def,
        "summary_md": str(m_md.relative_to(artifacts_dir.parent))
        if m_md.is_file()
        else None,
    }


def _phase_softmax(
    cubecl_python: str,
    triton_python: str,
    gpu_name: str,
    artifacts_dir: Path,
) -> dict[str, Any]:
    script = REPO / "cubecl_torch/testing/results/online-softmax-reductions/qualify.py"
    c_json = artifacts_dir / "online-softmax-cubecl.json"
    t_json = artifacts_dir / "online-softmax-triton.json"
    m_json = artifacts_dir / "online-softmax-merged.json"
    rc_c, _, el_c = _run_cmd(
        [
            cubecl_python,
            str(script),
            "--backend",
            "cubecl",
            "--device",
            gpu_name,
            "--out",
            str(c_json),
        ],
        log_path=artifacts_dir / "online-softmax-cubecl.log",
        timeout=900,
    )
    rc_t, _, el_t = _run_cmd(
        [
            triton_python,
            str(script),
            "--backend",
            "triton",
            "--device",
            gpu_name,
            "--out",
            str(t_json),
        ],
        log_path=artifacts_dir / "online-softmax-triton.log",
        timeout=900,
    )
    rc_m, el_m = 0, 0.0
    if rc_c == 0 and rc_t == 0 and c_json.is_file() and t_json.is_file():
        rc_m, _, el_m = _run_cmd(
            [
                cubecl_python,
                str(script),
                "--merge",
                str(c_json),
                str(t_json),
                "--out",
                str(m_json),
            ],
            log_path=artifacts_dir / "online-softmax-merge.log",
            timeout=120,
        )
    return {
        "status": "pass" if rc_c == 0 and rc_t == 0 and rc_m == 0 else "fail",
        "cubecl_rc": rc_c,
        "triton_rc": rc_t,
        "merge_rc": rc_m,
        "elapsed_s": round(el_c + el_t + el_m, 2),
    }


def _phase_scan_sort(
    cubecl_python: str,
    triton_python: str,
    gpu_name: str,
    artifacts_dir: Path,
) -> dict[str, Any]:
    script = REPO / "cubecl_torch/testing/results/scan-sort-bucketize/qualify.py"
    c_json = artifacts_dir / "scan-sort-cubecl.json"
    t_json = artifacts_dir / "scan-sort-triton.json"
    rc_c, _, el_c = _run_cmd(
        [
            cubecl_python,
            str(script),
            "--worker",
            "cubecl",
            "--gpu",
            gpu_name,
            "--out",
            str(c_json),
        ],
        log_path=artifacts_dir / "scan-sort-cubecl.log",
        timeout=900,
    )
    rc_t, _, el_t = _run_cmd(
        [
            triton_python,
            str(script),
            "--worker",
            "triton",
            "--gpu",
            gpu_name,
            "--out",
            str(t_json),
        ],
        log_path=artifacts_dir / "scan-sort-triton.log",
        timeout=900,
    )
    ratios = []
    if c_json.is_file() and t_json.is_file():
        c_cases = json.loads(c_json.read_text()).get("cases", {})
        t_cases = json.loads(t_json.read_text()).get("cases", {})
        for name, cr in c_cases.items():
            tr = t_cases.get(name) or {}
            cu = cr.get("gpu_us")
            tu = tr.get("gpu_us")
            if cu and tu:
                ratios.append(cu / tu)
    return {
        "status": "pass" if rc_c == 0 and rc_t == 0 else "fail",
        "cubecl_rc": rc_c,
        "triton_rc": rc_t,
        "elapsed_s": round(el_c + el_t, 2),
        "cases_compared": len(ratios),
        "median_ratio_vs_triton": round(statistics.median(ratios), 3)
        if ratios
        else None,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    prov = summary["provenance"]
    gpu = prov["gpu"]
    lines = [
        f"# Cloud Qualification Report — {gpu['name']} ({gpu['sm']})",
        "",
        f"- **Timestamp (UTC):** `{prov['timestamp_utc']}`",
        f"- **Profile:** `{summary['profile']}`",
        f"- **GPU:** `{gpu['name']}` (`{gpu['sm']}`, {gpu['multi_processor_count']} SMs, {gpu['total_memory_mib']} MiB, warp={gpu['warp_size']})",
        f"- **PyTorch / CUDA:** `{prov['torch_version']}` / `{prov['torch_cuda_version']}` (GIL enabled: `{prov['gil_enabled']}`, Triton in `.venv`: `{prov['triton_in_cubecl_venv']}`)",
        f"- **Triton Ref:** `{prov['triton_env']['versions']}`",
        f"- **Repo Git SHA:** `{prov['container_provenance'].get('repo_git_sha', 'unknown')}` (dirty=`{prov['container_provenance'].get('repo_git_dirty', 'unknown')}`)",
        f"- **CubeCL / CubeK upstream:** `{prov['source_state']['cubecl']['upstream'][:12]}` / `{prov['source_state']['cubek']['upstream'][:12]}`",
        f"- **ncu usable:** `{prov['ncu'].get('usable')}` (`{prov['ncu'].get('reason')}`)",
        f"- **Clock lock:** `{summary['clocks']}`",
        f"- **Total wall time:** `{summary['total_elapsed_s']}s`",
        "",
        "## Phase Results",
        "",
        "| Phase | Status | Elapsed (s) | Key Metrics |",
        "| --- | --- | ---: | --- |",
    ]
    for name, res in summary["phases"].items():
        details = []
        if (
            "median_ratio_vs_triton" in res
            and res["median_ratio_vs_triton"] is not None
        ):
            details.append(f"median CubeCL/Triton={res['median_ratio_vs_triton']}x")
        if (
            "varied_fused_median_ratio" in res
            and res["varied_fused_median_ratio"] is not None
        ):
            details.append(f"varied-fused={res['varied_fused_median_ratio']}x")
        if res.get("error_summary"):
            details.append(res["error_summary"])
        if res.get("summary_tail"):
            details.append(res["summary_tail"][-1])
        lines.append(
            f"| `{name}` | **{res['status']}** | {res.get('elapsed_s', 0)} | {'; '.join(details) or '-'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _gcp_access_token() -> str:
    if token := os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN"):
        return token
    req = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
        headers={"Metadata-Flavor": "Google"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["access_token"]


def _upload_to_gcs(out_dir: Path, gcs_uri: str) -> dict[str, Any]:
    """Upload every file under ``out_dir`` to GCS using stdlib HTTPS + GCP metadata auth."""
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"expected gs:// URI, got {gcs_uri!r}")
    rest = gcs_uri[5:]
    bucket_name, _, prefix = rest.partition("/")
    prefix = prefix.strip("/")
    token = _gcp_access_token()

    uploaded = 0
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(out_dir).as_posix()
        blob_name = f"{prefix}/{rel}" if prefix else rel
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/"
            f"{urllib.parse.quote(bucket_name, safe='')}/o"
            f"?uploadType=media&name={urllib.parse.quote(blob_name, safe='')}"
        )
        req = urllib.request.Request(
            url,
            data=path.read_bytes(),
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
            },
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            if resp.status not in (200, 201):
                raise RuntimeError(
                    f"GCS upload failed for {blob_name}: HTTP {resp.status}"
                )
        uploaded += 1
    return {"bucket": bucket_name, "prefix": prefix, "files_uploaded": uploaded}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("smoke", "standard", "full"),
        default=os.environ.get("CLOUD_QUAL_PROFILE", "standard"),
    )
    parser.add_argument(
        "--gpu",
        default=os.environ.get("CLOUD_QUAL_GPU", "auto"),
        help="GPU alias ('3080', 'auto'), index ('0'), or substring ('L4', 'RTX PRO 6000').",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("CLOUD_QUAL_OUT", "/out")),
    )
    parser.add_argument(
        "--gcs-uri",
        default=os.environ.get("CLOUD_QUAL_GCS_URI", ""),
        help="Optional gs://bucket/prefix destination for uploading the output bundle.",
    )
    parser.add_argument(
        "--phases",
        default=os.environ.get("CLOUD_QUAL_PHASES", ""),
        help=f"Comma-separated subset of phases ({','.join(ALL_PHASES)}).",
    )
    parser.add_argument(
        "--lock-clocks",
        action="store_true",
        default=os.environ.get("CLOUD_QUAL_LOCK_CLOCKS", "") == "1",
    )
    parser.add_argument(
        "--skip-ncu",
        action="store_true",
        default=os.environ.get("CLOUD_QUAL_SKIP_NCU", "") == "1",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    out_dir = args.out.resolve()
    artifacts_dir = out_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    cubecl_python = os.environ.get(
        "CUBECL_TORCH_PYTHON", str(REPO / ".venv/bin/python")
    )
    triton_python = os.environ.get(
        "CUBECL_TORCH_TRITON_PYTHON",
        "/home/imi/Projects/sd-scripts/.venv-wsl/bin/python",
    )

    if args.phases.strip():
        selected_phases = [p.strip() for p in args.phases.split(",") if p.strip()]
        bad = [p for p in selected_phases if p not in ALL_PHASES]
        if bad:
            parser.error(f"unknown phase(s): {bad}; choose from {ALL_PHASES}")
    elif args.profile == "smoke":
        selected_phases = ["pytest", "sanitizer", "composed", "stage3"]
    elif args.profile == "standard":
        selected_phases = [
            "pytest",
            "sanitizer",
            "composed",
            "stage3",
            "matmul",
            "conv",
            "softmax",
        ]
    else:
        selected_phases = list(ALL_PHASES)

    print(
        f"[cloud_qualify] Collecting provenance (gpu={args.gpu}, profile={args.profile})...",
        flush=True,
    )
    provenance = _collect_provenance(
        args.gpu,
        cubecl_python,
        triton_python,
        probe_ncu=not args.skip_ncu,
    )
    gpu_name = provenance["gpu"]["name"]
    cuda_index = provenance["gpu"]["cuda_index"]
    gpu_uuid = provenance["gpu"]["uuid"]
    effective_skip_ncu = args.skip_ncu or not provenance["ncu"].get("usable", False)
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        f"[cloud_qualify] GPU={gpu_name} ({provenance['gpu']['sm']}), "
        f"skip_ncu={effective_skip_ncu}, phases={selected_phases}",
        flush=True,
    )

    clock_status = (
        _try_lock_clocks(gpu_uuid)
        if args.lock_clocks
        else {"attempted": False, "locked": False}
    )
    phase_results: dict[str, Any] = {}
    try:
        for phase in selected_phases:
            print(f"[cloud_qualify] === Running phase: {phase} ===", flush=True)
            try:
                if phase == "pytest":
                    res = _phase_pytest(
                        cubecl_python, args.profile, cuda_index, artifacts_dir
                    )
                elif phase == "sanitizer":
                    res = _phase_sanitizer(cubecl_python, gpu_name, artifacts_dir)
                elif phase == "composed":
                    res = _phase_composed(
                        cubecl_python,
                        gpu_name,
                        args.profile,
                        effective_skip_ncu,
                        artifacts_dir,
                    )
                elif phase == "stage3":
                    res = _phase_stage3(
                        cubecl_python,
                        gpu_name,
                        args.profile,
                        effective_skip_ncu,
                        artifacts_dir,
                    )
                elif phase == "matmul":
                    res = _phase_matmul_or_conv(
                        "matmul",
                        "cubecl_torch/testing/results/matmul-conv-templates/qualify_matmul.py",
                        cubecl_python,
                        triton_python,
                        gpu_name,
                        artifacts_dir,
                    )
                elif phase == "conv":
                    res = _phase_matmul_or_conv(
                        "conv",
                        "cubecl_torch/testing/results/matmul-conv-templates/qualify_conv.py",
                        cubecl_python,
                        triton_python,
                        gpu_name,
                        artifacts_dir,
                    )
                elif phase == "softmax":
                    res = _phase_softmax(
                        cubecl_python, triton_python, gpu_name, artifacts_dir
                    )
                elif phase == "scan_sort":
                    res = _phase_scan_sort(
                        cubecl_python, triton_python, gpu_name, artifacts_dir
                    )
                else:
                    raise AssertionError(f"unhandled phase {phase}")
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
                json.JSONDecodeError,
            ) as exc:
                res = {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}
            phase_results[phase] = res
            print(
                f"[cloud_qualify] Phase {phase}: {res['status']} ({res.get('elapsed_s', 0)}s)",
                flush=True,
            )
    finally:
        if clock_status.get("locked"):
            _unlock_clocks(gpu_uuid)

    provenance["nvidia_smi_after"] = _nvidia_smi_snapshot()
    total_elapsed = round(time.perf_counter() - t_start, 2)
    overall_ok = all(
        r.get("status") in ("pass", "skipped") for r in phase_results.values()
    )
    summary: dict[str, Any] = {
        "overall_status": "pass" if overall_ok else "fail",
        "profile": args.profile,
        "effective_skip_ncu": effective_skip_ncu,
        "clocks": clock_status,
        "total_elapsed_s": total_elapsed,
        "provenance": provenance,
        "phases": phase_results,
    }
    summary_md = _render_markdown(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "summary.md").write_text(summary_md)
    print("\n" + summary_md, flush=True)

    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    tar_path = out_dir / f"cloud-qual-{_slug(gpu_name)}-{stamp}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for item in sorted(out_dir.iterdir()):
            if item == tar_path:
                continue
            tar.add(item, arcname=item.name)

    if args.gcs_uri:
        print(f"[cloud_qualify] Uploading bundle to {args.gcs_uri}...", flush=True)
        upload_info = _upload_to_gcs(out_dir, args.gcs_uri)
        summary["gcs_upload"] = upload_info
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"[cloud_qualify] Uploaded {upload_info['files_uploaded']} files.",
            flush=True,
        )

    print(
        f"[cloud_qualify] Done: {summary['overall_status']} in {total_elapsed}s -> {out_dir}",
        flush=True,
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
