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
import math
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
import xml.etree.ElementTree as ET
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


def _combine_phase_status(
    execution_status: str,
    correctness_status: str,
    evidence_status: str,
) -> str:
    if execution_status == "skipped":
        return "skipped"
    if execution_status != "pass" or correctness_status != "pass":
        return "fail"
    if evidence_status == "incomplete":
        return "fail"
    return "pass"


def _parse_pytest_junit(junit_path: Path) -> dict[str, Any]:
    if not junit_path.is_file():
        return {}
    try:
        root = ET.parse(junit_path).getroot()
    except ET.ParseError:
        return {}
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = failures = errors = skipped = 0
    failed_ids: list[str] = []
    for suite in suites:
        tests += int(suite.attrib.get("tests", 0))
        failures += int(suite.attrib.get("failures", 0))
        errors += int(suite.attrib.get("errors", 0))
        skipped += int(suite.attrib.get("skipped", 0))
        for tc in suite.findall("testcase"):
            if tc.find("failure") is not None or tc.find("error") is not None:
                cls = tc.attrib.get("classname", "")
                name = tc.attrib.get("name", "")
                failed_ids.append(f"{cls}::{name}" if cls else name)
    return {
        "tests": tests,
        "passed": max(0, tests - failures - errors - skipped),
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "failed_tests": failed_ids,
    }


def _phase_pytest(
    cubecl_python: str,
    profile: str,
    cuda_index: int,
    artifacts_dir: Path,
    *,
    per_test_timeout: int = 180,
) -> dict[str, Any]:
    files = list(SMOKE_PYTEST_FILES if profile == "smoke" else CORE_PYTEST_FILES)
    workers = "2" if profile == "smoke" else "4"
    env = os.environ.copy()
    # Pin single GPU for subprocess pytest so multi-GPU hosts test the exact requested GPU.
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_index)
    env["PYTHONPATH"] = (
        f"{REPO}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO)
    )
    # Give isolated subprocess helpers (run_python, _run_m2b_capture) a tighter timeout than
    # the xdist worker watchdog so hung CUDA children are killpg'd cleanly with diagnostics.
    env["CUBECL_TORCH_SUBPROCESS_TIMEOUT"] = str(max(30, per_test_timeout - 20))
    env["PYTEST_TIMEOUT_LOG_DIR"] = str(artifacts_dir)
    junit_path = artifacts_dir / "pytest-junit.xml"
    cmd = [
        cubecl_python,
        "-m",
        "pytest",
        "-v",
        "-r",
        "fEs",
        "-n",
        workers,
        "--tb=short",
        "-p",
        "scripts._pytest_per_test_timeout",
        f"--per-test-timeout={per_test_timeout}",
        "-o",
        "junit_family=xunit2",
        f"--junitxml={junit_path}",
        *files,
    ]
    if profile == "smoke":
        cmd.extend(["-k", "not slow and not graph_tree"])
    log_path = artifacts_dir / "pytest.log"
    rc, out, elapsed = _run_cmd(cmd, log_path=log_path, env=env, timeout=1800)
    tail = out.strip().splitlines()[-3:] if out.strip() else []
    junit = _parse_pytest_junit(junit_path)
    exec_st = "pass" if rc == 0 else "fail"
    corr_st = (
        "pass"
        if rc == 0 and junit.get("failures", 0) == 0 and junit.get("errors", 0) == 0
        else "fail"
    )
    evid_st = "complete" if junit_path.is_file() else "incomplete"
    return {
        "status": _combine_phase_status(exec_st, corr_st, evid_st),
        "execution_status": exec_st,
        "correctness_status": corr_st,
        "evidence_status": evid_st,
        "returncode": rc,
        "elapsed_s": round(elapsed, 2),
        "files": len(files),
        "per_test_timeout_s": per_test_timeout,
        "junit": junit,
        "summary_tail": tail,
        "log": str(log_path.relative_to(artifacts_dir.parent)),
        "junit_xml": (
            str(junit_path.relative_to(artifacts_dir.parent))
            if junit_path.is_file()
            else None
        ),
    }


def _phase_sanitizer(
    cubecl_python: str,
    gpu_name: str,
    artifacts_dir: Path,
) -> dict[str, Any]:
    san = shutil.which("compute-sanitizer")
    if not san:
        return {
            "status": "skipped",
            "execution_status": "skipped",
            "correctness_status": "skipped",
            "evidence_status": "incomplete",
            "reason": "compute-sanitizer not on PATH",
        }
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
                "execution_status": "fail",
                "correctness_status": "fail",
                "evidence_status": "incomplete",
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
        checks = parsed["checks"] if parsed else {}
        zero_errors = error_summary is not None and "0 errors" in error_summary
        checks_ok = bool(checks) and all(c.get("ok") is True for c in checks.values())
        exec_st = "pass" if rc == 0 else "fail"
        corr_st = "pass" if (rc == 0 and zero_errors and checks_ok) else "fail"
        # Sanitizer covers a curated representative probe set, not the full suite.
        evid_st = "partial" if parsed is not None else "incomplete"
        return {
            "status": _combine_phase_status(exec_st, corr_st, evid_st),
            "execution_status": exec_st,
            "correctness_status": corr_st,
            "evidence_status": evid_st,
            "evidence_notes": ["representative_probe_scope_only"],
            "returncode": rc,
            "elapsed_s": round(el_warm + elapsed, 2),
            "error_summary": error_summary,
            "checks": checks,
            "log": str(log_path.relative_to(artifacts_dir.parent)),
        }


def _reeval_case_fp64_contract(cid: str, rule: dict[str, Any]) -> str | None:
    """Return independent FP64 contract status for a composed-band case.

    Prefers live ``cubecl_mean_rms_eps`` / ``cubecl_max_rms_eps`` (or legacy
    ``cubecl_mean_ulp`` / ``cubecl_max_ulp`` which stored the identical
    RMS/epsilon-normalized quantities in 3b7445687) evaluated via
    ``composed_qualify.evaluate_independent_fp64_contract`` so existing
    captured bundles can be validated consistently under the canonical contract.
    """
    from cubecl_torch.testing.composed_qualify import (
        evaluate_independent_fp64_contract,
    )

    outputs = rule.get("outputs") or {}
    if not outputs:
        return rule.get("fp64_contract_status")
    parts = cid.split("-")
    dtype_name = parts[1] if len(parts) >= 4 else "float32"
    dist = parts[3] if len(parts) >= 4 else "normal"
    has_rms_metrics = False
    for oval in outputs.values():
        m_eps = oval.get("cubecl_mean_rms_eps", oval.get("cubecl_mean_ulp"))
        x_eps = oval.get("cubecl_max_rms_eps", oval.get("cubecl_max_ulp"))
        if m_eps is None or x_eps is None:
            continue
        has_rms_metrics = True
        st = evaluate_independent_fp64_contract(
            dtype_name=dtype_name,
            dist=dist,
            mean_rms_eps=float(m_eps),
            max_rms_eps=float(x_eps),
            nonfinite=int(oval.get("nonfinite", 0)),
        )
        if st != "pass":
            return "fail"
    if has_rms_metrics:
        return "pass"
    return rule.get("fp64_contract_status")


def _evaluate_composed_artifacts(
    band_out: Path,
    time_out: Path,
    *,
    skip_ncu: bool,
    clocks_locked: bool,
) -> dict[str, Any]:
    band_present = band_out.is_file()
    time_present = time_out.is_file()
    selected_total = 0
    selected_failures: list[dict[str, Any]] = []
    selected_exec_failures: list[str] = []
    fp64_total = 0
    fp64_failures: list[str] = []
    large_sample_total = 0
    large_sample_failures: list[str] = []
    forced_candidate_failures = 0
    nonfinite_total = 0
    nonfinite_failures: list[str] = []
    dyn_status: str | None = None
    stage1_total = 0
    stage1_failures: list[str] = []
    stage1_missing: list[str] = []

    if band_present:
        band = json.loads(band_out.read_text())
        for cid, row in band.get("cases", {}).items():
            selected_total += 1
            rule = row.get("cubek_rule") or {}
            st = rule.get("status")
            fp64_st = _reeval_case_fp64_contract(cid, rule)
            if st not in ("pass", "numerical_failed"):
                selected_exec_failures.append(f"{cid} ({st})")
            if fp64_st is not None:
                fp64_total += 1
                if fp64_st != "pass":
                    fp64_failures.append(cid)
            if st != "pass":
                selected_failures.append(
                    {
                        "case": cid,
                        "status": st,
                        "outside": rule.get("outside", []),
                        "fp64_contract_status": fp64_st,
                        "selected": row.get("cubek_selected"),
                        "native_status": (row.get("native_only") or {}).get("status"),
                    }
                )
            for cand_name, cand in (row.get("candidates") or {}).items():
                if cand_name != row.get("cubek_selected") and cand.get(
                    "status"
                ) not in (
                    "pass",
                    None,
                ):
                    forced_candidate_failures += 1

        for lcid, lrow in (band.get("large_sample_checks") or {}).items():
            large_sample_total += 1
            if (lrow.get("cubek_rule") or {}).get("status") != "pass":
                large_sample_failures.append(lcid)

        for nf in band.get("nonfinite") or []:
            nonfinite_total += 1
            if nf.get("status") != "pass":
                nonfinite_failures.append(f"{nf.get('case')} ({nf.get('status')})")

        dyn = band.get("dynamic_transitions")
        if isinstance(dyn, dict):
            dyn_status = dyn.get("status")

        for s1_name, s1 in (band.get("welford_standalone_stage1") or {}).items():
            st = s1.get("status")
            if st == "not_applicable_single_stage":
                continue
            stage1_total += 1
            if st == "missing_measurement":
                stage1_missing.append(s1_name)
            elif st != "pass":
                stage1_failures.append(f"{s1_name} ({st})")

    ratios: list[float] = []
    if time_present:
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

    # Separate verdicts (F02):
    # 1. Independent numerical acceptance (`correctness_status`):
    #    When independent FP64 contract evidence is present for every selected case,
    #    acceptance requires all selected cases to execute cleanly and pass the
    #    independent FP64 contract, plus nonfinite, dynamic transitions, and stage1.
    #    For legacy bundles lacking FP64 contract fields, fall back strictly to
    #    `not selected_failures`.
    has_full_fp64 = selected_total > 0 and fp64_total == selected_total
    independent_num_ok = not fp64_failures if has_full_fp64 else not selected_failures
    corr_ok = (
        band_present
        and not selected_exec_failures
        and independent_num_ok
        and not nonfinite_failures
        and dyn_status in (None, "pass")
        and not stage1_failures
    )

    # 2. Comparative Triton accuracy (`triton_band_status`):
    #    Never weakened or hidden. Preserves exact Triton-relative band results
    #    separately from independent numerical acceptance.
    if not band_present or selected_exec_failures:
        triton_band_st = "fail"
    elif not selected_failures and not large_sample_failures:
        triton_band_st = "pass"
    elif has_full_fp64 and not fp64_failures:
        triton_band_st = "advisory_drift"
    else:
        triton_band_st = "fail"

    evidence_notes: list[str] = []
    if not band_present or not time_present:
        evidence_notes.append("missing_output_json")
    if stage1_missing:
        evidence_notes.append(f"missing_stage1:{','.join(stage1_missing)}")
    if triton_band_st == "advisory_drift":
        evidence_notes.append(
            f"triton_band_advisory_drift:{len(selected_failures)}_selected"
        )
    if skip_ncu:
        evidence_notes.append("ncu_skipped")
    if not clocks_locked:
        evidence_notes.append("unlocked_clocks")

    if not band_present or not time_present or stage1_missing:
        evid_st = "incomplete"
    elif skip_ncu or not clocks_locked:
        evid_st = "partial"
    else:
        evid_st = "complete"

    return {
        "correctness_status": "pass" if corr_ok else "fail",
        "triton_band_status": triton_band_st,
        "evidence_status": evid_st,
        "evidence_notes": evidence_notes,
        "selected_passed": selected_total - len(selected_failures),
        "selected_total": selected_total,
        "selected_failures": selected_failures,
        "selected_exec_failures": selected_exec_failures,
        "fp64_contract_passed": fp64_total - len(fp64_failures),
        "fp64_contract_total": fp64_total,
        "fp64_contract_failures": fp64_failures,
        "large_sample_passed": large_sample_total - len(large_sample_failures),
        "large_sample_total": large_sample_total,
        "large_sample_failures": large_sample_failures,
        "forced_candidate_failures": forced_candidate_failures,
        "nonfinite_passed": nonfinite_total - len(nonfinite_failures),
        "nonfinite_total": nonfinite_total,
        "nonfinite_failures": nonfinite_failures,
        "dynamic_transitions_status": dyn_status,
        "stage1_passed": stage1_total - len(stage1_failures) - len(stage1_missing),
        "stage1_total": stage1_total,
        "stage1_failures": stage1_failures,
        "stage1_missing": stage1_missing,
        "cases_timed": len(ratios),
        "median_ratio_vs_triton": (
            round(statistics.median(ratios), 3) if ratios else None
        ),
        "max_ratio_vs_triton": round(max(ratios), 3) if ratios else None,
    }


def _phase_composed(
    cubecl_python: str,
    gpu_name: str,
    profile: str,
    skip_ncu: bool,
    clocks_locked: bool,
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

    exec_st = "pass" if rc_b == 0 and rc_t == 0 else "fail"
    eval_res = _evaluate_composed_artifacts(
        band_out, time_out, skip_ncu=skip_ncu, clocks_locked=clocks_locked
    )
    corr_st = eval_res["correctness_status"] if exec_st == "pass" else "fail"
    evid_st = eval_res["evidence_status"]

    return {
        "status": _combine_phase_status(exec_st, corr_st, evid_st),
        "execution_status": exec_st,
        **eval_res,
        "correctness_status": corr_st,
        "band_rc": rc_b,
        "timing_rc": rc_t,
        "elapsed_s": round(el_b + el_t, 2),
        "band_json": str(band_out.relative_to(artifacts_dir.parent))
        if band_out.is_file()
        else None,
        "timing_json": str(time_out.relative_to(artifacts_dir.parent))
        if time_out.is_file()
        else None,
    }


def _evaluate_stage3_artifacts(
    bp_out: Path,
    vf_out: Path,
    *,
    expect_vf: bool,
    skip_ncu: bool,
    clocks_locked: bool,
) -> dict[str, Any]:
    selected_total = 0
    selected_failures: list[dict[str, Any]] = []
    forced_candidate_failures = 0
    if bp_out.is_file():
        bp = json.loads(bp_out.read_text())
        for cid, row in bp.get("cases", {}).items():
            selected_total += 1
            sel_name = row.get("cubek_selected")
            cands = row.get("candidates") or {}
            sel_cand = cands.get(sel_name) or {}
            if sel_cand.get("status") != "pass":
                selected_failures.append(
                    {
                        "case": cid,
                        "selected": sel_name,
                        "status": sel_cand.get("status"),
                        "mean_ratio": sel_cand.get("mean_ratio"),
                    }
                )
            for cname, cand in cands.items():
                if cname != sel_name and cand.get("status") not in ("pass", None):
                    forced_candidate_failures += 1

    vf_ratios: list[float] = []
    vf_ok = True
    if expect_vf:
        if vf_out.is_file():
            for row in json.loads(vf_out.read_text()).get("cases", {}).values():
                if row.get("speed_ratio") is not None:
                    vf_ratios.append(row["speed_ratio"])
                if row.get("error"):
                    vf_ok = False
        else:
            vf_ok = False

    corr_ok = bp_out.is_file() and not selected_failures and vf_ok
    evidence_notes: list[str] = []
    if not bp_out.is_file() or (expect_vf and not vf_out.is_file()):
        evidence_notes.append("missing_output_json")
    if skip_ncu:
        evidence_notes.append("ncu_skipped")
    if not clocks_locked:
        evidence_notes.append("unlocked_clocks")

    if not bp_out.is_file() or (expect_vf and not vf_out.is_file()):
        evid_st = "incomplete"
    elif skip_ncu or not clocks_locked:
        evid_st = "partial"
    else:
        evid_st = "complete"

    return {
        "correctness_status": "pass" if corr_ok else "fail",
        "evidence_status": evid_st,
        "evidence_notes": evidence_notes,
        "plain_selected_passed": selected_total - len(selected_failures),
        "plain_selected_total": selected_total,
        "plain_selected_failures": selected_failures,
        "forced_candidate_failures": forced_candidate_failures,
        "varied_fused_median_ratio": (
            round(statistics.median(vf_ratios), 3) if vf_ratios else None
        ),
    }


def _phase_stage3(
    cubecl_python: str,
    gpu_name: str,
    profile: str,
    skip_ncu: bool,
    clocks_locked: bool,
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

    exec_st = "pass" if rc_bp == 0 and rc_vf == 0 and rc_t == 0 else "fail"
    eval_res = _evaluate_stage3_artifacts(
        bp_out,
        vf_out,
        expect_vf=profile != "smoke",
        skip_ncu=skip_ncu,
        clocks_locked=clocks_locked,
    )
    corr_st = eval_res["correctness_status"] if exec_st == "pass" else "fail"
    evid_st = eval_res["evidence_status"]

    return {
        "status": _combine_phase_status(exec_st, corr_st, evid_st),
        "execution_status": exec_st,
        **eval_res,
        "correctness_status": corr_st,
        "band_plain_rc": rc_bp,
        "varied_fused_rc": rc_vf,
        "timing_plain_rc": rc_t,
        "elapsed_s": round(el_bp + el_vf + el_t, 2),
    }


def _geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if isinstance(v, (int, float)) and v > 0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _summarize_matmul_or_conv(
    kind: str,
    gpu_name: str,
    c_json: Path,
    t_json: Path,
    out_md: Path,
) -> dict[str, Any]:
    cd = json.loads(c_json.read_text())
    td = json.loads(t_json.read_text())
    c_cases = cd.get("cases", {})
    t_cases = td.get("cases", {})
    if not isinstance(c_cases, dict) or not isinstance(t_cases, dict):
        return {"cases_compared": 0}

    def _fmt(v: Any) -> str:
        return f"{v:.2f}" if isinstance(v, (int, float)) else "-"

    vendor_key = (
        "cublas_plus_cubecl_epilogue"
        if kind == "matmul"
        else "cudnn_plus_cubecl_epilogue"
    )
    ratios_at: list[float] = []
    ratios_def: list[float] = []
    def_gpu_speedups_vs_vendor: list[float] = []
    def_wall_speedups_vs_vendor: list[float] = []
    lines = [
        f"# {kind.capitalize()} Qualification — {gpu_name}",
        "",
        "| Case | Vendor+Epi GPU (us) | CubeCL Def GPU (us) | Def tpl | CubeCL AT GPU (us) | AT tpl | Triton AT GPU (us) | AT Ratio (C/T) |",
        "| --- | ---: | ---: | :---: | ---: | :---: | ---: | ---: |",
    ]
    for name, cr in c_cases.items():
        tr = t_cases.get(name, {})
        vend = cr.get(vendor_key) or {}
        c_def_d = cr.get("cubecl_default") or {}
        c_at_d = cr.get("cubecl_max_autotune") or {}
        t_def_d = tr.get("triton_default") or {}
        t_at_d = tr.get("triton_max_autotune") or {}

        v_gpu = vend.get("gpu_median_us")
        v_wall = vend.get("median_us")
        c_def = c_def_d.get("gpu_median_us")
        c_def_wall = c_def_d.get("median_us")
        c_at = c_at_d.get("gpu_median_us")
        t_def = t_def_d.get("gpu_median_us")
        t_at = t_at_d.get("gpu_median_us")

        r_at = (c_at / t_at) if (c_at and t_at) else None
        r_def = (c_def / t_def) if (c_def and t_def) else None
        if r_at is not None:
            ratios_at.append(r_at)
        if r_def is not None:
            ratios_def.append(r_def)
        if v_gpu and c_def:
            def_gpu_speedups_vs_vendor.append(v_gpu / c_def)
        if v_wall and c_def_wall:
            def_wall_speedups_vs_vendor.append(v_wall / c_def_wall)

        r_str = f"{r_at:.3f}x" if r_at is not None else "-"
        dtpl = "Y" if c_def_d.get("used_cubecl_template") else "N"
        atpl = "Y" if c_at_d.get("used_cubecl_template") else "N"
        lines.append(
            f"| `{name}` | {_fmt(v_gpu)} | {_fmt(c_def)} | {dtpl} | {_fmt(c_at)} | {atpl} | {_fmt(t_at)} | {r_str} |"
        )
    lines.append("")
    out_md.write_text("\n".join(lines))
    gm_gpu = _geomean(def_gpu_speedups_vs_vendor)
    gm_wall = _geomean(def_wall_speedups_vs_vendor)
    return {
        "cases_compared": len(ratios_at),
        "median_ratio_vs_triton": (
            round(statistics.median(ratios_at), 3) if ratios_at else None
        ),
        "default_median_ratio_vs_triton": (
            round(statistics.median(ratios_def), 3) if ratios_def else None
        ),
        "default_gpu_geomean_speedup_vs_vendor": round(gm_gpu, 3) if gm_gpu else None,
        "default_wall_geomean_speedup_vs_vendor": (
            round(gm_wall, 3) if gm_wall else None
        ),
    }


def _phase_matmul_or_conv(
    kind: str,
    script_rel: str,
    cubecl_python: str,
    triton_python: str,
    gpu_name: str,
    clocks_locked: bool,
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
    stats: dict[str, Any] = {"cases_compared": 0}
    if rc_c == 0 and rc_t == 0 and c_json.is_file() and t_json.is_file():
        stats = _summarize_matmul_or_conv(kind, gpu_name, c_json, t_json, m_md)

    exec_st = "pass" if rc_c == 0 and rc_t == 0 else "fail"
    corr_st = (
        "pass" if exec_st == "pass" and stats.get("cases_compared", 0) > 0 else "fail"
    )
    evid_st = (
        "incomplete"
        if not (c_json.is_file() and t_json.is_file())
        else ("complete" if clocks_locked else "partial")
    )
    return {
        "status": _combine_phase_status(exec_st, corr_st, evid_st),
        "execution_status": exec_st,
        "correctness_status": corr_st,
        "evidence_status": evid_st,
        "evidence_notes": [] if clocks_locked else ["unlocked_clocks"],
        "cubecl_rc": rc_c,
        "triton_rc": rc_t,
        "elapsed_s": round(el_c + el_t, 2),
        **stats,
        "summary_md": str(m_md.relative_to(artifacts_dir.parent))
        if m_md.is_file()
        else None,
    }


def _phase_softmax(
    cubecl_python: str,
    triton_python: str,
    gpu_name: str,
    clocks_locked: bool,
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
    fwd_ratios: list[float] = []
    fb_ratios: list[float] = []
    nonfinite_errs = 0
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
        if rc_m == 0 and m_json.is_file():
            for row in json.loads(m_json.read_text()).get("comparison", []):
                fr = row.get("fwd_ratio_c_over_t")
                fbr = row.get("fwd_bwd_ratio_c_over_t")
                if isinstance(fr, (int, float)):
                    fwd_ratios.append(fr)
                if isinstance(fbr, (int, float)):
                    fb_ratios.append(fbr)
                for ek in ("cubecl_fwd_err", "cubecl_bwd_err"):
                    ev = row.get(ek)
                    if ev is not None and not math.isfinite(ev):
                        nonfinite_errs += 1

    exec_st = "pass" if rc_c == 0 and rc_t == 0 and rc_m == 0 else "fail"
    corr_st = (
        "pass"
        if exec_st == "pass" and len(fb_ratios) > 0 and nonfinite_errs == 0
        else "fail"
    )
    evid_st = (
        "incomplete"
        if not m_json.is_file()
        else ("complete" if clocks_locked else "partial")
    )
    return {
        "status": _combine_phase_status(exec_st, corr_st, evid_st),
        "execution_status": exec_st,
        "correctness_status": corr_st,
        "evidence_status": evid_st,
        "evidence_notes": [] if clocks_locked else ["unlocked_clocks"],
        "cubecl_rc": rc_c,
        "triton_rc": rc_t,
        "merge_rc": rc_m,
        "elapsed_s": round(el_c + el_t + el_m, 2),
        "cases_compared": len(fb_ratios),
        "median_fwd_ratio_vs_triton": (
            round(statistics.median(fwd_ratios), 3) if fwd_ratios else None
        ),
        "median_ratio_vs_triton": (
            round(statistics.median(fb_ratios), 3) if fb_ratios else None
        ),
        "nonfinite_errors": nonfinite_errs,
    }


def _phase_scan_sort(
    cubecl_python: str,
    triton_python: str,
    gpu_name: str,
    clocks_locked: bool,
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
    exec_st = "pass" if rc_c == 0 and rc_t == 0 else "fail"
    corr_st = "pass" if exec_st == "pass" and len(ratios) > 0 else "fail"
    evid_st = (
        "incomplete"
        if not (c_json.is_file() and t_json.is_file())
        else ("complete" if clocks_locked else "partial")
    )
    return {
        "status": _combine_phase_status(exec_st, corr_st, evid_st),
        "execution_status": exec_st,
        "correctness_status": corr_st,
        "evidence_status": evid_st,
        "evidence_notes": [] if clocks_locked else ["unlocked_clocks"],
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
        (
            f"- **Overall Status:** `{summary['overall_status']}` "
            f"(execution=`{summary.get('execution_status')}`, "
            f"correctness=`{summary.get('correctness_status')}`, "
            f"evidence=`{summary.get('evidence_status')}`)"
        ),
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
        "| Phase | Status | Exec | Corr | Evid | Elapsed (s) | Key Metrics & Findings |",
        "| --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for name, res in summary["phases"].items():
        details = []
        if "selected_total" in res:
            details.append(
                f"triton_band {res['selected_passed']}/{res['selected_total']}"
                + (
                    f" ({res['triton_band_status']})"
                    if res.get("triton_band_status")
                    else ""
                )
            )
            if res.get("fp64_contract_total"):
                details.append(
                    f"fp64 {res['fp64_contract_passed']}/{res['fp64_contract_total']}"
                )
            if res.get("large_sample_total"):
                details.append(
                    f"large10 {res['large_sample_passed']}/{res['large_sample_total']}"
                )
            if res.get("forced_candidate_failures"):
                details.append(f"forced_cand_fails={res['forced_candidate_failures']}")
        if res.get("nonfinite_total"):
            details.append(
                f"nonfinite {res['nonfinite_passed']}/{res['nonfinite_total']}"
            )
        if res.get("dynamic_transitions_status") is not None:
            details.append(f"dyn={res['dynamic_transitions_status']}")
        if res.get("stage1_missing"):
            details.append(f"stage1_missing={','.join(res['stage1_missing'])}")
        if "plain_selected_total" in res:
            details.append(
                f"plain {res['plain_selected_passed']}/{res['plain_selected_total']}"
            )
        if (
            "median_ratio_vs_triton" in res
            and res["median_ratio_vs_triton"] is not None
        ):
            details.append(f"median C/T={res['median_ratio_vs_triton']}x")
        if res.get("default_gpu_geomean_speedup_vs_vendor") is not None:
            details.append(
                f"def_vs_vendor gpu={res['default_gpu_geomean_speedup_vs_vendor']}x "
                f"wall={res.get('default_wall_geomean_speedup_vs_vendor')}x"
            )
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
            f"| `{name}` | **{res['status']}** | {res.get('execution_status', '-')} | "
            f"{res.get('correctness_status', '-')} | {res.get('evidence_status', '-')} | "
            f"{res.get('elapsed_s', 0)} | {'; '.join(details) or '-'} |"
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
    parser.add_argument(
        "--pytest-test-timeout",
        type=int,
        default=int(os.environ.get("CLOUD_QUAL_PYTEST_TEST_TIMEOUT", "180")),
        help="Hard per-test timeout in seconds for pytest workers.",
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
    clocks_locked = bool(clock_status.get("locked"))
    phase_results: dict[str, Any] = {}
    try:
        for phase in selected_phases:
            print(f"[cloud_qualify] === Running phase: {phase} ===", flush=True)
            try:
                if phase == "pytest":
                    res = _phase_pytest(
                        cubecl_python,
                        args.profile,
                        cuda_index,
                        artifacts_dir,
                        per_test_timeout=args.pytest_test_timeout,
                    )
                elif phase == "sanitizer":
                    res = _phase_sanitizer(cubecl_python, gpu_name, artifacts_dir)
                elif phase == "composed":
                    res = _phase_composed(
                        cubecl_python,
                        gpu_name,
                        args.profile,
                        effective_skip_ncu,
                        clocks_locked,
                        artifacts_dir,
                    )
                elif phase == "stage3":
                    res = _phase_stage3(
                        cubecl_python,
                        gpu_name,
                        args.profile,
                        effective_skip_ncu,
                        clocks_locked,
                        artifacts_dir,
                    )
                elif phase == "matmul":
                    res = _phase_matmul_or_conv(
                        "matmul",
                        "cubecl_torch/testing/results/matmul-conv-templates/qualify_matmul.py",
                        cubecl_python,
                        triton_python,
                        gpu_name,
                        clocks_locked,
                        artifacts_dir,
                    )
                elif phase == "conv":
                    res = _phase_matmul_or_conv(
                        "conv",
                        "cubecl_torch/testing/results/matmul-conv-templates/qualify_conv.py",
                        cubecl_python,
                        triton_python,
                        gpu_name,
                        clocks_locked,
                        artifacts_dir,
                    )
                elif phase == "softmax":
                    res = _phase_softmax(
                        cubecl_python,
                        triton_python,
                        gpu_name,
                        clocks_locked,
                        artifacts_dir,
                    )
                elif phase == "scan_sort":
                    res = _phase_scan_sort(
                        cubecl_python,
                        triton_python,
                        gpu_name,
                        clocks_locked,
                        artifacts_dir,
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
                res = {
                    "status": "fail",
                    "execution_status": "fail",
                    "correctness_status": "fail",
                    "evidence_status": "incomplete",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            phase_results[phase] = res
            print(
                f"[cloud_qualify] Phase {phase}: {res['status']} "
                f"(exec={res.get('execution_status')}, corr={res.get('correctness_status')}, "
                f"evid={res.get('evidence_status')}, {res.get('elapsed_s', 0)}s)",
                flush=True,
            )
    finally:
        if clock_status.get("locked"):
            _unlock_clocks(gpu_uuid)

    provenance["nvidia_smi_after"] = _nvidia_smi_snapshot()
    total_elapsed = round(time.perf_counter() - t_start, 2)
    exec_ok = all(
        r.get("execution_status") in ("pass", "skipped") for r in phase_results.values()
    )
    corr_ok = all(
        r.get("correctness_status") in ("pass", "skipped")
        for r in phase_results.values()
    )
    evid_vals = [r.get("evidence_status", "incomplete") for r in phase_results.values()]
    if any(v == "incomplete" for v in evid_vals):
        overall_evid = "incomplete"
    elif any(v == "partial" for v in evid_vals):
        overall_evid = "partial"
    else:
        overall_evid = "complete"
    overall_ok = exec_ok and corr_ok and overall_evid != "incomplete"
    summary: dict[str, Any] = {
        "overall_status": "pass" if overall_ok else "fail",
        "execution_status": "pass" if exec_ok else "fail",
        "correctness_status": "pass" if corr_ok else "fail",
        "evidence_status": overall_evid,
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
