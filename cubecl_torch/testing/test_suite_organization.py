"""Structural guards for pytest tiering, CPU isolation, and the unified runner."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

from cubecl_torch.testing import conftest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def test_every_test_file_has_exactly_one_tier():
    """Every ``test_*.py`` under ``cubecl_torch/testing/`` must belong to one tier."""
    on_disk = {p.name for p in HERE.glob("test_*.py")}
    cpu = set(conftest.CPU_TEST_FILES)
    gpu_core = set(conftest.GPU_CORE_TEST_FILES)
    gpu_full = set(conftest.GPU_FULL_TEST_FILES)

    assert len(cpu) == len(conftest.CPU_TEST_FILES), "duplicate entry in CPU_TEST_FILES"
    assert len(gpu_core) == len(conftest.GPU_CORE_TEST_FILES), (
        "duplicate entry in GPU_CORE_TEST_FILES"
    )
    assert len(gpu_full) == len(conftest.GPU_FULL_TEST_FILES), (
        "duplicate entry in GPU_FULL_TEST_FILES"
    )

    assert not (cpu & gpu_core), f"overlap CPU/GPU_CORE: {sorted(cpu & gpu_core)}"
    assert not (cpu & gpu_full), f"overlap CPU/GPU_FULL: {sorted(cpu & gpu_full)}"
    assert not (gpu_core & gpu_full), (
        f"overlap GPU_CORE/GPU_FULL: {sorted(gpu_core & gpu_full)}"
    )

    classified = cpu | gpu_core | gpu_full
    unclassified = sorted(on_disk - classified)
    stale = sorted(classified - on_disk)
    assert not unclassified, (
        "Unclassified test files (add to CPU_TEST_FILES, GPU_CORE_TEST_FILES, "
        f"or GPU_FULL_TEST_FILES in conftest.py): {unclassified}"
    )
    assert not stale, f"Stale entries in conftest.py tier tables: {stale}"


def test_cpu_tier_files_do_not_require_cuda():
    """CPU-tier test files must not invoke CUDA tensor creation or skip on CUDA."""
    offenders = []
    # Allow explicit assertions that CUDA was *not* initialized.
    cuda_use = re.compile(
        r"device\s*=\s*[\"']cuda|\.cuda\s*\(|torch\.cuda\.(?:is_available|set_device|synchronize|Stream|CUDAGraph|current_device)"
    )
    for name in conftest.CPU_TEST_FILES:
        if name == Path(__file__).name:
            continue
        text = (HERE / name).read_text()
        if cuda_use.search(text):
            offenders.append(name)
    assert not offenders, f"CPU_TEST_FILES contains CUDA-dependent files: {offenders}"


def test_cloud_qualify_uses_conftest_gpu_core_tier():
    """scripts/cloud_qualify.py CORE_PYTEST_FILES stays unified with conftest.GPU_CORE_TEST_FILES."""
    spec = importlib.util.spec_from_file_location(
        "cloud_qualify", REPO / "scripts" / "cloud_qualify.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected = tuple(
        f"cubecl_torch/testing/{name}" for name in conftest.GPU_CORE_TEST_FILES
    )
    actual = tuple(mod.CORE_PYTEST_FILES)
    assert actual == expected


def test_unified_runner_dry_run_all_tiers():
    """scripts/test.py resolves every tier cleanly in dry-run/list mode without GPU."""
    runner = REPO / "scripts" / "test.py"
    assert runner.is_file()
    for args in (
        ["list"],
        ["cpu", "--lint", "--dry-run"],
        ["gpu-core", "--dry-run"],
        ["gpu-full", "--dry-run"],
        ["sanitizer", "--dry-run"],
    ):
        proc = subprocess.run(
            [sys.executable, str(runner), *args],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"scripts/test.py {' '.join(args)} failed ({proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
