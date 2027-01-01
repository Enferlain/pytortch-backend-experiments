"""Structural guards for pytest tiering, CPU isolation, harness organization, and the unified runner."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

from cubecl_torch.testing import conftest

HERE = Path(__file__).resolve().parent
HARNESSES = HERE / "harnesses"
REPO = HERE.parents[1]

# Only core pytest infrastructure, live inventories, and shared test libraries
# belong directly under cubecl_torch/testing/; standalone qualification,
# timing, benchmark, and Triton-reference scripts belong in testing/harnesses/.
CORE_NON_TEST_FILES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "conftest.py",
        "contract_inventory.py",
        "corpus.py",
        "coverage_inventory.py",
        "fixtures.py",
        "gate_assertions.py",
        "manifest_check.py",
        "multi_reduction_fixtures.py",
        "philox.py",
        "ptx_equivalence.py",
    }
)


def test_every_test_file_has_exactly_one_tier():
    """Every ``test_*.py`` under ``cubecl_torch/testing/`` must belong to one tier."""
    on_disk = {p.name for p in HERE.glob("test_*.py")}
    nested_tests = sorted(
        str(p.relative_to(HERE))
        for p in HERE.rglob("test_*.py")
        if p.parent != HERE and "results" not in p.parts
    )
    assert not nested_tests, (
        f"Unexpected nested test_*.py outside cubecl_torch/testing/: {nested_tests}"
    )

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


def test_non_test_harnesses_live_in_harnesses_subpackage():
    """Keep cubecl_torch/testing/ focused on pytest tests and core test infrastructure."""
    top_level_non_tests = {
        p.name for p in HERE.glob("*.py") if not p.name.startswith("test_")
    }
    unexpected = sorted(top_level_non_tests - CORE_NON_TEST_FILES)
    missing = sorted(CORE_NON_TEST_FILES - top_level_non_tests)
    assert not unexpected, (
        "Non-test helper/harness files belong in cubecl_torch/testing/harnesses/ "
        f"(or add explicitly to CORE_NON_TEST_FILES if core test infra): {unexpected}"
    )
    assert not missing, f"Stale entries in CORE_NON_TEST_FILES: {missing}"

    harness_files = sorted(p for p in HARNESSES.glob("*.py") if p.name != "__init__.py")
    assert harness_files, "expected standalone harnesses under testing/harnesses/"
    for path in harness_files:
        assert not path.name.startswith("test_"), (
            f"pytest file must live in cubecl_torch/testing/, not harnesses/: {path.name}"
        )
        # Ensure every harness parses cleanly as Python.
        ast.parse(path.read_text(), filename=str(path))

    # Ensure no active Python file still references moved harnesses at the old top-level path
    # (covering dotted refs, subprocess -m strings, and single/multi-import from statements).
    moved = {p.stem for p in harness_files}
    stale_pat = re.compile(
        r"\bcubecl_torch\.testing\.("
        + "|".join(sorted(moved, key=len, reverse=True))
        + r")\b"
    )
    stale_refs = []
    for base in ("cubecl_torch/testing", "scripts", "scoreboard"):
        for py in (REPO / base).rglob("*.py"):
            if "results" in py.parts or "__pycache__" in py.parts:
                continue
            text = py.read_text(errors="ignore")
            hit = bool(stale_pat.search(text))
            if not hit:
                tree = ast.parse(text, filename=str(py))
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.ImportFrom)
                        and node.module == "cubecl_torch.testing"
                        and any(alias.name in moved for alias in node.names)
                    ):
                        hit = True
                        break
            if hit:
                stale_refs.append(str(py.relative_to(REPO)))
    assert not stale_refs, (
        f"Stale imports of moved harnesses via cubecl_torch.testing.*: {stale_refs}"
    )


def test_harness_paths_resolve_after_organization():
    """Key harness path constants (REPO/DATA/DIRECTORY) still point at live repo locations."""
    for mod_name in (
        "dispatch_benchmark",
        "equivalence",
        "extrema_timing",
        "fp8_probe",
        "host_overhead",
    ):
        mod = importlib.import_module(f"cubecl_torch.testing.harnesses.{mod_name}")
        assert mod.REPO == REPO, f"{mod_name}.REPO={mod.REPO} != {REPO}"

    for mod_name in (
        "extrema_reference",
        "float_arithmetic_reference",
        "integer_reference",
        "rounding_remainder_reference",
        "welford_reference",
    ):
        mod = importlib.import_module(f"cubecl_torch.testing.harnesses.{mod_name}")
        assert mod.DATA.parent == HERE / "data", (
            f"{mod_name}.DATA={mod.DATA} not under {HERE / 'data'}"
        )

    fused_ref = importlib.import_module(
        "cubecl_torch.testing.harnesses.fused_reduction_reference"
    )
    assert fused_ref.DIRECTORY == HERE / "data"

    trans_ref = importlib.import_module(
        "cubecl_torch.testing.harnesses.transcendental_reference"
    )
    assert trans_ref.DATA.parent == HERE / "results" / "transcendental-float-math"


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
    """scripts/test.py resolves every tier cleanly in dry-run/list mode without GPU
    and scopes cpu / gpu-core collection to explicit file paths."""
    runner = REPO / "scripts" / "test.py"
    assert runner.is_file()
    outputs = {}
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
        outputs[args[0]] = proc.stdout

    # Genuine collection isolation: cpu and gpu-core must pass explicit file paths
    # rather than collecting the entire cubecl_torch/testing directory.
    cpu_line = next(
        line for line in outputs["cpu"].splitlines() if "pytest: cpu tier:" in line
    )
    for name in conftest.CPU_TEST_FILES:
        assert f"cubecl_torch/testing/{name}" in cpu_line
    for name in conftest.GPU_CORE_TEST_FILES[:3]:
        assert f"cubecl_torch/testing/{name}" not in cpu_line
    assert not cpu_line.rstrip().endswith(" cubecl_torch/testing")

    core_line = next(
        line
        for line in outputs["gpu-core"].splitlines()
        if "pytest: gpu_core tier:" in line
    )
    for name in conftest.GPU_CORE_TEST_FILES:
        assert f"cubecl_torch/testing/{name}" in core_line
    for name in conftest.GPU_FULL_TEST_FILES[:3]:
        assert f"cubecl_torch/testing/{name}" not in core_line
    assert not core_line.rstrip().endswith(" cubecl_torch/testing")
