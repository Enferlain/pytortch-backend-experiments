#!/usr/bin/env python3
"""Unified tiered test runner covering Python pytest, Rust crates, manifest, and sanitizer.

Examples::

    .venv/bin/python scripts/test.py list
    .venv/bin/python scripts/test.py cpu --lint
    .venv/bin/python scripts/test.py gpu-core
    .venv/bin/python scripts/test.py gpu-full
    .venv/bin/python scripts/test.py sanitizer --device 3080

GPU jobs always execute sequentially (never overlapping pytest and CUDA Rust
tests). ``CUDA_PATH`` and ``LD_LIBRARY_PATH`` for standalone CUDA Rust crates
are derived automatically from ``cubecl_torch.runtime.toolkit``.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cubecl_torch.testing.conftest import (  # noqa: E402
    CPU_TEST_FILES,
    GPU_CORE_TEST_FILES,
    GPU_FULL_TEST_FILES,
    VIRTUAL_ARCH_TEST_FILES,
)


@dataclass(frozen=True)
class Step:
    name: str
    cmd: tuple[str, ...]
    env_overrides: dict[str, str] | None = None
    needs_cuda_toolkit_env: bool = False


def _python() -> str:
    venv_py = REPO / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.is_file() else sys.executable


def _cuda_toolkit_env() -> dict[str, str]:
    from cubecl_torch.runtime import toolkit

    cuda_root = str(Path(toolkit.include_dirs()[0]).parent)
    lib_dir = str(Path(toolkit.library_path()).parent)
    existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
    ld = f"{lib_dir}:{existing_ld}" if existing_ld else lib_dir
    return {"CUDA_PATH": cuda_root, "LD_LIBRARY_PATH": ld}


def _lint_steps() -> list[Step]:
    return [
        Step("ruff format", ("ruff", "format", "--check", ".")),
        Step("ruff check", ("ruff", "check", ".")),
        Step(
            "cargo fmt (native)",
            (
                "cargo",
                "fmt",
                "--manifest-path",
                "cubecl_torch/native/Cargo.toml",
                "--check",
            ),
        ),
        Step(
            "cargo fmt (bridge)",
            (
                "cargo",
                "fmt",
                "--manifest-path",
                "cubecl_torch/native/bridge/Cargo.toml",
                "--check",
            ),
        ),
        Step(
            "cargo fmt (cubecl core crates)",
            (
                "cargo",
                "fmt",
                "--manifest-path",
                "sources/cubecl/Cargo.toml",
                "-p",
                "cubecl-common",
                "-p",
                "cubecl-runtime",
                "-p",
                "cubecl-server",
                "-p",
                "cubecl-cuda",
                "--check",
            ),
        ),
        Step(
            "cargo clippy (native)",
            (
                "cargo",
                "clippy",
                "--manifest-path",
                "cubecl_torch/native/Cargo.toml",
                "--all-targets",
                "--locked",
                "--",
                "-D",
                "warnings",
            ),
        ),
        Step(
            "cargo clippy (bridge)",
            (
                "cargo",
                "clippy",
                "--manifest-path",
                "cubecl_torch/native/bridge/Cargo.toml",
                "--all-targets",
                "--locked",
                "--",
                "-D",
                "warnings",
            ),
        ),
        Step(
            "cargo clippy (cubecl core libs)",
            (
                "cargo",
                "clippy",
                "--manifest-path",
                "sources/cubecl/Cargo.toml",
                "-p",
                "cubecl-common",
                "-p",
                "cubecl-runtime",
                "-p",
                "cubecl-server",
                "-p",
                "cubecl-cuda",
                "--lib",
                "--",
                "-D",
                "warnings",
            ),
        ),
    ]


def _rust_cpu_steps() -> list[Step]:
    return [
        Step(
            "rust: cubecl-torch-compiler",
            (
                "cargo",
                "test",
                "--manifest-path",
                "cubecl_torch/native/Cargo.toml",
                "--locked",
            ),
        ),
        Step(
            "rust: cubecl-common",
            (
                "cargo",
                "test",
                "--manifest-path",
                "sources/cubecl/Cargo.toml",
                "-p",
                "cubecl-common",
                "--lib",
            ),
        ),
        # cubecl-runtime and cubecl-server lib tests include cases that mutate
        # process-global cubecl_environment::environment::set_root(), racing
        # generation-sensitive tests under parallel threads.
        Step(
            "rust: cubecl-{runtime,server}",
            (
                "cargo",
                "test",
                "--manifest-path",
                "sources/cubecl/Cargo.toml",
                "-p",
                "cubecl-runtime",
                "-p",
                "cubecl-server",
                "--lib",
                "--",
                "--test-threads=1",
            ),
        ),
        # Pure-CPU select tests only: skip `launched` and `a_call_given_too_little_scratch_runs_another_routine`
        # because both boot wgpu TestRuntime (Mesa/Vulkan ICD segfaults on teardown under WSL2).
        Step(
            "rust: cubek-reduce select tests (CPU)",
            (
                "cargo",
                "test",
                "--manifest-path",
                "sources/cubek/Cargo.toml",
                "-p",
                "cubek-reduce",
                "--lib",
                "kernels::select::tests",
                "--",
                "--skip",
                "launched",
                "--skip",
                "a_call_given_too_little_scratch_runs_another_routine",
            ),
        ),
    ]


def _rust_gpu_steps() -> list[Step]:
    return [
        Step(
            "rust-gpu: cubecl-torch-bridge",
            (
                "cargo",
                "test",
                "--manifest-path",
                "cubecl_torch/native/bridge/Cargo.toml",
                "--locked",
                "--lib",
                "--",
                "--test-threads=1",
            ),
            needs_cuda_toolkit_env=True,
        ),
        Step(
            "rust-gpu: cubecl-cuda (bound_streams)",
            (
                "cargo",
                "test",
                "--manifest-path",
                "sources/cubecl/Cargo.toml",
                "-p",
                "cubecl-cuda",
                "--features",
                "cpp",
                "--test",
                "bound_streams",
                "--",
                "--test-threads=1",
            ),
            needs_cuda_toolkit_env=True,
        ),
        Step(
            "rust-gpu: cubecl-cuda (prepared_kernel)",
            (
                "cargo",
                "test",
                "--manifest-path",
                "sources/cubecl/Cargo.toml",
                "-p",
                "cubecl-cuda",
                "--features",
                "cpp",
                "--test",
                "prepared_kernel",
                "--",
                "--test-threads=1",
            ),
            needs_cuda_toolkit_env=True,
        ),
    ]


def _build_steps(args: argparse.Namespace) -> list[Step]:
    py = _python()
    steps: list[Step] = []

    if getattr(args, "lint", False):
        steps.extend(_lint_steps())

    if args.tier == "cpu":
        if not args.skip_python:
            cpu_paths = tuple(f"cubecl_torch/testing/{name}" for name in CPU_TEST_FILES)
            steps.append(
                Step(
                    "pytest: cpu tier",
                    (
                        py,
                        "-m",
                        "pytest",
                        "-q",
                        "-n",
                        str(args.workers),
                        "-m",
                        "cpu",
                        *cpu_paths,
                    ),
                )
            )
        if not args.skip_rust:
            steps.extend(_rust_cpu_steps())
        return steps

    if args.tier == "gpu-core":
        if not args.skip_python:
            gpu_core_paths = tuple(
                f"cubecl_torch/testing/{name}" for name in GPU_CORE_TEST_FILES
            )
            steps.append(
                Step(
                    "pytest: gpu_core tier",
                    (
                        py,
                        "-m",
                        "pytest",
                        "-q",
                        "-n",
                        str(args.workers),
                        "-m",
                        "gpu_core and not gpu_traps and not slow",
                        *gpu_core_paths,
                    ),
                    env_overrides={"PYTHON_GIL": "0"},
                )
            )
        if not args.skip_rust:
            steps.extend(_rust_gpu_steps())
        return steps

    if args.tier == "gpu-full":
        if not args.skip_python:
            env = {"PYTHON_GIL": "0"}
            if args.gpu_traps:
                env["CUBECL_TORCH_GPU_TRAPS"] = "1"
            if args.slow:
                env["CUBECL_TORCH_SLOW"] = "1"
            steps.append(
                Step(
                    "pytest: full suite",
                    (
                        py,
                        "-m",
                        "pytest",
                        "-q",
                        "-n",
                        str(args.workers),
                        "cubecl_torch/testing",
                    ),
                    env_overrides=env,
                )
            )
        if not args.skip_rust:
            steps.extend(_rust_cpu_steps())
            steps.extend(_rust_gpu_steps())
        if not args.skip_manifest:
            steps.append(
                Step(
                    "manifest_check",
                    (
                        py,
                        "-m",
                        "cubecl_torch.testing.manifest_check",
                        "check",
                        "--jobs",
                        "6",
                    ),
                )
            )
        return steps

    if args.tier == "sanitizer":
        return []

    raise ValueError(f"Unknown tier: {args.tier}")


def _cmd_list() -> int:
    print("Pytest tiers (cubecl_torch/testing/conftest.py):")
    print(f"  cpu         : {len(CPU_TEST_FILES):2d} files (-m cpu)")
    print(
        f"  gpu_core    : {len(GPU_CORE_TEST_FILES):2d} files (-m gpu_core; shared with scripts/cloud_qualify.py)"
    )
    print(f"  gpu_full    : {len(GPU_FULL_TEST_FILES):2d} files (-m gpu_full)")
    print(f"  virtual_arch: {len(VIRTUAL_ARCH_TEST_FILES):2d} files (-m virtual_arch)")
    print(
        f"  total       : {len(CPU_TEST_FILES) + len(GPU_CORE_TEST_FILES) + len(GPU_FULL_TEST_FILES):2d} test_*.py files"
    )
    print("\nRust suites wired into scripts/test.py:")
    for label, steps in (
        ("cpu", _rust_cpu_steps()),
        ("gpu", _rust_gpu_steps()),
    ):
        for s in steps:
            print(f"  [{label}] {s.name}: {shlex.join(s.cmd)}")
    return 0


def _run_sanitizer(args: argparse.Namespace) -> int:
    import importlib.util

    py = _python()
    sanitizer_bin = (
        args.sanitizer_bin or shutil.which("compute-sanitizer") or "compute-sanitizer"
    )
    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    if args.dry_run:
        print(
            f"DRY-RUN [1/{len(tools) + 1}] sanitizer warmup: "
            f"{shlex.join((py, '<tmp>/sanitizer_probe.py', args.device))}"
        )
        for idx, tool in enumerate(tools, 2):
            cmd = (
                sanitizer_bin,
                "--tool",
                tool,
                "--error-exitcode",
                "1",
                py,
                "<tmp>/sanitizer_probe.py",
                args.device,
            )
            print(
                f"DRY-RUN [{idx}/{len(tools) + 1}] compute-sanitizer ({tool}): "
                f"{shlex.join(cmd)}"
            )
        return 0

    spec = importlib.util.spec_from_file_location(
        "cloud_qualify", REPO / "scripts" / "cloud_qualify.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory(prefix="cubecl_sanitizer_") as tmp_dir:
        tmp = Path(tmp_dir)
        probe_path = tmp / "sanitizer_probe.py"
        probe_path.write_text(mod.SANITIZER_PROBE_CODE)
        base_env = {
            "PYTHON_GIL": "0",
            "CUBECL_TORCH_CACHE_DIR": str(tmp / "cubecl_cache"),
            "TORCHINDUCTOR_CACHE_DIR": str(tmp / "inductor_cache"),
        }
        steps = [
            Step(
                "sanitizer warmup (outside compute-sanitizer)",
                (py, str(probe_path), args.device),
                env_overrides=base_env,
            )
        ]
        for tool in tools:
            steps.append(
                Step(
                    f"compute-sanitizer ({tool})",
                    (
                        sanitizer_bin,
                        "--tool",
                        tool,
                        "--error-exitcode",
                        "1",
                        py,
                        str(probe_path),
                        args.device,
                    ),
                    env_overrides=base_env,
                )
            )
        return _run_steps(steps, dry_run=False)


def _preflight_source_state(tier: str, *, dry_run: bool) -> int:
    if dry_run or tier not in ("gpu-core", "gpu-full", "sanitizer"):
        return 0
    from cubecl_torch.compiler import source

    try:
        source.check()
    except source.SourceMismatch as exc:
        print(
            f"PRE-FLIGHT FAIL ({tier}): {exc}\n"
            "Refresh target/source-state.json with: ./cubecl_torch/native/build.sh",
            file=sys.stderr,
        )
        return 2
    return 0


def _run_steps(steps: list[Step], *, dry_run: bool) -> int:
    toolkit_env: dict[str, str] | None = None
    total_start = time.monotonic()
    for idx, step in enumerate(steps, 1):
        prefix = f"[{idx}/{len(steps)}] {step.name}"
        if dry_run:
            note = (
                " (+toolkit CUDA_PATH/LD_LIBRARY_PATH)"
                if step.needs_cuda_toolkit_env
                else ""
            )
            print(f"DRY-RUN {prefix}: {shlex.join(step.cmd)}{note}")
            continue
        env = os.environ.copy()
        if step.env_overrides:
            env.update(step.env_overrides)
        if step.needs_cuda_toolkit_env:
            if toolkit_env is None:
                toolkit_env = _cuda_toolkit_env()
            env.update(toolkit_env)
        print(f"==> {prefix}", flush=True)
        t0 = time.monotonic()
        proc = subprocess.run(step.cmd, cwd=REPO, env=env, check=False)
        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            print(
                f"FAIL {prefix} (exit {proc.returncode}, {elapsed:.1f}s)",
                file=sys.stderr,
                flush=True,
            )
            return proc.returncode
        print(f"PASS {prefix} ({elapsed:.1f}s)", flush=True)
    if not dry_run:
        print(
            f"\nAll {len(steps)} step(s) passed in {time.monotonic() - total_start:.1f}s."
        )
    return 0


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--dry-run", action="store_true", help="Print planned commands without running."
    )
    p.add_argument("--skip-python", action="store_true", help="Skip pytest step.")
    p.add_argument("--skip-rust", action="store_true", help="Skip cargo test steps.")
    p.add_argument(
        "-n",
        "--workers",
        type=int,
        default=4,
        help="pytest-xdist worker count (default: 4).",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified tiered test runner for cubecl_torch (Python + Rust + Compute Sanitizer)."
    )
    sub = parser.add_subparsers(dest="tier", required=True)

    sub.add_parser("list", help="Show pytest tiers and wired Rust suites.")

    p_cpu = sub.add_parser("cpu", help="Fast CPU-only pytest + Rust CPU tests.")
    _add_common_flags(p_cpu)
    p_cpu.add_argument(
        "--lint", action="store_true", help="Run ruff + cargo fmt/clippy first."
    )

    p_core = sub.add_parser(
        "gpu-core", help="Core GPU pytest tier + bridge/cubecl-cuda Rust GPU tests."
    )
    _add_common_flags(p_core)
    p_core.add_argument(
        "--lint", action="store_true", help="Run ruff + cargo fmt/clippy first."
    )

    p_full = sub.add_parser(
        "gpu-full", help="Full pytest suite + all Rust tests + manifest_check."
    )
    _add_common_flags(p_full)
    p_full.add_argument(
        "--lint", action="store_true", help="Run ruff + cargo fmt/clippy first."
    )
    p_full.add_argument(
        "--gpu-traps",
        action="store_true",
        help="Include CUBECL_TORCH_GPU_TRAPS=1 tests.",
    )
    p_full.add_argument(
        "--slow", action="store_true", help="Include CUBECL_TORCH_SLOW=1 tests."
    )
    p_full.add_argument(
        "--skip-manifest", action="store_true", help="Skip manifest_check."
    )

    p_san = sub.add_parser(
        "sanitizer", help="Run local compute-sanitizer smoke probe (without CUPTI)."
    )
    p_san.add_argument(
        "--dry-run", action="store_true", help="Print planned commands without running."
    )
    p_san.add_argument(
        "--device", default="3080", help="GPU name substring or cuda:N (default: 3080)."
    )
    p_san.add_argument(
        "--tools",
        default="memcheck,synccheck",
        help="Comma-separated compute-sanitizer tools (default: memcheck,synccheck).",
    )
    p_san.add_argument(
        "--sanitizer-bin",
        default=None,
        help="Override path to compute-sanitizer binary.",
    )

    args = parser.parse_args(argv)
    if args.tier == "list":
        return _cmd_list()
    preflight = _preflight_source_state(args.tier, dry_run=args.dry_run)
    if preflight != 0:
        return preflight
    if args.tier == "sanitizer":
        return _run_sanitizer(args)
    steps = _build_steps(args)
    return _run_steps(steps, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
