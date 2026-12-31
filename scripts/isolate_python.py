"""Expose an existing PyTorch installation in a separate venv without Triton.

Usage:
    uv venv .venv --python 3.14t
    python scripts/isolate_python.py /path/to/existing/site-packages

No packages in the source environment are changed. The symlinks are local setup
stored inside ``.venv/python-deps`` (gitignored). Version-matched CUDA 13.0
CCCL and CRT header wheels (``nvidia-cuda-cccl==13.0.85`` and
``nvidia-cuda-crt==13.0.88``) are also installed into ``.venv`` and merged into
``.venv/cuda-headers/include`` so NVRTC compiles staged CubeK kernels cleanly.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

CUDA_HEADER_PACKAGES = (
    "nvidia-cuda-cccl==13.0.85",
    "nvidia-cuda-crt==13.0.88",
)


def _merge_dir_entries(dst_dir: Path, src_dirs: list[Path]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    by_name: dict[str, list[Path]] = {}
    for src_dir in src_dirs:
        if not src_dir.is_dir():
            continue
        for entry in sorted(src_dir.iterdir()):
            by_name.setdefault(entry.name, []).append(entry.resolve())
    for name, sources in by_name.items():
        dst = dst_dir / name
        dir_sources = [s for s in sources if s.is_dir()]
        if len(dir_sources) > 1:
            _merge_dir_entries(dst, dir_sources)
        else:
            src = sources[0]
            dst.symlink_to(src, target_is_directory=src.is_dir())


def merge_cuda_headers(venv: Path, base_root: Path, extra_roots: list[Path]) -> Path:
    """Build ``<venv>/cuda-headers`` merging PyTorch's CUDA headers with CCCL/CRT."""
    merged = venv / "cuda-headers"
    merged_include = merged / "include"
    if merged_include.exists() or merged_include.is_symlink():
        if merged_include.is_symlink() or merged_include.is_file():
            merged_include.unlink()
        else:
            shutil.rmtree(merged_include)
    _merge_dir_entries(
        merged_include,
        [r / "include" for r in [base_root, *extra_roots] if (r / "include").is_dir()],
    )
    base_lib = base_root / "lib"
    merged_lib = merged / "lib"
    if base_lib.is_dir() and not (merged_lib.exists() or merged_lib.is_symlink()):
        merged_lib.symlink_to(base_lib.resolve(), target_is_directory=True)
    return merged


def install_cuda_headers(venv: Path, site_packages: Path, deps_dir: Path) -> Path:
    """Install version-matched CUDA 13.0 CCCL/CRT headers into ``venv`` and merge."""
    venv_python = venv / "bin" / "python"
    uv = shutil.which("uv")
    if uv is not None:
        cmd = [
            uv,
            "pip",
            "install",
            "--python",
            str(venv_python),
            "--no-deps",
            *CUDA_HEADER_PACKAGES,
        ]
    else:
        cmd = [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--no-deps",
            *CUDA_HEADER_PACKAGES,
        ]
    subprocess.run(cmd, check=True)
    return merge_cuda_headers(
        venv,
        deps_dir / "nvidia" / "cu13",
        [site_packages / "nvidia" / "cu13"],
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "src",
        nargs="?",
        help="Path to the source environment's site-packages directory.",
    )
    parser.add_argument(
        "--headers-only",
        action="store_true",
        help="Only install/merge the CUDA 13.0 CCCL and CRT headers in .venv.",
    )
    parser.add_argument(
        "--skip-cuda-headers",
        action="store_true",
        help="Skip installing CUDA 13.0 CCCL/CRT headers.",
    )
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    venv = root / ".venv"
    dst = venv / "python-deps"
    sites = list((venv / "lib").glob("python*/site-packages"))
    if len(sites) != 1:
        raise RuntimeError(
            "create the isolated .venv first (uv venv .venv --python 3.14t)"
        )
    site_packages = sites[0]

    if not args.headers_only:
        if not args.src:
            parser.error("src site-packages path is required unless --headers-only")
        src = Path(args.src).resolve()
        dst.mkdir(parents=True, exist_ok=True)
        for p in src.iterdir():
            if (
                p.name.startswith("triton")
                or p.name.endswith(".pth")
                or p.name == "__pycache__"
            ):
                continue
            target = dst / p.name
            if target.is_symlink():
                if target.resolve() != p:
                    raise RuntimeError(
                        f"existing link points at a different environment: {target}"
                    )
            elif target.exists():
                raise RuntimeError(f"refusing to overwrite {target}")
            else:
                target.symlink_to(p, target_is_directory=p.is_dir())
        (site_packages / "cubecl-deps.pth").write_text(str(dst) + "\n")

    if not args.skip_cuda_headers:
        install_cuda_headers(venv, site_packages, dst)


if __name__ == "__main__":
    main()
