"""The CUDA toolkit kernels are compiled against: PyTorch's NVRTC and headers.

Shared by the descriptor compiler (``compiler/nvrtc.py``) and the runtime
bridge (``runtime/bridge.py``), so both compile with the same NVRTC library
and the same version-matched CUDA core, CCCL, and CRT headers.
"""

import fcntl
import os
import re
import shutil
import site
import sys
import threading
from functools import cache
from pathlib import Path

import torch

_CUDA_VERSION_RE = re.compile(r"^\s*#define\s+CUDA_VERSION\s+(\d+)\b", re.MULTILINE)
_REQUIRED_HEADER_FILES = (
    ("CUDA core header", Path("cuda.h")),
    ("CUDA CCCL barrier header", Path("cccl") / "cuda" / "barrier"),
    ("CUDA CCCL target header", Path("cccl") / "nv" / "target"),
    ("CUDA CRT WMMA header", Path("crt") / "mma.h"),
)
_INSTALL_HINT = (
    "Install version-matched CUDA 13.0 header packages into this environment "
    "(e.g. `python scripts/isolate_python.py --headers-only` or "
    "`uv pip install --no-deps nvidia-cuda-cccl==13.0.85 nvidia-cuda-crt==13.0.88`)."
)


@cache
def library_path():
    """The NVRTC library: ``CUBECL_TORCH_NVRTC``/``STAGE0_NVRTC`` or PyTorch's own."""
    path = os.environ.get("CUBECL_TORCH_NVRTC") or os.environ.get("STAGE0_NVRTC")
    if path:
        return path
    if torch.version.cuda is None:
        raise RuntimeError("CubeCL compilation requires a CUDA-enabled PyTorch")
    major = torch.version.cuda.split(".")[0]
    candidates = sorted(
        {
            str(p.resolve())
            for p in Path(torch.__file__).parent.parent.glob(
                f"nvidia/**/libnvrtc.so.{major}"
            )
        }
    )
    if len(candidates) != 1:
        raise RuntimeError("select the exact NVRTC library with CUBECL_TORCH_NVRTC")
    return candidates[0]


def _parse_major_minor(cuda_version: str) -> tuple[int, int]:
    parts = cuda_version.split(".")
    if len(parts) < 2:
        raise RuntimeError(
            f"cannot parse PyTorch CUDA version {cuda_version!r}; expected major.minor"
        )
    return int(parts[0]), int(parts[1])


def _read_cuda_header_version(cuda_h: Path) -> tuple[int, int, int]:
    """Return ``(raw_version, major, minor)`` parsed from ``cuda.h``."""
    text = cuda_h.read_text(encoding="utf-8", errors="ignore")
    match = _CUDA_VERSION_RE.search(text)
    if match is None:
        raise RuntimeError(
            f"CUDA header {cuda_h} does not define CUDA_VERSION; {_INSTALL_HINT}"
        )
    raw = int(match.group(1))
    return raw, raw // 1000, (raw % 1000) // 10


def validate_header_root(header_root: Path, expected_cuda: str | None = None) -> Path:
    """Validate that ``header_root/include`` has core, CCCL, and CRT headers
    matching ``expected_cuda`` (defaults to ``torch.version.cuda``)."""
    expected = expected_cuda if expected_cuda is not None else torch.version.cuda
    if expected is None:
        raise RuntimeError("CubeCL compilation requires a CUDA-enabled PyTorch")
    expected_major, expected_minor = _parse_major_minor(expected)

    include = header_root / "include"
    if not include.is_dir():
        raise RuntimeError(
            f"CUDA header root {header_root} is missing include/ directory ({include}). "
            f"{_INSTALL_HINT}"
        )

    missing = [
        f"{label} ({include / rel})"
        for label, rel in _REQUIRED_HEADER_FILES
        if not (include / rel).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"CUDA header root {header_root} is incomplete; missing: "
            + ", ".join(missing)
            + f". {_INSTALL_HINT}"
        )

    raw, major, minor = _read_cuda_header_version(include / "cuda.h")
    if (major, minor) != (expected_major, expected_minor):
        raise RuntimeError(
            f"CUDA header version mismatch at {include / 'cuda.h'}: found CUDA "
            f"{major}.{minor} (CUDA_VERSION={raw}), but PyTorch was built for CUDA "
            f"{expected_major}.{expected_minor}. {_INSTALL_HINT}"
        )
    return header_root


def _has_all_required_headers(header_root: Path) -> bool:
    include = header_root / "include"
    return all((include / rel).is_file() for _, rel in _REQUIRED_HEADER_FILES)


def _discover_nvidia_cu_roots(major: int) -> list[Path]:
    """Return candidate ``nvidia/cu{major}`` roots across PyTorch and site-packages."""
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        if path.is_dir():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(path)

    torch_site = Path(torch.__file__).parent.parent
    _add(torch_site / "nvidia" / f"cu{major}")
    for sp in site.getsitepackages():
        _add(Path(sp) / "nvidia" / f"cu{major}")
    for entry in sys.path:
        if entry:
            _add(Path(entry) / "nvidia" / f"cu{major}")
    return candidates


def _atomic_symlink(dst: Path, src: Path, is_dir: bool) -> None:
    """Atomically create or replace symlink ``dst -> src`` without racing readers."""
    if dst.is_symlink() and dst.resolve() == src:
        return
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    os.symlink(src, tmp, target_is_directory=is_dir)
    os.replace(tmp, dst)


def _merge_dir_entries(dst_dir: Path, src_dirs: list[Path]) -> None:
    """Merge ``src_dirs`` into ``dst_dir`` via symlinks, recursing when multiple
    roots contribute disjoint entries to the same subdirectory."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    by_name: dict[str, list[Path]] = {}
    for src_dir in src_dirs:
        if not src_dir.is_dir():
            continue
        for entry in sorted(src_dir.iterdir()):
            by_name.setdefault(entry.name, []).append(entry.resolve())

    # Remove stale entries not present in any source root.
    for existing in list(dst_dir.iterdir()):
        if existing.name.startswith("."):
            continue
        if existing.name not in by_name:
            if existing.is_symlink() or existing.is_file():
                existing.unlink()
            elif existing.is_dir():
                shutil.rmtree(existing)

    for name, sources in by_name.items():
        dst = dst_dir / name
        dir_sources = [s for s in sources if s.is_dir()]
        if len(dir_sources) > 1:
            # Multiple roots share this subdirectory name; merge recursively.
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            _merge_dir_entries(dst, dir_sources)
        else:
            src = sources[0]
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            _atomic_symlink(dst, src, is_dir=src.is_dir())


def _assemble_merged_root(target: Path, roots: list[Path]) -> Path:
    """Create or refresh a symlink-merged CUDA header root under ``target``
    under a cross-process file lock so parallel workers cannot race."""
    target.mkdir(parents=True, exist_ok=True)
    lock_path = target.parent / f".{target.name}.lock"
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            _merge_dir_entries(
                target / "include",
                [r / "include" for r in roots if (r / "include").is_dir()],
            )
            for root_dir in roots:
                lib_dir = root_dir / "lib"
                if lib_dir.is_dir():
                    _atomic_symlink(target / "lib", lib_dir.resolve(), is_dir=True)
                    break
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    return target


@cache
def root() -> Path:
    """The verified CUDA toolkit directory whose ``include/`` holds version-matched
    CUDA core, CCCL (``include/cccl``), and CRT (``include/crt/mma.h``) headers."""
    override = os.environ.get("CUBECL_TORCH_CUDA_HEADERS")
    if override:
        return validate_header_root(Path(override))

    if torch.version.cuda is None:
        raise RuntimeError("CubeCL compilation requires a CUDA-enabled PyTorch")
    major, _ = _parse_major_minor(torch.version.cuda)

    # Fast path 1: pre-assembled isolated venv header root (<prefix>/cuda-headers).
    prefix_merged = Path(sys.prefix) / "cuda-headers"
    if _has_all_required_headers(prefix_merged):
        return validate_header_root(prefix_merged)

    # Fast path 2: a single nvidia/cu{major} package root already holds everything.
    cu_roots = _discover_nvidia_cu_roots(major)
    for cu_root in cu_roots:
        if _has_all_required_headers(cu_root):
            return validate_header_root(cu_root)

    # Split namespace package case (isolated .venv): merge across discovered roots
    # into <sys.prefix>/cuda-headers if together they satisfy all required headers.
    if len(cu_roots) >= 2:
        has_all = all(
            any((r / "include" / rel).is_file() for r in cu_roots)
            for _, rel in _REQUIRED_HEADER_FILES
        )
        if has_all:
            merged = _assemble_merged_root(prefix_merged, cu_roots)
            return validate_header_root(merged)

    # Otherwise fail explicitly with the diagnostic for the base root.
    fallback = (
        cu_roots[0]
        if cu_roots
        else Path(torch.__file__).parent.parent / f"nvidia/cu{major}"
    )
    return validate_header_root(fallback)


def include_dirs() -> list[Path]:
    header_root = root()
    return [header_root / "include", header_root / "include" / "cccl"]
