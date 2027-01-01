"""Backend readiness, separate from compilation: never invokes a compiler.

Process-lifetime assumption: native builds (launcher, metadata library,
compiler binary, bridge shared library) and ecosystem source revisions are
assumed fixed for the lifetime of a Python process. Rebuilding native
components or modifying checked-in sources requires starting a fresh process;
calling :func:`clear_cache` only discards cached ``source.check()`` metadata
and does not reload already-loaded native shared libraries.
"""

import os
import threading

import torch

from cubecl_torch.compiler import build, source
from cubecl_torch.runtime import native

_ORIG_SOURCE_CHECK = source.check
_VERIFIED_SOURCE_KEYS: set[tuple[str, str, str, str]] = set()
_VERIFIED_LOCK = threading.Lock()


class CubeCLBackendUnavailable(RuntimeError):
    """Missing compiler/runtime dependency, distinct from unsupported semantics."""


def clear_cache() -> None:
    """Clear the per-process verified ``source.check()`` availability cache.

    Intended for tests and diagnostics only. Clearing this metadata forces
    ``source.check()`` to run again on the next ``check_available()`` call,
    but does **not** unload or reload native shared libraries already mapped
    into the process; rebuilding native artifacts or changing sources requires
    a fresh process.
    """
    with _VERIFIED_LOCK:
        _VERIFIED_SOURCE_KEYS.clear()


def check_available(device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise CubeCLBackendUnavailable("CubeCL backend requires available PyTorch CUDA")
    compiler = build.compiler_path()
    meta_lib = native.metadata_library_path()
    launcher = native.launcher_path()
    for path in (compiler, meta_lib, launcher):
        if not path.is_file():
            raise CubeCLBackendUnavailable(
                f"CubeCL native component missing: {path}; run cubecl_torch/native/build.sh"
            )
    try:
        # Loading binds every launch and metadata symbol: a stale or partial
        # build is unavailable here, not a late launch error.
        native.launcher()
        native.metadata_library()
    except (OSError, AttributeError) as error:
        raise CubeCLBackendUnavailable(
            f"CubeCL native component unusable: {error}; run cubecl_torch/native/build.sh"
        ) from error
    source_state_env = os.environ.get("CUBECL_TORCH_SOURCE_STATE", "")
    cache_key = (
        os.path.abspath(str(compiler)),
        os.path.abspath(str(meta_lib)),
        os.path.abspath(str(launcher)),
        os.path.abspath(source_state_env) if source_state_env else "",
    )
    use_cache = source.check is _ORIG_SOURCE_CHECK
    if use_cache:
        with _VERIFIED_LOCK:
            if cache_key in _VERIFIED_SOURCE_KEYS:
                return
    try:
        source.check()
    except source.SourceMismatch as error:
        raise CubeCLBackendUnavailable(
            f"CubeCL native build does not match its sources: {error}"
        ) from error
    if use_cache:
        with _VERIFIED_LOCK:
            _VERIFIED_SOURCE_KEYS.add(cache_key)
