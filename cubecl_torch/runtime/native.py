"""ctypes bindings for the native launcher and the CubeCL metadata library.

Both are built by ``cubecl_torch/native/build.sh``. The launcher loads PTX into
the current CUDA context and enqueues on a caller-supplied stream; the metadata
library serialises CubeCL ``InfoBuilder`` words. Neither generates code.
"""

import ctypes as C
import json
import os
import sys
import threading
from functools import cache
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1] / "native"
# Where build.sh records the sources' state its binaries were built from
# (``compiler.source.record``).
SOURCE_STATE = NATIVE / "target" / "source-state.json"
_LOCK = threading.Lock()


class NativeUnavailable(RuntimeError):
    """A native library is missing; run cubecl_torch/native/build.sh."""


def _shared(name):
    if sys.platform == "win32":
        return f"{name}.dll"
    return f"lib{name}.dylib" if sys.platform == "darwin" else f"lib{name}.so"


def launcher_path():
    return Path(
        os.environ.get(
            "CUBECL_TORCH_LAUNCHER", NATIVE / _shared("cubecl_torch_launcher")
        )
    )


def metadata_library_path():
    return Path(
        os.environ.get(
            "CUBECL_TORCH_METADATA_LIB",
            NATIVE / "target" / "release" / _shared("cubecl_torch_compiler"),
        )
    )


def _require(path):
    if not path.is_file():
        raise NativeUnavailable(f"missing {path}; run cubecl_torch/native/build.sh")
    return path


def source_state_path():
    return Path(os.environ.get("CUBECL_TORCH_SOURCE_STATE", SOURCE_STATE))


def source_state(path=None):
    """The sources' state the native build recorded: ``{name: {"upstream",
    "tree", "changes"}}`` for ``sources/cubecl`` and ``sources/cubek``."""
    return _read_state(Path(path or source_state_path()))


@cache
def _read_state(path):
    if not path.is_file():
        raise NativeUnavailable(f"missing {path}; run cubecl_torch/native/build.sh")
    return json.loads(path.read_text())


@cache
def launcher():
    with _LOCK:
        lib = C.CDLL(str(_require(launcher_path())))
        lib.cuda_ptx_load.argtypes = [
            C.c_char_p,
            C.c_char_p,
            C.POINTER(C.c_void_p),
            C.c_void_p,
            C.c_size_t,
        ]
        lib.cuda_ptx_load.restype = C.c_int
        lib.cuda_ptx_launch.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_uint64),
            C.c_size_t,
            C.c_uint64,
            C.POINTER(C.c_uint),
            C.c_uint,
            C.c_uint,
            C.c_void_p,
            C.c_void_p,
            C.c_size_t,
        ]
        lib.cuda_ptx_launch.restype = C.c_int
        lib.cuda_ptx_write_words.argtypes = [
            C.c_uint64,
            C.POINTER(C.c_uint64),
            C.c_size_t,
            C.c_void_p,
            C.c_void_p,
            C.c_size_t,
        ]
        lib.cuda_ptx_write_words.restype = C.c_int
        lib.cuda_ptx_resources.argtypes = [
            C.c_void_p,
            C.c_uint,
            C.c_uint,
            C.POINTER(C.c_int),
            C.c_void_p,
            C.c_size_t,
        ]
        lib.cuda_ptx_resources.restype = C.c_int
        lib.cuda_ptx_kernel_attributes.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_int),
            C.c_void_p,
            C.c_size_t,
        ]
        lib.cuda_ptx_kernel_attributes.restype = C.c_int
        lib.cuda_ptx_kernel_launches.argtypes = []
        lib.cuda_ptx_kernel_launches.restype = C.c_uint64
        return lib


@cache
def metadata_library():
    with _LOCK:
        lib = C.CDLL(str(_require(metadata_library_path())))
        lib.cubecl_torch_metadata.argtypes = [
            C.POINTER(C.c_uint64),
            C.c_size_t,
            C.POINTER(C.c_int64),
            C.c_size_t,
            C.POINTER(C.c_uint64),
            C.c_size_t,
        ]
        lib.cubecl_torch_metadata.restype = C.c_size_t
        lib.cubecl_torch_dtype_facts_json.argtypes = [C.c_void_p, C.c_size_t]
        lib.cubecl_torch_dtype_facts_json.restype = C.c_size_t
        return lib


def dtype_facts():
    """Return the authoritative Rust static dtype-fact table as a list of dicts.

    Pure CPU read-only query against the metadata library (``libcubecl_torch_compiler``);
    does not load the CUDA bridge, NVRTC, or initialize a CUDA context.
    """
    lib = metadata_library()
    size = lib.cubecl_torch_dtype_facts_json(None, 0)
    if not size:
        raise RuntimeError("metadata library failed to serialize dtype facts")
    buf = (C.c_char * size)()
    if lib.cubecl_torch_dtype_facts_json(buf, size) != size:
        raise RuntimeError("metadata library dtype facts size changed")
    return json.loads(bytes(buf).decode("utf-8"))


def metadata_words_array(lengths, scalars):
    """CubeCL InfoBuilder words as a contiguous ctypes ``c_uint64`` array."""
    lib = metadata_library()
    ns = (C.c_uint64 * len(lengths))(*lengths)
    ss = (C.c_int64 * len(scalars))(*scalars)
    count = lib.cubecl_torch_metadata(ns, len(ns), ss, len(ss), None, 0)
    if not count:
        raise ValueError("CubeCL metadata serialisation rejected its arguments")
    words = (C.c_uint64 * count)()
    if lib.cubecl_torch_metadata(ns, len(ns), ss, len(ss), words, count) != count:
        raise RuntimeError("metadata serialization failed")
    return words


def metadata_words(lengths, scalars):
    """CubeCL InfoBuilder words: signed scalars, then per-buffer lengths."""
    return list(metadata_words_array(lengths, scalars))
