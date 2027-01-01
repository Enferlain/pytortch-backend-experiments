"""Native ctypes bridge loader, CUDA stream/allocator/observer plumbing, and FFI marshaling."""

import ctypes as C
import json
import os
import re
import sys
import threading
from pathlib import Path

import torch

from cubecl_torch.runtime import dtypes, fast_dispatch, native, toolkit, validation


def _bridge_pkg():
    return sys.modules["cubecl_torch.runtime.bridge"]


class BridgeError(RuntimeError):
    """The bridge refused or failed a call."""


# Whether launches record their tensors on the launch stream unless the call
# says otherwise (aligned with runtime/launch.py via runtime/validation.py).
RECORD_STREAM = validation.RECORD_STREAM

# CubeK vectorizes by shape and strides alone, so each stored operand address
# must be aligned to its widest vector.
ALIGNMENT = 16

# Pre-enqueue stale-handle return code from ``bridge_launch_prepared``
# (matches ``BRIDGE_ERR_STALE_HANDLE`` in ``native/bridge/src/lib.rs``).
STALE_HANDLE_ERROR = 2

# 4 GiB CubeCL narrow-binding ceiling (``NarrowBindings::MAX_BYTES``).
_NARROW_MAX_BYTES = 1 << 32


def library_path():
    return Path(
        os.environ.get(
            "CUBECL_TORCH_BRIDGE",
            native.NATIVE
            / "bridge"
            / "target"
            / "release"
            / native._shared("cubecl_torch_bridge"),
        )
    )


_ALLOCATE = C.CFUNCTYPE(C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint32)
_FREE = C.CFUNCTYPE(None, C.c_uint64, C.c_uint64, C.c_uint32)
_COMPILED = C.CFUNCTYPE(
    None, C.c_char_p, C.POINTER(C.c_uint8), C.c_size_t, C.POINTER(C.c_uint8), C.c_size_t
)


def _in_cudagraph_tree_warmup(device):
    """True if Inductor's cudagraph_trees currently routes this thread's
    allocations to a graph-private memory pool during non-capturing warmup."""
    cgt = sys.modules.get("torch._inductor.cudagraph_trees")
    if cgt is None:
        return False
    get_mgr = getattr(cgt, "get_manager", None)
    if get_mgr is None:
        return False
    try:
        mgr = get_mgr(int(device), create_if_none_exists=False)
    except Exception:  # noqa: BLE001
        return False
    return mgr is not None and getattr(mgr, "active_warmup_function", None) is not None


def _alloc_default_pool(size, device, stream):
    """Allocate via PyTorch's default CUDA pool on a neutral thread so
    CubeCL's stream-lifetime metadata pages never leak into cudagraph_trees'
    thread-local memory pool during warmup."""
    result = [0]

    def _worker():
        try:
            result[0] = torch.cuda.caching_allocator_alloc(size, device, stream)
        except (torch.OutOfMemoryError, RuntimeError):
            result[0] = 0

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    th.join()
    return result[0]


def _device_capturing(device):
    with torch.cuda.device(int(device)):
        return bool(torch.cuda.is_current_stream_capturing())


def _allocate(size, stream, device):
    try:
        if not _device_capturing(device) and _in_cudagraph_tree_warmup(device):
            return _alloc_default_pool(size, device, stream)
        return torch.cuda.caching_allocator_alloc(size, device, stream)
    except (torch.OutOfMemoryError, RuntimeError):  # CubeCL sees no memory.
        return 0


def _free(ptr, stream, device):
    torch.cuda.caching_allocator_delete(ptr)


# Kept for the life of the process: the library holds these pointers.
_CALLBACKS = (_ALLOCATE(_allocate), _FREE(_free))
_LOCK = threading.Lock()
# Every kernel compiled for a device since its first launch, by its CUDA entry
# name (CubeCL names it after a hash of the kernel's id): ``(device, entry) ->
# (source, ptx)``. Filled by the one observer installed per device, which also
# calls the observers ``set_observer`` adds.
_KERNELS = {}
_ADDED_OBSERVERS = {}
_OBSERVED_DEVICES = set()
_OBSERVED_DEVICES_SNAP = frozenset()
_OBSERVER_LOCK = threading.Lock()
_ENTRY = re.compile(rb"\.entry\s+([A-Za-z_][A-Za-z0-9_$]*)")

_MAX_STREAM_CACHE = 64
_TLS = threading.local()
_U64_TYPES = tuple(C.c_uint64 * i for i in range(33))
_I64_TYPES = tuple(C.c_int64 * i for i in range(33))
_NULL_I64_PTR = C.POINTER(C.c_int64)()
_DTYPE_INFO = dtypes.DTYPE_INFO


_LIBRARY = None


def library():
    """The loaded library, set up once: concurrent first calls wait for it."""
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    with _LOCK:
        if _LIBRARY is None:
            _LIBRARY = _load()
        return _LIBRARY


def _load():
    path = library_path()
    if not path.is_file():
        raise native.NativeUnavailable(
            f"missing {path}; run cubecl_torch/native/build.sh"
        )
    # CubeCL reads the headers from CUDA_PATH, and its NVRTC loader finds the
    # library already loaded under its soname: both are PyTorch's.
    root = str(toolkit.root())
    if os.environ.setdefault("CUDA_PATH", root) != root:
        raise BridgeError(
            f"CUDA_PATH is {os.environ['CUDA_PATH']}; bridged kernels compile with the "
            f"headers of PyTorch's NVRTC ({root}): unset it or set it to that"
        )
    C.CDLL(toolkit.library_path(), mode=C.RTLD_GLOBAL)
    lib = C.CDLL(str(path))
    lib.bridge_last_error.restype = C.c_char_p
    lib.bridge_free_string.argtypes = [C.c_void_p]
    lib.bridge_set_allocator.argtypes = [_ALLOCATE, _FREE]
    lib.bridge_init.argtypes = [C.c_uint32]
    lib.bridge_set_observer.argtypes = [C.c_uint32, _COMPILED]
    lib.bridge_test_add_one.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
    ]
    lib.bridge_reduce_candidates.argtypes = [
        C.c_uint32,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.c_uint32,
        C.c_char_p,
        C.c_char_p,
        C.c_char_p,
        C.c_int32,
        C.POINTER(C.c_void_p),
    ]
    lib.bridge_fused_reduce_candidates.argtypes = [
        C.c_uint32,
        C.c_char_p,
        C.c_char_p,
        C.POINTER(C.c_void_p),
    ]
    lib.bridge_reduce_launch.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.c_uint32,
        C.c_char_p,
        C.c_char_p,
        C.c_char_p,
        C.c_char_p,
        *(C.c_uint64,) * 6,
        *(C.c_int32,) * 3,
    ]
    lib.bridge_fused_reduce.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_char_p,
        C.c_char_p,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.c_char_p,
        *(C.c_uint64,) * 6,
        *(C.c_int32,) * 2,
    ]
    lib.bridge_composed_reduce_candidates.argtypes = [
        C.c_uint32,
        C.c_char_p,
        C.c_char_p,
        C.POINTER(C.c_int64),
        C.c_uint32,
        C.POINTER(C.c_void_p),
    ]
    lib.bridge_composed_reduce_launch.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_char_p,
        C.c_char_p,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.POINTER(C.c_int64),
        C.c_uint32,
        C.c_char_p,
        *(C.c_int32,) * 3,
    ]
    lib.bridge_composed_reduce_select.argtypes = [
        C.c_uint32,
        C.c_char_p,
        C.c_char_p,
        C.POINTER(C.c_int64),
        C.c_uint32,
        C.POINTER(C.c_void_p),
    ]
    lib.bridge_prepare_reduce.argtypes = [
        C.c_uint32,
        C.c_uint64,
        *(C.c_uint64,) * 4,
        *(C.POINTER(C.c_uint64),) * 4,
        C.c_uint32,
        C.c_uint32,
        *(C.c_char_p,) * 4,
        *(C.c_uint64,) * 6,
        *(C.c_int32,) * 3,
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_prepare_fused_reduce.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_char_p,
        C.c_char_p,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.c_char_p,
        *(C.c_uint64,) * 6,
        *(C.c_int32,) * 2,
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_prepare_composed_reduce.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_char_p,
        C.c_char_p,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.POINTER(C.c_int64),
        C.c_uint32,
        C.c_char_p,
        *(C.c_int32,) * 3,
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_launch_prepared.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.POINTER(C.c_int64),
        C.c_uint32,
        *(C.c_uint64,) * 6,
    ]
    lib.bridge_release_prepared.argtypes = [C.c_uint32, C.c_uint64]
    lib.bridge_prepared_count.argtypes = [C.c_uint32]
    lib.bridge_prepared_count.restype = C.c_int64
    lib.bridge_scan_workspace_words.argtypes = [
        C.c_uint32,
        C.c_char_p,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_scan_launch.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_char_p,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.POINTER(C.c_int64),
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        *(C.c_int32,) * 3,
    ]
    lib.bridge_prepare_scan.argtypes = [
        C.c_uint32,
        C.c_char_p,
        C.c_uint64,
        C.c_uint64,
        *(C.c_int32,) * 3,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_launch_prepared_scan.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.POINTER(C.c_int64),
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
    ]
    lib.bridge_sort_check.argtypes = [
        C.c_uint32,
        C.c_char_p,
        C.c_uint64,
        C.c_uint64,
    ]
    lib.bridge_sort_launch.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_char_p,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.POINTER(C.c_int64),
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        *(C.c_int32,) * 3,
    ]
    lib.bridge_prepare_sort.argtypes = [
        C.c_uint32,
        C.c_char_p,
        C.c_uint64,
        C.c_uint64,
        *(C.c_int32,) * 3,
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_launch_prepared_sort.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.POINTER(C.c_int64),
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
    ]
    lib.bridge_matmul_candidates.argtypes = [
        C.c_uint32,
        *(C.POINTER(C.c_uint64),) * 4,
        C.c_uint32,
        *(C.c_char_p,) * 4,
        C.c_int32,
        C.c_int32,
        C.c_uint32,
        C.POINTER(C.c_void_p),
    ]
    lib.bridge_prepare_matmul.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        *(C.c_char_p,) * 3,
        C.c_int32,
        C.c_char_p,
        *(C.c_uint64,) * 4,
        *(C.c_int32,) * 2,
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_prepare_fused_matmul.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        *(C.c_char_p,) * 3,
        C.c_int32,
        C.c_char_p,
        C.c_char_p,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        C.c_char_p,
        *(C.c_uint64,) * 4,
        *(C.c_int32,) * 2,
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_launch_prepared_matmul.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        *(C.c_uint64,) * 6,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        *(C.c_uint64,) * 4,
    ]
    lib.bridge_conv_candidates.argtypes = [
        C.c_uint32,
        C.c_uint32,
        *(C.POINTER(C.c_uint64),) * 6,
        *(C.c_uint32,) * 6,
        *(C.c_char_p,) * 4,
        *(C.c_int32,) * 3,
        C.c_uint32,
        C.POINTER(C.c_void_p),
    ]
    lib.bridge_prepare_conv.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        *(C.c_uint32,) * 6,
        *(C.c_char_p,) * 3,
        C.c_int32,
        C.c_char_p,
        *(C.c_int32,) * 2,
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_prepare_fused_conv.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint64,
        C.c_uint64,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        *(C.c_uint32,) * 6,
        *(C.c_char_p,) * 3,
        C.c_int32,
        C.c_char_p,
        C.c_char_p,
        C.c_char_p,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
        *(C.c_int32,) * 2,
        C.POINTER(C.c_uint64),
    ]
    lib.bridge_launch_prepared_conv.argtypes = [
        C.c_uint32,
        C.c_uint64,
        C.c_uint64,
        *(C.c_uint64,) * 8,
        C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64),
        C.c_uint32,
    ]
    _check(lib, lib.bridge_set_allocator(*_CALLBACKS))
    return lib


def _check(lib, code):
    if code:
        raise BridgeError(lib.bridge_last_error().decode(errors="replace"))


def _stream(device):
    """The current stream of ``device``: its handle and ``torch.cuda.Stream``,
    cached per thread so concurrent launches never contend on a global dict."""
    streamdata = torch._C._cuda_getCurrentStream(device)
    cache = getattr(_TLS, "stream_cache", None)
    if cache is None:
        cache = {}
        _TLS.stream_cache = cache
    stream = cache.get(streamdata)
    if stream is None:
        stream_id, index, device_type = streamdata
        if stream_id and not stream_id & 1:
            # c10 gives external streams their cudaStream_t as id (low bit clear).
            raise BridgeError(
                "the bridge runs only on PyTorch's own streams, not external ones"
            )
        if len(cache) >= _MAX_STREAM_CACHE:
            cache.clear()
        stream = torch.cuda.Stream(
            stream_id=stream_id, device_index=index, device_type=device_type
        )
        cache[streamdata] = stream
    return stream


_LAUNCH_COUNTER = validation.ShardedCounter()


def launch_count():
    """Process-wide count of successful bridged CubeK kernel launches."""
    return _LAUNCH_COUNTER.value + fast_dispatch.bridge_launch_count()


def _stream_is_capturing(stream):
    """Whether ``stream.device``'s current stream is capturing without creating a
    Python context manager on the common same-device path."""
    dev_idx = stream.device.index
    prev = torch._C._cuda_getDevice()
    if prev != dev_idx:
        torch._C._cuda_setDevice(dev_idx)
        try:
            return torch._C._cuda_isCurrentStreamCapturing()
        finally:
            torch._C._cuda_maybeExchangeDevice(prev)
    return torch._C._cuda_isCurrentStreamCapturing()


def _launch(code, lib, stream, tensors, record_stream):
    """Raises the bridge's error for a failed call and, if ``record_stream``
    (``None``: ``RECORD_STREAM``), records the tensors on the stream the call
    ran on (skipped during CUDA graph capture, where capture-pool tensors are
    graph-owned and external storage lifetime is managed by the caller/Inductor)."""
    # Recorded whether or not the call failed: a launch that failed its check
    # may still have been enqueued. Never let a sticky CUDA error mask BridgeError.
    if _bridge_pkg().RECORD_STREAM if record_stream is None else record_stream:
        try:
            capturing = _stream_is_capturing(stream)
        except RuntimeError:
            capturing = bool(code)
        if not capturing:
            for tensor in tensors:
                if tensor is not None:
                    tensor.record_stream(stream)
    if code:
        raise BridgeError(lib.bridge_last_error().decode(errors="replace"))
    _LAUNCH_COUNTER.inc()


def _device(*tensors):
    """The CUDA device index all ``tensors`` are on."""
    device = tensors[0].get_device()
    if device < 0 or any(t.get_device() != device for t in tensors[1:]):
        raise BridgeError("bridged launches take CUDA tensors on one device")
    return device


def _observe(lib, device):
    """Installs ``device``'s observer before its first launch, so every kernel
    compiled for it is in ``_KERNELS``."""
    global _OBSERVED_DEVICES_SNAP
    if device in _OBSERVED_DEVICES_SNAP:
        return
    with _OBSERVER_LOCK:
        if device in _OBSERVED_DEVICES:
            return

        def compiled(kernel, source, source_len, binary, binary_len):
            source = C.string_at(source, source_len)
            binary = C.string_at(binary, binary_len)
            for entry in _ENTRY.findall(binary):
                _KERNELS[(device, entry.decode())] = (source, binary)
            for observer in tuple(_ADDED_OBSERVERS.get(device, ())):
                observer(
                    kernel.decode(errors="replace"),
                    source.decode(errors="replace"),
                    binary,
                )

        callback = _COMPILED(compiled)
        _CALLBACK_REFS.append(callback)
        _check(lib, lib.bridge_set_observer(device, callback))
        _OBSERVED_DEVICES.add(device)
        _OBSERVED_DEVICES_SNAP = frozenset(_OBSERVED_DEVICES)


# The library holds the observer callbacks for the life of the process.
_CALLBACK_REFS = []


def set_observer(device, observer):
    """Calls ``observer(kernel, source, binary)`` for every kernel compiled for
    ``device`` from now on: the kernel id (text), its CUDA source and its PTX."""
    _observe(library(), device)
    with _OBSERVER_LOCK:
        _ADDED_OBSERVERS.setdefault(device, []).append(observer)


def compiled_kernel(device, entry):
    """``(source, ptx)`` of the kernel with CUDA entry ``entry`` compiled for
    ``device``, as NVRTC took and returned them, or None if none was."""
    return _KERNELS.get((device, entry))


def _numerics(contraction, exact_division):
    return (1 if contraction else 0, 1 if exact_division else 0)


def _dtype_name_and_bytes(dtype):
    cached = _DTYPE_INFO.get(dtype)
    if cached is not None:
        return cached
    name = dtype if isinstance(dtype, str) else str(dtype).removeprefix("torch.")
    return name, name.encode()


def _dtype_name(dtype):
    cached = _DTYPE_INFO.get(dtype)
    if cached is not None:
        return cached[0]
    if isinstance(dtype, str):
        return dtype
    return str(dtype).removeprefix("torch.")


def _u64_array(values):
    n = len(values)
    ty = _U64_TYPES[n] if n < len(_U64_TYPES) else (C.c_uint64 * n)
    return ty(*values)


def _i64_array(values):
    n = len(values)
    if not n:
        return _NULL_I64_PTR
    ty = _I64_TYPES[n] if n < len(_I64_TYPES) else (C.c_int64 * n)
    return ty(*values)


def _pack_scalars(semantic, scalars):
    """Validates and packs descriptor runtime ``scalars`` into signed i64 slots
    (float64 scalar values travel as their bit pattern, matching ``launch.py``)."""
    decls = semantic.get("scalars") or ()
    is_float = tuple(d.get("dtype") == "float64" for d in decls)
    is_positive = tuple(bool(d.get("positive")) for d in decls)
    try:
        return validation.pack_scalars(
            scalars, is_float, is_positive, check_domain=True
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise BridgeError(str(exc)) from exc


def _read_owned_str(lib, ptr):
    try:
        return C.cast(ptr, C.c_char_p).value.decode()
    finally:
        lib.bridge_free_string(ptr)


def _read_owned_json(lib, ptr):
    return json.loads(_read_owned_str(lib, ptr))


def test_add_one(input, output, *, record_stream=None):
    """``output = input + 1`` for contiguous float32 tensors: the bridge's own
    test kernel."""
    if not (input.is_contiguous() and output.is_contiguous()) or not (
        input.dtype is output.dtype is torch.float32
    ):
        raise BridgeError("test_add_one takes contiguous float32 tensors")
    n = output.numel()
    if input.numel() != n:
        raise BridgeError("test_add_one takes tensors of one size")
    lib = _LIBRARY or library()
    device = _device(input, output)
    _observe(lib, device)
    stream = _stream(device)
    code = lib.bridge_test_add_one(
        device, stream.cuda_stream, input.data_ptr(), output.data_ptr(), n
    )
    _launch(code, lib, stream, (input, output), record_stream)
