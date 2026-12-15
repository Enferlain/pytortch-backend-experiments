"""CubeCL's CUDA runtime and CubeK on PyTorch's memory and streams.

Loads the bridge library (``native/bridge``, built by ``native/build.sh``).
Every launch:

- runs on the current stream of the tensors' device, and is on it when the
  call returns, so PyTorch's work before and after it on that stream is
  ordered around it;
- borrows the tensors' storage for the call only. Like PyTorch's own ops and
  Inductor's Triton kernels, it does not record the tensors on the stream: a
  caller that frees a tensor while another stream still uses it records it
  there itself (``Tensor.record_stream``). Recording by the bridge is opt-in:
  ``record_stream=True`` on a call, or ``CUBECL_TORCH_BRIDGE_RECORD_STREAM=1``
  when the module loads, makes it the default;
- takes CubeCL's own device memory (launch metadata, workspaces) from
  PyTorch's caching allocator on the launch's stream, so allocator statistics
  and graph capture cover it.

CubeK's reduce candidates are consumed generically through
``reduce_candidates`` / ``fused_reduce_candidates`` (backed by
``ReduceCandidate::list(hw)``) and launched by their opaque candidate name.

Only PyTorch's own streams (the default stream and pooled streams) are
accepted: CubeCL keeps a slot for each stream it is given for the life of the
process, and an external stream can be destroyed under it.

Kernels compile in this process on first launch, through CubeCL's C++ dialect
and the NVRTC library and headers of ``runtime/toolkit.py``.
"""

import contextlib
import ctypes as C
import json
import os
import re
import threading
from collections import deque
from pathlib import Path

import torch

from cubecl_torch.runtime import dtypes, native, toolkit, validation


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


def _allocate(size, stream, device):
    try:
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
_BRIDGE_DTYPE_NAMES = ("float32", "float16", "bfloat16")
_DTYPE_INFO = {
    key: dtypes.DTYPE_INFO[key]
    for name in _BRIDGE_DTYPE_NAMES
    for key in (dtypes.BY_NAME[name].torch_dtype, name)
}


class _BoundedSnapshotCache:
    """Bounded FIFO cache with lock-free immutable snapshot reads for
    free-threaded steady-state hits (replaces mutex-heavy ``lru_cache``)."""

    def __init__(self, maxsize=512):
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._data = {}
        self._order = deque()
        self._snap = {}

    def get_or_compute(self, key, compute):
        cached = self._snap.get(key)
        if cached is not None:
            return cached
        value = compute()
        with self._lock:
            existing = self._data.get(key)
            if existing is not None:
                return existing
            if len(self._data) >= self._maxsize:
                oldest = self._order.popleft()
                self._data.pop(oldest, None)
            self._data[key] = value
            self._order.append(key)
            self._snap = dict(self._data)
        return value

    def cache_clear(self):
        with self._lock:
            self._data.clear()
            self._order.clear()
            self._snap = {}


class _PreparedHandleCache:
    """Bounded FIFO prepared-handle cache with lock-free immutable snapshot
    reads, explicit release on eviction/teardown, and race-safe invalidation."""

    def __init__(self, device, maxsize=256):
        self._device = device
        self._maxsize = maxsize
        self._lock = threading.Lock()
        # Python 3.7+ dict preserves insertion order: O(1) FIFO over live keys
        # without a separate deque that could accumulate tombstones/duplicates.
        self._data = {}
        self._snap = {}

    def get(self, key):
        return self._snap.get(key)

    def put(self, key, handle_id, meta=None):
        """Stores ``(handle_id, meta)`` under ``key`` and returns the active
        ``(handle_id, meta)`` entry. Replaces any prior entry for ``key`` and
        releases superseded or FIFO-evicted handles outside the lock."""
        to_release = []
        entry = (handle_id, meta)
        with self._lock:
            existing = self._data.pop(key, None)
            if existing is not None and existing[0] != handle_id:
                to_release.append(existing[0])
            while len(self._data) >= self._maxsize:
                oldest_key = next(iter(self._data))
                evicted = self._data.pop(oldest_key)
                to_release.append(evicted[0])
            self._data[key] = entry
            self._snap = dict(self._data)
        for hid in to_release:
            release_prepared(self._device, hid)
        return entry

    def put_if_absent(self, key, handle_id, meta=None):
        """Stores ``(handle_id, meta)`` only when ``key`` is not already live.

        Under free-threaded concurrent cold misses (or concurrent stale-handle
        retries), preserving the winning live handle and releasing the losing
        duplicate ``handle_id`` outside the lock ensures the winning thread's
        handle is never invalidated before it enters ``bridge_launch_prepared``.
        """
        to_release = []
        with self._lock:
            existing = self._data.get(key)
            if existing is not None:
                if existing[0] != handle_id:
                    to_release.append(handle_id)
                result = existing
            else:
                while len(self._data) >= self._maxsize:
                    oldest_key = next(iter(self._data))
                    evicted = self._data.pop(oldest_key)
                    to_release.append(evicted[0])
                result = (handle_id, meta)
                self._data[key] = result
                self._snap = dict(self._data)
        for hid in to_release:
            release_prepared(self._device, hid)
        return result

    def invalidate(self, key, stale_handle_id):
        """Removes ``key`` only if it still maps to ``stale_handle_id``."""
        with self._lock:
            existing = self._data.get(key)
            if existing is not None and existing[0] == stale_handle_id:
                self._data.pop(key, None)
                self._snap = dict(self._data)

    def clear(self):
        with self._lock:
            handles = [entry[0] for entry in self._data.values()]
            self._data.clear()
            self._snap = {}
        for hid in handles:
            release_prepared(self._device, hid)

    def __len__(self):
        return len(self._snap)

    def __del__(self):
        with contextlib.suppress(AttributeError, TypeError, OSError):
            self.clear()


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
    lib.bridge_dtype_facts_json.argtypes = [C.POINTER(C.c_void_p)]
    lib.bridge_dtype_facts_json.restype = C.c_int32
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
    return _LAUNCH_COUNTER.value


def _launch(code, lib, stream, tensors, record_stream):
    """Raises the bridge's error for a failed call and, if ``record_stream``
    (``None``: ``RECORD_STREAM``), records the tensors on the stream the call
    ran on."""
    # Recorded whether or not the call failed: a launch that failed its check
    # may still have been enqueued.
    if RECORD_STREAM if record_stream is None else record_stream:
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


def dtype_facts():
    """Return the authoritative Rust static dtype-fact table as a list of dicts.

    Pure read-only inspection query used for Python <-> Rust consistency checks.
    """
    lib = _LIBRARY or library()
    out = C.c_void_p()
    code = lib.bridge_dtype_facts_json(C.byref(out))
    if code != 0:
        raise BridgeError(lib.bridge_last_error().decode(errors="replace"))
    return _read_owned_json(lib, out)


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


_REDUCE_CANDIDATES_CACHE = _BoundedSnapshotCache(512)
_FUSED_CANDIDATES_CACHE = _BoundedSnapshotCache(512)
_COMPOSED_CANDIDATES_CACHE = _BoundedSnapshotCache(512)
_COMPOSED_SELECT_CACHE = _BoundedSnapshotCache(512)


def _index_workspace_meta(info):
    ws_bytes = info.get("workspace_bytes")
    req = {
        c["name"]: bool(c.get("requires_workspace")) for c in info.get("candidates", ())
    }
    return info, req, ws_bytes


def _reduce_candidates_entry(
    device,
    shape,
    strides,
    out_shape,
    out_strides,
    axis,
    input_dtype,
    acc_dtype,
    output_dtype,
    has_epilogue,
):
    key = (
        device,
        shape,
        strides,
        out_shape,
        out_strides,
        axis,
        input_dtype,
        acc_dtype,
        output_dtype,
        has_epilogue,
    )

    def _compute():
        lib = _LIBRARY or library()
        rank = len(shape)
        out_ptr = C.c_void_p()
        code = lib.bridge_reduce_candidates(
            device,
            _u64_array(shape),
            _u64_array(strides),
            _u64_array(out_shape),
            _u64_array(out_strides),
            rank,
            axis,
            input_dtype.encode(),
            acc_dtype.encode(),
            output_dtype.encode(),
            1 if has_epilogue else 0,
            C.byref(out_ptr),
        )
        _check(lib, code)
        return _index_workspace_meta(_read_owned_json(lib, out_ptr))

    return _REDUCE_CANDIDATES_CACHE.get_or_compute(key, _compute)


def _reduce_candidates_cached(
    device,
    shape,
    strides,
    out_shape,
    out_strides,
    axis,
    input_dtype,
    acc_dtype,
    output_dtype,
    has_epilogue,
):
    return _reduce_candidates_entry(
        device,
        shape,
        strides,
        out_shape,
        out_strides,
        axis,
        input_dtype,
        acc_dtype,
        output_dtype,
        has_epilogue,
    )[0]


def _device_index(device):
    if isinstance(device, torch.device):
        return (
            torch.cuda.current_device() if device.index is None else int(device.index)
        )
    return int(device)


def reduce_candidates(
    device,
    shape,
    strides,
    out_shape,
    out_strides,
    axis,
    input_dtype,
    acc_dtype="float32",
    output_dtype=None,
    *,
    has_epilogue=False,
):
    """Queries CubeK's generic ``ReduceCandidate::list(hw)`` for a sum
    reduction problem on ``device``.

    Returns ``{"workspace_bytes": {...}, "candidates": [...]}`` where each
    candidate entry reports its opaque ``name``, ``applicable``,
    ``decline_reason``, ``is_atomic``, ``requires_workspace``,
    ``prepared_group``, ``cube_count``, ``cube_dim``, and ``estimate``.
    """
    device = _device_index(device)
    in_name = _dtype_name(input_dtype)
    acc_name = _dtype_name(acc_dtype)
    out_name = in_name if output_dtype is None else _dtype_name(output_dtype)
    return _reduce_candidates_cached(
        device,
        tuple(int(x) for x in shape),
        tuple(int(x) for x in strides),
        tuple(int(x) for x in out_shape),
        tuple(int(x) for x in out_strides),
        int(axis),
        in_name,
        acc_name,
        out_name,
        bool(has_epilogue),
    )


def _fused_reduce_candidates_entry(device, semantic_json, layout_json):
    key = (device, semantic_json, layout_json)

    def _compute():
        lib = _LIBRARY or library()
        out_ptr = C.c_void_p()
        code = lib.bridge_fused_reduce_candidates(
            device,
            semantic_json.encode(),
            layout_json.encode(),
            C.byref(out_ptr),
        )
        _check(lib, code)
        return _index_workspace_meta(_read_owned_json(lib, out_ptr))

    return _FUSED_CANDIDATES_CACHE.get_or_compute(key, _compute)


def _fused_reduce_candidates_cached(device, semantic_json, layout_json):
    return _fused_reduce_candidates_entry(device, semantic_json, layout_json)[0]


def fused_reduce_candidates(device, semantic, layout):
    """Queries CubeK's generic ``ReduceCandidate::list(hw)`` for a fused
    schema-3 reduction descriptor over ``layout`` on ``device``."""
    return _fused_reduce_candidates_cached(
        _device_index(device),
        json.dumps(semantic, sort_keys=True, separators=(",", ":")),
        json.dumps(layout, sort_keys=True, separators=(",", ":")),
    )


def _composed_reduce_candidates_cached(
    device, semantic_json, layout_json, packed_scalars
):
    key = (device, semantic_json, layout_json, packed_scalars)

    def _compute():
        lib = _LIBRARY or library()
        out_ptr = C.c_void_p()
        code = lib.bridge_composed_reduce_candidates(
            device,
            semantic_json.encode(),
            layout_json.encode(),
            _i64_array(packed_scalars),
            len(packed_scalars),
            C.byref(out_ptr),
        )
        _check(lib, code)
        return _read_owned_json(lib, out_ptr)

    return _COMPOSED_CANDIDATES_CACHE.get_or_compute(key, _compute)


def _composed_reduce_select_cached(
    device,
    semantic_json,
    layout_json,
    packed_scalars,
    *,
    sem_bytes=None,
    lay_bytes=None,
):
    """Fast CubeK-owned candidate selection query returning only the selected
    applicable candidate name (without serializing all ~30 candidates)."""
    key = (device, semantic_json, layout_json, packed_scalars)

    def _compute():
        lib = _LIBRARY or library()
        out_ptr = C.c_void_p()
        code = lib.bridge_composed_reduce_select(
            device,
            semantic_json.encode() if sem_bytes is None else sem_bytes,
            layout_json.encode() if lay_bytes is None else lay_bytes,
            _i64_array(packed_scalars),
            len(packed_scalars),
            C.byref(out_ptr),
        )
        _check(lib, code)
        return _read_owned_str(lib, out_ptr)

    return _COMPOSED_SELECT_CACHE.get_or_compute(key, _compute)


def composed_reduce_candidates(device, semantic, layout, *, scalars=()):
    """Queries CubeK's generic ``ComposeCandidate::list(hw)`` for a composed
    schema-3 reduction descriptor over ``layout`` (and optional runtime
    ``scalars``) on ``device``."""
    packed = _pack_scalars(semantic, scalars)
    return _composed_reduce_candidates_cached(
        _device_index(device),
        json.dumps(semantic, sort_keys=True, separators=(",", ":")),
        json.dumps(layout, sort_keys=True, separators=(",", ":")),
        packed,
    )


def allocate_workspace(device, workspace_bytes):
    """Allocates a stream-ordered ``ReduceWorkspace`` from PyTorch's CUDA
    caching allocator on ``device``'s current stream.

    ``partials`` and ``partial_indices`` are uninitialized (``torch.empty``);
    ``arrivals`` is zero-initialized on the current stream (``torch.zeros``).
    Per-launch allocation guarantees non-aliasing across concurrent streams,
    stream-ordered async lifetime, exact PyTorch allocator accounting, and
    safe repeated CUDA graph replay.
    """
    dev = torch.device("cuda", _device_index(device))
    partials_n = int(workspace_bytes["partials"])
    indices_n = int(workspace_bytes["partial_indices"])
    arrivals_n = int(workspace_bytes["arrivals"])
    partials = torch.empty(partials_n, dtype=torch.uint8, device=dev)
    partial_indices = (
        torch.empty(indices_n, dtype=torch.uint8, device=dev) if indices_n else None
    )
    arrivals = torch.zeros(arrivals_n, dtype=torch.uint8, device=dev)
    return (partials, partial_indices, arrivals)


def _validate_workspace_tensor(tensor, device, name):
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        raise BridgeError(f"workspace {name} must be a CUDA tensor")
    if tensor.get_device() != device:
        raise BridgeError(f"workspace {name} must be on cuda:{device}")
    if not tensor.is_contiguous():
        raise BridgeError(f"workspace {name} must be contiguous")


def _workspace_args_indexed(device, req_map, ws_bytes, candidate_name, workspace):
    if workspace is not None:
        partials, partial_indices, arrivals = workspace
        _validate_workspace_tensor(partials, device, "partials")
        if partial_indices is not None:
            _validate_workspace_tensor(partial_indices, device, "partial_indices")
        _validate_workspace_tensor(arrivals, device, "arrivals")
        return (
            partials.data_ptr(),
            partials.numel() * partials.element_size(),
            partial_indices.data_ptr() if partial_indices is not None else 0,
            partial_indices.numel() * partial_indices.element_size()
            if partial_indices is not None
            else 0,
            arrivals.data_ptr(),
            arrivals.numel() * arrivals.element_size(),
            (partials, partial_indices, arrivals),
        )
    if req_map.get(candidate_name):
        ws = allocate_workspace(device, ws_bytes)
        partials, partial_indices, arrivals = ws
        return (
            partials.data_ptr(),
            partials.numel() * partials.element_size(),
            partial_indices.data_ptr() if partial_indices is not None else 0,
            partial_indices.numel() * partial_indices.element_size()
            if partial_indices is not None
            else 0,
            arrivals.data_ptr(),
            arrivals.numel() * arrivals.element_size(),
            ws,
        )
    return (0, 0, 0, 0, 0, 0, ())


def _workspace_args(device, info, candidate_name, workspace):
    _, req_map, ws_bytes = _index_workspace_meta(info)
    return _workspace_args_indexed(device, req_map, ws_bytes, candidate_name, workspace)


_span_bytes = validation.tensor_span_bytes


SUPPORTED_FLOATS = frozenset({torch.float32, torch.float16, torch.bfloat16})


def reduce_launch(
    input,
    output,
    axis,
    candidate,
    *,
    acc_dtype="float32",
    workspace=None,
    static_sizes=False,
    contraction=True,
    exact_division=False,
    record_stream=None,
):
    """Launches a stored-input / stored-output CubeK sum reduction by opaque
    ``candidate`` name along ``axis``.

    ``output`` must match ``input``'s shape with ``axis`` of size 1 (or rank-1
    reduced shape when ``input.dim() == 2`` and ``output.dim() == 1``, reshaped
    with a unit axis).
    """
    if input.dtype not in SUPPORTED_FLOATS or output.dtype not in SUPPORTED_FLOATS:
        raise BridgeError("reduce_launch takes float32, float16 or bfloat16")
    if input.data_ptr() % ALIGNMENT or output.data_ptr() % ALIGNMENT:
        raise BridgeError(f"reduce_launch takes {ALIGNMENT}-byte aligned tensors")
    shape = tuple(input.shape)
    strides = tuple(input.stride())
    rank = len(shape)
    axis = axis + rank if axis < 0 else axis
    if not 0 <= axis < rank:
        raise BridgeError(f"axis {axis} out of range for rank {rank}")
    expected_out = list(shape)
    expected_out[axis] = 1
    if output.dim() == rank:
        if list(output.shape) != expected_out:
            raise BridgeError(
                f"output shape {tuple(output.shape)} != expected {tuple(expected_out)}"
            )
        out_shape = tuple(output.shape)
        out_strides = tuple(output.stride())
    elif output.dim() == rank - 1 and output.is_contiguous():
        squeezed = [s for i, s in enumerate(shape) if i != axis]
        if list(output.shape) != squeezed:
            raise BridgeError(
                f"output shape {tuple(output.shape)} != expected {tuple(squeezed)}"
            )
        out_shape = tuple(expected_out)
        # Insert unit axis stride matching contiguous layout.
        ost = list(output.stride())
        ost.insert(axis, 1)
        out_strides = tuple(ost)
    else:
        raise BridgeError(
            "reduce_launch expects output of input's rank with unit reduced axis "
            "or contiguous squeezed output"
        )
    _reduce_launch_raw(
        input,
        output,
        shape,
        strides,
        out_shape,
        out_strides,
        axis,
        candidate,
        acc_dtype=acc_dtype,
        workspace=workspace,
        static_sizes=static_sizes,
        contraction=contraction,
        exact_division=exact_division,
        record_stream=record_stream,
    )


def _reduce_launch_raw(
    input,
    output,
    shape,
    strides,
    out_shape,
    out_strides,
    axis,
    candidate,
    *,
    acc_dtype="float32",
    workspace=None,
    static_sizes=False,
    contraction=True,
    exact_division=False,
    record_stream=None,
    input_bytes=None,
    output_bytes=None,
    device=None,
    in_ptr=None,
    out_ptr=None,
    cand_bytes=None,
):
    lib = _LIBRARY or library()
    if device is None:
        device = _device(input, output)
    _observe(lib, device)
    stream = _stream(device)
    in_dtype, in_dtype_b = _dtype_name_and_bytes(input.dtype)
    acc_name, acc_name_b = _dtype_name_and_bytes(acc_dtype)
    out_dtype, out_dtype_b = _dtype_name_and_bytes(output.dtype)
    _, req_map, ws_bytes = _reduce_candidates_entry(
        device,
        shape,
        strides,
        out_shape,
        out_strides,
        axis,
        in_dtype,
        acc_name,
        out_dtype,
        False,
    )
    ws_p_ptr, ws_p_bytes, ws_i_ptr, ws_i_bytes, ws_a_ptr, ws_a_bytes, ws_tensors = (
        _workspace_args_indexed(device, req_map, ws_bytes, candidate, workspace)
    )
    in_bytes = _span_bytes(input) if input_bytes is None else input_bytes
    out_bytes = _span_bytes(output) if output_bytes is None else output_bytes
    code = lib.bridge_reduce_launch(
        device,
        stream.cuda_stream,
        input.data_ptr() if in_ptr is None else in_ptr,
        in_bytes,
        output.data_ptr() if out_ptr is None else out_ptr,
        out_bytes,
        _u64_array(shape),
        _u64_array(strides),
        _u64_array(out_shape),
        _u64_array(out_strides),
        len(shape),
        axis,
        in_dtype_b,
        acc_name_b,
        out_dtype_b,
        candidate.encode() if cand_bytes is None else cand_bytes,
        ws_p_ptr,
        ws_p_bytes,
        ws_i_ptr,
        ws_i_bytes,
        ws_a_ptr,
        ws_a_bytes,
        1 if static_sizes else 0,
        *_numerics(contraction, exact_division),
    )
    _launch(
        code,
        lib,
        stream,
        (input, output, *ws_tensors) if ws_tensors else (input, output),
        record_stream,
    )


def sum_rows(
    input,
    output,
    candidate,
    *,
    acc_dtype="float32",
    workspace=None,
    static_sizes=False,
    contraction=True,
    exact_division=False,
    record_stream=None,
):
    """``output[r] = input[r, :].sum()`` with CubeK's reduce by opaque
    ``candidate`` name, accumulated in ``acc_dtype`` (default float32):
    ``input`` a contiguous matrix, ``output`` a contiguous vector of its rows,
    both 16-byte aligned."""
    if input.dim() != 2 or not input.is_contiguous() or not output.is_contiguous():
        raise BridgeError("sum_rows takes a contiguous matrix and a contiguous vector")
    rows, cols = input.shape
    if output.numel() != rows:
        raise BridgeError("sum_rows writes one value per row")
    if input.dtype not in SUPPORTED_FLOATS or output.dtype not in SUPPORTED_FLOATS:
        raise BridgeError("sum_rows takes float32, float16 or bfloat16")
    if input.data_ptr() % ALIGNMENT or output.data_ptr() % ALIGNMENT:
        raise BridgeError(f"sum_rows takes {ALIGNMENT}-byte aligned tensors")
    sum_rows_unchecked(
        input,
        output,
        rows,
        cols,
        candidate,
        acc_dtype=acc_dtype,
        workspace=workspace,
        static_sizes=static_sizes,
        contraction=contraction,
        exact_division=exact_division,
        record_stream=record_stream,
    )


def sum_rows_unchecked(
    input,
    output,
    rows,
    cols,
    candidate,
    *,
    acc_dtype="float32",
    workspace=None,
    static_sizes=False,
    contraction=True,
    exact_division=False,
    record_stream=None,
    _device=None,
    _in_ptr=None,
    _out_ptr=None,
    _cand_bytes=None,
):
    """``sum_rows`` over ``rows x cols`` values from ``input.data_ptr()``, for
    callers whose own rules proved the layout, dtypes and alignment."""
    _reduce_launch_raw(
        input,
        output,
        (rows, cols),
        (cols, 1),
        (rows, 1),
        (1, 1),
        1,
        candidate,
        acc_dtype=acc_dtype,
        workspace=workspace,
        static_sizes=static_sizes,
        contraction=contraction,
        exact_division=exact_division,
        record_stream=record_stream,
        input_bytes=rows * cols * input.element_size(),
        output_bytes=rows * output.element_size(),
        device=_device,
        in_ptr=_in_ptr,
        out_ptr=_out_ptr,
        cand_bytes=_cand_bytes,
    )


def _fused_reduce_validated(
    device,
    semantic_json,
    layout_json,
    sem_bytes,
    lay_bytes,
    cand_bytes,
    tensors,
    ptrs,
    spans,
    candidate,
    *,
    workspace=None,
    contraction=True,
    exact_division=False,
    record_stream=None,
):
    """Internal launch path for ``FusedKernel`` after unified contract validation."""
    lib = _LIBRARY or library()
    _observe(lib, device)
    stream = _stream(device)
    _, req_map, ws_bytes = _fused_reduce_candidates_entry(
        device, semantic_json, layout_json
    )
    ws_p_ptr, ws_p_bytes, ws_i_ptr, ws_i_bytes, ws_a_ptr, ws_a_bytes, ws_tensors = (
        _workspace_args_indexed(device, req_map, ws_bytes, candidate, workspace)
    )
    count = len(tensors)
    code = lib.bridge_fused_reduce(
        device,
        stream.cuda_stream,
        sem_bytes,
        lay_bytes,
        _u64_array(ptrs),
        _u64_array(spans),
        count,
        cand_bytes,
        ws_p_ptr,
        ws_p_bytes,
        ws_i_ptr,
        ws_i_bytes,
        ws_a_ptr,
        ws_a_bytes,
        *_numerics(contraction, exact_division),
    )
    _launch(
        code,
        lib,
        stream,
        (*tensors, *ws_tensors) if ws_tensors else tensors,
        record_stream,
    )


def fused_reduce(
    semantic,
    layout,
    tensors,
    candidate,
    *,
    workspace=None,
    contraction=True,
    exact_division=False,
    record_stream=None,
    _prepared=None,
):
    """Runs the schema-3 reduction ``semantic`` inside CubeK's reduce via
    ``TileOperand`` + ``DestinationLaunch`` using opaque ``candidate`` name,
    over ``layout`` (``operand_layout.operand_layout``). ``tensors`` are the
    descriptor's buffers in order."""
    if _prepared is None:
        declared = [b["dtype"] for b in semantic["buffers"]]
        given = [_dtype_name(t.dtype) for t in tensors]
        if declared != given:
            raise BridgeError(f"buffers {given} for the descriptor's {declared}")
        semantic_json = json.dumps(semantic, sort_keys=True, separators=(",", ":"))
        layout_json = json.dumps(layout, sort_keys=True, separators=(",", ":"))
        sem_bytes = semantic_json.encode()
        lay_bytes = layout_json.encode()
        cand_bytes = candidate.encode()
    else:
        declared, semantic_json, layout_json, sem_bytes, lay_bytes, cand_bytes = (
            _prepared
        )
        if len(tensors) != len(declared) or any(
            _dtype_name(t.dtype) != d for t, d in zip(tensors, declared, strict=True)
        ):
            given = [_dtype_name(t.dtype) for t in tensors]
            raise BridgeError(f"buffers {given} for the descriptor's {declared}")
    device = _device(*tensors)
    ptrs = tuple(t.data_ptr() for t in tensors)
    spans = tuple(_span_bytes(t) for t in tensors)
    _fused_reduce_validated(
        device,
        semantic_json,
        layout_json,
        sem_bytes,
        lay_bytes,
        cand_bytes,
        tensors,
        ptrs,
        spans,
        candidate,
        workspace=workspace,
        contraction=contraction,
        exact_division=exact_division,
        record_stream=record_stream,
    )


def _validate_composed_runtime(semantic, layout, tensors, packed_scalars):
    """Enforces runtime-bridge validation contracts (effects, dtypes, device,
    storage bounds, output aliasing, and logical-vs-physical domain agreement)
    independently of descriptor buffer access declarations."""
    from cubecl_torch.runtime.rules import RuleDomainError, evaluate

    effects = semantic.get("effects") or {}
    if effects.get("rng") or effects.get("mutation"):
        raise BridgeError("composed_reduce_launch refuses rng or mutation effects")

    buffers = semantic.get("buffers") or ()
    if not buffers:
        raise BridgeError("composed_reduce_launch requires at least one buffer")
    if len(tensors) != len(buffers):
        raise BridgeError(f"{len(tensors)} buffers for {len(buffers)} declared")

    device = _device(*tensors)
    spans = []
    storage_ptrs = []
    ptrs = []
    views = []
    write_indices = []
    for i, (t, decl) in enumerate(zip(tensors, buffers, strict=True)):
        expected_dtype = decl["dtype"]
        actual_dtype = _dtype_name(t.dtype)
        if actual_dtype != expected_dtype:
            raise BridgeError(
                f"buffer {i} dtype {actual_dtype} differs from descriptor {expected_dtype}"
            )
        if any(s < 0 for s in t.stride()):
            raise BridgeError(f"buffer {i} has negative stride {tuple(t.stride())}")
        try:
            desc_size = tuple(evaluate(v, packed_scalars) for v in decl["size"])
            desc_stride = tuple(evaluate(v, packed_scalars) for v in decl["stride"])
            desc_offset = evaluate(decl["offset"], packed_scalars)
        except (
            RuleDomainError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            ZeroDivisionError,
        ) as exc:
            raise BridgeError(
                f"buffer {i} descriptor layout evaluation failed: {exc}"
            ) from exc
        if (
            desc_offset < 0
            or any(s < 0 for s in desc_size)
            or any(s < 0 for s in desc_stride)
        ):
            raise BridgeError(
                f"buffer {i} descriptor layout has negative size, offset, or stride"
            )
        if tuple(t.shape) != desc_size or tuple(t.stride()) != desc_stride:
            raise BridgeError(
                f"buffer {i} layout {tuple(t.shape)}/{tuple(t.stride())} "
                f"differs from descriptor {desc_size}/{desc_stride}"
            )
        span = _span_bytes(t)
        storage = t.untyped_storage()
        available = storage.nbytes() - t.storage_offset() * t.element_size()
        desc_span_bytes = (
            validation.span_elems(desc_size, desc_stride, desc_offset)
            * t.element_size()
        )
        required = max(span, desc_span_bytes)
        if required > available:
            raise BridgeError(
                f"buffer {i} required span {required} B exceeds available storage {available} B"
            )
        spans.append(required)
        storage_ptrs.append(storage.data_ptr())
        ptrs.append(t.data_ptr())
        views.append((desc_size, desc_stride, t.element_size(), desc_offset))
        if decl.get("access") == "write":
            write_indices.append(i)

    # Descriptor access declarations do not prove runtime memory independence:
    # unified stronger aliasing check shared with LoadedKernel._validate.
    # Only enable strided-view disjointness for write buffers whose descriptor
    # store index expressions are proven confined to their declared footprint.
    write_set = frozenset(write_indices)
    confined_views = None
    if len(write_indices) >= 2:
        has_shared_out_bbox = False
        for idx_pos, wi in enumerate(write_indices):
            si = spans[wi]
            if si == 0:
                continue
            sp_i, pi = storage_ptrs[wi], ptrs[wi]
            end_i = pi + si
            for wj in write_indices[idx_pos + 1 :]:
                sj = spans[wj]
                if sj > 0 and storage_ptrs[wj] == sp_i:
                    pj = ptrs[wj]
                    if pi < pj + sj and pj < end_i:
                        has_shared_out_bbox = True
                        break
            if has_shared_out_bbox:
                break
        if has_shared_out_bbox:
            try:
                outer_bound = evaluate(semantic["outer"], packed_scalars)
                red_bound = evaluate(semantic["reduction_extent"], packed_scalars)
            except (
                RuleDomainError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                ZeroDivisionError,
            ):
                outer_bound = None
                red_bound = None
            if outer_bound is not None and red_bound is not None:
                write_by_buf = validation.collect_write_indices(
                    semantic.get("ops") or ()
                )
                confined_views = [
                    views[i]
                    if (
                        i in write_set
                        and validation.store_indices_confined_to_view(
                            write_by_buf.get(i, ()),
                            views[i][0],
                            views[i][1],
                            views[i][3],
                            packed_scalars,
                            outer_bound,
                            red_bound,
                        )
                    )
                    else None
                    for i in range(len(tensors))
                ]
    alias_err = validation.check_output_aliasing(
        storage_ptrs, ptrs, spans, write_indices, write_set, views=confined_views
    )
    if alias_err is not None:
        kind, out_i, other_j = alias_err
        if kind == "input_alias":
            raise BridgeError(
                f"output buffer {out_i} aliases input buffer {other_j} storage"
            )
        raise BridgeError(f"output buffers {out_i} and {other_j} overlap in storage")

    # Explicitly validate logical-domain vs physical-layout agreement and
    # contiguous reduction stride.
    domain_err = validation.validate_composed_domain(semantic, layout, packed_scalars)
    if domain_err is not None:
        raise BridgeError(domain_err)
    return device, ptrs, spans


def _composed_reduce_launch_validated(
    device,
    sem_bytes,
    lay_bytes,
    cand_bytes,
    tensors,
    ptrs,
    spans,
    packed_scalars,
    *,
    static_sizes=False,
    contraction=True,
    exact_division=False,
    record_stream=None,
):
    """Internal launch path for ``ComposedKernel`` after enforcing the full
    unified launch contract (strict scalar packing, effects, device, dtype,
    layout/bounds, byte-interval output aliasing, and logical-vs-physical
    domain agreement). Public ``composed_reduce_launch`` always runs full
    validation directly."""
    lib = _LIBRARY or library()
    _observe(lib, device)
    stream = _stream(device)
    count = len(tensors)
    code = lib.bridge_composed_reduce_launch(
        device,
        stream.cuda_stream,
        sem_bytes,
        lay_bytes,
        _u64_array(ptrs),
        _u64_array(spans),
        count,
        _i64_array(packed_scalars),
        len(packed_scalars),
        cand_bytes,
        1 if static_sizes else 0,
        *_numerics(contraction, exact_division),
    )
    _launch(code, lib, stream, tensors, record_stream)


def composed_reduce_launch(
    semantic,
    layout,
    tensors,
    candidate,
    *,
    scalars=(),
    static_sizes=False,
    contraction=True,
    exact_division=False,
    record_stream=None,
    _prepared=None,
):
    """Launches a composed schema-3 reduction ``semantic`` over ``layout``
    through CubeK's ``ComposeCandidate`` seam using opaque ``candidate`` name
    or ``"CUBEK_RULE"`` / ``"cubek_rule"`` for dynamic rule selection."""
    packed = _pack_scalars(semantic, scalars)
    device, ptrs, spans = _validate_composed_runtime(semantic, layout, tensors, packed)
    if _prepared is None:
        semantic_json = json.dumps(semantic, sort_keys=True, separators=(",", ":"))
        layout_json = json.dumps(layout, sort_keys=True, separators=(",", ":"))
        sem_bytes = semantic_json.encode()
        lay_bytes = layout_json.encode()
        cand_bytes = candidate.encode()
    else:
        sem_bytes, lay_bytes, cand_bytes = _prepared
    _composed_reduce_launch_validated(
        device,
        sem_bytes,
        lay_bytes,
        cand_bytes,
        tensors,
        ptrs,
        spans,
        packed,
        static_sizes=static_sizes,
        contraction=contraction,
        exact_division=exact_division,
        record_stream=record_stream,
    )


def release_prepared(device, handle_id):
    """Releases a prepared handle from ``device``'s bounded handle table.

    Idempotent and safe during interpreter teardown.
    """
    lib = _LIBRARY
    if lib is None or not handle_id:
        return
    lib.bridge_release_prepared(_device_index(device), int(handle_id))


def prepared_count(device):
    """Returns the live handle count in ``device``'s bounded prepared table."""
    lib = _LIBRARY or library()
    return int(lib.bridge_prepared_count(_device_index(device)))


def _prepare_reduce_raw(
    device,
    input,
    output,
    shape,
    strides,
    out_shape,
    out_strides,
    axis,
    candidate,
    *,
    acc_dtype="float32",
    workspace=None,
    static_sizes=False,
    contraction=True,
    exact_division=False,
    input_bytes=None,
    output_bytes=None,
    in_ptr=None,
    out_ptr=None,
    cand_bytes=None,
):
    lib = _LIBRARY or library()
    _observe(lib, device)
    stream = _stream(device)
    in_dtype, in_dtype_b = _dtype_name_and_bytes(input.dtype)
    acc_name, acc_name_b = _dtype_name_and_bytes(acc_dtype)
    out_dtype, out_dtype_b = _dtype_name_and_bytes(output.dtype)
    _, req_map, ws_bytes = _reduce_candidates_entry(
        device,
        shape,
        strides,
        out_shape,
        out_strides,
        axis,
        in_dtype,
        acc_name,
        out_dtype,
        False,
    )
    req_ws = bool(req_map.get(candidate))
    ws_p_ptr, ws_p_bytes, ws_i_ptr, ws_i_bytes, ws_a_ptr, ws_a_bytes, _ws_tensors = (
        _workspace_args_indexed(device, req_map, ws_bytes, candidate, workspace)
    )
    in_bytes = _span_bytes(input) if input_bytes is None else input_bytes
    out_bytes = _span_bytes(output) if output_bytes is None else output_bytes
    out_handle = C.c_uint64(0)
    code = lib.bridge_prepare_reduce(
        device,
        stream.cuda_stream,
        input.data_ptr() if in_ptr is None else in_ptr,
        in_bytes,
        output.data_ptr() if out_ptr is None else out_ptr,
        out_bytes,
        _u64_array(shape),
        _u64_array(strides),
        _u64_array(out_shape),
        _u64_array(out_strides),
        len(shape),
        axis,
        in_dtype_b,
        acc_name_b,
        out_dtype_b,
        candidate.encode() if cand_bytes is None else cand_bytes,
        ws_p_ptr,
        ws_p_bytes,
        ws_i_ptr,
        ws_i_bytes,
        ws_a_ptr,
        ws_a_bytes,
        1 if static_sizes else 0,
        *_numerics(contraction, exact_division),
        C.byref(out_handle),
    )
    _check(lib, code)
    return int(out_handle.value), (req_ws, ws_bytes if req_ws else None)


def _prepare_fused_reduce_raw(
    device,
    semantic_json,
    layout_json,
    sem_bytes,
    lay_bytes,
    cand_bytes,
    ptrs,
    spans,
    candidate,
    *,
    workspace=None,
    contraction=True,
    exact_division=False,
):
    lib = _LIBRARY or library()
    _observe(lib, device)
    stream = _stream(device)
    _, req_map, ws_bytes = _fused_reduce_candidates_entry(
        device, semantic_json, layout_json
    )
    req_ws = bool(req_map.get(candidate))
    ws_p_ptr, ws_p_bytes, ws_i_ptr, ws_i_bytes, ws_a_ptr, ws_a_bytes, _ws_tensors = (
        _workspace_args_indexed(device, req_map, ws_bytes, candidate, workspace)
    )
    out_handle = C.c_uint64(0)
    code = lib.bridge_prepare_fused_reduce(
        device,
        stream.cuda_stream,
        sem_bytes,
        lay_bytes,
        _u64_array(ptrs),
        _u64_array(spans),
        len(ptrs),
        cand_bytes,
        ws_p_ptr,
        ws_p_bytes,
        ws_i_ptr,
        ws_i_bytes,
        ws_a_ptr,
        ws_a_bytes,
        *_numerics(contraction, exact_division),
        C.byref(out_handle),
    )
    _check(lib, code)
    return int(out_handle.value), (req_ws, ws_bytes if req_ws else None)


def _prepare_composed_reduce_raw(
    device,
    sem_bytes,
    lay_bytes,
    cand_bytes,
    ptrs,
    spans,
    packed_scalars,
    *,
    static_sizes=False,
    contraction=True,
    exact_division=False,
):
    lib = _LIBRARY or library()
    _observe(lib, device)
    stream = _stream(device)
    out_handle = C.c_uint64(0)
    code = lib.bridge_prepare_composed_reduce(
        device,
        stream.cuda_stream,
        sem_bytes,
        lay_bytes,
        _u64_array(ptrs),
        _u64_array(spans),
        len(ptrs),
        _i64_array(packed_scalars),
        len(packed_scalars),
        cand_bytes,
        1 if static_sizes else 0,
        *_numerics(contraction, exact_division),
        C.byref(out_handle),
    )
    _check(lib, code)
    return int(out_handle.value)


def _launch_prepared_raw(
    device,
    handle_id,
    tensors,
    ptrs,
    spans,
    *,
    packed_scalars=(),
    req_ws=False,
    ws_bytes=None,
    workspace=None,
    record_stream=None,
):
    """Launches a prepared handle on ``device``.

    Returns ``True`` on successful launch, or ``False`` strictly on
    ``STALE_HANDLE_ERROR`` (guaranteed zero reduction kernel submission, zero
    stream recording, and zero launch-counter increment, so retrying is always
    safe against duplicate computation; note that when ``req_ws=True`` and no
    caller ``workspace`` is passed, Python may have already allocated and
    zero-initialized a throwaway internal workspace tensor before entering
    Rust, where handle lookup runs strictly before any stream/allocator work).
    Raises ``BridgeError`` on any other error (never retried).
    """
    lib = _LIBRARY or library()
    stream = _stream(device)
    if workspace is not None:
        partials, partial_indices, arrivals = workspace
        _validate_workspace_tensor(partials, device, "partials")
        if partial_indices is not None:
            _validate_workspace_tensor(partial_indices, device, "partial_indices")
        _validate_workspace_tensor(arrivals, device, "arrivals")
        ws_p_ptr = partials.data_ptr()
        ws_p_bytes = partials.numel() * partials.element_size()
        ws_i_ptr = partial_indices.data_ptr() if partial_indices is not None else 0
        ws_i_bytes = (
            partial_indices.numel() * partial_indices.element_size()
            if partial_indices is not None
            else 0
        )
        ws_a_ptr = arrivals.data_ptr()
        ws_a_bytes = arrivals.numel() * arrivals.element_size()
        ws_tensors = (partials, partial_indices, arrivals)
    elif req_ws:
        ws_tensors = allocate_workspace(device, ws_bytes)
        partials, partial_indices, arrivals = ws_tensors
        ws_p_ptr = partials.data_ptr()
        ws_p_bytes = partials.numel() * partials.element_size()
        ws_i_ptr = partial_indices.data_ptr() if partial_indices is not None else 0
        ws_i_bytes = (
            partial_indices.numel() * partial_indices.element_size()
            if partial_indices is not None
            else 0
        )
        ws_a_ptr = arrivals.data_ptr()
        ws_a_bytes = arrivals.numel() * arrivals.element_size()
    else:
        ws_p_ptr = ws_p_bytes = ws_i_ptr = ws_i_bytes = ws_a_ptr = ws_a_bytes = 0
        ws_tensors = ()
    code = lib.bridge_launch_prepared(
        device,
        stream.cuda_stream,
        handle_id,
        _u64_array(ptrs),
        _u64_array(spans),
        len(ptrs),
        _i64_array(packed_scalars),
        len(packed_scalars),
        ws_p_ptr,
        ws_p_bytes,
        ws_i_ptr,
        ws_i_bytes,
        ws_a_ptr,
        ws_a_bytes,
    )
    if code == STALE_HANDLE_ERROR:
        return False
    _launch(
        code,
        lib,
        stream,
        (*tensors, *ws_tensors) if ws_tensors else tensors,
        record_stream,
    )
    return True


def prepare_reduce(
    input,
    output,
    axis,
    candidate,
    *,
    acc_dtype="float32",
    workspace=None,
    static_sizes=False,
    contraction=True,
    exact_division=False,
):
    """Prepares a stored-buffer CubeK sum reduction and returns
    ``(device, handle_id, req_ws, ws_bytes)``."""
    if input.dtype not in SUPPORTED_FLOATS or output.dtype not in SUPPORTED_FLOATS:
        raise BridgeError("prepare_reduce takes float32, float16 or bfloat16")
    if input.data_ptr() % ALIGNMENT or output.data_ptr() % ALIGNMENT:
        raise BridgeError(f"prepare_reduce takes {ALIGNMENT}-byte aligned tensors")
    device = _device(input, output)
    shape = tuple(input.shape)
    strides = tuple(input.stride())
    rank = len(shape)
    axis = axis + rank if axis < 0 else axis
    if not 0 <= axis < rank:
        raise BridgeError(f"axis {axis} out of range for rank {rank}")
    expected_out = list(shape)
    expected_out[axis] = 1
    if output.dim() == rank:
        if list(output.shape) != expected_out:
            raise BridgeError(
                f"output shape {tuple(output.shape)} != expected {tuple(expected_out)}"
            )
        out_shape = tuple(output.shape)
        out_strides = tuple(output.stride())
    elif output.dim() == rank - 1 and output.is_contiguous():
        squeezed = [s for i, s in enumerate(shape) if i != axis]
        if list(output.shape) != squeezed:
            raise BridgeError(
                f"output shape {tuple(output.shape)} != expected {tuple(squeezed)}"
            )
        out_shape = tuple(expected_out)
        ost = list(output.stride())
        ost.insert(axis, 1)
        out_strides = tuple(ost)
    else:
        raise BridgeError(
            "prepare_reduce expects output of input's rank with unit reduced axis "
            "or contiguous squeezed output"
        )
    hid, (req_ws, ws_bytes) = _prepare_reduce_raw(
        device,
        input,
        output,
        shape,
        strides,
        out_shape,
        out_strides,
        axis,
        candidate,
        acc_dtype=acc_dtype,
        workspace=workspace,
        static_sizes=static_sizes,
        contraction=contraction,
        exact_division=exact_division,
    )
    return device, hid, req_ws, ws_bytes


def prepare_composed_reduce(
    semantic,
    layout,
    tensors,
    candidate,
    *,
    scalars=(),
    static_sizes=False,
    contraction=True,
    exact_division=False,
):
    """Prepares a composed schema-3 reduction after full runtime validation
    and returns ``(device, handle_id)``."""
    packed = _pack_scalars(semantic, scalars)
    device, ptrs, spans = _validate_composed_runtime(semantic, layout, tensors, packed)
    sem_bytes = json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode()
    lay_bytes = json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()
    cand_bytes = candidate.encode()
    hid = _prepare_composed_reduce_raw(
        device,
        sem_bytes,
        lay_bytes,
        cand_bytes,
        ptrs,
        spans,
        packed,
        static_sizes=static_sizes,
        contraction=contraction,
        exact_division=exact_division,
    )
    return device, hid
