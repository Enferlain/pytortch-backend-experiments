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

import ctypes as C
import json
import math
import operator
import os
import re
import struct
import threading
from functools import lru_cache
from pathlib import Path

import torch

from cubecl_torch.runtime import native, toolkit


class BridgeError(RuntimeError):
    """The bridge refused or failed a call."""


# Whether launches record their tensors on the launch stream unless the call
# says otherwise.
RECORD_STREAM = os.environ.get("CUBECL_TORCH_BRIDGE_RECORD_STREAM", "") == "1"

# CubeK vectorizes by shape and strides alone, so each stored operand address
# must be aligned to its widest vector.
ALIGNMENT = 16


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
_OBSERVER_LOCK = threading.Lock()
_ENTRY = re.compile(rb"\.entry\s+([A-Za-z_][A-Za-z0-9_$]*)")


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
    _check(lib, lib.bridge_set_allocator(*_CALLBACKS))
    return lib


def _check(lib, code):
    if code:
        raise BridgeError(lib.bridge_last_error().decode(errors="replace"))


# PyTorch's streams, by id and device: they live for the process anyway
# (external streams are refused).
_STREAMS = {}


def _stream(device):
    """The current stream of ``device``: its handle and ``torch.cuda.Stream``."""
    stream_id, index, device_type = torch._C._cuda_getCurrentStream(device)
    stream = _STREAMS.get((stream_id, index))
    if stream is None:
        if stream_id and not stream_id & 1:
            # c10 gives external streams their cudaStream_t as id (low bit clear).
            raise BridgeError(
                "the bridge runs only on PyTorch's own streams, not external ones"
            )
        stream = torch.cuda.Stream(
            stream_id=stream_id, device_index=index, device_type=device_type
        )
        _STREAMS[(stream_id, index)] = stream
    return stream


_LAUNCH_COUNT = 0
_LAUNCH_COUNT_LOCK = threading.Lock()


def launch_count():
    """Process-wide count of successful bridged CubeK kernel launches."""
    with _LAUNCH_COUNT_LOCK:
        return _LAUNCH_COUNT


def _launch(code, lib, stream, tensors, record_stream):
    """Raises the bridge's error for a failed call and, if ``record_stream``
    (``None``: ``RECORD_STREAM``), records the tensors on the stream the call
    ran on."""
    global _LAUNCH_COUNT
    # Recorded whether or not the call failed: a launch that failed its check
    # may still have been enqueued.
    if RECORD_STREAM if record_stream is None else record_stream:
        for tensor in tensors:
            if tensor is not None:
                tensor.record_stream(stream)
    if code:
        raise BridgeError(lib.bridge_last_error().decode(errors="replace"))
    with _LAUNCH_COUNT_LOCK:
        _LAUNCH_COUNT += 1


def _device(*tensors):
    """The CUDA device index all ``tensors`` are on."""
    device = tensors[0].get_device()
    if device < 0 or any(t.get_device() != device for t in tensors[1:]):
        raise BridgeError("bridged launches take CUDA tensors on one device")
    return device


def _observe(lib, device):
    """Installs ``device``'s observer before its first launch, so every kernel
    compiled for it is in ``_KERNELS``."""
    if device in _OBSERVED_DEVICES:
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


def _dtype_name(dtype):
    if isinstance(dtype, str):
        return dtype
    return str(dtype).removeprefix("torch.")


def _u64_array(values):
    arr = (C.c_uint64 * len(values))(*values)
    return arr


def _i64_array(values):
    if not values:
        return C.POINTER(C.c_int64)()
    return (C.c_int64 * len(values))(*values)


_F64_PACK = struct.Struct("=d")
_I64_PACK = struct.Struct("=q")
_I64_LIMIT = (1 << 63) - 1


def _pack_scalars(semantic, scalars):
    """Validates and packs descriptor runtime ``scalars`` into signed i64 slots
    (float64 scalar values travel as their bit pattern, matching ``launch.py``)."""
    decls = semantic.get("scalars") or ()
    if len(scalars) != len(decls):
        raise BridgeError(
            f"got {len(scalars)} runtime scalars for {len(decls)} declared"
        )
    packed = []
    for i, (val, decl) in enumerate(zip(scalars, decls, strict=True)):
        if decl.get("dtype") == "float64":
            bits = _I64_PACK.unpack(_F64_PACK.pack(float(val)))[0]
            packed.append(bits)
        else:
            if isinstance(val, bool):
                raise BridgeError(
                    f"runtime scalar slot {i} expects int64, got bool: {val!r}"
                )
            try:
                iv = operator.index(val)
            except TypeError as exc:
                raise BridgeError(
                    f"runtime scalar slot {i} is not an integer: {val!r}"
                ) from exc
            if not -_I64_LIMIT <= iv <= _I64_LIMIT:
                raise BridgeError(f"runtime scalar slot {i} outside signed i64: {iv}")
            if decl.get("positive") and iv <= 0:
                raise BridgeError(
                    f"runtime scalar slot {i} = {iv} violates positive index domain"
                )
            packed.append(iv)
    return tuple(packed)


def _read_owned_json(lib, ptr):
    try:
        raw = C.cast(ptr, C.c_char_p).value
        return json.loads(raw.decode())
    finally:
        lib.bridge_free_string(ptr)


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


@lru_cache(maxsize=512)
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
    return _read_owned_json(lib, out_ptr)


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


@lru_cache(maxsize=512)
def _fused_reduce_candidates_cached(device, semantic_json, layout_json):
    lib = _LIBRARY or library()
    out_ptr = C.c_void_p()
    code = lib.bridge_fused_reduce_candidates(
        device,
        semantic_json.encode(),
        layout_json.encode(),
        C.byref(out_ptr),
    )
    _check(lib, code)
    return _read_owned_json(lib, out_ptr)


def fused_reduce_candidates(device, semantic, layout):
    """Queries CubeK's generic ``ReduceCandidate::list(hw)`` for a fused
    schema-3 reduction descriptor over ``layout`` on ``device``."""
    return _fused_reduce_candidates_cached(
        _device_index(device),
        json.dumps(semantic, sort_keys=True, separators=(",", ":")),
        json.dumps(layout, sort_keys=True, separators=(",", ":")),
    )


@lru_cache(maxsize=512)
def _composed_reduce_candidates_cached(
    device, semantic_json, layout_json, packed_scalars
):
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


def _workspace_args(device, info, candidate_name, workspace):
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
    entry = next(
        (c for c in info["candidates"] if c["name"] == candidate_name),
        None,
    )
    if entry is not None and entry["requires_workspace"]:
        ws = allocate_workspace(device, info["workspace_bytes"])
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


def _span_bytes(tensor):
    """The bytes from ``tensor.data_ptr()`` its elements reach."""
    if tensor.numel() == 0:
        return 0
    last = sum(
        (n - 1) * st for n, st in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return (last + 1) * tensor.element_size()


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
):
    lib = _LIBRARY or library()
    device = _device(input, output)
    _observe(lib, device)
    stream = _stream(device)
    in_dtype = _dtype_name(input.dtype)
    acc_name = _dtype_name(acc_dtype)
    out_dtype = _dtype_name(output.dtype)
    info = _reduce_candidates_cached(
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
        _workspace_args(device, info, candidate, workspace)
    )
    in_bytes = _span_bytes(input) if input_bytes is None else input_bytes
    out_bytes = _span_bytes(output) if output_bytes is None else output_bytes
    code = lib.bridge_reduce_launch(
        device,
        stream.cuda_stream,
        input.data_ptr(),
        in_bytes,
        output.data_ptr(),
        out_bytes,
        _u64_array(shape),
        _u64_array(strides),
        _u64_array(out_shape),
        _u64_array(out_strides),
        len(shape),
        axis,
        in_dtype.encode(),
        acc_name.encode(),
        out_dtype.encode(),
        candidate.encode(),
        ws_p_ptr,
        ws_p_bytes,
        ws_i_ptr,
        ws_i_bytes,
        ws_a_ptr,
        ws_a_bytes,
        1 if static_sizes else 0,
        *_numerics(contraction, exact_division),
    )
    _launch(code, lib, stream, (input, output, *ws_tensors), record_stream)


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
    lib = _LIBRARY or library()
    device = _device(*tensors)
    _observe(lib, device)
    stream = _stream(device)
    info = _fused_reduce_candidates_cached(device, semantic_json, layout_json)
    ws_p_ptr, ws_p_bytes, ws_i_ptr, ws_i_bytes, ws_a_ptr, ws_a_bytes, ws_tensors = (
        _workspace_args(device, info, candidate, workspace)
    )
    count = len(tensors)
    pointers = (C.c_uint64 * count)(*(t.data_ptr() for t in tensors))
    sizes = (C.c_uint64 * count)(*(_span_bytes(t) for t in tensors))
    code = lib.bridge_fused_reduce(
        device,
        stream.cuda_stream,
        sem_bytes,
        lay_bytes,
        pointers,
        sizes,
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
    _launch(code, lib, stream, (*tensors, *ws_tensors), record_stream)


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
        desc_span_elems = (
            desc_offset
            + 1
            + sum((s - 1) * st for s, st in zip(desc_size, desc_stride, strict=True))
            if all(desc_size)
            else 0
        )
        desc_span_bytes = desc_span_elems * t.element_size()
        required = max(span, desc_span_bytes)
        if required > available:
            raise BridgeError(
                f"buffer {i} required span {required} B exceeds available storage {available} B"
            )
        spans.append(required)
        storage_ptrs.append(storage.data_ptr())
        ptrs.append(t.data_ptr())
        if decl.get("access") == "write":
            write_indices.append(i)

    # Descriptor access declarations do not prove runtime memory independence:
    # an output must never share storage with any input, and two outputs may
    # share storage only as disjoint byte intervals.
    write_set = set(write_indices)
    for i in write_indices:
        if spans[i] == 0:
            continue
        for j in range(len(tensors)):
            if j == i or storage_ptrs[i] != storage_ptrs[j]:
                continue
            if j not in write_set:
                raise BridgeError(f"output buffer {i} aliases input buffer {j} storage")
            if spans[j] > 0 and max(ptrs[i], ptrs[j]) < min(
                ptrs[i] + spans[i], ptrs[j] + spans[j]
            ):
                raise BridgeError(f"output buffers {i} and {j} overlap in storage")

    # Explicitly validate logical-domain vs physical-layout agreement and
    # contiguous reduction stride.
    try:
        expected_outer = evaluate(semantic["outer"], packed_scalars)
        expected_red = evaluate(semantic["reduction_extent"], packed_scalars)
        layout_outer = math.prod(layout["outer"]["dims"])
        red_dims = layout["reduction"]["dims"]
        red_strides = layout["reduction"]["strides"]
    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError) as exc:
        raise BridgeError(
            f"composed_reduce_launch invalid extent or layout: {exc}"
        ) from exc
    if len(red_dims) != 1 or len(red_strides) != 1:
        raise BridgeError("composed_reduce_launch requires one reduction dimension")
    if red_strides[0] != 1 and red_dims[0] > 1:
        raise BridgeError(
            f"composed reduce: non-contiguous reduction layout (stride {red_strides[0]})"
        )
    if layout_outer != expected_outer:
        raise BridgeError(
            f"layout outer extent {layout_outer} disagrees with descriptor outer {expected_outer}"
        )
    if red_dims[0] != expected_red:
        raise BridgeError(
            f"layout reduction extent {red_dims[0]} disagrees with descriptor reduction_extent {expected_red}"
        )
    return device, ptrs, spans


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
    lib = _LIBRARY or library()
    _observe(lib, device)
    stream = _stream(device)
    count = len(tensors)
    pointers = (C.c_uint64 * count)(*ptrs)
    sizes = (C.c_uint64 * count)(*spans)
    code = lib.bridge_composed_reduce_launch(
        device,
        stream.cuda_stream,
        sem_bytes,
        lay_bytes,
        pointers,
        sizes,
        count,
        _i64_array(packed),
        len(packed),
        cand_bytes,
        1 if static_sizes else 0,
        *_numerics(contraction, exact_division),
    )
    _launch(code, lib, stream, tensors, record_stream)
