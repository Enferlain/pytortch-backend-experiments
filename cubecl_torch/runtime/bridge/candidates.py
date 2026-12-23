"""CubeK plain, fused, and composed reduction candidate queries and workspace helpers."""

import ctypes as C
import json

import torch

from cubecl_torch.runtime import validation
from cubecl_torch.runtime.bridge import ffi as _ffi
from cubecl_torch.runtime.bridge.caches import _BoundedSnapshotCache
from cubecl_torch.runtime.bridge.ffi import (
    BridgeError,
    _check,
    _dtype_name,
    _i64_array,
    _pack_scalars,
    _read_owned_json,
    _read_owned_str,
    _u64_array,
)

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
        lib = _ffi._LIBRARY or _ffi.library()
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
        lib = _ffi._LIBRARY or _ffi.library()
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
        lib = _ffi._LIBRARY or _ffi.library()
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
        lib = _ffi._LIBRARY or _ffi.library()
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


SUPPORTED_FLOATS = frozenset(
    {torch.float32, torch.float64, torch.float16, torch.bfloat16}
)
