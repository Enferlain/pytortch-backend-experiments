"""Python runtime bridge wrappers for `cubek-sort` persistent bitonic sort kernels."""

import ctypes as C
import json

from cubecl_torch.runtime import validation
from cubecl_torch.runtime.bridge.candidates import _device_index
from cubecl_torch.runtime.bridge.ffi import (
    _NULL_I64_PTR,
    STALE_HANDLE_ERROR,
    BridgeError,
    _check,
    _i64_array,
    _launch,
    _observe,
    _stream,
    _u64_array,
    library,
)


def _desc_bytes(descriptor):
    if isinstance(descriptor, bytes):
        return descriptor
    if isinstance(descriptor, str):
        return descriptor.encode()
    return json.dumps(descriptor, sort_keys=True).encode()


def _numerics_flags(numerics):
    if numerics is None:
        return 1, 0
    return (
        1 if getattr(numerics, "fp_contract", True) else 0,
        1 if getattr(numerics, "exact_division", False) else 0,
    )


def sort_check(device, descriptor, outer_numel, sort_extent):
    """Validate that ``(descriptor, outer_numel, sort_extent)`` fits ``device``'s
    `cubek-sort` blueprint and shared-memory budget (raises ``BridgeError`` otherwise)."""
    lib = library()
    dev = _device_index(device)
    _check(
        lib,
        lib.bridge_sort_check(
            dev,
            _desc_bytes(descriptor),
            int(outer_numel),
            int(sort_extent),
        ),
    )


def prepare_sort(
    device,
    descriptor,
    outer_numel,
    sort_extent,
    *,
    static_sizes=False,
    numerics=None,
):
    """Prepare a sort handle on ``device``; returns ``handle_id``."""
    lib = library()
    dev = _device_index(device)
    _observe(lib, dev)
    contraction, precise_div = _numerics_flags(numerics)
    handle_out = C.c_uint64(0)
    _check(
        lib,
        lib.bridge_prepare_sort(
            dev,
            _desc_bytes(descriptor),
            int(outer_numel),
            int(sort_extent),
            1 if static_sizes else 0,
            contraction,
            precise_div,
            C.byref(handle_out),
        ),
    )
    return int(handle_out.value)


def _sort_launch_validated(
    device,
    descriptor_bytes,
    tensors,
    ptrs,
    nbytes,
    packed_scalars,
    outer_numel,
    sort_extent,
    *,
    static_sizes=False,
    numerics=None,
    record_stream=None,
):
    if outer_numel == 0 or sort_extent == 0:
        return
    lib = library()
    dev = _device_index(device)
    _observe(lib, dev)
    stream_obj = _stream(dev)
    stream_handle = stream_obj.cuda_stream
    contraction, precise_div = _numerics_flags(numerics)
    n_buf = len(ptrs)
    n_sc = len(packed_scalars)
    code = lib.bridge_sort_launch(
        dev,
        stream_handle,
        descriptor_bytes,
        _u64_array(ptrs),
        _u64_array(nbytes),
        n_buf,
        _i64_array(packed_scalars) if n_sc else _NULL_I64_PTR,
        n_sc,
        int(outer_numel),
        int(sort_extent),
        1 if static_sizes else 0,
        contraction,
        precise_div,
    )
    _launch(code, lib, stream_obj, tensors, record_stream)


def _launch_prepared_sort_validated(
    device,
    handle_id,
    tensors,
    ptrs,
    nbytes,
    packed_scalars,
    outer_numel,
    sort_extent,
    *,
    record_stream=None,
):
    if outer_numel == 0 or sort_extent == 0:
        return 0
    lib = library()
    dev = _device_index(device)
    _observe(lib, dev)
    stream_obj = _stream(dev)
    stream_handle = stream_obj.cuda_stream
    n_buf = len(ptrs)
    n_sc = len(packed_scalars)
    code = lib.bridge_launch_prepared_sort(
        dev,
        stream_handle,
        int(handle_id),
        _u64_array(ptrs),
        _u64_array(nbytes),
        n_buf,
        _i64_array(packed_scalars) if n_sc else _NULL_I64_PTR,
        n_sc,
        int(outer_numel),
        int(sort_extent),
    )
    if code == STALE_HANDLE_ERROR:
        return STALE_HANDLE_ERROR
    _launch(code, lib, stream_obj, tensors, record_stream)
    return 0


def sort_launch(
    descriptor,
    tensors,
    scalars,
    outer_numel,
    sort_extent,
    *,
    static_sizes=False,
    numerics=None,
    record_stream=None,
):
    """Direct bridge launch for a sort descriptor (enforces full runtime validation)."""
    if not tensors:
        raise BridgeError("sort requires at least one tensor")
    if isinstance(descriptor, dict):
        desc_dict = descriptor
        desc_b = _desc_bytes(descriptor)
    else:
        desc_b = _desc_bytes(descriptor)
        try:
            desc_dict = json.loads(desc_b.decode())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BridgeError(f"invalid sort descriptor JSON: {exc}") from exc
    dev, ptrs, nbytes, packed = validation.validate_bridged_direct_launch(
        "sort",
        desc_dict,
        tensors,
        scalars,
        int(outer_numel),
        int(sort_extent),
        error_cls=BridgeError,
    )
    _sort_launch_validated(
        dev,
        desc_b,
        tensors,
        ptrs,
        nbytes,
        packed,
        outer_numel,
        sort_extent,
        static_sizes=static_sizes,
        numerics=numerics,
        record_stream=record_stream,
    )
