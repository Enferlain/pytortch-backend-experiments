"""Python runtime bridge wrappers for `cubek-scan` (`SingleCube`, `SplitScan`, `MultiPass`)."""

import ctypes as C
import json

import torch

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


def scan_workspace_words(device, descriptor, outer_numel, scan_extent):
    """Return the required ``u64`` workspace word count for ``(outer_numel, scan_extent)``."""
    lib = library()
    dev = _device_index(device)
    out = C.c_uint64(0)
    _check(
        lib,
        lib.bridge_scan_workspace_words(
            dev,
            _desc_bytes(descriptor),
            int(outer_numel),
            int(scan_extent),
            C.byref(out),
        ),
    )
    return int(out.value)


def _numerics_flags(numerics):
    if numerics is None:
        return 1, 0
    return (
        1 if getattr(numerics, "fp_contract", True) else 0,
        1 if getattr(numerics, "exact_division", False) else 0,
    )


def prepare_scan(
    device,
    descriptor,
    outer_numel,
    scan_extent,
    *,
    static_sizes=False,
    numerics=None,
):
    """Prepare a scan handle on ``device``; returns ``(handle_id, ws_words)``."""
    lib = library()
    dev = _device_index(device)
    _observe(lib, dev)
    contraction, precise_div = _numerics_flags(numerics)
    handle_out = C.c_uint64(0)
    ws_out = C.c_uint64(0)
    _check(
        lib,
        lib.bridge_prepare_scan(
            dev,
            _desc_bytes(descriptor),
            int(outer_numel),
            int(scan_extent),
            1 if static_sizes else 0,
            contraction,
            precise_div,
            C.byref(handle_out),
            C.byref(ws_out),
        ),
    )
    return int(handle_out.value), int(ws_out.value)


def _scan_launch_validated(
    device,
    descriptor_bytes,
    tensors,
    ptrs,
    nbytes,
    packed_scalars,
    outer_numel,
    scan_extent,
    *,
    ws_words=0,
    static_sizes=False,
    numerics=None,
    record_stream=None,
):
    if outer_numel == 0 or scan_extent == 0:
        return
    lib = library()
    dev = _device_index(device)
    _observe(lib, dev)
    stream_obj = _stream(dev)
    stream_handle = stream_obj.cuda_stream
    ws_tensor = (
        torch.zeros(ws_words, dtype=torch.int64, device=torch.device("cuda", dev))
        if ws_words > 0
        else None
    )
    ws_ptr = ws_tensor.data_ptr() if ws_tensor is not None else 0
    ws_bytes = ws_words * 8 if ws_tensor is not None else 0
    contraction, precise_div = _numerics_flags(numerics)
    n_buf = len(ptrs)
    n_sc = len(packed_scalars)
    code = lib.bridge_scan_launch(
        dev,
        stream_handle,
        descriptor_bytes,
        _u64_array(ptrs),
        _u64_array(nbytes),
        n_buf,
        _i64_array(packed_scalars) if n_sc else _NULL_I64_PTR,
        n_sc,
        int(outer_numel),
        int(scan_extent),
        ws_ptr,
        ws_bytes,
        1 if static_sizes else 0,
        contraction,
        precise_div,
    )
    _launch(code, lib, stream_obj, tensors, record_stream)


def _launch_prepared_scan_validated(
    device,
    handle_id,
    tensors,
    ptrs,
    nbytes,
    packed_scalars,
    outer_numel,
    scan_extent,
    *,
    ws_words=0,
    record_stream=None,
):
    if outer_numel == 0 or scan_extent == 0:
        return 0
    lib = library()
    dev = _device_index(device)
    _observe(lib, dev)
    stream_obj = _stream(dev)
    stream_handle = stream_obj.cuda_stream
    ws_tensor = (
        torch.zeros(ws_words, dtype=torch.int64, device=torch.device("cuda", dev))
        if ws_words > 0
        else None
    )
    ws_ptr = ws_tensor.data_ptr() if ws_tensor is not None else 0
    ws_bytes = ws_words * 8 if ws_tensor is not None else 0
    n_buf = len(ptrs)
    n_sc = len(packed_scalars)
    code = lib.bridge_launch_prepared_scan(
        dev,
        stream_handle,
        int(handle_id),
        _u64_array(ptrs),
        _u64_array(nbytes),
        n_buf,
        _i64_array(packed_scalars) if n_sc else _NULL_I64_PTR,
        n_sc,
        int(outer_numel),
        int(scan_extent),
        ws_ptr,
        ws_bytes,
    )
    if code == STALE_HANDLE_ERROR:
        return STALE_HANDLE_ERROR
    _launch(code, lib, stream_obj, tensors, record_stream)
    return 0


def scan_launch(
    descriptor,
    tensors,
    scalars,
    outer_numel,
    scan_extent,
    *,
    static_sizes=False,
    numerics=None,
    record_stream=None,
):
    """Direct bridge launch for a scan descriptor (enforces full runtime validation)."""
    if not tensors:
        raise BridgeError("scan requires at least one tensor")
    if isinstance(descriptor, dict):
        desc_dict = descriptor
        desc_b = _desc_bytes(descriptor)
    else:
        desc_b = _desc_bytes(descriptor)
        try:
            desc_dict = json.loads(desc_b.decode())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BridgeError(f"invalid scan descriptor JSON: {exc}") from exc
    dev, ptrs, nbytes, packed = validation.validate_bridged_direct_launch(
        "scan",
        desc_dict,
        tensors,
        scalars,
        int(outer_numel),
        int(scan_extent),
        error_cls=BridgeError,
    )
    ws_words = scan_workspace_words(dev, desc_b, outer_numel, scan_extent)
    _scan_launch_validated(
        dev,
        desc_b,
        tensors,
        ptrs,
        nbytes,
        packed,
        outer_numel,
        scan_extent,
        ws_words=ws_words,
        static_sizes=static_sizes,
        numerics=numerics,
        record_stream=record_stream,
    )
