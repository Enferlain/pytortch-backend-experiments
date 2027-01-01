"""Prepared-handle lifecycle: prepare, warm launch, release, and count APIs."""

import ctypes as C
import json
import threading

from cubecl_torch.runtime import validation as _validation
from cubecl_torch.runtime.bridge import ffi as _ffi
from cubecl_torch.runtime.bridge.candidates import (
    SUPPORTED_FLOATS,
    _device_index,
    _fused_reduce_candidates_entry,
    _reduce_candidates_entry,
    _span_bytes,
    _validate_workspace_tensor,
    _workspace_args_indexed,
    allocate_workspace,
)
from cubecl_torch.runtime.bridge.ffi import (
    ALIGNMENT,
    STALE_HANDLE_ERROR,
    BridgeError,
    _check,
    _device,
    _dtype_name_and_bytes,
    _i64_array,
    _launch,
    _numerics,
    _observe,
    _pack_scalars,
    _stream,
    _u64_array,
)
from cubecl_torch.runtime.bridge.launch import _validate_composed_runtime

# Per-device bounded thread-safe registry of prepared matmul/conv tensor
# contracts for public `launch_prepared_{matmul,conv}` ABI validation (device,
# dtype, shape, stride, bias, workspace). Per-device cap (>= native
# MAX_PREPARED_HANDLES=1024) matches native `PreparedTable` topology so
# activity on one GPU never evicts still-live contracts on another GPU.
_CONTRACT_LOCK = threading.Lock()
_PREPARED_CONTRACTS: dict[int, dict[int, tuple]] = {}
_MAX_PREPARED_CONTRACTS_PER_DEVICE = 2048


def register_prepared_contract(dev, handle_id: int, contract: tuple) -> None:
    d = _device_index(dev)
    hid = int(handle_id)
    with _CONTRACT_LOCK:
        per_dev = _PREPARED_CONTRACTS.setdefault(d, {})
        if len(per_dev) >= _MAX_PREPARED_CONTRACTS_PER_DEVICE:
            per_dev.pop(next(iter(per_dev)), None)
        per_dev[hid] = contract


def get_prepared_contract(dev, handle_id: int) -> tuple | None:
    d = _device_index(dev)
    hid = int(handle_id)
    with _CONTRACT_LOCK:
        per_dev = _PREPARED_CONTRACTS.get(d)
        if per_dev is None or hid not in per_dev:
            return None
        contract = per_dev.pop(hid)
        per_dev[hid] = contract
        return contract


def pop_prepared_contract(dev, handle_id: int) -> None:
    d = _device_index(dev)
    with _CONTRACT_LOCK:
        per_dev = _PREPARED_CONTRACTS.get(d)
        if per_dev is not None:
            per_dev.pop(int(handle_id), None)


def validate_tensor_contract(name: str, tensor, dev: int, expected_spec: tuple) -> None:
    exp_dtype, exp_shape, exp_stride = expected_spec
    if not tensor.is_cuda or tensor.device.index != dev:
        raise BridgeError(f"{name} tensor on {tensor.device}, expected cuda:{dev}")
    if tensor.is_neg() or tensor.is_conj():
        raise BridgeError(f"{name} tensor cannot be a lazy neg or conj view")
    if tensor.dtype != exp_dtype:
        raise BridgeError(
            f"{name} tensor dtype {tensor.dtype}, expected prepared dtype {exp_dtype}"
        )
    if not _validation.layout_matches(
        tensor.shape, tensor.stride(), exp_shape, exp_stride
    ):
        raise BridgeError(
            f"{name} tensor layout {tuple(tensor.shape)}/{tuple(tensor.stride())} "
            f"incompatible with prepared layout {exp_shape}/{exp_stride}"
        )


def release_prepared(device, handle_id):
    """Releases a prepared handle from ``device``'s bounded handle table.

    Idempotent and safe during interpreter teardown.
    """
    dev = _device_index(device)
    if handle_id:
        pop_prepared_contract(dev, int(handle_id))
    lib = _ffi._LIBRARY
    if lib is None or not handle_id:
        return
    lib.bridge_release_prepared(dev, int(handle_id))


def prepared_count(device):
    """Returns the live handle count in ``device``'s bounded prepared table."""
    lib = _ffi._LIBRARY or _ffi.library()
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
    lib = _ffi._LIBRARY or _ffi.library()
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
    lib = _ffi._LIBRARY or _ffi.library()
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
    lib = _ffi._LIBRARY or _ffi.library()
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
    lib = _ffi._LIBRARY or _ffi.library()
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
        raise BridgeError("prepare_reduce takes float32, float64, float16 or bfloat16")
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
