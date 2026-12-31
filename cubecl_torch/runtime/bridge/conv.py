"""Python runtime bridge wrappers for `cubek-convolution` native NHWC Conv2d
(forward, `dX`, `dW`) and fused-epilogue templates."""

import ctypes as C
import json
import math

import torch

from cubecl_torch.runtime import validation as _validation
from cubecl_torch.runtime.bridge.caches import _BoundedSnapshotCache
from cubecl_torch.runtime.bridge.candidates import _device_index, _span_bytes
from cubecl_torch.runtime.bridge.ffi import (
    STALE_HANDLE_ERROR,
    BridgeError,
    _check,
    _dtype_name,
    _launch,
    _observe,
    _read_owned_json,
    _stream,
    _u64_array,
    library,
)
from cubecl_torch.runtime.bridge.prepared import (
    get_prepared_contract,
    pop_prepared_contract,
    register_prepared_contract,
    validate_tensor_contract,
)

DEFAULT_CONV_SHORTLIST_BUDGET = 6

CONV_OP_FORWARD = 0
CONV_OP_BACKWARD_DATA = 1
CONV_OP_BACKWARD_WEIGHT = 2

_CONV_OP_MAP = {
    "forward": CONV_OP_FORWARD,
    "backward_data": CONV_OP_BACKWARD_DATA,
    "backward_weight": CONV_OP_BACKWARD_WEIGHT,
    CONV_OP_FORWARD: CONV_OP_FORWARD,
    CONV_OP_BACKWARD_DATA: CONV_OP_BACKWARD_DATA,
    CONV_OP_BACKWARD_WEIGHT: CONV_OP_BACKWARD_WEIGHT,
}

_NULL_U64_PTR = C.POINTER(C.c_uint64)()
_CONV_CANDIDATES_CACHE = _BoundedSnapshotCache(512)


def _parse_op(op) -> int:
    if op not in _CONV_OP_MAP:
        raise BridgeError(
            f"invalid conv op {op!r}: expected 'forward', 'backward_data', or 'backward_weight'"
        )
    return _CONV_OP_MAP[op]


def _numerics_flags(numerics) -> tuple[int, int]:
    if numerics is None:
        return 1, 0
    return (
        1 if getattr(numerics, "fp_contract", True) else 0,
        1 if getattr(numerics, "exact_division", False) else 0,
    )


def _desc_bytes(descriptor) -> bytes:
    if isinstance(descriptor, bytes):
        return descriptor
    if isinstance(descriptor, str):
        return descriptor.encode()
    return json.dumps(descriptor, sort_keys=True).encode()


def _tensor_span_bytes(t: torch.Tensor) -> int:
    if t.numel() == 0:
        return 0
    if t.is_contiguous():
        return t.nbytes
    return _span_bytes(t)


def is_capture_safe_conv_layout(t: torch.Tensor) -> bool:
    """True when 4D NHWC tensor ``t`` has non-overlapping non-broadcast strides."""
    if t.ndim != 4:
        return False
    shape = t.shape
    strides = t.stride()
    if 0 in shape:
        return True
    for dim, st in zip(shape, strides, strict=True):
        if dim > 1 and st == 0:
            return False
    # Check non-overlapping ascending stride order.
    pairs = sorted(
        ((st, dim) for dim, st in zip(shape, strides, strict=True) if dim > 1),
        key=lambda x: x[0],
    )
    span = 1
    for st, dim in pairs:
        if st < span:
            return False
        span = st * dim
    return True


def materialize_capture_safe_conv_operand(t: torch.Tensor) -> torch.Tensor:
    """Return NHWC tensor ``t`` zero-copy when capture-safe, else contiguous."""
    if is_capture_safe_conv_layout(t):
        return t
    return t.contiguous()


def conv_candidates(
    device,
    op,
    lhs_shape,
    lhs_strides,
    rhs_shape,
    rhs_strides,
    out_shape,
    out_strides,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    lhs_dtype,
    rhs_dtype,
    out_dtype,
    acc_dtype=torch.float32,
    *,
    has_bias: bool = False,
    reading_tf32: bool = False,
    has_sink: bool = False,
    budget: int = DEFAULT_CONV_SHORTLIST_BUDGET,
) -> list[dict]:
    """Query and rank deduplicated legal CubeK NHWC Conv2d candidates on CPU."""
    dev = _device_index(device)
    op_code = _parse_op(op)
    l_shape = tuple(int(x) for x in lhs_shape)
    l_strides = tuple(int(x) for x in lhs_strides)
    r_shape = tuple(int(x) for x in rhs_shape)
    r_strides = tuple(int(x) for x in rhs_strides)
    o_shape = tuple(int(x) for x in out_shape)
    o_strides = tuple(int(x) for x in out_strides)
    if len(l_shape) != 4 or len(r_shape) != 4 or len(o_shape) != 4:
        raise BridgeError("conv2d operands must be 4D NHWC tensors")
    if 0 in l_shape or 0 in r_shape or 0 in o_shape:
        return []

    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = int(dilation[0]), int(dilation[1])

    l_dt = (
        _dtype_name(lhs_dtype) if isinstance(lhs_dtype, torch.dtype) else str(lhs_dtype)
    )
    r_dt = (
        _dtype_name(rhs_dtype) if isinstance(rhs_dtype, torch.dtype) else str(rhs_dtype)
    )
    o_dt = (
        _dtype_name(out_dtype) if isinstance(out_dtype, torch.dtype) else str(out_dtype)
    )
    a_dt = (
        _dtype_name(acc_dtype) if isinstance(acc_dtype, torch.dtype) else str(acc_dtype)
    )
    cache_key = (
        dev,
        op_code,
        l_shape,
        l_strides,
        r_shape,
        r_strides,
        o_shape,
        o_strides,
        (sh, sw, ph, pw, dh, dw),
        l_dt,
        r_dt,
        o_dt,
        a_dt,
        bool(has_bias),
        bool(reading_tf32),
        bool(has_sink),
        int(budget),
    )

    def _compute():
        lib = library()
        out_ptr = C.c_void_p()
        _check(
            lib,
            lib.bridge_conv_candidates(
                dev,
                op_code,
                _u64_array(l_shape),
                _u64_array(l_strides),
                _u64_array(r_shape),
                _u64_array(r_strides),
                _u64_array(o_shape),
                _u64_array(o_strides),
                sh,
                sw,
                ph,
                pw,
                dh,
                dw,
                l_dt.encode(),
                r_dt.encode(),
                o_dt.encode(),
                a_dt.encode(),
                1 if has_bias else 0,
                1 if reading_tf32 else 0,
                1 if has_sink else 0,
                int(budget),
                C.byref(out_ptr),
            ),
        )
        return tuple(_read_owned_json(lib, out_ptr))

    return list(_CONV_CANDIDATES_CACHE.get_or_compute(cache_key, _compute))


def prepare_conv(
    op,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    candidate_name: str,
    *,
    bias: torch.Tensor | None = None,
    reading_tf32: bool = False,
    numerics=None,
) -> int:
    """Prepare a compiled standalone CubeK NHWC Conv2d handle; returns ``handle_id``."""
    op_code = _parse_op(op)
    if not (lhs.is_cuda and rhs.is_cuda and out.is_cuda):
        raise BridgeError("conv tensors must be CUDA tensors")
    dev = lhs.device.index
    if rhs.device.index != dev or out.device.index != dev:
        raise BridgeError("conv tensors must be on the same CUDA device")
    if lhs.ndim != 4 or rhs.ndim != 4 or out.ndim != 4:
        raise BridgeError("conv tensors must be 4D NHWC tensors")
    if bias is not None:
        if not bias.is_cuda or bias.device.index != dev:
            raise BridgeError(f"conv bias tensor must be on cuda:{dev}")
        if bias.ndim != 1 or not bias.is_contiguous():
            raise BridgeError("conv bias must be a 1D contiguous tensor")
        if bias.dtype != out.dtype:
            raise BridgeError(
                f"conv bias dtype {bias.dtype} != output dtype {out.dtype}"
            )
        if bias.shape[0] != out.shape[3]:
            raise BridgeError(
                f"conv bias length {bias.shape[0]} != output channels {out.shape[3]}"
            )

    lib = library()
    _observe(lib, dev)
    stream_handle = _stream(dev).cuda_stream
    contraction, precise_div = _numerics_flags(numerics)
    bias_ptr = bias.data_ptr() if bias is not None else 0
    bias_bytes = _tensor_span_bytes(bias) if bias is not None else 0

    handle_out = C.c_uint64(0)
    _check(
        lib,
        lib.bridge_prepare_conv(
            dev,
            stream_handle,
            op_code,
            lhs.data_ptr(),
            _tensor_span_bytes(lhs),
            _u64_array(lhs.shape),
            _u64_array(lhs.stride()),
            rhs.data_ptr(),
            _tensor_span_bytes(rhs),
            _u64_array(rhs.shape),
            _u64_array(rhs.stride()),
            bias_ptr,
            bias_bytes,
            out.data_ptr(),
            _tensor_span_bytes(out),
            _u64_array(out.shape),
            _u64_array(out.stride()),
            int(stride[0]),
            int(stride[1]),
            int(padding[0]),
            int(padding[1]),
            int(dilation[0]),
            int(dilation[1]),
            _dtype_name(lhs.dtype).encode(),
            _dtype_name(rhs.dtype).encode(),
            _dtype_name(out.dtype).encode(),
            1 if reading_tf32 else 0,
            candidate_name.encode(),
            contraction,
            precise_div,
            C.byref(handle_out),
        ),
    )
    hid = int(handle_out.value)
    bias_spec = (
        (bias.dtype, tuple(bias.shape), tuple(bias.stride()))
        if bias is not None
        else None
    )
    register_prepared_contract(
        dev,
        hid,
        (
            "conv",
            (lhs.dtype, tuple(lhs.shape), tuple(lhs.stride())),
            (rhs.dtype, tuple(rhs.shape), tuple(rhs.stride())),
            (out.dtype, tuple(out.shape), tuple(out.stride())),
            bias_spec,
        ),
    )
    return hid


def prepare_fused_conv(
    op,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out_shape,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    epilogue_descriptor,
    epilogue_input_id: str,
    epilogue_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...],
    candidate_name: str,
    *,
    acc_dtype: torch.dtype = torch.float32,
    reading_tf32: bool = False,
    numerics=None,
) -> int:
    """Prepare a compiled fused-epilogue CubeK NHWC Conv2d handle; returns ``handle_id``."""
    op_code = _parse_op(op)
    if not (lhs.is_cuda and rhs.is_cuda):
        raise BridgeError("fused conv inputs must be CUDA tensors")
    dev = lhs.device.index
    if rhs.device.index != dev:
        raise BridgeError("fused conv lhs and rhs must be on the same CUDA device")
    o_shape = tuple(int(x) for x in out_shape)
    if lhs.ndim != 4 or rhs.ndim != 4 or len(o_shape) != 4:
        raise BridgeError("fused conv operands and out_shape must be 4D NHWC")
    _validation.validate_fused_epilogue_contract(
        epilogue_descriptor,
        epilogue_tensors,
        math.prod(o_shape),
        dev,
        error_cls=BridgeError,
    )

    lib = library()
    _observe(lib, dev)
    stream_handle = _stream(dev).cuda_stream
    contraction, precise_div = _numerics_flags(numerics)
    ep_ptrs = [t.data_ptr() for t in epilogue_tensors]
    ep_bytes = [_tensor_span_bytes(t) for t in epilogue_tensors]
    ep_count = len(epilogue_tensors)

    handle_out = C.c_uint64(0)
    _check(
        lib,
        lib.bridge_prepare_fused_conv(
            dev,
            stream_handle,
            op_code,
            lhs.data_ptr(),
            _tensor_span_bytes(lhs),
            _u64_array(lhs.shape),
            _u64_array(lhs.stride()),
            rhs.data_ptr(),
            _tensor_span_bytes(rhs),
            _u64_array(rhs.shape),
            _u64_array(rhs.stride()),
            _u64_array(o_shape),
            int(stride[0]),
            int(stride[1]),
            int(padding[0]),
            int(padding[1]),
            int(dilation[0]),
            int(dilation[1]),
            _dtype_name(lhs.dtype).encode(),
            _dtype_name(rhs.dtype).encode(),
            _dtype_name(acc_dtype).encode(),
            1 if reading_tf32 else 0,
            candidate_name.encode(),
            _desc_bytes(epilogue_descriptor),
            epilogue_input_id.encode(),
            _u64_array(ep_ptrs) if ep_count else _NULL_U64_PTR,
            _u64_array(ep_bytes) if ep_count else _NULL_U64_PTR,
            ep_count,
            contraction,
            precise_div,
            C.byref(handle_out),
        ),
    )
    hid = int(handle_out.value)
    register_prepared_contract(
        dev,
        hid,
        (
            "fused_conv",
            (lhs.dtype, tuple(lhs.shape), tuple(lhs.stride())),
            (rhs.dtype, tuple(rhs.shape), tuple(rhs.stride())),
            tuple(
                (t.dtype, tuple(t.shape), tuple(t.stride())) for t in epilogue_tensors
            ),
        ),
    )
    return hid


def _launch_prepared_conv_unchecked(
    handle_id: int,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    epilogue_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    epilogue_ptrs_bytes: tuple[list[int], list[int]] | None = None,
    record_stream=None,
) -> int:
    """Trusted internal hot-path launcher for Inductor runtimes whose bounded
    caches already verified exact ``(dev, dtype, shape, stride, align, alias)``
    compatibility before handle lookup."""
    dev = lhs.device.index
    lib = library()
    _observe(lib, dev)
    stream_obj = _stream(dev)
    stream_handle = stream_obj.cuda_stream

    bias_ptr = bias.data_ptr() if bias is not None else 0
    bias_bytes = _tensor_span_bytes(bias) if bias is not None else 0
    out_ptr = out.data_ptr() if out is not None else 0
    out_bytes = _tensor_span_bytes(out) if out is not None else 0
    ep_count = len(epilogue_tensors)
    if epilogue_ptrs_bytes is not None:
        ep_ptrs, ep_bytes = epilogue_ptrs_bytes
    else:
        ep_ptrs = [t.data_ptr() for t in epilogue_tensors]
        ep_bytes = [_tensor_span_bytes(t) for t in epilogue_tensors]

    code = lib.bridge_launch_prepared_conv(
        dev,
        stream_handle,
        int(handle_id),
        lhs.data_ptr(),
        _tensor_span_bytes(lhs),
        rhs.data_ptr(),
        _tensor_span_bytes(rhs),
        bias_ptr,
        bias_bytes,
        out_ptr,
        out_bytes,
        _u64_array(ep_ptrs) if ep_count else _NULL_U64_PTR,
        _u64_array(ep_bytes) if ep_count else _NULL_U64_PTR,
        ep_count,
    )
    if code == STALE_HANDLE_ERROR:
        pop_prepared_contract(dev, int(handle_id))
        return STALE_HANDLE_ERROR
    tensors = [lhs, rhs]
    if bias is not None:
        tensors.append(bias)
    if out is not None:
        tensors.append(out)
    tensors.extend(epilogue_tensors)
    _launch(code, lib, stream_obj, tensors, record_stream)
    return 0


def launch_prepared_conv(
    handle_id: int,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    epilogue_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    epilogue_ptrs_bytes: tuple[list[int], list[int]] | None = None,
    record_stream=None,
) -> int:
    """Launch a prepared standalone or fused-epilogue CubeK NHWC Conv2d handle
    after validating device, dtype, shape, stride, and bias compatibility.

    Returns ``0`` on success or ``STALE_HANDLE_ERROR`` (2) if evicted.
    """
    if not lhs.is_cuda or not rhs.is_cuda:
        raise BridgeError("conv inputs must be CUDA tensors")
    dev = lhs.device.index
    if rhs.device.index != dev:
        raise BridgeError(f"conv rhs on {rhs.device}, expected cuda:{dev}")

    contract = get_prepared_contract(dev, int(handle_id))
    if contract is not None:
        kind = contract[0]
        if kind == "conv":
            _, lhs_spec, rhs_spec, out_spec, bias_spec = contract
            validate_tensor_contract("lhs", lhs, dev, lhs_spec)
            validate_tensor_contract("rhs", rhs, dev, rhs_spec)
            if out is None:
                raise BridgeError("standalone prepared conv requires 'out' tensor")
            if epilogue_tensors:
                raise BridgeError(
                    "standalone prepared conv does not accept epilogue_tensors"
                )
            validate_tensor_contract("out", out, dev, out_spec)
            if bias_spec is None:
                if bias is not None:
                    raise BridgeError(
                        "conv handle prepared without bias cannot receive bias at launch"
                    )
            else:
                if bias is None:
                    raise BridgeError(
                        "conv handle prepared with bias requires bias tensor at launch"
                    )
                if bias.ndim != 1 or not bias.is_contiguous():
                    raise BridgeError("conv bias must be a 1D contiguous tensor")
                validate_tensor_contract("bias", bias, dev, bias_spec)
        elif kind == "fused_conv":
            _, lhs_spec, rhs_spec, ep_specs = contract
            validate_tensor_contract("lhs", lhs, dev, lhs_spec)
            validate_tensor_contract("rhs", rhs, dev, rhs_spec)
            if out is not None or bias is not None:
                raise BridgeError(
                    "fused prepared conv does not accept 'out' or 'bias' tensors"
                )
            if len(epilogue_tensors) != len(ep_specs):
                raise BridgeError(
                    f"fused prepared conv expected {len(ep_specs)} epilogue tensors, "
                    f"got {len(epilogue_tensors)}"
                )
            for idx, (t, spec) in enumerate(
                zip(epilogue_tensors, ep_specs, strict=True)
            ):
                validate_tensor_contract(f"epilogue[{idx}]", t, dev, spec)
        else:
            raise BridgeError(
                f"prepared handle {handle_id} is {kind!r}, not a conv handle"
            )
    else:
        if out is not None and (not out.is_cuda or out.device.index != dev):
            raise BridgeError(f"conv out on {out.device}, expected cuda:{dev}")
        if bias is not None and (not bias.is_cuda or bias.device.index != dev):
            raise BridgeError(f"conv bias on {bias.device}, expected cuda:{dev}")
        for idx, t in enumerate(epilogue_tensors):
            if not t.is_cuda or t.device.index != dev:
                raise BridgeError(
                    f"conv epilogue[{idx}] on {t.device}, expected cuda:{dev}"
                )

    if epilogue_ptrs_bytes is not None:
        ep_ptrs, ep_bytes = epilogue_ptrs_bytes
        exp_ptrs = [t.data_ptr() for t in epilogue_tensors]
        exp_bytes = [_tensor_span_bytes(t) for t in epilogue_tensors]
        if list(ep_ptrs) != exp_ptrs or list(ep_bytes) != exp_bytes:
            raise BridgeError(
                "epilogue_ptrs_bytes does not match epilogue_tensors pointers/spans"
            )

    return _launch_prepared_conv_unchecked(
        handle_id,
        lhs,
        rhs,
        bias=bias,
        out=out,
        epilogue_tensors=epilogue_tensors,
        epilogue_ptrs_bytes=None,
        record_stream=record_stream,
    )
