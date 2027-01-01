"""Runtime preparation, bounded handle caching, zero-extent semantics, and
interleaved CUDA-graph autotuning for CubeCL native NHWC Conv2d templates."""

from __future__ import annotations

import ctypes as C
import hashlib
import json
from typing import Any

import torch

from cubecl_torch.compiler.nvrtc import Numerics
from cubecl_torch.inductor.matmul_runtime import (
    _alias_and_align_signature,
    _get_or_compile_zero_k_kernel,
    _is_device_capturing,
    _ptr_align_bucket,
    benchmark_cuda_callable_ms,
    specialize_epilogue_descriptor,
)
from cubecl_torch.runtime import bridge, fast_dispatch, trace
from cubecl_torch.runtime.bridge import ffi as _bridge_ffi
from cubecl_torch.runtime.bridge.caches import _BoundedSnapshotCache
from cubecl_torch.runtime.bridge.conv import (
    DEFAULT_CONV_SHORTLIST_BUDGET,
    conv_candidates,
    is_capture_safe_conv_layout,
    materialize_capture_safe_conv_operand,
    prepare_conv,
    prepare_fused_conv,
)
from cubecl_torch.runtime.bridge.conv import (
    _launch_prepared_conv_unchecked as launch_prepared_conv,
)
from cubecl_torch.runtime.bridge.ffi import STALE_HANDLE_ERROR, BridgeError

_ORIG_LAUNCH_PREPARED_CONV = launch_prepared_conv
_CONV_LAUNCH_PTRS: tuple[int, int] | None = None


def _conv_launch_ptrs() -> tuple[int, int]:
    """Lazily resolve C function pointers for direct conv prepared launches."""
    global _CONV_LAUNCH_PTRS
    if _CONV_LAUNCH_PTRS is None:
        lib = _bridge_ffi._LIBRARY or _bridge_ffi.library()
        _CONV_LAUNCH_PTRS = (
            int(C.cast(lib.bridge_launch_prepared_conv, C.c_void_p).value),
            int(C.cast(lib.bridge_last_error, C.c_void_p).value),
        )
    return _CONV_LAUNCH_PTRS


_DTYPE_FROM_NAME: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

_OP_TO_BRIDGE: dict[str, str] = {
    "conv2d": "forward",
    "conv2d_bwd_input": "backward_data",
    "conv2d_bwd_weight": "backward_weight",
}

_STANDALONE_CONV_HANDLE_CACHE = _BoundedSnapshotCache(512)
_FUSED_CONV_HANDLE_CACHE = _BoundedSnapshotCache(512)
_CONV_AUTOTUNE_BENCH_CACHE = _BoundedSnapshotCache(256)


def clear_conv_caches() -> None:
    """Clear Python-side conv prepared-handle and autotune benchmark caches."""
    _STANDALONE_CONV_HANDLE_CACHE.clear()
    _FUSED_CONV_HANDLE_CACHE.clear()
    _CONV_AUTOTUNE_BENCH_CACHE.clear()
    fast_dispatch.invalidate_conv_caches()


def _to_nhwc_view(t: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return ``(nhwc_tensor, copied)`` for a 4D PyTorch NCHW-shaped tensor.

    Channels-last tensors convert zero-copy via ``permute(0, 2, 3, 1)``.
    Contiguous NCHW tensors (or non-capture-safe layouts) materialize a
    channels-last copy on PyTorch's current stream / capture-pool allocator.
    """
    view = t.permute(0, 2, 3, 1)
    if is_capture_safe_conv_layout(view) and (
        view.shape[3] <= 1 or view.stride(3) == 1
    ):
        return view, False
    cl = t.to(memory_format=torch.channels_last)
    return materialize_capture_safe_conv_operand(cl.permute(0, 2, 3, 1)), True


def _compute_conv_out_shape_nhwc(
    bridge_op: str,
    lhs_nhwc: torch.Tensor,
    rhs_nhwc: torch.Tensor,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    out_nchw_shape: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    if out_nchw_shape is not None:
        n, c, h, w = out_nchw_shape
        return (int(n), int(h), int(w), int(c))
    if bridge_op == "forward":
        n, hi, wi, _ci = lhs_nhwc.shape
        co, kh, kw, _cig = rhs_nhwc.shape
        sh, sw = stride
        ph, pw = padding
        dh, dw = dilation
        ho = (hi + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        wo = (wi + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        return (int(n), int(ho), int(wo), int(co))
    raise BridgeError(f"explicit output shape required for {bridge_op}")


def _contraction_is_empty(
    bridge_op: str, lhs_nhwc: torch.Tensor, rhs_nhwc: torch.Tensor
) -> bool:
    if bridge_op == "forward":
        return (
            lhs_nhwc.shape[3] == 0
            or lhs_nhwc.shape[1] == 0
            or lhs_nhwc.shape[2] == 0
            or rhs_nhwc.shape[1] == 0
            or rhs_nhwc.shape[2] == 0
        )
    if bridge_op == "backward_data":
        return (
            lhs_nhwc.shape[3] == 0
            or rhs_nhwc.shape[1] == 0
            or rhs_nhwc.shape[2] == 0
            or lhs_nhwc.shape[1] == 0
            or lhs_nhwc.shape[2] == 0
        )
    # backward_weight: contracts over (N, H_out, W_out)
    return (
        lhs_nhwc.shape[0] == 0
        or rhs_nhwc.shape[1] == 0
        or rhs_nhwc.shape[2] == 0
        or lhs_nhwc.shape[1] == 0
        or lhs_nhwc.shape[2] == 0
    )


def _pick_conv_candidate_info(
    device: int,
    bridge_op: str,
    lhs_nhwc: torch.Tensor,
    rhs_nhwc: torch.Tensor,
    out_shape_nhwc: tuple[int, int, int, int],
    out_strides_nhwc: tuple[int, int, int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    out_dtype: torch.dtype,
    acc_dtype: torch.dtype,
    *,
    allow_tf32: bool,
    has_sink: bool,
    preferred_name: str | None,
) -> dict[str, Any]:
    cands = conv_candidates(
        device,
        bridge_op,
        lhs_nhwc.shape,
        lhs_nhwc.stride(),
        rhs_nhwc.shape,
        rhs_nhwc.stride(),
        out_shape_nhwc,
        out_strides_nhwc,
        stride,
        padding,
        dilation,
        lhs_nhwc.dtype,
        rhs_nhwc.dtype,
        out_dtype,
        acc_dtype,
        has_bias=False,
        reading_tf32=allow_tf32 and lhs_nhwc.dtype == torch.float32,
        has_sink=has_sink,
        budget=0,
    )
    if not cands:
        raise BridgeError(
            f"no legal CubeK conv candidate for op={bridge_op}, "
            f"lhs={tuple(lhs_nhwc.shape)}/{lhs_nhwc.dtype}, "
            f"rhs={tuple(rhs_nhwc.shape)}/{rhs_nhwc.dtype}, "
            f"out={out_shape_nhwc}/{out_dtype}, has_sink={has_sink}"
        )
    if preferred_name is not None:
        for c in cands:
            if c["name"] == preferred_name:
                return c
    return cands[0]


class _ConvStandaloneRunner(fast_dispatch.TemplateDispatchBase):
    """PEP 590 vectorcall callable for standalone CubeK NHWC Conv2d templates."""

    def __init__(
        self,
        *,
        bridge_op: str,
        device_index: int,
        out_dt: torch.dtype,
        acc_dt: torch.dtype,
        num: Numerics,
        stride_2: tuple[int, int],
        padding_2: tuple[int, int],
        dilation_2: tuple[int, int],
        allow_tf32: bool,
        candidate_name: str | None,
    ) -> None:
        self._bridge_op = bridge_op
        self._device_index = int(device_index)
        self._out_dt = out_dt
        self._acc_dt = acc_dt
        self._num = num
        self._stride_2 = stride_2
        self._padding_2 = padding_2
        self._dilation_2 = dilation_2
        self._allow_tf32 = bool(allow_tf32)
        self._candidate_name = candidate_name
        self._fast_enabled = bool(
            self._template_init(
                fast_dispatch.TEMPLATE_CONV_STANDALONE,
                self._device_index,
                3,
                0,
                0,
            )
        )

    def _call_slow(
        self, lhs: torch.Tensor, rhs: torch.Tensor, out: torch.Tensor
    ) -> None:
        epoch = fast_dispatch.conv_cache_epoch()
        if any(t.is_neg() or t.is_conj() for t in (lhs, rhs, out)):
            raise BridgeError("conv tensors cannot be lazy neg or conj views")
        if out.numel() == 0:
            return
        lhs_nhwc, lhs_copied = _to_nhwc_view(lhs)
        rhs_nhwc, rhs_copied = _to_nhwc_view(rhs)
        if _contraction_is_empty(self._bridge_op, lhs_nhwc, rhs_nhwc):
            out.zero_()
            return
        out_view = out.permute(0, 2, 3, 1)
        if is_capture_safe_conv_layout(out_view) and (
            out_view.shape[3] <= 1 or out_view.stride(3) == 1
        ):
            out_nhwc = out_view
            out_copied = False
        else:
            out_nhwc = torch.empty(
                (out.shape[0], out.shape[2], out.shape[3], out.shape[1]),
                device=out.device,
                dtype=out.dtype,
            )
            out_copied = True

        dev = lhs_nhwc.device.index
        reading_tf32 = bool(self._allow_tf32 and lhs_nhwc.dtype == torch.float32)
        cache_key = (
            dev,
            self._bridge_op,
            tuple(lhs_nhwc.shape),
            tuple(lhs_nhwc.stride()),
            tuple(rhs_nhwc.shape),
            tuple(rhs_nhwc.stride()),
            tuple(out_nhwc.shape),
            tuple(out_nhwc.stride()),
            self._stride_2,
            self._padding_2,
            self._dilation_2,
            lhs_nhwc.dtype,
            rhs_nhwc.dtype,
            out_nhwc.dtype,
            reading_tf32,
            self._candidate_name,
            bool(self._num.fp_contract),
            bool(self._num.exact_division),
            _ptr_align_bucket(lhs_nhwc),
            _ptr_align_bucket(rhs_nhwc),
            _ptr_align_bucket(out_nhwc),
        )

        def _prepare() -> int:
            if _is_device_capturing(dev):
                raise BridgeError(
                    "cold CubeK conv template preparation inside CUDA graph capture is refused; "
                    "warm up outside capture first"
                )
            cand = _pick_conv_candidate_info(
                dev,
                self._bridge_op,
                lhs_nhwc,
                rhs_nhwc,
                tuple(out_nhwc.shape),
                tuple(out_nhwc.stride()),
                self._stride_2,
                self._padding_2,
                self._dilation_2,
                self._out_dt,
                self._acc_dt,
                allow_tf32=self._allow_tf32,
                has_sink=False,
                preferred_name=self._candidate_name,
            )
            return prepare_conv(
                self._bridge_op,
                lhs_nhwc,
                rhs_nhwc,
                out_nhwc,
                self._stride_2,
                self._padding_2,
                self._dilation_2,
                cand["name"],
                reading_tf32=reading_tf32,
                numerics=self._num,
            )

        handle_id = _STANDALONE_CONV_HANDLE_CACHE.get_or_compute(cache_key, _prepare)
        status = launch_prepared_conv(handle_id, lhs_nhwc, rhs_nhwc, out=out_nhwc)
        if status == STALE_HANDLE_ERROR:
            _STANDALONE_CONV_HANDLE_CACHE.pop(cache_key, None)
            handle_id = _STANDALONE_CONV_HANDLE_CACHE.get_or_compute(
                cache_key, _prepare
            )
            status = launch_prepared_conv(handle_id, lhs_nhwc, rhs_nhwc, out=out_nhwc)
            if status != 0:
                raise BridgeError("conv launch failed after stale-handle reprepare")
        if out_copied:
            out.copy_(out_nhwc.permute(0, 3, 1, 2))
            return

        # Register immutable zero-copy channels-last contract (original NCHW
        # tensors share exact data_ptr and span_bytes with their NHWC permute).
        if (
            self._fast_enabled
            and not lhs_copied
            and not rhs_copied
            and dev == self._device_index
            and launch_prepared_conv is _ORIG_LAUNCH_PREPARED_CONV
            and not trace.enabled()
            and not _is_device_capturing(dev)
        ):
            lptr, eptr = _conv_launch_ptrs()
            self._template_register(
                epoch,
                int(handle_id),
                lptr,
                eptr,
                BridgeError,
                (),
                (lhs, rhs, out),
                (),
                1 if bridge.RECORD_STREAM else 0,
            )


class _ConvFusedRunner(fast_dispatch.TemplateDispatchBase):
    """PEP 590 vectorcall callable for fused-epilogue CubeK NHWC Conv2d templates."""

    def __init__(
        self,
        *,
        bridge_op: str,
        device_index: int,
        out_dt: torch.dtype,
        acc_dt: torch.dtype,
        num: Numerics,
        stride_2: tuple[int, int],
        padding_2: tuple[int, int],
        dilation_2: tuple[int, int],
        allow_tf32: bool,
        candidate_name: str | None,
        epilogue_descriptor: dict[str, Any],
        epilogue_input_id: str,
        zero_k_descriptor: dict[str, Any] | None,
    ) -> None:
        self._bridge_op = bridge_op
        self._device_index = int(device_index)
        self._out_dt = out_dt
        self._acc_dt = acc_dt
        self._num = num
        self._stride_2 = stride_2
        self._padding_2 = padding_2
        self._dilation_2 = dilation_2
        self._allow_tf32 = bool(allow_tf32)
        self._candidate_name = candidate_name
        self._epilogue_descriptor = epilogue_descriptor
        self._epilogue_input_id = epilogue_input_id
        self._zero_k_descriptor = zero_k_descriptor
        desc_has_scalars = bool(epilogue_descriptor.get("scalars"))
        template_desc_json = json.dumps(epilogue_descriptor, sort_keys=True)
        self._template_desc_hash = hashlib.sha256(
            template_desc_json.encode()
        ).hexdigest()
        self._static_desc_json = None if desc_has_scalars else template_desc_json
        self._static_desc_hash = None if desc_has_scalars else self._template_desc_hash
        self._num_epilogue = len(epilogue_descriptor.get("buffers") or ())
        self._num_user_scalars = len(epilogue_descriptor.get("scalars") or ())
        self._fast_enabled = bool(
            self._template_init(
                fast_dispatch.TEMPLATE_CONV_FUSED,
                self._device_index,
                2 + self._num_epilogue,
                4 + self._num_user_scalars,
                self._num_epilogue,
            )
        )

    def _call_slow(
        self,
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        out_nchw_shape: tuple[int, int, int, int],
        scalars: tuple[int, ...],
        *epilogue_tensors: torch.Tensor,
    ) -> None:
        epoch = fast_dispatch.conv_cache_epoch()
        if (
            lhs.is_neg()
            or lhs.is_conj()
            or rhs.is_neg()
            or rhs.is_conj()
            or any(t.is_neg() or t.is_conj() for t in epilogue_tensors)
        ):
            raise BridgeError("conv tensors cannot be lazy neg or conj views")
        out_nchw_int = (
            int(out_nchw_shape[0]),
            int(out_nchw_shape[1]),
            int(out_nchw_shape[2]),
            int(out_nchw_shape[3]),
        )
        out_nhwc_shape = (
            out_nchw_int[0],
            out_nchw_int[2],
            out_nchw_int[3],
            out_nchw_int[1],
        )
        if 0 in out_nhwc_shape:
            return
        lhs_nhwc, lhs_copied = _to_nhwc_view(lhs)
        rhs_nhwc, rhs_copied = _to_nhwc_view(rhs)
        if _contraction_is_empty(self._bridge_op, lhs_nhwc, rhs_nhwc):
            if self._zero_k_descriptor is None:
                raise BridgeError("zero-K fused conv missing zero_k_descriptor")
            zk = _get_or_compile_zero_k_kernel(
                self._zero_k_descriptor, lhs_nhwc.device.index, self._num
            )
            zk(tuple(int(s) for s in scalars), *epilogue_tensors)
            return

        dev = lhs_nhwc.device.index
        reading_tf32 = bool(self._allow_tf32 and lhs_nhwc.dtype == torch.float32)
        alias_sig, align_sig, ep_ptrs, ep_bytes = _alias_and_align_signature(
            lhs_nhwc, rhs_nhwc, epilogue_tensors
        )
        scalar_vals = tuple(int(s) for s in scalars)
        if self._static_desc_hash is not None:
            desc_key: Any = self._static_desc_hash
        else:
            desc_key = (self._template_desc_hash, scalar_vals)
        cache_key = (
            dev,
            self._bridge_op,
            tuple(lhs_nhwc.shape),
            tuple(lhs_nhwc.stride()),
            tuple(rhs_nhwc.shape),
            tuple(rhs_nhwc.stride()),
            out_nhwc_shape,
            self._stride_2,
            self._padding_2,
            self._dilation_2,
            lhs_nhwc.dtype,
            rhs_nhwc.dtype,
            self._acc_dt,
            reading_tf32,
            self._candidate_name,
            bool(self._num.fp_contract),
            bool(self._num.exact_division),
            _ptr_align_bucket(lhs_nhwc),
            _ptr_align_bucket(rhs_nhwc),
            desc_key,
            tuple(tuple(t.shape) for t in epilogue_tensors),
            tuple(tuple(t.stride()) for t in epilogue_tensors),
            tuple(t.dtype for t in epilogue_tensors),
            alias_sig,
            align_sig,
        )

        def _prepare() -> int:
            if _is_device_capturing(dev):
                raise BridgeError(
                    "cold CubeK fused conv preparation inside CUDA graph capture is refused; "
                    "warm up outside capture first"
                )
            desc_json = (
                self._static_desc_json
                if self._static_desc_json is not None
                else specialize_epilogue_descriptor(
                    self._epilogue_descriptor, scalar_vals
                )
            )
            _, ho_, wo_, co_ = out_nhwc_shape
            out_nhwc_strides = (ho_ * wo_ * co_, wo_ * co_, co_, 1)
            cand = _pick_conv_candidate_info(
                dev,
                self._bridge_op,
                lhs_nhwc,
                rhs_nhwc,
                out_nhwc_shape,
                out_nhwc_strides,
                self._stride_2,
                self._padding_2,
                self._dilation_2,
                self._out_dt,
                self._acc_dt,
                allow_tf32=self._allow_tf32,
                has_sink=True,
                preferred_name=self._candidate_name,
            )
            return prepare_fused_conv(
                self._bridge_op,
                lhs_nhwc,
                rhs_nhwc,
                out_nhwc_shape,
                self._stride_2,
                self._padding_2,
                self._dilation_2,
                desc_json,
                self._epilogue_input_id,
                epilogue_tensors,
                cand["name"],
                acc_dtype=self._acc_dt,
                reading_tf32=reading_tf32,
                numerics=self._num,
            )

        handle_id = _FUSED_CONV_HANDLE_CACHE.get_or_compute(cache_key, _prepare)
        status = launch_prepared_conv(
            handle_id,
            lhs_nhwc,
            rhs_nhwc,
            epilogue_tensors=epilogue_tensors,
            epilogue_ptrs_bytes=(ep_ptrs, ep_bytes),
        )
        if status == STALE_HANDLE_ERROR:
            _FUSED_CONV_HANDLE_CACHE.pop(cache_key, None)
            handle_id = _FUSED_CONV_HANDLE_CACHE.get_or_compute(cache_key, _prepare)
            status = launch_prepared_conv(
                handle_id,
                lhs_nhwc,
                rhs_nhwc,
                epilogue_tensors=epilogue_tensors,
                epilogue_ptrs_bytes=(ep_ptrs, ep_bytes),
            )
            if status != 0:
                raise BridgeError(
                    "fused conv launch failed after stale-handle reprepare"
                )

        if (
            self._fast_enabled
            and not lhs_copied
            and not rhs_copied
            and dev == self._device_index
            and len(epilogue_tensors) == self._num_epilogue
            and len(scalar_vals) == self._num_user_scalars
            and launch_prepared_conv is _ORIG_LAUNCH_PREPARED_CONV
            and not trace.enabled()
            and not _is_device_capturing(dev)
        ):
            lptr, eptr = _conv_launch_ptrs()
            alias_zero = tuple(None if a is None else (a - 2) for a in alias_sig)
            self._template_register(
                epoch,
                int(handle_id),
                lptr,
                eptr,
                BridgeError,
                (*out_nchw_int, *scalar_vals),
                (lhs, rhs, *epilogue_tensors),
                alias_zero,
                1 if bridge.RECORD_STREAM else 0,
            )


def compile_conv_template(
    *,
    op_name: str,
    device_index: int,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    out_dtype: str,
    acc_dtype: str = "float32",
    allow_tf32: bool = False,
    candidate_name: str | None = None,
    numerics: Numerics | None = None,
    epilogue_descriptor: dict[str, Any] | None = None,
    epilogue_input_id: str = "v_acc",
    zero_k_descriptor: dict[str, Any] | None = None,
):
    """Build a callable executing a compiled CubeK native NHWC Conv2d template."""
    bridge_op = _OP_TO_BRIDGE[op_name]
    out_dt = _DTYPE_FROM_NAME[out_dtype]
    acc_dt = _DTYPE_FROM_NAME[acc_dtype]
    num = numerics if numerics is not None else Numerics()
    stride_2 = (int(stride[0]), int(stride[1]))
    padding_2 = (int(padding[0]), int(padding[1]))
    dilation_2 = (int(dilation[0]), int(dilation[1]))
    del groups  # Implicit in lhs/rhs channel shapes for cubek-convolution.

    if epilogue_descriptor is None:
        return _ConvStandaloneRunner(
            bridge_op=bridge_op,
            device_index=device_index,
            out_dt=out_dt,
            acc_dt=acc_dt,
            num=num,
            stride_2=stride_2,
            padding_2=padding_2,
            dilation_2=dilation_2,
            allow_tf32=allow_tf32,
            candidate_name=candidate_name,
        )

    return _ConvFusedRunner(
        bridge_op=bridge_op,
        device_index=device_index,
        out_dt=out_dt,
        acc_dt=acc_dt,
        num=num,
        stride_2=stride_2,
        padding_2=padding_2,
        dilation_2=dilation_2,
        allow_tf32=allow_tf32,
        candidate_name=candidate_name,
        epilogue_descriptor=epilogue_descriptor,
        epilogue_input_id=epilogue_input_id,
        zero_k_descriptor=zero_k_descriptor,
    )


def autotune_conv_candidates(
    *,
    device_index: int,
    op_name: str,
    lhs_shape_nchw: tuple[int, int, int, int],
    lhs_strides_nchw: tuple[int, int, int, int],
    rhs_shape_nchw: tuple[int, int, int, int],
    rhs_strides_nchw: tuple[int, int, int, int],
    out_shape_nchw: tuple[int, int, int, int],
    out_strides_nchw: tuple[int, int, int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    lhs_dtype: torch.dtype,
    rhs_dtype: torch.dtype,
    out_dtype: torch.dtype,
    acc_dtype: torch.dtype,
    allow_tf32: bool,
    numerics: Numerics,
    baseline_fn,
    epilogue_descriptor: dict[str, Any] | None = None,
    epilogue_input_id: str = "v_acc",
    epilogue_tensors_factory=None,
    scalar_values: tuple[int, ...] = (),
    budget: int = DEFAULT_CONV_SHORTLIST_BUDGET,
) -> tuple[str | None, float, float]:
    """Competitively benchmark top-K CubeK conv candidates against cuDNN (+ epilogue).

    Returns ``(winner_candidate_name_or_None, best_cubecl_ms, baseline_ms)``.
    """
    bridge_op = _OP_TO_BRIDGE[op_name]
    has_sink = epilogue_descriptor is not None
    reading_tf32 = bool(allow_tf32 and lhs_dtype == torch.float32)

    # Convert NCHW shapes/strides to NHWC for candidate listing.
    def _nchw_to_nhwc_shape(s):
        return (int(s[0]), int(s[2]), int(s[3]), int(s[1]))

    def _nchw_to_nhwc_strides(s):
        return (int(s[0]), int(s[2]), int(s[3]), int(s[1]))

    lhs_nhwc_shape = _nchw_to_nhwc_shape(lhs_shape_nchw)
    rhs_nhwc_shape = _nchw_to_nhwc_shape(rhs_shape_nchw)
    out_nhwc_shape = _nchw_to_nhwc_shape(out_shape_nchw)
    # Candidate listing uses contiguous NHWC strides when converting NCHW inputs.
    lhs_cand_strides = (
        _nchw_to_nhwc_strides(lhs_strides_nchw)
        if lhs_strides_nchw[1] == 1 or lhs_shape_nchw[1] <= 1
        else (
            lhs_nhwc_shape[1] * lhs_nhwc_shape[2] * lhs_nhwc_shape[3],
            lhs_nhwc_shape[2] * lhs_nhwc_shape[3],
            lhs_nhwc_shape[3],
            1,
        )
    )
    rhs_cand_strides = (
        _nchw_to_nhwc_strides(rhs_strides_nchw)
        if rhs_strides_nchw[1] == 1 or rhs_shape_nchw[1] <= 1
        else (
            rhs_nhwc_shape[1] * rhs_nhwc_shape[2] * rhs_nhwc_shape[3],
            rhs_nhwc_shape[2] * rhs_nhwc_shape[3],
            rhs_nhwc_shape[3],
            1,
        )
    )
    out_cand_strides = (
        out_nhwc_shape[1] * out_nhwc_shape[2] * out_nhwc_shape[3],
        out_nhwc_shape[2] * out_nhwc_shape[3],
        out_nhwc_shape[3],
        1,
    )

    desc_hash = (
        hashlib.sha256(
            json.dumps(epilogue_descriptor, sort_keys=True).encode()
        ).hexdigest()
        if epilogue_descriptor is not None
        else "standalone"
    )
    bench_key = (
        device_index,
        bridge_op,
        lhs_shape_nchw,
        lhs_strides_nchw,
        rhs_shape_nchw,
        rhs_strides_nchw,
        out_shape_nchw,
        out_strides_nchw,
        stride,
        padding,
        dilation,
        groups,
        lhs_dtype,
        rhs_dtype,
        out_dtype,
        acc_dtype,
        reading_tf32,
        bool(numerics.fp_contract),
        bool(numerics.exact_division),
        desc_hash,
        tuple(int(s) for s in scalar_values),
        int(budget),
    )
    cached = _CONV_AUTOTUNE_BENCH_CACHE.get(bench_key)
    if cached is not None:
        return cached

    cands = conv_candidates(
        device_index,
        bridge_op,
        lhs_nhwc_shape,
        lhs_cand_strides,
        rhs_nhwc_shape,
        rhs_cand_strides,
        out_nhwc_shape,
        out_cand_strides,
        stride,
        padding,
        dilation,
        lhs_dtype,
        rhs_dtype,
        out_dtype,
        acc_dtype,
        has_bias=False,
        reading_tf32=reading_tf32,
        has_sink=has_sink,
        budget=budget,
    )
    if not cands:
        res = (None, float("inf"), 0.0)
        _CONV_AUTOTUNE_BENCH_CACHE.get_or_compute(bench_key, lambda: res)
        return res

    dev = torch.device("cuda", device_index)
    if _is_device_capturing(device_index):
        raise BridgeError(
            "max-autotune conv benchmarking cannot run inside CUDA graph capture"
        )

    def _alloc_strided(shape, strides, dtype):
        max_off = sum((d - 1) * s for d, s in zip(shape, strides, strict=True) if d > 0)
        storage = torch.randn(max_off + 1, device=dev, dtype=dtype) * 0.1
        return torch.as_strided(storage, shape, strides)

    lhs_t = _alloc_strided(lhs_shape_nchw, lhs_strides_nchw, lhs_dtype)
    rhs_t = _alloc_strided(rhs_shape_nchw, rhs_strides_nchw, rhs_dtype)
    out_t = _alloc_strided(out_shape_nchw, out_strides_nchw, out_dtype)

    ep_tensors = (
        tuple(epilogue_tensors_factory(dev))
        if epilogue_tensors_factory is not None
        else ()
    )
    out_dt_name = bridge._dtype_name(out_dtype)
    acc_dt_name = bridge._dtype_name(acc_dtype)

    # Precompile all shortlisted candidates before any timed measurement so
    # long NVRTC compiles never let GPU clocks drop between baseline and candidates.
    compiled_candidates: list[tuple[str, Any]] = []
    for c in cands:
        cname = c["name"]
        try:
            runner = compile_conv_template(
                op_name=op_name,
                device_index=device_index,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                out_dtype=out_dt_name,
                acc_dtype=acc_dt_name,
                allow_tf32=allow_tf32,
                candidate_name=cname,
                numerics=numerics,
                epilogue_descriptor=epilogue_descriptor,
                epilogue_input_id=epilogue_input_id,
            )
            if has_sink:
                runner(lhs_t, rhs_t, out_shape_nchw, scalar_values, *ep_tensors)
            else:
                runner(lhs_t, rhs_t, out_t)
            torch.cuda.synchronize(dev)
            compiled_candidates.append((cname, runner))
        except Exception:  # noqa: BLE001, S112 - candidate refused at prepare/launch
            continue

    if not compiled_candidates:
        res = (None, float("inf"), 0.0)
        _CONV_AUTOTUNE_BENCH_CACHE.get_or_compute(bench_key, lambda: res)
        return res

    # Warm GPU across P-state hysteresis (~250 ms) before interleaved measurement.
    import time as _time

    with torch.cuda.device(dev):
        _w = torch.ones((2048, 2048), device=dev, dtype=torch.bfloat16) * 0.01
        _t0 = _time.perf_counter()
        while (_time.perf_counter() - _t0) < 0.25:
            for _ in range(8):
                _ = _w @ _w
            torch.cuda.synchronize(dev)

    base_rounds: list[float] = []
    cand_rounds: dict[str, list[float]] = {
        cname: [] for cname, _ in compiled_candidates
    }
    for _round_idx in range(2):
        base_rounds.append(
            benchmark_cuda_callable_ms(
                lambda: baseline_fn(lhs_t, rhs_t, out_t),
                device_index=device_index,
                warmup_iters=3,
                measure_iters=11,
            )
        )
        for cname, runner in compiled_candidates:
            try:
                if has_sink:
                    t_ms = benchmark_cuda_callable_ms(
                        lambda r=runner: r(
                            lhs_t, rhs_t, out_shape_nchw, scalar_values, *ep_tensors
                        ),
                        device_index=device_index,
                        warmup_iters=3,
                        measure_iters=11,
                    )
                else:
                    t_ms = benchmark_cuda_callable_ms(
                        lambda r=runner: r(lhs_t, rhs_t, out_t),
                        device_index=device_index,
                        warmup_iters=3,
                        measure_iters=11,
                    )
                cand_rounds[cname].append(t_ms)
            except Exception:  # noqa: BLE001
                cand_rounds[cname].append(float("inf"))

    baseline_ms = min(base_rounds)
    best_name: str | None = None
    best_ms = float("inf")
    for cname, times in cand_rounds.items():
        if not times:
            continue
        t_ms = max(times)
        if t_ms < best_ms:
            best_ms = t_ms
            best_name = cname

    # Require >= 2% margin over cuDNN (+ compiled CubeCL epilogue) to overcome jitter.
    winner = (
        best_name if (best_name is not None and best_ms < baseline_ms * 0.98) else None
    )
    res = (winner, best_ms, baseline_ms)
    _CONV_AUTOTUNE_BENCH_CACHE.get_or_compute(bench_key, lambda: res)
    return res
