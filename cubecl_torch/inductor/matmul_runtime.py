"""Runtime preparation, caching, zero-extent handling, and benchmarking for CubeCL matmul templates."""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import threading
from typing import Any

import torch

from cubecl_torch.compiler.nvrtc import Numerics
from cubecl_torch.runtime import bridge, fast_dispatch, trace
from cubecl_torch.runtime.bridge import ffi as _bridge_ffi
from cubecl_torch.runtime.bridge.caches import _BoundedSnapshotCache
from cubecl_torch.runtime.bridge.ffi import STALE_HANDLE_ERROR, BridgeError
from cubecl_torch.runtime.bridge.matmul import (
    DEFAULT_MATMUL_SHORTLIST_BUDGET,
    get_matmul_workspace,
    materialize_capture_safe_matmul_operand,
    matmul_candidates,
    prepare_fused_matmul,
    prepare_matmul,
)
from cubecl_torch.runtime.bridge.matmul import (
    _launch_prepared_matmul_unchecked as launch_prepared_matmul,
)

_ORIG_LAUNCH_PREPARED_MATMUL = launch_prepared_matmul
_MATMUL_LAUNCH_PTRS: tuple[int, int] | None = None


def _matmul_launch_ptrs() -> tuple[int, int]:
    """Lazily resolve C function pointers for direct matmul prepared launches."""
    global _MATMUL_LAUNCH_PTRS
    if _MATMUL_LAUNCH_PTRS is None:
        lib = _bridge_ffi._LIBRARY or _bridge_ffi.library()
        _MATMUL_LAUNCH_PTRS = (
            int(C.cast(lib.bridge_launch_prepared_matmul, C.c_void_p).value),
            int(C.cast(lib.bridge_last_error, C.c_void_p).value),
        )
    return _MATMUL_LAUNCH_PTRS


# Process-wide prepared handle cache keyed by concrete geometry, dtypes,
# numerics, candidate, epilogue descriptor hash, and runtime alias/alignment
# topology. Bounded to prevent unbounded CUDA context growth on dynamic shapes.
_STANDALONE_HANDLE_CACHE = _BoundedSnapshotCache(1024)
_FUSED_HANDLE_CACHE = _BoundedSnapshotCache(1024)
_ZERO_K_KERNEL_CACHE = _BoundedSnapshotCache(256)
_AUTOTUNE_CACHE_LOCK = threading.Lock()
_AUTOTUNE_BENCH_LOCK = threading.Lock()
_AUTOTUNE_BENCH_CACHE: dict[tuple[Any, ...], tuple[str | None, float]] = {}

_CANONICAL_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def resolve_dtype(dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    return _CANONICAL_DTYPES[str(dtype)]


def clear_matmul_caches() -> None:
    """Clear in-process matmul handle and autotune caches (for tests/reset)."""
    _STANDALONE_HANDLE_CACHE.clear()
    _FUSED_HANDLE_CACHE.clear()
    _ZERO_K_KERNEL_CACHE.clear()
    with _AUTOTUNE_CACHE_LOCK:
        _AUTOTUNE_BENCH_CACHE.clear()
    # Advance process-wide epoch AFTER clearing Python caches so any in-flight
    # slow registration under the previous epoch cannot publish stale handles.
    fast_dispatch.invalidate_matmul_caches()


def _substitute_scalars_in_expr(expr: Any, scalar_values: tuple[int, ...]) -> Any:
    """Replace ``{"op": "scalar", "slot": i}`` with ``{"op": "constant", "value": int}``."""
    if not isinstance(expr, dict):
        return expr
    op = expr.get("op")
    if op == "scalar":
        slot = int(expr["slot"])
        return {"op": "constant", "value": int(scalar_values[slot])}
    out = dict(expr)
    if "args" in out and isinstance(out["args"], list):
        out["args"] = [
            _substitute_scalars_in_expr(arg, scalar_values) for arg in out["args"]
        ]
    return out


def specialize_epilogue_descriptor(
    descriptor: dict[str, Any], scalar_values: tuple[int, ...]
) -> str:
    """Fold concrete int64 shape/stride scalars into an epilogue descriptor JSON.

    Because ``PreparedFusedMatmul`` is already specialized per concrete matrix
    and epilogue shape, folding symbolic int64 shape/stride scalars into
    constants lets ``fusion.rs`` statically prove contiguous 128-bit vector
    loads/stores and hoisted broadcasts even on ``dynamic=True`` graphs.
    """
    if not scalar_values and not descriptor.get("scalars"):
        return json.dumps(descriptor, sort_keys=True)

    spec_buffers = []
    for buf in descriptor["buffers"]:
        b = dict(buf)
        b["size"] = [_substitute_scalars_in_expr(s, scalar_values) for s in buf["size"]]
        b["stride"] = [
            _substitute_scalars_in_expr(s, scalar_values) for s in buf["stride"]
        ]
        b["offset"] = _substitute_scalars_in_expr(buf["offset"], scalar_values)
        spec_buffers.append(b)

    spec_ops = []
    for raw_op in descriptor["ops"]:
        op = dict(raw_op)
        if "index" in op and op["index"] is not None:
            op["index"] = _substitute_scalars_in_expr(op["index"], scalar_values)
        if "value" in op and isinstance(op["value"], dict):
            op["value"] = _substitute_scalars_in_expr(op["value"], scalar_values)
        if "size" in op and isinstance(op["size"], dict):
            op["size"] = _substitute_scalars_in_expr(op["size"], scalar_values)
        spec_ops.append(op)

    specialized = {
        **descriptor,
        "numel": _substitute_scalars_in_expr(descriptor["numel"], scalar_values),
        "scalars": [],
        "buffers": spec_buffers,
        "ops": spec_ops,
    }
    return json.dumps(specialized, sort_keys=True)


def _alias_and_align_signature(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    epilogue_tensors: tuple[torch.Tensor, ...],
) -> tuple[tuple[int | None, ...], tuple[int, ...], list[int], list[int]]:
    """Compute exact alias topology, alignment buckets (<=16B), and raw
    ``(ptrs, span_bytes)`` in one pass for both handle caching and FFI launch.

    Mirrors Rust ``build_epilogue_plan``: epilogue buffers only alias earlier
    epilogue buffers (positions >= 2) with identical ``(ptr, span, dtype)``,
    never vectorized ``TileTensor`` inputs ``lhs``/``rhs`` (positions 0/1).
    """
    del lhs, rhs
    seen: dict[tuple[int, int, torch.dtype], int] = {}
    next_pos = 2
    aliases: list[int | None] = []
    aligns: list[int] = []
    ep_ptrs: list[int] = []
    ep_bytes: list[int] = []
    for t in epilogue_tensors:
        ptr = t.data_ptr()
        aligns.append(16 if ptr == 0 else min(ptr & -ptr, 16))
        if t.numel() == 0:
            span = 0
        elif t.is_contiguous():
            span = t.nbytes
        else:
            span = bridge.candidates._span_bytes(t)
        ep_ptrs.append(ptr)
        ep_bytes.append(span)
        key = (ptr, span, t.dtype)
        pos = seen.get(key)
        if pos is not None:
            aliases.append(pos)
        else:
            aliases.append(None)
            seen[key] = next_pos
            next_pos += 1
    return tuple(aliases), tuple(aligns), ep_ptrs, ep_bytes


def _pick_candidate_info(
    device: int,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out_dtype: torch.dtype,
    acc_dtype: torch.dtype,
    *,
    allow_tf32: bool,
    has_sink: bool,
    preferred_name: str | None,
) -> dict[str, Any]:
    """Select an eligible candidate info dict for concrete runtime tensors."""
    cands = matmul_candidates(
        device,
        lhs.shape,
        lhs.stride(),
        rhs.shape,
        rhs.stride(),
        lhs.dtype,
        rhs.dtype,
        out_dtype,
        acc_dtype,
        reading_tf32=allow_tf32 and lhs.dtype == torch.float32,
        has_sink=has_sink,
        budget=0,
    )
    if not cands:
        raise BridgeError(
            f"no legal CubeK matmul candidate for lhs={tuple(lhs.shape)}/{lhs.dtype}, "
            f"rhs={tuple(rhs.shape)}/{rhs.dtype}, out={out_dtype}, has_sink={has_sink}"
        )
    if preferred_name is not None:
        for c in cands:
            if c["name"] == preferred_name:
                return c
    return cands[0]


def _get_or_compile_zero_k_kernel(
    zero_k_descriptor: dict[str, Any],
    device_index: int,
    numerics: Numerics,
):
    from cubecl_torch.inductor.tuning import compile_kernel

    desc_json = json.dumps(zero_k_descriptor, sort_keys=True)
    key = (
        device_index,
        hashlib.sha256(desc_json.encode()).hexdigest(),
        bool(numerics.fp_contract),
        bool(numerics.exact_division),
    )
    return _ZERO_K_KERNEL_CACHE.get_or_compute(
        key,
        lambda: compile_kernel(
            zero_k_descriptor,
            device_index,
            policy="first_use",
            numerics=numerics,
        ),
    )


def _is_device_capturing(device_index: int) -> bool:
    with torch.cuda.device(device_index):
        return bool(torch.cuda.is_current_stream_capturing())


def _ptr_align_bucket(t: torch.Tensor) -> int:
    ptr = t.data_ptr()
    return 16 if ptr == 0 else min(ptr & -ptr, 16)


def _execute_zero_k(
    op_name: str,
    out: torch.Tensor | None,
    epilogue_tensors: tuple[torch.Tensor, ...],
    scalar_values: tuple[int, ...],
    *,
    zero_k_descriptor: dict[str, Any] | None,
    device_index: int,
    numerics: Numerics,
) -> None:
    """Execute operation-specific ``K == 0`` semantics without invoking CubeK matmul.

    - ``mm`` / ``bmm`` standalone: exact zeros in ``out``.
    - ``addmm`` / ``baddbmm`` or any fused epilogue: run the pre-constructed
      schema-4 ``zero_k_descriptor`` (where ``v_acc = 0.0`` and ``addmm``/
      ``baddbmm`` evaluate ``0.0`` when ``beta == 0`` without reading ``self``,
      or ``beta * self`` in ``acc_dtype``, followed by the rounding boundary and
      every fused epilogue op).
    """
    if zero_k_descriptor is None:
        if out is not None:
            out.zero_()
        return
    if _is_device_capturing(device_index):
        # Ensure we fail clearly if cold compilation would happen inside capture;
        # warm cached zero-K kernels execute cleanly on the capture stream.
        desc_json = json.dumps(zero_k_descriptor, sort_keys=True)
        key = (
            device_index,
            hashlib.sha256(desc_json.encode()).hexdigest(),
            bool(numerics.fp_contract),
            bool(numerics.exact_division),
        )
        if _ZERO_K_KERNEL_CACHE.get(key) is None:
            raise RuntimeError(
                "cannot compile a cold K=0 matmul epilogue kernel inside CUDA graph capture; "
                "warm up before capture"
            )
    kernel = _get_or_compile_zero_k_kernel(zero_k_descriptor, device_index, numerics)
    kernel(scalar_values, *epilogue_tensors)


class _MatmulStandaloneRunner(fast_dispatch.TemplateDispatchBase):
    """PEP 590 vectorcall callable for standalone CubeCL matmul templates."""

    def __init__(
        self,
        *,
        op_name: str,
        device_index: int,
        resolved_acc_dtype: torch.dtype,
        reading_tf32: bool,
        candidate_name: str | None,
        resolved_numerics: Numerics,
    ) -> None:
        self._op_name = op_name
        self._device_index = int(device_index)
        self._resolved_acc_dtype = resolved_acc_dtype
        self._reading_tf32 = bool(reading_tf32)
        self._candidate_name = candidate_name
        self._resolved_numerics = resolved_numerics
        self._fast_enabled = bool(
            self._template_init(
                fast_dispatch.TEMPLATE_MATMUL_STANDALONE,
                self._device_index,
                3,
                0,
                0,
            )
        )

    def _call_slow(
        self, lhs: torch.Tensor, rhs: torch.Tensor, out: torch.Tensor
    ) -> None:
        epoch = fast_dispatch.matmul_cache_epoch()
        if any(t.is_neg() or t.is_conj() for t in (lhs, rhs, out)):
            raise BridgeError("matmul tensors cannot be lazy neg or conj views")
        if out.numel() == 0:
            return
        k_dim = lhs.shape[-1]
        if k_dim == 0:
            _execute_zero_k(
                self._op_name,
                out,
                (),
                (),
                zero_k_descriptor=None,
                device_index=self._device_index,
                numerics=self._resolved_numerics,
            )
            return

        lhs_safe = materialize_capture_safe_matmul_operand(lhs)
        rhs_safe = materialize_capture_safe_matmul_operand(rhs)
        out_safe = out
        out_needs_copyback = False
        if not bridge.matmul._is_capture_safe_matmul_layout(out_safe):
            out_safe = torch.empty(out.shape, dtype=out.dtype, device=out.device)
            out_needs_copyback = True

        dev = lhs_safe.device.index
        tf32 = self._reading_tf32 and lhs_safe.dtype == torch.float32
        key = (
            dev,
            tuple(lhs_safe.shape),
            tuple(lhs_safe.stride()),
            tuple(rhs_safe.shape),
            tuple(rhs_safe.stride()),
            tuple(out_safe.shape),
            tuple(out_safe.stride()),
            lhs_safe.dtype,
            rhs_safe.dtype,
            out_safe.dtype,
            _ptr_align_bucket(lhs_safe),
            _ptr_align_bucket(rhs_safe),
            _ptr_align_bucket(out_safe),
            tf32,
            self._candidate_name,
            bool(self._resolved_numerics.fp_contract),
            bool(self._resolved_numerics.exact_division),
        )

        def _prepare():
            if _is_device_capturing(dev):
                raise RuntimeError(
                    "cannot cold-compile a CubeCL matmul template inside an active "
                    "CUDA graph capture; warm up before capture"
                )
            cand = _pick_candidate_info(
                dev,
                lhs_safe,
                rhs_safe,
                out_safe.dtype,
                self._resolved_acc_dtype,
                allow_tf32=tf32,
                has_sink=False,
                preferred_name=self._candidate_name,
            )
            ws = get_matmul_workspace(
                dev, cand["partials_bytes"], cand["arrivals_bytes"]
            )
            hid = prepare_matmul(
                lhs_safe,
                rhs_safe,
                out_safe,
                cand["name"],
                reading_tf32=tf32,
                workspace=ws,
                numerics=self._resolved_numerics,
            )
            return (hid, int(cand["partials_bytes"]), int(cand["arrivals_bytes"]))

        hid, p_bytes, a_bytes = _STANDALONE_HANDLE_CACHE.get_or_compute(key, _prepare)
        ws = get_matmul_workspace(dev, p_bytes, a_bytes)
        code = launch_prepared_matmul(
            hid, lhs_safe, rhs_safe, out=out_safe, workspace=ws
        )
        if code == STALE_HANDLE_ERROR:
            _STANDALONE_HANDLE_CACHE.pop(key, None)
            hid, p_bytes, a_bytes = _STANDALONE_HANDLE_CACHE.get_or_compute(
                key, _prepare
            )
            ws = get_matmul_workspace(dev, p_bytes, a_bytes)
            code = launch_prepared_matmul(
                hid, lhs_safe, rhs_safe, out=out_safe, workspace=ws
            )
            if code == STALE_HANDLE_ERROR:
                raise BridgeError("prepared matmul handle evicted twice")
        if out_needs_copyback:
            out.copy_(out_safe)
            return

        # Register immutable non-split-K contract (F03: split-K workspace paths
        # conservatively stay on Python; copyback/materialized layouts stay on Python).
        if (
            self._fast_enabled
            and p_bytes == 0
            and a_bytes == 0
            and dev == self._device_index
            and lhs_safe is lhs
            and rhs_safe is rhs
            and launch_prepared_matmul is _ORIG_LAUNCH_PREPARED_MATMUL
            and not trace.enabled()
            and not _is_device_capturing(dev)
        ):
            lptr, eptr = _matmul_launch_ptrs()
            self._template_register(
                epoch,
                int(hid),
                lptr,
                eptr,
                BridgeError,
                (),
                (lhs, rhs, out),
                (),
                1 if bridge.RECORD_STREAM else 0,
            )


class _MatmulFusedRunner(fast_dispatch.TemplateDispatchBase):
    """PEP 590 vectorcall callable for fused-epilogue CubeCL matmul templates."""

    def __init__(
        self,
        *,
        op_name: str,
        device_index: int,
        resolved_out_dtype: torch.dtype,
        resolved_acc_dtype: torch.dtype,
        reading_tf32: bool,
        candidate_name: str | None,
        resolved_numerics: Numerics,
        is_bmm: bool,
        epilogue_descriptor: dict[str, Any],
        epilogue_input_id: str,
        zero_k_descriptor: dict[str, Any] | None,
        static_ep_json: str | None,
        static_ep_hash: str | None,
    ) -> None:
        self._op_name = op_name
        self._device_index = int(device_index)
        self._resolved_out_dtype = resolved_out_dtype
        self._resolved_acc_dtype = resolved_acc_dtype
        self._reading_tf32 = bool(reading_tf32)
        self._candidate_name = candidate_name
        self._resolved_numerics = resolved_numerics
        self._is_bmm = bool(is_bmm)
        self._epilogue_descriptor = epilogue_descriptor
        self._epilogue_input_id = epilogue_input_id
        self._zero_k_descriptor = zero_k_descriptor
        self._static_ep_json = static_ep_json
        self._static_ep_hash = static_ep_hash
        self._num_epilogue = len(epilogue_descriptor.get("buffers") or ())
        self._num_scalars = len(epilogue_descriptor.get("scalars") or ())
        self._fast_enabled = bool(
            self._template_init(
                fast_dispatch.TEMPLATE_MATMUL_FUSED,
                self._device_index,
                2 + self._num_epilogue,
                self._num_scalars,
                self._num_epilogue,
            )
        )

    def _call_slow(
        self,
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        scalar_values: tuple[int, ...],
        *epilogue_tensors: torch.Tensor,
    ) -> None:
        epoch = fast_dispatch.matmul_cache_epoch()
        if (
            lhs.is_neg()
            or lhs.is_conj()
            or rhs.is_neg()
            or rhs.is_conj()
            or any(t.is_neg() or t.is_conj() for t in epilogue_tensors)
        ):
            raise BridgeError("matmul tensors cannot be lazy neg or conj views")
        m_dim = lhs.shape[-2]
        k_dim = lhs.shape[-1]
        n_dim = rhs.shape[-1]
        b_dim = max(lhs.shape[0], rhs.shape[0]) if self._is_bmm else 1
        if b_dim == 0 or m_dim == 0 or n_dim == 0:
            return
        if k_dim == 0:
            _execute_zero_k(
                self._op_name,
                None,
                epilogue_tensors,
                tuple(int(s) for s in scalar_values),
                zero_k_descriptor=self._zero_k_descriptor,
                device_index=self._device_index,
                numerics=self._resolved_numerics,
            )
            return

        lhs_safe = materialize_capture_safe_matmul_operand(lhs)
        rhs_safe = materialize_capture_safe_matmul_operand(rhs)
        dev = lhs_safe.device.index
        tf32 = self._reading_tf32 and lhs_safe.dtype == torch.float32
        scalars_int = tuple(int(s) for s in scalar_values)
        if self._static_ep_json is not None and not scalars_int:
            ep_json = self._static_ep_json
            ep_hash = self._static_ep_hash
        else:
            ep_json = specialize_epilogue_descriptor(
                self._epilogue_descriptor, scalars_int
            )
            ep_hash = hashlib.sha256(ep_json.encode()).hexdigest()

        alias_sig, align_sig, ep_ptrs, ep_bytes = _alias_and_align_signature(
            lhs_safe, rhs_safe, epilogue_tensors
        )
        key = (
            dev,
            tuple(lhs_safe.shape),
            tuple(lhs_safe.stride()),
            tuple(rhs_safe.shape),
            tuple(rhs_safe.stride()),
            lhs_safe.dtype,
            rhs_safe.dtype,
            self._resolved_acc_dtype,
            tf32,
            self._candidate_name,
            ep_hash,
            tuple(tuple(t.shape) for t in epilogue_tensors),
            tuple(tuple(t.stride()) for t in epilogue_tensors),
            tuple(t.dtype for t in epilogue_tensors),
            alias_sig,
            align_sig,
            bool(self._resolved_numerics.fp_contract),
            bool(self._resolved_numerics.exact_division),
        )

        def _prepare():
            if _is_device_capturing(dev):
                raise RuntimeError(
                    "cannot cold-compile a CubeCL fused matmul template inside an active "
                    "CUDA graph capture; warm up before capture"
                )
            cand = _pick_candidate_info(
                dev,
                lhs_safe,
                rhs_safe,
                self._resolved_out_dtype,
                self._resolved_acc_dtype,
                allow_tf32=tf32,
                has_sink=True,
                preferred_name=self._candidate_name,
            )
            ws = get_matmul_workspace(
                dev, cand["partials_bytes"], cand["arrivals_bytes"]
            )
            hid = prepare_fused_matmul(
                lhs_safe,
                rhs_safe,
                ep_json,
                self._epilogue_input_id,
                epilogue_tensors,
                cand["name"],
                acc_dtype=self._resolved_acc_dtype,
                reading_tf32=tf32,
                workspace=ws,
                numerics=self._resolved_numerics,
            )
            return (hid, int(cand["partials_bytes"]), int(cand["arrivals_bytes"]))

        hid, p_bytes, a_bytes = _FUSED_HANDLE_CACHE.get_or_compute(key, _prepare)
        ws = get_matmul_workspace(dev, p_bytes, a_bytes)
        code = launch_prepared_matmul(
            hid,
            lhs_safe,
            rhs_safe,
            epilogue_tensors=epilogue_tensors,
            epilogue_ptrs_bytes=(ep_ptrs, ep_bytes),
            workspace=ws,
        )
        if code == STALE_HANDLE_ERROR:
            _FUSED_HANDLE_CACHE.pop(key, None)
            hid, p_bytes, a_bytes = _FUSED_HANDLE_CACHE.get_or_compute(key, _prepare)
            ws = get_matmul_workspace(dev, p_bytes, a_bytes)
            code = launch_prepared_matmul(
                hid,
                lhs_safe,
                rhs_safe,
                epilogue_tensors=epilogue_tensors,
                epilogue_ptrs_bytes=(ep_ptrs, ep_bytes),
                workspace=ws,
            )
            if code == STALE_HANDLE_ERROR:
                raise BridgeError("prepared fused matmul handle evicted twice")

        if (
            self._fast_enabled
            and p_bytes == 0
            and a_bytes == 0
            and dev == self._device_index
            and lhs_safe is lhs
            and rhs_safe is rhs
            and len(epilogue_tensors) == self._num_epilogue
            and len(scalars_int) == self._num_scalars
            and launch_prepared_matmul is _ORIG_LAUNCH_PREPARED_MATMUL
            and not trace.enabled()
            and not _is_device_capturing(dev)
        ):
            lptr, eptr = _matmul_launch_ptrs()
            alias_zero = tuple(None if a is None else (a - 2) for a in alias_sig)
            self._template_register(
                epoch,
                int(hid),
                lptr,
                eptr,
                BridgeError,
                scalars_int,
                (lhs, rhs, *epilogue_tensors),
                alias_zero,
                1 if bridge.RECORD_STREAM else 0,
            )


def compile_matmul_template(
    *,
    op_name: str,
    device_index: int,
    out_dtype: torch.dtype | str,
    acc_dtype: torch.dtype | str = torch.float32,
    allow_tf32: bool = False,
    candidate_name: str | None = None,
    numerics: Numerics | None = None,
    epilogue_descriptor: dict[str, Any] | None = None,
    epilogue_input_id: str = "v_acc",
    zero_k_descriptor: dict[str, Any] | None = None,
):
    """Build a reusable callable for a CubeCL matmul (standalone or fused-epilogue).

    Generated Inductor wrappers call:
      - Standalone (``epilogue_descriptor is None``):
            ``fn(lhs, rhs, out)``
      - Fused epilogue / ``addmm`` / ``baddbmm``:
            ``fn(lhs, rhs, scalars_tuple, *epilogue_tensors)``
    """
    resolved_out_dtype = resolve_dtype(out_dtype)
    resolved_acc_dtype = resolve_dtype(acc_dtype)
    resolved_numerics = numerics if numerics is not None else Numerics()
    reading_tf32 = bool(allow_tf32)
    is_bmm = op_name in ("bmm", "baddbmm")
    static_ep_json = (
        json.dumps(epilogue_descriptor, sort_keys=True)
        if epilogue_descriptor is not None and not epilogue_descriptor.get("scalars")
        else None
    )
    static_ep_hash = (
        hashlib.sha256(static_ep_json.encode()).hexdigest()
        if static_ep_json is not None
        else None
    )

    if epilogue_descriptor is None:
        return _MatmulStandaloneRunner(
            op_name=op_name,
            device_index=device_index,
            resolved_acc_dtype=resolved_acc_dtype,
            reading_tf32=reading_tf32,
            candidate_name=candidate_name,
            resolved_numerics=resolved_numerics,
        )

    return _MatmulFusedRunner(
        op_name=op_name,
        device_index=device_index,
        resolved_out_dtype=resolved_out_dtype,
        resolved_acc_dtype=resolved_acc_dtype,
        reading_tf32=reading_tf32,
        candidate_name=candidate_name,
        resolved_numerics=resolved_numerics,
        is_bmm=is_bmm,
        epilogue_descriptor=epilogue_descriptor,
        epilogue_input_id=epilogue_input_id,
        zero_k_descriptor=zero_k_descriptor,
        static_ep_json=static_ep_json,
        static_ep_hash=static_ep_hash,
    )


def benchmark_cuda_callable_ms(
    fn,
    *,
    device_index: int,
    warmup_iters: int = 5,
    measure_iters: int = 11,
) -> float:
    """Measure intrinsic median GPU kernel latency (ms) in-process (GIL-free).

    Uses a short CUDA Graph replay loop so Python/bridge host launch overhead
    never masks true GPU kernel duration when comparing fused CubeK templates
    against ``ExternKernelOut`` + compiled CubeCL epilogue. Falls back cleanly
    to eager CUDA-event timing if graph capture is unavailable.
    """
    dev = torch.device("cuda", device_index)
    with _AUTOTUNE_BENCH_LOCK, torch.cuda.device(dev):
        for _ in range(warmup_iters):
            fn()
        torch.cuda.synchronize(dev)

        s0 = torch.cuda.Event(enable_timing=True)
        e0 = torch.cuda.Event(enable_timing=True)

        # Prefer CUDA Graph replay to measure true intrinsic GPU time.
        # Use capture_error_mode="thread_local" so unrelated threads executing
        # CUDA work on the same device are never rejected during mid-run tuning.
        if not torch.cuda.is_current_stream_capturing():
            try:
                graph_reps = 16
                cap_stream = torch.cuda.Stream(device=dev)
                cap_stream.wait_stream(torch.cuda.current_stream(dev))
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(cap_stream):
                    for _ in range(2):
                        fn()
                    with torch.cuda.graph(
                        g,
                        stream=cap_stream,
                        capture_error_mode="thread_local",
                    ):
                        for _ in range(graph_reps):
                            fn()
                    g.replay()
                cap_stream.synchronize()

                s0.record(cap_stream)
                with torch.cuda.stream(cap_stream):
                    g.replay()
                e0.record(cap_stream)
                cap_stream.synchronize()
                g_ms = max(s0.elapsed_time(e0), 1e-4)
                inner = max(1, min(64, int(2.0 / g_ms) + 1))

                times: list[float] = []
                for _ in range(measure_iters):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record(cap_stream)
                    with torch.cuda.stream(cap_stream):
                        for _ in range(inner):
                            g.replay()
                    end.record(cap_stream)
                    cap_stream.synchronize()
                    times.append(start.elapsed_time(end) / (inner * graph_reps))
                times.sort()
                return times[len(times) // 2]
            except Exception:  # noqa: BLE001, S110 - fall back to eager event timing
                pass

        s0.record()
        fn()
        e0.record()
        torch.cuda.synchronize(dev)
        single_ms = max(s0.elapsed_time(e0), 1e-4)
        inner = max(1, min(64, int(1.5 / single_ms) + 1))

        times = []
        for _ in range(measure_iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(inner):
                fn()
            end.record()
            torch.cuda.synchronize(dev)
            times.append(start.elapsed_time(end) / inner)
        times.sort()
        return times[len(times) // 2]


def autotune_matmul_candidates(
    *,
    device_index: int,
    op_name: str,
    lhs_shape: tuple[int, ...],
    lhs_strides: tuple[int, ...],
    rhs_shape: tuple[int, ...],
    rhs_strides: tuple[int, ...],
    lhs_dtype: torch.dtype,
    rhs_dtype: torch.dtype,
    out_dtype: torch.dtype,
    acc_dtype: torch.dtype,
    allow_tf32: bool,
    numerics: Numerics,
    baseline_fn,
    out_strides: tuple[int, ...] | None = None,
    epilogue_descriptor: dict[str, Any] | None = None,
    epilogue_input_id: str = "v_acc",
    epilogue_tensors_factory=None,
    scalar_values: tuple[int, ...] = (),
    budget: int = DEFAULT_MATMUL_SHORTLIST_BUDGET,
) -> tuple[str | None, float, float]:
    """Benchmark top-K analytically shortlisted CubeK candidates against ``baseline_fn``.

    Returns ``(best_candidate_name_or_None, best_cubecl_ms, baseline_ms)``.
    When ``baseline_ms <= best_cubecl_ms`` or no CubeK candidate compiles cleanly,
    ``best_candidate_name_or_None`` is ``None`` (caller picks ``ExternKernelOut``).
    Results are cached in-process by exact problem + epilogue signature.
    """
    ep_hash = (
        hashlib.sha256(
            specialize_epilogue_descriptor(epilogue_descriptor, scalar_values).encode()
        ).hexdigest()
        if epilogue_descriptor is not None
        else "standalone"
    )
    cache_key = (
        device_index,
        op_name,
        lhs_shape,
        lhs_strides,
        rhs_shape,
        rhs_strides,
        lhs_dtype,
        rhs_dtype,
        out_dtype,
        acc_dtype,
        out_strides,
        bool(allow_tf32),
        bool(numerics.fp_contract),
        bool(numerics.exact_division),
        ep_hash,
        int(budget),
    )
    with _AUTOTUNE_CACHE_LOCK:
        cached = _AUTOTUNE_BENCH_CACHE.get(cache_key)
    if cached is not None:
        winner, ratio_or_ms = cached
        return winner, ratio_or_ms, float("inf")

    if 0 in lhs_shape or 0 in rhs_shape:
        return None, float("inf"), 0.0

    dev = torch.device("cuda", device_index)
    tf32 = bool(allow_tf32) and lhs_dtype == torch.float32

    def _make_strided(shape, strides, dtype):
        span = 1 + sum((d - 1) * s for d, s in zip(shape, strides, strict=True))
        buf = torch.randn(max(span, 1), dtype=dtype, device=dev) * 0.1
        return torch.as_strided(buf, shape, strides)

    lhs = materialize_capture_safe_matmul_operand(
        _make_strided(lhs_shape, lhs_strides, lhs_dtype)
    )
    rhs = materialize_capture_safe_matmul_operand(
        _make_strided(rhs_shape, rhs_strides, rhs_dtype)
    )
    out_shape = (
        (max(lhs_shape[0], rhs_shape[0]), lhs_shape[-2], rhs_shape[-1])
        if len(lhs_shape) == 3
        else (lhs_shape[-2], rhs_shape[-1])
    )
    if out_strides is not None and len(out_strides) == len(out_shape):
        out = _make_strided(out_shape, out_strides, out_dtype)
    else:
        out = torch.empty(out_shape, dtype=out_dtype, device=dev)

    cands = matmul_candidates(
        device_index,
        lhs.shape,
        lhs.stride(),
        rhs.shape,
        rhs.stride(),
        lhs.dtype,
        rhs.dtype,
        out_dtype,
        acc_dtype,
        reading_tf32=tf32,
        has_sink=epilogue_descriptor is not None,
        budget=budget,
    )

    ep_tensors = (
        tuple(epilogue_tensors_factory(dev))
        if epilogue_tensors_factory is not None
        else ()
    )

    # Phase 1: pre-compile / prepare every candidate BEFORE timing anything so
    # CPU NVRTC compilation gaps never let the GPU drop to P8 idle clocks
    # between baseline and candidate measurements.
    compiled_candidates: list[tuple[str, Any]] = []
    for cand in cands:
        cname = cand["name"]
        try:
            runner = compile_matmul_template(
                op_name=op_name,
                device_index=device_index,
                out_dtype=out_dtype,
                acc_dtype=acc_dtype,
                allow_tf32=tf32,
                candidate_name=cname,
                numerics=numerics,
                epilogue_descriptor=epilogue_descriptor,
                epilogue_input_id=epilogue_input_id,
            )
            if epilogue_descriptor is None:
                runner(lhs, rhs, out)
            else:
                runner(lhs, rhs, scalar_values, *ep_tensors)
            compiled_candidates.append((cname, runner))
        except Exception:  # noqa: BLE001, S112 - candidate ineligible/compile failure
            continue
    torch.cuda.synchronize(dev)

    # Phase 2: sustained boost-clock warm-up (~250 ms with initialized tensors)
    # so NVIDIA P-state hysteresis locks steady P2 clocks before benchmarking
    # baseline and all compiled candidates back-to-back.
    import time as _time

    with torch.cuda.device(dev):
        wa = torch.ones((2048, 2048), dtype=torch.bfloat16, device=dev) * 0.01
        wb = torch.ones((2048, 2048), dtype=torch.bfloat16, device=dev) * 0.01
        t_warm = _time.perf_counter()
        while (_time.perf_counter() - t_warm) < 0.25:
            for _ in range(8):
                torch.mm(wa, wb)
            torch.cuda.synchronize(dev)

    # Phase 3: interleaved multi-round timing of baseline and all compiled
    # candidates so display-GPU boost-clock fluctuations affect all contenders
    # equally and never let a slower candidate win on a noisy single pass.
    base_rounds: list[float] = []
    cand_rounds: dict[str, list[float]] = {
        cname: [] for cname, _ in compiled_candidates
    }
    for _round_idx in range(2):
        base_rounds.append(
            benchmark_cuda_callable_ms(
                lambda: baseline_fn(lhs, rhs, out),
                device_index=device_index,
                warmup_iters=3,
                measure_iters=7,
            )
        )
        for cname, runner in compiled_candidates:
            try:
                if epilogue_descriptor is None:
                    ms = benchmark_cuda_callable_ms(
                        lambda r=runner: r(lhs, rhs, out),
                        device_index=device_index,
                        warmup_iters=3,
                        measure_iters=7,
                    )
                else:
                    ms = benchmark_cuda_callable_ms(
                        lambda r=runner: r(lhs, rhs, scalar_values, *ep_tensors),
                        device_index=device_index,
                        warmup_iters=3,
                        measure_iters=7,
                    )
                cand_rounds[cname].append(ms)
            except Exception:  # noqa: BLE001, S112 - skip candidate benchmark failure
                continue

    baseline_ms = min(base_rounds)
    best_name: str | None = None
    best_ms = float("inf")
    for cname, samples in cand_rounds.items():
        if not samples:
            continue
        # Use conservative max across interleaved rounds so transient clock dips
        # on baseline never cause a false positive against cuBLAS+epilogue.
        ms = max(samples)
        if ms < best_ms:
            best_ms = ms
            best_name = cname

    winner = best_name if best_ms < baseline_ms * 0.98 else None
    with _AUTOTUNE_CACHE_LOCK:
        _AUTOTUNE_BENCH_CACHE[cache_key] = (winner, best_ms)
    return winner, best_ms, baseline_ms
