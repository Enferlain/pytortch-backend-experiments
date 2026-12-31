"""Python runtime bridge wrappers for `cubek-matmul` standalone and fused-epilogue templates."""

import ctypes as C
import json
import sys
import threading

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

# Default analytical shortlist budget locked by Checkpoint 1 qualification
# (cubecl_torch/testing/results/matmul-conv-templates/analytical-selector-qualification.md).
DEFAULT_MATMUL_SHORTLIST_BUDGET = 6

_NULL_U64_PTR = C.POINTER(C.c_uint64)()
_MATMUL_CANDIDATES_CACHE = _BoundedSnapshotCache(512)

# Per-(device_index, stream_handle) retained pre-zeroed u32 arrival-counter
# buffers for self-resetting split-K (`HypercubeLastArrival`) matmuls.
# Replaced smaller buffers are appended to `_ARRIVALS_RETAINED` and never freed
# so earlier captured CUDA graphs referencing them stay valid for the process.
_ARRIVALS_LOCK = threading.Lock()
_ARRIVALS_POOL: dict[tuple[int, int], torch.Tensor] = {}
_ARRIVALS_RETAINED: list[torch.Tensor] = []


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


def _is_capture_safe_matmul_layout(t: torch.Tensor) -> bool:
    """True when ``t`` has non-overlapping row-major or column-major matrix
    strides (allowing 3D batch broadcast stride-0 on dim 0) so CubeK never
    triggers an implicit `make_addressable` contiguous copy."""
    if t.ndim not in (2, 3):
        return False
    shape = t.shape
    strides = t.stride()
    if 0 in shape:
        return True
    r, c = shape[-2], shape[-1]
    sr, sc = strides[-2], strides[-1]
    if (r > 1 and sr == 0) or (c > 1 and sc == 0):
        return False
    row_major = (c <= 1 or sc == 1) and (r <= 1 or sr >= c)
    col_major = (r <= 1 or sr == 1) and (c <= 1 or sc >= r)
    if not (row_major or col_major):
        return False
    if t.ndim == 3 and shape[0] > 1 and strides[0] != 0:
        mat_span = max(0, r - 1) * sr + max(0, c - 1) * sc + 1
        if strides[0] < mat_span:
            return False
    return True


def materialize_capture_safe_matmul_operand(t: torch.Tensor) -> torch.Tensor:
    """Return ``t`` zero-copy when its layout is natively CubeK-addressable, or
    materialize a contiguous copy on PyTorch's current stream / capture-pool
    allocator otherwise."""
    if _is_capture_safe_matmul_layout(t):
        return t
    return t.contiguous()


def _tensor_span_bytes(t: torch.Tensor) -> int:
    if t.numel() == 0:
        return 0
    if t.is_contiguous():
        return t.nbytes
    return _span_bytes(t)


def _in_cudagraph_tree_pool(dev: int) -> bool:
    """True if Inductor's cudagraph_trees currently routes this thread's
    allocations to a graph-private memory pool (e.g. warmup or recording)."""
    cgt = sys.modules.get("torch._inductor.cudagraph_trees")
    if cgt is None:
        return False
    get_mgr = getattr(cgt, "get_manager", None)
    if get_mgr is None:
        return False
    try:
        mgr = get_mgr(dev, create_if_none_exists=False)
    except Exception:  # noqa: BLE001
        return False
    if mgr is None:
        return False
    return getattr(mgr, "active_warmup_function", None) is not None


def _alloc_zeroed_arrivals_default_pool(dev: int, needed_words: int) -> torch.Tensor:
    """Allocate a pre-zeroed u32 arrivals buffer in PyTorch's default CUDA
    allocator (never inside a thread-local cudagraph_trees pool)."""
    torch_dev = torch.device("cuda", dev)
    if not _in_cudagraph_tree_pool(dev):
        return torch.zeros(needed_words, dtype=torch.int32, device=torch_dev)
    box: list[torch.Tensor] = []
    err_box: list[BaseException] = []

    def _worker():
        try:
            with torch.cuda.device(torch_dev):
                t = torch.zeros(needed_words, dtype=torch.int32, device=torch_dev)
                torch.cuda.current_stream(torch_dev).synchronize()
                box.append(t)
        except BaseException as exc:  # noqa: BLE001
            err_box.append(exc)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    th.join()
    if err_box:
        raise err_box[0]
    return box[0]


def get_matmul_workspace(
    device,
    partials_bytes: int,
    arrivals_bytes: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Lazily allocate split-K ``(partials, arrivals)`` workspace tensors on the
    current CUDA stream.

    Returns ``(None, None)`` when neither buffer is needed (zero overhead for
    non-split-K candidates). For split-K candidates, ``partials`` is allocated
    on PyTorch's stream/capture-pool allocator and ``arrivals`` reuses a
    per-``(device, stream)`` pre-zeroed self-resetting buffer without launching
    a per-call zeroing kernel (falling back to capture-pool ``torch.zeros`` on
    a cold miss inside CUDA graph capture).
    """
    partials_bytes = int(partials_bytes)
    arrivals_bytes = int(arrivals_bytes)
    if partials_bytes <= 0 and arrivals_bytes <= 0:
        return None, None

    dev = _device_index(device)
    torch_dev = torch.device("cuda", dev)
    stream_handle = _stream(dev).cuda_stream
    partials = torch.empty(max(partials_bytes, 4), dtype=torch.uint8, device=torch_dev)
    needed_words = max((arrivals_bytes + 3) // 4, 1)

    key = (dev, stream_handle)
    with _ARRIVALS_LOCK:
        cached = _ARRIVALS_POOL.get(key)
    if cached is not None and cached.numel() >= needed_words:
        return partials, cached

    with torch.cuda.device(dev):
        capturing = bool(torch.cuda.is_current_stream_capturing())
    if capturing:
        # Cold miss inside CUDA graph capture: allocate & zero on the capture
        # pool without publishing graph-private memory into `_ARRIVALS_POOL`.
        arrivals = torch.zeros(needed_words, dtype=torch.int32, device=torch_dev)
        return partials, arrivals

    arrivals = _alloc_zeroed_arrivals_default_pool(dev, needed_words)
    with _ARRIVALS_LOCK:
        prev = _ARRIVALS_POOL.get(key)
        if prev is not None and prev.numel() >= needed_words:
            return partials, prev
        if prev is not None:
            _ARRIVALS_RETAINED.append(prev)
        _ARRIVALS_POOL[key] = arrivals
    return partials, arrivals


def matmul_candidates(
    device,
    lhs_shape,
    lhs_strides,
    rhs_shape,
    rhs_strides,
    lhs_dtype,
    rhs_dtype,
    out_dtype,
    acc_dtype=torch.float32,
    *,
    reading_tf32: bool = False,
    has_sink: bool = False,
    budget: int = DEFAULT_MATMUL_SHORTLIST_BUDGET,
) -> list[dict]:
    """Query and rank deduplicated legal CubeK matmul candidates purely on CPU."""
    dev = _device_index(device)
    l_shape = tuple(int(x) for x in lhs_shape)
    l_strides = tuple(int(x) for x in lhs_strides)
    r_shape = tuple(int(x) for x in rhs_shape)
    r_strides = tuple(int(x) for x in rhs_strides)
    rank = len(l_shape)
    if rank not in (2, 3) or len(r_shape) != rank:
        raise BridgeError(
            f"matmul requires matching 2D or 3D operands, got {l_shape} vs {r_shape}"
        )
    if 0 in l_shape or 0 in r_shape:
        return []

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
        l_shape,
        l_strides,
        r_shape,
        r_strides,
        l_dt,
        r_dt,
        o_dt,
        a_dt,
        bool(reading_tf32),
        bool(has_sink),
        int(budget),
    )

    def _compute():
        lib = library()
        out_ptr = C.c_void_p()
        _check(
            lib,
            lib.bridge_matmul_candidates(
                dev,
                _u64_array(l_shape),
                _u64_array(l_strides),
                _u64_array(r_shape),
                _u64_array(r_strides),
                rank,
                l_dt.encode(),
                r_dt.encode(),
                o_dt.encode(),
                a_dt.encode(),
                1 if reading_tf32 else 0,
                1 if has_sink else 0,
                int(budget),
                C.byref(out_ptr),
            ),
        )
        return tuple(_read_owned_json(lib, out_ptr))

    return list(_MATMUL_CANDIDATES_CACHE.get_or_compute(cache_key, _compute))


def _validate_workspace_pair(
    dev: int,
    ws_p: torch.Tensor | None,
    ws_a: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    """Validate optional split-K ``(partials, arrivals)`` workspace pair for
    device ownership, contiguity, and 4-byte arrival alignment."""
    if (ws_p is None) != (ws_a is None):
        raise BridgeError(
            "matmul workspace requires both partials and arrivals tensors, or neither"
        )
    if ws_p is None or ws_a is None:
        return 0, 0, 0, 0
    if not ws_p.is_cuda or ws_p.device.index != dev:
        raise BridgeError(
            f"matmul partials workspace on {ws_p.device}, expected cuda:{dev}"
        )
    if not ws_p.is_contiguous():
        raise BridgeError("matmul partials workspace must be contiguous")
    if not ws_a.is_cuda or ws_a.device.index != dev:
        raise BridgeError(
            f"matmul arrivals workspace on {ws_a.device}, expected cuda:{dev}"
        )
    if not ws_a.is_contiguous():
        raise BridgeError("matmul arrivals workspace must be contiguous")
    if ws_a.data_ptr() % 4 != 0:
        raise BridgeError("matmul arrivals workspace pointer must be 4-byte aligned")
    return ws_p.data_ptr(), ws_p.nbytes, ws_a.data_ptr(), ws_a.nbytes


def prepare_matmul(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
    candidate_name: str,
    *,
    reading_tf32: bool = False,
    workspace: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
    numerics=None,
) -> int:
    """Prepare a compiled standalone CubeK matmul handle; returns ``handle_id``."""
    if not (lhs.is_cuda and rhs.is_cuda and out.is_cuda):
        raise BridgeError("matmul tensors must be CUDA tensors")
    dev = lhs.device.index
    if rhs.device.index != dev or out.device.index != dev:
        raise BridgeError("matmul tensors must be on the same CUDA device")
    rank = lhs.ndim
    if rank not in (2, 3) or rhs.ndim != rank or out.ndim != rank:
        raise BridgeError("matmul tensors must have matching rank 2 or 3")

    lib = library()
    _observe(lib, dev)
    stream_handle = _stream(dev).cuda_stream
    contraction, precise_div = _numerics_flags(numerics)
    ws_p, ws_a = workspace
    ws_p_ptr, ws_p_bytes, ws_a_ptr, ws_a_bytes = _validate_workspace_pair(
        dev, ws_p, ws_a
    )

    handle_out = C.c_uint64(0)
    _check(
        lib,
        lib.bridge_prepare_matmul(
            dev,
            stream_handle,
            lhs.data_ptr(),
            _tensor_span_bytes(lhs),
            _u64_array(lhs.shape),
            _u64_array(lhs.stride()),
            rhs.data_ptr(),
            _tensor_span_bytes(rhs),
            _u64_array(rhs.shape),
            _u64_array(rhs.stride()),
            out.data_ptr(),
            _tensor_span_bytes(out),
            _u64_array(out.shape),
            _u64_array(out.stride()),
            rank,
            _dtype_name(lhs.dtype).encode(),
            _dtype_name(rhs.dtype).encode(),
            _dtype_name(out.dtype).encode(),
            1 if reading_tf32 else 0,
            candidate_name.encode(),
            ws_p_ptr,
            ws_p_bytes,
            ws_a_ptr,
            ws_a_bytes,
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
            "matmul",
            (lhs.dtype, tuple(lhs.shape), tuple(lhs.stride())),
            (rhs.dtype, tuple(rhs.shape), tuple(rhs.stride())),
            (out.dtype, tuple(out.shape), tuple(out.stride())),
        ),
    )
    return hid


def prepare_fused_matmul(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    epilogue_descriptor,
    epilogue_input_id: str,
    epilogue_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...],
    candidate_name: str,
    *,
    acc_dtype: torch.dtype = torch.float32,
    reading_tf32: bool = False,
    workspace: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
    numerics=None,
) -> int:
    """Prepare a compiled fused-epilogue CubeK matmul handle; returns ``handle_id``."""
    if not (lhs.is_cuda and rhs.is_cuda):
        raise BridgeError("fused matmul inputs must be CUDA tensors")
    dev = lhs.device.index
    if rhs.device.index != dev:
        raise BridgeError("fused matmul lhs and rhs must be on the same CUDA device")
    rank = lhs.ndim
    if rank not in (2, 3) or rhs.ndim != rank:
        raise BridgeError("fused matmul lhs and rhs must have matching rank 2 or 3")
    batch = (
        0
        if (rank == 3 and (lhs.shape[0] == 0 or rhs.shape[0] == 0))
        else (max(lhs.shape[0], rhs.shape[0]) if rank == 3 else 1)
    )
    out_numel = batch * lhs.shape[-2] * rhs.shape[-1]
    _validation.validate_fused_epilogue_contract(
        epilogue_descriptor,
        epilogue_tensors,
        out_numel,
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
    ws_p, ws_a = workspace
    ws_p_ptr, ws_p_bytes, ws_a_ptr, ws_a_bytes = _validate_workspace_pair(
        dev, ws_p, ws_a
    )

    handle_out = C.c_uint64(0)
    _check(
        lib,
        lib.bridge_prepare_fused_matmul(
            dev,
            stream_handle,
            lhs.data_ptr(),
            _tensor_span_bytes(lhs),
            _u64_array(lhs.shape),
            _u64_array(lhs.stride()),
            rhs.data_ptr(),
            _tensor_span_bytes(rhs),
            _u64_array(rhs.shape),
            _u64_array(rhs.stride()),
            rank,
            _dtype_name(lhs.dtype).encode(),
            _dtype_name(rhs.dtype).encode(),
            _dtype_name(acc_dtype).encode(),
            1 if reading_tf32 else 0,
            _desc_bytes(epilogue_descriptor),
            epilogue_input_id.encode(),
            _u64_array(ep_ptrs) if ep_count else _NULL_U64_PTR,
            _u64_array(ep_bytes) if ep_count else _NULL_U64_PTR,
            ep_count,
            candidate_name.encode(),
            ws_p_ptr,
            ws_p_bytes,
            ws_a_ptr,
            ws_a_bytes,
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
            "fused_matmul",
            (lhs.dtype, tuple(lhs.shape), tuple(lhs.stride())),
            (rhs.dtype, tuple(rhs.shape), tuple(rhs.stride())),
            tuple(
                (t.dtype, tuple(t.shape), tuple(t.stride())) for t in epilogue_tensors
            ),
        ),
    )
    return hid


def _launch_prepared_matmul_unchecked(
    handle_id: int,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    epilogue_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    epilogue_ptrs_bytes: tuple[list[int], list[int]] | None = None,
    workspace: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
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

    out_ptr = out.data_ptr() if out is not None else 0
    out_bytes = _tensor_span_bytes(out) if out is not None else 0
    ep_count = len(epilogue_tensors)
    if epilogue_ptrs_bytes is not None:
        ep_ptrs, ep_bytes = epilogue_ptrs_bytes
    else:
        ep_ptrs = [t.data_ptr() for t in epilogue_tensors]
        ep_bytes = [_tensor_span_bytes(t) for t in epilogue_tensors]
    ws_p, ws_a = workspace
    ws_p_ptr = ws_p.data_ptr() if ws_p is not None else 0
    ws_p_bytes = ws_p.nbytes if ws_p is not None else 0
    ws_a_ptr = ws_a.data_ptr() if ws_a is not None else 0
    ws_a_bytes = ws_a.nbytes if ws_a is not None else 0

    code = lib.bridge_launch_prepared_matmul(
        dev,
        stream_handle,
        int(handle_id),
        lhs.data_ptr(),
        _tensor_span_bytes(lhs),
        rhs.data_ptr(),
        _tensor_span_bytes(rhs),
        out_ptr,
        out_bytes,
        _u64_array(ep_ptrs) if ep_count else _NULL_U64_PTR,
        _u64_array(ep_bytes) if ep_count else _NULL_U64_PTR,
        ep_count,
        ws_p_ptr,
        ws_p_bytes,
        ws_a_ptr,
        ws_a_bytes,
    )
    if code == STALE_HANDLE_ERROR:
        pop_prepared_contract(dev, int(handle_id))
        return STALE_HANDLE_ERROR
    tensors = [lhs, rhs]
    if out is not None:
        tensors.append(out)
    tensors.extend(epilogue_tensors)
    if ws_p is not None:
        tensors.append(ws_p)
    if ws_a is not None:
        tensors.append(ws_a)
    _launch(code, lib, stream_obj, tensors, record_stream)
    return 0


def launch_prepared_matmul(
    handle_id: int,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    epilogue_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    epilogue_ptrs_bytes: tuple[list[int], list[int]] | None = None,
    workspace: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
    record_stream=None,
) -> int:
    """Launch a prepared standalone or fused-epilogue CubeK matmul handle after
    validating device, dtype, shape, stride, and workspace compatibility.

    Returns ``0`` on success or ``STALE_HANDLE_ERROR`` (2) if evicted.
    """
    if not lhs.is_cuda or not rhs.is_cuda:
        raise BridgeError("matmul inputs must be CUDA tensors")
    dev = lhs.device.index
    if rhs.device.index != dev:
        raise BridgeError(f"matmul rhs on {rhs.device}, expected cuda:{dev}")
    ws_p, ws_a = workspace
    _validate_workspace_pair(dev, ws_p, ws_a)

    contract = get_prepared_contract(dev, int(handle_id))
    if contract is not None:
        kind = contract[0]
        if kind == "matmul":
            _, lhs_spec, rhs_spec, out_spec = contract
            validate_tensor_contract("lhs", lhs, dev, lhs_spec)
            validate_tensor_contract("rhs", rhs, dev, rhs_spec)
            if out is None:
                raise BridgeError("standalone prepared matmul requires 'out' tensor")
            if epilogue_tensors:
                raise BridgeError(
                    "standalone prepared matmul does not accept epilogue_tensors"
                )
            validate_tensor_contract("out", out, dev, out_spec)
        elif kind == "fused_matmul":
            _, lhs_spec, rhs_spec, ep_specs = contract
            validate_tensor_contract("lhs", lhs, dev, lhs_spec)
            validate_tensor_contract("rhs", rhs, dev, rhs_spec)
            if out is not None:
                raise BridgeError("fused prepared matmul does not accept 'out' tensor")
            if len(epilogue_tensors) != len(ep_specs):
                raise BridgeError(
                    f"fused prepared matmul expected {len(ep_specs)} epilogue tensors, "
                    f"got {len(epilogue_tensors)}"
                )
            for idx, (t, spec) in enumerate(
                zip(epilogue_tensors, ep_specs, strict=True)
            ):
                validate_tensor_contract(f"epilogue[{idx}]", t, dev, spec)
        else:
            raise BridgeError(
                f"prepared handle {handle_id} is {kind!r}, not a matmul handle"
            )
    else:
        if out is not None and (not out.is_cuda or out.device.index != dev):
            raise BridgeError(f"matmul out on {out.device}, expected cuda:{dev}")
        for idx, t in enumerate(epilogue_tensors):
            if not t.is_cuda or t.device.index != dev:
                raise BridgeError(
                    f"matmul epilogue[{idx}] on {t.device}, expected cuda:{dev}"
                )

    if epilogue_ptrs_bytes is not None:
        ep_ptrs, ep_bytes = epilogue_ptrs_bytes
        exp_ptrs = [t.data_ptr() for t in epilogue_tensors]
        exp_bytes = [_tensor_span_bytes(t) for t in epilogue_tensors]
        if list(ep_ptrs) != exp_ptrs or list(ep_bytes) != exp_bytes:
            raise BridgeError(
                "epilogue_ptrs_bytes does not match epilogue_tensors pointers/spans"
            )

    return _launch_prepared_matmul_unchecked(
        handle_id,
        lhs,
        rhs,
        out=out,
        epilogue_tensors=epilogue_tensors,
        epilogue_ptrs_bytes=None,
        workspace=workspace,
        record_stream=record_stream,
    )
