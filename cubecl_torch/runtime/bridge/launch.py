"""Direct (unprepared) CubeK plain, fused, and composed reduction launch entry points."""

import json

from cubecl_torch.runtime import validation
from cubecl_torch.runtime.bridge import ffi as _ffi
from cubecl_torch.runtime.bridge.candidates import (
    SUPPORTED_FLOATS,
    _fused_reduce_candidates_entry,
    _reduce_candidates_entry,
    _span_bytes,
    _workspace_args_indexed,
)
from cubecl_torch.runtime.bridge.ffi import (
    ALIGNMENT,
    BridgeError,
    _device,
    _dtype_name,
    _dtype_name_and_bytes,
    _i64_array,
    _launch,
    _numerics,
    _observe,
    _pack_scalars,
    _stream,
    _u64_array,
)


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
        raise BridgeError("reduce_launch takes float32, float64, float16 or bfloat16")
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
    lib = _ffi._LIBRARY or _ffi.library()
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
        raise BridgeError("sum_rows takes float32, float64, float16 or bfloat16")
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
    lib = _ffi._LIBRARY or _ffi.library()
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
        if tuple(t.shape) != desc_size or (
            tuple(t.stride()) != desc_stride
            and not validation.layout_matches(
                t.shape, t.stride(), desc_size, desc_stride
            )
        ):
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
        if decl.get("access") in ("write", "read_write"):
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
    lib = _ffi._LIBRARY or _ffi.library()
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
