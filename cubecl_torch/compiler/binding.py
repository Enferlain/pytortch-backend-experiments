"""Bind a descriptor and physical plan into the runtime launch contract.

This is the descriptor evaluation the Stage 2-5 runtimes did on every launch,
expressed once as runtime rules over the launch scalars. The resulting guards
and messages match ``stage5/artifact.py``.
"""

from cubecl_torch.compiler import column_plan
from cubecl_torch.compiler.errors import MalformedDescriptor
from cubecl_torch.runtime import dtypes, rules, validation
from cubecl_torch.runtime.artifact import Guard, LaunchShape, ScalarParam, TensorParam

REDUCTION_EXTENT = (
    "unsupported physical reduction extent (outer grid or reduction > 1048576)"
)
EMPTY_REDUCTION_EXTENT = (
    "unsupported empty reduction (reduction_extent == 0) for non-identity reduction"
)
NON_EMPTY_REDUCTION_TYPES = frozenset(
    {
        "max",
        "min",
        "fmax",
        "welford_reduce",
        "welford_combine",
        "online_softmax_reduce",
        "argmax",
        "argmin",
        "argmax_value",
        "argmin_value",
        "argmax_with_value",
        "argmin_with_value",
    }
)
REDUCTION_DOMAIN = "reduction output logical domain mismatch"
POINTWISE_EXTENT = "pointwise output extent mismatch"
RNG_EXTENT = "unsupported RNG physical extent: signed-i32 logical counter domain"
BUCKETIZE_I32_EXTENT = "bucketize boundaries_size exceeds int32 output range"
BUCKETIZE_EXTENT = "bucketize boundaries_size out of valid non-negative int64 range"
BUCKETIZE_STORAGE_SPAN = "bucketize storage_size exceeds validated buffer storage span"
BUCKETIZE_STRIDE_OVERFLOW = "bucketize stride must be non-negative and (boundaries_size - 1) * stride must fit int64"
COLUMN_EXTENT = "unsupported column physical contract: column extents outside initial qualified shapes"


def _mul(*args):
    return {"op": "mul", "args": list(args)}


def _column_rules():
    """FastDivmod metadata for the finite qualified column shapes, as tables."""
    keys = sorted(column_plan.SHAPES)  # (b, n) == (scalar 1, scalar 0)
    args = [rules.scalar(1), rules.scalar(0)]
    words = {key: column_plan.metadata((key[1], key[0])) for key in keys}
    return [
        {"op": "table", "args": args, "entries": [[list(k), words[k][i]] for k in keys]}
        for i in range(4)
    ]


def _buffer_alignments(semantic, plan):
    """Required base-pointer byte alignment per buffer for compiled vector accesses.

    Matches the exact vector_pointer emission rules in native pointwise/physical.rs
    and reduction/{vector,emit}.rs so direct LoadedKernel launches cannot bypass
    hardware alignment requirements.
    """
    alignments = [1] * len(semantic["buffers"])
    width = plan["vector_width"]
    if width <= 1:
        return alignments
    ops = semantic["ops"]
    if semantic["schema"] == 3:
        per_elem_stores = [
            op
            for op in ops
            if op["op"] == "store" and op.get("iteration_scope") != "outer"
        ]
        vec_stores = all(
            op["dtype"]
            in (
                "float32",
                "float64",
                "float16",
                "bfloat16",
                "int8",
                "int16",
                "int32",
                "int64",
                "uint8",
            )
            and validation.reduction_coefficient(op["index"]) == 1
            for op in per_elem_stores
        )
        for op in ops:
            kind = op["op"]
            if kind == "load":
                if validation.reduction_coefficient(op["index"]) != 1:
                    continue
            elif kind == "store":
                if op.get("iteration_scope") == "outer" or not vec_stores:
                    continue
            else:
                continue
            buf = op["buffer"]
            req = min(16, width * dtypes.BY_NAME[op["dtype"]].itemsize)
            alignments[buf] = max(alignments[buf], req)
    else:
        for op in ops:
            kind = op["op"]
            if kind == "load":
                if op["index"].get("op") == "constant":
                    continue
            elif kind != "store":
                continue
            buf = op["buffer"]
            req = min(16, width * dtypes.BY_NAME[op["dtype"]].itemsize)
            alignments[buf] = max(alignments[buf], req)
    return alignments


def _iter_ops(ops):
    for op in ops:
        yield op
        body = op.get("body")
        if isinstance(body, list):
            yield from _iter_ops(body)


def _buffer_has_indirect_store(ops, buffer_idx):
    for op in _iter_ops(ops):
        if (
            op.get("op") == "store"
            and op.get("buffer") == buffer_idx
            and validation.index_has_indirect_value(op.get("index"))
        ):
            return True
    return False


def bind(semantic, plan, manifest=None):
    """Contract fields for ``KernelArtifact`` (everything but PTX, entry, provenance).

    When ``manifest`` is ``None``, derives the exact InfoBuilder metadata byte
    count and zero dynamic shared memory directly from ``semantic`` and ``plan``
    so bridged kernels can build their contract validator without invoking the
    native Rust/NVRTC pipeline.
    """
    effects = semantic.get("effects", {})
    reduction = semantic["schema"] == 3
    ops = semantic["ops"]
    buffers = semantic["buffers"]
    has_read_write = any(b["access"] == "read_write" for b in buffers)
    has_partial_write = any(b.get("partial_write") for b in buffers)
    has_indirect_store = any(
        op.get("op") == "store" and validation.index_has_indirect_value(op.get("index"))
        for op in _iter_ops(ops)
    )
    guards = []
    if reduction:
        outer = semantic["outer"]
        extent = semantic["reduction_extent"]
        guards += [
            Guard("range", (outer,), REDUCTION_EXTENT, 0, 2147483647),
            Guard("range", (extent,), REDUCTION_EXTENT, 0, 1048576),
        ]
        if any(
            op.get("op") == "reduction"
            and op.get("reduction_type") in NON_EMPTY_REDUCTION_TYPES
            for op in ops
        ):
            guards.append(Guard("range", (extent,), EMPTY_REDUCTION_EXTENT, 1, None))
        # One guard per plain direct full-extent write output, by the domain its
        # one store covers: per row (outer) or per element (reduction).
        # Skip output_numel only for read_write and partial_write buffers (schema-3
        # reductions refuse indirect store addresses separately; pointwise scatter
        # exemptions apply only in the schema-4 branch below).
        scopes = {
            op["buffer"]: op.get("iteration_scope") for op in ops if op["op"] == "store"
        }
        last = len(buffers) - 1
        for buffer in sorted(scopes):
            if scopes[buffer] not in ("outer", "reduction"):
                raise MalformedDescriptor(REDUCTION_DOMAIN)
            b = buffers[buffer]
            if b["access"] == "read_write" or b.get("partial_write"):
                continue
            expected = _mul(outer, extent) if scopes[buffer] == "reduction" else outer
            guards.append(
                Guard(
                    "output_numel",
                    (expected,),
                    REDUCTION_DOMAIN,
                    buffer=None if buffer == last else buffer,
                )
            )
        n = _mul(outer, rules.constant(256))
        grid = rules.ceil_div(outer, plan["outputs_per_workgroup"])
    else:
        n = semantic["numel"]
        if not effects.get("mutation"):
            last = len(buffers) - 1
            for buffer, b in enumerate(buffers):
                if (
                    b["access"] == "write"
                    and not b.get("partial_write")
                    and not _buffer_has_indirect_store(ops, buffer)
                ):
                    guards.append(
                        Guard(
                            "output_numel",
                            (n,),
                            POINTWISE_EXTENT,
                            buffer=None if buffer == last else buffer,
                        )
                    )
        x, y, z = plan["workgroup"]
        span = x * y * z * plan["vector_width"] * plan["elements_per_unit"]
        grid = rules.ceil_div(n, span)
    if effects.get("rng") and not effects.get("mutation"):
        guards.append(Guard("range", (n,), RNG_EXTENT, maximum=(1 << 31) - 1))
    for op in _iter_ops(ops):
        if op.get("op") == "bucketize":
            is_i32 = op.get("dtype") == "int32"
            guards.append(
                Guard(
                    "range",
                    (op["boundaries_size"],),
                    BUCKETIZE_I32_EXTENT if is_i32 else BUCKETIZE_EXTENT,
                    0,
                    (1 << 31) - 1 if is_i32 else (1 << 63) - 2,
                )
            )
            guards.append(
                Guard(
                    "storage_span",
                    (op["boundaries_storage_size"],),
                    BUCKETIZE_STORAGE_SPAN,
                    buffer=op["boundaries_buffer"],
                )
            )
            guards.append(
                Guard(
                    "stride_product",
                    (op["boundaries_size"], op["boundaries_stride"]),
                    BUCKETIZE_STRIDE_OVERFLOW,
                    0,
                    (1 << 63) - 1,
                )
            )
            if op.get("sorter_buffer") is not None:
                guards.append(
                    Guard(
                        "storage_span",
                        (op["sorter_storage_size"],),
                        BUCKETIZE_STORAGE_SPAN,
                        buffer=op["sorter_buffer"],
                    )
                )
                guards.append(
                    Guard(
                        "stride_product",
                        (op["boundaries_size"], op["sorter_stride"]),
                        BUCKETIZE_STRIDE_OVERFLOW,
                        0,
                        (1 << 63) - 1,
                    )
                )
    count = len(semantic["scalars"])
    info = [n, *(rules.scalar(i) for i in range(count))]
    if plan["strategy"] == column_plan.STRATEGY:
        if count != 2:
            raise MalformedDescriptor("column plan requires exactly two scalars")
        guards.append(
            Guard(
                "member",
                (rules.scalar(1), rules.scalar(0)),
                COLUMN_EXTENT,
                allowed=tuple(sorted(column_plan.SHAPES)),
            )
        )
        info += _column_rules()
    expected_meta_bytes = 8 * (len(semantic["buffers"]) + len(info))
    if manifest is None:
        meta_bytes = expected_meta_bytes
        shared_bytes = 0
    else:
        metadata = manifest["metadata"]
        if metadata["bytes"] != expected_meta_bytes:
            raise MalformedDescriptor("InfoBuilder metadata ABI mismatch")
        meta_bytes = metadata["bytes"]
        shared_bytes = manifest["dynamic_shared_bytes"]
    x, y, z = plan["workgroup"]
    write_by_buf = validation.collect_write_indices(semantic["ops"])
    alignments = _buffer_alignments(semantic, plan)
    loop_bounds = (
        {"linear": semantic["outer"], "reduction": semantic["reduction_extent"]}
        if reduction
        else {"linear": semantic["numel"]}
    )
    return {
        "tensors": tuple(
            TensorParam(
                b["dtype"],
                tuple(b["size"]),
                tuple(b["stride"]),
                b["offset"],
                b["access"],
                write_by_buf.get(i, ())
                if b["access"] in ("write", "read_write")
                else (),
                alignments[i],
                bool(b.get("partial_write", False)),
            )
            for i, b in enumerate(buffers)
        ),
        "scalars": tuple(
            ScalarParam(s["positive"], s["dtype"]) for s in semantic["scalars"]
        ),
        "extent": n,
        "info_scalars": tuple(info),
        "metadata_words": meta_bytes // 8,
        "launch": LaunchShape(grid, (x, y, z), shared_bytes),
        "guards": tuple(guards),
        "threads": x * y * z,
        "plane_width": plan["plane_width"],
        "repeatable": not (
            effects.get("rng")
            or effects.get("mutation")
            or has_read_write
            or has_partial_write
            or has_indirect_store
        ),
        "loop_bounds": loop_bounds,
    }
