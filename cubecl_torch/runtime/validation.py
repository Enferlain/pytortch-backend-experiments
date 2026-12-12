"""Shared runtime launch-validation primitives for native and bridged kernels.

Imports only standard library modules and ``cubecl_torch.runtime.rules``,
preserving ``kernel-runtime`` layer independence (no compiler, Inductor, or
Dynamo imports).
"""

import math
import os

from cubecl_torch.runtime.rules import RuleDomainError, evaluate

# Default caller-tensor stream recording policy: False (matches PyTorch ops and
# Inductor Triton kernels). Opt in at module load via either env var.
RECORD_STREAM = (
    os.environ.get("CUBECL_RECORD_STREAM", "") == "1"
    or os.environ.get("CUBECL_TORCH_BRIDGE_RECORD_STREAM", "") == "1"
)


def rule_scalar_slots(tree, out=None):
    """Collects every scalar slot index referenced by a rule AST ``tree``."""
    if out is None:
        out = set()
    if not isinstance(tree, dict):
        return out
    op = tree.get("op")
    if op == "scalar":
        out.add(tree["slot"])
    for arg in tree.get("args", ()):
        rule_scalar_slots(arg, out)
    return out


def span_elems(size, stride, offset=0):
    """Elements from ``data_ptr()`` reached by ``(size, stride, offset)``."""
    if not size:
        return offset + 1
    for s in size:
        if s == 0:
            return 0
    return offset + 1 + sum((s - 1) * st for s, st in zip(size, stride, strict=True))


def tensor_span_bytes(tensor):
    """Bytes from ``tensor.data_ptr()`` reached by ``tensor``'s elements."""
    if tensor.numel() == 0:
        return 0
    last = sum(
        (n - 1) * st for n, st in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return (last + 1) * tensor.element_size()


def check_output_aliasing(storage_ptrs, ptrs, spans_bytes, output_indices, output_set):
    """Unified output aliasing check (stronger combined contract).

    An output must never share underlying storage with any input buffer, and
    two non-empty outputs may share underlying storage only as disjoint byte
    intervals ``[ptr, ptr + span_bytes)``. Empty outputs (``span_bytes == 0``)
    write nothing and cannot alias.

    Returns ``None`` when disjoint, or ``("input_alias", out_i, in_j)`` /
    ``("output_overlap", out_i, out_j)`` on violation.
    """
    n = len(storage_ptrs)
    for i in output_indices:
        si = spans_bytes[i]
        if si == 0:
            continue
        sp_i = storage_ptrs[i]
        pi = ptrs[i]
        end_i = pi + si
        for j in range(n):
            if j == i or storage_ptrs[j] != sp_i:
                continue
            if j not in output_set:
                return ("input_alias", i, j)
            sj = spans_bytes[j]
            if sj > 0:
                pj = ptrs[j]
                if pi < pj + sj and pj < end_i:
                    return ("output_overlap", i, j)
    return None


def validate_composed_domain(semantic, layout, packed_scalars):
    """Validates logical-vs-physical domain agreement and contiguous reduction
    stride for a composed schema-3 reduction.

    Returns ``None`` on success, or an error message string on mismatch.
    """
    try:
        expected_outer = evaluate(semantic["outer"], packed_scalars)
        expected_red = evaluate(semantic["reduction_extent"], packed_scalars)
        layout_outer = math.prod(layout["outer"]["dims"])
        red_dims = layout["reduction"]["dims"]
        red_strides = layout["reduction"]["strides"]
    except (
        RuleDomainError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        ZeroDivisionError,
    ) as exc:
        return f"composed_reduce_launch invalid extent or layout: {exc}"
    if len(red_dims) != 1 or len(red_strides) != 1:
        return "composed_reduce_launch requires one reduction dimension"
    if red_strides[0] != 1 and red_dims[0] > 1:
        return f"composed reduce: non-contiguous reduction layout (stride {red_strides[0]})"
    if layout_outer != expected_outer:
        return f"layout outer extent {layout_outer} disagrees with descriptor outer {expected_outer}"
    if red_dims[0] != expected_red:
        return f"layout reduction extent {red_dims[0]} disagrees with descriptor reduction_extent {expected_red}"
    return None
