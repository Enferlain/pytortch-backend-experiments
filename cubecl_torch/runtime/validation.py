"""Shared runtime launch-validation primitives for native and bridged kernels.

Imports only standard library modules and ``cubecl_torch.runtime.rules``,
preserving ``kernel-runtime`` layer independence (no compiler, Inductor, or
Dynamo imports).
"""

import math
import operator
import os
import struct
import threading
import weakref

from cubecl_torch.runtime.rules import LIMIT as I64_LIMIT
from cubecl_torch.runtime.rules import RuleDomainError, evaluate

# Default caller-tensor stream recording policy: False (matches PyTorch ops and
# Inductor Triton kernels). Opt in at module load via either env var.
RECORD_STREAM = (
    os.environ.get("CUBECL_RECORD_STREAM", "") == "1"
    or os.environ.get("CUBECL_TORCH_BRIDGE_RECORD_STREAM", "") == "1"
)

# Native-endian float64 <-> signed i64 bit-pattern packing (shared by native
# metadata slots and bridged composed-reduce scalar slots).
_F64 = struct.Struct("=d")
_I64 = struct.Struct("=q")

# Exact 5-class pointer alignment lookup table indexed by ``ptr & 15``:
# identical to ``16 if not ptr else min(16, ptr & -ptr)`` for all ptr >= 0,
# preserving {1, 2, 4, 8, 16}-byte alignment classes from legality.signature.
ALIGN_CLASS = (16, 1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1, 2, 1)


def _is_bool_like(val):
    if isinstance(val, bool):
        return True
    if type(val).__name__ == "bool_":
        return True
    dtype = getattr(val, "dtype", None)
    return dtype is not None and str(dtype) in ("torch.bool", "bool")


class _ThreadToken:
    """Empty TLS lifetime sentinel (no ``__del__``, no weakref callbacks)."""

    __slots__ = ("__weakref__",)


class ShardedCounter:
    """Lock-free hot-path monotonic counter for free-threaded CPython.

    ``inc()`` mutates only a thread-owned 1-element list (zero lock acquisition
    on steady-state calls). Exited threads are detected via plain ``weakref.ref``
    polling under ``_lock`` with zero ``__del__`` or weakref callbacks, so
    deadlock during GC/retirement is impossible. Resets adjust ``_offset`` under
    ``_lock`` without ever mutating another thread's slot.
    """

    def __init__(self, initial=0):
        self._lock = threading.Lock()
        self._retired = 0
        self._offset = initial
        self._entries = []
        self._prune_threshold = 64
        self._tls = threading.local()

    def _register_thread(self):
        token = _ThreadToken()
        box = [0]
        ref = weakref.ref(token)
        entry = (token, box)
        self._tls.entry = entry
        with self._lock:
            if len(self._entries) >= self._prune_threshold:
                self._snapshot_raw_locked()
            self._entries.append((ref, box))
        return entry

    def _snapshot_raw_locked(self):
        alive = []
        retired = self._retired
        total = retired
        for ref, box in self._entries:
            # Check liveness BEFORE reading box[0]: once ref() is None, the
            # owning thread has already torn down its TLS and will never write
            # box[0] again, guaranteeing lossless retirement.
            if ref() is None:
                val = box[0]
                retired += val
                total += val
            else:
                val = box[0]
                alive.append((ref, box))
                total += val
        self._retired = retired
        self._entries = alive
        self._prune_threshold = max(64, len(alive) * 2)
        return total

    def inc(self):
        entry = getattr(self._tls, "entry", None)
        if entry is None:
            entry = self._register_thread()
        entry[1][0] += 1

    @property
    def value(self):
        with self._lock:
            return self._snapshot_raw_locked() + self._offset

    def set(self, val):
        with self._lock:
            raw = self._snapshot_raw_locked()
            self._offset = val - raw


def pack_scalars(scalars, is_float, is_positive, *, check_domain=True):
    """Strictly validates and packs runtime ``scalars`` into canonical signed
    i64 slot values (float64 values travel as their IEEE-754 bit patterns).

    For int64 slots, uses ``operator.index()`` and explicitly rejects ``bool``.
    For float64 slots, rejects ``bool``/bool-tensors and string/bytes/memoryview
    values. When ``check_domain`` is True, also enforces signed i64 bounds and
    positive index domains.
    """
    n = len(is_float)
    if len(scalars) != n:
        raise ValueError(f"got {len(scalars)} runtime scalars for {n} declared")
    if n == 0:
        return ()
    packed = []
    for i, (val, flt, pos) in enumerate(
        zip(scalars, is_float, is_positive, strict=True)
    ):
        if flt:
            if isinstance(
                val, (bool, str, bytes, bytearray, memoryview)
            ) or _is_bool_like(val):
                raise TypeError(
                    f"runtime scalar slot {i} expects float64, got "
                    f"{type(val).__name__}: {val!r}"
                )
            packed.append(_I64.unpack(_F64.pack(float(val)))[0])
        else:
            if _is_bool_like(val):
                raise TypeError(
                    f"runtime scalar slot {i} expects int64, got bool: {val!r}"
                )
            try:
                iv = operator.index(val)
            except TypeError as exc:
                raise TypeError(
                    f"runtime scalar slot {i} is not an integer: {val!r}"
                ) from exc
            if check_domain:
                if not -I64_LIMIT <= iv <= I64_LIMIT:
                    raise ValueError(f"runtime scalar slot {i} outside i64: {iv}")
                if pos and iv <= 0:
                    raise ValueError(
                        f"runtime scalar slot {i} = {iv} violates positive index domain"
                    )
            packed.append(iv)
    return tuple(packed)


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


def collect_scalar_slots(node, out=None):
    """Collects every scalar slot index referenced by ``{"op": "scalar", "slot": i}``
    nodes anywhere inside nested rule ASTs, lists, or symbolic layout dicts."""
    if out is None:
        out = set()
    if isinstance(node, dict):
        if node.get("op") == "scalar" and "slot" in node:
            out.add(node["slot"])
        for value in node.values():
            if isinstance(value, (dict, list, tuple)):
                collect_scalar_slots(value, out)
    elif isinstance(node, (list, tuple)):
        for item in node:
            if isinstance(item, (dict, list, tuple)):
                collect_scalar_slots(item, out)
    return out


def geometry_scalar_slots(semantic, layouts=None, *, extra_slots=()):
    """Sorted tuple of scalar slot indices affecting geometry, layouts, or
    legality (excluding ordinary computation ``scalar_value`` ops)."""
    slots = set(extra_slots)
    for key in ("numel", "outer", "reduction_extent"):
        if key in semantic:
            collect_scalar_slots(semantic[key], slots)
    for buf in semantic.get("buffers") or ():
        for key in ("size", "stride", "offset"):
            if key in buf:
                collect_scalar_slots(buf[key], slots)

    def _walk_ops(ops):
        for op in ops:
            if "index" in op:
                collect_scalar_slots(op["index"], slots)
            body = op.get("body")
            if body:
                _walk_ops(body)

    _walk_ops(semantic.get("ops") or ())
    if layouts:
        collect_scalar_slots(layouts, slots)
    return tuple(sorted(slots))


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


def strided_views_disjoint(ptr_a, view_a, ptr_b, view_b):
    """Returns True when two non-empty strided byte-views are provably disjoint
    via periodic modular residue separation.

    Each view is ``(size, stride, elem_size, offset)`` where ``size`` and
    ``stride`` are element counts, ``elem_size`` is bytes per element, and
    ``offset`` is an extra descriptor element offset. Non-zero descriptor
    offsets, negative sizes/strides, or missing views conservatively return
    ``False`` (requiring 1D flat bounding-box disjointness).

    Proof: for any positive byte modulus ``P``, partitioning a view's active
    dimensions (``s > 1`` and ``d = stride * elem_size > 0``) into coarse dims
    (``d % P == 0``) and inner dims (``d % P != 0``) guarantees every accessed
    byte satisfies ``addr mod P in [(ptr + t) mod P | 0 <= t < w]`` where
    ``w = elem_size + sum((s - 1) * d for inner dims)``. When ``w_a <= P``,
    ``w_b <= P``, and ``delta = (ptr_b - ptr_a) % P`` satisfies
    ``delta >= w_a`` and ``delta + w_b <= P``, the two residue arcs on
    ``Z / P Z`` are disjoint, so no byte address can lie in both views.
    """
    if view_a is None or view_b is None:
        return False
    size_a, stride_a, elem_a, off_a = view_a
    size_b, stride_b, elem_b, off_b = view_b
    if (
        off_a != 0
        or off_b != 0
        or elem_a <= 0
        or elem_b <= 0
        or len(size_a) != len(stride_a)
        or len(size_b) != len(stride_b)
    ):
        return False
    dims_a = []
    empty = False
    for s, st in zip(size_a, stride_a, strict=True):
        if s < 0 or st < 0:
            return False
        if s == 0:
            empty = True
        elif s > 1 and st > 0:
            dims_a.append((s, st * elem_a))
    dims_b = []
    for s, st in zip(size_b, stride_b, strict=True):
        if s < 0 or st < 0:
            return False
        if s == 0:
            empty = True
        elif s > 1 and st > 0:
            dims_b.append((s, st * elem_b))
    if empty:
        return True

    candidates = set()
    for _, da in dims_a:
        candidates.add(da)
    for _, db in dims_b:
        candidates.add(db)
    for _, da in dims_a:
        for _, db in dims_b:
            g = math.gcd(da, db)
            if g > 1:
                candidates.add(g)

    for period in candidates:
        w_a = elem_a + sum((s - 1) * d for s, d in dims_a if d % period != 0)
        if w_a > period:
            continue
        w_b = elem_b + sum((s - 1) * d for s, d in dims_b if d % period != 0)
        if w_b > period:
            continue
        delta = (ptr_b - ptr_a) % period
        if delta >= w_a and delta + w_b <= period:
            return True
    return False


def check_output_aliasing(
    storage_ptrs, ptrs, spans_bytes, output_indices, output_set, views=None
):
    """Unified output aliasing check (stronger combined contract).

    An output must never share underlying storage with any input buffer, and
    two non-empty outputs may share underlying storage only when their accessed
    byte sets are provably disjoint: either their 1D flat bounding boxes
    ``[ptr, ptr + span_bytes)`` do not overlap (fast path), or ``views`` proves
    their strided layouts disjoint (e.g. interleaved slices of a ``cat`` buffer
    along an inner dimension). Empty outputs (``span_bytes == 0``) write
    nothing and cannot alias.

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
                if (
                    pi < pj + sj
                    and pj < end_i
                    and (
                        views is None
                        or not strided_views_disjoint(pi, views[i], pj, views[j])
                    )
                ):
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
