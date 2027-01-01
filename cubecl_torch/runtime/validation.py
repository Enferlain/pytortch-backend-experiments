"""Shared runtime launch-validation primitives for native and bridged kernels.

Imports only standard library modules and ``cubecl_torch.runtime.rules``,
preserving ``kernel-runtime`` layer independence (no compiler, Inductor, or
Dynamo imports).
"""

import json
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


def reduction_coefficient(tree):
    """Same static axis proof as Rust: only literal multipliers on the axis.

    Runtime coefficients that happen to equal zero/one are deliberately excluded
    until both compile-time lowering and runtime proof can express them. This
    also decides scalar broadcast vs vector memory, including syntactic r*0.
    """
    op = tree["op"]
    if op == "reduction":
        return 1
    if op in ("constant", "scalar", "linear"):
        return 0
    values = [reduction_coefficient(a) for a in tree.get("args", ())]
    if any(v is None for v in values):
        return None
    if op == "add":
        result = 0
        for value in values:
            result += value
            if not -(1 << 63) <= result < (1 << 63):
                return None
        return result
    if op == "mul":
        terms = [(i, c) for i, c in enumerate(values) if c != 0]
        if not terms:
            return 0
        if len(terms) != 1:
            return None
        i, result = terms[0]
        for j, a in enumerate(tree["args"]):
            if j != i:
                if a["op"] != "constant":
                    return None
                value = a["value"]
                if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
                    return None
                result *= value
                if not -(1 << 63) <= result < (1 << 63):
                    return None
        return result
    return None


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
    for arg in tree.get("args") or ():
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
            if op.get("op") == "bucketize":
                for key in (
                    "boundaries_size",
                    "boundaries_storage_size",
                    "boundaries_stride",
                    "sorter_storage_size",
                    "sorter_stride",
                ):
                    if key in op:
                        collect_scalar_slots(op[key], slots)
            body = op.get("body")
            if body:
                _walk_ops(body)

    _walk_ops(semantic.get("ops") or ())
    if layouts:
        collect_scalar_slots(layouts, slots)
    return tuple(sorted(slots))


def layout_matches(actual_size, actual_stride, expected_size, expected_stride):
    """Return True iff runtime ``(actual_size, actual_stride)`` matches the guard layout.

    Matches PyTorch/Inductor layout semantics:
      - Shapes (and ranks) must match exactly.
      - Any negative size or stride is rejected.
      - Empty tensors (``0 in expected_size``) have no addressable elements, so
        any non-negative strides match.
      - Dimensions with ``size == 1`` only ever take index 0 (``0 * stride == 0``),
        so their stride does not affect element addressing and is exempt; every
        dimension with ``size > 1`` must match strides exactly.
    """
    actual_size = tuple(actual_size)
    expected_size = tuple(expected_size)
    if actual_size != expected_size:
        return False
    actual_stride = tuple(actual_stride)
    expected_stride = tuple(expected_stride)
    if len(actual_stride) != len(expected_stride) or len(actual_stride) != len(
        expected_size
    ):
        return False
    if (
        any(s < 0 for s in expected_size)
        or any(st < 0 for st in actual_stride)
        or any(st < 0 for st in expected_stride)
    ):
        return False
    if actual_stride == expected_stride:
        return True
    if 0 in expected_size:
        return True
    return all(
        a == b
        for s, a, b in zip(expected_size, actual_stride, expected_stride, strict=True)
        if s > 1
    )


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


def collect_write_indices(ops, *, default_scope="linear"):
    """Collects ``{"index": ..., "scope": ...}`` records for every ``store`` and
    ``atomic_add`` op (including inside ``masked`` blocks), keyed by buffer index."""
    by_buf = {}

    def _walk(op_list):
        for op in op_list:
            if not isinstance(op, dict):
                continue
            name = op.get("op")
            buf = op.get("buffer")
            if (
                name in ("store", "atomic_add")
                and type(buf) is int
                and buf >= 0
                and "index" in op
            ):
                entry = {
                    "index": op["index"],
                    "scope": op.get("iteration_scope", default_scope),
                }
                by_buf.setdefault(buf, []).append(entry)
            body = op.get("body")
            if isinstance(body, (list, tuple)):
                _walk(body)

    _walk(ops or ())
    return {buf: tuple(items) for buf, items in by_buf.items()}


def index_has_indirect_value(tree):
    """Return True iff index/predicate AST ``tree`` references an indirect SSA ``value``."""
    if not isinstance(tree, dict):
        return False
    if tree.get("op") == "value":
        return True
    args = tree.get("args")
    return isinstance(args, (list, tuple)) and any(
        index_has_indirect_value(a) for a in args
    )


def layout_is_injective(size, stride):
    """Return True iff non-negative strided view ``(size, stride)`` is provably
    injective (no broadcast ``stride == 0`` on any active dim with ``size > 1``
    and no internal stride overlap).

    Empty tensors (``0 in size``) address no elements and return True.
    """
    if len(size) != len(stride):
        return False
    active = []
    for s, st in zip(size, stride, strict=True):
        if s < 0 or st < 0:
            return False
        if s == 0:
            return True
        if s > 1:
            if st == 0:
                return False
            active.append((s, st))
    active.sort(key=lambda pair: pair[1])
    span = 0
    for s, st in active:
        if span >= st:
            return False
        span += (s - 1) * st
    return True


def _extract_radix_digits(node, scalars, linear_bound, reduction_bound):
    """Decomposes an already overflow-checked direct index AST into
    ``(const_offset, digits)`` where each digit is
    ``(axis, div, mod, stride)`` with ``axis in ("linear", "reduction")``,
    ``div >= 1``, ``mod >= 1``, and ``stride > 0``. Returns ``None`` if the AST
    cannot be proven as an exact mixed-radix affine sum."""
    if not isinstance(node, dict):
        return None
    if _is_pure_scalar(node):
        val = _eval_pure_scalar_i64(node, scalars)
        return None if val is None else (val, [])
    op = node.get("op")
    if op == "linear":
        if type(linear_bound) is not int or linear_bound < 1:
            return None
        return (0, [("linear", 1, linear_bound, 1)])
    if op == "reduction":
        if type(reduction_bound) is not int or reduction_bound < 1:
            return None
        return (0, [("reduction", 1, reduction_bound, 1)])
    if op == "add":
        args = node.get("args")
        if not isinstance(args, list) or not args:
            return None
        const_off = 0
        digits = []
        for a in args:
            part = _extract_radix_digits(a, scalars, linear_bound, reduction_bound)
            if part is None:
                return None
            const_off += part[0]
            if not -I64_LIMIT <= const_off <= I64_LIMIT:
                return None
            digits.extend(part[1])
        return (const_off, digits)
    if op == "mul":
        args = node.get("args")
        if not isinstance(args, list) or not args:
            return None
        scale = 1
        var_args = []
        for a in args:
            if _is_pure_scalar(a):
                val = _eval_pure_scalar_i64(a, scalars)
                if val is None:
                    return None
                scale *= val
                if not -I64_LIMIT <= scale <= I64_LIMIT:
                    return None
            else:
                var_args.append(a)
        if scale <= 0 or len(var_args) != 1:
            return None
        inner = _extract_radix_digits(
            var_args[0], scalars, linear_bound, reduction_bound
        )
        if inner is None:
            return None
        scaled_off = scale * inner[0]
        if not -I64_LIMIT <= scaled_off <= I64_LIMIT:
            return None
        scaled_digits = []
        for axis, div, mod, st in inner[1]:
            nst = st * scale
            if nst > I64_LIMIT or (mod - 1) * nst > I64_LIMIT:
                return None
            scaled_digits.append((axis, div, mod, nst))
        return (scaled_off, scaled_digits)
    if op == "floor_div":
        args = node.get("args")
        if not isinstance(args, list) or len(args) != 2 or not _is_pure_scalar(args[1]):
            return None
        d = _eval_pure_scalar_i64(args[1], scalars)
        if d is None or d <= 0:
            return None
        lhs = args[0]
        if not isinstance(lhs, dict):
            return None
        lop = lhs.get("op")
        if lop in ("linear", "reduction"):
            bound = linear_bound if lop == "linear" else reduction_bound
            if type(bound) is not int or bound < 1:
                return None
            if bound == 1:
                return (0, [])
            if bound % d != 0:
                return None
            return (0, [(lop, d, bound // d, 1)])
        if lop == "mod":
            margs = lhs.get("args")
            if (
                not isinstance(margs, list)
                or len(margs) != 2
                or not _is_pure_scalar(margs[1])
                or not isinstance(margs[0], dict)
                or margs[0].get("op") not in ("linear", "reduction")
            ):
                return None
            axis = margs[0]["op"]
            bound = linear_bound if axis == "linear" else reduction_bound
            m = _eval_pure_scalar_i64(margs[1], scalars)
            if (
                type(bound) is not int
                or bound < 1
                or m is None
                or m <= 0
                or m % d != 0
                or bound % d != 0
            ):
                return None
            return (0, [(axis, d, min(m // d, bound // d), 1)])
        return None
    if op == "mod":
        args = node.get("args")
        if not isinstance(args, list) or len(args) != 2 or not _is_pure_scalar(args[1]):
            return None
        m = _eval_pure_scalar_i64(args[1], scalars)
        if m is None or m <= 0:
            return None
        lhs = args[0]
        if not isinstance(lhs, dict):
            return None
        lop = lhs.get("op")
        if lop in ("linear", "reduction"):
            bound = linear_bound if lop == "linear" else reduction_bound
            if type(bound) is not int or bound < 1:
                return None
            return (0, [(lop, 1, min(m, bound), 1)])
        if lop == "floor_div":
            dargs = lhs.get("args")
            if (
                not isinstance(dargs, list)
                or len(dargs) != 2
                or not _is_pure_scalar(dargs[1])
                or not isinstance(dargs[0], dict)
                or dargs[0].get("op") not in ("linear", "reduction")
            ):
                return None
            axis = dargs[0]["op"]
            bound = linear_bound if axis == "linear" else reduction_bound
            d = _eval_pure_scalar_i64(dargs[1], scalars)
            if type(bound) is not int or bound < 1 or d is None or d <= 0:
                return None
            if bound == 1:
                return (0, [])
            if bound % d != 0:
                return None
            return (0, [(axis, d, min(m, bound // d), 1)])
        return None
    return None


def write_indices_injective_and_confined(
    write_indices,
    size,
    stride,
    offset,
    scalars,
    linear_bound,
    reduction_bound=None,
):
    """Return True iff EVERY write op in ``write_indices`` maps the active
    iteration domain bijectively (injectively across threads/coordinates) onto
    element offsets strictly confined inside the buffer's declared strided
    footprint ``{offset + sum(i_m * stride[m]) | 0 <= i_m < size[m]}`` without
    signed ``int64`` overflow.

    Fail-closed: rejects colliding indices (e.g. ``constant(0)`` or
    ``linear % 2`` with ``numel > 2``), undersized targets (e.g. ``numel = 8``
    on a 4-element buffer), padding-gap writes, indirect indices, and overflow.
    """
    if (
        not write_indices
        or len(size) != len(stride)
        or offset < 0
        or linear_bound is None
        or linear_bound < 0
        or (reduction_bound is not None and reduction_bound < 0)
    ):
        return False
    if not layout_is_injective(size, stride):
        return False
    empty_buf = False
    active = []
    for s, st in zip(size, stride, strict=True):
        if s < 0 or st < 0:
            return False
        if s == 0:
            empty_buf = True
        elif s > 1 and st > 0:
            active.append((s, st))
    if linear_bound == 0:
        return True
    if empty_buf:
        return False

    # Coalesce exact contiguous dimension chains (set-preserving identity).
    active.sort(key=lambda pair: pair[1])
    coalesced = []
    for s, st in active:
        if coalesced and coalesced[-1][0] * coalesced[-1][1] == st:
            prev_s, prev_st = coalesced[-1]
            coalesced[-1] = (prev_s * s, prev_st)
        else:
            coalesced.append((s, st))
    coalesced.sort(key=lambda pair: pair[1], reverse=True)

    # Multiple stores to one read_write or partial_write buffer are race-free
    # only when every store targets the exact same coordinate mapping (e.g.
    # fill-then-masked-store at identical index). Conservatively reject multiple
    # distinct mappings such as `linear` and `linear + 1` across threads.
    if len(write_indices) > 1:
        canonical = None
        for wi in write_indices:
            if not isinstance(wi, dict) or "index" not in wi:
                return False
            key = (wi.get("scope", "linear"), json.dumps(wi["index"], sort_keys=True))
            if canonical is None:
                canonical = key
            elif key != canonical:
                return False

    for wi in write_indices:
        if not isinstance(wi, dict) or "index" not in wi:
            return False
        scope = wi.get("scope", "linear")
        if scope == "reduction":
            if reduction_bound is None:
                return False
            if reduction_bound == 0:
                continue
            r_bound = reduction_bound
        elif scope in ("linear", "outer"):
            r_bound = None
        else:
            return False
        if _index_range(wi["index"], scalars, linear_bound, r_bound) is None:
            return False
        extracted = _extract_radix_digits(wi["index"], scalars, linear_bound, r_bound)
        if extracted is None:
            return False
        const_off, digits = extracted
        # Every accessed element offset must lie at or above the view base offset.
        rel_off = const_off - offset
        if rel_off < 0:
            return False

        # 1. Prove bijective radix coverage of each active iteration axis.
        by_axis = {"linear": [], "reduction": []}
        for axis, div, mod, st in digits:
            if mod > 1:
                by_axis[axis].append((div, mod, st))
        expected_axes = [("linear", linear_bound)]
        if r_bound is not None:
            expected_axes.append(("reduction", r_bound))
        else:
            if by_axis["reduction"]:
                return False
        for axis, bound in expected_axes:
            axis_digits = sorted(by_axis[axis], key=lambda item: item[0])
            next_div = 1
            for div, mod, _st in axis_digits:
                if div != next_div:
                    return False
                next_div *= mod
            if next_div != bound:
                return False

        # 2. Prove combined digits across all axes map injectively (strictly nested strides).
        all_active = [
            (mod, st) for axis_list in by_axis.values() for _div, mod, st in axis_list
        ]
        all_active.sort(key=lambda pair: pair[1])
        span = 0
        for mod, st in all_active:
            if st <= 0 or span >= st:
                return False
            span += (mod - 1) * st

        # 3. Prove every written offset lies strictly inside the coalesced strided footprint.
        used = [0] * len(coalesced)
        rem = rel_off
        for idx, (dim_s, dim_st) in enumerate(coalesced):
            q, rem = divmod(rem, dim_st)
            if q >= dim_s:
                return False
            used[idx] = q
        if rem != 0:
            return False
        for mod, st in all_active:
            hi = mod - 1
            matched = False
            for idx, (dim_s, dim_st) in enumerate(coalesced):
                if st % dim_st == 0:
                    step = st // dim_st
                    if used[idx] + hi * step < dim_s:
                        used[idx] += hi * step
                        matched = True
                        break
            if not matched:
                return False
    return True


def _is_pure_scalar_predicate(node):
    if not isinstance(node, dict):
        return False
    op = node.get("op")
    if op == "bool_constant":
        return type(node.get("value")) is bool
    args = node.get("args")
    if not isinstance(args, list):
        return False
    if op in ("lt", "le", "gt", "ge", "eq", "ne"):
        return len(args) == 2 and all(_is_pure_scalar(a) for a in args)
    if op == "not":
        return len(args) == 1 and _is_pure_scalar_predicate(args[0])
    if op in ("and", "or"):
        return len(args) >= 2 and all(_is_pure_scalar_predicate(a) for a in args)
    return False


def _is_pure_scalar(node):
    if not isinstance(node, dict):
        return False
    op = node.get("op")
    if op == "constant":
        return type(node.get("value")) is int
    if op == "scalar":
        slot = node.get("slot")
        return type(slot) is int and slot >= 0
    if op == "abs":
        args = node.get("args")
        return isinstance(args, list) and len(args) == 1 and _is_pure_scalar(args[0])
    if op == "where":
        args = node.get("args")
        return (
            isinstance(args, list)
            and len(args) == 3
            and _is_pure_scalar_predicate(args[0])
            and _is_pure_scalar(args[1])
            and _is_pure_scalar(args[2])
        )
    if op in ("add", "mul", "floor_div", "mod", "max", "min"):
        args = node.get("args")
        min_arity = 2 if op in ("floor_div", "mod", "max", "min") else 1
        return (
            isinstance(args, list)
            and len(args) >= min_arity
            and (op not in ("floor_div", "mod") or len(args) == 2)
            and all(_is_pure_scalar(a) for a in args)
        )
    return False


def _predicate_bounds_truth(node, scalars, linear_bound, reduction_bound):
    """Validate predicate AST and determine static truth over operand intervals.

    Returns ``(valid, truth)`` where ``valid`` is False on any malformed node or
    operand overflow, and ``truth`` is ``True`` / ``False`` when statically
    determined by operand intervals or ``None`` otherwise.
    """
    if not isinstance(node, dict):
        return (False, None)
    op = node.get("op")
    if op == "bool_constant":
        val = node.get("value")
        return (True, val) if type(val) is bool else (False, None)
    args = node.get("args")
    if not isinstance(args, list):
        return (False, None)
    if op in ("lt", "le", "gt", "ge", "eq", "ne"):
        if len(args) != 2:
            return (False, None)
        lhs = _index_range(args[0], scalars, linear_bound, reduction_bound)
        rhs = _index_range(args[1], scalars, linear_bound, reduction_bound)
        if lhs is None or rhs is None:
            return (False, None)
        a_lo, a_hi = lhs
        b_lo, b_hi = rhs
        if op == "lt":
            if a_hi < b_lo:
                return (True, True)
            if a_lo >= b_hi:
                return (True, False)
            return (True, None)
        if op == "le":
            if a_hi <= b_lo:
                return (True, True)
            if a_lo > b_hi:
                return (True, False)
            return (True, None)
        if op == "gt":
            if a_lo > b_hi:
                return (True, True)
            if a_hi <= b_lo:
                return (True, False)
            return (True, None)
        if op == "ge":
            if a_lo >= b_hi:
                return (True, True)
            if a_hi < b_lo:
                return (True, False)
            return (True, None)
        if op == "eq":
            if a_lo == a_hi == b_lo == b_hi:
                return (True, True)
            if a_hi < b_lo or b_hi < a_lo:
                return (True, False)
            return (True, None)
        # op == "ne"
        if a_hi < b_lo or b_hi < a_lo:
            return (True, True)
        if a_lo == a_hi == b_lo == b_hi:
            return (True, False)
        return (True, None)
    if op == "not":
        if len(args) != 1:
            return (False, None)
        valid, truth = _predicate_bounds_truth(
            args[0], scalars, linear_bound, reduction_bound
        )
        if not valid:
            return (False, None)
        return (True, None if truth is None else (not truth))
    if op in ("and", "or"):
        if len(args) < 2:
            return (False, None)
        results = [
            _predicate_bounds_truth(a, scalars, linear_bound, reduction_bound)
            for a in args
        ]
        if any(not v for v, _ in results):
            return (False, None)
        truths = [t for _, t in results]
        if op == "and":
            if any(t is False for t in truths):
                return (True, False)
            if all(t is True for t in truths):
                return (True, True)
            return (True, None)
        if any(t is True for t in truths):
            return (True, True)
        if all(t is False for t in truths):
            return (True, False)
        return (True, None)
    return (False, None)


def _eval_pure_scalar_i64(node, scalars):
    """Evaluates a pure-scalar AST with strict left-to-right signed i64 overflow
    and exact-int checks. Returns ``int`` or ``None``."""
    rng = _index_range(node, scalars, None, None)
    if rng is None or rng[0] != rng[1]:
        return None
    return rng[0]


def _index_range(node, scalars, linear_bound, reduction_bound):
    """Conservative exact integer range ``(lo, hi)`` (inclusive) for a direct
    index AST over ``linear in [0, linear_bound)`` and optional
    ``reduction in [0, reduction_bound)``, enforcing signed ``int64`` bounds
    ``[-I64_LIMIT, I64_LIMIT]`` at every left-to-right intermediate operation so
    CUDA ``int64`` execution cannot overflow. Returns ``None`` on any violation."""
    if not isinstance(node, dict):
        return None
    op = node.get("op")
    if op == "constant":
        val = node.get("value")
        if type(val) is not int or not -I64_LIMIT <= val <= I64_LIMIT:
            return None
        return (val, val)
    if op == "scalar":
        slot = node.get("slot")
        if type(slot) is not int or not 0 <= slot < len(scalars):
            return None
        val = scalars[slot]
        if type(val) is not int or not -I64_LIMIT <= val <= I64_LIMIT:
            return None
        return (val, val)
    if op == "linear":
        if (
            type(linear_bound) is not int
            or linear_bound < 1
            or linear_bound - 1 > I64_LIMIT
        ):
            return None
        return (0, linear_bound - 1)
    if op == "reduction":
        if (
            type(reduction_bound) is not int
            or reduction_bound < 1
            or reduction_bound - 1 > I64_LIMIT
        ):
            return None
        return (0, reduction_bound - 1)
    args = node.get("args")
    if not isinstance(args, list) or not args:
        return None
    if op == "add":
        first = _index_range(args[0], scalars, linear_bound, reduction_bound)
        if first is None:
            return None
        lo, hi = first
        for a in args[1:]:
            r = _index_range(a, scalars, linear_bound, reduction_bound)
            if r is None:
                return None
            lo += r[0]
            hi += r[1]
            if lo < -I64_LIMIT or hi > I64_LIMIT:
                return None
        return (lo, hi)
    if op == "mul":
        first = _index_range(args[0], scalars, linear_bound, reduction_bound)
        if first is None:
            return None
        lo, hi = first
        for a in args[1:]:
            r = _index_range(a, scalars, linear_bound, reduction_bound)
            if r is None:
                return None
            prods = (lo * r[0], lo * r[1], hi * r[0], hi * r[1])
            lo, hi = min(prods), max(prods)
            if lo < -I64_LIMIT or hi > I64_LIMIT:
                return None
        return (lo, hi)
    if op in ("floor_div", "mod"):
        if len(args) != 2 or not _is_pure_scalar(args[1]):
            return None
        rhs = _eval_pure_scalar_i64(args[1], scalars)
        if rhs is None or rhs <= 0:
            return None
        lhs = _index_range(args[0], scalars, linear_bound, reduction_bound)
        # Require non-negative dividend so C/CUDA truncation matches Python //.
        if lhs is None or lhs[0] < 0:
            return None
        if op == "floor_div":
            return (lhs[0] // rhs, lhs[1] // rhs)
        if lhs[1] < rhs:
            return (lhs[0], lhs[1])
        return (0, rhs - 1)
    if op in ("max", "min"):
        if len(args) < 2:
            return None
        ranges = [_index_range(a, scalars, linear_bound, reduction_bound) for a in args]
        if any(r is None for r in ranges):
            return None
        if op == "max":
            return (max(r[0] for r in ranges), max(r[1] for r in ranges))
        return (min(r[0] for r in ranges), min(r[1] for r in ranges))
    if op == "abs":
        if len(args) != 1:
            return None
        r = _index_range(args[0], scalars, linear_bound, reduction_bound)
        if r is None:
            return None
        lo, hi = r
        if lo >= 0:
            res = (lo, hi)
        elif hi <= 0:
            res = (-hi, -lo)
        else:
            res = (0, max(-lo, hi))
        if res[1] > I64_LIMIT:
            return None
        return res
    if op == "where":
        if len(args) != 3:
            return None
        valid, truth = _predicate_bounds_truth(
            args[0], scalars, linear_bound, reduction_bound
        )
        then_rng = _index_range(args[1], scalars, linear_bound, reduction_bound)
        else_rng = _index_range(args[2], scalars, linear_bound, reduction_bound)
        if not valid or then_rng is None or else_rng is None:
            return None
        if truth is True:
            return then_rng
        if truth is False:
            return else_rng
        return (min(then_rng[0], else_rng[0]), max(then_rng[1], else_rng[1]))
    return None


def _extract_affine_terms(node, scalars, linear_bound, reduction_bound):
    """Decomposes an already overflow-checked direct index AST into
    ``(const_offset, [(coeff, hi), ...])`` where every term satisfies
    ``0 <= val <= hi`` and ``coeff > 0``. Returns ``None`` if the AST uses
    indirect values, negative coefficients, overflow, or unbounded/negative
    sub-expressions."""
    if not isinstance(node, dict):
        return None
    if _is_pure_scalar(node):
        val = _eval_pure_scalar_i64(node, scalars)
        return None if val is None else (val, [])
    op = node.get("op")
    if op == "add":
        args = node.get("args")
        if not isinstance(args, list) or not args:
            return None
        const_off = 0
        terms = []
        for a in args:
            part = _extract_affine_terms(a, scalars, linear_bound, reduction_bound)
            if part is None:
                return None
            const_off += part[0]
            if not -I64_LIMIT <= const_off <= I64_LIMIT:
                return None
            terms.extend(part[1])
        return (const_off, terms)
    if op == "mul":
        args = node.get("args")
        if not isinstance(args, list) or not args:
            return None
        scale = 1
        var_args = []
        for a in args:
            if _is_pure_scalar(a):
                val = _eval_pure_scalar_i64(a, scalars)
                if val is None:
                    return None
                scale *= val
                if not -I64_LIMIT <= scale <= I64_LIMIT:
                    return None
            else:
                var_args.append(a)
        if scale == 0:
            # Still validate every non-scalar operand against i64 overflow and
            # legal index ops (never short-circuit over indirect values or UB).
            for va in var_args:
                if _index_range(va, scalars, linear_bound, reduction_bound) is None:
                    return None
            return (0, [])
        if scale < 0:
            return None
        if (
            len(var_args) == 1
            and isinstance(var_args[0], dict)
            and var_args[0].get("op") == "add"
        ):
            inner = _extract_affine_terms(
                var_args[0], scalars, linear_bound, reduction_bound
            )
            if inner is None:
                return None
            scaled_off = scale * inner[0]
            if not -I64_LIMIT <= scaled_off <= I64_LIMIT:
                return None
            scaled_terms = []
            for c, hi in inner[1]:
                sc = scale * c
                if sc > I64_LIMIT or sc * hi > I64_LIMIT:
                    return None
                scaled_terms.append((sc, hi))
            return (scaled_off, scaled_terms)
        var_node = (
            var_args[0] if len(var_args) == 1 else {"op": "mul", "args": var_args}
        )
        rng = _index_range(var_node, scalars, linear_bound, reduction_bound)
        if rng is None or rng[0] < 0 or scale * rng[1] > I64_LIMIT:
            return None
        return (0, [(scale, rng[1])])
    rng = _index_range(node, scalars, linear_bound, reduction_bound)
    if rng is None or rng[0] < 0:
        return None
    return (0, [(1, rng[1])])


def store_indices_confined_to_view(
    write_indices,
    size,
    stride,
    offset,
    scalars,
    linear_bound,
    reduction_bound=None,
):
    """Returns True iff EVERY write op in ``write_indices`` is proven to write
    exclusively to element offsets inside the declared strided footprint
    ``{sum(i_m * stride[m]) | 0 <= i_m < size[m]}`` (with ``offset == 0``) and
    without signed ``int64`` intermediate overflow.

    Fail-closed: empty/missing ``write_indices``, non-zero ``offset``, indirect
    (``value``) indices, negative strides/coefficients, signed ``int64``
    overflow, or any write offset that could land in a padding gap return
    ``False`` (falling back to the flat 1D bounding-box aliasing check).
    """
    if (
        not write_indices
        or offset != 0
        or len(size) != len(stride)
        or linear_bound is None
        or linear_bound < 0
        or (reduction_bound is not None and reduction_bound < 0)
    ):
        return False
    empty_buf = False
    active = []
    for s, st in zip(size, stride, strict=True):
        if s < 0 or st < 0:
            return False
        if s == 0:
            empty_buf = True
        elif s > 1 and st > 0:
            active.append((s, st))
    if linear_bound == 0:
        return True
    if empty_buf:
        return False

    # Coalesce exact contiguous dimension chains (set-preserving identity):
    # {i * st + j * (s * st)} == {u * st | 0 <= u < s * s2}.
    active.sort(key=lambda pair: pair[1])
    coalesced = []
    for s, st in active:
        if coalesced and coalesced[-1][0] * coalesced[-1][1] == st:
            prev_s, prev_st = coalesced[-1]
            coalesced[-1] = (prev_s * s, prev_st)
        else:
            coalesced.append((s, st))
    coalesced.sort(key=lambda pair: pair[1], reverse=True)

    # Multiple stores to one read_write or partial_write buffer are race-free
    # only when every store targets the exact same coordinate mapping (e.g.
    # fill-then-masked-store at identical index). Conservatively reject multiple
    # distinct mappings such as `linear` and `linear + 1` across threads.
    if len(write_indices) > 1:
        canonical = None
        for wi in write_indices:
            if not isinstance(wi, dict) or "index" not in wi:
                return False
            key = (wi.get("scope", "linear"), json.dumps(wi["index"], sort_keys=True))
            if canonical is None:
                canonical = key
            elif key != canonical:
                return False

    for wi in write_indices:
        if not isinstance(wi, dict) or "index" not in wi:
            return False
        scope = wi.get("scope", "linear")
        if scope == "reduction":
            if reduction_bound is None:
                return False
            if reduction_bound == 0:
                continue
            r_bound = reduction_bound
        elif scope in ("linear", "outer"):
            r_bound = None
        else:
            return False
        # First prove the entire AST executes left-to-right in signed int64
        # without overflow, indirect values, or invalid scopes/operands.
        if _index_range(wi["index"], scalars, linear_bound, r_bound) is None:
            return False
        extracted = _extract_affine_terms(wi["index"], scalars, linear_bound, r_bound)
        if extracted is None:
            return False
        const_off, terms = extracted
        if const_off != 0:
            return False
        used = [0] * len(coalesced)
        for coeff, hi in terms:
            if hi == 0:
                continue
            matched = False
            for idx, (dim_s, dim_st) in enumerate(coalesced):
                if coeff % dim_st == 0:
                    step = coeff // dim_st
                    if used[idx] + hi * step < dim_s:
                        used[idx] += hi * step
                        matched = True
                        break
            if not matched:
                return False
    return True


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
    if not red_dims or len(red_dims) != len(red_strides):
        return "composed_reduce_launch requires non-empty matching reduction dimensions and strides"
    layout_red = math.prod(red_dims)
    inner_active = next(
        (i for i in range(len(red_dims) - 1, -1, -1) if red_dims[i] != 1),
        None,
    )
    if layout_red > 1 and inner_active is not None and red_strides[inner_active] != 1:
        return f"composed reduce: non-contiguous reduction layout (stride {red_strides[inner_active]})"
    if layout_outer != expected_outer:
        return f"layout outer extent {layout_outer} disagrees with descriptor outer {expected_outer}"
    if layout_red != expected_red:
        return f"layout reduction extent {layout_red} disagrees with descriptor reduction_extent {expected_red}"
    return None


def validate_bridged_direct_launch(
    kind,
    descriptor,
    tensors,
    scalars,
    outer,
    extent,
    *,
    error_cls=ValueError,
):
    """Unified write-safety, layout, span, and 4-tuple aliasing validator for
    direct public bridge launches (``bridge.scan_launch``, ``bridge.sort_launch``).

    Returns ``(device_index, ptrs, avail_bytes, packed_scalars)``.
    """
    import torch

    from cubecl_torch.runtime import dtypes as dtypes_mod

    if outer < 0 or extent < 0:
        raise error_cls(f"negative {kind} extent ({outer}, {extent})")
    buffers = descriptor.get("buffers") or ()
    if not buffers:
        raise error_cls(f"{kind} requires at least one buffer")
    if len(tensors) != len(buffers):
        raise error_cls(
            f"{kind} runtime buffer count {len(tensors)} != declared {len(buffers)}"
        )
    decl_scalars = descriptor.get("scalars") or ()
    if len(scalars) != len(decl_scalars):
        raise error_cls(
            f"{kind} runtime scalar count {len(scalars)} != declared {len(decl_scalars)}"
        )
    if decl_scalars:
        is_float = tuple(s.get("dtype") == "float64" for s in decl_scalars)
        is_positive = tuple(bool(s.get("positive", False)) for s in decl_scalars)
        try:
            packed = pack_scalars(scalars, is_float, is_positive, check_domain=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise error_cls(f"{kind} runtime scalar invalid: {exc}") from exc
    else:
        packed = ()

    target_dev = tensors[0].device
    if target_dev.type != "cuda":
        raise error_cls(f"{kind} requires CUDA tensors, got {target_dev}")
    write_by_buf = collect_write_indices(
        descriptor.get("ops") or (), default_scope="reduction"
    )
    outputs = tuple(
        i for i, b in enumerate(buffers) if b.get("access") in ("write", "read_write")
    )
    outputs_set = frozenset(outputs)

    ptrs = []
    avail_bytes = []
    storage_ptrs = []
    span_bytes = []
    views = []

    for idx, (tensor, buf) in enumerate(zip(tensors, buffers, strict=True)):
        if tensor.device != target_dev:
            raise error_cls(
                f"{kind} tensor {idx} on {tensor.device}, expected {target_dev}"
            )
        if tensor.is_neg() or tensor.is_conj():
            raise error_cls(f"{kind} tensor {idx} cannot be a lazy neg or conj view")
        if tensor.is_neg() or tensor.is_conj():
            raise error_cls(f"{kind} tensor {idx} cannot be a lazy neg or conj view")
        dt_name = buf.get("dtype")
        if dt_name not in dtypes_mod.BY_NAME:
            raise error_cls(f"{kind} buffer {idx} unknown dtype {dt_name!r}")
        expected_dt = dtypes_mod.BY_NAME[dt_name].torch_dtype
        if tensor.dtype != expected_dt:
            raise error_cls(
                f"{kind} tensor {idx} dtype {tensor.dtype}, expected {expected_dt}"
            )
        elem_size = expected_dt.itemsize
        if any(s < 0 for s in tensor.stride()):
            raise error_cls(
                f"{kind} tensor {idx} has negative stride {tuple(tensor.stride())}"
            )
        access = buf.get("access", "")
        partial_write = bool(buf.get("partial_write", False))
        if "size" in buf and "stride" in buf:
            try:
                exp_size = tuple(int(evaluate(r, packed)) for r in buf["size"])
                exp_stride = tuple(int(evaluate(r, packed)) for r in buf["stride"])
                exp_offset = (
                    int(evaluate(buf["offset"], packed)) if "offset" in buf else 0
                )
            except (
                RuleDomainError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                ZeroDivisionError,
            ) as exc:
                raise error_cls(
                    f"{kind} buffer {idx} layout evaluation failed: {exc}"
                ) from exc
            if (
                exp_offset < 0
                or any(s < 0 for s in exp_size)
                or any(s < 0 for s in exp_stride)
            ):
                raise error_cls(
                    f"{kind} buffer {idx} layout has negative offset, size, or stride"
                )
            if tensor.shape != exp_size or (
                tensor.stride() != exp_stride
                and not layout_matches(
                    tensor.shape, tensor.stride(), exp_size, exp_stride
                )
            ):
                raise error_cls(
                    f"{kind} tensor {idx} layout {tuple(tensor.shape)}/{tuple(tensor.stride())} "
                    f"!= expected {exp_size}/{exp_stride}"
                )
        else:
            exp_size = tuple(tensor.shape)
            exp_stride = tuple(tensor.stride())
            exp_offset = 0

        if access in ("write", "read_write") and not layout_is_injective(
            exp_size, exp_stride
        ):
            raise error_cls(
                f"{kind} tensor {idx} writable layout is non-injective "
                f"(broadcast or overlapping)"
            )
        if (
            access == "read_write" or partial_write
        ) and not write_indices_injective_and_confined(
            write_by_buf.get(idx, ()),
            exp_size,
            exp_stride,
            exp_offset,
            packed,
            outer,
            extent,
        ):
            raise error_cls(
                f"{kind} tensor {idx} read_write or partial_write store indices "
                f"are not provably injective and confined"
            )
        storage = tensor.untyped_storage()
        avail = storage.nbytes() - tensor.storage_offset() * elem_size
        s_elems = span_elems(exp_size, exp_stride, exp_offset)
        s_bytes = s_elems * elem_size
        t_bytes = span_elems(tuple(tensor.shape), tuple(tensor.stride()), 0) * elem_size
        req_bytes = max(s_bytes, t_bytes)
        if req_bytes > avail:
            raise error_cls(f"{kind} tensor {idx} layout exceeds storage")
        ptrs.append(tensor.data_ptr())
        avail_bytes.append(max(0, avail))
        storage_ptrs.append(storage.data_ptr())
        span_bytes.append(req_bytes)
        if access in ("write", "read_write") and store_indices_confined_to_view(
            write_by_buf.get(idx, ()),
            exp_size,
            exp_stride,
            exp_offset,
            packed,
            outer,
            extent,
        ):
            views.append((exp_size, exp_stride, elem_size, exp_offset))
        else:
            views.append(None)

    if outer > 0 and extent > 0:
        alias = check_output_aliasing(
            storage_ptrs,
            ptrs,
            span_bytes,
            outputs,
            outputs_set,
            views=tuple(views),
        )
        if alias is not None:
            raise error_cls(
                f"{kind} output buffers must not alias inputs or other outputs"
            )

    dev_idx = (
        target_dev.index
        if target_dev.index is not None
        else torch.cuda.current_device()
    )
    return dev_idx, ptrs, avail_bytes, packed


def validate_fused_epilogue_contract(
    descriptor,
    epilogue_tensors,
    numel,
    device_index,
    *,
    error_cls=ValueError,
):
    """Shared write-safety, address-confinement, and aliased-read validator for
    fused matmul/convolution epilogue descriptors (reused by both
    ``prepare_fused_matmul`` and ``prepare_fused_conv``).

    Validates:
      - descriptor ``buffers``/``ops`` structure and absence of runtime scalars;
      - every epilogue tensor is CUDA on ``cuda:{device_index}``, matches its
        declared dtype, has non-negative strides, and fits in its storage;
      - every ``load`` index AST over ``linear in [0, numel)`` executes without
        signed ``int64`` overflow and stays inside ``[0, buf_elems)``;
      - every ``store`` targets an injective tensor layout and passes
        ``write_indices_injective_and_confined`` over ``linear in [0, numel)``;
      - every read or store sharing memory with a writable buffer uses the exact
        same canonical index expression (allowing compatible in-place residuals
        while rejecting cross-coordinate races).
    """
    from cubecl_torch.runtime import dtypes as dtypes_mod

    if isinstance(descriptor, (bytes, bytearray)):
        descriptor = json.loads(descriptor.decode())
    elif isinstance(descriptor, str):
        descriptor = json.loads(descriptor)
    if not isinstance(descriptor, dict):
        raise error_cls("fused epilogue descriptor must be a JSON object")
    if descriptor.get("scalars"):
        raise error_cls("fused epilogue: runtime scalars are not supported")

    buffers = descriptor.get("buffers")
    ops = descriptor.get("ops")
    if not isinstance(buffers, list) or not isinstance(ops, list):
        raise error_cls("fused epilogue descriptor missing 'buffers' or 'ops'")
    if len(epilogue_tensors) != len(buffers):
        raise error_cls(
            f"fused epilogue received {len(epilogue_tensors)} tensors, "
            f"descriptor declares {len(buffers)}"
        )
    if numel < 0:
        raise error_cls(f"fused epilogue negative output numel {numel}")

    buf_elems_list = []
    ptrs = []
    spans = []
    for idx, (t, buf) in enumerate(zip(epilogue_tensors, buffers, strict=True)):
        if not t.is_cuda or t.device.index != device_index:
            raise error_cls(f"epilogue tensor {idx} must be on cuda:{device_index}")
        if t.is_neg() or t.is_conj():
            raise error_cls(f"epilogue tensor {idx} cannot be a lazy neg or conj view")
        if t.is_neg() or t.is_conj():
            raise error_cls(f"epilogue tensor {idx} cannot be a lazy neg or conj view")
        dt_name = buf.get("dtype") if isinstance(buf, dict) else None
        if dt_name not in dtypes_mod.BY_NAME:
            raise error_cls(f"epilogue buffer {idx} unknown dtype {dt_name!r}")
        expected_dt = dtypes_mod.BY_NAME[dt_name].torch_dtype
        if t.dtype != expected_dt:
            raise error_cls(
                f"epilogue tensor {idx} dtype {t.dtype}, expected {expected_dt}"
            )
        strides = tuple(int(s) for s in t.stride())
        shape = tuple(int(d) for d in t.shape)
        if any(s < 0 for s in strides):
            raise error_cls(f"epilogue tensor {idx} has negative stride {strides}")
        elem_size = expected_dt.itemsize
        req_elems = span_elems(shape, strides, 0)
        req_bytes = req_elems * elem_size
        storage = t.untyped_storage()
        avail = storage.nbytes() - t.storage_offset() * elem_size
        if req_bytes > avail:
            raise error_cls(f"epilogue tensor {idx} layout exceeds backing storage")
        buf_elems_list.append(req_elems)
        ptrs.append(t.data_ptr())
        spans.append(req_bytes)

    if numel == 0:
        return

    write_by_buf = collect_write_indices(ops, default_scope="linear")
    load_by_buf: dict[int, list[dict]] = {}
    for op_i, op in enumerate(ops):
        if not isinstance(op, dict):
            raise error_cls(f"epilogue op {op_i} must be an object")
        op_name = op.get("op")
        if op_name == "load":
            b = op.get("buffer")
            if type(b) is not int or not 0 <= b < len(buffers):
                raise error_cls(f"epilogue load op {op_i} invalid buffer {b!r}")
            idx_ast = op.get("index")
            if not isinstance(idx_ast, dict):
                raise error_cls(f"epilogue load op {op_i} missing index")
            rng = _index_range(idx_ast, (), numel, None)
            if rng is None or rng[0] < 0 or rng[1] >= buf_elems_list[b]:
                raise error_cls(
                    f"epilogue buffer {b} load index out of bounds [0, {buf_elems_list[b]})"
                )
            load_by_buf.setdefault(b, []).append(idx_ast)
        elif op_name == "store":
            b = op.get("buffer")
            if type(b) is not int or not 0 <= b < len(buffers):
                raise error_cls(f"epilogue store op {op_i} invalid buffer {b!r}")
            if not isinstance(op.get("index"), dict):
                raise error_cls(f"epilogue store op {op_i} missing index")

    # Prove every writable buffer has an injective tensor layout and provably
    # injective & confined store indices over linear in [0, numel).
    for b, w_list in write_by_buf.items():
        t = epilogue_tensors[b]
        shape = tuple(int(d) for d in t.shape)
        strides = tuple(int(s) for s in t.stride())
        if not layout_is_injective(shape, strides):
            raise error_cls(
                f"epilogue writable tensor {b} layout {shape}/{strides} is non-injective"
            )
        if not write_indices_injective_and_confined(
            w_list, shape, strides, 0, (), numel, None
        ):
            raise error_cls(
                f"epilogue writable buffer {b} store indices are not provably injective and confined"
            )

    # For every memory region touched by a store, require identical canonical
    # index expressions across all stores and aliased loads (no cross-coordinate races).
    group_store_key: dict[tuple[int, int], str] = {}
    for b, w_list in write_by_buf.items():
        mem = (ptrs[b], spans[b])
        for wi in w_list:
            key = json.dumps(wi["index"], sort_keys=True)
            prev = group_store_key.get(mem)
            if prev is None:
                group_store_key[mem] = key
            elif prev != key:
                raise error_cls(
                    f"epilogue writable buffer {b} has conflicting store index expressions"
                )
    for b, l_list in load_by_buf.items():
        mem = (ptrs[b], spans[b])
        store_key = group_store_key.get(mem)
        if store_key is not None:
            for idx_ast in l_list:
                if json.dumps(idx_ast, sort_keys=True) != store_key:
                    raise error_cls(
                        f"aliased read/write epilogue buffer {b} load index does not match store index"
                    )
