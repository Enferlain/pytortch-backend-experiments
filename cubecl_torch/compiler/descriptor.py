"""Semantic descriptor validation and the schema-5 packet sent to the compiler.

A semantic descriptor (schema 3 or 4) states what a kernel computes: buffers with
symbolic layouts, runtime scalars, SSA ops and extents. The packet adds the
physical plan and a content-derived entry point.

Runtime scalars are i64 shape values or float64 values. Only i64 scalars may
appear in layout rules; a float64 scalar is read by a ``scalar_value`` op and
travels to the kernel as its bit pattern in the same i64 metadata slot.
"""

import hashlib
import json

from cubecl_torch.compiler.errors import MalformedDescriptor
from cubecl_torch.runtime import dtypes

# Semantic schemas the schema-5 packet replays (pointwise 4, reduction 3).
SCHEMAS = (3, 4)
DTYPES = tuple(
    dtypes.BY_NAME[name].name
    for name in (
        "float32",
        "float64",
        "float16",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e5m2",
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
    )
)
# Integer and bool value dtypes: (signed, width in bits; bool is 1). Mirrors
# native/src/ir.rs DTYPE_FACTS. Values may have these dtypes without their storage.
INTEGERS = dict(dtypes.INTEGERS)
SCALAR_DTYPES = tuple(dtypes.BY_NAME[name].name for name in ("int64", "float64"))
RULE_OPS = (
    "constant",
    "scalar",
    "add",
    "mul",
    "floor_div",
    "mod",
    "max",
    "min",
    "abs",
    "where",
)
PREDICATE_OPS = (
    "bool_constant",
    "lt",
    "le",
    "gt",
    "ge",
    "eq",
    "ne",
    "and",
    "or",
    "not",
)
# Buffers a kernel may declare, inputs and outputs together.
MAX_BUFFERS = 16
# A sanity bound on descriptor size, not a kernel limit: kernels address through
# flattened index expressions. Matches eager CUDA's OffsetCalculator MAX_DIMS.
MAX_RANK = 25
INDEX_LIMIT = (1 << 63) - 1


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _predicate(tree, scalars, where):
    if not isinstance(tree, dict) or tree.get("op") not in PREDICATE_OPS:
        raise MalformedDescriptor(f"{where}: not a layout predicate: {tree!r}")
    op = tree["op"]
    if op == "bool_constant":
        if type(tree.get("value")) is not bool:
            raise MalformedDescriptor(f"{where}: bool_constant without a bool value")
        return
    args = tree.get("args")
    if not isinstance(args, list) or not args:
        raise MalformedDescriptor(f"{where}: {op} without arguments")
    if op in ("lt", "le", "gt", "ge", "eq", "ne"):
        if len(args) != 2:
            raise MalformedDescriptor(f"{where}: {op} requires exactly 2 arguments")
        _rule(args[0], scalars, f"{where}.args[0]")
        _rule(args[1], scalars, f"{where}.args[1]")
    elif op == "not":
        if len(args) != 1:
            raise MalformedDescriptor(f"{where}: not requires exactly 1 argument")
        _predicate(args[0], scalars, f"{where}.args[0]")
    else:
        if len(args) < 2:
            raise MalformedDescriptor(f"{where}: {op} requires at least 2 arguments")
        for i, arg in enumerate(args):
            _predicate(arg, scalars, f"{where}.args[{i}]")


def _positive_rule(tree, scalars):
    """Mirror ``native/src/semantic/validate.rs:positive_index`` on layout rules."""
    if not isinstance(tree, dict):
        return False
    op = tree.get("op")
    if op == "constant":
        val = tree.get("value")
        return type(val) is int and 0 < val <= INDEX_LIMIT
    if op == "scalar":
        slot = tree.get("slot")
        return (
            type(slot) is int
            and 0 <= slot < len(scalars)
            and scalars[slot] == ("int64", True)
        )
    args = tree.get("args")
    if not isinstance(args, list):
        return False
    if op in ("add", "mul", "min"):
        return len(args) >= 2 and all(_positive_rule(a, scalars) for a in args)
    if op == "max":
        return len(args) >= 2 and any(_positive_rule(a, scalars) for a in args)
    if op == "where":
        return (
            len(args) == 3
            and _positive_rule(args[1], scalars)
            and _positive_rule(args[2], scalars)
        )
    return False


def _rule(tree, scalars, where):
    """``scalars`` is a list of ``(dtype, positive)`` tuples in slot order."""
    if not isinstance(tree, dict) or tree.get("op") not in RULE_OPS:
        raise MalformedDescriptor(f"{where}: not a layout expression: {tree!r}")
    op = tree["op"]
    if op == "constant":
        val = tree.get("value")
        if type(val) is not int:
            raise MalformedDescriptor(f"{where}: constant without an integer value")
        if not -INDEX_LIMIT <= val <= INDEX_LIMIT:
            raise MalformedDescriptor(
                f"{where}: constant {val} outside bounded signed i64"
            )
    elif op == "scalar":
        if type(tree.get("slot")) is not int or not 0 <= tree["slot"] < len(scalars):
            raise MalformedDescriptor(
                f"{where}: scalar slot {tree.get('slot')!r} outside the {len(scalars)} declared scalars"
            )
        if scalars[tree["slot"]][0] != "int64":
            raise MalformedDescriptor(
                f"{where}: layout expression references float scalar slot {tree['slot']}"
            )
    elif op == "where":
        args = tree.get("args")
        if not isinstance(args, list) or len(args) != 3:
            raise MalformedDescriptor(f"{where}: where requires exactly 3 arguments")
        _predicate(args[0], scalars, f"{where}.args[0]")
        _rule(args[1], scalars, f"{where}.args[1]")
        _rule(args[2], scalars, f"{where}.args[2]")
    else:
        args = tree.get("args")
        if not isinstance(args, list) or not args:
            raise MalformedDescriptor(f"{where}: {op} without arguments")
        if op == "abs" and len(args) != 1:
            raise MalformedDescriptor(f"{where}: abs requires exactly 1 argument")
        if op in ("add", "mul", "max", "min") and len(args) < 2:
            raise MalformedDescriptor(f"{where}: {op} requires at least 2 arguments")
        if op in ("floor_div", "mod") and len(args) != 2:
            raise MalformedDescriptor(f"{where}: {op} requires exactly 2 arguments")
        for i, arg in enumerate(args):
            _rule(arg, scalars, f"{where}.args[{i}]")
        if op in ("floor_div", "mod") and not _positive_rule(args[1], scalars):
            raise MalformedDescriptor(
                f"{where}: {op} divisor requires positive constant/scalar domain"
            )


def _index_has_indirect_value(tree):
    if not isinstance(tree, dict):
        return False
    if tree.get("op") == "value":
        return True
    args = tree.get("args")
    return isinstance(args, (list, tuple)) and any(
        _index_has_indirect_value(a) for a in args
    )


def _const_int(expr):
    if isinstance(expr, dict) and expr.get("op") == "constant":
        val = expr.get("value")
        if type(val) is int:
            return val
    return None


def _static_buffer_span(buf):
    offset = _const_int(buf.get("offset"))
    if offset is None:
        return None
    if offset < 0:
        raise MalformedDescriptor("buffer offset must be non-negative")
    sizes = buf.get("size")
    strides = buf.get("stride")
    if (
        not isinstance(sizes, list)
        or not isinstance(strides, list)
        or len(sizes) != len(strides)
    ):
        return None
    c_sizes = []
    c_strides = []
    for s, st in zip(sizes, strides, strict=True):
        sv = _const_int(s)
        stv = _const_int(st)
        if sv is None or stv is None:
            return None
        if sv < 0 or stv < 0:
            raise MalformedDescriptor("buffer size and stride must be non-negative")
        c_sizes.append(sv)
        c_strides.append(stv)
    if 0 in c_sizes:
        return 0
    return (
        offset + 1 + sum((s - 1) * st for s, st in zip(c_sizes, c_strides, strict=True))
    )


def _check_bucketize_static_bounds(op, buffers, where):
    i64_max = (1 << 63) - 1
    b_size = _const_int(op.get("boundaries_size"))
    b_stor = _const_int(op.get("boundaries_storage_size"))
    b_stride = _const_int(op.get("boundaries_stride"))
    if b_size is not None:
        if b_size < 0 or b_size >= i64_max:
            raise MalformedDescriptor(
                f"{where}: bucketize boundaries_size out of valid non-negative int64 range"
            )
        if op.get("dtype") == "int32" and b_size > (1 << 31) - 1:
            raise MalformedDescriptor(
                f"{where}: bucketize boundaries_size exceeds int32 output range"
            )
    if b_stor is not None:
        if b_stor < 0:
            raise MalformedDescriptor(
                f"{where}: bucketize boundaries_storage_size must be non-negative"
            )
        b_span = _static_buffer_span(buffers[op["boundaries_buffer"]])
        if b_span is not None and b_stor > b_span:
            raise MalformedDescriptor(
                f"{where}: bucketize boundaries_storage_size ({b_stor}) exceeds "
                f"boundaries buffer storage span ({b_span})"
            )
    if b_stride is not None:
        if b_stride < 0:
            raise MalformedDescriptor(
                f"{where}: bucketize boundaries_stride must be non-negative"
            )
        if b_size is not None and b_size > 1 and (b_size - 1) * b_stride > i64_max:
            raise MalformedDescriptor(
                f"{where}: bucketize boundaries stride product overflows int64"
            )
    if op.get("sorter_buffer") is not None:
        s_stor = _const_int(op.get("sorter_storage_size"))
        s_stride = _const_int(op.get("sorter_stride"))
        if s_stor is not None:
            if s_stor < 0:
                raise MalformedDescriptor(
                    f"{where}: bucketize sorter_storage_size must be non-negative"
                )
            s_span = _static_buffer_span(buffers[op["sorter_buffer"]])
            if s_span is not None and s_stor > s_span:
                raise MalformedDescriptor(
                    f"{where}: bucketize sorter_storage_size ({s_stor}) exceeds "
                    f"sorter buffer storage span ({s_span})"
                )
        if s_stride is not None:
            if s_stride < 0:
                raise MalformedDescriptor(
                    f"{where}: bucketize sorter_stride must be non-negative"
                )
            if b_size is not None and b_size > 1 and (b_size - 1) * s_stride > i64_max:
                raise MalformedDescriptor(
                    f"{where}: bucketize sorter stride product overflows int64"
                )


def _iter_ops(ops):
    for op in ops:
        yield op
        if isinstance(op.get("body"), list):
            yield from _iter_ops(op["body"])


def _index_value_ids(tree):
    out = []

    def walk(v):
        if not isinstance(v, dict):
            return
        if v.get("op") == "value":
            if isinstance(v.get("id"), str):
                out.append(v["id"])
            return
        args = v.get("args")
        if isinstance(args, list):
            for a in args:
                walk(a)

    walk(tree)
    return out


def _reduction_dependencies(op_id, by_id, ready, needed):
    if op_id in ready or op_id in needed:
        return
    needed.add(op_id)
    op = by_id.get(op_id)
    if op is None:
        return
    for a in op.get("args") or ():
        if isinstance(a, str):
            _reduction_dependencies(a, by_id, ready, needed)
    if "index" in op:
        for vid in _index_value_ids(op["index"]):
            _reduction_dependencies(vid, by_id, ready, needed)
    if isinstance(op.get("result"), str):
        _reduction_dependencies(op["result"], by_id, ready, needed)
    if isinstance(op.get("body"), list):

        def walk_body(body):
            for inner in body:
                for a in inner.get("args") or ():
                    if isinstance(a, str):
                        _reduction_dependencies(a, by_id, ready, needed)
                if "index" in inner:
                    for vid in _index_value_ids(inner["index"]):
                        _reduction_dependencies(vid, by_id, ready, needed)
                if isinstance(inner.get("result"), str):
                    _reduction_dependencies(inner["result"], by_id, ready, needed)
                if isinstance(inner.get("body"), list):
                    walk_body(inner["body"])

        walk_body(op["body"])


def check_buffers(buffers, ops, *, reduction):
    """The buffer contract: read buffers, then read_write buffers, then write
    buffers, with at least one writable buffer. Mirrors native semantic/validate.rs
    ``check_buffers``."""
    phase = 0  # 0 = read, 1 = read_write, 2 = write
    has_writable = False
    for i, b in enumerate(buffers):
        access = b.get("access", "missing")
        if access == "read":
            next_phase = 0
        elif access == "read_write":
            has_writable = True
            next_phase = 1
        elif access == "write":
            has_writable = True
            next_phase = 2
        else:
            raise MalformedDescriptor(
                f"buffer {i} has unsupported access {access}: expected read, read_write, or write"
            )
        if next_phase < phase:
            expected = "read_write or write" if phase == 1 else "write"
            raise MalformedDescriptor(
                f"buffer {i} has access {access}, expected {expected}: inputs precede outputs"
            )
        phase = next_phase
        if "partial_write" in b:
            pw = b["partial_write"]
            if type(pw) is not bool:
                raise MalformedDescriptor(f"buffer {i} partial_write must be a boolean")
            if pw and access != "write":
                raise MalformedDescriptor(
                    f"buffer {i} partial_write is only valid on write buffers"
                )
    if not has_writable:
        raise MalformedDescriptor("descriptor declares no output buffer")

    load_count = [0] * len(buffers)
    write_count = [0] * len(buffers)
    stored_rw = set()
    rw_index = [None] * len(buffers)
    pw_index = [None] * len(buffers)

    def walk(ops):
        for op in ops:
            name = op.get("op")
            if name in ("load", "store", "atomic_add"):
                i = op.get("buffer")
                if not (type(i) is int and 0 <= i < len(buffers)):
                    raise MalformedDescriptor(
                        f"{name} references buffer {i!r} outside the {len(buffers)} declared"
                    )
                access = buffers[i]["access"]
                if name == "load":
                    if access == "write":
                        raise MalformedDescriptor(f"load from output buffer {i}")
                    if access == "read_write":
                        if i in stored_rw:
                            raise MalformedDescriptor(
                                f"load after store on read_write buffer {i} unsupported"
                            )
                        idx = op.get("index")
                        if idx is None:
                            raise MalformedDescriptor(
                                f"read_write buffer {i} load missing index"
                            )
                        if _index_has_indirect_value(idx):
                            raise MalformedDescriptor(
                                f"indirect index on read_write buffer {i} unsupported"
                            )
                        if rw_index[i] is None:
                            rw_index[i] = idx
                        elif json.dumps(rw_index[i], sort_keys=True) != json.dumps(
                            idx, sort_keys=True
                        ):
                            raise MalformedDescriptor(
                                f"mismatched load/store index expressions on read_write buffer {i}"
                            )
                    load_count[i] += 1
                elif name == "store":
                    if access == "read":
                        raise MalformedDescriptor(f"store into input buffer {i}")
                    if reduction and _index_has_indirect_value(op.get("index")):
                        raise MalformedDescriptor(
                            f"indirect store index on buffer {i} in reduction kernel unsupported"
                        )
                    if buffers[i].get("partial_write") is True:
                        idx = op.get("index")
                        if idx is None:
                            raise MalformedDescriptor(
                                f"partial_write buffer {i} store missing index"
                            )
                        if _index_has_indirect_value(idx):
                            raise MalformedDescriptor(
                                f"indirect index on partial_write buffer {i} unsupported"
                            )
                        if pw_index[i] is None:
                            pw_index[i] = idx
                        elif json.dumps(pw_index[i], sort_keys=True) != json.dumps(
                            idx, sort_keys=True
                        ):
                            raise MalformedDescriptor(
                                f"multiple distinct store index expressions on partial_write buffer {i} unsupported"
                            )
                    if access == "read_write":
                        idx = op.get("index")
                        if idx is None:
                            raise MalformedDescriptor(
                                f"read_write buffer {i} store missing index"
                            )
                        if _index_has_indirect_value(idx):
                            raise MalformedDescriptor(
                                f"indirect index on read_write buffer {i} unsupported"
                            )
                        if rw_index[i] is None:
                            rw_index[i] = idx
                        elif json.dumps(rw_index[i], sort_keys=True) != json.dumps(
                            idx, sort_keys=True
                        ):
                            raise MalformedDescriptor(
                                f"mismatched load/store index expressions on read_write buffer {i}"
                            )
                        stored_rw.add(i)
                    write_count[i] += 1
                else:
                    if access == "read":
                        raise MalformedDescriptor(f"atomic_add into input buffer {i}")
                    if access == "read_write":
                        raise MalformedDescriptor(
                            f"atomic_add into read_write buffer {i} unsupported"
                        )
                    write_count[i] += 1
            elif name == "bucketize":
                if "boundaries_buffer" not in op or op["boundaries_buffer"] is None:
                    raise MalformedDescriptor("bucketize missing boundaries_buffer")
                for field in ("boundaries_buffer", "sorter_buffer"):
                    if field not in op or op[field] is None:
                        continue
                    i = op[field]
                    if not (type(i) is int and 0 <= i < len(buffers)):
                        raise MalformedDescriptor(
                            f"bucketize {field} {i!r} outside the {len(buffers)} declared"
                        )
                    if buffers[i]["access"] != "read":
                        raise MalformedDescriptor(
                            f"bucketize {field} {i} must be read-only"
                        )
                    load_count[i] += 1
            if isinstance(op.get("body"), list):
                walk(op["body"])

    walk(ops)
    for i, b in enumerate(buffers):
        access = b["access"]
        if access == "read_write" and load_count[i] == 0:
            raise MalformedDescriptor(f"read_write buffer {i} is never read")
        if access in ("read_write", "write"):
            n = write_count[i]
            if n == 0:
                raise MalformedDescriptor(f"output buffer {i} is never written")
            if n > 1 and reduction:
                raise MalformedDescriptor(f"output buffer {i} is written by {n} stores")

    if reduction:
        outer_rw = {
            op["buffer"]
            for op in ops
            if op.get("op") == "store"
            and op.get("iteration_scope") == "outer"
            and buffers[op["buffer"]]["access"] == "read_write"
        }
        if outer_rw:
            by_id = {op["id"]: op for op in ops if isinstance(op.get("id"), str)}
            ready = {
                op["id"]
                for op in ops
                if op.get("op") in ("reduction", "reduction_component")
                and isinstance(op.get("id"), str)
            }
            per_elem_deps = set()
            for op in ops:
                if op.get("op") == "store" and op.get("iteration_scope") != "outer":
                    for a in op.get("args") or ():
                        if isinstance(a, str):
                            _reduction_dependencies(a, by_id, ready, per_elem_deps)
                    for vid in _index_value_ids(op.get("index")):
                        _reduction_dependencies(vid, by_id, ready, per_elem_deps)

            def check_cross_phase(op_list, in_dep_body):
                for op in op_list:
                    active = in_dep_body or (
                        isinstance(op.get("id"), str) and op["id"] in per_elem_deps
                    )
                    if (
                        active
                        and op.get("op") == "load"
                        and op.get("buffer") in outer_rw
                    ):
                        raise MalformedDescriptor(
                            f"outer read_write buffer {op['buffer']} cannot be read by reduction-scope store"
                        )
                    if isinstance(op.get("body"), list):
                        check_cross_phase(op["body"], active)

            check_cross_phase(ops, False)


def validate(semantic):
    """Raise MalformedDescriptor naming the first schema violation."""
    if not isinstance(semantic, dict):
        raise MalformedDescriptor("descriptor is not an object")
    for name in ("schema", "buffers", "scalars", "ops", "numel", "index_dtype"):
        if name not in semantic:
            raise MalformedDescriptor(f"descriptor lacks required field {name!r}")
    if semantic["schema"] not in SCHEMAS:
        raise MalformedDescriptor(f"unsupported semantic schema {semantic['schema']!r}")
    if semantic["index_dtype"] != "int64":
        raise MalformedDescriptor("index_dtype must be int64")
    scalars = semantic["scalars"]
    if not isinstance(scalars, list) or any(
        not isinstance(s, dict)
        or s.get("dtype") not in SCALAR_DTYPES
        or s.get("id") != i
        or type(s.get("positive")) is not bool
        or (s["dtype"] == "float64" and s["positive"])
        for i, s in enumerate(scalars)
    ):
        raise MalformedDescriptor(
            "scalars must be int64 or non-positive-domain float64 declarations with ids 0..n-1"
        )
    scalars = [(s["dtype"], s["positive"]) for s in scalars]
    buffers = semantic["buffers"]
    if not isinstance(buffers, list):
        raise MalformedDescriptor("buffers must be a list")
    if not 1 <= len(buffers) <= MAX_BUFFERS:
        raise MalformedDescriptor(
            f"{len(buffers)} buffers declared, outside 1..={MAX_BUFFERS}"
        )
    for i, b in enumerate(buffers):
        where = f"buffers[{i}]"
        if not isinstance(b, dict):
            raise MalformedDescriptor(f"{where} is not an object")
        for name in ("access", "dtype", "size", "stride", "offset"):
            if name not in b:
                raise MalformedDescriptor(f"{where} lacks required field {name!r}")
        if b["dtype"] not in DTYPES:
            raise MalformedDescriptor(f"{where}: unsupported dtype {b['dtype']!r}")
        if not isinstance(b["size"], list) or not isinstance(b["stride"], list):
            raise MalformedDescriptor(f"{where}: size and stride must be lists")
        if len(b["size"]) != len(b["stride"]):
            raise MalformedDescriptor(
                f"{where}: size rank {len(b['size'])} != stride rank {len(b['stride'])}"
            )
        if len(b["size"]) > MAX_RANK:
            raise MalformedDescriptor(f"{where}: rank above {MAX_RANK}")
        for name in ("size", "stride"):
            for j, rule in enumerate(b[name]):
                _rule(rule, scalars, f"{where}.{name}[{j}]")
        _rule(b["offset"], scalars, f"{where}.offset")
    _rule(semantic["numel"], scalars, "numel")
    if semantic["schema"] == 3:
        for name in ("outer", "reduction_extent"):
            if name not in semantic:
                raise MalformedDescriptor(
                    f"reduction descriptor lacks required field {name!r}"
                )
            _rule(semantic[name], scalars, name)
    ops = semantic["ops"]
    if (
        not isinstance(ops, list)
        or not ops
        or any(not isinstance(o, dict) or "op" not in o for o in ops)
    ):
        raise MalformedDescriptor("ops must be a non-empty list of operations")

    def check_op_buffers(op_list, where):
        for i, op in enumerate(op_list):
            if op["op"] in ("load", "store", "atomic_add") and not (
                type(op.get("buffer")) is int and 0 <= op["buffer"] < len(buffers)
            ):
                raise MalformedDescriptor(
                    f"{where}[{i}]: {op['op']} references buffer {op.get('buffer')!r} outside the {len(buffers)} declared"
                )
            if op["op"] == "bucketize":
                if "boundaries_buffer" not in op or op["boundaries_buffer"] is None:
                    raise MalformedDescriptor(
                        f"{where}[{i}]: bucketize missing boundaries_buffer"
                    )
                for field in ("boundaries_buffer", "sorter_buffer"):
                    if field in op and op[field] is not None:
                        b_idx = op[field]
                        if not (type(b_idx) is int and 0 <= b_idx < len(buffers)):
                            raise MalformedDescriptor(
                                f"{where}[{i}]: bucketize {field} {b_idx!r} outside the {len(buffers)} declared"
                            )
                _check_bucketize_static_bounds(op, buffers, f"{where}[{i}]")
            if isinstance(op.get("body"), list):
                check_op_buffers(op["body"], f"{where}[{i}].body")

    check_op_buffers(ops, "ops")

    def scalar_values(ops, where):
        for i, op in enumerate(ops):
            if op.get("op") == "scalar_value" and not (
                type(op.get("slot")) is int
                and 0 <= op["slot"] < len(scalars)
                and scalars[op["slot"]][0] == "float64"
            ):
                raise MalformedDescriptor(
                    f"{where}[{i}]: scalar_value slot {op.get('slot')!r} is not a declared float64 scalar"
                )
            if isinstance(op.get("body"), list):
                scalar_values(op["body"], f"{where}[{i}].body")

    scalar_values(ops, "ops")
    check_buffers(buffers, ops, reduction=semantic["schema"] == 3)
    all_ops = list(_iter_ops(ops))
    if not any(op["op"] in ("store", "atomic_add") for op in all_ops):
        raise MalformedDescriptor(
            "descriptor writes no buffer (no store or atomic_add)"
        )
    stores = [op for op in ops if op["op"] == "store"]
    if semantic["schema"] == 3 and (
        not stores
        or any(op.get("iteration_scope") not in ("outer", "reduction") for op in stores)
    ):
        raise MalformedDescriptor("reduction output logical domain mismatch")
    effects = semantic.get("effects", {})
    if not isinstance(effects, dict):
        raise MalformedDescriptor("effects must be an object")
    # Effects decide replay and the counter guard; they must follow the ops.
    if any(op["op"] == "atomic_add" for op in all_ops) and not effects.get("mutation"):
        raise MalformedDescriptor("atomic_add descriptor must declare mutation")
    if any(
        op["op"] in ("rand", "randn", "randint64") for op in all_ops
    ) and not effects.get("rng"):
        raise MalformedDescriptor("rand descriptor must declare rng")


def packet(semantic, plan):
    """Schema-5 compiler packet and its content-derived entry point."""
    value = {"schema": 5, "semantic": semantic, "physical_plan": plan}
    entry = "cubecl5_" + digest(canonical(value).encode())[:16]
    value["entrypoint"] = entry
    return value, entry
