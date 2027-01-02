"""Pure reduction semantic and structural predicates shared by native and bridge legality."""

from cubecl_torch.compiler.final_plan import STRATEGY as FINAL9
from cubecl_torch.compiler.indexing import evaluate
from cubecl_torch.compiler.plan import CUBEK_REDUCE
from cubecl_torch.runtime import dtypes
from cubecl_torch.runtime.validation import reduction_coefficient

LONG_REDUCTION_THRESHOLD = 4096
# Float32 sums from this row length take only the compensated native plan; the
# signature's ``extent >= WIDE_MIN_EXTENT`` fact covers it (same value).
LEGACY_FLOAT32_SUM_MIN = 2048

ARG_INDEX_REDUCTION_TYPES = frozenset({"argmax", "argmin"})
ARG_VALUE_REDUCTION_TYPES = frozenset({"argmax_value", "argmin_value"})
ARG_WITH_VALUE_REDUCTION_TYPES = frozenset({"argmax_with_value", "argmin_with_value"})
ARG_REDUCTION_TYPES = (
    ARG_INDEX_REDUCTION_TYPES
    | ARG_VALUE_REDUCTION_TYPES
    | ARG_WITH_VALUE_REDUCTION_TYPES
)
# Reduction types the compiler has a combiner for, and the plans whose
# arithmetic is specific to float sum. Mirrors Combiner in native/src/reduction/combiner.rs.
REDUCTION_TYPES = frozenset(
    {
        "sum",
        "prod",
        "max",
        "min",
        "fmax",
        "any",
        "xor_sum",
        "welford_reduce",
        "welford_combine",
        "online_softmax_reduce",
        *ARG_REDUCTION_TYPES,
    }
)
# Reduction ops structurally supported by `COMPOSED_REDUCE` (Inductor frontend
# `admission.py` + shared schema-3 descriptor validator + CubeK compose).
COMPOSED_REDUCTION_TYPES = REDUCTION_TYPES
COMPOSED_QUALIFIED_REDUCTION_TYPES = COMPOSED_REDUCTION_TYPES
WELFORD_REDUCTION_TYPES = frozenset({"welford_reduce", "welford_combine"})
ONLINE_SOFTMAX_REDUCTION_TYPES = frozenset({"online_softmax_reduce"})
COMPOSED_ACCUMULATOR_DTYPES = frozenset(
    {"float32", "float64", "int8", "int16", "int32", "int64", "uint8", "bool"}
)
EXACT_ACCUMULATOR_DTYPES = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "bool"}
)
FLOAT_DTYPES = frozenset({"float32", "float64", "float16", "bfloat16"})
EXACT_REDUCTION_TYPES = frozenset(
    {"max", "min", "fmax", "any", "xor_sum", *ARG_REDUCTION_TYPES}
)
SUM_ONLY_STRATEGIES = frozenset(
    {
        "shared_tree_compensated",
        "coalesced_columns_compensated",
        "plane_shared_reference512",
        FINAL9,
        CUBEK_REDUCE,
    }
)
FUSED_REDUCTION_TYPES = frozenset(
    {"sum", "prod", "max", "min", "fmax", "any", "xor_sum", "argmax", "argmin"}
)
# CubeK vectorizes by shape and strides alone (runtime/bridge.py ALIGNMENT).
CUBEK_ALIGNMENT = 16
BRIDGE_FLOATS = tuple(
    dtypes.BY_NAME[name].name for name in ("float32", "float64", "float16", "bfloat16")
)
REDUCTION_VECTOR_DTYPES = (
    *BRIDGE_FLOATS,
    *(
        dtypes.BY_NAME[name].name
        for name in ("int8", "int16", "int32", "int64", "uint8")
    ),
)
POINTWISE_VECTOR_DTYPES = (
    *BRIDGE_FLOATS,
    *(
        dtypes.BY_NAME[name].name
        for name in (
            "float8_e4m3fn",
            "float8_e5m2",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
        )
    ),
)
ATOMIC_HOLD_OUT_REASON = (
    "atomic floating-point reductions held out until determinism, "
    "initialization and epilogue contracts are established"
)
CUBEK_UNQUALIFIED_REASON = (
    "tile-stack cubek-reduce candidate outside Stage 3 qualified scope"
)
COMPOSED_UNQUALIFIED_REASON = (
    "cubek composed-reduce candidate pending Section 4 dual-GPU qualification"
)


def _iter_ops(ops):
    for op in ops:
        yield op
        body = op.get("body")
        if body:
            yield from _iter_ops(body)


def _direct_stored_reductions(semantic):
    """Return the reduction op written directly by each store in ``semantic``
    (allowing only ``cast`` and ``reduction_component`` pass-throughs between
    the reduction and the store), or ``None`` if there are no stores or any
    store writes a computed consumer expression."""
    if semantic.get("schema") != 3:
        return None
    all_ops = list(_iter_ops(semantic.get("ops", ())))
    defined = {op["id"]: op for op in all_ops if "id" in op}
    stores = [op for op in all_ops if op.get("op") == "store"]
    if not stores:
        return None
    direct = []
    for store in stores:
        args = store.get("args") or ()
        if not args or not isinstance(args[0], str):
            return None
        node = defined.get(args[0])
        while node is not None and node.get("op") in ("cast", "reduction_component"):
            nargs = node.get("args") or ()
            node = (
                defined.get(nargs[0]) if nargs and isinstance(nargs[0], str) else None
            )
        if node is None or node.get("op") != "reduction":
            return None
        direct.append(node)
    return direct


def combiner_is_exact(op):
    """True when one reduction combiner produces the exact same value
    regardless of reduction evaluation order (modulo NaN payload on floats)."""
    kind = op.get("reduction_type")
    if kind in EXACT_REDUCTION_TYPES:
        return True
    if kind in ("sum", "prod"):
        return op.get("accumulator_dtype") in EXACT_ACCUMULATOR_DTYPES
    return False


def exact_reduction(semantic):
    """A reduction kernel whose every reduction combiner is exact under any order."""
    reds = [op for op in semantic["ops"] if op["op"] == "reduction"]
    return (
        semantic["schema"] == 3
        and bool(reds)
        and all(combiner_is_exact(op) for op in reds)
    )


def direct_exact_reduction_output(semantic):
    """An output-projected reduction descriptor whose stored output is a direct
    result of exact reduction combiners (no approximate consumer ops after the
    reduction and no upstream non-exact reductions)."""
    return exact_reduction(semantic) and bool(_direct_stored_reductions(semantic))


def direct_arg_value_output(semantic):
    """An output-projected reduction descriptor whose stored output is directly
    an indexed winning value (``argmax_value``/``argmin_value`` or component 0
    of ``argmax_with_value``/``argmin_with_value``) sourced from FP32/FP64.

    FP32/FP64 indexed winning values preserve exact NaN bit encodings across
    physical realizations; FP16/BF16 widen through FP32 and retain the known
    ``ddu`` half-NaN payload limitation.
    """
    if not direct_exact_reduction_output(semantic):
        return False
    direct = _direct_stored_reductions(semantic)
    return bool(direct) and all(
        r.get("reduction_type")
        in (ARG_VALUE_REDUCTION_TYPES | ARG_WITH_VALUE_REDUCTION_TYPES)
        and r.get("source_dtype") in ("float32", "float64")
        for r in direct
    )


def prod_reduction(semantic):
    """A reduction kernel with a floating-point product reduction."""
    return semantic["schema"] == 3 and any(
        op["op"] == "reduction"
        and op["reduction_type"] == "prod"
        and op.get("accumulator_dtype") in FLOAT_DTYPES
        for op in semantic["ops"]
    )


def direct_fp_prod_output(semantic):
    """An output-projected reduction descriptor whose stored output is a direct
    floating-point ``prod`` reduction result (no consumer arithmetic such as
    ``prod(x) - 1`` and no mixed non-prod reductions in its dependency slice)."""
    direct = _direct_stored_reductions(semantic)
    if not direct:
        return False
    reds = [op for op in semantic["ops"] if op["op"] == "reduction"]
    return bool(reds) and all(
        op["reduction_type"] == "prod" and op.get("accumulator_dtype") in FLOAT_DTYPES
        for op in reds
    )


def welford_reduction(semantic):
    """A reduction kernel with a Welford reduction."""
    return semantic["schema"] == 3 and any(
        op["op"] == "reduction" and op["reduction_type"].startswith("welford")
        for op in semantic["ops"]
    )


def welford_only(semantic):
    """Every reduction of the kernel is a Welford reduction: Welford-catalog
    plans would give any other reduction (a fused sum) unqualified arithmetic."""
    kinds = [op["reduction_type"] for op in semantic["ops"] if op["op"] == "reduction"]
    return bool(kinds) and all(k.startswith("welford") for k in kinds)


def stored_components(semantic):
    """The Welford component each store writes (None for any other value)."""
    all_ops = list(_iter_ops(semantic.get("ops", ())))
    ops = {op.get("id"): op for op in all_ops if "id" in op}
    found = []
    for store in (op for op in all_ops if op.get("op") == "store"):
        value = ops.get(store["args"][0])
        while value is not None and value["op"] == "cast":
            value = ops.get(value["args"][0])
        if value is not None and value["op"] == "reduction_component":
            source = ops.get(value["args"][0]) if value.get("args") else None
            found.append(
                value["index"]
                if source is not None
                and source.get("reduction_type") in WELFORD_REDUCTION_TYPES
                else None
            )
        else:
            found.append(None)
    return found


def welford_weight_output(semantic):
    """A Welford kernel storing its weight: an element count, exact in any order."""
    comps = stored_components(semantic)
    return bool(comps) and all(c == 2 for c in comps)


def _is_persistent_online_softmax_sum(op, ops):
    """True when ``op`` is the normalization ``sum(exp(x - fmax(x)))`` emitted
    by ``prepare_softmax_twopass_fallback`` for a persistent 1-operand
    ``online_softmax_reduce``.

    Narrowly requires the exact ``fmax -> sub -> exp -> sum`` chain over the
    same input SSA value and matching float32/float64 accumulator dtype so
    unrelated sums (such as ordinary sums, ``sum(exp(x))``, or ``max``-based
    sums) are never reclassified.
    """
    if (
        op.get("op") != "reduction"
        or op.get("reduction_type") != "sum"
        or op.get("accumulator_dtype") not in ("float32", "float64")
    ):
        return False
    args = op.get("args") or ()
    if len(args) != 1 or not isinstance(args[0], str):
        return False
    exp_op = ops.get(args[0])
    if exp_op is None or exp_op.get("op") != "exp":
        return False
    exp_args = exp_op.get("args") or ()
    if len(exp_args) != 1 or not isinstance(exp_args[0], str):
        return False
    sub_op = ops.get(exp_args[0])
    if sub_op is None or sub_op.get("op") != "sub":
        return False
    sub_args = sub_op.get("args") or ()
    if (
        len(sub_args) != 2
        or not isinstance(sub_args[0], str)
        or not isinstance(sub_args[1], str)
    ):
        return False
    vmax_op = ops.get(sub_args[1])
    if (
        vmax_op is None
        or vmax_op.get("op") != "reduction"
        or vmax_op.get("reduction_type") != "fmax"
        or vmax_op.get("accumulator_dtype") != op.get("accumulator_dtype")
    ):
        return False
    vmax_args = vmax_op.get("args") or ()
    return len(vmax_args) == 1 and vmax_args[0] == sub_args[0]


def online_softmax_reduction(semantic):
    """A reduction kernel (or output projection) whose approximate reductions
    are exclusively ``online_softmax_reduce`` or its persistent two-pass
    ``fmax + sum(exp(x - fmax))`` realization (plus optional exact reductions)."""
    if semantic.get("schema") != 3:
        return False
    all_ops = list(_iter_ops(semantic.get("ops", ())))
    ops = {op.get("id"): op for op in all_ops if "id" in op}
    reds = [op for op in all_ops if op.get("op") == "reduction"]
    if not reds:
        return False
    has_online_softmax = any(
        op.get("reduction_type") in ONLINE_SOFTMAX_REDUCTION_TYPES
        or _is_persistent_online_softmax_sum(op, ops)
        for op in reds
    )
    if not has_online_softmax:
        return False
    return all(
        op.get("reduction_type") in ONLINE_SOFTMAX_REDUCTION_TYPES
        or _is_persistent_online_softmax_sum(op, ops)
        or combiner_is_exact(op)
        for op in reds
    )


def _direct_online_softmax_components(semantic):
    """Return the component index (`0` = max, `1` = sum) written directly by each
    store of an ``online_softmax_reduce`` op or persistent two-pass
    ``sum(exp(x - fmax(x)))`` normalization sum (allowing only ``cast``
    pass-throughs), or ``None`` if there are no stores, any store writes a
    computed consumer, or any upstream reduction is unrelated non-exact."""
    if semantic.get("schema") != 3:
        return None
    all_ops = list(_iter_ops(semantic.get("ops", ())))
    ops = {op.get("id"): op for op in all_ops if "id" in op}
    reds = [op for op in all_ops if op.get("op") == "reduction"]
    if not reds or not all(
        op.get("reduction_type") in ONLINE_SOFTMAX_REDUCTION_TYPES
        or _is_persistent_online_softmax_sum(op, ops)
        or combiner_is_exact(op)
        for op in reds
    ):
        return None
    stores = [op for op in all_ops if op.get("op") == "store"]
    if not stores:
        return None
    found = []
    for store in stores:
        args = store.get("args") or ()
        if not args or not isinstance(args[0], str):
            return None
        node = ops.get(args[0])
        while node is not None and node.get("op") == "cast":
            nargs = node.get("args") or ()
            node = ops.get(nargs[0]) if nargs and isinstance(nargs[0], str) else None
        if node is None:
            return None
        if node.get("op") == "reduction_component":
            nargs = node.get("args") or ()
            src = ops.get(nargs[0]) if nargs and isinstance(nargs[0], str) else None
            if (
                src is None
                or src.get("reduction_type") not in ONLINE_SOFTMAX_REDUCTION_TYPES
            ):
                return None
            found.append(node.get("index"))
        elif (
            node.get("op") == "reduction"
            and node.get("reduction_type") in ONLINE_SOFTMAX_REDUCTION_TYPES
        ):
            found.append(0)
        elif _is_persistent_online_softmax_sum(node, ops):
            found.append(1)
        else:
            return None
    return found


def direct_online_softmax_max_output(semantic):
    """Direct ``online_softmax_reduce`` component 0 (``max``): exact in any order."""
    comps = _direct_online_softmax_components(semantic)
    return bool(comps) and all(c == 0 for c in comps)


def direct_online_softmax_sum_output(semantic):
    """Direct ``online_softmax_reduce`` component 1 or persistent two-pass
    ``sum(exp(x - fmax(x)))`` (non-negative normalization ``sum``)."""
    comps = _direct_online_softmax_components(semantic)
    return bool(comps) and all(c == 1 for c in comps)


def affine(tree, scalars):
    """Exact affine coefficients (constant, outer, reduction); no sampled proof."""
    op = tree["op"]
    if op in ("constant", "scalar"):
        return (evaluate(tree, scalars), 0, 0)
    if op == "linear":
        return (0, 1, 0)
    if op == "reduction":
        return (0, 0, 1)
    args = [affine(x, scalars) for x in tree.get("args", ())]
    if op == "add":
        return tuple(sum(x[i] for x in args) for i in range(3))
    if op == "mul":
        result = (1, 0, 0)
        for a in args:
            if a[1:] != (0, 0) and result[1:] != (0, 0):
                raise ValueError("non-affine product")
            if a[1:] == (0, 0):
                result = tuple(x * a[0] for x in result)
            else:
                result = tuple(x * result[0] for x in a)
        return result
    raise ValueError("not a direct affine physical access")


def memory_ops(node, kind):
    """Every ``kind`` op (load, store) in ``node``, including masked bodies."""
    if isinstance(node, dict):
        if node.get("op") == kind:
            yield node
        for value in node.values():
            yield from memory_ops(value, kind)
    elif isinstance(node, list):
        for value in node:
            yield from memory_ops(value, kind)


def _uses_reduction(node):
    if isinstance(node, dict):
        if node.get("op") == "reduction":
            return True
        return any(_uses_reduction(v) for v in node.values())
    if isinstance(node, list):
        return any(_uses_reduction(v) for v in node)
    return False


def _reduction_stride(tree, scalars):
    """Exact index delta when ``reduction`` advances by +1, or ``None`` if
    non-affine/non-uniform along ``reduction``."""
    if not isinstance(tree, dict):
        return None
    op = tree.get("op")
    if op in ("constant", "scalar", "linear"):
        return 0
    if op == "reduction":
        return 1
    args = tree.get("args", ())
    if op == "add":
        total = 0
        for a in args:
            s = _reduction_stride(a, scalars)
            if s is None:
                return None
            total += s
        return total
    if op == "sub" and len(args) == 2:
        s0 = _reduction_stride(args[0], scalars)
        s1 = _reduction_stride(args[1], scalars)
        return None if (s0 is None or s1 is None) else s0 - s1
    if op == "mul":
        steps = [_reduction_stride(a, scalars) for a in args]
        if any(s is None for s in steps):
            return None
        nonzero = [i for i, s in enumerate(steps) if s != 0]
        if not nonzero:
            return 0
        if len(nonzero) > 1:
            return None
        idx = nonzero[0]
        factor = steps[idx]
        for i, a in enumerate(args):
            if i == idx:
                continue
            try:
                factor *= evaluate(a, scalars)
            except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):
                return None
        return factor
    if args and all(_reduction_stride(a, scalars) == 0 for a in args):
        return 0
    return None


def warp_linear_step(tree, scalars, warp=32):
    """Exact index delta when ``linear`` advances by +1 within a 32-lane warp
    (``linear = warp * q + lane``, ``lane in 0..warp``), or ``None`` if not
    provably uniform across the warp.

    Handles direct column addresses (``linear + C * reduction``) as well as
    Inductor split-K column reductions (``(linear % C) + ... + (linear // C)``)
    whenever the modulus/divisor ``C`` is a positive multiple of ``warp``.
    """
    if not isinstance(tree, dict):
        return None
    op = tree.get("op")
    if op in ("constant", "scalar", "reduction"):
        return 0
    if op == "linear":
        return 1
    args = tree.get("args", ())
    if op == "add":
        total = 0
        for a in args:
            s = warp_linear_step(a, scalars, warp)
            if s is None:
                return None
            total += s
        return total
    if op == "sub" and len(args) == 2:
        s0 = warp_linear_step(args[0], scalars, warp)
        s1 = warp_linear_step(args[1], scalars, warp)
        return None if (s0 is None or s1 is None) else s0 - s1
    if op == "mul":
        steps = [warp_linear_step(a, scalars, warp) for a in args]
        if any(s is None for s in steps):
            return None
        nonzero = [i for i, s in enumerate(steps) if s != 0]
        if not nonzero:
            return 0
        if len(nonzero) > 1:
            return None
        idx = nonzero[0]
        factor = steps[idx]
        for i, a in enumerate(args):
            if i == idx:
                continue
            try:
                factor *= evaluate(a, scalars)
            except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):
                return None
        return factor
    if op in ("floor_div", "mod") and len(args) == 2:
        a, b = args
        if a.get("op") == "linear":
            try:
                d = evaluate(b, scalars)
            except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):
                return None
            if type(d) is int and d > 0 and d % warp == 0:
                return 0 if op == "floor_div" else 1
            return None
        sa = warp_linear_step(a, scalars, warp)
        sb = warp_linear_step(b, scalars, warp)
        if sa == 0 and sb == 0:
            return 0
        return None
    if args and all(warp_linear_step(a, scalars, warp) == 0 for a in args):
        return 0
    return None


def column_coalesced_access(semantic, scalars):
    """True when a schema-3 reduction has ``outer > 1`` and its
    reduction-varying loads (including masked bodies) and reduction-scope
    stores advance by 0 or 1 across a 32-lane warp along ``linear`` (with at
    least one unit-stride column load whose reduction axis is not unit-stride)."""
    try:
        if evaluate(semantic["outer"], scalars) <= 1:
            return False
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError):
        return False
    loads = [
        op
        for op in memory_ops(semantic["ops"], "load")
        if op.get("index") is not None and _uses_reduction(op["index"])
    ]
    if not loads:
        return False
    has_unit_column_load = False
    for op in loads:
        idx = op["index"]
        r_stride = _reduction_stride(idx, scalars)
        if r_stride == 0:
            continue
        step = warp_linear_step(idx, scalars)
        if step not in (0, 1):
            return False
        if step == 1:
            if r_stride == 1 or reduction_coefficient(idx) == 1:
                return False
            has_unit_column_load = True
    if not has_unit_column_load:
        return False
    for op in memory_ops(semantic["ops"], "store"):
        if op.get("iteration_scope") == "reduction":
            idx = op.get("index")
            if idx is None:
                return False
            step = warp_linear_step(idx, scalars)
            if step not in (0, 1):
                return False
    return True


def sixteen_bit_rows(semantic):
    """The kernel reads and writes only 16-bit floats: the long-row sums
    measured in Triton's band without compensation (wide-reduction-workgroups
    5.3). A float32 load or output (``x.float().sum()``) keeps the float32 rule."""
    sixteen = ("float16", "bfloat16")
    loads = list(memory_ops(semantic["ops"], "load"))
    return bool(loads) and all(
        op["dtype"] in sixteen for op in (*loads, *memory_ops(semantic["ops"], "store"))
    )


def vector_element_stores(semantic):
    """A vector plan's per-element pass stores vectors: every per-element
    store is a vector-eligible dtype along the row (native `vector_stores`)."""
    stores = [
        op
        for op in semantic["ops"]
        if op["op"] == "store" and op.get("iteration_scope") != "outer"
    ]
    return all(
        op["dtype"] in REDUCTION_VECTOR_DTYPES
        and reduction_coefficient(op["index"]) == 1
        for op in stores
    )
