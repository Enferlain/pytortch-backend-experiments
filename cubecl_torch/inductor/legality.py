"""Bounded runtime proofs. Failure excludes a physical candidate, not semantics."""

import json

from cubecl_torch.compiler.final_plan import STRATEGY as FINAL9
from cubecl_torch.compiler.final_plan import semantic_reason
from cubecl_torch.compiler.indexing import evaluate
from cubecl_torch.compiler.plan import (
    COMPOSED_REDUCE,
    CUBEK_REDUCE,
    CUBEK_RULE,
    FUSED_REDUCE,
    PhysicalCandidate,
    catalog,
    welford_catalog,
)
from cubecl_torch.runtime import dtypes
from cubecl_torch.runtime.validation import reduction_coefficient

# Experimental continuity policy, not an accepted final default. Qualification
# and timing are separate from structural legality and from input tensor values.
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
        "any",
        "xor_sum",
        "welford_reduce",
        "welford_combine",
        *ARG_REDUCTION_TYPES,
    }
)
# Reduction ops structurally supported by `COMPOSED_REDUCE` (Inductor frontend
# `admission.py` + shared schema-3 descriptor validator + CubeK compose).
COMPOSED_REDUCTION_TYPES = REDUCTION_TYPES
COMPOSED_QUALIFIED_REDUCTION_TYPES = COMPOSED_REDUCTION_TYPES
WELFORD_REDUCTION_TYPES = frozenset({"welford_reduce", "welford_combine"})
COMPOSED_ACCUMULATOR_DTYPES = frozenset(
    {"float32", "float64", "int8", "int16", "int32", "int64", "uint8", "bool"}
)
EXACT_ACCUMULATOR_DTYPES = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "bool"}
)
FLOAT_DTYPES = frozenset({"float32", "float64", "float16", "bfloat16"})
EXACT_REDUCTION_TYPES = frozenset(
    {"max", "min", "any", "xor_sum", *ARG_REDUCTION_TYPES}
)
SUM_ONLY_STRATEGIES = frozenset(
    {
        "shared_tree_compensated",
        "plane_shared_reference512",
        FINAL9,
        CUBEK_REDUCE,
    }
)
FUSED_REDUCTION_TYPES = frozenset(
    {"sum", "prod", "max", "min", "any", "xor_sum", "argmax", "argmin"}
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


def combiner_reason(plan, semantic):
    if semantic["schema"] != 3:
        return None
    for op in semantic["ops"]:
        if op["op"] != "reduction":
            continue
        kind = op["reduction_type"]
        acc = op.get("accumulator_dtype")
        if plan.strategy == COMPOSED_REDUCE:
            if kind not in COMPOSED_REDUCTION_TYPES:
                return (
                    f"strategy {plan.strategy} does not support reduction type {kind}"
                )
            continue
        if plan.strategy == FUSED_REDUCE:
            if kind not in FUSED_REDUCTION_TYPES:
                return (
                    f"strategy {plan.strategy} does not support reduction type {kind}"
                )
            continue
        if kind not in REDUCTION_TYPES:
            return f"reduction type {kind} unsupported"
        if plan.strategy in SUM_ONLY_STRATEGIES and (
            kind != "sum" or (acc is not None and acc not in ("float32", "float64"))
        ):
            return f"strategy {plan.strategy} does not support reduction type {kind}"
    return None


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


def structural_reason(plan, semantic, scalars, tensors, target):
    if why := combiner_reason(plan, semantic):
        return why
    if plan.strategy == "bounded_column_pointwise":
        from cubecl_torch.compiler.column_plan import runtime_reason

        why = runtime_reason(semantic, scalars)
        if why:
            return why
    if plan.strategy == FINAL9:
        why = semantic_reason(semantic)
        if why:
            return why
    reduction = semantic["schema"] == 3
    if reduction == ("pointwise" in plan.strategy):
        return "wrong semantic family"
    if plan.units > target["device_max_threads"] or (
        plan.plane_width and plan.plane_width != target["plane_width"]
    ):
        return "unsupported queried target topology"
    effects = semantic.get("effects", {})
    if (
        effects.get("rng")
        or effects.get("mutation")
        or any(op["op"] == "indirect" for op in semantic["ops"])
    ):
        if plan.strategy != "scalar_pointwise_baseline":
            return "effectful/checked-indirect automatic tuning stays frozen"
    if plan.strategy == CUBEK_REDUCE:
        return cubek_reason(semantic, scalars, tensors)
    if plan.strategy == FUSED_REDUCE:
        return "fused reduce structural check requires operand layouts"
    if plan.strategy == COMPOSED_REDUCE:
        return "composed reduce structural check requires operand layouts"
    if reduction and plan.strategy == "coalesced_columns":
        try:
            loads = [
                affine(op["index"], scalars)
                for op in semantic["ops"]
                if op["op"] == "load"
            ]
            if not loads or any(x[1] not in (0, 1) for x in loads):
                return "column candidate requires neighboring outer addresses"
        except ValueError:
            return "column access not proven affine"
    if plan.vector_width == 1:
        return None
    width = plan.vector_width
    if any(
        op["op"] in ("masked", "indirect", "atomic_add", "rand", "load_seed")
        for op in semantic["ops"]
    ):
        return "vector lazy/effect region unsupported"
    for op in semantic["ops"]:
        # Per-row stores stay scalar. The per-element pass stores vectors when
        # every one of its stores can (reduction emit `vector_stores`: a float
        # store along the row, split into 16-byte transactions), aligned as
        # the loads; otherwise it runs scalar and its stores need nothing.
        if op["op"] not in ("load", "store") or (
            reduction
            and op["op"] == "store"
            and (
                op.get("iteration_scope") == "outer"
                or not vector_element_stores(semantic)
            )
        ):
            continue
        tensor = tensors[op["buffer"]]
        # 16-byte transactions at most; int64 (two lanes, as Triton's 16-byte
        # loads) in pointwise plans only, as native plan.rs.
        allowed = REDUCTION_VECTOR_DTYPES if reduction else POINTWISE_VECTOR_DTYPES
        elem_size = (
            dtypes.BY_NAME[op["dtype"]].itemsize
            if op["dtype"] in dtypes.BY_NAME
            else tensor.element_size()
        )
        if op["dtype"] not in allowed or (
            elem_size * width > 16 and not (reduction and op["op"] == "store")
        ):
            return "unsupported storage transaction width"
        try:
            if reduction:
                if reduction_coefficient(op["index"]) not in (0, 1):
                    return (
                        "reduction vector requires a literal zero/one axis coefficient"
                    )
                offset, outer_stride, r_stride = affine(op["index"], scalars)
                if r_stride == 0:  # uniform scalar input, no vector memory transaction
                    if op["op"] == "store":
                        return "reduction vector store requires the row axis"
                    continue
                if (
                    r_stride != 1
                    or offset % width
                    or (
                        evaluate(semantic["outer"], scalars) > 1
                        and outer_stride % width
                    )
                ):
                    return "reduction vector row base/stride not aligned"
            elif op["op"] == "load" and op["index"]["op"] == "constant":
                continue
            elif op["index"] != {"op": "linear"}:
                return "pointwise vector direct-linear address not proven"
            if tensor.data_ptr() % min(16, width * elem_size):
                return "runtime pointer is misaligned"
        except ValueError:
            return "vector access not proven affine"
    return None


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


def cubek_reason(semantic, scalars, tensors):
    """What CubeK's reduce runs through the bridge (design decision 8): one
    loaded input of float32 or 16-bit storage, cast only to float32, one sum
    accumulated in float32 with nothing else in the body, and one output per
    row, stored as is or cast once; contiguous non-empty rows and an output
    vector from the tensors' addresses, both aligned to CubeK's widest vector.
    CubeK checks its own problem at launch and raises what it refuses."""
    ops = semantic["ops"]
    reductions = [op for op in ops if op["op"] == "reduction"]
    if len(reductions) != 1:
        return "cubek_reduce reduces exactly one sum"
    if any(op["op"] == "masked" for op in ops):
        return "cubek_reduce takes no mask region"
    loads = [op for op in ops if op["op"] == "load"]
    stores = [op for op in ops if op["op"] == "store"]
    if len(loads) != 1 or len(stores) != 1:
        return "cubek_reduce sums one loaded input into one output"
    by_id = {op.get("id"): op for op in ops}

    def through_casts(value, allowed):
        """``value`` past the casts above it, each to a dtype in ``allowed``."""
        casts = []
        while value is not None and value["op"] == "cast" and value["dtype"] in allowed:
            casts.append(value)
            value = by_id.get(value["args"][0])
        return value, casts

    (load,), (store,), (reduction,) = loads, stores, reductions
    if reduction.get("reduction_type") != "sum":
        return "cubek_reduce reduces sums only"
    acc = reduction.get("accumulator_dtype")
    if acc not in ("float32", "float64") or reduction["dtype"] != acc:
        return "cubek_reduce accumulates in float32 or float64"
    if load["buffer"] == store["buffer"]:
        return "cubek_reduce writes an output apart from its input"
    summed, before = through_casts(by_id.get(reduction["args"][0]), (acc,))
    stored, after = through_casts(by_id.get(store["args"][0]), (store["dtype"],))
    if (
        summed is not load
        or stored is not reduction
        or len(after) > 1
        or len(ops) != 3 + len(before) + len(after)
    ):
        return "cubek_reduce sums a loaded input with nothing else in the body"
    if load["dtype"] not in BRIDGE_FLOATS or store["dtype"] not in BRIDGE_FLOATS:
        return "cubek_reduce takes float32, float64 or 16-bit storage"
    if store.get("iteration_scope") != "outer" or store["index"] != {"op": "linear"}:
        return "cubek_reduce stores one value per row, in row order"
    if not bridged_rows(semantic, scalars):
        return "cubek_reduce requires contiguous non-empty rows"
    if any(tensors[op["buffer"]].data_ptr() % CUBEK_ALIGNMENT for op in (load, store)):
        return "cubek_reduce requires 16-byte aligned rows and output"
    return None


def fused_reduce_reason(semantic, layouts):
    """What the fused ecosystem reduce covers (fused-reduction-bridge task 2.2):
    one float ``sum`` reduction whose operand is loads and per-element ops,
    followed only by per-output ops and stores, with no mask region and no
    indirect index, and an operand layout its full-size loads agree on
    (``operand_layout``). ``None`` when covered, else what is not covered."""
    return fused_operand(semantic, layouts)[1]


def fused_operand(semantic, layouts):
    """``(layout, None)``: the operand layout the fused ecosystem reduce runs
    a covered kernel over, or ``(None, reason)`` (``fused_reduce_reason``)."""
    from cubecl_torch.inductor.operand_layout import operand_layout

    def refused(reason):
        return None, reason

    ops = semantic["ops"]
    if semantic.get("schema") != 3:
        return refused("fused reduce: not a reduction kernel")
    effects = semantic.get("effects", {})
    if effects.get("rng") or effects.get("mutation"):
        return refused("fused reduce: random numbers or mutation are not covered")
    if semantic.get("scalars"):
        return refused("fused reduce: runtime scalars are not covered yet")
    if any(op["op"] in ("masked", "indirect") for op in ops):
        return refused(
            "fused reduce: a mask region or an indirect index is not covered"
        )
    reductions = [op for op in ops if op["op"] in ("reduction", "reduction_component")]
    if len(reductions) != 1 or reductions[0]["op"] != "reduction":
        return refused("fused reduce: exactly one reduction is covered")
    (reduction,) = reductions
    rtype = reduction.get("reduction_type")
    if rtype not in FUSED_REDUCTION_TYPES:
        return refused(f"fused reduce: a {rtype} reduction is not covered")
    acc = reduction.get("accumulator_dtype")
    expected_red_dtype = "int64" if rtype in ARG_INDEX_REDUCTION_TYPES else acc
    if (
        acc not in COMPOSED_ACCUMULATOR_DTYPES
        or reduction["dtype"] != expected_red_dtype
    ):
        return refused(f"fused reduce: unsupported accumulator dtype {acc} for {rtype}")
    if rtype == "any" and acc != "bool":
        return refused(f"fused reduce: any requires bool accumulator, got {acc}")
    if rtype == "xor_sum" and acc in FLOAT_DTYPES:
        return refused(
            f"fused reduce: xor_sum requires integer/bool accumulator, got {acc}"
        )
    if any(op["op"] in ("rand", "load_seed") for op in ops):
        # The emitter replays them from the recorded indices, but no test has
        # yet shown a random stream identical under CubeK's mapping.
        return refused("fused reduce: random numbers are not covered yet")
    stores = [op for op in ops if op["op"] == "store"]
    if not stores:
        return refused("fused reduce: no output")
    if any(op.get("iteration_scope") != "outer" for op in stores):
        return refused(
            "fused reduce: a reduction-scope store (a per-element pass over the row) is not covered"
        )
    by_id = {op["id"]: op for op in ops if "id" in op}
    operand, pending = set(), list(reduction["args"])
    while pending:
        name = pending.pop()
        if name in by_id and name not in operand:
            operand.add(name)
            pending += by_id[name]["args"]
    # An op after the reduction may read the operand's ops only where they are
    # the same along the reduction (a shared constant or per-output load):
    # those are replayed after the reduction too.
    after = [op for op in ops if op is not reduction and op.get("id") not in operand]
    shared, pending = set(), [a for op in after for a in op["args"] if a in operand]
    while pending:
        name = pending.pop()
        if name not in shared:
            shared.add(name)
            pending += by_id[name]["args"]
    if any('"op": "reduction"' in json.dumps(by_id[i].get("index")) for i in shared):
        return refused(
            "fused reduce: an op after the reduction reads a value that varies along it"
        )
    loads = [by_id[i] for i in operand if by_id[i]["op"] == "load"]
    if not loads:
        return refused("fused reduce: the reduction reads no load")
    agreed, reason = operand_layout([(layouts or {}).get(op["id"]) for op in loads])
    if reason is not None:
        return refused("fused reduce: " + reason)
    # Contiguous non-float-sum reductions (int/bool/prod/max/min/any/xor_sum)
    # stay on COMPOSED_REDUCE (vectorized replay::emit_vector_line); FUSED_REDUCE
    # takes strided column reductions where COMPOSED_REDUCE cannot run, plus
    # existing float32/float64 sum reductions unchanged.
    is_float_sum = rtype == "sum" and acc in ("float32", "float64")
    is_strided = agreed["reduction"]["strides"] != [1] and agreed["reduction"][
        "dims"
    ] != [1]
    if not is_float_sum and not is_strided:
        return refused(
            "fused reduce: contiguous non-float-sum routed to composed reduce"
        )
    return agreed, None


def composed_reduce_reason(semantic, layouts, scalars=()):
    """What the composed ecosystem reduce structurally covers (Milestones 2A/2B):
    one or more float32-accumulated scalar (``sum``, ``max``, ``min``) or
    coupled Welford (``welford_reduce``, ``welford_combine`` with
    ``reduction_component`` projections) reductions (1 to 4 per schema-3 kernel
    under ``admission.py`` and ``native/src/reduction/analysis.rs``) across one
    or more independent or dependent barrier layers, with any combination of
    ``"reduction"``-scope and ``"outer"``-scope stores (including outer-only
    outputs), no masked/indirect/atomic/RNG effects, and an agreed contiguous
    full-domain layout across all full-domain loads and reduction-scope stores
    (``composed_operand_layout``) matching the descriptor's logical extents.
    ``None`` when covered, else a named rejection reason."""
    return composed_operand(semantic, layouts, scalars)[1]


def composed_operand(semantic, layouts, scalars=()):
    """``(layout, None)``: the concrete agreed contiguous full-domain layout
    the composed ecosystem reduce runs a covered kernel over (resolved against
    ``scalars`` for dynamic descriptors), or ``(None, reason)``
    (``composed_reduce_reason``)."""
    from cubecl_torch.inductor.operand_layout import composed_operand_layout

    def refused(reason):
        return None, reason

    if semantic.get("schema") != 3:
        return refused("composed reduce: not a reduction kernel")
    effects = semantic.get("effects") or {}
    if effects.get("rng") or effects.get("mutation"):
        return refused("composed reduce: random numbers or mutation are not covered")
    ops = semantic.get("ops") or ()
    for op in ops:
        name = op.get("op")
        if name in ("masked", "indirect", "atomic_add", "rand", "randn", "load_seed"):
            return refused(f"composed reduce: {name} is not covered")
    reductions = [op for op in ops if op.get("op") == "reduction"]
    components = [op for op in ops if op.get("op") == "reduction_component"]
    if not reductions:
        return refused("composed reduce: kernel contains no reduction")
    reduction_by_id = {op.get("id"): op for op in reductions if "id" in op}
    expected_acc = None
    for reduction in reductions:
        rtype = reduction.get("reduction_type")
        if rtype not in COMPOSED_REDUCTION_TYPES:
            return refused(f"composed reduce: a {rtype} reduction is not covered")
        acc = reduction.get("accumulator_dtype")
        if acc not in COMPOSED_ACCUMULATOR_DTYPES:
            return refused(
                f"composed reduce: unsupported accumulator dtype {acc} for {rtype}"
            )
        red_dtype = reduction.get("dtype")
        expected_red_dtype = "int64" if rtype in ARG_INDEX_REDUCTION_TYPES else acc
        if red_dtype != expected_red_dtype:
            return refused(
                f"composed reduce: reduction dtype {expected_red_dtype} "
                f"required, found {red_dtype} for {rtype}"
            )
        if rtype == "any" and acc != "bool":
            return refused(f"composed reduce: any requires bool accumulator, got {acc}")
        if rtype == "xor_sum" and acc in FLOAT_DTYPES:
            return refused(
                f"composed reduce: xor_sum requires integer/bool accumulator, got {acc}"
            )
        if rtype in WELFORD_REDUCTION_TYPES and acc not in ("float32", "float64"):
            return refused(
                f"composed reduce: {rtype} requires float32/float64 accumulator, got {acc}"
            )
        if expected_acc is None:
            expected_acc = acc
        elif acc != expected_acc:
            return refused(
                f"composed reduce: uniform accumulator dtype required, found mixed "
                f"{expected_acc} and {acc}"
            )
        expected_args = 3 if rtype == "welford_combine" else 1
        actual_args = len(reduction.get("args") or ())
        if actual_args != expected_args:
            return refused(
                f"composed reduce: {rtype} takes {expected_args} operand(s), got {actual_args}"
            )
    for comp in components:
        args = comp.get("args") or ()
        target = reduction_by_id.get(args[0]) if len(args) == 1 else None
        target_rtype = target.get("reduction_type") if target is not None else None
        if target_rtype in WELFORD_REDUCTION_TYPES:
            idx = comp.get("index")
            if type(idx) is not int or idx not in (0, 1, 2):
                return refused(
                    f"composed reduce: reduction_component index {idx!r} out of range (expected 0..3)"
                )
            if comp.get("dtype") != target.get("accumulator_dtype"):
                return refused(
                    f"composed reduce: unsupported reduction_component dtype {comp.get('dtype')}"
                )
        elif target_rtype in ARG_WITH_VALUE_REDUCTION_TYPES:
            idx = comp.get("index")
            if type(idx) is not int or idx not in (0, 1):
                return refused(
                    f"composed reduce: reduction_component index {idx!r} out of range (expected 0..2)"
                )
            expected_comp_dtype = (
                target.get("accumulator_dtype") if idx == 0 else "int64"
            )
            if comp.get("dtype") != expected_comp_dtype:
                return refused(
                    f"composed reduce: unsupported reduction_component dtype {comp.get('dtype')}"
                )
        else:
            return refused(
                "composed reduce: reduction_component requires a Welford or arg*_with_value reduction"
            )

    def _index_uses_reduction(node):
        if not isinstance(node, dict):
            return False
        if node.get("op") == "reduction":
            return True
        return any(_index_uses_reduction(a) for a in node.get("args", ()))

    stores = [op for op in ops if op.get("op") == "store"]
    if not stores:
        return refused("composed reduce: no output")
    for store in stores:
        scope = store.get("iteration_scope")
        if scope not in ("outer", "reduction"):
            return refused(f"composed reduce: unknown store iteration_scope {scope!r}")
        if scope == "outer" and _index_uses_reduction(store.get("index")):
            return refused(
                "composed reduce: outer-scope store index references reduction axis"
            )
    reduction_stores = [s for s in stores if s.get("iteration_scope") == "reduction"]

    scalar_decls = semantic.get("scalars") or ()
    if len(scalars) != len(scalar_decls):
        return refused(
            f"composed reduce: got {len(scalars)} runtime scalars for {len(scalar_decls)} declared"
        )
    try:
        expected_outer = evaluate(semantic["outer"], scalars)
        expected_reduction = evaluate(semantic["reduction_extent"], scalars)
    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError) as exc:
        return refused(f"composed reduce: cannot evaluate logical extents: {exc}")
    if expected_outer <= 0 or expected_reduction <= 0:
        return refused("composed reduce: non-positive logical extent")

    layout_map = layouts or {}
    # Only reduction-varying loads compete for the primary full-domain layout;
    # purely outer-domain loads (e.g. rstd[x]) replay in PerOuter even when
    # reduction_extent == 1.
    loads = [
        op
        for op in ops
        if op.get("op") == "load" and _index_uses_reduction(op.get("index"))
    ]
    load_layouts = [layout_map.get(op["id"]) for op in loads]
    store_layouts = [layout_map.get(f"store:{s['buffer']}") for s in reduction_stores]
    agreed, reason = composed_operand_layout(
        load_layouts,
        store_layouts,
        expected_outer=expected_outer,
        expected_reduction=expected_reduction,
        scalars=scalars,
    )
    if reason is not None:
        return refused("composed reduce: " + reason)
    red_stride = agreed["reduction"]["strides"][0]
    red_dim = agreed["reduction"]["dims"][0]
    if red_stride != 1 and red_dim > 1:
        return refused(
            f"composed reduce: non-contiguous reduction layout (stride {red_stride})"
        )
    return agreed, None


def bridged_rows(semantic, scalars):
    """Every load reads contiguous rows from its tensor's address (offset 0,
    one row per extent) and the rows are non-empty: the runtime part of
    ``cubek_reason``."""
    extent = evaluate(semantic["reduction_extent"], scalars)
    try:
        return extent > 0 and all(
            affine(op["index"], scalars) == (0, extent, 1)
            for op in semantic["ops"]
            if op["op"] == "load"
        )
    except ValueError:
        return False


def cubek_qualification_reason(plan, semantic, scalars):
    """Numerical and performance qualification gate for CubeK's tile-stack
    reduce candidates (``CUBEK_REDUCE``, ``FUSED_REDUCE``, and
    ``COMPOSED_REDUCE``).

    - Stage 3 + pre-merge validation qualified ``CUBEK_REDUCE`` and
      ``FUSED_REDUCE`` across float32, float16, and bfloat16 and all four live
      routine families (``UnitDirect``, ``PlaneShuffle``, ``CubeStaged``,
      ``HypercubeLastArrival``): 40/40 full plain ``welford_reference`` corpus,
      44/44 live 4-family sweep, 6/6 fused RMSNorm ``weight_gradient`` (RTX
      3080 & 3090), and 9/9 varied non-RMSNorm fused test patterns.
    - Stage 4 (``composed-reduction-bridge``,
      ``cubecl_torch/testing/results/composed-reductions/composed-reduction-bridge.md``) qualified
      ``COMPOSED_REDUCE`` (single ``float32``-accumulated ``sum`` reduction with
      per-element consumers and optional outer-scope stores) under CubeK's
      zero-tuning ``ComposeCandidate::select_by_rule`` across float32, float16,
      and bfloat16 on both RTX 3080 and RTX 3090 (57-case accuracy band +
      10/10 nonfinite + dynamic ``AutotunedKernel`` realization/fallback
      transitions + 0 local-memory spills across all 41 3080 and 19 3090
      profiled kernels).
    - Milestone 2A (``multi-reduction-compose``,
      ``cubecl_torch/testing/results/composed-reductions/multi-reduction-compose.md``) qualified
      ``COMPOSED_REDUCE`` across generalized ``K >= 1`` barriers, ``M_k >= 1``
      parallel ``float32``-accumulated scalar reductions (``sum``, ``max``,
      ``min``; 1 to 4 per schema-3 kernel under ``admission.py`` and
      ``native/src/reduction/analysis.rs``), and both reduction-scope and
      outer-only outputs under CubeK's zero-tuning
      ``ComposeCandidate::select_by_rule`` on both RTX 3080 and RTX 3090
      (170-case M2A+M1 band, 28/28 Inductor+Triton nonfinite / ``-0.0`` /
      ``log(<=0)`` / ``div_rn`` checks, M1+M2A dynamic ``AutotunedKernel``
      transitions, and dual-GPU fixed-clock ``ncu`` / CUPTI / cold-first-call
      timing).
    - Milestone 2B (``welford-compose-carrier``,
      ``cubecl_torch/testing/results/composed-reductions/welford-compose-carrier.md``) qualified
      ``COMPOSED_REDUCE`` across coupled ``float32``-accumulated Welford
      reductions (``welford_reduce``, ``welford_combine``, mixed
      ``welford_reduce + sum`` barriers, and ``reduction_component``
      projections) under CubeK's zero-tuning ``ComposeCandidate::select_by_rule``
      on both RTX 3080 and RTX 3090 (30-case M2B band + 10-batch large-sample
      confirmation, 5/5 Inductor+Triton nonfinite checks, 4/4 standalone
      Stage-1 ``welford_combine`` checks, dynamic Welford transitions, and
      dual-GPU fixed-clock ``ncu`` / CUPTI / cold-first-call timing with 0
      local-memory spills).
    - Atomic reductions remain held out in ``_evaluate_cubek_entries``.
    """
    if plan.strategy not in (CUBEK_REDUCE, FUSED_REDUCE, COMPOSED_REDUCE):
        return CUBEK_UNQUALIFIED_REASON
    unqualified = (
        COMPOSED_UNQUALIFIED_REASON
        if plan.strategy == COMPOSED_REDUCE
        else CUBEK_UNQUALIFIED_REASON
    )
    if semantic.get("schema") != 3:
        return unqualified
    reductions = [
        op for op in semantic["ops"] if op["op"] in ("reduction", "reduction_component")
    ]
    if plan.strategy == COMPOSED_REDUCE:
        red_ops = [op for op in reductions if op["op"] == "reduction"]
        comp_ops = [op for op in reductions if op["op"] == "reduction_component"]
        accs = {r.get("accumulator_dtype") for r in red_ops}
        if len(accs) != 1:
            return COMPOSED_UNQUALIFIED_REASON
        (acc,) = accs
        if acc not in COMPOSED_ACCUMULATOR_DTYPES:
            return COMPOSED_UNQUALIFIED_REASON
        red_by_id = {r.get("id"): r for r in red_ops if "id" in r}
        for r in red_ops:
            rtype = r.get("reduction_type")
            expected_dtype = "int64" if rtype in ARG_INDEX_REDUCTION_TYPES else acc
            if (
                rtype not in COMPOSED_QUALIFIED_REDUCTION_TYPES
                or r.get("dtype") != expected_dtype
                or r.get("accumulator_dtype") != acc
            ):
                return COMPOSED_UNQUALIFIED_REASON
        for c in comp_ops:
            c_args = c.get("args") or ()
            target = red_by_id.get(c_args[0]) if len(c_args) == 1 else None
            if target is None:
                return COMPOSED_UNQUALIFIED_REASON
            target_rtype = target.get("reduction_type")
            expected_c_dtype = (
                "int64"
                if target_rtype in ARG_WITH_VALUE_REDUCTION_TYPES
                and c.get("index") == 1
                else acc
            )
            if c.get("dtype") != expected_c_dtype:
                return COMPOSED_UNQUALIFIED_REASON
        return None
    if len(reductions) != 1 or reductions[0]["op"] != "reduction":
        return unqualified
    acc = reductions[0].get("accumulator_dtype")
    rtype = reductions[0].get("reduction_type")
    if plan.strategy == FUSED_REDUCE:
        expected_red_dtype = "int64" if rtype in ARG_INDEX_REDUCTION_TYPES else acc
        if (
            rtype not in FUSED_REDUCTION_TYPES
            or acc not in COMPOSED_ACCUMULATOR_DTYPES
            or reductions[0].get("dtype") != expected_red_dtype
            or (rtype == "any" and acc != "bool")
            or (rtype == "xor_sum" and acc in FLOAT_DTYPES)
        ):
            return unqualified
        return None
    if (
        rtype != "sum"
        or acc not in ("float32", "float64")
        or reductions[0].get("dtype") != acc
    ):
        return unqualified
    return None


def _cubek_device(tensors, target):
    for tensor in tensors or ():
        if hasattr(tensor, "is_cuda") and tensor.is_cuda:
            return tensor.get_device()
    if isinstance(target, dict) and target.get("device_index") is not None:
        return target["device_index"]
    return None


def _evaluate_cubek_entries(
    strategy, entries, semantic, scalars, *, selected=None, dynamic=False
):
    """Applies generic physical-applicability, atomic-policy, deduplication,
    qualification, and CubeK zero-tuning rule selection layers to CubeK's
    ``ReduceCandidate`` query entries.

    Adding a new upstream CubeK physical routine requires no changes here:
    each candidate is identified by its opaque ``entry["name"]`` and selected
    via CubeK's own ``select.rs`` rule (``selected``). For dynamic-shape
    ``CUBEK_REDUCE`` kernels, ``CUBEK_RULE`` is admitted so each launch
    resolves ``select.rs`` for its actual runtime geometry instead of caching
    a shape-specific candidate in ``AutotunedKernel._legality``.
    """
    qualified = []
    rejected = []
    seen_groups = {}
    selected_group = None
    for entry in entries:
        plan = PhysicalCandidate(strategy, candidate=entry["name"])
        if not entry.get("applicable", False):
            reason = entry.get("decline_reason") or "declined by cubek-reduce"
        elif entry.get("is_atomic", False):
            reason = ATOMIC_HOLD_OUT_REASON
        else:
            group = entry.get("prepared_group")
            if group is not None and group in seen_groups:
                if entry["name"] == selected:
                    selected_group = group
                reason = f"duplicate prepared kernel of {seen_groups[group]}"
            else:
                if group is not None:
                    seen_groups[group] = entry["name"]
                if entry["name"] == selected:
                    selected_group = group
                reason = cubek_qualification_reason(plan, semantic, scalars)
        if reason is not None:
            rejected.append({"plan": plan.to_dict(), "reason": reason})
        else:
            qualified.append((entry, plan))

    if not qualified:
        return [], rejected

    if selected is None:
        # Callers that supply entries without a ``cubek_selected`` rule pick
        # (e.g. unit tests over raw candidate tables) retain all qualified
        # distinct non-atomic entries.
        return [plan for _, plan in qualified], rejected

    chosen = None
    for entry, plan in qualified:
        if entry["name"] == selected or (
            selected_group is not None and entry.get("prepared_group") == selected_group
        ):
            chosen = plan
            break
    if chosen is None:
        for _, plan in qualified:
            rejected.append(
                {
                    "plan": plan.to_dict(),
                    "reason": f"cubek-reduce selected {selected!r} which was not qualified",
                }
            )
        return [], rejected

    admitted = (
        PhysicalCandidate(strategy, candidate=CUBEK_RULE)
        if dynamic and strategy in (CUBEK_REDUCE, COMPOSED_REDUCE)
        else chosen
    )
    for _, plan in qualified:
        if plan != chosen:
            rejected.append(
                {
                    "plan": plan.to_dict(),
                    "reason": f"not selected by cubek-reduce rule (selected {chosen.candidate})",
                }
            )
    return [admitted], rejected


def _is_static_reduction(semantic):
    return all(semantic[k]["op"] == "constant" for k in ("outer", "reduction_extent"))


def cubek_candidates(
    semantic, scalars, tensors, target, *, reduction_context=None, layouts=None
):
    """Queries CubeK generically for ``CUBEK_REDUCE`` and ``FUSED_REDUCE``
    candidates, preserving separation between semantic admission, CubeK
    physical applicability, atomic policy, qualification, and CubeK's own
    zero-tuning selection rule."""
    if semantic.get("schema") != 3:
        return [], []
    from cubecl_torch.runtime import bridge

    accepted, rejected = [], []
    device = _cubek_device(tensors, target)
    dynamic = not _is_static_reduction(semantic)

    # 1. Plain stored-input / stored-output CubeK reduce.
    if reduction_context is not None:
        rejected.append(
            {
                "plan": PhysicalCandidate(
                    CUBEK_REDUCE, candidate="<semantic>"
                ).to_dict(),
                "reason": "reference512 split pairs are not bridged kernels",
            }
        )
    else:
        plain_why = cubek_reason(semantic, scalars, tensors)
        if plain_why is not None:
            rejected.append(
                {
                    "plan": PhysicalCandidate(
                        CUBEK_REDUCE, candidate="<semantic>"
                    ).to_dict(),
                    "reason": plain_why,
                }
            )
        elif device is not None:
            rows = evaluate(semantic["outer"], scalars)
            cols = evaluate(semantic["reduction_extent"], scalars)
            if rows > 0:
                load_dtype = next(memory_ops(semantic["ops"], "load"))["dtype"]
                store_dtype = next(memory_ops(semantic["ops"], "store"))["dtype"]
                acc_dtype = next(
                    op["accumulator_dtype"]
                    for op in semantic["ops"]
                    if op["op"] == "reduction"
                )
                info = bridge.reduce_candidates(
                    device,
                    (rows, cols),
                    (cols, 1),
                    (rows, 1),
                    (1, 1),
                    1,
                    load_dtype,
                    acc_dtype,
                    store_dtype,
                    has_epilogue=False,
                )
                acc, rej = _evaluate_cubek_entries(
                    CUBEK_REDUCE,
                    info["candidates"],
                    semantic,
                    scalars,
                    selected=info.get("cubek_selected"),
                    dynamic=dynamic,
                )
                accepted.extend(acc)
                rejected.extend(rej)

    # 2. Fused prologue+epilogue CubeK reduce (TileOperand + DestinationLaunch).
    if accepted:
        rejected.append(
            {
                "plan": PhysicalCandidate(
                    FUSED_REDUCE, candidate="<semantic>"
                ).to_dict(),
                "reason": "covered by plain cubek_reduce",
            }
        )
    elif reduction_context is not None:
        rejected.append(
            {
                "plan": PhysicalCandidate(
                    FUSED_REDUCE, candidate="<semantic>"
                ).to_dict(),
                "reason": "reference512 split pairs are not bridged kernels",
            }
        )
    else:
        agreed, fused_why = fused_operand(semantic, layouts)
        if fused_why is not None:
            rejected.append(
                {
                    "plan": PhysicalCandidate(
                        FUSED_REDUCE, candidate="<semantic>"
                    ).to_dict(),
                    "reason": fused_why,
                }
            )
        elif device is not None:
            info = bridge.fused_reduce_candidates(device, semantic, agreed)
            acc, rej = _evaluate_cubek_entries(
                FUSED_REDUCE,
                info["candidates"],
                semantic,
                scalars,
                selected=info.get("cubek_selected"),
                dynamic=False,
            )
            accepted.extend(acc)
            rejected.extend(rej)

    # 3. Composed multi-stage CubeK reduce (ComposeCandidate: HeldRow / Streaming).
    if accepted:
        rejected.append(
            {
                "plan": PhysicalCandidate(
                    COMPOSED_REDUCE, candidate="<semantic>"
                ).to_dict(),
                "reason": "covered by plain or fused cubek_reduce",
            }
        )
    elif reduction_context is not None:
        rejected.append(
            {
                "plan": PhysicalCandidate(
                    COMPOSED_REDUCE, candidate="<semantic>"
                ).to_dict(),
                "reason": "reference512 split pairs are not bridged kernels",
            }
        )
    else:
        agreed, composed_why = composed_operand(semantic, layouts, scalars)
        if composed_why is not None:
            rejected.append(
                {
                    "plan": PhysicalCandidate(
                        COMPOSED_REDUCE, candidate="<semantic>"
                    ).to_dict(),
                    "reason": composed_why,
                }
            )
        elif device is not None:
            try:
                info = bridge.composed_reduce_candidates(
                    device, semantic, agreed, scalars=scalars
                )
            except bridge.BridgeError as exc:
                rejected.append(
                    {
                        "plan": PhysicalCandidate(
                            COMPOSED_REDUCE, candidate="<semantic>"
                        ).to_dict(),
                        "reason": str(exc),
                    }
                )
            else:
                composed_dynamic = dynamic or bool(semantic.get("scalars"))
                acc, rej = _evaluate_cubek_entries(
                    COMPOSED_REDUCE,
                    info["candidates"],
                    semantic,
                    scalars,
                    selected=info.get("cubek_selected"),
                    dynamic=composed_dynamic,
                )
                accepted.extend(acc)
                rejected.extend(rej)

    return accepted, rejected


def numerical_reason(plan, semantic, scalars):
    if semantic["schema"] != 3:
        return None
    if plan.strategy in (CUBEK_REDUCE, FUSED_REDUCE, COMPOSED_REDUCE):
        return cubek_qualification_reason(plan, semantic, scalars)
    # The policy below qualifies sum arithmetic. Max/min are exact under any
    # order (NaN-propagating, ordered zeros), so every eligible plan is legal.
    # A kernel that also reduces a sum keeps the sum qualifications.
    welford = welford_only(semantic)
    if not welford and (plan.vector_width == 8 or plan in welford_catalog()):
        # Triton's lane counts for Welford rows; sum, max and min keep their
        # qualified plan sets.
        return "Welford-catalog plans are Welford-only"
    if exact_reduction(semantic):
        return None
    # The diagnostic rules below record sum qualifications. Welford kernels
    # are judged by their own band test (welford-reductions 5).
    if plan.strategy == "plane_shared_reference512":
        return (
            "reference512 topology experiment is diagnostic only; no default admission"
        )
    if not welford and plan.strategy == "plane_shared_load_batch":
        return (
            "load-batch mechanism experiment is diagnostic only; not default-qualified"
        )
    # Triton gives a sum fused with a Welford reduction the Welford kernel's
    # lanes; the four-accumulator plane plan puts it in Triton's band there
    # (bead 4z8.32).
    if (
        not welford_reduction(semantic)
        and plan.strategy == "plane_shared"
        and plan.private_accumulators == 4
    ):
        return "combined candidate failed per-element matched qualification; diagnostic only"
    cooperation = (
        plan.workgroup[1] if plan.strategy == "coalesced_columns" else plan.workgroup[0]
    )
    extent = evaluate(semantic["reduction_extent"], scalars)
    if not welford and plan.strategy == "shared_tree_multi_accumulator":
        return "diagnostic independent chains did not satisfy held-out accuracy"
    # Compensation exists only for sum. A kernel that also reduces max/min
    # (softmax) cannot use it and keeps the ordinary plans, which sit in
    # Triton's error band on long rows (4z8.17).
    compensable = all(
        op["reduction_type"] == "sum"
        for op in semantic["ops"]
        if op["op"] == "reduction"
    )
    loads = [op["dtype"] for op in memory_ops(semantic["ops"], "load")]
    float32_rows = bool(loads) and all(dtype == "float32" for dtype in loads)
    if extent > LONG_REDUCTION_THRESHOLD and compensable and sixteen_bit_rows(semantic):
        # Measured: on 16-bit rows (row sums, the sum consumer, the two-step
        # variance at 2048x8192) every plan is in Triton's band, and
        # compensation only costs time (wide-reduction-workgroups 5.3).
        if plan.strategy == "shared_tree_compensated":
            return "16-bit long-row sums are in Triton's band without compensation"
    elif compensable and (
        extent > LONG_REDUCTION_THRESHOLD
        or (extent >= LEGACY_FLOAT32_SUM_MIN and float32_rows)
    ):
        if plan.strategy != "shared_tree_compensated":
            # A temporary restriction on the frozen native catalog, not a
            # policy (docs/architecture.md: native families are retired, not
            # invested in). Measured: the uncompensated native plans, 64 to
            # 512 units, were outside Triton's band on float32 sums over
            # 2048x8192 and 256x32768 rows (wide-reduction-workgroups 3.2) and,
            # in the plan qualification (testing/qualification.py, both GPUs),
            # on float32 loads over 300x4096, 2048x4096, 4096x2048 and 7x2049
            # rows, row sums and sum consumers. Deleted with those families.
            # Bridged plans are qualified by their own rules above.
            return "long-row sums: uncompensated native plans are outside Triton's band"
    elif plan.strategy == "shared_tree_compensated":
        return "short reduction retains existing physical candidates"
    if cooperation < 256 and (extent + cooperation - 1) // cooperation > 256:
        return "bounded private FP32 chain exceeds executed qualification"
    return None


# Triton's largest reduction block: rows up to this many elements reduce in
# one pass, every lane holding at most one element.
TRITON_LANES = 2048

# Triton runs 16 warps (num_warps = R0_BLOCK // 128) from rows of this many
# elements; 512-unit plans are offered from here (wide-reduction-workgroups).
WIDE_MIN_EXTENT = 2048
# signature() keys selection on this fact alone for both boundaries.
assert LEGACY_FLOAT32_SUM_MIN == WIDE_MIN_EXTENT


def wide(plan):
    """A 512-unit plan of the general catalog (not the reference512 probe)."""
    return plan.units == 512 and plan.strategy != "plane_shared_reference512"


def wide_plan_reason(plan, semantic, scalars):
    if wide(plan) and evaluate(semantic["reduction_extent"], scalars) < WIDE_MIN_EXTENT:
        return (
            "512-unit plans only for rows of at least 2048 elements (Triton's 16 warps)"
        )
    return None


def lanes(plan):
    """Elements a plan reduces per row in one sweep, before any combine."""
    return plan.workgroup[0] * plan.vector_width * plan.private_accumulators


def welford_plan_reason(plan, semantic, scalars, admitted):
    """Welford rows use Triton-shaped plans: many lanes, balanced merges.

    A selection policy over ``admitted``, the plans the structural and
    numerical rules accept for these tensors, so it never empties the set by
    assuming a plan the storage cannot run (unaligned 16-bit rows lose the
    eight-wide plans). Measured against Triton's band (welford-reductions 5,
    7): plane plans with the widest admitted vector (contiguous lanes combined
    as a pair tree) or with four private accumulators are in band; single-lane
    trees and per-row warps are not. A row Triton reduces in one pass (at most
    ``TRITON_LANES`` elements) is a pure combine tree there: a plan whose lanes
    cover the row at the widest vector (or scalar lanes) is one too, and
    otherwise a Triton-shaped plan must have as many lanes as the largest
    admitted Triton-shaped plane plan. Vector chains count as Triton-shaped only
    there, the rows they were measured on. A kernel storing only weights
    (element counts, exact in any order) and column plans keep every plan.

    A kernel that also reduces a sum follows the same policy with scalar lanes
    only: Triton gives the fused sum the Welford kernel's lanes, but a vector
    plan adds a sum's lanes into one chain (bead 4z8.32).
    """
    if not welford_reduction(semantic) or plan.strategy == "coalesced_columns":
        return None
    if set(stored_components(semantic)) == {2}:
        return None
    widest = max(
        (
            q.vector_width
            for q in admitted
            if q.strategy in ("plane_shared", "independent_planes")
            and welford_only(semantic)
        ),
        default=1,
    )
    extent = evaluate(semantic["reduction_extent"], scalars)

    # One accumulator per vector lane is Triton's order on float32 rows longer
    # than one pass (each of its 2048 lanes runs over the row); there the
    # folding plans of the same shape were outside the band, and elsewhere the
    # lane plans were (wide-reduction-workgroups 2.4).
    # The row's storage dtype: a 16-bit row is upcast before the reduction.
    long_float32 = extent > TRITON_LANES and all(
        op["dtype"] == "float32" for op in semantic["ops"] if op["op"] == "load"
    )
    if plan.private_merge == "lanes" and not long_float32:
        return "Welford lane accumulators only on float32 rows longer than one pass"
    if (
        long_float32
        and plan.private_merge != "lanes"
        and plan.vector_width > 1
        and any(
            q.private_merge == "lanes"
            and q.vector_width == plan.vector_width
            and q.workgroup == plan.workgroup
            for q in admitted
        )
    ):
        return "long float32 Welford rows keep one accumulator per vector lane"

    # Four scalar accumulators that do not cover a one-pass row (float32
    # LayerNorm at 1280 against 1024 lanes) lose to Triton where a vector plane
    # plan (tuning's Welford fallback) exists; they stay for long rows and for
    # rows without one.
    vector_plane = any(
        q.strategy == "plane_shared" and q.vector_width == widest > 1 for q in admitted
    )

    def shaped(q):
        return (
            q.strategy in ("plane_shared", "plane_shared_load_batch")
            and q.private_accumulators == 4
            and q.vector_width == 1
            and (not vector_plane or extent > TRITON_LANES)
        ) or (
            (
                q.strategy == "plane_shared"
                or (q.strategy == "independent_planes" and extent <= TRITON_LANES)
            )
            and q.vector_width == widest > 1
        )

    most = max(
        (
            lanes(q)
            for q in admitted
            if shaped(q) and q.strategy != "independent_planes"
        ),
        default=0,
    )
    if extent <= TRITON_LANES:
        # Covering lanes at a narrower vector than the widest split the row
        # into blocks unlike Triton's warps (measured outside on bfloat16).
        covered = extent <= lanes(plan) and plan.vector_width in (1, widest)
        if covered or (shaped(plan) and lanes(plan) >= min(extent, most)):
            return None
        return "Welford rows Triton reduces in one pass need lanes covering the row"
    # Longer rows: the shaped plans with the most lanes. On 2048x8192 16-bit
    # rows only 512 x v8 was in Triton's band (wide-reduction-workgroups 2.2).
    if shaped(plan) and lanes(plan) >= most:
        return None
    return "Welford rows need the widest vector lanes or four private accumulators"


def reason(plan, semantic, scalars, tensors, target):
    return structural_reason(
        plan, semantic, scalars, tensors, target
    ) or numerical_reason(plan, semantic, scalars)


def candidates(
    semantic, scalars, tensors, target, *, reduction_context=None, layouts=None
):
    from cubecl_torch.inductor.reference512_oracle import fenv
    from cubecl_torch.inductor.reference512_plan import STRATEGY, admits

    accepted, rejected = [], []
    plans = catalog()
    if welford_reduction(semantic):
        plans = (*plans, *welford_catalog())
    for p in plans:
        if (
            p.strategy == STRATEGY
            and admits(reduction_context, scalars)
            and fenv() is not None
        ):
            why = structural_reason(p, semantic, scalars, tensors, target)
        elif (
            reduction_context is not None
            and reduction_context["role"] == "final"
            and p.strategy not in ("shared_tree_reduction_baseline", FINAL9)
        ):
            why = "qualified reference512 pair retains the frozen final arithmetic"
        else:
            why = reason(p, semantic, scalars, tensors, target)
        if why:
            rejected.append({"plan": p.to_dict(), "reason": why})
        else:
            accepted.append(p)
    if semantic["schema"] == 3:
        cubek_acc, cubek_rej = cubek_candidates(
            semantic,
            scalars,
            tensors,
            target,
            reduction_context=reduction_context,
            layouts=layouts,
        )
        rejected.extend(cubek_rej)
        if cubek_acc:
            # Offline-qualified CubeK rule supersedes legacy native reduction
            # plans so first-use selection takes the zero-tuning path
            # (len(accepted) == 1) without runtime autotuning or verification.
            rejected.extend(
                {
                    "plan": p.to_dict(),
                    "reason": "superseded by qualified cubek-reduce rule",
                }
                for p in accepted
            )
            return cubek_acc, rejected
    if semantic["schema"] == 3:
        # Selection policy, before the Welford lanes so short rows keep theirs.
        for p in [p for p in accepted if wide_plan_reason(p, semantic, scalars)]:
            accepted.remove(p)
            rejected.append(
                {"plan": p.to_dict(), "reason": wide_plan_reason(p, semantic, scalars)}
            )
    if welford_reduction(semantic):
        # Selection policy over the legal set; reason() stays the launch
        # contract (memory and numerical qualification only).
        policy = {
            p: welford_plan_reason(p, semantic, scalars, accepted) for p in accepted
        }
        if any(why is None for why in policy.values()):
            rejected.extend(
                {"plan": p.to_dict(), "reason": why} for p, why in policy.items() if why
            )
            accepted = [p for p in accepted if policy[p] is None]
    if not accepted:
        raise ValueError(
            "unsupported physical schedule: no legal candidate (numerical policy / queried target topology)"
        )
    return accepted, rejected


def signature(semantic, scalars, tensors, *, column_template=None, layouts=None):
    """Finite classes for every runtime fact used by reason(), never raw sizes.

    Affine coefficients are evaluated once, then classified by the actual
    vector/coalescing predicates. This caches proofs without specializing kernels
    to every shape. Non-affine descriptors have a fixed rejection class.
    """
    # Each current pointer is queried once; no pointer-keyed proof cache.
    pointers = tuple(t.data_ptr() for t in tensors)
    alignment = tuple(16 if not p else min(16, p & -p) for p in pointers)
    if semantic["schema"] != 3:
        from cubecl_torch.compiler.column_plan import extent_reason, semantic_reason

        if column_template is None:
            column_template = semantic_reason(semantic) is None
        if column_template:
            return (alignment, extent_reason(scalars) is None)
        return (alignment,)
    access = []
    for op in semantic["ops"]:
        if op["op"] != "load":
            continue
        try:
            offset, outer, r = affine(op["index"], scalars)
            access.append(
                (
                    offset % 8,
                    outer % 8,
                    outer in (0, 1),
                    0 if r == 0 else 1 if r == 1 else 2,
                )
            )
        except ValueError:
            access.append(None)
    extent = evaluate(semantic["reduction_extent"], scalars)
    bounded = tuple(
        (extent + width - 1) // width <= 256 for width in (4, 8, 32, 64, 128)
    )
    outer = evaluate(semantic["outer"], scalars)
    facts = (
        alignment,
        tuple(access),
        bounded,
        outer <= 1,
        extent > LONG_REDUCTION_THRESHOLD,
        extent >= WIDE_MIN_EXTENT,
        # Bridged plans: contiguous non-empty rows from the tensors' addresses.
        bridged_rows(semantic, scalars),
    )
    if layouts:
        # Dynamic composed-reduce legality depends on positive logical extent,
        # runtime layout agreement across loads and reduction-scope stores, and
        # contiguous reduction stride (CubeK compose physical preparation
        # declines non-contiguous reduction axes with stride != 1 and extent > 1).
        agreed, composed_why = composed_operand(semantic, layouts, scalars)
        contiguous_red = agreed is not None and (
            agreed["reduction"]["strides"] == [1] or agreed["reduction"]["dims"] == [1]
        )
        facts += (
            extent > 0,
            composed_why is None,
            contiguous_red,
        )
    if welford_reduction(semantic):
        # The Welford plan policy compares the extent with plan lane counts.
        facts += (tuple(extent <= n for n in (32, 64, 128, 256, 512, 1024, 2048)),)
    return facts
