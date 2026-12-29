"""CubeK plain, fused, and composed reduction bridge legality and candidate enumeration."""

import json
import math
import sys

from cubecl_torch.compiler.indexing import evaluate
from cubecl_torch.compiler.plan import (
    COMPOSED_REDUCE,
    CUBEK_REDUCE,
    CUBEK_RULE,
    FUSED_REDUCE,
    PhysicalCandidate,
)
from cubecl_torch.inductor.reduction_predicates import (
    ARG_INDEX_REDUCTION_TYPES,
    ARG_WITH_VALUE_REDUCTION_TYPES,
    ATOMIC_HOLD_OUT_REASON,
    BRIDGE_FLOATS,
    COMPOSED_ACCUMULATOR_DTYPES,
    COMPOSED_QUALIFIED_REDUCTION_TYPES,
    COMPOSED_REDUCTION_TYPES,
    COMPOSED_UNQUALIFIED_REASON,
    CUBEK_ALIGNMENT,
    CUBEK_UNQUALIFIED_REASON,
    FLOAT_DTYPES,
    FUSED_REDUCTION_TYPES,
    ONLINE_SOFTMAX_REDUCTION_TYPES,
    WELFORD_REDUCTION_TYPES,
    _iter_ops,
    affine,
    memory_ops,
)
from cubecl_torch.runtime import bridge


def cubek_reason(semantic, scalars, tensors):
    """What CubeK's reduce runs through the bridge (design decision 8): one
    loaded input of float32 or 16-bit storage, cast only to float32, one sum
    accumulated in float32 with nothing else in the body, and one output per
    row, stored as is or cast once; contiguous non-empty rows and an output
    vector from the tensors' addresses, both aligned to CubeK's widest vector.
    CubeK checks its own problem at launch and raises what it refuses."""
    if any(
        b.get("access") == "read_write" or b.get("partial_write")
        for b in semantic.get("buffers") or ()
    ):
        return "cubek_reduce does not cover read_write or partial_write buffers"
    ops = semantic["ops"]
    reductions = [op for op in ops if op["op"] == "reduction"]
    if len(reductions) != 1:
        return "cubek_reduce reduces exactly one sum"
    all_ops = list(_iter_ops(ops))
    if any(op["op"] == "masked" for op in all_ops):
        return "cubek_reduce takes no mask region"
    if any(op["op"] in ("indirect", "bucketize") for op in all_ops):
        return "cubek_reduce takes no indirect/bucketize region"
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
    if any(
        b.get("access") == "read_write" or b.get("partial_write")
        for b in semantic.get("buffers") or ()
    ):
        return refused(
            "fused reduce: read_write or partial_write buffers are not covered"
        )
    effects = semantic.get("effects", {})
    if effects.get("rng") or effects.get("mutation"):
        return refused("fused reduce: random numbers or mutation are not covered")
    if semantic.get("scalars"):
        return refused("fused reduce: runtime scalars are not covered yet")
    if any(op["op"] in ("masked", "indirect", "bucketize") for op in _iter_ops(ops)):
        return refused(
            "fused reduce: a mask region, indirect index, or bucketize is not covered"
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
    if rtype == "fmax" and (
        acc not in ("float32", "float64")
        or (
            reduction.get("source_dtype") is not None
            and reduction.get("source_dtype") not in FLOAT_DTYPES
        )
    ):
        return refused(
            f"fused reduce: fmax requires float32/float64 accumulator and float source, got {acc}"
        )
    if any(op["op"] in ("rand", "randn", "randint64", "load_seed") for op in ops):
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
    if any(
        b.get("access") == "read_write" or b.get("partial_write")
        for b in semantic.get("buffers") or ()
    ):
        return refused(
            "composed reduce: read_write or partial_write buffers are not covered"
        )
    effects = semantic.get("effects") or {}
    if effects.get("rng") or effects.get("mutation"):
        return refused("composed reduce: random numbers or mutation are not covered")
    ops = semantic.get("ops") or ()
    for op in _iter_ops(ops):
        name = op.get("op")
        if name in (
            "masked",
            "indirect",
            "bucketize",
            "atomic_add",
            "rand",
            "randn",
            "randint64",
            "load_seed",
        ):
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
        if rtype in (
            *WELFORD_REDUCTION_TYPES,
            *ONLINE_SOFTMAX_REDUCTION_TYPES,
            "fmax",
        ) and (
            acc not in ("float32", "float64")
            or (
                reduction.get("source_dtype") is not None
                and reduction.get("source_dtype") not in FLOAT_DTYPES
            )
        ):
            return refused(
                f"composed reduce: {rtype} requires float32/float64 accumulator and float source, got {acc}"
            )
        if expected_acc is None:
            expected_acc = acc
        elif acc != expected_acc:
            return refused(
                f"composed reduce: uniform accumulator dtype required, found mixed "
                f"{expected_acc} and {acc}"
            )
        actual_args = len(reduction.get("args") or ())
        if rtype in ONLINE_SOFTMAX_REDUCTION_TYPES:
            if actual_args not in (1, 2):
                return refused(
                    f"composed reduce: {rtype} takes 1 or 2 operand(s), got {actual_args}"
                )
        else:
            expected_args = 3 if rtype == "welford_combine" else 1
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
        elif target_rtype in ONLINE_SOFTMAX_REDUCTION_TYPES:
            idx = comp.get("index")
            if type(idx) is not int or idx not in (0, 1):
                return refused(
                    f"composed reduce: reduction_component index {idx!r} out of range (expected 0..2)"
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
                "composed reduce: reduction_component requires a Welford, "
                "online_softmax_reduce, or arg*_with_value reduction"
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
    red_dims = agreed["reduction"]["dims"]
    red_strides = agreed["reduction"]["strides"]
    red_total = math.prod(red_dims)
    inner_active = next(
        (i for i in range(len(red_dims) - 1, -1, -1) if red_dims[i] != 1),
        None,
    )
    if red_total > 1 and inner_active is not None and red_strides[inner_active] != 1:
        return refused(
            f"composed reduce: non-contiguous reduction layout (stride {red_strides[inner_active]})"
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
                or (
                    rtype
                    in (
                        *WELFORD_REDUCTION_TYPES,
                        *ONLINE_SOFTMAX_REDUCTION_TYPES,
                        "fmax",
                    )
                    and (
                        acc not in ("float32", "float64")
                        or (
                            r.get("source_dtype") is not None
                            and r.get("source_dtype") not in FLOAT_DTYPES
                        )
                    )
                )
                or (
                    rtype in ONLINE_SOFTMAX_REDUCTION_TYPES
                    and len(r.get("args") or ()) not in (1, 2)
                )
            ):
                return COMPOSED_UNQUALIFIED_REASON
        for c in comp_ops:
            c_args = c.get("args") or ()
            target = red_by_id.get(c_args[0]) if len(c_args) == 1 else None
            if target is None:
                return COMPOSED_UNQUALIFIED_REASON
            target_rtype = target.get("reduction_type")
            idx = c.get("index")
            if target_rtype in WELFORD_REDUCTION_TYPES:
                valid_idx = type(idx) is int and idx in (0, 1, 2)
            elif target_rtype in (
                *ONLINE_SOFTMAX_REDUCTION_TYPES,
                *ARG_WITH_VALUE_REDUCTION_TYPES,
            ):
                valid_idx = type(idx) is int and idx in (0, 1)
            else:
                valid_idx = False
            if not valid_idx:
                return COMPOSED_UNQUALIFIED_REASON
            expected_c_dtype = (
                "int64"
                if target_rtype in ARG_WITH_VALUE_REDUCTION_TYPES and idx == 1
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
            or (
                rtype == "fmax"
                and (
                    acc not in ("float32", "float64")
                    or (
                        reductions[0].get("source_dtype") is not None
                        and reductions[0].get("source_dtype") not in FLOAT_DTYPES
                    )
                )
            )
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
                leg = sys.modules.get("cubecl_torch.inductor.legality")
                qual_fn = (
                    leg.cubek_qualification_reason
                    if leg is not None
                    else cubek_qualification_reason
                )
                reason = qual_fn(plan, semantic, scalars)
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
