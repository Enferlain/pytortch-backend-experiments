"""Bounded runtime proofs. Failure excludes a physical candidate, not semantics."""

from cubecl_torch.compiler.final_plan import STRATEGY as FINAL9
from cubecl_torch.compiler.final_plan import semantic_reason
from cubecl_torch.compiler.indexing import evaluate
from cubecl_torch.compiler.plan import (
    COMPOSED_REDUCE,
    CUBEK_REDUCE,
    FUSED_REDUCE,
    catalog,
    welford_catalog,
)

# Experimental continuity policy, not an accepted final default. Qualification
# and timing are separate from structural legality and from input tensor values.
from cubecl_torch.inductor.bridge_legality import (  # noqa: F401
    _cubek_device,
    _evaluate_cubek_entries,
    _is_static_reduction,
    bridged_rows,
    composed_operand,
    composed_reduce_reason,
    cubek_candidates,
    cubek_qualification_reason,
    cubek_reason,
    fused_operand,
    fused_reduce_reason,
)
from cubecl_torch.inductor.reduction_predicates import (  # noqa: F401
    ARG_INDEX_REDUCTION_TYPES,
    ARG_REDUCTION_TYPES,
    ARG_VALUE_REDUCTION_TYPES,
    ARG_WITH_VALUE_REDUCTION_TYPES,
    ATOMIC_HOLD_OUT_REASON,
    BRIDGE_FLOATS,
    COMPOSED_ACCUMULATOR_DTYPES,
    COMPOSED_QUALIFIED_REDUCTION_TYPES,
    COMPOSED_REDUCTION_TYPES,
    COMPOSED_UNQUALIFIED_REASON,
    CUBEK_ALIGNMENT,
    CUBEK_UNQUALIFIED_REASON,
    EXACT_ACCUMULATOR_DTYPES,
    EXACT_REDUCTION_TYPES,
    FLOAT_DTYPES,
    FUSED_REDUCTION_TYPES,
    LEGACY_FLOAT32_SUM_MIN,
    LONG_REDUCTION_THRESHOLD,
    POINTWISE_VECTOR_DTYPES,
    REDUCTION_TYPES,
    REDUCTION_VECTOR_DTYPES,
    SUM_ONLY_STRATEGIES,
    WELFORD_REDUCTION_TYPES,
    _direct_stored_reductions,
    _iter_ops,
    affine,
    column_coalesced_access,
    combiner_is_exact,
    direct_arg_value_output,
    direct_exact_reduction_output,
    direct_fp_prod_output,
    exact_reduction,
    memory_ops,
    prod_reduction,
    sixteen_bit_rows,
    stored_components,
    vector_element_stores,
    welford_only,
    welford_reduction,
    welford_weight_output,
)
from cubecl_torch.runtime import dtypes
from cubecl_torch.runtime.validation import reduction_coefficient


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
    has_indirect = any(
        op["op"] in ("indirect", "bucketize") for op in _iter_ops(semantic["ops"])
    )
    if effects.get("mutation") or (has_indirect and not reduction):
        if plan.strategy != "scalar_pointwise_baseline":
            return "effectful/checked-indirect automatic tuning stays frozen"
    if effects.get("rng"):
        if effects.get("rng") != "explicit_seed_counter" or (
            plan.strategy != "scalar_pointwise_baseline"
            and not (
                plan.strategy == "vector_pointwise"
                and plan.workgroup == (256, 1, 1)
                and plan.elements_per_unit == 1
            )
        ):
            return "effectful/checked-indirect automatic tuning stays frozen"
    if plan.strategy == CUBEK_REDUCE:
        return cubek_reason(semantic, scalars, tensors)
    if plan.strategy == FUSED_REDUCE:
        return "fused reduce structural check requires operand layouts"
    if plan.strategy == COMPOSED_REDUCE:
        return "composed reduce structural check requires operand layouts"
    if reduction and plan.strategy in (
        "coalesced_columns",
        "coalesced_columns_compensated",
    ):
        if has_indirect:
            return "column candidate requires direct loads"
        if not column_coalesced_access(semantic, scalars):
            return "column candidate requires warp-coalesced outer addresses"
    if plan.vector_width == 1:
        return None
    width = plan.vector_width
    if any(
        op["op"] in ("masked", "indirect", "atomic_add", "bucketize")
        for op in _iter_ops(semantic["ops"])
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
        if not reduction and op["op"] == "load" and op["index"]["op"] == "constant":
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
        plan.workgroup[1]
        if plan.strategy in ("coalesced_columns", "coalesced_columns_compensated")
        else plan.workgroup[0]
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
    if plan.strategy in ("coalesced_columns", "coalesced_columns_compensated"):
        if not column_coalesced_access(semantic, scalars):
            return "column candidate requires warp-coalesced outer addresses"
        if plan.strategy == "coalesced_columns_compensated":
            if not compensable:
                return "strategy coalesced_columns_compensated does not support non-sum reduction"
            if sixteen_bit_rows(semantic):
                return "16-bit column sums are in Triton's band without compensation"
            if extent <= 128:
                return "short reduction retains existing physical candidates"
            return None
        if compensable:
            if sixteen_bit_rows(semantic):
                if extent <= 8192 and (
                    cooperation >= 16
                    or (extent <= 4352 and cooperation >= 8)
                    or extent <= 1024
                ):
                    return None
                return "long 16-bit column sum exceeds coalesced_columns qualification"
            if extent <= 128:
                return None
            return "long float column sum requires coalesced_columns_compensated"
        if (extent + cooperation - 1) // cooperation > 256:
            return "bounded private FP32 chain exceeds executed qualification"
        return None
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
            # in the plan qualification (testing/harnesses/qualification.py, both GPUs),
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
    """A 512-unit row plan of the general catalog (not reference512 or column plans)."""
    return plan.units == 512 and plan.strategy not in (
        "plane_shared_reference512",
        "coalesced_columns",
        "coalesced_columns_compensated",
    )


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
    if not welford_reduction(semantic) or plan.strategy in (
        "coalesced_columns",
        "coalesced_columns_compensated",
    ):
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
        (extent + width - 1) // width <= 256 for width in (4, 8, 16, 32, 64, 128)
    )
    outer = evaluate(semantic["outer"], scalars)
    col_access = column_coalesced_access(semantic, scalars)
    facts = (
        alignment,
        tuple(access),
        bounded,
        outer <= 1,
        extent > LONG_REDUCTION_THRESHOLD,
        extent >= WIDE_MIN_EXTENT,
        col_access,
        (
            extent <= 128,
            extent >= 256,
            extent >= 512,
            extent <= 1024,
            extent <= 4352,
            extent <= 8192,
            outer <= 4096,
        )
        if col_access
        else (),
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
    if any(op["op"] == "indirect" for op in _iter_ops(semantic["ops"])) or any(
        b.get("access") == "read_write" or b.get("partial_write")
        for b in semantic.get("buffers") or ()
    ):
        # Deterministic indirect / read_write / partial_write reduction selection
        # thresholds on extent and outer.
        facts += (extent <= 128, outer >= 4, extent <= 1024, outer >= 256)
    return facts
