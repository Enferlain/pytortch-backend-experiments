"""Memory layouts of a reduction kernel's loads and stores, for the fused and
composed ecosystem reductions (openspec fused-reduction-bridge design 5;
composed-reduction-bridge design 5).

``load_layout`` runs Inductor's own block-pointer analysis, the steps of
``TritonKernel.codegen_indexing``'s ``match_block_expr``: the index is split
into the terms of each range tree, mixed terms are rejected, and each tree's
terms are matched as affine (``s * xindex``) or as FloorDiv/ModularIndexing
blocks, giving that tree's dimensions and strides. ``symbolic_load_layout``
preserves symbolic dims/strides/offsets as descriptor index ASTs so dynamic
composed reductions can resolve exact physical layouts per runtime launch via
``resolve_layout``.

``operand_layout`` takes the layout every full-size load of the reduction
operand agrees on. ``composed_operand_layout`` checks layout agreement across
all full-domain loads and reduction-scope stores while permitting outer-broadcast
and reduction-broadcast loads, handling extent-1 reductions, and explicitly
validating agreement against the descriptor's logical outer and reduction
extents. Neither ever chooses arbitrarily between loads/stores that disagree.

Layouts are plain JSON: ``{"outer": {"dims": [...], "strides": [...]},
"reduction": {...}, "offset": int}``, dimensions outermost first (with optional
``"symbolic": True`` when dims/strides/offset are AST nodes over runtime
scalar slots).
"""

import math

# Inductor is imported inside the functions that use it: this module must be
# importable before the Inductor overlay is installed.


def _static(values):
    try:
        return [int(v) for v in values]
    except TypeError:
        return None


def _encode_all(values, encode_fn):
    try:
        return [encode_fn(v) for v in values]
    except Exception:  # noqa: BLE001 - unsupported symbolic expression
        return None


def _tree_layout(expr, tree, *, encode_fn=None):
    """Dimensions and strides of one range tree's terms, or ``None``."""
    import sympy
    from torch._inductor.codegen.block_analysis import BlockPatternMatcher
    from torch._inductor.virtualized import V
    from torch.utils._sympy.functions import FloorDiv, ModularIndexing

    sizevars = V.graph.sizevars
    symbol = tree.symbol()
    numel = sizevars.remove_precomputed_replacements(tree.numel)
    if expr == 0:
        # The access does not move along this tree: a broadcast.
        dims = _static([numel])
        if dims is not None:
            return {"dims": dims, "strides": [0]}
        if encode_fn is None:
            return None
        sym_dims = _encode_all([numel], encode_fn)
        if sym_dims is None:
            return None
        return {
            "dims": sym_dims,
            "strides": [{"op": "constant", "value": 0}],
            "symbolic": True,
        }
    factored = BlockPatternMatcher.factor_index_expr(expr, symbol)
    stride = BlockPatternMatcher.match_affine_block_expr(factored, symbol)
    if stride is not None:
        raw_dims, raw_strides = [numel], [stride]
    else:
        denom, modulo = sympy.symbols(
            "denom modulo", cls=lambda n: sympy.Wild(n, exclude=[symbol])
        )
        # Ignore the root flat symbol itself when counting split sub-dimensions
        # so deferred layout extraction (after outer stores add ``symbol`` to
        # ``tree.nodes``) matches load-time dimensionality.
        sub_nodes = sum(1 for k in tree.nodes if k != symbol)
        term_count = factored.count(FloorDiv(symbol, denom)) + factored.count(
            ModularIndexing(symbol, denom, modulo)
        )
        match = None
        for num_dims in dict.fromkeys(
            (max(2, term_count), max(2, sub_nodes, term_count))
        ):
            match = BlockPatternMatcher.match_mod_div_block_expr(
                factored, symbol, numel, num_dims
            )
            if match is not None:
                break
        if match is None:
            return None
        raw_dims, raw_strides = list(match[0]), list(match[1])
    dims, strides = _static(raw_dims), _static(raw_strides)
    if dims is not None and strides is not None:
        return {"dims": dims, "strides": strides}
    if encode_fn is None:
        return None
    sym_dims = _encode_all(raw_dims, encode_fn)
    sym_strides = _encode_all(raw_strides, encode_fn)
    if sym_dims is None or sym_strides is None:
        return None
    return {"dims": sym_dims, "strides": sym_strides, "symbolic": True}


def _extract_layout(kernel, index, *, encode_fn=None):
    from torch._inductor.codegen.block_analysis import BlockPatternMatcher
    from torch._inductor.utils import sympy_subs
    from torch._inductor.virtualized import V

    sizevars = V.graph.sizevars
    relative = sympy_subs(
        index, {v: t.expr for v, t in kernel.range_tree_nodes.items()}
    )
    relative = sizevars.remove_precomputed_replacements(relative)
    trees = kernel.range_trees
    symbols = {t.symbol() for t in trees}
    parts = [
        BlockPatternMatcher.get_subexpr_involving_symbol(relative, t.symbol())
        for t in trees
    ]
    layouts = []
    any_symbolic = False
    for tree, part in zip(trees, parts, strict=True):
        if len(symbols & part.free_symbols) > 1:
            return None
        layout = _tree_layout(part, tree, encode_fn=encode_fn)
        if layout is None:
            return None
        if layout.pop("symbolic", False):
            any_symbolic = True
        layouts.append(layout)
    offset_expr = relative - sum(parts)
    offset = _static([offset_expr])
    if offset is not None:
        offset_val = offset[0]
    elif encode_fn is not None:
        sym_off = _encode_all([offset_expr], encode_fn)
        if sym_off is None:
            return None
        offset_val = sym_off[0]
        any_symbolic = True
    else:
        return None
    outer, reduction = layouts
    if not any_symbolic:
        return {"outer": outer, "reduction": reduction, "offset": offset_val}

    # Normalize mixed static/symbolic parts so every leaf in a symbolic layout
    # is a descriptor index AST node evaluable via ``compiler.indexing.evaluate``.
    def as_ast(v):
        return {"op": "constant", "value": int(v)} if isinstance(v, int) else v

    return {
        "outer": {
            "dims": [as_ast(v) for v in outer["dims"]],
            "strides": [as_ast(v) for v in outer["strides"]],
        },
        "reduction": {
            "dims": [as_ast(v) for v in reduction["dims"]],
            "strides": [as_ast(v) for v in reduction["strides"]],
        },
        "offset": as_ast(offset_val),
        "symbolic": True,
    }


def load_layout(kernel, index):
    """The static layout of an access at ``index`` in reduction ``kernel``, or ``None``."""
    return _extract_layout(kernel, index, encode_fn=None)


def symbolic_load_layout(
    kernel, index, *, symbol_slot=None, lift_positive_divisor=None
):
    """Static layout when concrete, or a symbolic AST layout over ``kernel``'s
    runtime scalar slots (evaluable via ``resolve_layout``), or ``None``.

    When ``symbol_slot`` is provided, it is used instead of ``kernel.symbol_slot``
    so callers can pass a strictly read-only lookup over finalized runtime symbols.
    """
    from cubecl_torch.compiler.indexing import encode

    slot_fn = kernel.symbol_slot if symbol_slot is None else symbol_slot
    return _extract_layout(
        kernel,
        index,
        encode_fn=lambda expr: encode(
            expr, slot_fn, lift_positive_divisor=lift_positive_divisor
        ),
    )


def _valid_static_part(part):
    if not isinstance(part, dict):
        return False
    dims = part.get("dims")
    strides = part.get("strides")
    if not isinstance(dims, list) or not isinstance(strides, list):
        return False
    if len(dims) != len(strides):
        return False
    return all(type(v) is int and v >= 0 for v in (*dims, *strides))


def resolve_layout(layout, scalars=()):
    """Resolves a static or symbolic layout dict against runtime ``scalars``
    into a concrete static layout dict, or ``None`` if invalid."""
    if not isinstance(layout, dict):
        return None
    if not layout.get("symbolic"):
        if not (
            _valid_static_part(layout.get("outer"))
            and _valid_static_part(layout.get("reduction"))
        ):
            return None
        offset = layout.get("offset", 0)
        if type(offset) is not int or offset < 0:
            return None
        return layout
    from cubecl_torch.compiler.indexing import evaluate

    try:
        outer_dims = [int(evaluate(v, scalars)) for v in layout["outer"]["dims"]]
        outer_strides = [int(evaluate(v, scalars)) for v in layout["outer"]["strides"]]
        red_dims = [int(evaluate(v, scalars)) for v in layout["reduction"]["dims"]]
        red_strides = [
            int(evaluate(v, scalars)) for v in layout["reduction"]["strides"]
        ]
        offset = int(evaluate(layout["offset"], scalars))
    except (ValueError, IndexError, KeyError, TypeError, ZeroDivisionError):
        return None
    if len(outer_dims) != len(outer_strides) or len(red_dims) != len(red_strides):
        return None
    if (
        any(d < 0 for d in (*outer_dims, *red_dims))
        or any(s < 0 for s in (*outer_strides, *red_strides))
        or offset < 0
    ):
        return None
    return {
        "outer": {"dims": outer_dims, "strides": outer_strides},
        "reduction": {"dims": red_dims, "strides": red_strides},
        "offset": offset,
    }


def normalized(dims, strides):
    """``dims``/``strides`` without size-one dimensions and with adjacent
    dimensions merged where the outer one steps exactly over the inner one."""
    kept = [(d, s) for d, s in zip(dims, strides, strict=True) if d != 1]
    merged = []
    for d, s in kept:
        if merged and merged[-1][1] == s * d:
            merged[-1] = (merged[-1][0] * d, s)
        else:
            merged.append((d, s))
    return [d for d, _ in merged], [s for _, s in merged]


def _full_size(layout):
    return all(
        s != 0
        for part in ("outer", "reduction")
        for d, s in zip(layout[part]["dims"], layout[part]["strides"], strict=True)
        if d != 1
    )


def _normalize_composed(layout):
    outer = normalized(layout["outer"]["dims"], layout["outer"]["strides"])
    reduction = normalized(layout["reduction"]["dims"], layout["reduction"]["strides"])
    # Preserve extent-1 reductions as a single unit reduction axis ([1], [1])
    # rather than collapsing them to an empty dimension list.
    if not reduction[0] and math.prod(layout["reduction"]["dims"]) == 1:
        reduction = ([1], [1])
    return {
        "outer": {"dims": outer[0], "strides": outer[1]},
        "reduction": {"dims": reduction[0], "strides": reduction[1]},
    }


def _dimensions_overlap(layout):
    dims = list(layout["outer"]["dims"]) + list(layout["reduction"]["dims"])
    strides = list(layout["outer"]["strides"]) + list(layout["reduction"]["strides"])
    order = sorted(range(len(dims)), key=lambda a: strides[a])
    span = 1
    for a in order:
        if dims[a] > 1 and strides[a] < span:
            return True
        span = max(span, strides[a] * dims[a])
    return False


def operand_layout(loads):
    """``(layout, None)`` agreed by the full-size ``loads`` (their layouts, or
    ``None`` for a load without one), or ``(None, reason)``."""
    if any(layout is None or layout.get("symbolic") for layout in loads):
        return None, "a load of the reduction operand has no block layout"
    full = []
    for layout in loads:
        if not _full_size(layout):
            continue  # a broadcast load does not compete
        outer = normalized(layout["outer"]["dims"], layout["outer"]["strides"])
        reduction = normalized(
            layout["reduction"]["dims"], layout["reduction"]["strides"]
        )
        # Offsets are each buffer's own; the replay keeps the recorded indices.
        full.append(
            {
                "outer": {"dims": outer[0], "strides": outer[1]},
                "reduction": {"dims": reduction[0], "strides": reduction[1]},
            }
        )
    if not full:
        return None, "no full-size load of the reduction operand"
    for other in full[1:]:
        if other != full[0]:
            return None, f"loads disagree on layout: {full[0]} and {other}"
    agreed = full[0]
    if len(agreed["reduction"]["dims"]) != 1:
        return None, "the reduction spans several memory dimensions"
    return agreed, None


def composed_operand_layout(
    loads,
    reduction_stores,
    *,
    expected_outer=None,
    expected_reduction=None,
    scalars=(),
):
    """``(layout, None)`` agreed by all full-domain ``loads`` and optional
    ``reduction_stores`` of a composed reduction, or ``(None, reason)``.

    Supports both reduction-scope outputs (``reduction_stores`` non-empty) and
    outer-only compositions (``reduction_stores`` empty, agreeing across all
    full-domain loads). Outer-broadcast loads (``outer.strides == 0`` on
    non-unit outer axes, e.g. ``w[r]``) and reduction-broadcast loads
    (``reduction.strides == 0`` on non-unit reduction axes, e.g. ``rstd[x]``)
    are permitted without competing for the primary full-domain layout.
    Symbolic layouts are resolved against ``scalars`` before checking
    agreement, and ``expected_outer`` / ``expected_reduction`` validate exact
    agreement with the descriptor's logical iteration domains.
    """
    resolved_stores = [resolve_layout(layout, scalars) for layout in reduction_stores]
    if any(layout is None for layout in resolved_stores):
        return None, "a reduction-scope store has no block layout"
    resolved_loads = [resolve_layout(layout, scalars) for layout in loads]
    if any(layout is None for layout in resolved_loads):
        return None, "a load has no block layout"

    full = []
    for layout in resolved_stores:
        if not _full_size(layout):
            return None, "a reduction-scope store broadcasts over a non-unit axis"
        full.append(_normalize_composed(layout))

    for layout in resolved_loads:
        if not _full_size(layout):
            # Outer-broadcast (e.g. w[r]) or reduction-broadcast (e.g. rstd[x])
            # loads replay through their recorded indices without constraining
            # the primary full-domain geometry.
            continue
        full.append(_normalize_composed(layout))

    if not full:
        return None, "no full-domain load or reduction-scope store"

    agreed = full[0]
    for other in full[1:]:
        if other != agreed:
            return (
                None,
                f"full-domain loads/stores disagree on layout: {agreed} and {other}",
            )
    red_dims = agreed["reduction"]["dims"]
    red_strides = agreed["reduction"]["strides"]
    if not red_dims or len(red_dims) != len(red_strides):
        return None, "the reduction has invalid memory dimensions"
    if _dimensions_overlap(agreed):
        return None, "the agreed layout's dimensions overlap"
    layout_outer = math.prod(agreed["outer"]["dims"])
    layout_reduction = math.prod(red_dims)
    if expected_outer is not None and layout_outer != int(expected_outer):
        return (
            None,
            f"layout outer extent {layout_outer} disagrees with descriptor outer {expected_outer}",
        )
    if expected_reduction is not None and layout_reduction != int(expected_reduction):
        return (
            None,
            f"layout reduction extent {layout_reduction} disagrees with descriptor reduction_extent {expected_reduction}",
        )
    return agreed, None
