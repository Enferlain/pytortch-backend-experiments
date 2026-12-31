"""What the backend admits, checked at Inductor's boundaries before code emission.

Three boundaries: backend selection (``check_graph``: graph inputs and
user-visible mutation), pre-fusion (``pre_fusion``: every scheduler node) and
fusion (``fusion_allowed``). The value-op table ``OP_RULES`` is shared with
code generation (``codegen``) and mirrored by the descriptor compiler
(``native/src/semantic.rs`` ``VALUE_OPS``).
"""

import functools
import operator
from dataclasses import dataclass

import sympy
import torch
from sympy.logic.boolalg import BooleanFalse, BooleanTrue
from torch._inductor import config
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import (
    CeilToInt,
    FloatPow,
    FloatTrueDiv,
    FloorDiv,
    FloorToInt,
    Identity,
    IntTrueDiv,
    ModularIndexing,
    PowByNatural,
    RoundToInt,
    ToFloat,
    TruncToFloat,
    TruncToInt,
    Where,
)

from cubecl_torch.compiler import descriptor
from cubecl_torch.compiler.descriptor import MAX_BUFFERS, MAX_RANK
from cubecl_torch.compiler.errors import UnsupportedCubeCL, UnsupportedPolicyContract
from cubecl_torch.compiler.indexing import (
    MAX_TYPES,
    MIN_TYPES,
    PRED_CMP_TYPES,
    encode,
    is_positive_domain,
)
from cubecl_torch.inductor import diagnostics, rejections
from cubecl_torch.inductor.diagnostics import TraceLog
from cubecl_torch.runtime import dtypes

MAX_SCALARS = 32

VALUE_ONLY_SYMPY_TYPES = (
    sympy.Float,
    IntTrueDiv,
    FloatTrueDiv,
    ToFloat,
    FloorToInt,
    CeilToInt,
    TruncToInt,
    RoundToInt,
    TruncToFloat,
    sympy.floor,
    sympy.ceiling,
    FloatPow,
    PowByNatural,
)


def has_value_only_sympy_ops(expr):
    """Return True iff ``expr`` contains floating/rounding SymPy nodes outside the
    pure signed-``int64`` direct index AST."""
    expr = sympy.sympify(expr)
    if isinstance(expr, VALUE_ONLY_SYMPY_TYPES):
        return True
    if isinstance(expr, sympy.Rational) and not isinstance(expr, sympy.Integer):
        return True
    if isinstance(expr, sympy.Pow):
        _, exponent = expr.args
        if (
            not isinstance(exponent, sympy.Integer)
            or not 0 <= int(exponent) <= MAX_RANK
        ):
            return True
    return any(has_value_only_sympy_ops(a) for a in expr.args)


def _value_only_index_names(body):
    """Classify ``LoopBody.indexing_exprs`` keys by their FX consumers across
    ``root_block`` and all ``subblocks``.

    Only keys consumed exclusively by ``ops.index_expr`` / ``ops.value_expr``
    may use floating/rounding SymPy value expressions; keys consumed by memory,
    layout, or bounds ops (or shared with them) stay strictly signed ``int64``.
    """
    value_used = set()
    address_used = set()
    for block in (body.root_block, *body.subblocks.values()):
        for node in block.graph.nodes:
            if node.op == "call_module" and node.target == "get_index" and node.args:
                name = node.args[0]
                if not node.users:
                    address_used.add(name)
                    continue
                for user in node.users:
                    if user.op == "call_method" and user.target in (
                        "index_expr",
                        "value_expr",
                    ):
                        value_used.add(name)
                    else:
                        address_used.add(name)
    return value_used - address_used


def _validate_value_predicate(expr, symbols, lift_positive_divisor, forbidden):
    if expr is True or expr is False or isinstance(expr, (BooleanTrue, BooleanFalse)):
        return "bool"
    if any(isinstance(expr, t) for t in PRED_CMP_TYPES):
        if len(expr.args) != 2:
            raise UnsupportedCubeCL(
                f"unsupported value predicate: {expr} ({type(expr).__name__})"
            )
        _validate_value_expr_kind(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
        _validate_value_expr_kind(
            expr.args[1], symbols, lift_positive_divisor, forbidden
        )
        return "bool"
    if isinstance(expr, sympy.Not):
        if len(expr.args) != 1:
            raise UnsupportedCubeCL(
                f"unsupported value predicate: {expr} ({type(expr).__name__})"
            )
        _validate_value_predicate(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
        return "bool"
    if isinstance(expr, (sympy.And, sympy.Or)):
        if len(expr.args) < 2:
            raise UnsupportedCubeCL(
                f"unsupported value predicate: {expr} ({type(expr).__name__})"
            )
        for a in expr.args:
            _validate_value_predicate(a, symbols, lift_positive_divisor, forbidden)
        return "bool"
    raise UnsupportedCubeCL(
        f"unsupported value predicate: {expr} ({type(expr).__name__})"
    )


def _validate_value_expr_kind(expr, symbols, lift_positive_divisor, forbidden):
    expr = sympy.sympify(expr)
    if (
        not has_value_only_sympy_ops(expr)
        and not isinstance(
            expr, (BooleanTrue, BooleanFalse, sympy.And, sympy.Or, sympy.Not)
        )
        and not any(isinstance(expr, t) for t in PRED_CMP_TYPES)
    ):
        encode(expr, symbols, lift_positive_divisor=lift_positive_divisor)
        return "int64"
    if isinstance(expr, (sympy.Float, sympy.Rational)):
        return "float64"
    if isinstance(expr, Identity):
        return _validate_value_expr_kind(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
    if isinstance(expr, ToFloat):
        if len(expr.args) != 1:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        _validate_value_expr_kind(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
        return "float64"
    if isinstance(expr, (IntTrueDiv, FloatTrueDiv, FloatPow, PowByNatural)):
        if len(expr.args) != 2:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        _validate_value_expr_kind(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
        _validate_value_expr_kind(
            expr.args[1], symbols, lift_positive_divisor, forbidden
        )
        return "float64"
    if isinstance(
        expr,
        (FloorToInt, CeilToInt, TruncToInt, RoundToInt, sympy.floor, sympy.ceiling),
    ):
        if len(expr.args) != 1:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        _validate_value_expr_kind(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
        return "int64"
    if isinstance(expr, TruncToFloat):
        if len(expr.args) != 1:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        _validate_value_expr_kind(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
        return "float64"
    if isinstance(expr, sympy.Pow):
        if len(expr.args) != 2:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        base_kind = _validate_value_expr_kind(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
        exp = expr.args[1]
        if (
            base_kind == "int64"
            and isinstance(exp, sympy.Integer)
            and 0 <= int(exp) <= MAX_RANK
        ):
            return "int64"
        _validate_value_expr_kind(exp, symbols, lift_positive_divisor, forbidden)
        return "float64"
    if isinstance(expr, sympy.Abs):
        if len(expr.args) != 1:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        return _validate_value_expr_kind(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
    if isinstance(expr, (sympy.Add, sympy.Mul)):
        if len(expr.args) < 2:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        kinds = [
            _validate_value_expr_kind(a, symbols, lift_positive_divisor, forbidden)
            for a in expr.args
        ]
        return "float64" if "float64" in kinds else "int64"
    if isinstance(expr, (*MAX_TYPES, *MIN_TYPES)):
        if len(expr.args) < 2:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        kinds = [
            _validate_value_expr_kind(a, symbols, lift_positive_divisor, forbidden)
            for a in expr.args
        ]
        return "float64" if "float64" in kinds else "int64"
    if isinstance(expr, Where):
        if len(expr.args) != 3:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        _validate_value_predicate(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
        tk = _validate_value_expr_kind(
            expr.args[1], symbols, lift_positive_divisor, forbidden
        )
        ek = _validate_value_expr_kind(
            expr.args[2], symbols, lift_positive_divisor, forbidden
        )
        return "float64" if "float64" in (tk, ek) else "int64"
    if isinstance(expr, (FloorDiv, sympy.Mod)):
        if len(expr.args) != 2:
            raise UnsupportedCubeCL(f"unsupported value expression: {expr}")
        lk = _validate_value_expr_kind(
            expr.args[0], symbols, lift_positive_divisor, forbidden
        )
        rk = _validate_value_expr_kind(
            expr.args[1], symbols, lift_positive_divisor, forbidden
        )
        if lk != "int64" or rk != "int64":
            raise UnsupportedCubeCL(
                f"floating-point floor_div/mod in value expression unsupported: {expr}"
            )
        div = sympy.sympify(expr.args[1])
        if div.free_symbols & forbidden or not is_positive_domain(div):
            if lift_positive_divisor is None or lift_positive_divisor(div) is None:
                raise UnsupportedCubeCL(
                    f"index divisor must be provably positive: {expr}"
                )
        return "int64"
    if isinstance(expr, ModularIndexing):
        a, b, c = expr.args
        ak = _validate_value_expr_kind(a, symbols, lift_positive_divisor, forbidden)
        bk = _validate_value_expr_kind(b, symbols, lift_positive_divisor, forbidden)
        ck = _validate_value_expr_kind(c, symbols, lift_positive_divisor, forbidden)
        if ak != "int64" or bk != "int64" or ck != "int64":
            raise UnsupportedCubeCL(
                f"floating-point ModularIndexing in value expression unsupported: {expr}"
            )
        div = sympy.sympify(b)
        if div != 1 and (div.free_symbols & forbidden or not is_positive_domain(div)):
            if lift_positive_divisor is None or lift_positive_divisor(div) is None:
                raise UnsupportedCubeCL(
                    f"index divisor must be provably positive: {expr}"
                )
        mod = sympy.sympify(c)
        if mod.free_symbols & forbidden or not is_positive_domain(mod):
            if lift_positive_divisor is None or lift_positive_divisor(mod) is None:
                raise UnsupportedCubeCL(
                    f"index modulus must be provably positive: {expr}"
                )
        return "int64"
    raise UnsupportedCubeCL(
        f"unsupported value expression: {expr} ({type(expr).__name__})"
    )


def validate_value_expr(
    expr, symbols, *, lift_positive_divisor=None, forbidden_symbols=frozenset()
):
    """Validate an ``ops.index_expr`` / ``ops.value_expr`` SymPy expression."""
    return _validate_value_expr_kind(
        expr, symbols, lift_positive_divisor, forbidden_symbols
    )


def prove_positive_divisor(
    divisor,
    forbidden_symbols=frozenset(),
    *,
    install_guard=False,
    sizevars=None,
    _visiting=None,
):
    """Return canonical launch-invariant ``raw`` iff ``divisor`` is provably/guardably > 0.

    Resolves ``sizevars.remove_precomputed_replacements``, refuses any expression
    referencing ``forbidden_symbols`` (iteration/reduction/indirect vars),
    checks outer positivity eligibility and recursively validates all inner
    divisors side-effect-free (preferring guard-free ``statically_known_gt``
    and refusing unprovable unbacked symbols / non-positive hints) before
    optionally installing Dynamo guards (when ``install_guard=True``), so
    refused expressions never leak partial ``ShapeEnv`` guards.
    """
    from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

    sizevars = getattr(V.graph, "sizevars", None) if sizevars is None else sizevars
    if sizevars is None:
        return None
    raw = sizevars.remove_precomputed_replacements(sympy.sympify(divisor))
    if raw.free_symbols & forbidden_symbols:
        return None
    visiting = set() if _visiting is None else _visiting
    if raw in visiting:
        return None
    visiting.add(raw)
    try:
        # Phase 1 (guard-free): verify outer positivity eligibility before
        # recursing into inner divisors so refused expressions never leak guards.
        statically_positive = sizevars.statically_known_gt(raw, 0)
        if not statically_positive:
            if free_unbacked_symbols(raw):
                return None
            try:
                hint = sizevars.shape_env.guarding_hint_or_throw(raw)
            except Exception:  # noqa: BLE001 - unbacked/unbound symbol
                return None
            if hint <= 0:
                return None

        # Validate that ``raw`` itself is a valid signed-i64 index/rule AST
        # and recursively prove any inner divisors side-effect-free first.
        inner_divs = []

        def _check_inner(inner_div):
            inner_raw = prove_positive_divisor(
                inner_div,
                forbidden_symbols,
                install_guard=False,
                sizevars=sizevars,
                _visiting=visiting,
            )
            if inner_raw is None:
                return None
            inner_divs.append(inner_div)
            return {"op": "scalar", "slot": 0}

        try:
            encode(raw, lambda _s: 0, lift_positive_divisor=_check_inner)
        except UnsupportedCubeCL:
            return None

        # Phase 2: install guards only once outer and all inner divisors pass.
        if install_guard:
            for inner_div in inner_divs:
                if (
                    prove_positive_divisor(
                        inner_div,
                        forbidden_symbols,
                        install_guard=True,
                        sizevars=sizevars,
                        _visiting=visiting,
                    )
                    is None
                ):
                    return None
            if not statically_positive:
                try:
                    if not sizevars.evaluate_expr(raw > 0):
                        return None
                except Exception:  # noqa: BLE001 - unguardable expr
                    return None
        return raw
    finally:
        visiting.discard(raw)


def make_admission_positive_lifter(forbidden_symbols=frozenset(), *, sizevars=None):
    """Side-effect-free ``lift_positive_divisor`` callback for pre-fusion admission."""

    def _lift(divisor):
        raw = prove_positive_divisor(
            divisor, forbidden_symbols, install_guard=False, sizevars=sizevars
        )
        return None if raw is None else {"op": "scalar", "slot": 0}

    return _lift


TRACE = TraceLog()
FLOATS = tuple(
    dtypes.BY_NAME[name].torch_dtype
    for name in ("float32", "float64", "float16", "bfloat16")
)
# FP8 storage dtypes are distinct from FLOATS: pointwise storage, select,
# masked fill, bitcast, and explicit conversions only (never arithmetic/reductions).
FP8 = tuple(
    dtypes.BY_NAME[name].torch_dtype for name in ("float8_e4m3fn", "float8_e5m2")
)
# Inductor upcasts Welford inputs to float32 before reducing.
WELFORD = ("welford_reduce", "welford_combine")
ONLINE_SOFTMAX = ("online_softmax_reduce",)
ARG_INDEX_REDUCTIONS = ("argmax", "argmin")
ARG_VALUE_REDUCTIONS = ("argmax_value", "argmin_value")
ARG_WITH_VALUE = ("argmax_with_value", "argmin_with_value")
ARG_REDUCTIONS = (*ARG_INDEX_REDUCTIONS, *ARG_VALUE_REDUCTIONS, *ARG_WITH_VALUE)
REDUCTIONS = (
    "sum",
    "prod",
    "max",
    "min",
    "fmax",
    "any",
    "xor_sum",
    *WELFORD,
    *ONLINE_SOFTMAX,
    *ARG_REDUCTIONS,
)


def reduction_supported(dtype, src_dtype, reduction_type, value_dtypes=None):
    """Whether ``ops.reduction(dtype, src_dtype, reduction_type, value)`` is admitted."""
    if reduction_type not in REDUCTIONS:
        return False
    if reduction_type in WELFORD:
        if (dtype, src_dtype) not in (
            (torch.float32, torch.float32),
            (torch.float64, torch.float64),
        ):
            return False
        return value_dtypes is None or all(t in FLOATS for t in value_dtypes)
    if reduction_type in ONLINE_SOFTMAX:
        if (dtype, src_dtype) not in (
            (torch.float32, torch.float32),
            (torch.float64, torch.float64),
        ):
            return False
        return value_dtypes is None or (
            len(value_dtypes) in (1, 2) and all(t in FLOATS for t in value_dtypes)
        )
    if reduction_type == "fmax":
        if dtype not in FLOATS or src_dtype not in FLOATS:
            return False
        return value_dtypes is None or (
            len(value_dtypes) == 1 and all(t in FLOATS for t in value_dtypes)
        )
    if reduction_type in ARG_REDUCTIONS:
        if src_dtype not in VALUES:
            return False
        if reduction_type in ARG_INDEX_REDUCTIONS:
            if dtype != torch.int64:
                return False
        elif reduction_type in ARG_VALUE_REDUCTIONS:
            if dtype != src_dtype:
                return False
        elif dtype not in (src_dtype, torch.int64):
            # MultiOutputReduction passes src_dtype for output 0 and int64 for output 1.
            return False
        if value_dtypes is not None:
            return len(value_dtypes) == 1 and value_dtypes[0] in VALUES
        return True
    if reduction_type == "any":
        if dtype != torch.bool or src_dtype != torch.bool:
            return False
        return value_dtypes is None or all(t == torch.bool for t in value_dtypes)
    if reduction_type == "xor_sum":
        if dtype not in INTEGERS or src_dtype not in INTEGERS:
            return False
        return value_dtypes is None or all(t in INTEGERS for t in value_dtypes)
    # sum, prod, max, min over floats, integers, or bool.
    if dtype not in VALUES or src_dtype not in VALUES:
        return False
    if dtype in FLOATS:
        if src_dtype not in FLOATS:
            return False
        return value_dtypes is None or all(t in FLOATS for t in value_dtypes)
    if src_dtype not in INTEGERS:
        return False
    return value_dtypes is None or all(t in INTEGERS for t in value_dtypes)


def welford_component(node):
    """``getitem(reduction(...), k)``: one of a Welford reduction's three results."""
    source = node.args[0] if node.args else None
    return (
        node.target is operator.getitem
        and getattr(source, "op", None) == "call_method"
        and source.target == "reduction"
        and source.args[3] in WELFORD
        and node.args[1] in (0, 1, 2)
    )


def online_softmax_component(node):
    """``getitem(reduction(...), k)``: max (0) or sum (1) of online_softmax_reduce."""
    source = node.args[0] if node.args else None
    return (
        node.target is operator.getitem
        and getattr(source, "op", None) == "call_method"
        and source.target == "reduction"
        and source.args[3] in ONLINE_SOFTMAX
        and type(node.args[1]) is int
        and node.args[1] in (0, 1)
    )


def arg_component(node):
    """``getitem(reduction(...), k)``: value (0) or int64 index (1) of arg*_with_value."""
    source = node.args[0] if node.args else None
    return (
        node.target is operator.getitem
        and getattr(source, "op", None) == "call_method"
        and source.target == "reduction"
        and source.args[3] in ARG_WITH_VALUE
        and node.args[1] in (0, 1)
    )


def frexp_component(node):
    """``getitem(frexp(x), k)``: frexp's mantissa (0) or int32 exponent (1)."""
    source = node.args[0] if node.args else None
    return (
        node.target is operator.getitem
        and getattr(source, "op", None) == "call_method"
        and source.target == "frexp"
        and node.args[1] in (0, 1)
    )


def scan_component(node):
    """``getitem(scan(dtypes, ...), k)``: one output element of an associative scan tuple."""
    source = node.args[0] if node.args else None
    if not (node.target is operator.getitem and type(node.args[1]) is int):
        return False
    if getattr(source, "op", None) == "call_module" and str(
        getattr(source, "target", "")
    ).startswith("scan"):
        return 0 <= node.args[1] < len(source.args[0])
    return (
        getattr(source, "op", None) == "call_method"
        and source.target == "scan"
        and 0 <= node.args[1] < len(source.args[1])
    )


def sort_component(node):
    """``getitem(sort(dtypes, ...), k)``: value or index output of a bitonic sort."""
    source = node.args[0] if node.args else None
    return (
        node.target is operator.getitem
        and type(node.args[1]) is int
        and getattr(source, "op", None) == "call_method"
        and source.target == "sort"
        and 0 <= node.args[1] < 2
    )


def _is_scan_node(node):
    from torch._inductor import ir

    return isinstance(node, SchedulerNode) and isinstance(
        getattr(getattr(node, "node", None), "data", None), ir.Scan
    )


def _is_split_scan_node(node):
    from torch._inductor import ir

    return isinstance(node, SchedulerNode) and isinstance(
        getattr(getattr(node, "node", None), "data", None), ir.SplitScan
    )


def _is_sort_node(node):
    from torch._inductor import ir

    return isinstance(node, SchedulerNode) and isinstance(
        getattr(getattr(node, "node", None), "data", None), ir.Sort
    )


# Integer and bool value dtypes, (signed, width), from the compiler's table.
INTEGERS = {
    dtypes.BY_NAME[name].torch_dtype: v for name, v in descriptor.INTEGERS.items()
}
VALUES = (*FLOATS, *INTEGERS)
# Tensor storage admitted in float-accumulated reduction kernels (excludes FP8).
REDUCTION_STORAGE = (
    *FLOATS,
    torch.bool,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)
# Tensor storage the generated kernels read and write.
STORAGE = (*REDUCTION_STORAGE, *FP8)
# Complex tensors are handled by Inductor's ATen fallbacks, never generated
# CubeCL kernels (4z8.24). Admitted at backend selection so regions whose
# complex inputs only feed extern ops compile; pre-fusion still refuses any
# generated SchedulerNode that reads or writes complex storage.
EXTERN_INPUT_DTYPES = (torch.complex32, torch.complex64, torch.complex128)
COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge")
NUMBERS = (*FLOATS, *(t for t in INTEGERS if t != torch.bool))
# Value-op typing: op -> (operand dtypes, result dtype or "same" for the
# operands' promoted dtype, reason when an operand is outside them). Admission
# is separate: OPS plus each path's extra_ops. An admitted op without a row
# types as float arithmetic.
ARITHMETIC = (FLOATS, "same", "integer/bool arithmetic unsupported; indices only")
OP_RULES = {
    **dict.fromkeys(
        (
            "sin",
            "cos",
            "tan",
            "tanh",
            "sinh",
            "cosh",
            "asin",
            "acos",
            "atan",
            "atan2",
            "asinh",
            "acosh",
            "atanh",
            "exp",
            "exp2",
            "expm1",
            "log",
            "log2",
            "log10",
            "log1p",
            "sigmoid",
            "erf",
            "erfc",
            "erfinv",
            "lgamma",
            "pow",
            "hypot",
            "sqrt",
            "rsqrt",
            "reciprocal",
            "truediv",
        ),
        ARITHMETIC,
    ),
    # Integers wrap modulo 2**width, as eager CUDA and Triton.
    # Inductor's small-reduction unroller also emits add/mul on bool (OR/AND),
    # which codegen lowers to bitwise_or / bitwise_and.
    **dict.fromkeys(("add", "mul"), (VALUES, "same", "unsupported add/mul operand")),
    **dict.fromkeys(("neg", "sub"), (NUMBERS, "same", "bool sub/neg unsupported")),
    # Float abs clears the sign bit; signed integer abs wraps at the minimum.
    "abs": (NUMBERS, "same", "bool abs unsupported"),
    # Explicit rounding, whatever the contraction and division policy: fma
    # rounds once, mul_rn is never contracted, div_rn is IEEE division.
    **dict.fromkeys(
        ("fma", "mul_rn", "div_rn"),
        (FLOATS, "same", "fma/mul_rn/div_rn operands must be floating"),
    ),
    # Decomposed by CubeCLOps (mul, maximum), so typed here but never
    # descriptor ops.
    **dict.fromkeys(
        ("square", "relu"), (NUMBERS, "same", "bool square/relu unsupported")
    ),
    **dict.fromkeys(
        ("maximum", "minimum"), (VALUES, "same", "unsupported extrema operands")
    ),
    "fmaximum": (FLOATS, "same", "fmaximum operands must be floating"),
    **dict.fromkeys(
        ("bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not"),
        (tuple(INTEGERS), "same", "bitwise operands must be integer or bool values"),
    ),
    # Integer quotients; float floor division is Inductor's div_rn and floor.
    **dict.fromkeys(
        ("truncdiv", "floordiv"),
        (
            tuple(t for t in INTEGERS if t != torch.bool),
            "same",
            "integer division operands must be integers",
        ),
    ),
    # C remainder (mod), and Python's (remainder) as eager: exact CUDA fmod
    # for floats, plus the divisor when the signs differ.
    **dict.fromkeys(
        ("mod", "remainder"), (NUMBERS, "same", "bool mod/remainder unsupported")
    ),
    "fmod": (
        FLOATS,
        "same",
        "integer/bool fmod unsupported; Inductor emits mod for integers",
    ),
    "int_truediv": (
        tuple(t for t in INTEGERS if t != torch.bool),
        torch.float32,
        "int_truediv operands must be integers",
    ),
    # Out-of-range amounts follow eager: 0, or the sign fill shifting right.
    **dict.fromkeys(
        ("bitwise_left_shift", "bitwise_right_shift"),
        (
            tuple(t for t in INTEGERS if t != torch.bool),
            "same",
            "shift operands must be integer values",
        ),
    ),
    # Inductor converts the aten logical ops' operands to bool.
    **dict.fromkeys(
        ("logical_and", "logical_or", "logical_xor"),
        ((torch.bool,), "same", "logical operands must be bool"),
    ),
    "logical_not": (VALUES, torch.bool, "unsupported logical_not operand"),
    "isnan": (FLOATS, torch.bool, "isnan requires a floating operand"),
    "isinf": (FLOATS, torch.bool, "isinf requires a floating operand"),
    # Sign and exponent ops, decomposed by CubeCLOps into bit-level integer
    # ops over the float's own format (typed here, never descriptor ops).
    "sign": (NUMBERS, "same", "bool sign unsupported"),
    # x as is; Inductor's lowering of sign over bool.
    "identity": (VALUES, "same", "unsupported identity operand"),
    "signbit": (NUMBERS, torch.bool, "bool signbit unsupported"),
    **dict.fromkeys(
        ("copysign", "nextafter"),
        (FLOATS, "same", "copysign/nextafter operands must be floating"),
    ),
    # A float and an integer exponent; Inductor lowers other operands to pow.
    "ldexp": (NUMBERS, "same", "bool ldexp unsupported"),
    # (mantissa, exponent): typed per component by frexp_component.
    "frexp": (FLOATS, "same", "frexp requires a floating operand"),
    # Integral values; integer operands are already integral (CubeCLOps returns
    # them unchanged, as eager).
    **dict.fromkeys(
        ("floor", "ceil", "trunc", "round"),
        (NUMBERS, "same", "bool floor/ceil/trunc/round unsupported"),
    ),
    **dict.fromkeys(
        COMPARISONS,
        (
            VALUES,
            torch.bool,
            "comparison operands require floating, integer or bool values",
        ),
    ),
}
# Inductor op names emitted as one descriptor op: the logical forms on bool and
# the operator spellings Inductor's lowerings use (``ops.and_`` for masks).
ALIASES = {
    "logical_and": "bitwise_and",
    "logical_or": "bitwise_or",
    "logical_xor": "bitwise_xor",
    "and_": "bitwise_and",
    "or_": "bitwise_or",
    "xor": "bitwise_xor",
    "lshift": "bitwise_left_shift",
    "rshift": "bitwise_right_shift",
}
OP_RULES.update({a: OP_RULES[t] for a, t in ALIASES.items() if a not in OP_RULES})
# Ops with their own typing in node_reasons: memory, conversions, selection, regions.
# Ops whose result dtype is their third argument.
# Rounding to an integer dtype: the rounding op, then the cast (CubeCLOps).
ROUND_TO_INT = ("floor_to_int", "ceil_to_int", "trunc_to_int", "round_to_int")
FP8_CONVERTIBLE = ("constant", "to_dtype", "to_dtype_bitcast")
CONVERSIONS = (
    *FP8_CONVERTIBLE,
    "index_expr",
    "value_expr",
    *ROUND_TO_INT,
)
STRUCTURAL = (
    *CONVERSIONS,
    "load",
    "store",
    "where",
    "masked",
    "bucketize",
    "reduction",
    "store_reduction",
)
OPS = frozenset((*STRUCTURAL, *OP_RULES))
RNG_OPS = frozenset(("load_seed", "rand", "randn", "rand_eager", "randint64"))


@dataclass(frozen=True)
class Path:
    """What a node may contain on one generation path: the limits of the
    kernel kind it becomes. The paths differ only here."""

    # Ops admitted beyond OPS.
    extra_ops: tuple = ()
    # Tensor-derived indices (set_indirect subblocks).
    indirect: bool = False
    # atomic_add stores.
    atomic: bool = False
    # Admitted tensor storage dtypes for this path.
    storage: tuple = STORAGE
    # Whether transient or stored FP8 values are admitted on this path.
    allow_fp8: bool = True
    # A node writes one buffer; the rest of the kernel's buffers may be inputs.
    max_inputs: int = MAX_BUFFERS - 1


PATHS = {
    "rng": Path(extra_ops=("rand", "randn", "randint64", "load_seed")),
    "indirect": Path(indirect=True, atomic=True),
    "indirect_reduction": Path(
        indirect=True, atomic=False, storage=REDUCTION_STORAGE, allow_fp8=False
    ),
    "reduction": Path(storage=REDUCTION_STORAGE, allow_fp8=False),
    "scan": Path(
        extra_ops=("scan",),
        indirect=True,
        atomic=False,
        storage=VALUES,
        allow_fp8=False,
    ),
    "sort": Path(
        extra_ops=("sort",),
        indirect=True,
        atomic=False,
        storage=VALUES,
        allow_fp8=False,
    ),
    "pointwise": Path(),
}


def cpu_scalar(x):
    """Dynamo's 0-d CPU float64 tensor for a lifted Python float (dynamic=True)."""
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "cpu"
        and x.ndim == 0
        and x.dtype == torch.float64
    )


def scalar_input(name):
    """A graph buffer that GPU kernels read as a float64 runtime scalar value."""
    return V.graph.is_unspec_arg(name) and V.graph.get_dtype(name) == torch.float64


CUDA_INPUTS = "CUDA tensor inputs required"


def input_reasons(
    inputs, storage_dtypes, extern_dtypes=EXTERN_INPUT_DTYPES, *, allow_cpu=False
):
    """Why the region's inputs are outside the backend's contract, in check order."""
    # Lifted float scalars become kernel scalar values, not tensor arguments.
    tensors = [x for x in inputs if isinstance(x, torch.Tensor) and not cpu_scalar(x)]
    if allow_cpu:
        if any(x.device.type not in ("cuda", "cpu") for x in tensors):
            yield "CUDA or CPU tensor inputs required"
            return
        cuda_tensors = [x for x in tensors if x.device.type == "cuda"]
    else:
        if not tensors or any(x.device.type != "cuda" for x in tensors):
            yield CUDA_INPUTS
            return
        cuda_tensors = tensors
    if any(not isinstance(x, (torch.Tensor, torch.SymInt, int)) for x in inputs):
        yield "only tensor and integer shape/stride arguments supported"
    allowed_dtypes = (*storage_dtypes, *extern_dtypes)
    if bad := sorted(
        {str(x.dtype) for x in cuda_tensors if x.dtype not in allowed_dtypes}
    ):
        yield (
            f"storage dtype {', '.join(bad)} unsupported ("
            + "/".join(str(t).removeprefix("torch.") for t in storage_dtypes)
            + " only)"
        )
    if any(x.layout != torch.strided or x.ndim > MAX_RANK for x in cuda_tensors):
        yield f"direct strided rank 0..{MAX_RANK} inputs required"
    # SymInt comparisons deliberately retain nonnegative-stride guards.
    if any(
        s.is_negative is True if isinstance(s, sympy.Expr) else s < 0
        for x in cuda_tensors
        if x.layout == torch.strided
        for s in x.stride()
    ):
        yield "negative strides unsupported"


def check_inputs(
    inputs,
    *,
    storage_dtypes=STORAGE,
    extern_dtypes=EXTERN_INPUT_DTYPES,
    allow_cpu=False,
):
    reasons = rejections.scan(
        input_reasons(inputs, storage_dtypes, extern_dtypes, allow_cpu=allow_cpu)
    )
    TRACE.append(
        {
            "event": "capability",
            "boundary": "backend_selection",
            "decision": "reject" if reasons else "accept",
            "reason": reasons[0] if reasons else None,
        }
    )
    if reasons:
        # Without CUDA tensors there is no CubeCL graph to scan further.
        rejections.reject(
            *("CubeCL unsupported input contract: " + r for r in reasons),
            stop=CUDA_INPUTS in reasons,
        )


def check_graph(gm, inputs, *, allow_cpu=False):
    """Backend selection: the graph's inputs and RNG ordering contract."""
    if diagnostics.tracing():
        TRACE.append(
            {
                "event": "input_contract",
                "inputs": [
                    {
                        "type": type(x).__name__,
                        "device": str(getattr(x, "device", None)),
                        "dtype": str(getattr(x, "dtype", None)),
                        "shape": str(getattr(x, "shape", None)),
                    }
                    for x in inputs
                ],
                "graph": str(gm.graph),
            }
        )
    if config.align_random_eager or config.numerics == "strict":
        msg = "unsupported RNG alignment/exact ordering contract"
        if rejections.recording():
            rejections.reject(msg)
        else:
            raise UnsupportedPolicyContract(msg)
    check_inputs(inputs, allow_cpu=allow_cpu)


ATOMIC_ADD_SM80_DTYPES = (
    torch.float32,
    torch.float64,
    torch.float16,
    torch.int32,
    torch.int64,
)


def atomic_add_supported(dtype, device=None):
    """Return True iff ``atomic_add`` on ``dtype`` is supported on ``device``."""
    if dtype in ATOMIC_ADD_SM80_DTYPES:
        return True
    if (
        dtype == torch.bfloat16
        and device is not None
        and getattr(device, "type", None) == "cuda"
    ):
        return torch.cuda.get_device_capability(device) >= (9, 0)
    return False


def _real_buffer_name(name, node=None):
    """Resolve Inductor MutationOutput / IndexPutFallback aliases to physical buffer names."""
    sched = getattr(node, "scheduler", None) or getattr(V.graph, "scheduler", None)
    mut = getattr(sched, "mutation_real_name", None) or {}
    seen = set()
    while name in mut and name not in seen:
        seen.add(name)
        name = mut[name]
    return name


def _node_has_atomic_add(node):
    if not isinstance(node, SchedulerNode):
        return False
    if not isinstance(node, SchedulerNode) or node.is_template():
        return False
    return any(
        op.op == "call_method"
        and op.target == "store"
        and len(op.args) >= 4
        and op.args[-1] == "atomic_add"
        for block in (node._body.root_block, *node._body.subblocks.values())
        for op in block.graph.nodes
    )


def call_methods(node):
    if not isinstance(node, SchedulerNode) or node.is_template():
        return set()
    return {
        x.target
        for block in (node._body.root_block, *node._body.subblocks.values())
        for x in block.graph.nodes
        if x.op == "call_method"
    }


def bounds_requested(op):
    """``(lower, upper)`` of a ``check_bounds`` call, positional or keyword."""
    args = op.args[3:5]
    return (
        op.kwargs.get("lower", args[0] if args else True),
        op.kwargs.get("upper", args[1] if len(args) > 1 else True),
    )


def node_reason(node):
    """The first reason ``node`` cannot be generated, or None."""
    return next(node_reasons(node), None)


def node_reasons(node):
    """Every reason ``node`` cannot be generated, the first being the fail-fast one."""
    if not isinstance(node, SchedulerNode):
        return
    device = node.get_device() if getattr(node, "node", None) is not None else None
    if device is not None and device.type == "cpu":
        # CPU scheduler nodes are lowered by Inductor's CPU backend, not CubeCL.
        return
    if node.is_template():
        from cubecl_torch.inductor.templates import is_cubecl_template_node

        if not is_cubecl_template_node(node):
            yield "templates unsupported"
        return
    has_atomic = _node_has_atomic_add(node)
    if _is_scan_node(node):
        if has_atomic or (call_methods(node) & RNG_OPS):
            yield "atomic_add or RNG inside scan unsupported"
            return
        yield from scan_reasons(node)
    elif _is_sort_node(node):
        if has_atomic or (call_methods(node) & RNG_OPS):
            yield "atomic_add or RNG inside sort unsupported"
            return
        yield from sort_reasons(node)
    elif call_methods(node) & RNG_OPS:
        if has_atomic:
            yield "atomic_add inside RNG unsupported"
            return
        yield from rng_reasons(node)
    elif node._body.indirect_vars or has_atomic:
        yield from indirect_reasons(node)
    elif node.is_reduction():
        yield from reduction_reasons(node)
    else:
        yield from body_reasons(node, PATHS["pointwise"])


def rng_reasons(node):
    if node.is_reduction() or node._body.subblocks:
        yield "RNG in reduction/lazy subblock unsupported"
        return
    # This lowering explicitly asks for i32 counters; it does not prove a
    # global fits-in-i32 property for us. Add a normal ShapeEnv guard here.
    extent = sympy.prod(node.get_ranges()[0])
    if not V.graph.sizevars.guard_or_false(sympy.Le(extent, (1 << 31) - 1)):
        yield "unsupported RNG physical extent: signed-i32 logical counter domain"
    try:
        yield from body_reasons(node, PATHS["rng"])
    except UnsupportedCubeCL as e:
        yield str(e)


def indirect_reasons(node):
    for expr in node._body.indexing_exprs.values():
        if any(
            set(node._body.indirect_vars) & term.free_symbols
            for term in expr.atoms(sympy.Function)
        ):
            yield "unsupported indirect quotient/modulo/function addressing"
            break
    for subblock_name in node._body.subblocks:
        if not str(subblock_name).startswith("masked_subblock"):
            yield f"indirect subblock {subblock_name} unsupported"
            return
    atomic = _node_has_atomic_add(node)
    if node.is_reduction():
        if atomic:
            yield "atomic_add inside reduction unsupported"
            return
        indirect_syms = set(node._body.indirect_vars)
        if indirect_syms and any(
            getattr(d, "index", None) is not None
            and (sympy.sympify(d.index).free_symbols & indirect_syms)
            for d in node.read_writes.writes
        ):
            yield "indirect store inside reduction unsupported"
            return
        found = False
        for reason in body_reasons(node, PATHS["indirect_reduction"]):
            found = True
            yield reason
        if not found:
            extent = sympy.sympify(sympy.prod(node.get_ranges()[1]))
            if extent.is_number and extent > 1048576:
                yield "unsupported physical reduction extent > 1048576; split plan not implemented"
                return
            V.graph.sizevars.check_leq(extent, 1048576)
        return
    for d in node.read_writes.writes:
        if hasattr(d, "name"):
            real = _real_buffer_name(d.name, node)
            if V.graph.get_dtype(real) not in STORAGE:
                yield f"indirect write storage dtype {V.graph.get_dtype(real)} unsupported"
                break
    if atomic:
        writes = list(node.read_writes.writes)
        if len(writes) != 1 or not hasattr(writes[0], "name"):
            yield "unsupported atomic destination dependency"
        elif torch.are_deterministic_algorithms_enabled() or not atomic_add_supported(
            V.graph.get_dtype(_real_buffer_name(writes[0].name, node)),
            node.get_device(),
        ):
            yield "unsupported atomic dtype or deterministic-mode incompatibility"
    yield from body_reasons(node, PATHS["indirect"])


def _validate_scan_combine_fn(dtypes, combine_fn):
    """Dry-run ``combine_fn`` under a pure-op admission proxy, refusing impure ops."""
    from torch._inductor.ops_handler import DefaultHandler
    from torch._inductor.virtualized import OpsValue

    forbidden_ops = frozenset(
        {
            "load",
            "store",
            "store_reduction",
            "atomic_add",
            "rand",
            "randn",
            "rand_eager",
            "randint64",
            "load_seed",
            "bucketize",
            "indirect_indexing",
            "reduction",
            "scan",
            "sort",
            "masked",
            "index_expr",
            "device_assert_async",
            "check_bounds",
        }
    )

    class _ProbeVal:
        def __init__(self, dt):
            self.dtype = dt

    class _PureCombineProxy(DefaultHandler):
        def _default(self, name, args, kwargs):
            if name in forbidden_ops or name not in OPS:
                raise UnsupportedCubeCL(
                    f"impure or unsupported op {name!r} inside scan combine_fn"
                )
            unwrapped = [a.value if isinstance(a, OpsValue) else a for a in args]
            if name == "constant":
                return _ProbeVal(unwrapped[1])
            if name in CONVERSIONS:
                dst = unwrapped[1]
                if dst not in VALUES:
                    raise UnsupportedCubeCL(
                        f"unsupported dtype {dst} inside scan combine_fn"
                    )
                return _ProbeVal(dst)
            if name == "where":
                t1 = unwrapped[1].dtype if isinstance(unwrapped[1], _ProbeVal) else None
                t2 = unwrapped[2].dtype if isinstance(unwrapped[2], _ProbeVal) else None
                if t1 is not None and t2 is not None:
                    return _ProbeVal(torch.promote_types(t1, t2))
                if t1 is not None or t2 is not None:
                    return _ProbeVal(t1 if t1 is not None else t2)
                raise UnsupportedCubeCL("untyped where inside scan combine_fn")
            if name in COMPARISONS or name in (
                "isnan",
                "isinf",
                "logical_and",
                "logical_or",
                "logical_not",
            ):
                return _ProbeVal(torch.bool)
            dts = [u.dtype for u in unwrapped if isinstance(u, _ProbeVal)]
            if not dts:
                raise UnsupportedCubeCL(f"untyped op {name!r} inside scan combine_fn")
            out_dt = dts[0]
            for dt in dts[1:]:
                out_dt = torch.promote_types(out_dt, dt)
            return _ProbeVal(out_dt)

    upcast = bool(config.triton.codegen_upcast_to_fp32)
    probe_dts = tuple(
        torch.float32 if (upcast and dt in (torch.float16, torch.bfloat16)) else dt
        for dt in dtypes
    )
    lhs = tuple(OpsValue(_ProbeVal(dt)) for dt in probe_dts)
    rhs = tuple(OpsValue(_ProbeVal(dt)) for dt in probe_dts)
    with V.set_ops_handler(_PureCombineProxy()):
        out = combine_fn(lhs, rhs)
    if not isinstance(out, (tuple, list)) or len(out) != len(dtypes):
        raise UnsupportedCubeCL("scan combine_fn output tuple length mismatch")


def scan_reasons(node):
    ir_node = node.node.data
    dtypes = tuple(ir_node.dtypes)
    if not (1 <= len(dtypes) <= 4):
        yield f"scan tuple arity {len(dtypes)} outside supported range 1..=4"
        return
    if _is_split_scan_node(node) and len(dtypes) != 1:
        yield f"SplitScan requires tuple arity 1, got {len(dtypes)}"
        return
    if isinstance(node, SchedulerNode):
        _, reductions = node.get_ranges()
        if len(reductions) != 1:
            yield f"scan requires 1 reduction dimension, got {len(reductions)}"
            return
    for dt in dtypes:
        if dt not in VALUES:
            yield f"unsupported scan dtype {dt}"
            return
    for subblock_name, subblock in node._body.subblocks.items():
        if not str(subblock_name).startswith("masked_subblock"):
            yield f"scan subblock {subblock_name} unsupported"
            return
        for op in subblock.graph.nodes:
            if (op.op == "call_method" and op.target == "scan") or (
                op.op == "call_module" and str(op.target).startswith("scan")
            ):
                yield "ops.scan inside ops.masked is unsupported"
                return
    indirect_syms = set(node._body.indirect_vars)
    if indirect_syms and any(
        getattr(d, "index", None) is not None
        and (sympy.sympify(d.index).free_symbols & indirect_syms)
        for d in node.read_writes.writes
    ):
        yield "indirect store inside scan unsupported"
        return
    yield from body_reasons(node, PATHS["scan"])


def _max_supported_sort_extent(device, val_dt, idx_dt):
    """Return the largest power-of-two sort extent ``<= 16384`` fitting ``device``'s
    opt-in shared-memory budget for ``(val_dt, idx_dt)``, matching
    ``cubek_sort::select_blueprint``."""
    val_words = (val_dt.itemsize + 3) // 4
    idx_words = (idx_dt.itemsize + 3) // 4
    props = torch.cuda.get_device_properties(device)
    plane_dim = getattr(props, "warp_size", 32) or 32
    budget = (
        getattr(
            props,
            "shared_memory_per_block_optin",
            props.shared_memory_per_block,
        )
        or props.shared_memory_per_block
    )
    max_p = min(16384, 4 * plane_dim)
    p = max_p * 2
    while p <= 16384:
        req_bytes = p * (val_words * 4 + idx_words * 4) + ((p + 3) // 4 * 4)
        if req_bytes <= budget:
            max_p = p
            p *= 2
        else:
            break
    return max_p, budget, val_words, idx_words, plane_dim


def _sort_shared_memory_reason(node, val_dt, idx_dt, extent_expr, *, allow_guard=False):
    """Check persistent cubek-sort extent and shared-memory budget at admission time.

    For symbolic extents, installs a resource-aware upper-bound ShapeEnv guard
    ``extent_expr <= max_p`` (when ``allow_guard=True`` and all other admission
    checks succeeded) so dynamic transitions past the hardware/dtype shared-memory
    limit trigger clean Dynamo recompilation/fallback rather than a runtime
    ``BridgeError``.
    """
    max_p, budget, val_words, idx_words, plane_dim = _max_supported_sort_extent(
        node.get_device(), val_dt, idx_dt
    )
    if extent_expr.is_number:
        extent_i = int(extent_expr)
        if extent_i > 16384:
            return f"sort extent {extent_i} exceeds persistent maximum 16384"
        padded = 1 if extent_i <= 1 else (1 << (extent_i - 1).bit_length())
        if padded > 16384:
            return f"sort padded extent {padded} exceeds persistent maximum 16384"
        if padded > 4 * plane_dim:
            req_bytes = padded * (val_words * 4 + idx_words * 4) + (
                (padded + 3) // 4 * 4
            )
            if req_bytes > budget:
                return (
                    f"sort extent {extent_i} (padded {padded}) requires "
                    f"{req_bytes}B shared memory > {budget}B"
                )
        return None
    if V.graph.sizevars.statically_known_gt(extent_expr, max_p):
        return (
            f"sort extent statically exceeds hardware/dtype shared-memory "
            f"maximum {max_p} (budget {budget}B)"
        )
    if V.graph.sizevars.statically_known_leq(extent_expr, max_p):
        return None
    if allow_guard and not V.graph.sizevars.guard_or_false(
        sympy.Le(extent_expr, max_p)
    ):
        return (
            f"sort extent {extent_expr} exceeds or cannot be guarded within "
            f"hardware/dtype shared-memory maximum {max_p} (budget {budget}B)"
        )
    return None


def sort_reasons(node):
    ir_node = node.node.data
    dtypes_t = tuple(ir_node.dtypes)
    if len(dtypes_t) != 2:
        yield f"sort requires (value, index) arity 2, got {len(dtypes_t)}"
        return
    val_dt, idx_dt = dtypes_t
    if val_dt not in VALUES:
        yield f"unsupported sort value dtype {val_dt}"
        return
    if idx_dt not in INTEGERS or idx_dt == torch.bool:
        yield f"unsupported sort index dtype {idx_dt}"
        return
    if isinstance(node, SchedulerNode):
        _, reductions = node.get_ranges()
    else:
        reductions = tuple(getattr(ir_node, "sort_ranges", ()))
    if len(reductions) != 1:
        yield f"sort requires 1 reduction dimension, got {len(reductions)}"
        return
    extent_expr = sympy.sympify(reductions[0])
    if (
        smem_reason := _sort_shared_memory_reason(
            node, val_dt, idx_dt, extent_expr, allow_guard=False
        )
    ) is not None:
        yield smem_reason
        return
    for subblock_name, subblock in node._body.subblocks.items():
        if not str(subblock_name).startswith("masked_subblock"):
            yield f"sort subblock {subblock_name} unsupported"
            return
        for op in subblock.graph.nodes:
            if op.op == "call_method" and op.target == "sort":
                yield "ops.sort inside ops.masked is unsupported"
                return
    indirect_syms = set(node._body.indirect_vars)
    if indirect_syms and any(
        getattr(d, "index", None) is not None
        and (sympy.sympify(d.index).free_symbols & indirect_syms)
        for d in node.read_writes.writes
    ):
        yield "indirect store inside sort unsupported"
        return
    had_body_reason = False
    for reason in body_reasons(node, PATHS["sort"]):
        had_body_reason = True
        yield reason
    if not had_body_reason:
        if (
            guard_reason := _sort_shared_memory_reason(
                node, val_dt, idx_dt, extent_expr, allow_guard=True
            )
        ) is not None:
            yield guard_reason


def reduction_reasons(node):
    found = False
    for reason in body_reasons(node, PATHS["reduction"]):
        found = True
        yield reason
    if not found and isinstance(node, SchedulerNode) and node.is_reduction():
        extent = sympy.sympify(sympy.prod(node.get_ranges()[1]))
        if extent.is_number and extent > 1048576:
            yield "unsupported physical reduction extent > 1048576; split plan not implemented"
            return
        # A guard, so only for a node that is otherwise admitted.
        V.graph.sizevars.check_leq(extent, 1048576)


def body_reasons(n, path):
    """The checks every path shares: ranges, indexing, operations and their types,
    and buffer layouts. Checks after a failure run only where the failure leaves
    them meaningful."""
    if not isinstance(n, SchedulerNode):
        return
    if n.is_template():
        yield "templates unsupported"
        return
    if n._body.indirect_vars and not path.indirect:
        # Index checks below would only restate this.
        yield "indirect tensor-derived indexing unsupported"
        return
    ranges, reductions = n.get_ranges()
    if len(ranges) > MAX_RANK:
        yield f"pointwise rank 0..{MAX_RANK} required"
    if len(reductions) > MAX_RANK:
        yield f"reduction rank 0..{MAX_RANK} required"
    body = n._body
    reads = {
        _real_buffer_name(d.name, n)
        for d in n.read_writes.reads
        if hasattr(d, "name") and not scalar_input(d.name)
    }
    writes = {
        _real_buffer_name(d.name, n) for d in n.read_writes.writes if hasattr(d, "name")
    }
    if len(reads | writes) > MAX_BUFFERS:
        yield f"more than {path.max_inputs} direct inputs per kernel unsupported"
    if len(writes) != 1:
        yield "one output per node required"
    variables = {v: i for i, v in enumerate(body.iter_vars)}
    forbidden = (
        frozenset(body.iter_vars)
        | frozenset(getattr(body, "reduce_vars", ()))
        | frozenset(body.indirect_vars)
    )
    body_lifter = make_admission_positive_lifter(forbidden)
    value_only_names = _value_only_index_names(body)
    for name, expr in body.indexing_exprs.items():
        try:
            if name in value_only_names:
                validate_value_expr(
                    expr,
                    lambda s: variables.get(s, 0),
                    lift_positive_divisor=body_lifter,
                    forbidden_symbols=forbidden,
                )
            else:
                encode(
                    expr,
                    lambda s: variables.get(s, 0),
                    lift_positive_divisor=body_lifter,
                )
        except UnsupportedCubeCL as error:
            yield str(error)
    for expr in [
        *ranges,
        *reductions,
        sympy.prod(ranges),
        sympy.prod(reductions),
    ]:
        try:
            encode(
                expr,
                lambda s: variables.get(s, 0),
                lift_positive_divisor=body_lifter,
            )
        except UnsupportedCubeCL as error:
            yield str(error)
    admitted = OPS | frozenset(path.extra_ops)
    allowed_fp8_values = (*VALUES, *FP8) if path.allow_fp8 else VALUES

    def check_operation(op):
        if op.op == "call_method":
            if op.target == "check_bounds":
                # A direct index Inductor could not prove in range. Unrequested
                # bounds emit nothing, as in Triton; requested ones would need a
                # device assertion (the indirect op checks its own bounds).
                if any(bounds_requested(op)):
                    return "check_bounds with requested bounds unsupported"
                return None
            if op.target not in admitted:
                return f"semantic operation {op.target} unsupported"
            if op.target in CONVERSIONS:
                allowed_targets = (
                    allowed_fp8_values if op.target in FP8_CONVERTIBLE else VALUES
                )
                if op.args[2] not in allowed_targets:
                    return f"dtype for {op.target} unsupported: {op.args[2]}"
            if op.target == "reduction" and not reduction_supported(
                op.args[1], op.args[2], op.args[3]
            ):
                return f"unsupported reduction {op.args[3]} over {op.args[2]} -> {op.args[1]}"
            if (
                op.target == "store"
                and op.args[-1] is not None
                and not (path.atomic and op.args[-1] == "atomic_add")
            ):
                return "atomic/mutation store mode unsupported"
        elif op.op == "call_module":
            if (
                op.target != "get_index"
                and not str(op.target).startswith("masked_subblock")
                and not (path.indirect and str(op.target).startswith("set_indirect"))
                and not ("scan" in path.extra_ops and str(op.target).startswith("scan"))
            ):
                return f"operation subblock {op.target} unsupported"
        elif op.op == "call_function" and (
            welford_component(op)
            or online_softmax_component(op)
            or arg_component(op)
            or frexp_component(op)
            or scan_component(op)
            or sort_component(op)
        ):
            pass
        elif op.op not in ("placeholder", "output", "get_attr"):
            return f"operation graph {op.op} unsupported"

    types = {}
    found = []
    # Types are inferred until the first failure; after it only the
    # per-operation checks run, since later types would be unknown.
    typing = True

    def block_type(block):
        nonlocal typing
        for operation in block.graph.nodes:
            if reason := check_operation(operation):
                found.append(reason)
                typing = False
            if operation.op == "call_module" and str(operation.target).startswith(
                "masked_subblock"
            ):
                subblock = block_type(body.subblocks[operation.target])
                if typing:
                    types[operation] = subblock
            elif typing:
                try:
                    result = operation_result(operation)
                except UnsupportedCubeCL as error:
                    found.append(str(error))
                    typing = False
                else:
                    if operation.op == "output":
                        return result
            if found and not rejections.recording():
                return None
        return None

    def operation_result(operation):
        if operation.op == "call_method":
            target = operation.target
            if target == "load_seed":
                if V.graph.get_dtype(operation.args[1]) != torch.int64:
                    raise UnsupportedCubeCL("unsupported RNG seed storage")
                types[operation] = torch.int64
            elif target in ("rand", "randn"):
                if (
                    types.get(operation.args[1]) != torch.int64
                    or types.get(operation.args[2]) != torch.int32
                ):
                    raise UnsupportedCubeCL("unsupported RNG operands")
                types[operation] = torch.float32
            elif target == "randint64":
                if (
                    len(operation.args) < 5
                    or types.get(operation.args[1]) != torch.int64
                    or types.get(operation.args[2]) != torch.int32
                    or types.get(operation.args[3]) != torch.int64
                    or types.get(operation.args[4]) != torch.int64
                ):
                    raise UnsupportedCubeCL("unsupported RNG operands")
                types[operation] = torch.int64
            elif target == "load":
                types[operation] = V.graph.get_dtype(
                    _real_buffer_name(operation.args[1], n)
                )
            elif target in CONVERSIONS:
                if target == "to_dtype_bitcast" and (
                    operation.args[2].itemsize != operation.args[3].itemsize
                    or torch.bool in operation.args[2:4]
                    or operation.args[3] not in allowed_fp8_values
                    or types.get(operation.args[1]) not in allowed_fp8_values
                    or types.get(operation.args[1]) == torch.bool
                ):
                    raise UnsupportedCubeCL(
                        "to_dtype_bitcast requires equal sizes and non-bool tensor values"
                    )
                if target == "to_dtype":
                    src_ty = types.get(operation.args[1])
                    dst_ty = operation.args[2]
                    if (src_ty == torch.float64 and dst_ty in FP8) or (
                        src_ty in FP8 and dst_ty == torch.float64
                    ):
                        raise UnsupportedCubeCL(
                            f"conversion between float64 and {dst_ty if src_ty == torch.float64 else src_ty} is unsupported"
                        )
                    if src_ty not in allowed_fp8_values:
                        raise UnsupportedCubeCL(
                            f"source dtype for to_dtype unsupported: {src_ty}"
                        )
                if (
                    target in ROUND_TO_INT
                    and types.get(operation.args[1]) not in NUMBERS
                ):
                    raise UnsupportedCubeCL(
                        f"{target} requires a float or integer operand"
                    )
                types[operation] = operation.args[2]
            elif target == "reduction":
                reduction_type = operation.args[3]
                raw_values = operation.args[4]
                if reduction_type in ARG_REDUCTIONS and isinstance(
                    raw_values, (tuple, list)
                ):
                    raise UnsupportedCubeCL(
                        f"unsupported 2-tuple logical-index {reduction_type} reduction"
                    )
                values = (
                    raw_values
                    if isinstance(raw_values, (tuple, list))
                    else (raw_values,)
                )
                if not reduction_supported(
                    operation.args[1],
                    operation.args[2],
                    reduction_type,
                    [types.get(v) for v in values],
                ):
                    raise UnsupportedCubeCL("unsupported reduction input dtype")
                # arg*_with_value stores its value dtype (src_dtype) on the
                # reduction node so arg_component(0) reads value dtype while
                # arg_component(1) always types as int64.
                types[operation] = (
                    operation.args[2]
                    if reduction_type in ARG_WITH_VALUE
                    else operation.args[1]
                )
            elif target == "where":
                if types.get(operation.args[1]) != torch.bool:
                    raise UnsupportedCubeCL("where requires bool predicate")
                lhs_ty = types.get(operation.args[2])
                rhs_ty = types.get(operation.args[3])
                if lhs_ty in FP8 or rhs_ty in FP8:
                    if not path.allow_fp8:
                        raise UnsupportedCubeCL(
                            f"FP8 where operand unsupported in reduction ({lhs_ty}, {rhs_ty})"
                        )
                    if lhs_ty != rhs_ty:
                        raise UnsupportedCubeCL(
                            f"where over FP8 requires matching dtypes ({lhs_ty}, {rhs_ty})"
                        )
                    types[operation] = lhs_ty
                elif lhs_ty not in VALUES or rhs_ty not in VALUES:
                    raise UnsupportedCubeCL(
                        f"unsupported where operand dtype ({lhs_ty}, {rhs_ty})"
                    )
                else:
                    types[operation] = torch.promote_types(lhs_ty, rhs_ty)
            elif target == "identity":
                src_ty = types.get(operation.args[1])
                if src_ty not in allowed_fp8_values:
                    raise UnsupportedCubeCL(
                        f"unsupported identity operand (identity over {src_ty})"
                    )
                types[operation] = src_ty
            elif target == "scan":
                dtypes = tuple(operation.args[1])
                combine_fn = operation.args[2]
                values = operation.args[3]
                if not (1 <= len(dtypes) <= 4):
                    raise UnsupportedCubeCL(
                        f"scan tuple arity {len(dtypes)} outside supported range 1..=4"
                    )
                if not isinstance(values, (tuple, list)) or len(values) != len(dtypes):
                    raise UnsupportedCubeCL("scan values tuple length mismatch")
                for dt, v in zip(dtypes, values, strict=True):
                    if dt not in VALUES:
                        raise UnsupportedCubeCL(f"unsupported scan dtype {dt}")
                    if types.get(v) not in VALUES:
                        raise UnsupportedCubeCL(
                            f"unsupported scan input dtype {types.get(v)}"
                        )
                _validate_scan_combine_fn(dtypes, combine_fn)
                types[operation] = dtypes
            elif target == "sort":
                dtypes_t = tuple(operation.args[1])
                values = operation.args[2]
                if (
                    len(dtypes_t) != 2
                    or not isinstance(values, (tuple, list))
                    or len(values) != 2
                ):
                    raise UnsupportedCubeCL(
                        "sort requires (value, index) pair of length 2"
                    )
                val_dt, idx_dt = dtypes_t
                if val_dt not in VALUES or types.get(values[0]) not in VALUES:
                    raise UnsupportedCubeCL(f"unsupported sort value dtype {val_dt}")
                if (
                    idx_dt not in INTEGERS
                    or idx_dt == torch.bool
                    or types.get(values[1]) not in INTEGERS
                    or types.get(values[1]) == torch.bool
                ):
                    raise UnsupportedCubeCL(f"unsupported sort index dtype {idx_dt}")
                types[operation] = dtypes_t
            elif target == "bucketize":
                val_ty = types.get(operation.args[1])
                boundaries = operation.args[2]
                b_indices = operation.args[3]
                indexing_dtype = operation.args[4]
                sorter = (
                    operation.args[6]
                    if len(operation.args) > 6
                    else operation.kwargs.get("sorter")
                )
                s_indices = (
                    operation.args[7]
                    if len(operation.args) > 7
                    else operation.kwargs.get("sorter_indices")
                )
                if indexing_dtype not in (torch.int32, torch.int64):
                    raise UnsupportedCubeCL(
                        f"bucketize indexing_dtype unsupported: {indexing_dtype}"
                    )
                if val_ty not in VALUES:
                    raise UnsupportedCubeCL(
                        f"bucketize values dtype unsupported: {val_ty}"
                    )
                if not isinstance(boundaries, tuple) or len(boundaries) != 4:
                    raise UnsupportedCubeCL("bucketize boundaries descriptor malformed")
                b_name, b_size, b_stor, b_stride = boundaries
                b_real = _real_buffer_name(b_name, n)
                b_ty = V.graph.get_dtype(b_real)
                if b_ty not in VALUES:
                    raise UnsupportedCubeCL(
                        f"bucketize boundaries dtype unsupported: {b_ty}"
                    )
                if not isinstance(b_indices, (int, sympy.Integer)):
                    bi_ty = types.get(b_indices)
                    if bi_ty not in INTEGERS or bi_ty == torch.bool:
                        raise UnsupportedCubeCL(
                            f"bucketize boundary_indices dtype unsupported: {bi_ty}"
                        )

                def _resolve_idx_expr(arg):
                    if (
                        hasattr(arg, "op")
                        and arg.op == "call_module"
                        and arg.target == "get_index"
                    ):
                        return sympy.sympify(body.indexing_exprs[arg.args[0]])
                    return sympy.sympify(arg)

                b_size_expr = _resolve_idx_expr(b_size)
                b_stor_expr = _resolve_idx_expr(b_stor)
                b_stride_expr = _resolve_idx_expr(b_stride)
                if (
                    indexing_dtype == torch.int32
                    and V.graph.sizevars.statically_known_gt(b_size_expr, (1 << 31) - 1)
                ):
                    raise UnsupportedCubeCL(
                        "bucketize boundaries_size exceeds int32 output range"
                    )
                for expr in (b_size_expr, b_stor_expr, b_stride_expr):
                    encode(
                        expr,
                        lambda s: variables.get(s, 0),
                        lift_positive_divisor=body_lifter,
                    )
                if sorter is not None:
                    if not isinstance(sorter, tuple) or len(sorter) != 2:
                        raise UnsupportedCubeCL("bucketize sorter descriptor malformed")
                    s_name, s_stride = sorter
                    s_real = _real_buffer_name(s_name, n)
                    s_ty = V.graph.get_dtype(s_real)
                    if s_ty not in INTEGERS or s_ty == torch.bool:
                        raise UnsupportedCubeCL(
                            f"bucketize sorter dtype unsupported: {s_ty}"
                        )
                    if not isinstance(s_indices, (int, sympy.Integer)):
                        si_ty = types.get(s_indices)
                        if si_ty not in INTEGERS or si_ty == torch.bool:
                            raise UnsupportedCubeCL(
                                f"bucketize sorter_indices dtype unsupported: {si_ty}"
                            )
                    s_stor = sympy.sympify(
                        V.graph.get_buffer(s_real).get_layout().storage_size()
                    )
                    s_stride_expr = _resolve_idx_expr(s_stride)
                    for expr in (s_stor, s_stride_expr):
                        encode(
                            expr,
                            lambda s: variables.get(s, 0),
                            lift_positive_divisor=body_lifter,
                        )
                types[operation] = indexing_dtype
            elif target not in ("store", "store_reduction", "check_bounds"):
                allowed, result, reason = OP_RULES.get(target, ARITHMETIC)
                operands = [types.get(a) for a in operation.args[1:]]
                if bad := [t for t in operands if t not in allowed]:
                    raise UnsupportedCubeCL(
                        f"{reason} ({target} over {', '.join(str(t) for t in bad)})"
                    )
                types[operation] = (
                    functools.reduce(torch.promote_types, operands)
                    if result == "same"
                    else result
                )
        elif operation.op == "call_module" and str(operation.target).startswith("scan"):
            dtypes = tuple(operation.args[0])
            values = operation.args[1]
            if not (1 <= len(dtypes) <= 4):
                raise UnsupportedCubeCL(
                    f"scan tuple arity {len(dtypes)} outside supported range 1..=4"
                )
            if not isinstance(values, (tuple, list)) or len(values) != len(dtypes):
                raise UnsupportedCubeCL("scan values tuple length mismatch")
            for dt, v in zip(dtypes, values, strict=True):
                if dt not in VALUES:
                    raise UnsupportedCubeCL(f"unsupported scan dtype {dt}")
                if types.get(v) not in VALUES:
                    raise UnsupportedCubeCL(
                        f"unsupported scan input dtype {types.get(v)}"
                    )
            shim = body.submodules.get(operation.target)
            combine_fn = (
                shim.clone.keywords.get("combine_fn")
                if shim is not None and hasattr(shim, "clone")
                else None
            )
            if combine_fn is None:
                raise UnsupportedCubeCL("scan shim missing combine_fn")
            _validate_scan_combine_fn(dtypes, combine_fn)
            types[operation] = dtypes
        elif operation.op == "call_function" and frexp_component(operation):
            source, index = operation.args
            types[operation] = types.get(source) if index == 0 else torch.int32
        elif operation.op == "call_function" and scan_component(operation):
            source, index = operation.args
            scan_dts = types.get(source)
            types[operation] = scan_dts[index]
        elif operation.op == "call_function" and sort_component(operation):
            source, index = operation.args
            sort_dts = types.get(source)
            types[operation] = sort_dts[index]
        elif operation.op == "call_function" and arg_component(operation):
            source, index = operation.args
            types[operation] = types.get(source) if index == 0 else torch.int64
        elif operation.op == "call_function":
            # A Welford (mean, m2, weight) or online_softmax_reduce (max, sum)
            # component: inherits the reduction dtype (float32 or float64).
            source = operation.args[0] if operation.args else None
            types[operation] = types.get(source, torch.float32)
        elif operation.op == "output":
            return types.get(operation.args[0])
        return None

    block_type(body.root_block)
    yield from found
    for dep in n.read_writes.reads | n.read_writes.writes:
        if not hasattr(dep, "name"):
            continue
        if V.graph.is_unspec_arg(dep.name):
            if dep in n.read_writes.writes:
                yield "writes to 0-d CPU scalar buffers unsupported"
            elif not scalar_input(dep.name):
                yield "0-d CPU scalar inputs other than float64 unsupported"
            continue
        real_name = _real_buffer_name(dep.name, n)
        b = V.graph.get_buffer(real_name)
        l = b.get_layout()
        if b.get_dtype() not in path.storage:
            yield f"tensor storage dtype {b.get_dtype()} unsupported"
        if len(l.size) > MAX_RANK or any(
            s.is_negative is True for s in map(sympy.sympify, l.stride)
        ):
            yield "layout/stride unsupported"
            continue
        layout_lifter = make_admission_positive_lifter()
        for expr in [*l.size, *l.stride, l.offset]:
            try:
                encode(expr, lambda symbol: 0, lift_positive_divisor=layout_lifter)
            except UnsupportedCubeCL as error:
                yield "layout/index expression unsupported: " + str(error)
                break
    if any(
        op.target in ("reduction", "store", "store_reduction")
        for block in body.subblocks.values()
        for op in block.graph.nodes
        if op.op == "call_method"
    ):
        yield "masked reduction/effect unsupported; barriers require uniform physical phases"


def pre_fusion(nodes):
    if diagnostics.tracing():
        TRACE.append(
            {
                "event": "capability_graph",
                "is_backward": bool(getattr(V.graph, "is_backward", False)),
                "nodes": [n.get_name() for n in nodes],
            }
        )
    rejected = False
    for n in nodes:
        reasons = rejections.scan(node_reasons(n))
        reason = reasons[0] if reasons else None
        if diagnostics.tracing():
            TRACE.append(
                {
                    "event": "capability",
                    "boundary": "pre_fusion",
                    "node": n.get_name(),
                    "scheduler_type": type(n).__name__,
                    "ir_type": type(n.node).__name__,
                    "is_reduction": isinstance(n, SchedulerNode) and n.is_reduction(),
                    "semantic_ops": [
                        str(op.target)
                        for op in n._body.root_block.graph.nodes
                        if op.op == "call_method"
                    ]
                    if isinstance(n, SchedulerNode) and not n.is_template()
                    else [],
                    "decision": "reject" if reason else "accept",
                    "reason": reason,
                    "operation_graph": str(n._body.root_block.graph)
                    if isinstance(n, SchedulerNode) and not n.is_template()
                    else None,
                    "dependencies": str(n.read_writes),
                    "execution_path": "cubecl_generated"
                    if isinstance(n, SchedulerNode)
                    else "extern",
                    "kernel": getattr(n.node, "python_kernel_name", None),
                    "target": str(getattr(n.node, "op_overload", None)),
                }
            )
        if reasons:
            rejected = True
            rejections.reject(
                *("CubeCL unsupported before fusion: " + r for r in reasons)
            )
    if rejected:
        # Record mode: every node was scanned; rejected nodes are not scheduled.
        raise rejections.Stop("graph rejected before fusion")
    return nodes


def _node_uses_fp8(node):
    """Whether ``node`` touches an FP8 storage buffer or transient FP8 SSA op."""
    if not isinstance(node, SchedulerNode) or node.is_template():
        return False
    for dep in node.read_writes.reads | node.read_writes.writes:
        if (
            hasattr(dep, "name")
            and not V.graph.is_unspec_arg(dep.name)
            and V.graph.get_dtype(_real_buffer_name(dep.name, node)) in FP8
        ):
            return True
    for block in (node._body.root_block, *node._body.subblocks.values()):
        for op in block.graph.nodes:
            if op.op == "call_method" and op.target in FP8_CONVERTIBLE:
                if any(arg in FP8 for arg in (*op.args[2:], *op.kwargs.values())):
                    return True
    return False


def fusion_allowed(a, b):
    if a.is_template() or b.is_template():
        from cubecl_torch.inductor.templates import can_fuse_template_epilogue

        # Only vertical epilogue fusion (template producer -> pointwise consumer)
        # is supported; prologue fusion and template-template fusion are refused.
        ok = (
            a.is_template() and not b.is_template() and can_fuse_template_epilogue(a, b)
        )
        TRACE.append(
            {
                "event": "capability",
                "boundary": "fusion",
                "decision": "accept" if ok else "reject",
                "nodes": [a.get_name(), b.get_name()],
                "reason": None if ok else "unsupported template fusion",
            }
        )
        return ok
    nodes = [*a.get_nodes(), *b.get_nodes()]
    scan_nodes = [n for n in nodes if _is_scan_node(n)]
    sort_nodes = [n for n in nodes if _is_sort_node(n)]
    if sort_nodes:
        # Sort may fuse with sibling multi-output sort nodes and same-extent
        # pointwise prologues/epilogues (e.g., int16->int64 index cast), while
        # refusing scans, reductions, atomics, RNG, bucketize, indirect stores,
        # or distinct sorts.
        sort_reason = None
        for n in nodes:
            if not isinstance(n, SchedulerNode):
                sort_reason = "extern fusion with sort unsupported"
                break
            methods = call_methods(n)
            if _node_has_atomic_add(n) or (methods & RNG_OPS) or "bucketize" in methods:
                sort_reason = "atomic/RNG/bucketize fusion with sort unsupported"
                break
            if _is_scan_node(n) or (n.is_reduction() and not _is_sort_node(n)):
                sort_reason = "scan/reduction fusion with sort unsupported"
                break
            indirect_syms = set(n._body.indirect_vars)
            if indirect_syms and any(
                getattr(d, "index", None) is not None
                and (sympy.sympify(d.index).free_symbols & indirect_syms)
                for d in n.read_writes.writes
            ):
                sort_reason = "indirect store fusion with sort unsupported"
                break
        if sort_reason is None:
            ref = sort_nodes[0].node.data
            for sn in sort_nodes[1:]:
                cur = sn.node.data
                if (
                    type(cur) is not type(ref)
                    or cur.dtypes != ref.dtypes
                    or cur.inner_fns != ref.inner_fns
                    or cur.size != ref.size
                    or cur.ranges != ref.ranges
                    or cur.sort_ranges != ref.sort_ranges
                    or cur.stable != ref.stable
                    or cur.descending != ref.descending
                ):
                    sort_reason = "multiple distinct sorts in one kernel unsupported"
                    break
        if sort_reason is None:
            outer, extent = sort_nodes[0].group[1]
            for n in nodes:
                if n.group[1] not in ((outer, extent), (outer * extent, 1)):
                    sort_reason = "unsupported sort fusion iteration domain"
                    break
        if sort_reason is None:
            for n in nodes:
                if (r := node_reason(n)) is not None:
                    sort_reason = r
                    break
                if _node_uses_fp8(n):
                    sort_reason = "FP8 unsupported inside sort kernel"
                    break
                for d in n.read_writes.reads | n.read_writes.writes:
                    if hasattr(d, "name") and not V.graph.is_unspec_arg(d.name):
                        dt = V.graph.get_dtype(_real_buffer_name(d.name, n))
                        if dt not in VALUES:
                            sort_reason = (
                                f"tensor storage dtype {dt} unsupported in sort kernel"
                            )
                            break
                if sort_reason is not None:
                    break
        if sort_reason is not None:
            TRACE.append(
                {
                    "event": "capability",
                    "boundary": "fusion",
                    "decision": "reject",
                    "nodes": [a.get_name(), b.get_name()],
                    "reason": sort_reason,
                }
            )
            return False
    elif scan_nodes:
        # Scan / SplitScan may fuse with sibling multi-output scan nodes and
        # same-extent pointwise prologues/epilogues (including read-only
        # indirect loads such as masked_scatter's _unsafe_masked_index), while
        # refusing reductions, atomics, RNG, bucketize, indirect stores, or
        # distinct scan operations.
        scan_reason = None
        for n in nodes:
            if not isinstance(n, SchedulerNode):
                scan_reason = "extern fusion with scan unsupported"
                break
            methods = call_methods(n)
            if _node_has_atomic_add(n) or (methods & RNG_OPS) or "bucketize" in methods:
                scan_reason = "atomic/RNG/bucketize fusion with scan unsupported"
                break
            if n.is_reduction() and not _is_scan_node(n):
                scan_reason = "reduction fusion with scan unsupported"
                break
            indirect_syms = set(n._body.indirect_vars)
            if indirect_syms and any(
                getattr(d, "index", None) is not None
                and (sympy.sympify(d.index).free_symbols & indirect_syms)
                for d in n.read_writes.writes
            ):
                scan_reason = "indirect store fusion with scan unsupported"
                break
        if scan_reason is None:
            ref = scan_nodes[0].node.data
            for sn in scan_nodes[1:]:
                cur = sn.node.data
                if (
                    type(cur) is not type(ref)
                    or cur.dtypes != ref.dtypes
                    or cur.combine_fn is not ref.combine_fn
                    or cur.inner_fns != ref.inner_fns
                    or cur.size != ref.size
                    or cur.ranges != ref.ranges
                    or cur.scan_ranges != ref.scan_ranges
                ):
                    scan_reason = "multiple distinct scans in one kernel unsupported"
                    break
        if scan_reason is None:
            outer, extent = scan_nodes[0].group[1]
            for n in nodes:
                if n.group[1] not in ((outer, extent), (outer * extent, 1)):
                    scan_reason = "unsupported scan fusion iteration domain"
                    break
        if scan_reason is None:
            for n in nodes:
                if (r := node_reason(n)) is not None:
                    scan_reason = r
                    break
                if _node_uses_fp8(n):
                    scan_reason = "FP8 unsupported inside scan kernel"
                    break
                for d in n.read_writes.reads | n.read_writes.writes:
                    if hasattr(d, "name") and not V.graph.is_unspec_arg(d.name):
                        dt = V.graph.get_dtype(_real_buffer_name(d.name, n))
                        if dt not in VALUES:
                            scan_reason = (
                                f"tensor storage dtype {dt} unsupported in scan kernel"
                            )
                            break
                if scan_reason is not None:
                    break
        if scan_reason is not None:
            TRACE.append(
                {
                    "event": "capability",
                    "boundary": "fusion",
                    "decision": "reject",
                    "nodes": [a.get_name(), b.get_name()],
                    "reason": scan_reason,
                }
            )
            return False
    # Indirect/atomic nodes never fuse until separate effect-safe proof exists.
    elif any(
        isinstance(n, SchedulerNode)
        and (n._body.indirect_vars or _node_has_atomic_add(n))
        for n in nodes
    ):
        TRACE.append(
            {
                "event": "capability",
                "boundary": "fusion",
                "decision": "reject",
                "nodes": [a.get_name(), b.get_name()],
                "reason": "indirect/atomic fusion requires separate effect-safe proof",
            }
        )
        return False
    # Pure pointwise RNG nodes may fuse with same-domain pure pointwise nodes
    # (eliminating materialized f32 RNG intermediates for casts, normal, dropout)
    # while keeping reductions, masked subblocks, and cross-domain fusions refused.
    if any(isinstance(n, SchedulerNode) and (call_methods(n) & RNG_OPS) for n in nodes):
        if (
            any(
                not isinstance(n, SchedulerNode)
                or n.is_reduction()
                or n._body.subblocks
                for n in nodes
            )
            or len({n.group for n in nodes}) != 1
        ):
            TRACE.append(
                {
                    "event": "capability",
                    "boundary": "fusion",
                    "decision": "reject",
                    "nodes": [a.get_name(), b.get_name()],
                    "reason": "RNG fusion requires same-domain unmasked pointwise nodes",
                }
            )
            return False
    reason = next((r for n in nodes if (r := node_reason(n))), None)
    if reason is None and any(n.is_reduction() for n in nodes):
        # The fused kernel is a reduction kernel: its buffer limits hold for every node.
        storage = PATHS["reduction"].storage
        reason = next(
            (
                f"tensor storage dtype {dtype} unsupported in reduction kernels"
                for n in nodes
                for d in n.read_writes.reads | n.read_writes.writes
                if hasattr(d, "name") and not V.graph.is_unspec_arg(d.name)
                if (dtype := V.graph.get_dtype(_real_buffer_name(d.name, n)))
                not in storage
            ),
            None,
        )
        if reason is None and any(_node_uses_fp8(n) for n in nodes):
            reason = "transient FP8 values unsupported in reduction kernels"
    if any(not isinstance(n, SchedulerNode) for n in nodes):
        reason = "extern fusion unsupported"
    sched = (
        getattr(a, "scheduler", None)
        or getattr(b, "scheduler", None)
        or getattr(V.graph, "scheduler", None)
    )
    mut = getattr(sched, "mutation_real_name", None) or {}
    writes = {
        _real_buffer_name(d.name, n)
        for n in nodes
        for d in n.read_writes.writes
        if hasattr(d, "name")
    }
    mutated_reals = {
        _real_buffer_name(d.name, n)
        for n in nodes
        for d in n.read_writes.writes
        if hasattr(d, "name") and d.name in mut
    }
    reads = {
        _real_buffer_name(d.name, n)
        for n in nodes
        for d in n.read_writes.reads
        if hasattr(d, "name") and not scalar_input(d.name)
    }
    members = {n.get_name() for n in nodes} | {a.get_name(), b.get_name()}
    graph_outputs = {_real_buffer_name(o, a) for o in V.graph.get_output_names()}
    outputs = (writes - reads) | (writes & graph_outputs) | mutated_reals
    for n in nodes:
        for buffer in n.get_outputs():
            if any(
                not u.is_weak and u.node.get_name() not in members for u in buffer.users
            ):
                bname = buffer.get_name()
                outputs.add(_real_buffer_name(bname, n))
    # Buffers read externally include read-only inputs and read_write outputs,
    # excluding purely fused internal temporaries (writes - outputs).
    external_reads = reads - (writes - outputs)
    # Several external outputs share one kernel (multi-output-kernels). Indirect
    # and atomic nodes never fuse above; same-domain unmasked pointwise RNG
    # nodes may fuse with pointwise consumers.
    if reason is None and not outputs:
        reason = "at least one external output required"
    if reason is None and not external_reads:
        reason = "at least one external input required"
    if reason is None and len(external_reads | outputs) > MAX_BUFFERS:
        reason = f"more than {MAX_BUFFERS} buffers per kernel unsupported"
    reductions = {n.group[1] for n in nodes if n.is_reduction()}
    if reason is None and len(reductions) > 1:
        reason = "different reduction domains require separate physical schedules"
    if (
        reason is None
        and sum(
            op.target == "reduction"
            for n in nodes
            if isinstance(n, SchedulerNode)
            for op in n._body.root_block.graph.nodes
            if op.op == "call_method"
        )
        > 4
    ):
        reason = "one to four reductions per cooperative schedule required"
    if reason is None and reductions:
        outer, extent = next(iter(reductions))
        if any(
            n.group[1] not in ((outer, extent), (outer, 1), (outer * extent, 1))
            for n in nodes
        ):
            reason = "unsupported reduction fusion iteration domain"
    elif reason is None and a.group != b.group:
        reason = "equal logical pointwise ranges required"
    TRACE.append(
        {
            "event": "capability",
            "boundary": "fusion",
            "nodes": [a.get_name(), b.get_name()],
            "decision": "reject" if reason else "accept",
            "reason": reason,
        }
    )
    return reason is None
