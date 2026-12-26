"""Target-neutral direct signed-i64 index trees; no tensor-derived indices."""

import sympy
from torch.utils._sympy.functions import FloorDiv, Identity, ModularIndexing
from torch.utils._sympy.functions import Max as TorchMax
from torch.utils._sympy.functions import Min as TorchMin

from cubecl_torch.compiler.descriptor import MAX_RANK
from cubecl_torch.compiler.errors import UnsupportedCubeCL

MAX_TYPES = (sympy.Max, TorchMax)
MIN_TYPES = (sympy.Min, TorchMin)
LIMIT = (1 << 63) - 1


def is_positive_domain(expr, linear=None):
    """Mirror ``native/src/semantic/validate.rs:positive_index`` on SymPy trees.

    Rust's descriptor validator only accepts divisors structurally proven
    positive from positive constants, positive int64 scalar slots,
    sums/products/powers thereof, ``Max`` with any positive operand, and
    ``Min`` with all positive operands. Rejecting expressions outside that
    structural domain here (when no positive-divisor lifter is provided) raises
    ``UnsupportedCubeCL`` instead of a physical-compiler error.
    """
    expr = sympy.sympify(expr)
    if expr == linear:
        return False
    if isinstance(expr, sympy.Integer):
        return int(expr) > 0
    if isinstance(expr, sympy.Symbol):
        return expr.is_positive is True
    if isinstance(expr, sympy.Pow):
        base, exponent = expr.args
        if not isinstance(exponent, sympy.Integer) or not 0 <= exponent <= MAX_RANK:
            return False
        return int(exponent) == 0 or is_positive_domain(base, linear)
    if isinstance(expr, Identity):
        return is_positive_domain(expr.args[0], linear)
    if isinstance(expr, (sympy.Add, sympy.Mul)):
        return bool(expr.args) and all(is_positive_domain(a, linear) for a in expr.args)
    if isinstance(expr, MAX_TYPES):
        return len(expr.args) >= 2 and any(
            is_positive_domain(a, linear) for a in expr.args
        )
    if isinstance(expr, MIN_TYPES):
        return len(expr.args) >= 2 and all(
            is_positive_domain(a, linear) for a in expr.args
        )
    return False


def _encode_divisor(
    divisor, parent_expr, label, symbols, linear, lift_positive_divisor
):
    if is_positive_domain(divisor, linear):
        return encode(
            divisor,
            symbols,
            linear,
            lift_positive_divisor=lift_positive_divisor,
        )
    if lift_positive_divisor is not None and (
        linear is None or linear not in sympy.sympify(divisor).free_symbols
    ):
        lifted = lift_positive_divisor(divisor)
        if lifted is not None:
            return lifted
    raise UnsupportedCubeCL(f"index {label} must be provably positive: {parent_expr}")


def encode(expr, symbols, linear=None, *, lift_positive_divisor=None):
    expr = sympy.sympify(expr)
    if expr == linear:
        return {"op": "linear"}
    if isinstance(expr, sympy.Integer):
        value = int(expr)
        if not -LIMIT <= value <= LIMIT:
            raise UnsupportedCubeCL("index constant outside bounded signed i64")
        return {"op": "constant", "value": value}
    if isinstance(expr, sympy.Symbol):
        return {"op": "scalar", "slot": symbols(expr)}
    if isinstance(expr, sympy.Pow):
        base, exponent = expr.args
        # Repeated dimensions are canonicalized by SymPy (e.g. B*B -> B**2), so
        # the exponent is bounded by the rank.
        if not isinstance(exponent, sympy.Integer) or not 0 <= exponent <= MAX_RANK:
            raise UnsupportedCubeCL(f"unsupported index power: {expr}")
        if exponent == 0:
            return {"op": "constant", "value": 1}
        if exponent == 1:
            return encode(
                base,
                symbols,
                linear,
                lift_positive_divisor=lift_positive_divisor,
            )
        return {
            "op": "mul",
            "args": [
                encode(
                    base,
                    symbols,
                    linear,
                    lift_positive_divisor=lift_positive_divisor,
                )
                for _ in range(int(exponent))
            ],
        }
    if isinstance(expr, Identity):
        return encode(
            expr.args[0],
            symbols,
            linear,
            lift_positive_divisor=lift_positive_divisor,
        )
    if isinstance(expr, ModularIndexing):
        a, b, c = expr.args
        return {
            "op": "mod",
            "args": [
                encode(
                    FloorDiv(a, b),
                    symbols,
                    linear,
                    lift_positive_divisor=lift_positive_divisor,
                ),
                _encode_divisor(
                    c, expr, "modulus", symbols, linear, lift_positive_divisor
                ),
            ],
        }
    kinds = {
        sympy.Add: "add",
        sympy.Mul: "mul",
        FloorDiv: "floor_div",
        sympy.Mod: "mod",
        sympy.Max: "max",
        TorchMax: "max",
        sympy.Min: "min",
        TorchMin: "min",
    }
    kind = next((v for t, v in kinds.items() if isinstance(expr, t)), None)
    if kind:
        args = list(expr.args)
        if len(args) < 2:
            raise UnsupportedCubeCL(
                f"unsupported direct index expression: {expr} ({type(expr).__name__})"
            )
        if kind in ("floor_div", "mod"):
            return {
                "op": kind,
                "args": [
                    encode(
                        args[0],
                        symbols,
                        linear,
                        lift_positive_divisor=lift_positive_divisor,
                    ),
                    _encode_divisor(
                        args[1], expr, "divisor", symbols, linear, lift_positive_divisor
                    ),
                ],
            }
        return {
            "op": kind,
            "args": [
                encode(
                    a,
                    symbols,
                    linear,
                    lift_positive_divisor=lift_positive_divisor,
                )
                for a in args
            ],
        }
    raise UnsupportedCubeCL(
        f"unsupported direct index expression: {expr} ({type(expr).__name__})"
    )


def evaluate(tree, scalars, linear=0):
    op = tree["op"]
    if op == "constant":
        result = tree["value"]
    elif op == "linear":
        result = linear
    elif op == "scalar":
        result = scalars[tree["slot"]]
    else:
        args = [evaluate(a, scalars, linear) for a in tree["args"]]
        if op == "add":
            result = sum(args)
        elif op == "mul":
            result = __import__("math").prod(args)
        elif op == "floor_div":
            result = args[0] // args[1]
        elif op == "mod":
            result = args[0] % args[1]
        elif op == "max":
            if len(args) < 2:
                raise ValueError("max index expression requires at least 2 operands")
            result = max(args)
        elif op == "min":
            if len(args) < 2:
                raise ValueError("min index expression requires at least 2 operands")
            result = min(args)
        else:
            raise ValueError(op)
    if not -LIMIT <= result <= LIMIT:
        raise ValueError("signed index arithmetic overflow")
    return result
