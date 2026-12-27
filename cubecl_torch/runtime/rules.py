"""Integer rules over launch scalars: the runtime's only expression language.

A rule is a JSON tree evaluated with exact signed-i64 arithmetic:

- ``{"op": "constant", "value": int}`` and ``{"op": "scalar", "slot": int}``;
- ``add``, ``mul``, ``floor_div``, ``mod``, ``max``, ``min``, ``abs``, and
  ``where`` (over typed boolean predicates ``bool_constant``, ``lt``, ``le``,
  ``gt``, ``ge``, ``eq``, ``ne``, ``not``, ``and``, ``or``) over ``"args"``;
- ``{"op": "table", "args": [...], "entries": [[[key...], value], ...]}``, a
  finite lookup that fails for keys outside the table.

Producers translate their own expressions into rules; the runtime never sees
descriptors.
"""

LIMIT = (1 << 63) - 1


class RuleDomainError(ValueError):
    """A rule was evaluated outside its domain: table miss, zero divisor, overflow."""


def constant(value):
    return {"op": "constant", "value": value}


def scalar(slot):
    return {"op": "scalar", "slot": slot}


def ceil_div(rule, divisor):
    return {
        "op": "floor_div",
        "args": [
            {"op": "add", "args": [rule, constant(divisor - 1)]},
            constant(divisor),
        ],
    }


def _evaluate_predicate(tree, scalars):
    op = tree["op"]
    if op == "bool_constant":
        val = tree.get("value")
        if type(val) is not bool:
            raise ValueError("bool_constant rule requires a bool value")
        return val
    args = tree.get("args")
    if not isinstance(args, list):
        raise TypeError(f"predicate rule {op!r} requires args")
    if op in ("lt", "le", "gt", "ge", "eq", "ne"):
        if len(args) != 2:
            raise ValueError(f"{op} predicate rule requires exactly 2 operands")
        a = evaluate(args[0], scalars)
        b = evaluate(args[1], scalars)
        if op == "lt":
            return a < b
        if op == "le":
            return a <= b
        if op == "gt":
            return a > b
        if op == "ge":
            return a >= b
        if op == "eq":
            return a == b
        return a != b
    if op == "not":
        if len(args) != 1:
            raise ValueError("not predicate rule requires exactly 1 operand")
        return not _evaluate_predicate(args[0], scalars)
    if op in ("and", "or"):
        if len(args) < 2:
            raise ValueError(f"{op} predicate rule requires at least 2 operands")
        vals = [_evaluate_predicate(a, scalars) for a in args]
        return all(vals) if op == "and" else any(vals)
    raise ValueError(f"unknown predicate rule op {op!r}")


def evaluate(tree, scalars):
    op = tree["op"]
    if op == "constant":
        result = tree["value"]
        if type(result) is not int:
            raise ValueError("constant rule requires an integer value")
    elif op == "scalar":
        # A launch input, range-checked at validation; float slots hold raw
        # IEEE bits (i64::MIN is -0.0). Arithmetic results are checked below.
        return scalars[tree["slot"]]
    elif op == "table":
        key = [evaluate(a, scalars) for a in tree["args"]]
        for entry, value in tree["entries"]:
            if entry == key:
                result = value
                break
        else:
            raise RuleDomainError(f"table rule has no entry for {key}")
    elif op == "where":
        raw_args = tree["args"]
        if len(raw_args) != 3:
            raise ValueError("where rule requires exactly 3 operands")
        cond = _evaluate_predicate(raw_args[0], scalars)
        then_val = evaluate(raw_args[1], scalars)
        else_val = evaluate(raw_args[2], scalars)
        result = then_val if cond else else_val
    else:
        args = [evaluate(a, scalars) for a in tree["args"]]
        if op == "add":
            result = 0
            for a in args:
                result += a
                if not -LIMIT <= result <= LIMIT:
                    raise RuleDomainError("signed index arithmetic overflow")
        elif op == "mul":
            result = 1
            for a in args:
                result *= a
                if not -LIMIT <= result <= LIMIT:
                    raise RuleDomainError("signed index arithmetic overflow")
        elif op in ("floor_div", "mod"):
            if len(args) != 2:
                raise ValueError(f"{op} rule requires exactly 2 operands")
            if args[1] == 0:
                raise RuleDomainError(f"{op} rule divides by zero")
            result = args[0] // args[1] if op == "floor_div" else args[0] % args[1]
        elif op in ("max", "min"):
            if len(args) < 2:
                raise ValueError(f"{op} rule requires at least 2 operands")
            result = max(args) if op == "max" else min(args)
        elif op == "abs":
            if len(args) != 1:
                raise ValueError("abs rule requires exactly 1 operand")
            result = abs(args[0])
        else:
            raise ValueError(f"unknown rule op {op!r}")
    if not -LIMIT <= result <= LIMIT:
        raise RuleDomainError("signed index arithmetic overflow")
    return result
