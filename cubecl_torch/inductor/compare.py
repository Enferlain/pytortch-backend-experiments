"""Numerical comparison, tolerance policies, and runtime corruption guards for candidate selection."""

import sys

import torch

from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.reduction_policy import (
    SANITY_VERSION,
    qualified_for_runtime,
    sanity_limit,
)
from cubecl_torch.inductor.reduction_policy import (
    VERSION as NUMERICAL_POLICY,
)
from cubecl_torch.inductor.reduction_predicates import (
    direct_arg_value_output,
    direct_exact_reduction_output,
    direct_fp_prod_output,
    direct_online_softmax_max_output,
    direct_online_softmax_sum_output,
    exact_reduction,
    online_softmax_reduction,
    prod_reduction,
    welford_reduction,
    welford_weight_output,
)

EXCLUDED = "runtime_corruption_guard"
EVENTS = kernels.EVENTS

# Ordinary float sums are compared with a scale-aware runtime corruption guard
# (bead 4z8.29): the largest difference from the baseline may reach the
# elementwise tolerance at the output's largest magnitude. It separates summation
# reordering (about 1e-5 of that scale) from gross codegen failures (a dropped or
# doubled term, of the size of a term). It is not a bound on summation error: an
# output made only of cancelling sums keeps max|baseline| near 0. Numerical
# admissibility stays a separate, offline policy (reduction_policy, band tests).
SUM_GUARD_VERSION = "sum-scale-v1"
FP64_REDUCTION_GUARD_VERSION = "fp64-elementwise-v1"
FP_PROD_GUARD_VERSION = "fp-prod-elementwise-v1"
FP_PROD_CONSUMER_GUARD_VERSION = "fp-prod-consumer-v1"
EXACT_CONSUMER_GUARD_VERSION = "exact-combiner-consumer-v1"
ONLINE_SOFTMAX_SUM_GUARD_VERSION = "online-softmax-sum-elementwise-v1"
ONLINE_SOFTMAX_CONSUMER_GUARD_VERSION = "online-softmax-consumer-v1"
# Scoped elementwise binary64 Welford guard: preserves condition-aware
# reassociation on ill-conditioned high-offset rows (e.g. offset/std ~ 1e11)
# while rejecting small-output corruption hidden behind large-magnitude rows.
FP64_WELFORD_RTOL = 1e-5
FP64_WELFORD_ATOL = 1e-9


BITS = {
    torch.float32: torch.int32,
    torch.float64: torch.int64,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
}
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_FP8_DTYPE_NAMES = frozenset({"float8_e4m3fn", "float8_e5m2"})
_EXACT_FP8_STORAGE_OR_CONVERSION_OPS = frozenset(
    {
        "load",
        "store",
        "cast",
        "bitcast",
        "where",
        "masked",
        "constant",
        "index",
        "scalar_value",
    }
)


def _iter_semantic_ops(ops):
    for op in ops:
        yield op
        body = op.get("body")
        if body:
            yield from _iter_semantic_ops(body)


def _exact_fp8_storage_or_conversion_output(semantic):
    """True when an output-projected schema-4 graph touches FP8 and performs
    only exact storage/conversion operations (no subsequent approximate
    floating-point arithmetic), so FP32/FP16/BF16 decoded outputs must be
    compared bit-exactly rather than with loose floating-point tolerances."""
    if not isinstance(semantic, dict) or semantic.get("schema") != 4:
        return False
    ops = list(_iter_semantic_ops(semantic.get("ops", ())))
    if not ops:
        return False
    mentions_fp8 = any(
        op.get("dtype") in _FP8_DTYPE_NAMES
        or op.get("semantic_dtype") in _FP8_DTYPE_NAMES
        for op in ops
    )
    if not mentions_fp8:
        return False
    return all(op.get("op") in _EXACT_FP8_STORAGE_OR_CONVERSION_OPS for op in ops)


def references(node):
    """The values ``node`` reads: string operands in ``args`` lists, and
    ``value`` leaves of indirect index trees, through bodies and indices."""
    if isinstance(node, list):
        return [r for item in node for r in references(item)]
    if not isinstance(node, dict):
        return []
    found = [a for a in node.get("args", ()) if isinstance(a, str)]
    if node.get("op") == "value" and isinstance(node.get("id"), str):
        found.append(node["id"])
    return (
        found
        + [
            r
            for key, item in node.items()
            if key not in ("id", "args")
            for r in references(item)
        ]
        + references([a for a in node.get("args", ()) if not isinstance(a, str)])
    )


def output_semantic(semantic, buffer):
    """``semantic`` cut down to output ``buffer``'s store and what it depends
    on, so each output is compared by the kind of value it holds. A kernel
    with one output is its own projection. An output of a reduction kernel
    that depends on no reduction (a per-element copy) is compared as a
    pointwise value."""
    outputs = [b for b in semantic["buffers"] if b["access"] in ("write", "read_write")]
    if len(outputs) == 1:
        return semantic
    ops = semantic["ops"]
    defined = {op["id"]: op for op in ops if "id" in op}

    def stores_in(region):
        for op in region:
            if op["op"] == "store" and op["buffer"] == buffer:
                yield op
            yield from stores_in(op.get("body", ()))

    stores = list(stores_in(ops))
    needed, pending = set(), references(stores)
    while pending:
        name = pending.pop()
        if name in defined and name not in needed:
            needed.add(name)
            pending += references(defined[name])
    kept = [op for op in ops if op.get("id") in needed or op in stores]
    projected = {**semantic, "ops": kept}
    if semantic["schema"] == 3 and not any(op["op"] == "reduction" for op in kept):
        projected["schema"] = 4
    return projected


# Cap temporary comparison buffers in compare() / sum_guard() / exclusion() so
# large multi-dimensional tensors never blow up VRAM (e.g. nonzero() int64
# coordinate materialization during boolean indexing, bead zf1).
_COMPARE_CHUNK_ELEMS = 4 * 1024 * 1024


def _compare_chunk_elems():
    tuning_mod = sys.modules.get("cubecl_torch.inductor.tuning")
    if tuning_mod is not None:
        return getattr(tuning_mod, "_COMPARE_CHUNK_ELEMS", _COMPARE_CHUNK_ELEMS)
    return _COMPARE_CHUNK_ELEMS


def _iter_chunks(actual, expected, max_elems=None):
    """Yield matching zero-copy views with at most ``max_elems`` elements each."""
    if max_elems is None:
        max_elems = _compare_chunk_elems()
    numel = actual.numel()
    if numel == 0:
        return
    if numel <= max_elems:
        yield actual, expected
        return
    if actual.is_contiguous() and expected.is_contiguous():
        flat_a = actual.view(-1)
        flat_e = expected.view(-1)
        for start in range(0, numel, max_elems):
            end = min(start + max_elems, numel)
            yield flat_a[start:end], flat_e[start:end]
        return
    for dim, size in enumerate(actual.shape):
        if size > 1:
            rest = numel // size
            step = max(1, max_elems // rest)
            for start in range(0, size, step):
                length = min(step, size - start)
                yield from _iter_chunks(
                    actual.narrow(dim, start, length),
                    expected.narrow(dim, start, length),
                    max_elems,
                )
            return


def _max_finite_diff(actual, expected, *, double=True):
    """``(any_finite, max_abs_diff, max_expected_abs)`` without boolean indexing."""
    any_finite = False
    largest = 0.0
    magnitude = 0.0
    is_fp8 = actual.dtype in _FP8_DTYPES
    zero = actual.new_zeros((), dtype=torch.float32) if is_fp8 else actual.new_zeros(())
    for a, e in _iter_chunks(actual, expected):
        if is_fp8:
            a = a.float()
            e = e.float()
        finite = torch.isfinite(a) & torch.isfinite(e)
        if not finite.any():
            continue
        any_finite = True
        af = torch.where(finite, a, zero)
        ef = torch.where(finite, e, zero)
        if double:
            af = af.double()
            ef = ef.double()
        largest = max(largest, (af - ef).abs().max().item())
        magnitude = max(magnitude, ef.abs().max().item())
    return any_finite, largest, magnitude


def _check_elementwise_reduction(
    actual, expected, *, rtol, atol, check_finite_match, label
):
    """Per-element reduction guard (evaluated in binary64) so large-magnitude
    outputs cannot mask corruption in small-magnitude outputs within the same
    tensor."""
    worst_diff = 0.0
    worst_bound = atol
    zero = actual.new_zeros(())
    zero64 = actual.new_zeros((), dtype=torch.float64)
    for a, e in _iter_chunks(actual, expected):
        finite_e = torch.isfinite(e)
        if check_finite_match:
            assert torch.equal(torch.isfinite(a), finite_e)
            finite = finite_e
        else:
            finite = torch.isfinite(a) & finite_e
        if not finite.any():
            continue
        af = torch.where(finite, a, zero).double()
        ef = torch.where(finite, e, zero).double()
        diff = (af - ef).abs()
        bound = atol + rtol * ef.abs()
        exceeded = finite & (diff > bound)
        if exceeded.any():
            ratio = torch.where(exceeded, diff / bound, zero64)
            idx = int(ratio.reshape(-1).argmax().item())
            offending_diff = float(diff.reshape(-1)[idx].item())
            offending_bound = float(bound.reshape(-1)[idx].item())
            raise AssertionError(
                f"{label} candidate exceeded the elementwise corruption guard: "
                f"{offending_diff:.3g} > {offending_bound:.3g}"
            )
        chunk_max = float(diff.max().item())
        if chunk_max >= worst_diff:
            worst_diff = chunk_max
            worst_bound = float(bound.max().item())
    return worst_diff, worst_bound


def _check_f64_reduction(actual, expected, *, rtol, atol, check_finite_match, label):
    """Per-element binary64 reduction guard so large-magnitude outputs cannot
    mask corruption in small-magnitude outputs within the same tensor."""
    return _check_elementwise_reduction(
        actual,
        expected,
        rtol=rtol,
        atol=atol,
        check_finite_match=check_finite_match,
        label=f"float64 {label}",
    )


def _check_fp_prod_reduction(actual, expected, *, rtol, atol):
    """Independent per-element runtime comparison for floating-point ``prod``.

    Never inherits FP32 sum's coarse ``2.0 + 0.01 * magnitude`` guard:
    checks NaN equality, infinity + sign equality, non-NaN sign-bit equality
    (product sign is order-independent), and elementwise relative tolerance on
    finite values.
    """
    worst_diff = 0.0
    worst_bound = atol
    zero = actual.new_zeros(())
    for a, e in _iter_chunks(actual, expected):
        a_nan = torch.isnan(a)
        e_nan = torch.isnan(e)
        assert torch.equal(a_nan, e_nan), "prod candidate NaN class mismatch"
        a_inf = torch.isinf(a)
        e_inf = torch.isinf(e)
        assert torch.equal(a_inf, e_inf), "prod candidate infinity class mismatch"
        non_nan = ~e_nan
        if non_nan.any():
            assert (
                not (non_nan & (torch.signbit(a) != torch.signbit(e))).any().item()
            ), "prod candidate signbit mismatch"
        finite = torch.isfinite(e)
        if not finite.any():
            continue
        af = torch.where(finite, a, zero).double()
        ef = torch.where(finite, e, zero).double()
        diff = (af - ef).abs()
        bound = atol + rtol * ef.abs()
        exceeded = finite & (diff > bound)
        if exceeded.any():
            ratio = torch.where(exceeded, diff / bound, zero.double())
            idx = int(ratio.reshape(-1).argmax().item())
            offending_diff = float(diff.reshape(-1)[idx].item())
            offending_bound = float(bound.reshape(-1)[idx].item())
            raise AssertionError(
                f"prod candidate exceeded the elementwise relative guard: "
                f"{offending_diff:.3g} > {offending_bound:.3g}"
            )
        chunk_max = float(diff.max().item())
        if chunk_max >= worst_diff:
            worst_diff = chunk_max
            worst_bound = float(bound.max().item())
    return worst_diff, worst_bound


def compare(actual, expected, semantic, plan=None):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    dtype = actual.dtype
    if not dtype.is_floating_point:
        for a, e in _iter_chunks(actual, expected):
            assert torch.equal(a, e)
        return
    if dtype in _FP8_DTYPES:
        for a, e in _iter_chunks(actual, expected):
            a_u8 = (a if a.is_contiguous() else a.contiguous()).view(torch.uint8)
            e_u8 = (e if e.is_contiguous() else e.contiguous()).view(torch.uint8)
            assert torch.equal(a_u8, e_u8)
        return
    if _exact_fp8_storage_or_conversion_output(semantic) and dtype in BITS:
        # Exact storage/conversion FP8 decode outputs (e.g. fp8 -> f32/f16/bf16,
        # f32 -> fp8 -> f32) must match bit-for-bit across physical candidates
        # so dropped subnormals (e.g. E5M2 2^-16 in FP16) and NaN sign flips
        # cannot hide behind floating-point tolerances.
        bits_dt = BITS[dtype]
        for a, e in _iter_chunks(actual, expected):
            a_c = a if a.is_contiguous() else a.contiguous()
            e_c = e if e.is_contiguous() else e.contiguous()
            assert torch.equal(a_c.view(bits_dt), e_c.view(bits_dt))
        return
    if (
        direct_exact_reduction_output(semantic)
        or direct_online_softmax_max_output(semantic)
        or welford_weight_output(semantic)
    ):
        # Direct max/min/arg outputs and Welford weights (element counts) are
        # order-independent: a candidate that differs from the baseline beyond
        # NaN payload is a codegen bug, not reassociation. Direct FP32/FP64
        # indexed winning values additionally require exact winning NaN bit
        # encodings (FP16/BF16 retain the known ddu half-NaN limitation).
        # Computed floating consumers of exact combiners fall through below.
        if dtype not in BITS:
            for a, e in _iter_chunks(actual, expected):
                assert torch.equal(a, e)
            return
        exact_nan_bits = dtype in (
            torch.float32,
            torch.float64,
        ) and direct_arg_value_output(semantic)
        for a, e in _iter_chunks(actual, expected):
            a_c = a if a.is_contiguous() else a.contiguous()
            e_c = e if e.is_contiguous() else e.contiguous()
            if exact_nan_bits:
                assert torch.equal(a_c.view(BITS[dtype]), e_c.view(BITS[dtype]))
            else:
                nan = torch.isnan(a_c)
                assert torch.equal(nan, torch.isnan(e_c))
                assert (
                    ((a_c.view(BITS[dtype]) == e_c.view(BITS[dtype])) | nan)
                    .all()
                    .item()
                )
        return
    if direct_fp_prod_output(semantic):
        prod_rtol, prod_atol = prod_tolerances(dtype)
        largest, guard = _check_fp_prod_reduction(
            actual, expected, rtol=prod_rtol, atol=prod_atol
        )
        EVENTS.append(
            {
                "event": "reduction_comparison",
                "policy": NUMERICAL_POLICY,
                "plan": plan.to_dict() if plan is not None else None,
                "finite_max_abs_difference": largest,
                "corruption_guard": FP_PROD_GUARD_VERSION,
                "sanity_limit": guard,
            }
        )
        return
    rtol, atol = tolerances(dtype, semantic)
    if semantic["schema"] == 3 and exact_reduction(semantic):
        # Computed floating consumer of order-independent combiners (e.g.
        # exp(amax(x)), amax(x) + 0.1): do not require bit-exact equality, and
        # do not inherit FP32 sum's coarse 2.0 + 0.01*magnitude guard.
        largest, guard = _check_elementwise_reduction(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            check_finite_match=False,
            label="exact-combiner consumer",
        )
        EVENTS.append(
            {
                "event": "reduction_comparison",
                "policy": NUMERICAL_POLICY,
                "plan": plan.to_dict() if plan is not None else None,
                "finite_max_abs_difference": largest,
                "corruption_guard": EXACT_CONSUMER_GUARD_VERSION,
                "sanity_limit": guard,
            }
        )
    elif direct_online_softmax_sum_output(semantic):
        # Direct non-negative normalization sum from online_softmax_reduce or
        # its persistent fmax + sum(exp(x - vmax)) realization: compare
        # elementwise (zero additive cancellation; never inherits FP32 sum's
        # coarse global-magnitude cancellation guard).
        largest, guard = _check_elementwise_reduction(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            check_finite_match=False,
            label="online-softmax sum",
        )
        EVENTS.append(
            {
                "event": "reduction_comparison",
                "policy": NUMERICAL_POLICY,
                "plan": plan.to_dict() if plan is not None else None,
                "finite_max_abs_difference": largest,
                "corruption_guard": ONLINE_SOFTMAX_SUM_GUARD_VERSION,
                "sanity_limit": guard,
            }
        )
    elif (
        online_softmax_reduction(semantic)
        and not welford_reduction(semantic)
        and not prod_reduction(semantic)
    ):
        # Computed consumers of online_softmax_reduce or its persistent
        # fmax + sum(exp(x - vmax)) realization (softmax, log_softmax,
        # backward gradients): elementwise tolerance without coarse sum guard.
        largest, guard = _check_elementwise_reduction(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            check_finite_match=False,
            label="online-softmax consumer",
        )
        EVENTS.append(
            {
                "event": "reduction_comparison",
                "policy": NUMERICAL_POLICY,
                "plan": plan.to_dict() if plan is not None else None,
                "finite_max_abs_difference": largest,
                "corruption_guard": ONLINE_SOFTMAX_CONSUMER_GUARD_VERSION,
                "sanity_limit": guard,
            }
        )
    elif welford_reduction(semantic) and not prod_reduction(semantic):
        if dtype == torch.float64:
            largest, limit = _check_f64_reduction(
                actual,
                expected,
                rtol=FP64_WELFORD_RTOL,
                atol=FP64_WELFORD_ATOL,
                check_finite_match=True,
                label="Welford",
            )
            EVENTS.append(
                {
                    "event": "reduction_comparison",
                    "policy": NUMERICAL_POLICY,
                    "plan": plan.to_dict() if plan is not None else None,
                    "finite_max_abs_difference": largest,
                    "corruption_guard": FP64_REDUCTION_GUARD_VERSION,
                    "sanity_limit": limit,
                }
            )
            return
        # Legacy FP32 Welford guard (preserved unchanged; not inherited by FP64).
        # Rows holding an infinity are non-finite in every plan, but whether
        # inf or NaN depends on where empty lanes meet it (as in Triton).
        # A coarse corruption guard, not an accuracy oracle: variance of rows
        # with a large mean is ill-conditioned, so correct plans legitimately
        # differ by far more than a sum tolerance (2e-5 relative already at
        # mean 1e3, std 1). Accuracy is qualified by the band test.
        any_finite = False
        largest = 0.0
        scale = 0.0
        zero = actual.new_zeros(())
        for a, e in _iter_chunks(actual, expected):
            finite = torch.isfinite(e)
            assert torch.equal(torch.isfinite(a), finite)
            if not finite.any():
                continue
            any_finite = True
            af = torch.where(finite, a, zero).double()
            ef = torch.where(finite, e, zero).double()
            largest = max(largest, (af - ef).abs().max().item())
            scale = max(scale, ef.abs().max().item())
        if any_finite:
            assert largest <= 0.01 * scale + atol, (
                "Welford candidate exceeded the corruption guard"
            )
        return
    elif semantic["schema"] == 3 and prod_reduction(semantic):
        # Computed consumer of floating-point prod (e.g. prod(x) - 1) or mixed
        # reduction domain (e.g. welford + prod, sum + prod): omit exact signbit
        # matching (rounding near 0 can flip sign after subtraction) and avoid
        # inheriting Welford's 0.01 global scale or qualified_for_runtime's 2.0.
        largest, guard = _check_elementwise_reduction(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            check_finite_match=False,
            label="prod consumer",
        )
        EVENTS.append(
            {
                "event": "reduction_comparison",
                "policy": NUMERICAL_POLICY,
                "plan": plan.to_dict() if plan is not None else None,
                "finite_max_abs_difference": largest,
                "corruption_guard": FP_PROD_CONSUMER_GUARD_VERSION,
                "sanity_limit": guard,
            }
        )
    elif plan is not None and qualified_for_runtime(semantic, plan):
        # Offline-qualified reassociation is not vetoed by the old tree's finite
        # result. These differences are diagnostics, never runtime input tuning.
        _, largest, magnitude = _max_finite_diff(actual, expected, double=False)
        limit = sanity_limit(str(dtype), magnitude)
        assert largest <= limit, "qualified reduction exceeded coarse corruption guard"
        EVENTS.append(
            {
                "event": "reduction_comparison",
                "policy": NUMERICAL_POLICY,
                "plan": plan.to_dict(),
                "finite_max_abs_difference": largest,
                "corruption_guard": SANITY_VERSION,
                "sanity_limit": limit,
            }
        )
    elif semantic["schema"] == 3 and dtype == torch.float64:
        largest, guard = _check_f64_reduction(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            check_finite_match=False,
            label="sum",
        )
        EVENTS.append(
            {
                "event": "reduction_comparison",
                "policy": NUMERICAL_POLICY,
                "plan": plan.to_dict() if plan is not None else None,
                "finite_max_abs_difference": largest,
                "corruption_guard": FP64_REDUCTION_GUARD_VERSION,
                "sanity_limit": guard,
            }
        )
    elif semantic["schema"] == 3 and dtype.is_floating_point:
        # Legacy FP32/FP16/BF16 reduction sum guard (preserved unchanged).
        # Integer and bool outputs stay exact above: no order changes them.
        largest, guard = sum_guard(actual, expected, rtol, atol)
        assert largest <= guard, (
            f"sum candidate exceeded the corruption guard: {largest:.3g} > {guard:.3g}"
        )
        EVENTS.append(
            {
                "event": "reduction_comparison",
                "policy": NUMERICAL_POLICY,
                "plan": plan.to_dict() if plan is not None else None,
                "finite_max_abs_difference": largest,
                "corruption_guard": SUM_GUARD_VERSION,
                "sanity_limit": guard,
            }
        )
    else:
        if actual.numel() <= _compare_chunk_elems():
            torch.testing.assert_close(
                actual, expected, rtol=rtol, atol=atol, equal_nan=True
            )
        else:
            for a, e in _iter_chunks(actual, expected):
                torch.testing.assert_close(a, e, rtol=rtol, atol=atol, equal_nan=True)
    check_zero_sign = semantic["schema"] != 3
    for a, e in _iter_chunks(actual, expected):
        assert torch.equal(torch.isnan(a), torch.isnan(e))
        a_inf = torch.isinf(a)
        assert torch.equal(a_inf, torch.isinf(e))
        if a_inf.any():
            assert not (a_inf & (torch.signbit(a) != torch.signbit(e))).any().item()
        if check_zero_sign:
            finite_zero = (a == 0) & (e == 0)
            if finite_zero.any():
                assert (
                    not (finite_zero & (torch.signbit(a) != torch.signbit(e)))
                    .any()
                    .item()
                )


def tolerances(dtype, semantic):
    """``(rtol, atol)`` of a candidate's comparison with the baseline."""
    if dtype == torch.bfloat16:
        return 0.016, 0.008
    if dtype == torch.float16:
        return 0.002, 0.001
    if dtype == torch.float64:
        return (1e-11, 1e-11) if semantic["schema"] == 3 else (1e-12, 1e-12)
    return (2e-5, 2e-5) if semantic["schema"] == 3 else (2e-6, 2e-6)


def prod_tolerances(dtype):
    """Product-specific ``(rtol, atol)`` for direct floating-point ``prod`` outputs.

    Products have no additive cancellation, so normal magnitudes must be checked
    with relative tolerance rather than inheriting sum's coarse absolute floor
    (which would accept ``+0.0`` against a normal ``1e-8`` product in FP32).
    The absolute floor is scaled to the subnormal rounding quantum
    (``max(4 * smallest_subnormal, tiny * rtol)``), rejecting zeroing of any
    normal nonzero product while tolerating rounding at the underflow floor.
    """
    if dtype == torch.bfloat16:
        rtol = 0.016
    elif dtype == torch.float16:
        rtol = 0.002
    elif dtype == torch.float64:
        rtol = 1e-11
    else:
        rtol = 2e-5
    info = torch.finfo(dtype)
    smallest_subnormal = info.tiny * info.eps
    atol = max(4.0 * smallest_subnormal, info.tiny * rtol)
    return rtol, atol


def sum_guard(actual, expected, rtol, atol):
    """``(largest finite difference, guard)``; the guard is ``atol + rtol *
    max|expected|``, never tighter than the elementwise tolerance it replaces."""
    any_finite, largest, magnitude = _max_finite_diff(actual, expected, double=True)
    if not any_finite:
        return 0.0, atol
    return largest, atol + rtol * magnitude


def _f64_elementwise_worst(actual, expected, *, rtol, atol):
    """Return ``(diff, bound)`` for the element with the largest ``diff / bound``
    ratio across chunks (evaluated in binary64 so subnormal ``atol`` never
    underflows to zero on narrow dtypes)."""
    worst_ratio = -1.0
    worst_diff = 0.0
    worst_bound = atol
    zero = actual.new_zeros(())
    zero64 = actual.new_zeros((), dtype=torch.float64)
    for a, e in _iter_chunks(actual, expected):
        finite = torch.isfinite(a) & torch.isfinite(e)
        if not finite.any():
            continue
        af = torch.where(finite, a, zero).double()
        ef = torch.where(finite, e, zero).double()
        diff = (af - ef).abs()
        bound = atol + rtol * ef.abs()
        ratio = torch.where(finite, diff / bound, zero64)
        idx = int(ratio.reshape(-1).argmax().item())
        r_val = float(ratio.reshape(-1)[idx].item())
        if r_val > worst_ratio:
            worst_ratio = r_val
            worst_diff = float(diff.reshape(-1)[idx].item())
            worst_bound = float(bound.reshape(-1)[idx].item())
    return worst_diff, worst_bound


def exclusion(actual, expected, semantic, error):
    """The selection record of a candidate that failed its comparison."""
    record = {"correctness": False, "excluded": EXCLUDED}
    if actual.dtype.is_floating_point:
        any_finite, largest, magnitude = _max_finite_diff(actual, expected, double=True)
        record["max_abs_difference"] = largest if any_finite else None
        if semantic["schema"] == 3 and not (
            direct_exact_reduction_output(semantic)
            or direct_online_softmax_max_output(semantic)
            or welford_weight_output(semantic)
        ):
            if direct_fp_prod_output(semantic):
                rtol, atol = prod_tolerances(actual.dtype)
                worst_diff, worst_bound = _f64_elementwise_worst(
                    actual, expected, rtol=rtol, atol=atol
                )
                record["offending_abs_difference"] = worst_diff if any_finite else None
                record["guard"] = worst_bound if any_finite else atol
                record["guard_version"] = FP_PROD_GUARD_VERSION
            elif exact_reduction(semantic):
                rtol, atol = tolerances(actual.dtype, semantic)
                worst_diff, worst_bound = _f64_elementwise_worst(
                    actual, expected, rtol=rtol, atol=atol
                )
                record["offending_abs_difference"] = worst_diff if any_finite else None
                record["guard"] = worst_bound if any_finite else atol
                record["guard_version"] = EXACT_CONSUMER_GUARD_VERSION
            elif direct_online_softmax_sum_output(semantic):
                rtol, atol = tolerances(actual.dtype, semantic)
                worst_diff, worst_bound = _f64_elementwise_worst(
                    actual, expected, rtol=rtol, atol=atol
                )
                record["offending_abs_difference"] = worst_diff if any_finite else None
                record["guard"] = worst_bound if any_finite else atol
                record["guard_version"] = ONLINE_SOFTMAX_SUM_GUARD_VERSION
            elif (
                online_softmax_reduction(semantic)
                and not welford_reduction(semantic)
                and not prod_reduction(semantic)
            ):
                rtol, atol = tolerances(actual.dtype, semantic)
                worst_diff, worst_bound = _f64_elementwise_worst(
                    actual, expected, rtol=rtol, atol=atol
                )
                record["offending_abs_difference"] = worst_diff if any_finite else None
                record["guard"] = worst_bound if any_finite else atol
                record["guard_version"] = ONLINE_SOFTMAX_CONSUMER_GUARD_VERSION
            elif prod_reduction(semantic):
                rtol, atol = tolerances(actual.dtype, semantic)
                worst_diff, worst_bound = _f64_elementwise_worst(
                    actual, expected, rtol=rtol, atol=atol
                )
                record["offending_abs_difference"] = worst_diff if any_finite else None
                record["guard"] = worst_bound if any_finite else atol
                record["guard_version"] = FP_PROD_CONSUMER_GUARD_VERSION
            elif actual.dtype == torch.float64:
                if welford_reduction(semantic):
                    rtol, atol = FP64_WELFORD_RTOL, FP64_WELFORD_ATOL
                else:
                    rtol, atol = tolerances(actual.dtype, semantic)
                worst_diff, worst_bound = _f64_elementwise_worst(
                    actual, expected, rtol=rtol, atol=atol
                )
                record["offending_abs_difference"] = worst_diff if any_finite else None
                record["guard"] = worst_bound if any_finite else atol
                record["guard_version"] = FP64_REDUCTION_GUARD_VERSION
            else:
                rtol, atol = tolerances(actual.dtype, semantic)
                record["guard"] = atol + rtol * magnitude if any_finite else atol
                record["guard_version"] = SUM_GUARD_VERSION
    lines = [line for line in str(error).splitlines() if line.strip()]
    record["reason"] = lines[0] if lines else type(error).__name__
    return record
