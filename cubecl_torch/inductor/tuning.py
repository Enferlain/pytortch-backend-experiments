"""First-use experimental tuning; generic Inductor cache and event benchmark.

Selection state lives under ``<cache root>/tuning``. Its identity covers the
compiler provenance plus every selection-policy source in this package, so a
policy edit re-runs selection without invalidating compiled artifacts.
"""

import copy
import hashlib
import json
import operator
import os
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch
from torch._inductor import config
from torch._inductor.codecache import PersistentCache

from cubecl_torch.compiler import build, descriptor
from cubecl_torch.compiler.nvrtc import DEFAULT
from cubecl_torch.compiler.plan import (
    COMPOSED_REDUCE,
    CUBEK_REDUCE,
    FUSED_REDUCE,
    PhysicalCandidate,
    shape_bucket,
)
from cubecl_torch.inductor import bridged, kernels
from cubecl_torch.inductor.diagnostics import tracing
from cubecl_torch.inductor.legality import (
    LONG_REDUCTION_THRESHOLD,
    candidates,
    direct_arg_value_output,
    direct_exact_reduction_output,
    direct_fp_prod_output,
    exact_reduction,
    prod_reduction,
    signature,
    welford_only,
    welford_reduction,
    welford_weight_output,
)
from cubecl_torch.inductor.reduction_policy import (
    SANITY_VERSION,
    qualified_for_runtime,
    sanity_limit,
)
from cubecl_torch.inductor.reduction_policy import (
    VERSION as NUMERICAL_POLICY,
)
from cubecl_torch.inductor.timing import KernelBenchmarker
from cubecl_torch.runtime import cache as artifact_cache
from cubecl_torch.runtime import validation
from cubecl_torch.runtime.bridge import BridgeError
from cubecl_torch.runtime.validation import ALIGN_CLASS, I64_LIMIT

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
# Scoped elementwise binary64 Welford guard: preserves condition-aware
# reassociation on ill-conditioned high-offset rows (e.g. offset/std ~ 1e11)
# while rejecting small-output corruption hidden behind large-magnitude rows.
FP64_WELFORD_RTOL = 1e-5
FP64_WELFORD_ATOL = 1e-9
# A candidate failing its comparison is excluded and the selection continues
# with the rest; tests set CUBECL_TORCH_STRICT_CANDIDATES=1 to raise instead.
STRICT_ENV = "CUBECL_TORCH_STRICT_CANDIDATES"
EXCLUDED = "runtime_corruption_guard"
PACKAGE = Path(__file__).resolve().parent
EVENTS = kernels.EVENTS
# Selection policy: changing any of these re-runs selection, not compilation.
POLICY_SOURCES = (
    "tuning.py",
    "legality.py",
    "timing.py",
    "bridged.py",
    "reduction_policy.py",
    "reference512_plan.py",
    "reference512_templates.json",
    "reference512_oracle.py",
    "reference512_model.py",
)
# A test hook: ``(plan_identity, round) -> list[float]`` replacing measured
# kernel times with deterministic ones. None measures on the GPU.
INJECTED_TIMINGS = None
CACHE = {}
LOCK = threading.RLock()
MAX_DISPATCH_CACHE = 256


class _VersionedSelections(dict):
    """Selection table dict that serializes every external mutation under the
    owning ``AutotunedKernel``'s lock and invalidates cached fast-dispatch
    snapshots atomically with the mutation."""

    def __init__(self, lock, on_mutate, initial=()):
        super().__init__(initial)
        self._lock = lock
        self._on_mutate = on_mutate

    def _set_new_internal(self, key, value):
        with self._lock:
            if key in self:
                super().__setitem__(key, value)
                self._on_mutate()
                return
            super().__setitem__(key, value)

    def __setitem__(self, key, value):
        with self._lock:
            super().__setitem__(key, value)
            self._on_mutate()

    def __delitem__(self, key):
        with self._lock:
            super().__delitem__(key)
            self._on_mutate()

    def clear(self):
        with self._lock:
            super().clear()
            self._on_mutate()

    def pop(self, *args):
        with self._lock:
            value = super().pop(*args)
            self._on_mutate()
            return value

    def popitem(self):
        with self._lock:
            item = super().popitem()
            self._on_mutate()
            return item

    def setdefault(self, key, default=None):
        with self._lock:
            existed = key in self
            value = super().setdefault(key, default)
            if not existed:
                self._on_mutate()
            return value

    def update(self, *args, **kwargs):
        with self._lock:
            super().update(*args, **kwargs)
            self._on_mutate()

    def __ior__(self, other):
        with self._lock:
            result = super().__ior__(other)
            self._on_mutate()
            return result


@dataclass(frozen=True)
class Choice:
    plan: PhysicalCandidate

    def hash_key(self):
        return self.plan.identity


class TimingCache(PersistentCache):
    def __init__(self, path, identity):
        # Own compiler/device provenance rather than CacheBase's Triton key.
        self.path = path
        self.system = identity

    def get_local_cache_path(self):
        return self.path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def frozen(semantic):
    if welford_reduction(semantic):
        # Welford's in-band plan that needs no vector alignment (welford-reductions 5),
        # also for a sum fused with it (bead 4z8.32).
        return PhysicalCandidate("plane_shared", plane_width=32, private_accumulators=4)
    return PhysicalCandidate(
        "shared_tree_reduction_baseline"
        if semantic["schema"] == 3
        else "scalar_pointwise_baseline"
    )


def welford_fallback(semantic, plans):
    """Welford keeps its widest legal vector plane plan (pair-tree lanes, in
    Triton's band also for 16-bit rows), else the four-accumulator plan."""
    if welford_only(semantic):
        vectors = [
            p for p in plans if p.strategy == "plane_shared" and p.vector_width > 1
        ]
        if vectors:
            return max(vectors, key=lambda p: (p.vector_width, p.workgroup[0]))
    return frozen(semantic)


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
    outputs = [b for b in semantic["buffers"] if b["access"] == "write"]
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


def _iter_chunks(actual, expected, max_elems=None):
    """Yield matching zero-copy views with at most ``max_elems`` elements each."""
    if max_elems is None:
        max_elems = _COMPARE_CHUNK_ELEMS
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
    if direct_exact_reduction_output(semantic) or welford_weight_output(semantic):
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
        if actual.numel() <= _COMPARE_CHUNK_ELEMS:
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
            direct_exact_reduction_output(semantic) or welford_weight_output(semantic)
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


class AutotunedKernel:
    def __init__(
        self,
        semantic,
        device,
        policy,
        *,
        reduction_context=None,
        numerics=DEFAULT,
        layouts=None,
    ):
        semantic = copy.deepcopy(semantic)
        # Each load's block layout by op id (operand_layout), from codegen.
        self.layouts = copy.deepcopy(layouts) or {}
        from cubecl_torch.inductor.reference512_plan import validate

        self.reduction_context = validate(semantic, reduction_context)
        descriptor.check_buffers(
            semantic.get("buffers") or [],
            semantic.get("ops", []),
            reduction=semantic.get("schema") == 3,
        )
        self.semantic, self.device, self.policy = semantic, device, policy
        self.numerics = numerics
        from cubecl_torch.compiler.column_plan import semantic_reason as column_reason

        self._column_template = column_reason(semantic) is None
        self.identity = json.loads(
            canonical(build.identity(kernels.device_index(device)))
        )
        self.identity["tuning_source"] = hashlib.sha256(
            b"".join((PACKAGE / name).read_bytes() for name in POLICY_SOURCES)
            + (PACKAGE.parent / "compiler" / "plan.py").read_bytes()
            + (PACKAGE.parent / "compiler" / "final_plan.py").read_bytes()
            + (PACKAGE.parent / "compiler" / "column_plan.py").read_bytes()
            + (PACKAGE.parent / "compiler" / "column_templates.json").read_bytes()
            + (PACKAGE.parent / "runtime" / "dtypes.py").read_bytes()
        ).hexdigest()
        self.identity["numerical_policy"] = NUMERICAL_POLICY
        self.identity["math"] = build.math(numerics)
        self.compiled = {}
        self._lock = threading.RLock()
        self._selection_version = 0
        self._fast_dispatch = {}
        self._fast_dispatch_order = deque()
        self._fast_dispatch_snap = (0, {})
        self._selections = _VersionedSelections(self._lock, self._on_selection_mutate)
        self.last = None
        self._baseline_fast = None
        self._local_keys = {}
        self._local_keys_order = deque()
        self._legality = {}
        self._legality_order = deque()
        self._bypass_recorded = False
        self.baseline_plan = frozen(semantic)
        effects = semantic.get("effects", {})
        self.effect_bypass = bool(
            effects.get("rng")
            or effects.get("mutation")
            or any(o["op"] == "indirect" for o in semantic["ops"])
        )
        self._selection_hits_counter = validation.ShardedCounter()
        scalar_decls = semantic.get("scalars") or ()
        self._num_scalars = len(scalar_decls)
        self._num_tensors = len(semantic.get("buffers") or ())
        self._scalar_is_positive = tuple(bool(s.get("positive")) for s in scalar_decls)
        extra_slots = (
            (0, 1)
            if (self._column_template or self.reduction_context is not None)
            and self._num_scalars >= 2
            else ()
        )
        self._geom_slots = validation.geometry_scalar_slots(
            semantic, self.layouts, extra_slots=extra_slots
        )

    @property
    def selections(self):
        return self._selections

    @selections.setter
    def selections(self, value):
        with self._lock:
            self._selections = _VersionedSelections(
                self._lock, self._on_selection_mutate, value
            )
            self._on_selection_mutate()

    @property
    def selection_hits(self):
        return self._selection_hits_counter.value

    @selection_hits.setter
    def selection_hits(self, value):
        self._selection_hits_counter.set(value)

    def _on_selection_mutate(self):
        with self._lock:
            self._selection_version += 1
            self._fast_dispatch.clear()
            self._fast_dispatch_order.clear()
            self._fast_dispatch_snap = (self._selection_version, {})

    def _extract_geom_key(self, scalars):
        if not self._geom_slots:
            return ()
        pos = self._scalar_is_positive
        key = []
        for i in self._geom_slots:
            val = scalars[i]
            if isinstance(val, bool):
                return None
            try:
                iv = operator.index(val)
            except TypeError:
                return None
            if not -I64_LIMIT <= iv <= I64_LIMIT:
                return None
            if pos[i] and iv <= 0:
                return None
            key.append(iv)
        return tuple(key)

    def _publish_fast(self, version, fast_key, entry):
        if self._selection_version != version:
            return
        if fast_key not in self._fast_dispatch:
            if len(self._fast_dispatch) >= MAX_DISPATCH_CACHE:
                oldest = self._fast_dispatch_order.popleft()
                self._fast_dispatch.pop(oldest, None)
            self._fast_dispatch_order.append(fast_key)
        self._fast_dispatch[fast_key] = entry
        self._fast_dispatch_snap = (version, dict(self._fast_dispatch))

    @property
    def kernel(self):
        return self.last.kernel

    @property
    def directory(self):
        return self.last.directory

    def compile(self, plan):
        compiled = self.compiled.get(plan)
        if compiled is not None:
            return compiled
        with self._lock, torch.cuda.device(self.device):
            if plan in self.compiled:
                return self.compiled[plan]
            if plan.strategy == COMPOSED_REDUCE:
                self.compiled[plan] = bridged.ComposedCompiled(
                    self.semantic,
                    plan,
                    self.layouts,
                    self.compile(self.baseline_plan).kernel,
                    numerics=self.numerics,
                )
            elif plan.strategy == FUSED_REDUCE:
                self.compiled[plan] = bridged.FusedCompiled(
                    self.semantic,
                    plan,
                    self.layouts,
                    self.compile(self.baseline_plan).kernel,
                    numerics=self.numerics,
                )
            elif plan.strategy == CUBEK_REDUCE:
                # The frozen plan's launch contract guards the bridged kernel.
                self.compiled[plan] = bridged.BridgedCompiled(
                    self.semantic,
                    plan,
                    self.compile(self.baseline_plan).kernel,
                    numerics=self.numerics,
                )
            else:
                self.compiled[plan] = kernels.CompiledKernel(
                    self.semantic,
                    kernels.device_index(self.device),
                    plan.to_dict(),
                    numerics=self.numerics,
                )
            return self.compiled[plan]

    def __call__(self, scalars, *tensors):
        policy = self.policy
        if policy == "first_use" and not self.effect_bypass:
            snap_version, snap_table = self._fast_dispatch_snap
            if (
                snap_version == self._selection_version
                and snap_table
                and len(scalars) == self._num_scalars
                and len(tensors) == self._num_tensors
            ):
                geom_key = self._extract_geom_key(scalars)
                if geom_key is not None:
                    align_cls = ALIGN_CLASS
                    alignment = tuple(align_cls[t.data_ptr() & 15] for t in tensors)
                    hit = snap_table.get((geom_key, alignment))
                    if hit is not None:
                        compiled_winner, key = hit
                        result = compiled_winner(scalars, *tensors)
                        self._selection_hits_counter.inc()
                        if tracing():
                            EVENTS.append({"event": "selection_hit", "key": key})
                        if self.last is not compiled_winner:
                            self.last = compiled_winner
                        return result
        elif (policy == "baseline" or self.effect_bypass) and not policy.endswith(
            "_diagnostic"
        ):
            baseline_fast = self._baseline_fast
            if baseline_fast is not None:
                if self.last is not baseline_fast:
                    self.last = baseline_fast
                return baseline_fast(scalars, *tensors)

        with self._lock:
            policy = self.policy
            if policy.endswith("_diagnostic"):
                with torch.cuda.device(self.device):
                    # Explicit measured alternatives never enter automatic selection.
                    from cubecl_torch.compiler.indexing import evaluate

                    plan = self.baseline_plan
                    if (
                        self.semantic["schema"] == 3
                        and evaluate(self.semantic["reduction_extent"], scalars)
                        > LONG_REDUCTION_THRESHOLD
                    ):
                        plan = (
                            PhysicalCandidate(
                                "plane_shared_reference512",
                                (512, 1, 1),
                                plane_width=32,
                                private_accumulators=4,
                                private_merge="adjacent",
                            )
                            if policy == "reference512_diagnostic"
                            else PhysicalCandidate(
                                "plane_shared_load_batch",
                                plane_width=32,
                                private_accumulators=4,
                                private_merge="adjacent"
                                if policy == "adjacent_merge_diagnostic"
                                else "halving",
                            )
                            if policy
                            in ("load_batch_diagnostic", "adjacent_merge_diagnostic")
                            else PhysicalCandidate(
                                "plane_shared", plane_width=32, private_accumulators=4
                            )
                            if policy == "combined_diagnostic"
                            else PhysicalCandidate("shared_tree_compensated")
                        )
                    from cubecl_torch.inductor.legality import structural_reason

                    target = self.compile(self.baseline_plan).kernel.resources
                    why = structural_reason(
                        plan, self.semantic, scalars, tensors, target
                    )
                    if why:
                        raise ValueError("unsupported diagnostic physical plan: " + why)
                    self.last = self.compile(plan)
                    return self.last(scalars, *tensors)

            baseline = self.compile(self.baseline_plan)
            # Delegate malformed argument counts or runtime scalars directly to
            # baseline's unified contract validator so exact LaunchContractError
            # is always raised rather than leaking raw TypeError/ValueError.
            if len(scalars) != self._num_scalars or len(tensors) != self._num_tensors:
                self.last = baseline
                compiled_winner = baseline
                launch_scalars = scalars
            else:
                try:
                    packed = validation.pack_scalars(
                        scalars,
                        baseline.kernel._float,
                        baseline.kernel._positive,
                        check_domain=True,
                    )
                except (TypeError, ValueError, OverflowError):
                    self.last = baseline
                    compiled_winner = baseline
                    launch_scalars = scalars
                else:
                    # Normalize all int64 slots to true Python ints (so __index__
                    # objects are JSON-serializable in canonical(facts) and
                    # selection metadata) while preserving float64 values.
                    norm_scalars = tuple(
                        float(v) if flt else packed[i]
                        for i, (v, flt) in enumerate(
                            zip(scalars, baseline.kernel._float, strict=True)
                        )
                    )
                    launch_scalars = norm_scalars
                    bypass = (
                        policy == "baseline"
                        or baseline.kernel.geometry(norm_scalars) == 0
                        or self.effect_bypass
                    )
                    if bypass:
                        self.last = baseline
                        if not self._bypass_recorded:
                            EVENTS.append(
                                {
                                    "event": "tuning_bypass",
                                    "reason": "explicit baseline/effectful/checked-indirect",
                                    "winner": baseline.plan.to_dict(),
                                }
                            )
                            self._bypass_recorded = True
                        if policy == "baseline" or self.effect_bypass:
                            self._baseline_fast = baseline
                        compiled_winner = baseline
                    else:
                        geom_key = self._extract_geom_key(norm_scalars)
                        align_cls = ALIGN_CLASS
                        alignment = tuple(align_cls[t.data_ptr() & 15] for t in tensors)
                        fast_key = (
                            (geom_key, alignment) if geom_key is not None else None
                        )
                        version = self._selection_version
                        hit = (
                            self._fast_dispatch.get(fast_key)
                            if fast_key is not None
                            else None
                        )
                        if hit is not None:
                            compiled_winner, key = hit
                            self._selection_hits_counter.inc()
                            if tracing():
                                EVENTS.append({"event": "selection_hit", "key": key})
                            if self.last is not compiled_winner:
                                self.last = compiled_winner
                        else:
                            facts = signature(
                                self.semantic,
                                norm_scalars,
                                tensors,
                                column_template=self._column_template,
                                layouts=self.layouts,
                            )
                            if self.reduction_context is not None:
                                from cubecl_torch.inductor.reference512_plan import (
                                    admits,
                                )

                                facts = (
                                    *facts,
                                    admits(self.reduction_context, norm_scalars),
                                )
                            legality_entry = self._legality.get(facts)
                            if legality_entry is None:
                                with torch.cuda.device(self.device):
                                    legality_entry = candidates(
                                        self.semantic,
                                        norm_scalars,
                                        tensors,
                                        baseline.kernel.resources,
                                        reduction_context=self.reduction_context,
                                        layouts=self.layouts,
                                    )
                                if len(self._legality) >= MAX_DISPATCH_CACHE:
                                    oldest = self._legality_order.popleft()
                                    self._legality.pop(oldest, None)
                                self._legality[facts] = legality_entry
                                self._legality_order.append(facts)
                            plans, rejected = legality_entry
                            bucket = shape_bucket(self.semantic, norm_scalars)
                            # Catalog is immutable for this kernel and finite proof
                            # class; rehashing every candidate on each warm call is
                            # redundant.
                            local_key = (tuple(bucket), facts)
                            key = self._local_keys.get(local_key)
                            if key is None or key not in self._selections:
                                key_data = {
                                    "identity": self.identity,
                                    "semantic": self.semantic,
                                    "bucket": bucket,
                                    "runtime_facts": json.loads(canonical(facts)),
                                    "catalog": [p.to_dict() for p in plans],
                                    "reduction_context": self.reduction_context,
                                }
                                if any(
                                    p.strategy in (FUSED_REDUCE, COMPOSED_REDUCE)
                                    for p in plans
                                ):
                                    # They decide what a fused/composed candidate runs over.
                                    key_data["layouts"] = self.layouts
                                key = hashlib.sha256(
                                    canonical(key_data).encode()
                                ).hexdigest()
                                if local_key not in self._local_keys:
                                    if len(self._local_keys) >= MAX_DISPATCH_CACHE:
                                        oldest = self._local_keys_order.popleft()
                                        self._local_keys.pop(oldest, None)
                                    self._local_keys_order.append(local_key)
                                self._local_keys[local_key] = key
                            else:
                                key_data = None
                            if key not in self._selections:
                                if len(plans) == 1:
                                    winner = plans[0]
                                    EVENTS.append(
                                        {
                                            "event": "tuning_bypass",
                                            "key": key,
                                            "reason": "one legal physical candidate; numerical policy precedes timing",
                                            "winner": winner.to_dict(),
                                        }
                                    )
                                else:
                                    with torch.cuda.device(self.device):
                                        winner = self.select(
                                            key,
                                            key_data,
                                            plans,
                                            rejected,
                                            norm_scalars,
                                            tensors,
                                            baseline,
                                        )
                                self._selections._set_new_internal(key, winner)
                            else:
                                winner = self._selections[key]
                                self._selection_hits_counter.inc()
                                if tracing():
                                    EVENTS.append(
                                        {"event": "selection_hit", "key": key}
                                    )
                            compiled_winner = self.compile(winner)
                            if fast_key is not None:
                                self._publish_fast(
                                    version, fast_key, (compiled_winner, key)
                                )
                            if self.last is not compiled_winner:
                                self.last = compiled_winner
        return compiled_winner(launch_scalars, *tensors)

    def select(self, key, key_data, plans, rejected, scalars, tensors, baseline):
        directory = artifact_cache.cache_root() / "tuning" / key
        directory.mkdir(parents=True, exist_ok=True)
        choices = [Choice(p) for p in plans]
        details = directory / "selection.json"
        cache = TimingCache(directory / "timings.json", self.identity)
        with artifact_cache.file_lock(directory / ".lock"):
            rows = None
            compensated = PhysicalCandidate("shared_tree_compensated")
            fallback = (
                compensated
                if any(p.strategy == "plane_shared_reference512" for p in plans)
                else welford_fallback(self.semantic, plans)
            )
            if fallback not in plans and compensated in plans:
                # Long-row sums admit only compensated plans (256 and 512
                # units, wide-reduction-workgroups 3.3): the frozen one.
                fallback = compensated
            winner = fallback
            if fallback not in plans:
                raise ValueError(
                    "physical selection has no qualified fallback candidate"
                )
            began = time.perf_counter()

            def benchmark(items):
                nonlocal rows, winner
                # Every output gets an isolated destination, compared on its own.
                outputs = [
                    i
                    for i, b in enumerate(self.semantic["buffers"])
                    if b["access"] == "write"
                ]
                scratch = {
                    i: torch.empty_strided(
                        tensors[i].shape,
                        tensors[i].stride(),
                        device=tensors[i].device,
                        dtype=tensors[i].dtype,
                    )
                    for i in outputs
                }
                args = tuple(scratch.get(i, t) for i, t in enumerate(tensors))
                baseline.kernel(scalars, *args)
                expected = {i: s.clone() for i, s in scratch.items()}
                semantics = {i: output_semantic(self.semantic, i) for i in outputs}
                compiled = [(choice, self.compile(choice.plan)) for choice in items]
                # Compile all before timing, then validate every candidate on
                # isolated destinations. Pure kernels neither mutate inputs nor
                # consume RNG; user output is not touched until final launch.
                before = torch.cuda.get_rng_state().clone()
                model_expected = None
                excluded = {}
                strict = os.environ.get(STRICT_ENV) == "1"
                for choice, c in compiled:
                    try:
                        c.kernel(scalars, *args)
                    except BridgeError as error:
                        # CubeK refused its problem at launch: a rejection
                        # reason, not a selection failure. A bridged plan is
                        # never the fallback.
                        if strict:
                            raise
                        lines = [x for x in str(error).splitlines() if x.strip()]
                        excluded[choice] = {
                            "correctness": False,
                            "excluded": EXCLUDED,
                            "reason": "CubeK refused: "
                            + (lines[0] if lines else "BridgeError"),
                        }
                        EVENTS.append(
                            {
                                "event": "candidate_excluded",
                                "key": key,
                                "plan": choice.plan.to_dict(),
                                **excluded[choice],
                            }
                        )
                        continue
                    try:
                        if choice.plan.strategy == "plane_shared_reference512":
                            from cubecl_torch.inductor.reference512_oracle import (
                                check,
                                partials,
                            )

                            if model_expected is None:
                                model_expected = partials(tensors[0])
                            # reference512 kernels have one output.
                            check(scratch[outputs[-1]], model_expected)
                            EVENTS.append(
                                {
                                    "event": "reference512_model_check",
                                    "key": key,
                                    "policy": NUMERICAL_POLICY,
                                    "plan": choice.plan.to_dict(),
                                    "oracle": "frozen-reference512-cpu-v1",
                                }
                            )
                        else:
                            for failing in outputs:
                                compare(
                                    scratch[failing],
                                    expected[failing],
                                    semantics[failing],
                                    choice.plan,
                                )
                    except AssertionError as error:
                        # The fallback is the reference selection and reference512
                        # is checked against its qualification oracle: a mismatch
                        # there, or any under strict testing, stays fatal.
                        if (
                            strict
                            or choice.plan == fallback
                            or choice.plan.strategy == "plane_shared_reference512"
                        ):
                            raise AssertionError(
                                "physical candidate correctness: "
                                + choice.plan.identity
                                + "\n"
                                + str(error)
                            ) from error
                        excluded[choice] = exclusion(
                            scratch[failing],
                            expected[failing],
                            semantics[failing],
                            error,
                        )
                        if len(outputs) > 1:
                            excluded[choice]["output"] = failing
                        EVENTS.append(
                            {
                                "event": "candidate_excluded",
                                "key": key,
                                "plan": choice.plan.to_dict(),
                                **excluded[choice],
                            }
                        )
                assert torch.equal(before, torch.cuda.get_rng_state())
                del expected
                compiled = [(ch, c) for ch, c in compiled if ch not in excluded]
                items = [ch for ch in items if ch not in excluded]
                timings = {choice: [] for choice in items}
                interval_timings = {choice: [] for choice in items}
                profile_counts = {choice: [] for choice in items}
                bm = KernelBenchmarker()
                for round_id in range(3):
                    rotation = compiled[round_id::] + compiled[:round_id]
                    for choice, c in rotation:
                        if INJECTED_TIMINGS is not None:
                            samples = INJECTED_TIMINGS(choice.plan.identity, round_id)
                            interval_timings[choice].append([])
                            profile_counts[choice].append([])
                            timings[choice].append(list(map(float, samples)))
                            continue
                        with c.kernel.prepared(scalars, *args):
                            with config.patch(
                                {"autotune_cudagraph_benchmarking": False}
                            ):
                                measurement = bm.benchmark_kernel_gpu(c.kernel)
                                samples = measurement["kernel_ms"]
                                interval_timings[choice].append(
                                    measurement["enqueue_interval_ms"]
                                )
                                profile_counts[choice].append(
                                    measurement["profile_attempt_counts"]
                                )
                        timings[choice].append(list(map(float, samples)))
                # Paired by round (bead 4z8.28): the SM clock drifts between
                # and within rounds (up to 2-3x in the first), moving every
                # candidate of a round together, so candidates are compared
                # with the baseline round by round, not by pooled spreads.
                round_medians = {
                    c: [statistics.median(r) for r in rounds]
                    for c, rounds in timings.items()
                }
                medians = {c: statistics.median(round_medians[c]) for c in items}
                best = min(items, key=medians.get)
                base = next(c for c in items if c.plan == fallback)

                def spread(c):
                    return statistics.median(
                        [abs(v - medians[c]) for rr in timings[c] for v in rr]
                    )

                # Near-equal plans split round wins among themselves; only the
                # comparison with the baseline decides.
                if all(
                    round_medians[best][r] < round_medians[base][r] for r in range(3)
                ):
                    winner = best.plan
                rows = [
                    {
                        "plan": c.plan.to_dict(),
                        "median_ms": medians[c],
                        "round_medians_ms": round_medians[c],
                        "mad_ms": spread(c),
                        "round_samples_ms": timings[c],
                        "enqueue_interval_samples_ms": interval_timings[c],
                        "profile_attempt_counts": profile_counts[c],
                        "correctness": True,
                        "directory": str(self.compile(c.plan).directory),
                    }
                    for c in items
                ] + [
                    {
                        "plan": c.plan.to_dict(),
                        **record,
                        "directory": str(self.compile(c.plan).directory),
                    }
                    for c, record in excluded.items()
                ]
                payload = {
                    "key": key,
                    "key_data": key_data,
                    "winner": winner.to_dict(),
                    "candidates": rows,
                    "rejected": rejected,
                    "rng_unchanged": True,
                    "output_isolated": True,
                    "measurement": "InductorBenchmarker warmup/event queue intervals plus exact CUPTI kernel durations; annotations/queue gaps excluded from selection; rotated three rounds",
                    "selection": "lowest median of round medians, if faster than the baseline in every round; otherwise frozen baseline",
                }
                tmp = details.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2))
                tmp.replace(details)
                # The timing cache needs a value per choice; excluded never wins.
                return {**medians, **dict.fromkeys(excluded, float("inf"))}

            # Deterministic mode may consume an existing validated cache. Fresh
            # empirical selection is deliberately skipped; no effect semantics
            # or nondeterministic order is introduced by tuning.
            callback = (
                None if torch.are_deterministic_algorithms_enabled() else benchmark
            )
            scores = cache.lookup(
                choices, op="cubecl_physical", inputs=key, benchmark=callback
            )
            if scores and details.is_file():
                saved = json.loads(details.read_text())
                if canonical(saved["key_data"]) == canonical(key_data):
                    winner = PhysicalCandidate.from_dict(saved["winner"])
                    if winner not in plans:
                        raise ValueError("cached physical choice no longer legal")
            EVENTS.append(
                {
                    "event": "tune"
                    if rows is not None
                    else "tuning_cache_hit"
                    if scores
                    else "deterministic_baseline",
                    "key": key,
                    "winner": winner.to_dict(),
                    "candidate_count": len(plans),
                    "elapsed_ms": (time.perf_counter() - began) * 1000,
                    "details": str(details) if details.exists() else None,
                }
            )
        return winner


def compile_kernel(
    semantic,
    device,
    *,
    policy="first_use",
    reduction_context=None,
    numerics=DEFAULT,
    layouts=None,
):
    if policy not in (
        "first_use",
        "baseline",
        "combined_diagnostic",
        "compensated_diagnostic",
        "load_batch_diagnostic",
        "adjacent_merge_diagnostic",
        "reference512_diagnostic",
    ):
        raise ValueError("unsupported experimental tuning policy")
    key = (canonical(semantic), device, policy, numerics)
    if reduction_context is not None:
        key = (*key, canonical(reduction_context))
    if layouts:
        key = (*key, canonical(layouts))
    with LOCK:
        if key not in CACHE:
            CACHE[key] = AutotunedKernel(
                semantic,
                device,
                policy,
                reduction_context=reduction_context,
                numerics=numerics,
                layouts=layouts,
            )
        return CACHE[key]
