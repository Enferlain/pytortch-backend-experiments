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
from functools import cache
from pathlib import Path

import torch
from torch._inductor.codecache import PersistentCache

from cubecl_torch.compiler import build, descriptor
from cubecl_torch.compiler.indexing import evaluate
from cubecl_torch.compiler.nvrtc import DEFAULT
from cubecl_torch.compiler.plan import (
    COMPOSED_REDUCE,
    CUBEK_REDUCE,
    FUSED_REDUCE,
    PhysicalCandidate,
    shape_bucket,
)
from cubecl_torch.inductor import bridged, kernels
from cubecl_torch.inductor.compare import (  # noqa: F401
    _COMPARE_CHUNK_ELEMS,
    _EXACT_FP8_STORAGE_OR_CONVERSION_OPS,
    _FP8_DTYPE_NAMES,
    _FP8_DTYPES,
    BITS,
    EXACT_CONSUMER_GUARD_VERSION,
    EXCLUDED,
    FP64_REDUCTION_GUARD_VERSION,
    FP64_WELFORD_ATOL,
    FP64_WELFORD_RTOL,
    FP_PROD_CONSUMER_GUARD_VERSION,
    FP_PROD_GUARD_VERSION,
    SUM_GUARD_VERSION,
    _check_elementwise_reduction,
    _check_f64_reduction,
    _check_fp_prod_reduction,
    _exact_fp8_storage_or_conversion_output,
    _f64_elementwise_worst,
    _iter_chunks,
    _iter_semantic_ops,
    _max_finite_diff,
    compare,
    exclusion,
    output_semantic,
    prod_tolerances,
    references,
    sum_guard,
    tolerances,
)
from cubecl_torch.inductor.diagnostics import tracing
from cubecl_torch.inductor.legality import (
    LONG_REDUCTION_THRESHOLD,
    candidates,
    prod_reduction,
    signature,
    welford_only,
    welford_reduction,
)
from cubecl_torch.inductor.reduction_policy import (
    VERSION as NUMERICAL_POLICY,
)
from cubecl_torch.inductor.reduction_predicates import online_softmax_reduction
from cubecl_torch.inductor.timing import KernelBenchmarker
from cubecl_torch.runtime import cache as artifact_cache
from cubecl_torch.runtime import fast_dispatch, validation
from cubecl_torch.runtime.bridge import BridgeError
from cubecl_torch.runtime.launch import _capturing
from cubecl_torch.runtime.rules import RuleDomainError
from cubecl_torch.runtime.validation import ALIGN_CLASS, I64_LIMIT

# A candidate failing its comparison is excluded and the selection continues
# with the rest; tests set CUBECL_TORCH_STRICT_CANDIDATES=1 to raise instead.
STRICT_ENV = "CUBECL_TORCH_STRICT_CANDIDATES"
PACKAGE = Path(__file__).resolve().parent
EVENTS = kernels.EVENTS
# Selection policy: changing any of these re-runs selection, not compilation.
POLICY_SOURCES = (
    "tuning.py",
    "compare.py",
    "legality.py",
    "reduction_predicates.py",
    "bridge_legality.py",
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
# Pure pointwise kernels (schema 4, no cross-element reduction) compute the
# exact same scalar arithmetic per element (0 ULP) under vector_pointwise.
# Selecting the max-legal 16B vector_pointwise(wg=256, epu=1) plan matches
# read_write_deterministic / pure_rng_deterministic and avoids compiling +
# benchmarking 10-12 native candidates on every pointwise kernel (bead zah.11).
# Set False in tests that specifically exercise empirical select() on pointwise.
POINTWISE_DETERMINISTIC = True
# Deterministic 2D X-coalesced column-reduction selection (4z8.41): skip
# multi-candidate empirical CUPTI tuning on warp-coalesced column reductions
# by picking the qualified ``coalesced_columns`` / ``coalesced_columns_compensated``
# plan directly by (outer, reduction_extent).
COLUMN_REDUCTION_DETERMINISTIC = True
CACHE = {}
LOCK = threading.RLock()
MAX_DISPATCH_CACHE = 256


@cache
def _device_resources_cached(device_index: int) -> tuple[tuple[str, int], ...]:
    props = torch.cuda.get_device_properties(device_index)
    return (
        ("device_index", device_index),
        ("device_max_threads", int(props.max_threads_per_block)),
        ("plane_width", int(props.warp_size)),
        ("multiprocessors", int(props.multi_processor_count)),
        ("threads_per_sm", int(props.max_threads_per_multi_processor)),
        ("function_max_threads", int(props.max_threads_per_block)),
        ("active_blocks_per_sm", 1),
    )


def _device_resources(device_index: int) -> dict:
    """Return a fresh device-level topology dict for legality.candidates without
    compiling PTX."""
    return dict(_device_resources_cached(device_index))


def column_reduction_deterministic_plan(semantic, scalars, plans):
    """Zero-tuning deterministic plan for warp-coalesced column reductions.

    Returns a ``coalesced_columns`` / ``coalesced_columns_compensated`` plan
    from ``plans`` sized by ``(outer, reduction_extent)``, or ``None`` if no
    column plan is admitted.
    """
    comp = [p for p in plans if p.strategy == "coalesced_columns_compensated"]
    plain = [p for p in plans if p.strategy == "coalesced_columns"]
    pool = comp or plain
    if not pool:
        return None
    extent = evaluate(semantic["reduction_extent"], scalars)
    outer = evaluate(semantic["outer"], scalars)
    target_y = 16 if (extent >= 512 or (outer <= 4096 and extent >= 256)) else 8
    by_y = {p.workgroup[1]: p for p in pool}
    for y in (target_y, 8, 16, 4):
        if y in by_y:
            return by_y[y]
    return max(pool, key=lambda p: p.workgroup[1])


def pointwise_deterministic_plan(plans):
    """Deterministic max-legal 16B vector_pointwise(wg=256, epu=1) plan,
    falling back to scalar_pointwise_baseline when vector loads/stores are
    illegal (e.g. unaligned or broadcast)."""
    pw_plans = [
        p
        for p in plans
        if p.strategy == "scalar_pointwise_baseline"
        or (
            p.strategy == "vector_pointwise"
            and p.workgroup == (256, 1, 1)
            and p.elements_per_unit == 1
        )
    ]
    return max(pw_plans or plans, key=lambda p: (p.vector_width, p.units))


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


def indirect_reduction_plan(semantic, scalars, plans):
    """Deterministic in-band scalar plan for schema-3 indirect reductions.

    Avoids empirical multi-candidate benchmarking (zero speculative launches
    on untrusted indices) while selecting warp-shuffle or compensated plans
    instead of the slow 256-thread shared-tree baseline.
    """
    compensated = [p for p in plans if p.strategy == "shared_tree_compensated"]
    if compensated:
        return max(compensated, key=lambda p: p.workgroup[0])
    extent = evaluate(semantic["reduction_extent"], scalars)
    outer = evaluate(semantic["outer"], scalars)
    if (extent <= 128 and outer >= 4) or (extent <= 1024 and outer >= 256):
        indep = [
            p
            for p in plans
            if p.strategy == "independent_planes"
            and p.workgroup == (32, 4, 1)
            and p.vector_width == 1
        ]
        if indep:
            return indep[0]
    plane_shared = [
        p
        for p in plans
        if p.strategy == "plane_shared"
        and p.vector_width == 1
        and p.private_accumulators == 1
        and p.workgroup in ((256, 1, 1), (512, 1, 1))
    ]
    if plane_shared:
        return max(plane_shared, key=lambda p: p.workgroup[0])
    if welford_reduction(semantic):
        welford_planes = [
            p
            for p in plans
            if p.strategy == "plane_shared"
            and p.vector_width == 1
            and p.private_accumulators == 4
        ]
        if welford_planes:
            return welford_planes[0]
    baseline = frozen(semantic)
    return baseline if baseline in plans else plans[0]


def read_write_reduction_plan(semantic, scalars, plans):
    """Deterministic in-band native plan for schema-3 read_write/partial_write
    reductions (zero scratch cloning, zero speculative mutation)."""
    if welford_reduction(semantic):
        return welford_fallback(semantic, plans)
    compensated = [p for p in plans if p.strategy == "shared_tree_compensated"]
    if compensated:
        return max(compensated, key=lambda p: p.workgroup[0])
    vec_planes = [
        p
        for p in plans
        if p.strategy == "plane_shared"
        and p.vector_width > 1
        and p.private_accumulators == 1
    ]
    if vec_planes:
        return max(vec_planes, key=lambda p: (p.vector_width, p.workgroup[0]))
    return indirect_reduction_plan(semantic, scalars, plans)


def _policy_fallback_plan(semantic, plans):
    """Numerical-policy-preserving deterministic fallback plan from ``plans``.

    Shared by ``AutotunedKernel.select`` and capture-time cold-selection bypass
    so capture-only selection obeys the exact same accuracy policy (e.g.
    choosing ``shared_tree_compensated`` on long float32 sums where
    uncompensated plans are excluded).
    """
    compensated = PhysicalCandidate("shared_tree_compensated")
    if not welford_reduction(semantic):
        for strat in ("coalesced_columns_compensated", "coalesced_columns"):
            col_plans = [p for p in plans if p.strategy == strat]
            if col_plans:
                return max(col_plans, key=lambda p: p.workgroup[1])
    fallback = (
        compensated
        if any(p.strategy == "plane_shared_reference512" for p in plans)
        else welford_fallback(semantic, plans)
    )
    if fallback not in plans and compensated in plans:
        # Long-row sums admit only compensated plans (256 and 512
        # units, wide-reduction-workgroups 3.3): the frozen one.
        fallback = compensated
    if fallback not in plans:
        raise ValueError("physical selection has no qualified fallback candidate")
    return fallback


def _collect_expr_scalar_slots(expr, slots):
    if isinstance(expr, dict):
        if expr.get("op") in ("scalar", "scalar_value") and "slot" in expr:
            slot = int(expr["slot"])
            if slot >= 0:
                slots.add(slot)
        for v in expr.values():
            _collect_expr_scalar_slots(v, slots)
    elif isinstance(expr, (list, tuple)):
        for item in expr:
            _collect_expr_scalar_slots(item, slots)


def _semantic_key_slots(semantic, geom_slots):
    """Full union of scalar slots affecting layout, extent, guards, grid,
    write-confinement, info-scalars, and legality proofs (F01)."""
    slots = set(geom_slots)
    _collect_expr_scalar_slots(semantic.get("ops"), slots)
    _collect_expr_scalar_slots(semantic.get("buffers"), slots)
    for k in ("numel", "outer", "reduction_extent"):
        if k in semantic:
            _collect_expr_scalar_slots(semantic[k], slots)
    return tuple(sorted(slots))


class AutotunedKernel(fast_dispatch.FastDispatchBase):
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
        self.semantic, self.device = semantic, device
        self._policy = policy
        self._diagnostic_bypass = policy.endswith("_diagnostic")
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
        self._last = None
        self._winners_by_id = [None]
        self._winner_ids = {}
        self._baseline_fast = None
        self._local_keys = {}
        self._local_keys_order = deque()
        self._legality = {}
        self._legality_order = deque()
        self._bypass_recorded = False
        self._bridge_contract_cache = None
        self.baseline_plan = frozen(semantic)
        effects = semantic.get("effects", {})
        all_ops = list(_iter_semantic_ops(semantic["ops"]))
        has_indirect = any(o["op"] in ("indirect", "bucketize") for o in all_ops)
        has_indirect_store = any(
            o["op"] == "store" and validation.index_has_indirect_value(o.get("index"))
            for o in all_ops
        )
        has_read_write = any(
            b.get("access") == "read_write" for b in semantic.get("buffers") or ()
        )
        has_partial_write = any(
            b.get("partial_write") for b in semantic.get("buffers") or ()
        )
        is_indirect_reduction = semantic.get("schema") == 3 and has_indirect
        self.effect_bypass = bool(
            effects.get("mutation")
            or (has_indirect and not is_indirect_reduction)
            or has_indirect_store
            or (effects.get("rng") and effects.get("rng") != "explicit_seed_counter")
        )
        self.read_write_deterministic = bool(
            (has_read_write or has_partial_write) and not self.effect_bypass
        )
        self.pure_rng_deterministic = bool(
            effects.get("rng") == "explicit_seed_counter" and not self.effect_bypass
        )
        self.indirect_reduction_deterministic = bool(
            is_indirect_reduction and not self.effect_bypass
        )
        self._selection_hits_counter = validation.ShardedCounter()
        scalar_decls = semantic.get("scalars") or ()
        self._num_scalars = len(scalar_decls)
        self._num_tensors = len(semantic.get("buffers") or ())
        self._scalar_is_positive = tuple(bool(s.get("positive")) for s in scalar_decls)
        self._scalar_is_float = tuple(s.get("dtype") == "float64" for s in scalar_decls)
        extra_slots = (
            (0, 1)
            if (self._column_template or self.reduction_context is not None)
            and self._num_scalars >= 2
            else ()
        )
        self._geom_slots = validation.geometry_scalar_slots(
            semantic, self.layouts, extra_slots=extra_slots
        )
        self._fast_key_slots = _semantic_key_slots(semantic, self._geom_slots)
        self._bridged_key_slots = self._geom_slots
        self._fast_enabled = bool(
            self._fast_init(
                kernels.device_index(device),
                self._num_tensors,
                self._num_scalars,
                self._fast_key_slots,
                self._scalar_is_float,
                self._scalar_is_positive,
                self._bridged_key_slots,
            )
        )
        if self._diagnostic_bypass:
            self._fast_bypass_enter()

    @property
    def policy(self):
        return self._policy

    @policy.setter
    def policy(self, value):
        with self._lock:
            if value == self._policy:
                return
            self._policy = value
            is_diag = value.endswith("_diagnostic")
            if is_diag != self._diagnostic_bypass:
                if is_diag:
                    self._fast_bypass_enter()
                else:
                    self._fast_bypass_exit()
                self._diagnostic_bypass = is_diag
            self._on_selection_mutate()

    def _winner_id(self, compiled_winner):
        wid = self._winner_ids.get(compiled_winner)
        if wid is not None:
            return wid
        with self._lock:
            wid = self._winner_ids.get(compiled_winner)
            if wid is None:
                wid = len(self._winners_by_id)
                self._winners_by_id.append(compiled_winner)
                self._winner_ids[compiled_winner] = wid
            return wid

    @property
    def last(self):
        wid = self._fast_last_winner_id()
        if wid:
            return self._winners_by_id[wid]
        return self._last

    @last.setter
    def last(self, value):
        self._last = value
        if value is None:
            self._fast_set_last_winner(0)
        else:
            self._fast_set_last_winner(self._winner_id(value))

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
        return self._selection_hits_counter.value + self._fast_selection_hits()

    @selection_hits.setter
    def selection_hits(self, value):
        self._selection_hits_counter.set(value)
        self._fast_reset_selection_hits()

    def _on_selection_mutate(self):
        with self._lock:
            self._selection_version += 1
            self._fast_dispatch.clear()
            self._fast_dispatch_order.clear()
            self._fast_dispatch_snap = (self._selection_version, {})
            self._baseline_fast = None
            self._fast_invalidate(self._selection_version)

    def _try_register_fast(
        self,
        expected_version,
        compiled_winner,
        scalars,
        tensors,
        *,
        count_selection_hit,
    ):
        if not self._fast_enabled or self._diagnostic_bypass or tracing():
            return
        if isinstance(compiled_winner, kernels.CompiledKernel):
            self._try_register_native_fast(
                expected_version,
                compiled_winner,
                scalars,
                tensors,
                count_selection_hit=count_selection_hit,
            )
        elif isinstance(compiled_winner, bridged.BridgedCompiled):
            self._try_register_bridged_fast(
                expected_version,
                compiled_winner,
                scalars,
                tensors,
                count_selection_hit=count_selection_hit,
            )

    def _try_register_bridged_fast(
        self,
        expected_version,
        compiled_winner,
        scalars,
        tensors,
        *,
        count_selection_hit,
    ):
        bk = compiled_winner.kernel
        if (
            not bk._fast_enabled
            or bk._external_launch_check
            or not set(bk._fast_key_slots).issubset(self._bridged_key_slots)
            or _capturing(self.device)
        ):
            return
        if len(scalars) != self._num_scalars or len(tensors) != self._num_tensors:
            return
        lk = bk.contract
        try:
            packed = validation.pack_scalars(
                scalars, lk._float, lk._positive, check_domain=True
            )
        except (TypeError, ValueError, OverflowError):
            return
        (
            _layouts,
            n,
            _expected,
            _storage_spans,
            _span_elems,
            _grid,
            span_bytes,
            _views,
        ) = lk._layout(packed)
        if not n:
            return
        ptrs = tuple(t.data_ptr() for t in tensors)
        built = bk._build_bridged_fast_contract(packed, tensors, ptrs, span_bytes)
        if built is None:
            return
        key_vals = tuple(packed[i] for i in self._bridged_key_slots)
        align_key = tuple(ALIGN_CLASS[p & 15] for p in ptrs)
        (
            logical_n,
            tensor_specs,
            hid,
            launch_ptr,
            err_ptr,
            err_cls,
            launch_indices,
            launch_spans,
            pass_scalars,
            rec_default,
        ) = built
        self._fast_register_bridged(
            expected_version,
            self._winner_id(compiled_winner),
            logical_n,
            key_vals,
            align_key,
            tensor_specs,
            hid,
            launch_ptr,
            err_ptr,
            err_cls,
            launch_indices,
            launch_spans,
            pass_scalars,
            rec_default,
            1 if count_selection_hit else 0,
            bk,
        )

    def _try_register_native_fast(
        self,
        expected_version,
        compiled_winner,
        scalars,
        tensors,
        *,
        count_selection_hit,
    ):
        if (
            not self._fast_enabled
            or self._diagnostic_bypass
            or not isinstance(compiled_winner, kernels.CompiledKernel)
            or tracing()
        ):
            return
        lk = compiled_winner.kernel
        if (
            not lk._fast_enabled
            or lk._external_launch_check
            or not set(lk._fast_key_slots).issubset(self._fast_key_slots)
        ):
            return
        if len(scalars) != self._num_scalars or len(tensors) != self._num_tensors:
            return
        try:
            packed = validation.pack_scalars(
                scalars, lk._float, lk._positive, check_domain=True
            )
        except (TypeError, ValueError, OverflowError):
            return
        (
            _layouts,
            n,
            _expected,
            _storage_spans,
            span_elems_tuple,
            grid,
            _span_bytes,
            _views,
        ) = lk._layout(packed)
        if not n or not grid:
            return
        info = lk._eval_info_scalars(packed)
        entry = lk._metadata_snap.get((span_elems_tuple, info))
        if entry is None or not entry.complete:
            return
        built = lk._build_native_contract(packed, entry)
        if built is None:
            return
        key_vals = tuple(packed[i] for i in self._fast_key_slots)
        align_key = tuple(ALIGN_CLASS[t.data_ptr() & 15] for t in tensors)
        (
            logical_n,
            specs,
            handle_val,
            launch_ptr,
            grid_val,
            block_val,
            shared_val,
            meta_tensor,
            rec_default,
        ) = built
        self._fast_register_native(
            expected_version,
            self._winner_id(compiled_winner),
            logical_n,
            key_vals,
            align_key,
            specs,
            handle_val,
            launch_ptr,
            grid_val,
            block_val,
            shared_val,
            meta_tensor,
            rec_default,
            1 if count_selection_hit else 0,
            lk,
        )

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

    def _bridge_contract(self):
        """Lightweight validation-only LoadedKernel contract built directly from
        ``self.semantic`` and ``self.baseline_plan`` without invoking Rust/NVRTC
        or loading a CUDA module."""
        if self._bridge_contract_cache is None:
            from cubecl_torch.compiler import binding
            from cubecl_torch.runtime.artifact import KernelArtifact
            from cubecl_torch.runtime.launch import LoadedKernel

            dev_idx = kernels.device_index(self.device)
            descriptor.validate(self.semantic)
            fields = binding.bind(self.semantic, self.baseline_plan.to_dict())
            contract_artifact = KernelArtifact(
                ptx=b"", entry="", provenance={}, **fields
            )
            self._bridge_contract_cache = LoadedKernel.contract_only(
                contract_artifact,
                self.device,
                resources=_device_resources(dev_idx),
            )
        return self._bridge_contract_cache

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
                    self._bridge_contract(),
                    numerics=self.numerics,
                )
            elif plan.strategy == FUSED_REDUCE:
                self.compiled[plan] = bridged.FusedCompiled(
                    self.semantic,
                    plan,
                    self.layouts,
                    self._bridge_contract(),
                    numerics=self.numerics,
                )
            elif plan.strategy == CUBEK_REDUCE:
                # The frozen plan's launch contract guards the bridged kernel.
                self.compiled[plan] = bridged.BridgedCompiled(
                    self.semantic,
                    plan,
                    self._bridge_contract(),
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

    def _call_slow(self, scalars, *tensors):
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
                        self._try_register_fast(
                            snap_version,
                            compiled_winner,
                            scalars,
                            tensors,
                            count_selection_hit=True,
                        )
                        return result
        elif (policy == "baseline" or self.effect_bypass) and not policy.endswith(
            "_diagnostic"
        ):
            baseline_fast = self._baseline_fast
            if baseline_fast is not None:
                ver = self._selection_version
                if self.last is not baseline_fast:
                    self.last = baseline_fast
                result = baseline_fast(scalars, *tensors)
                self._try_register_fast(
                    ver,
                    baseline_fast,
                    scalars,
                    tensors,
                    count_selection_hit=False,
                )
                return result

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

                    target = _device_resources(kernels.device_index(self.device))
                    why = structural_reason(
                        plan, self.semantic, scalars, tensors, target
                    )
                    if why:
                        raise ValueError("unsupported diagnostic physical plan: " + why)
                    self.last = self.compile(plan)
                    return self.last(scalars, *tensors)

            version = self._selection_version
            bypass = True
            store_selection = False
            fast_key = None
            # Delegate malformed argument counts or runtime scalars directly to
            # baseline's unified contract validator so exact LaunchContractError
            # is always raised rather than leaking raw TypeError/ValueError.
            if len(scalars) != self._num_scalars or len(tensors) != self._num_tensors:
                baseline = self.compile(self.baseline_plan)
                self.last = baseline
                compiled_winner = baseline
                launch_scalars = scalars
            else:
                try:
                    packed = validation.pack_scalars(
                        scalars,
                        self._scalar_is_float,
                        self._scalar_is_positive,
                        check_domain=True,
                    )
                except (TypeError, ValueError, OverflowError):
                    baseline = self.compile(self.baseline_plan)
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
                            zip(scalars, self._scalar_is_float, strict=True)
                        )
                    )
                    launch_scalars = norm_scalars
                    domain_error = False
                    if policy == "baseline" or self.effect_bypass:
                        bypass = True
                        contract = None
                    else:
                        contract = self._bridge_contract()
                        try:
                            zero_geom = contract.geometry(norm_scalars) == 0
                        except RuleDomainError:
                            domain_error = True
                            zero_geom = False
                        bypass = zero_geom
                    if domain_error:
                        # Delegate RuleDomainError directly to baseline's launch
                        # validator without recording a misleading tuning_bypass.
                        baseline = self.compile(self.baseline_plan)
                        self.last = baseline
                        compiled_winner = baseline
                        bypass = True
                    elif bypass:
                        baseline = self.compile(self.baseline_plan)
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
                                        contract.resources,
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
                            store_selection = True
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
                                elif self.read_write_deterministic:
                                    if self.semantic["schema"] == 3:
                                        winner = read_write_reduction_plan(
                                            self.semantic, norm_scalars, plans
                                        )
                                        rw_reason = "read_write/partial_write deterministic native reduction plan"
                                    else:
                                        winner = pointwise_deterministic_plan(plans)
                                        rw_reason = "read_write/partial_write deterministic max-legal 16B vector plan"
                                    EVENTS.append(
                                        {
                                            "event": "tuning_bypass",
                                            "key": key,
                                            "reason": rw_reason,
                                            "winner": winner.to_dict(),
                                        }
                                    )
                                elif self.pure_rng_deterministic:
                                    winner = max(
                                        plans,
                                        key=lambda p: (p.vector_width, p.units),
                                    )
                                    EVENTS.append(
                                        {
                                            "event": "tuning_bypass",
                                            "key": key,
                                            "reason": "pure RNG deterministic max-legal 16B vector plan",
                                            "winner": winner.to_dict(),
                                        }
                                    )
                                elif self.indirect_reduction_deterministic:
                                    winner = indirect_reduction_plan(
                                        self.semantic, norm_scalars, plans
                                    )
                                    EVENTS.append(
                                        {
                                            "event": "tuning_bypass",
                                            "key": key,
                                            "reason": "indirect reduction deterministic scalar plan",
                                            "winner": winner.to_dict(),
                                        }
                                    )
                                elif _capturing(self.device):
                                    # Never run GPU benchmarking, host sync, or
                                    # .item() reads inside CUDA graph capture;
                                    # run the policy-preserving fallback plan
                                    # without polluting _selections/_fast_dispatch.
                                    winner = _policy_fallback_plan(self.semantic, plans)
                                    store_selection = False
                                    EVENTS.append(
                                        {
                                            "event": "tuning_bypass",
                                            "key": key,
                                            "reason": "cuda_graph_capture_without_warmup",
                                            "winner": winner.to_dict(),
                                        }
                                    )
                                elif (
                                    self.semantic["schema"] == 3
                                    and COLUMN_REDUCTION_DETERMINISTIC
                                    and INJECTED_TIMINGS is None
                                    and not welford_reduction(self.semantic)
                                    and not prod_reduction(self.semantic)
                                    and not online_softmax_reduction(self.semantic)
                                    and (
                                        col_winner
                                        := column_reduction_deterministic_plan(
                                            self.semantic, norm_scalars, plans
                                        )
                                    )
                                    is not None
                                ):
                                    winner = col_winner
                                    EVENTS.append(
                                        {
                                            "event": "tuning_bypass",
                                            "key": key,
                                            "reason": "column reduction deterministic coalesced_columns plan",
                                            "winner": winner.to_dict(),
                                        }
                                    )
                                elif (
                                    self.semantic["schema"] != 3
                                    and not self._column_template
                                    and POINTWISE_DETERMINISTIC
                                    and INJECTED_TIMINGS is None
                                ):
                                    winner = pointwise_deterministic_plan(plans)
                                    EVENTS.append(
                                        {
                                            "event": "tuning_bypass",
                                            "key": key,
                                            "reason": "pure pointwise deterministic max-legal 16B vector plan",
                                            "winner": winner.to_dict(),
                                        }
                                    )
                                else:
                                    baseline = self.compile(self.baseline_plan)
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
                                if store_selection:
                                    self._selections._set_new_internal(key, winner)
                            else:
                                winner = self._selections[key]
                                self._selection_hits_counter.inc()
                                if tracing():
                                    EVENTS.append(
                                        {"event": "selection_hit", "key": key}
                                    )
                            compiled_winner = self.compile(winner)
                            if store_selection and fast_key is not None:
                                self._publish_fast(
                                    version, fast_key, (compiled_winner, key)
                                )
                            if self.last is not compiled_winner:
                                self.last = compiled_winner
        result = compiled_winner(launch_scalars, *tensors)
        if policy == "first_use" and not self.effect_bypass:
            if not bypass and store_selection and fast_key is not None:
                self._try_register_fast(
                    version,
                    compiled_winner,
                    launch_scalars,
                    tensors,
                    count_selection_hit=True,
                )
        elif (policy == "baseline" or self.effect_bypass) and not policy.endswith(
            "_diagnostic"
        ):
            if self._baseline_fast is compiled_winner:
                self._try_register_fast(
                    version,
                    compiled_winner,
                    launch_scalars,
                    tensors,
                    count_selection_hit=False,
                )
        return result

    def select(self, key, key_data, plans, rejected, scalars, tensors, baseline):
        directory = artifact_cache.cache_root() / "tuning" / key
        directory.mkdir(parents=True, exist_ok=True)
        choices = [Choice(p) for p in plans]
        details = directory / "selection.json"
        cache = TimingCache(directory / "timings.json", self.identity)
        with artifact_cache.file_lock(directory / ".lock"):
            rows = None
            fallback = _policy_fallback_plan(self.semantic, plans)
            winner = fallback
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
                # Verify purity structurally instead of comparing process-global
                # torch.cuda.get_rng_state(), which concurrent training threads
                # on the same GPU legitimately advance.
                assert not (self.semantic.get("effects") or {}).get("rng")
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
            if semantic.get("kind") == "scan":
                from cubecl_torch.inductor.bridged import BridgedScanKernel

                CACHE[key] = BridgedScanKernel(semantic, device, numerics=numerics)
            elif semantic.get("kind") == "sort":
                from cubecl_torch.inductor.bridged import BridgedSortKernel

                CACHE[key] = BridgedSortKernel(semantic, device, numerics=numerics)
            else:
                CACHE[key] = AutotunedKernel(
                    semantic,
                    device,
                    policy,
                    reduction_context=reduction_context,
                    numerics=numerics,
                    layouts=layouts,
                )
        return CACHE[key]
