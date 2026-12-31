"""Inductor kernel and scheduling: replay fused nodes into a typed descriptor.

The kernel records one scalar SSA value per CUDA unit; ``codegen_kernel``
serializes the records with buffer layouts and runtime scalars into the
descriptor that ``cubecl_compile`` (``tuning.compile_kernel``) builds. What may
reach this code is decided earlier, in ``admission``.
"""

import contextlib
import functools
import itertools
import json
import operator
import time
import traceback

import sympy
import torch
from sympy.logic.boolalg import BooleanFalse, BooleanTrue
from torch._inductor import config
from torch._inductor.choices import InductorChoices
from torch._inductor.codegen.common import (
    BackendFeature,
    InplacedBuffer,
    RemovedArg,
)
from torch._inductor.codegen.simd import CantSplit, SIMDKernel, SIMDScheduling
from torch._inductor.virtualized import OpsValue, OpsWrapper, V, ops
from torch._prims_common import get_computation_dtype
from torch.utils._ordered_set import OrderedSet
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
    safe_gcd,
)

from cubecl_torch.compiler import descriptor as descriptor_mod
from cubecl_torch.compiler.descriptor import MAX_BUFFERS, MAX_RANK
from cubecl_torch.compiler.errors import MalformedDescriptor, UnsupportedCubeCL
from cubecl_torch.compiler.indexing import (
    MAX_TYPES,
    MIN_TYPES,
    PRED_CMP_TYPES,
    encode,
    is_positive_domain,
)
from cubecl_torch.compiler.nvrtc import Numerics
from cubecl_torch.compiler.plan import PhysicalKernelPlan, ReductionPlan
from cubecl_torch.inductor import diagnostics
from cubecl_torch.inductor.admission import (
    ARG_INDEX_REDUCTIONS,
    ARG_REDUCTIONS,
    ARG_WITH_VALUE,
    ARITHMETIC,
    FLOATS,
    FP8,
    INTEGERS,
    MAX_SCALARS,
    OP_RULES,
    STORAGE,
    VALUES,
    WELFORD,
    atomic_add_supported,
    fusion_allowed,
    has_value_only_sympy_ops,
    prove_positive_divisor,
    reduction_supported,
    scalar_input,
)
from cubecl_torch.inductor.diagnostics import TraceLog
from cubecl_torch.inductor.ops_codegen import (  # noqa: F401
    DTYPES,
    FLOAT_BITS,
    FP8_OVERFLOW_POLICY,
    CubeCLOps,
    CubeCLValue,
    canonical_region,
    compute_bits,
    fill,
    float_bits,
    from_bits,
    integral,
    integral_to_int,
    json_float,
    promoted,
)

TRACE = TraceLog()


def _exact_floordiv(numerator, denominator):
    """Divide when ``statically_known_multiple_of(numerator, denominator)`` holds.

    PyTorch's ``FloorDiv.eval`` only cancels factors via ``simple_floordiv_gcd``
    unless ``denominator`` is a ``sympy.Add``, leaving expressions such as
    ``FloorDiv(2048 * s**2, s)`` unsimplified even after
    ``SizeVarAllocator.statically_known_multiple_of`` proved exact divisibility
    via ``safe_gcd``. Cancelling with ``safe_gcd`` keeps the remaining extent in
    polynomial form for subsequent range splits in 1D flat tiling.
    """
    quotient = FloorDiv(numerator, denominator)
    if isinstance(quotient, FloorDiv):
        try:
            gcd = safe_gcd(numerator, denominator)
        except sympy.PolynomialError:
            return quotient
        if gcd != 1 and gcd != 0:
            return FloorDiv(
                sympy.simplify(numerator / gcd),
                sympy.simplify(denominator / gcd),
            )
    return quotient


def _split_iteration_ranges_exact(groups, lengths):
    """Fallback to ``SIMDKernel._split_iteration_ranges`` with exact ``safe_gcd`` division."""
    if all(len(length) == 0 for length in lengths):
        return [[] for _ in groups], []

    sv = V.graph.sizevars
    new_ranges = [[] for _ in groups]
    remaining = [sv.simplify(g) for g in groups]
    var_count = itertools.count()

    def add_range(i, expr):
        expr = sv.simplify(expr)
        if not sv.statically_known_multiple_of(remaining[i], expr):
            raise CantSplit(remaining[i], expr)
        remaining[i] = _exact_floordiv(remaining[i], expr)
        new_ranges[i].append(expr)
        return next(var_count)

    def make_combined(sizes, idxs):
        if len(idxs) != len(sizes) + 1:
            raise AssertionError(
                f"expected len(idxs) == len(sizes) + 1, "
                f"got {len(idxs)} and {len(sizes) + 1}"
            )

        def getter(flat_vars):
            expr = flat_vars[idxs[0]]
            for s, idx in zip(sizes, idxs[1:], strict=True):
                expr = s * expr + flat_vars[idx]
            return expr

        return getter

    return_getters_groups = []
    current_group = 0
    for length_group in lengths:
        return_getters = []
        for size in length_group:
            if sv.statically_known_equals(size, 1):
                return_getters.append(lambda _: sympy.S.Zero)
                continue

            while current_group < len(remaining) and sv.statically_known_equals(
                remaining[current_group], 1
            ):
                current_group += 1

            if current_group + 2 < len(remaining) and sv.statically_known_gt(
                size, remaining[current_group] * remaining[current_group + 1]
            ):
                if not sv.statically_known_multiple_of(
                    size, remaining[current_group] * remaining[current_group + 1]
                ):
                    raise CantSplit(
                        size,
                        remaining[current_group] * remaining[current_group + 1],
                    )
                size1 = remaining[current_group]
                size2 = remaining[current_group + 1]
                size3 = _exact_floordiv(size, size1 * size2)
                return_getters.append(
                    make_combined(
                        [size2, size3],
                        [
                            add_range(current_group, size1),
                            add_range(current_group + 1, size2),
                            add_range(current_group + 2, size3),
                        ],
                    )
                )
            elif current_group + 1 < len(remaining) and (
                sv.statically_known_gt(size, remaining[current_group])
                or sv.statically_known_gt(FloorDiv(size, remaining[current_group]), 1)
            ):
                if not sv.statically_known_multiple_of(size, remaining[current_group]):
                    raise CantSplit(size, remaining[current_group])
                size1 = remaining[current_group]
                size2 = _exact_floordiv(size, remaining[current_group])
                return_getters.append(
                    make_combined(
                        [size2],
                        [
                            add_range(current_group, size1),
                            add_range(current_group + 1, size2),
                        ],
                    )
                )
            else:
                if current_group >= len(remaining):
                    raise CantSplit(size, 0)
                return_getters.append(
                    operator.itemgetter(add_range(current_group, size))
                )
        return_getters_groups.append(return_getters)

    if not all(V.graph.sizevars.guarding_hint_or_throw(s) == 1 for s in remaining):
        raise CantSplit(remaining, lengths)
    return new_ranges, return_getters_groups


class CubeCLKernel(SIMDKernel):
    overrides = CubeCLOps
    # Inputs beside at least one output, within descriptor.MAX_BUFFERS.
    supported_input_counts = tuple(range(MAX_BUFFERS))

    @staticmethod
    def _split_iteration_ranges(groups, lengths):
        try:
            return SIMDKernel._split_iteration_ranges(groups, lengths)
        except CantSplit:
            return _split_iteration_ranges_exact(groups, lengths)

    def __init__(self, *args, **kwargs):
        self.indirect_values = {}
        # Each reduction load's block layout by SSA id (and reduction-scope
        # store layouts keyed by ``f"store:{buf_idx}"`` after finalization).
        # Raw sympy indices are recorded during lowering and extracted read-only
        # in ``codegen_kernel`` so layout analysis never mutates ``runtime_symbols``.
        self.load_layouts = {}
        self._raw_load_indices = {}
        self._raw_store_indices = {}
        self.operations = []
        self.replay = []
        self.replay_stack = []
        self.semantic_cache = {}
        self.runtime_symbols = []
        self.positive_runtime_symbols = set()
        self._masked_depth = 0
        self._scan_cache = {}
        self._has_scan = False
        self._sort_cache = {}
        self._has_sort = False
        super().__init__(*args, **kwargs)
        # Descriptor/address arithmetic always uses signed i64, independently of
        # the common SIMD feature probe's conservative 32-bit specialization guards.
        self._index_dtype = torch.int64
        self.reduction_kernel = self.features.is_reduction()
        if self.reduction_kernel:
            # Gate Inductor's decide_inplace_update (scheduler.py:1538) off for
            # reduction kernels so dead-intermediate reuse never displaces CubeK
            # bridge plans or merges two stores to one reduction output (4z8.31).
            # User-visible in-place reductions (4z8.9) still lower via
            # mutation_real_name into unified read_write slots.
            self.mutations = None
        expected = {"x", "r0_"} if self.reduction_kernel else {"x"}
        if set(self.numels) != expected:
            raise UnsupportedCubeCL(
                "unsupported physical schedule: one outer and one reduction range"
            )
        self.physical_plan = (
            ReductionPlan() if self.reduction_kernel else PhysicalKernelPlan()
        )

    def _reject_advanced(self, *args, **kwargs):
        raise UnsupportedCubeCL("partial reduction kernels unsupported")

    partial_accumulate = _reject_advanced

    def scan(self, dtypes, combine_fn, values):
        if self._masked_depth > 0:
            raise UnsupportedCubeCL("ops.scan inside ops.masked is unsupported")
        if not self.inside_reduction:
            raise UnsupportedCubeCL("ops.scan requires reduction iteration domain")
        if self._has_sort:
            raise UnsupportedCubeCL("cannot mix scan and sort in one kernel")
        dtypes = tuple(dtypes)
        if not (1 <= len(dtypes) <= 4):
            raise UnsupportedCubeCL(
                f"scan tuple arity {len(dtypes)} outside supported range 1..=4"
            )
        if not isinstance(values, (tuple, list)) or len(values) != len(dtypes):
            raise UnsupportedCubeCL("scan values tuple length mismatch")
        for dt, v in zip(dtypes, values, strict=True):
            if dt not in VALUES:
                raise UnsupportedCubeCL(f"unsupported scan dtype {dt}")
            if not isinstance(v, CubeCLValue) or v.semantic_dtype not in VALUES:
                raise UnsupportedCubeCL(
                    f"unsupported scan input dtype {getattr(v, 'semantic_dtype', v)}"
                )

        upcast = bool(config.triton.codegen_upcast_to_fp32)
        compute_dtypes = tuple(
            torch.float32 if (upcast and dt in (torch.float16, torch.bfloat16)) else dt
            for dt in dtypes
        )
        cast_values = tuple(
            self.convert(v, cdt, semantic=dt)
            for v, cdt, dt in zip(values, compute_dtypes, dtypes, strict=True)
        )

        # Record pure associative combine_fn in an isolated scoped SSA sub-recorder.
        outer_ops, outer_cache, outer_cse, outer_indirect = (
            self.operations,
            self.semantic_cache,
            self.cse,
            self.indirect_values,
        )
        from torch._inductor.codegen.common import CSE

        self.operations = []
        self.semantic_cache = {}
        self.cse = CSE(name_prefix="__sc_tmp")
        self.indirect_values = {}
        try:
            from torch.utils._sympy.value_ranges import ValueRanges

            lhs_vars = []
            rhs_vars = []
            for i, (cdt, dt) in enumerate(zip(compute_dtypes, dtypes, strict=True)):
                lv = CubeCLValue(
                    f"__scan_lhs_{i}", ValueRanges.unknown(), dtype=cdt, shape=()
                )
                lv.semantic_dtype = dt
                rv = CubeCLValue(
                    f"__scan_rhs_{i}", ValueRanges.unknown(), dtype=cdt, shape=()
                )
                rv.semantic_dtype = dt
                lhs_vars.append(lv)
                rhs_vars.append(rv)
            with V.set_ops_handler(self.overrides()):
                raw_outs = combine_fn(tuple(lhs_vars), tuple(rhs_vars))
            if not isinstance(raw_outs, (tuple, list)) or len(raw_outs) != len(dtypes):
                raise UnsupportedCubeCL("scan combine_fn output tuple length mismatch")
            combine_out_ids = []
            for out_v, cdt, dt in zip(raw_outs, compute_dtypes, dtypes, strict=True):
                val = out_v.value if isinstance(out_v, OpsValue) else out_v
                if not isinstance(val, CubeCLValue):
                    val = CubeCLOps.constant(val, dt)
                val = self.convert(val, cdt, semantic=dt)
                combine_out_ids.append(val.ssa)
            combine_ops = self.operations
        finally:
            self.operations, self.semantic_cache, self.cse, self.indirect_values = (
                outer_ops,
                outer_cache,
                outer_cse,
                outer_indirect,
            )

        forbidden_combine = frozenset(
            {
                "load",
                "store",
                "atomic_add",
                "rand",
                "randn",
                "randint64",
                "bucketize",
                "indirect",
                "reduction",
                "reduction_component",
                "scan",
                "sort",
                "masked",
                "index_expr",
            }
        )

        def _check_pure(op_list):
            for op in op_list:
                if (
                    op.get("op") in forbidden_combine
                    or "buffer_name" in op
                    or "buffer" in op
                    or op.get("index") is not None
                ):
                    raise UnsupportedCubeCL(
                        f"impure op {op.get('op')!r} forbidden inside scan combine_fn"
                    )
                if isinstance(op.get("body"), list):
                    _check_pure(op["body"])

        _check_pure(combine_ops)

        cache_key = (
            tuple(DTYPES[cdt] for cdt in compute_dtypes),
            tuple(v.ssa for v in cast_values),
            json.dumps(combine_ops, sort_keys=True),
            tuple(combine_out_ids),
        )
        cached = self._scan_cache.get(cache_key)
        if cached is not None:
            return cached
        if self._scan_cache:
            raise UnsupportedCubeCL("multiple distinct scans in one kernel unsupported")

        result_vars = []
        for cdt, dt in zip(compute_dtypes, dtypes, strict=True):
            rv = self.cse.newvar(dtype=cdt, shape=())
            rv.semantic_dtype = dt
            result_vars.append(rv)
        result_tuple = tuple(result_vars)
        scan_id = f"scan_{len(self.operations)}"
        self.operations.append(
            {
                "id": scan_id,
                "op": "scan",
                "args": [v.ssa for v in cast_values],
                "dtypes": [DTYPES[cdt] for cdt in compute_dtypes],
                "output_ids": [rv.ssa for rv in result_tuple],
                "combine_lhs_ids": [lv.ssa for lv in lhs_vars],
                "combine_rhs_ids": [rv.ssa for rv in rhs_vars],
                "combine_ops": combine_ops,
                "combine_out_ids": combine_out_ids,
            }
        )
        self._scan_cache[cache_key] = result_tuple
        self._has_scan = True
        return result_tuple

    def sort(self, dtypes, values, stable, descending):
        if self._masked_depth > 0:
            raise UnsupportedCubeCL("ops.sort inside ops.masked is unsupported")
        if not self.inside_reduction:
            raise UnsupportedCubeCL("ops.sort requires reduction iteration domain")
        if self._has_scan:
            raise UnsupportedCubeCL("cannot mix scan and sort in one kernel")
        dtypes = tuple(dtypes)
        if (
            len(dtypes) != 2
            or not isinstance(values, (tuple, list))
            or len(values) != 2
        ):
            raise UnsupportedCubeCL("sort requires (value, index) pair of length 2")
        val_dt, idx_dt = dtypes
        val_v, idx_v = values
        if (
            val_dt not in VALUES
            or not isinstance(val_v, CubeCLValue)
            or val_v.semantic_dtype not in VALUES
        ):
            raise UnsupportedCubeCL(f"unsupported sort value dtype {val_dt}")
        if (
            idx_dt not in INTEGERS
            or idx_dt == torch.bool
            or not isinstance(idx_v, CubeCLValue)
            or idx_v.semantic_dtype not in INTEGERS
            or idx_v.semantic_dtype == torch.bool
        ):
            raise UnsupportedCubeCL(f"unsupported sort index dtype {idx_dt}")

        upcast = bool(config.triton.codegen_upcast_to_fp32)
        val_cdt = (
            torch.float32
            if (upcast and val_dt in (torch.float16, torch.bfloat16))
            else val_dt
        )
        idx_cdt = idx_dt
        cast_val = self.convert(val_v, val_cdt, semantic=val_dt)
        cast_idx = self.convert(idx_v, idx_cdt, semantic=idx_dt)

        cache_key = (
            (val_cdt, idx_cdt),
            (cast_val.ssa, cast_idx.ssa),
            bool(stable),
            bool(descending),
        )
        cached = self._sort_cache.get(cache_key)
        if cached is not None:
            return cached
        if self._sort_cache:
            raise UnsupportedCubeCL("multiple distinct sorts in one kernel unsupported")

        rv_val = self.cse.newvar(dtype=val_cdt, shape=())
        rv_val.semantic_dtype = val_dt
        rv_idx = self.cse.newvar(dtype=idx_cdt, shape=())
        rv_idx.semantic_dtype = idx_dt
        sort_id = f"sort_{len(self.operations)}"
        self.operations.append(
            {
                "id": sort_id,
                "op": "sort",
                "args": [cast_val.ssa, cast_idx.ssa],
                "dtypes": [DTYPES[val_cdt], DTYPES[idx_cdt]],
                "output_ids": [rv_val.ssa, rv_idx.ssa],
                "stable": bool(stable),
                "descending": bool(descending),
            }
        )
        result_tuple = (rv_val, rv_idx)
        self._sort_cache[cache_key] = result_tuple
        self._has_sort = True
        return result_tuple

    def bucketize(
        self,
        values,
        boundaries,
        boundary_indices,
        indexing_dtype,
        right,
        sorter=None,
        sorter_indices=None,
    ):
        if indexing_dtype not in (torch.int32, torch.int64):
            raise UnsupportedCubeCL(
                f"bucketize indexing_dtype unsupported: {indexing_dtype}"
            )
        if not isinstance(values, CubeCLValue) or values.semantic_dtype not in VALUES:
            raise UnsupportedCubeCL(
                f"bucketize values dtype unsupported: {getattr(values, 'semantic_dtype', values)}"
            )
        b_name, b_size, b_stor, b_stride = boundaries
        b_dtype = self.check_buffer(b_name)
        if b_dtype not in VALUES:
            raise UnsupportedCubeCL(
                f"bucketize boundaries dtype unsupported: {b_dtype}"
            )
        if indexing_dtype == torch.int32 and V.graph.sizevars.statically_known_gt(
            sympy.sympify(b_size), (1 << 31) - 1
        ):
            raise UnsupportedCubeCL(
                "bucketize boundaries_size exceeds int32 output range"
            )
        self.args.input(b_name)
        cmp_semantic = torch.promote_types(values.semantic_dtype, b_dtype)
        cmp_dtype = get_computation_dtype(cmp_semantic)
        # Preserve PyTorch eager promotion rounding for mixed int/fp16 and
        # int/bf16 comparisons (e.g. int32(2049) -> float16(2048.0)) before
        # widening to the FP32 computation dtype.
        val_sem = (
            self.convert(values, cmp_semantic, semantic=cmp_semantic)
            if cmp_semantic in (torch.float16, torch.bfloat16)
            and values.dtype != cmp_semantic
            else values
        )
        val_cmp = self.convert(val_sem, cmp_dtype, semantic=cmp_semantic)
        if isinstance(boundary_indices, (int, sympy.Integer)):
            b_idx_val = CubeCLOps.constant(int(boundary_indices), torch.int64)
        else:
            b_idx_val = self.convert(boundary_indices, torch.int64)
        op_args = [val_cmp, b_idx_val]
        fields = {
            "compare_dtype": DTYPES[cmp_dtype],
            "compare_semantic_dtype": DTYPES[cmp_semantic],
            "right": bool(right),
            "boundaries_buffer_name": b_name,
            "boundaries_size": self.check_index(sympy.sympify(b_size)),
            "boundaries_storage_size": self.check_index(sympy.sympify(b_stor)),
            "boundaries_stride": self.check_index(sympy.sympify(b_stride)),
        }
        if sorter is not None:
            s_name, s_stride = sorter
            s_dtype = self.check_buffer(s_name)
            if s_dtype not in INTEGERS or s_dtype == torch.bool:
                raise UnsupportedCubeCL(
                    f"bucketize sorter dtype unsupported: {s_dtype}"
                )
            self.args.input(s_name)
            s_stor = V.graph.get_buffer(s_name).get_layout().storage_size()
            if isinstance(sorter_indices, (int, sympy.Integer)):
                s_idx_val = CubeCLOps.constant(int(sorter_indices), torch.int64)
            else:
                s_idx_val = self.convert(sorter_indices, torch.int64)
            op_args.append(s_idx_val)
            fields.update(
                sorter_buffer_name=s_name,
                sorter_storage_size=self.check_index(sympy.sympify(s_stor)),
                sorter_stride=self.check_index(sympy.sympify(s_stride)),
            )
        return self.emit(
            "bucketize",
            *op_args,
            dtype=indexing_dtype,
            semantic=indexing_dtype,
            **fields,
        )

    def dtype_to_str(self, dtype):
        if dtype in (torch.int32, torch.int64):
            return "index"
        if dtype == torch.float32:
            return "float32"
        if dtype == torch.float64:
            return "float64"
        raise UnsupportedCubeCL(f"dtype {dtype}")

    def record_op_trace(self, name, args, kwargs, result=None):
        # Inductor calls this after every op; the replay is part of the
        # "kernel" trace event, recorded only while tracing.
        if not diagnostics.tracing():
            return

        def display(v):
            return (
                {
                    "ssa": v.ssa,
                    "dtype": str(v.dtype),
                    "shape": (),
                    "mask": "logical_in_bounds",
                }
                if isinstance(v, CubeCLValue)
                else str(v)
            )

        self.replay.append(
            {
                "op": name,
                "args": [display(v) for v in args],
                "kwargs": {k: display(v) for k, v in kwargs.items()},
                "result": display(result),
            }
        )

    def create_cse_var(self, name, bounds, dtype=None, shape=None):
        if dtype not in (*VALUES, *FP8) or shape not in (None, ()):
            raise UnsupportedCubeCL(f"CSE dtype/shape {dtype}/{shape}")
        return CubeCLValue(name, bounds, dtype, ())

    def emit(self, op, *args, dtype=torch.float32, semantic=None, **fields):
        if any(not isinstance(x, CubeCLValue) for x in args):
            raise UnsupportedCubeCL(f"untyped operands for {op}")
        semantic = semantic or dtype
        record = {
            "op": op,
            "args": [x.ssa for x in args],
            "dtype": DTYPES[dtype],
            "semantic_dtype": DTYPES[semantic],
            **fields,
        }
        key = json.dumps(
            canonical_region(record) if "body" in record else record, sort_keys=True
        )
        if key in self.semantic_cache:
            value = self.semantic_cache[key]
            value.use_count += 1
            return value
        value = self.cse.newvar(dtype=dtype, shape=())
        value.semantic_dtype = semantic
        self.operations.append({"id": value.ssa, **record})
        self.semantic_cache[key] = value
        return value

    def convert(self, x, dtype, semantic=None):
        semantic = semantic or dtype
        if dtype == x.dtype and semantic == x.semantic_dtype:
            return x
        if (x.dtype == torch.float64 and dtype in FP8) or (
            x.dtype in FP8 and dtype == torch.float64
        ):
            raise UnsupportedCubeCL(
                f"conversion between float64 and {dtype if x.dtype == torch.float64 else x.dtype} is unsupported"
            )
        if dtype in FP8:
            # Never emit a same-format FP8 cast (forbidden at IR boundary).
            if x.dtype == dtype:
                return x
            return self.emit(
                "cast",
                x,
                dtype=dtype,
                semantic=semantic,
                overflow=FP8_OVERFLOW_POLICY[dtype],
            )
        # Even same-compute-type semantic transitions have explicit typed records.
        return self.emit("cast", x, dtype=dtype, semantic=semantic)

    def operation(self, name, *args):
        if name == "where":
            mask, x, y = args
            if not hasattr(mask, "ssa"):
                mask = CubeCLOps.constant(mask, torch.bool)
            if mask.dtype != torch.bool:
                raise UnsupportedCubeCL("where predicate must be bool")
            typed_val = next((v for v in (x, y) if hasattr(v, "ssa")), None)
            if typed_val is None:
                raise UnsupportedCubeCL("where requires a typed value operand")
            x = (
                x
                if hasattr(x, "ssa")
                else CubeCLOps.constant(x, typed_val.semantic_dtype)
            )
            y = (
                y
                if hasattr(y, "ssa")
                else CubeCLOps.constant(y, typed_val.semantic_dtype)
            )
            if x.semantic_dtype in FP8 or y.semantic_dtype in FP8:
                if x.semantic_dtype != y.semantic_dtype:
                    raise UnsupportedCubeCL(
                        f"where over FP8 requires matching dtypes ({x.semantic_dtype}, {y.semantic_dtype})"
                    )
                fp8_dtype = x.semantic_dtype
                return self.emit(
                    name,
                    mask,
                    self.convert(x, fp8_dtype),
                    self.convert(y, fp8_dtype),
                    dtype=fp8_dtype,
                    semantic=fp8_dtype,
                )
            semantic = torch.promote_types(x.semantic_dtype, y.semantic_dtype)
            dtype = get_computation_dtype(semantic)
            return self.emit(
                name,
                mask,
                self.convert(x, dtype),
                self.convert(y, dtype),
                dtype=dtype,
                semantic=semantic,
            )
        # A Python scalar operand takes the first typed operand's dtype.
        typed = next((x for x in args if hasattr(x, "ssa")), None)
        if typed is None:
            raise UnsupportedCubeCL("operation requires a typed operand")
        args = tuple(
            x if hasattr(x, "ssa") else CubeCLOps.constant(x, typed.semantic_dtype)
            for x in args
        )
        allowed, result, reason = OP_RULES.get(name, ARITHMETIC)
        semantic = functools.reduce(
            torch.promote_types, (x.semantic_dtype for x in args)
        )
        if semantic not in allowed:
            raise UnsupportedCubeCL(f"{name} over {semantic}: {reason}")
        dtype = get_computation_dtype(semantic)
        args = [self.convert(x, dtype, semantic=semantic) for x in args]
        if semantic == torch.bool and name in ("add", "mul"):
            name = "bitwise_or" if name == "add" else "bitwise_and"
        if result != "same":
            return self.emit(name, *args, dtype=result, semantic=result)
        return self.emit(name, *args, dtype=dtype, semantic=semantic)

    def _register_runtime_symbol(self, expr):
        if expr not in self.runtime_symbols:
            if len(self.runtime_symbols) >= MAX_SCALARS:
                raise UnsupportedCubeCL(
                    f"more than {MAX_SCALARS} runtime scalars unsupported"
                )
            self.runtime_symbols.append(expr)
            if isinstance(expr, sympy.Symbol):
                self.args.size(expr)
            else:
                for sym in sorted(expr.free_symbols, key=str):
                    self.args.size(sym)
        return self.runtime_symbols.index(expr)

    def symbol_slot(self, symbol):
        return self._register_runtime_symbol(symbol)

    def lift_positive_divisor(self, divisor, *, forbidden=frozenset()):
        raw = prove_positive_divisor(divisor, forbidden, install_guard=True)
        if raw is None:
            return None
        slot = self._register_runtime_symbol(raw)
        self.positive_runtime_symbols.add(raw)
        return {"op": "scalar", "slot": slot}

    def scalar_value(self, name):
        """A 0-d CPU float64 input read as a runtime scalar (Inductor's unspec arg).

        Its slot holds the buffer name; the wrapper passes ``name.item()``.
        """
        if name not in self.runtime_symbols:
            if len(self.runtime_symbols) >= MAX_SCALARS:
                raise UnsupportedCubeCL(
                    f"more than {MAX_SCALARS} runtime scalars unsupported"
                )
            self.runtime_symbols.append(name)
        return self.emit(
            "scalar_value",
            dtype=torch.float64,
            semantic=torch.float64,
            slot=self.runtime_symbols.index(name),
        )

    def scalar_declarations(self):
        if len(self.runtime_symbols) > MAX_SCALARS:
            raise UnsupportedCubeCL(
                f"more than {MAX_SCALARS} runtime scalars unsupported"
            )
        return [
            {"dtype": "float64", "id": i, "positive": False}
            if isinstance(s, str)
            else {
                "dtype": "int64",
                "id": i,
                "positive": s.is_positive is True or s in self.positive_runtime_symbols,
            }
            for i, s in enumerate(self.runtime_symbols)
        ]

    def _expand_range_expr(self, index):
        expanded = self.simplify_indexing(index)
        substitutions = {s: e.expr for s, e in self.range_tree_nodes.items()}
        # Range entries can reference other entries. Resolve until no range symbol remains.
        for _ in range(len(substitutions) + 1):
            new = expanded.xreplace(substitutions)
            if new == expanded:
                break
            expanded = new
        return expanded

    def _encode_expanded_index(self, expanded):
        if self.indirect_values:
            return self.indirect_index(expanded)
        if not self.reduction_kernel:
            lin = self.range_trees[0].index_sym()
            return encode(
                sympy.simplify(expanded),
                self.symbol_slot,
                lin,
                lift_positive_divisor=lambda d: self.lift_positive_divisor(
                    d, forbidden=frozenset((lin,))
                ),
            )
        outer, reduction = self.range_trees
        marker = sympy.Symbol("cubecl_reduction_coordinate", integer=True)
        lin = outer.index_sym()
        forbidden = frozenset((lin, marker))
        tree = encode(
            sympy.simplify(expanded.xreplace({reduction.index_sym(): marker})),
            lambda s: -1 if s == marker else self.symbol_slot(s),
            lin,
            lift_positive_divisor=lambda d: self.lift_positive_divisor(
                d, forbidden=forbidden
            ),
        )

        def replace(v):
            if v.get("op") == "scalar" and v.get("slot") == -1:
                return {"op": "reduction"}
            return {
                k: [replace(x) for x in a] if k == "args" else a for k, a in v.items()
            }

        return replace(tree)

    def check_index(self, index):
        return self._encode_expanded_index(self._expand_range_expr(index))

    def _forbidden_value_symbols(self):
        forbidden = {self.range_trees[0].index_sym()}
        if self.reduction_kernel:
            forbidden.add(self.range_trees[1].index_sym())
        forbidden.update(self.indirect_values.keys())
        return frozenset(forbidden)

    def _emit_integer_index_value(self, subexpr):
        return self.emit(
            "index",
            dtype=torch.int64,
            semantic=torch.int64,
            index=self._encode_expanded_index(subexpr),
        )

    def _lower_positive_divisor_value(self, divisor_expr, parent_expr, label):
        divisor_expr = sympy.sympify(divisor_expr)
        forbidden = self._forbidden_value_symbols()
        if not has_value_only_sympy_ops(divisor_expr) and not (
            divisor_expr.free_symbols & forbidden
        ):
            if is_positive_domain(divisor_expr):
                return self._emit_integer_index_value(divisor_expr)
            lifted = self.lift_positive_divisor(divisor_expr, forbidden=forbidden)
            if lifted is not None:
                return self.emit(
                    "index",
                    dtype=torch.int64,
                    semantic=torch.int64,
                    index=lifted,
                )
        raise UnsupportedCubeCL(
            f"index {label} must be provably positive: {parent_expr}"
        )

    def _lower_sympy_predicate(self, expr):
        if (
            expr is True
            or expr is False
            or isinstance(expr, (BooleanTrue, BooleanFalse))
        ):
            return CubeCLOps.constant(bool(expr), torch.bool)
        cmp_op = next(
            (v for t, v in PRED_CMP_TYPES.items() if isinstance(expr, t)), None
        )
        if cmp_op is not None:
            if len(expr.args) != 2:
                raise UnsupportedCubeCL(f"unsupported value predicate: {expr}")
            lhs = self._lower_sympy_value(expr.args[0])
            rhs = self._lower_sympy_value(expr.args[1])
            if lhs.dtype != rhs.dtype:
                lhs = self.convert(lhs, torch.float64)
                rhs = self.convert(rhs, torch.float64)
            return self.operation(cmp_op, lhs, rhs)
        if isinstance(expr, sympy.Not):
            if len(expr.args) != 1:
                raise UnsupportedCubeCL(f"unsupported value predicate: {expr}")
            return CubeCLOps.logical_not(self._lower_sympy_predicate(expr.args[0]))
        if isinstance(expr, (sympy.And, sympy.Or)):
            if len(expr.args) < 2:
                raise UnsupportedCubeCL(f"unsupported value predicate: {expr}")
            op_name = "bitwise_and" if isinstance(expr, sympy.And) else "bitwise_or"
            acc = self._lower_sympy_predicate(expr.args[0])
            for arg in expr.args[1:]:
                acc = self.operation(op_name, acc, self._lower_sympy_predicate(arg))
            return acc
        raise UnsupportedCubeCL(
            f"unsupported value predicate: {expr} ({type(expr).__name__})"
        )

    def _lower_sympy_value(self, expr):
        expr = sympy.sympify(expr)
        # Preserve maximal pure-integer subtrees in exact signed int64 without
        # breaking them up or converting them to float64.
        if (
            not has_value_only_sympy_ops(expr)
            and not isinstance(
                expr, (BooleanTrue, BooleanFalse, sympy.And, sympy.Or, sympy.Not)
            )
            and not any(isinstance(expr, t) for t in PRED_CMP_TYPES)
        ):
            return self._emit_integer_index_value(expr)
        if isinstance(expr, (sympy.Float, sympy.Rational)):
            return CubeCLOps.constant(float(expr), torch.float64)
        if isinstance(expr, Identity):
            return self._lower_sympy_value(expr.args[0])
        if isinstance(expr, ToFloat):
            return self.convert(self._lower_sympy_value(expr.args[0]), torch.float64)
        if isinstance(expr, (IntTrueDiv, FloatTrueDiv)):
            # Intentional IEEE float64 precision: matches eager Python/ATen
            # `int / int` and `UpSample.h` `double` scale math, avoiding
            # Triton's `tl.float32` truncation of integer operands above 2**24.
            lhs = self.convert(self._lower_sympy_value(expr.args[0]), torch.float64)
            rhs = self.convert(self._lower_sympy_value(expr.args[1]), torch.float64)
            return self.operation("truediv", lhs, rhs)
        if isinstance(expr, (FloorToInt, sympy.floor)):
            v = self._lower_sympy_value(expr.args[0])
            if v.dtype == torch.int64:
                return v
            return self.convert(
                self.operation("floor", self.convert(v, torch.float64)), torch.int64
            )
        if isinstance(expr, (CeilToInt, sympy.ceiling)):
            v = self._lower_sympy_value(expr.args[0])
            if v.dtype == torch.int64:
                return v
            return self.convert(
                self.operation("ceil", self.convert(v, torch.float64)), torch.int64
            )
        if isinstance(expr, TruncToInt):
            v = self._lower_sympy_value(expr.args[0])
            if v.dtype == torch.int64:
                return v
            return self.convert(
                self.operation("trunc", self.convert(v, torch.float64)), torch.int64
            )
        if isinstance(expr, RoundToInt):
            v = self._lower_sympy_value(expr.args[0])
            if v.dtype == torch.int64:
                return v
            return self.convert(
                self.operation("round", self.convert(v, torch.float64)), torch.int64
            )
        if isinstance(expr, TruncToFloat):
            v = self.convert(self._lower_sympy_value(expr.args[0]), torch.float64)
            truncated = self.operation("trunc", v)
            # Canonicalize -0.0 -> +0.0 matching TritonPrinter._print_TruncToFloat.
            return self.operation(
                "add", truncated, CubeCLOps.constant(0.0, torch.float64)
            )
        if isinstance(expr, (FloatPow, PowByNatural)):
            base = self.convert(self._lower_sympy_value(expr.args[0]), torch.float64)
            exp = self.convert(self._lower_sympy_value(expr.args[1]), torch.float64)
            return self.operation("pow", base, exp)
        if isinstance(expr, sympy.Pow):
            base = self._lower_sympy_value(expr.args[0])
            exp_expr = expr.args[1]
            if (
                base.dtype == torch.int64
                and isinstance(exp_expr, sympy.Integer)
                and 0 <= int(exp_expr) <= MAX_RANK
            ):
                k = int(exp_expr)
                if k == 0:
                    return CubeCLOps.constant(1, torch.int64)
                acc = base
                for _ in range(k - 1):
                    acc = self.operation("mul", acc, base)
                return acc
            return self.operation(
                "pow",
                self.convert(base, torch.float64),
                self.convert(self._lower_sympy_value(exp_expr), torch.float64),
            )
        if isinstance(expr, sympy.Abs):
            return self.operation("abs", self._lower_sympy_value(expr.args[0]))
        if isinstance(expr, (sympy.Add, sympy.Mul)):
            op_name = "add" if isinstance(expr, sympy.Add) else "mul"
            vals = [self._lower_sympy_value(a) for a in expr.args]
            if any(v.dtype == torch.float64 for v in vals):
                vals = [self.convert(v, torch.float64) for v in vals]
            acc = vals[0]
            for v in vals[1:]:
                acc = self.operation(op_name, acc, v)
            return acc
        if isinstance(expr, (*MAX_TYPES, *MIN_TYPES)):
            op_name = "maximum" if isinstance(expr, MAX_TYPES) else "minimum"
            vals = [self._lower_sympy_value(a) for a in expr.args]
            if any(v.dtype == torch.float64 for v in vals):
                vals = [self.convert(v, torch.float64) for v in vals]
            acc = vals[0]
            for v in vals[1:]:
                acc = self.operation(op_name, acc, v)
            return acc
        if isinstance(expr, Where):
            cond = self._lower_sympy_predicate(expr.args[0])
            t_val = self._lower_sympy_value(expr.args[1])
            e_val = self._lower_sympy_value(expr.args[2])
            if t_val.dtype != e_val.dtype:
                t_val = self.convert(t_val, torch.float64)
                e_val = self.convert(e_val, torch.float64)
            return self.operation("where", cond, t_val, e_val)
        if isinstance(expr, (FloorDiv, sympy.Mod)):
            lhs = self._lower_sympy_value(expr.args[0])
            if lhs.dtype != torch.int64:
                raise UnsupportedCubeCL(
                    f"floating-point floor_div/mod in value expression unsupported: {expr}"
                )
            rhs = self._lower_positive_divisor_value(
                expr.args[1],
                expr,
                "divisor" if isinstance(expr, FloorDiv) else "modulus",
            )
            if isinstance(expr, FloorDiv):
                return self.operation("floordiv", lhs, rhs)
            # sympy.Mod lowers as C/truncating remainder (`%` in TritonPrinter
            # -> Triton `srem`), distinct from PythonMod (`remainder`).
            return self.operation("mod", lhs, rhs)
        if isinstance(expr, ModularIndexing):
            a, b, c = expr.args
            a_val = self._lower_sympy_value(a)
            if a_val.dtype != torch.int64:
                raise UnsupportedCubeCL(
                    f"floating-point ModularIndexing in value expression unsupported: {expr}"
                )
            b_sym = sympy.sympify(b)
            if b_sym == 1:
                q = a_val
            else:
                b_val = self._lower_positive_divisor_value(b_sym, expr, "divisor")
                # TritonPrinter._print_ModularIndexing emits `(x // div) % mod`
                # where Triton `//` is truncating `sdiv` and `%` is C `srem`.
                q = self.operation("truncdiv", a_val, b_val)
            mod = self._lower_positive_divisor_value(c, expr, "modulus")
            return self.operation("mod", q, mod)
        raise UnsupportedCubeCL(
            f"unsupported value expression: {expr} ({type(expr).__name__})"
        )

    def lower_value_expr(self, expr, dtype):
        expanded = self._expand_range_expr(expr)
        if not has_value_only_sympy_ops(expanded):
            # Preserve exact existing single-op integer path (0 corpus diffs).
            value = self._emit_integer_index_value(expanded)
            return self.convert(value, get_computation_dtype(dtype), semantic=dtype)
        value = self._lower_sympy_value(expanded)
        return CubeCLOps.to_dtype(value, dtype)

    def indirect_index(self, expanded):
        """An index over tensor-derived values: they read as their SSA ids."""
        names = list(self.indirect_values)
        if not self.reduction_kernel:
            lin = self.range_trees[0].index_sym()
            forbidden = frozenset((lin, *names))
            tree = encode(
                sympy.simplify(expanded),
                lambda s: -1 - names.index(s) if s in names else self.symbol_slot(s),
                lin,
                lift_positive_divisor=lambda d: self.lift_positive_divisor(
                    d, forbidden=forbidden
                ),
            )

            def rewrite(v):
                if v.get("op") == "scalar" and v["slot"] < 0:
                    return {
                        "op": "value",
                        "id": self.indirect_values[names[-1 - v["slot"]]],
                    }
                return {
                    k: [rewrite(x) for x in a] if k == "args" else a
                    for k, a in v.items()
                }

            return rewrite(tree)
        outer, reduction = self.range_trees
        marker = sympy.Symbol("cubecl_reduction_coordinate", integer=True)
        lin = outer.index_sym()
        forbidden = frozenset((lin, marker, *names))
        tree = encode(
            sympy.simplify(expanded.xreplace({reduction.index_sym(): marker})),
            lambda s: (
                -1
                if s == marker
                else (-2 - names.index(s) if s in names else self.symbol_slot(s))
            ),
            lin,
            lift_positive_divisor=lambda d: self.lift_positive_divisor(
                d, forbidden=forbidden
            ),
        )

        def rewrite(v):
            if v.get("op") == "scalar" and v["slot"] < 0:
                if v["slot"] == -1:
                    return {"op": "reduction"}
                return {
                    "op": "value",
                    "id": self.indirect_values[names[-2 - v["slot"]]],
                }
            return {
                k: [rewrite(x) for x in a] if k == "args" else a for k, a in v.items()
            }

        return rewrite(tree)

    def indirect_indexing(self, value, size, check=True):
        if value.dtype not in INTEGERS or value.dtype == torch.bool:
            raise UnsupportedCubeCL("unsupported indirect dtype/unchecked bounds")
        if value.dtype != torch.int64:
            value = self.convert(value, torch.int64)
        value = self.emit(
            "indirect",
            value,
            dtype=torch.int64,
            semantic=torch.int64,
            size=self.check_index(size),
            bounds="require_in_range",
        )
        symbol = sympy.Symbol(value.ssa, integer=True)
        self.indirect_values[symbol] = value.ssa
        return symbol

    def indirect_load(self, name, index):
        return self.load(name, index)

    def check_bounds(self, expr, size, lower, upper):
        # The explicit indirect op checks both bounds before the address is used.
        return None

    def check_buffer(self, name):
        dtype = V.graph.get_dtype(name)
        if dtype not in STORAGE:
            raise UnsupportedCubeCL(f"buffer storage {dtype}")
        return dtype

    def load(self, name, index):
        if not self.replay_stack:
            self.replay_stack = [
                {"file": f.filename, "line": f.lineno, "function": f.name}
                for f in traceback.extract_stack()
            ]
        if scalar_input(name):
            return self.scalar_value(name)
        dtype = self.check_buffer(name)
        self.args.input(name)
        raw = self.emit(
            "load",
            dtype=dtype,
            semantic=dtype,
            buffer_name=name,
            index=self.check_index(index),
        )
        if self.reduction_kernel:
            self._raw_load_indices[raw.ssa] = None if self.indirect_values else index
        return self.convert(raw, get_computation_dtype(dtype), semantic=dtype)

    def store(self, name, index, value, mode=None):
        if mode is not None:
            return self.atomic_store(name, index, value, mode)
        dtype = self.check_buffer(name)
        self.args.output(name)
        value = self.convert(value, dtype, semantic=dtype)
        record = {
            "op": "store",
            "args": [value.ssa],
            "dtype": DTYPES[dtype],
            "semantic_dtype": DTYPES[dtype],
            "buffer_name": name,
            "index": self.check_index(index),
        }
        if self.reduction_kernel:
            record["iteration_scope"] = (
                "reduction" if self.inside_reduction else "outer"
            )
            if self.inside_reduction:
                self._raw_store_indices[name] = None if self.indirect_values else index
        self.operations.append(record)
        return None

    def atomic_store(self, name, index, value, mode):
        dtype = self.check_buffer(name)
        device = V.graph.get_current_device_or_throw()
        if (
            mode != "atomic_add"
            or self.reduction_kernel
            or not atomic_add_supported(dtype, device)
        ):
            raise UnsupportedCubeCL(
                "unsupported atomic operation/dtype/physical topology"
            )
        self.args.output(name)
        value = self.convert(value, dtype, semantic=dtype)
        self.operations.append(
            {
                "op": "atomic_add",
                "args": [value.ssa],
                "dtype": DTYPES[dtype],
                "semantic_dtype": DTYPES[dtype],
                "buffer_name": name,
                "index": self.check_index(index),
                "effect": "atomic_rmw",
            }
        )

    def masked(self, mask, body, other):
        if mask.dtype != torch.bool:
            raise UnsupportedCubeCL("masked predicate must be bool")
        outer_ops, outer_cache, outer_cse, outer_indirect = (
            self.operations,
            self.semantic_cache,
            self.cse,
            self.indirect_values,
        )
        self.operations = []
        self.semantic_cache = dict(outer_cache)
        self.cse = outer_cse.scoped_copy()
        self.indirect_values = dict(outer_indirect)
        self._masked_depth += 1
        try:
            result = body()
            if isinstance(other, CubeCLValue):
                raise UnsupportedCubeCL("masked fill must be a scalar literal")
            nested = self.operations
        finally:
            self._masked_depth -= 1
            self.operations, self.semantic_cache, self.cse, self.indirect_values = (
                outer_ops,
                outer_cache,
                outer_cse,
                outer_indirect,
            )
        # Fill constants belong outside the branch (their ids are currently in nested).
        # Keep fill construction as a separate else region, never speculate body loads.
        return self.emit(
            "masked",
            mask,
            dtype=result.dtype,
            semantic=result.semantic_dtype,
            body=nested,
            result=result.ssa,
            other=fill(other, result.semantic_dtype),
        )

    @contextlib.contextmanager
    def disable_reduction(self):
        prior = self.inside_reduction
        self.inside_reduction = False
        try:
            yield
        finally:
            self.inside_reduction = prior

    def welford_two_pass(self, dtype, value):
        """Inductor's welford_reduce_fallback with a correctly rounded mean.

        Under approximate division ptxas turns ``sum / N`` into
        ``sum * fl(1/N)`` and contracts it into ``x - mean``, so a constant row
        gets a variance of about 1e-17 v^2 instead of Triton's 0. Only this
        division is rounded: every other division in the kernel keeps the
        division policy, as in Triton (a kernel-wide div.rn lost to Triton's
        div.full on offset rows of a fused normalization, bead 4z8.32).
        """
        sum_ = ops.reduction(dtype, dtype, "sum", value)
        self.inside_reduction = False
        rnumel = ops.index_expr(self.features.reduction_numel, dtype)
        mean = ops.div_rn(sum_, rnumel)
        self.inside_reduction = True
        dx = ops.sub(value, mean)
        m2 = ops.reduction(dtype, dtype, "sum", ops.mul(dx, dx))
        return OpsWrapper._unwrap((mean, m2, rnumel))

    def prepare_softmax_twopass_fallback(self, dtype, value):
        """Inductor's persistent two-pass softmax fallback (fmax + sum(exp(x - vmax)))."""
        vmax = ops.reduction(dtype, dtype, "fmax", value)
        sub = ops.sub(value, vmax)
        exp = ops.exp(sub)
        vsum = ops.reduction(dtype, dtype, "sum", exp)
        return OpsWrapper._unwrap((vmax, vsum))

    def reduction(self, dtype, src_dtype, reduction_type, value):
        if (
            reduction_type == "welford_reduce"
            and dtype == src_dtype
            and dtype in (torch.float32, torch.float64)
            and InductorChoices.should_use_persistent_reduction(self.features, False)
        ):
            # Where Triton keeps the row in registers it computes the two-pass
            # mean and sum of squared deviations (welford_reduce_fallback),
            # clearly more accurate than Welford on short rows with an offset.
            return self.welford_two_pass(dtype, value)
        if (
            reduction_type in WELFORD
            and dtype == src_dtype
            and dtype in (torch.float32, torch.float64)
        ):
            # (mean, m2, weight); welford_combine reduces such triples.
            values = value if reduction_type == "welford_combine" else (value,)
            _, components = self.emit_reduction(
                dtype, src_dtype, reduction_type, values, components=3
            )
            return components
        if reduction_type == "online_softmax_reduce":
            if not reduction_supported(dtype, src_dtype, reduction_type):
                raise UnsupportedCubeCL(
                    f"unsupported reduction {reduction_type} over {src_dtype} -> {dtype}"
                )
            is_tuple = isinstance(value, (tuple, list))
            if (
                not is_tuple
                and dtype == src_dtype
                and dtype in (torch.float32, torch.float64)
                and InductorChoices.should_use_persistent_reduction(
                    self.features, False
                )
            ):
                # Persistent register-held rows mirror Triton's two-pass fallback
                # (1 exp/elem instead of online rescaling).
                return self.prepare_softmax_twopass_fallback(dtype, value)
            values = tuple(value) if is_tuple else (value,)
            if len(values) not in (1, 2):
                raise UnsupportedCubeCL(
                    f"online_softmax_reduce takes 1 or 2 operand(s), got {len(values)}"
                )
            _, components = self.emit_reduction(
                dtype, src_dtype, reduction_type, values, components=2
            )
            return components
        if reduction_type in ARG_REDUCTIONS:
            if isinstance(value, tuple):
                raise UnsupportedCubeCL(
                    f"unsupported 2-tuple logical-index {reduction_type} reduction"
                )
            if not reduction_supported(dtype, src_dtype, reduction_type):
                raise UnsupportedCubeCL(
                    f"unsupported reduction {reduction_type} over {src_dtype} -> {dtype}"
                )
            return self.emit_arg_reduction(src_dtype, reduction_type, value)
        if reduction_type not in (
            "sum",
            "prod",
            "max",
            "min",
            "fmax",
            "any",
            "xor_sum",
        ) or not reduction_supported(dtype, src_dtype, reduction_type):
            raise UnsupportedCubeCL(
                f"unsupported reduction {reduction_type} over {src_dtype} -> {dtype}"
            )
        result, _ = self.emit_reduction(dtype, src_dtype, reduction_type, (value,))
        # A fused consumer sees the compute result, as in Triton; a stored
        # result rounds at its store. Eager's rounding before reuse comes back
        # with Triton's switch, emulate_precision_casts (16-bit formats only;
        # never downcast float64 to float32 or alter integer/bool results).
        if dtype in (torch.float16, torch.bfloat16) and config.emulate_precision_casts:
            result = self.convert(result, dtype, semantic=dtype)
            result = self.convert(result, torch.float32, semantic=dtype)
        return result

    def emit_arg_reduction(self, src_dtype, reduction_type, value):
        """Emit one canonical ``arg*`` reduction keyed by ``(src_dtype, reduction_type, value)``.

        Inductor's ``MultiOutputReduction`` calls ``reduction`` once with
        ``dtype=src_dtype`` (output 0: value) and once with ``dtype=int64``
        (output 1: index) for ``argmax_with_value``/``argmin_with_value``.
        Ignoring the caller's ``dtype`` ensures both calls deduplicate to one
        descriptor reduction op via ``self.semantic_cache``.
        """
        if src_dtype in FLOATS:
            acc_dtype = torch.float64 if src_dtype == torch.float64 else torch.float32
        else:
            acc_dtype = src_dtype
        converted = self.convert(value, acc_dtype, semantic=src_dtype)
        if reduction_type in ARG_INDEX_REDUCTIONS:
            out_dtype = torch.int64
            out_semantic = torch.int64
        else:
            out_dtype = acc_dtype
            out_semantic = src_dtype
        result = self.emit(
            "reduction",
            converted,
            dtype=out_dtype,
            semantic=out_semantic,
            reduction_type=reduction_type,
            source_dtype=DTYPES[src_dtype],
            accumulator_dtype=DTYPES[acc_dtype],
        )
        self.replay.append(
            {
                "op": "reduction",
                "dtype": str(out_semantic),
                "src_dtype": str(src_dtype),
                "reduction_type": reduction_type,
                "input": converted.ssa,
                "result": result.ssa,
            }
        )
        if reduction_type in ARG_WITH_VALUE:
            val_comp = self.emit(
                "reduction_component",
                result,
                dtype=acc_dtype,
                semantic=src_dtype,
                index=0,
            )
            if (
                src_dtype in (torch.float16, torch.bfloat16)
                and config.emulate_precision_casts
            ):
                val_comp = self.convert(val_comp, src_dtype, semantic=src_dtype)
                val_comp = self.convert(val_comp, torch.float32, semantic=src_dtype)
            idx_comp = self.emit(
                "reduction_component",
                result,
                dtype=torch.int64,
                semantic=torch.int64,
                index=1,
            )
            return (val_comp, idx_comp)
        if (
            reduction_type not in ARG_INDEX_REDUCTIONS
            and src_dtype in (torch.float16, torch.bfloat16)
            and config.emulate_precision_casts
        ):
            result = self.convert(result, src_dtype, semantic=src_dtype)
            result = self.convert(result, torch.float32, semantic=src_dtype)
        return result

    def emit_reduction(self, dtype, src_dtype, reduction_type, values, components=1):
        """The reduction op over accumulator-dtype operands, and its result components.

        A single-value reduction is its own result; a multi-value one is read
        through ``reduction_component`` ops, one per component.
        """
        if dtype in FLOATS or src_dtype in FLOATS:
            acc_dtype = (
                torch.float64 if torch.float64 in (dtype, src_dtype) else torch.float32
            )
        else:
            acc_dtype = dtype
        values = [self.convert(v, acc_dtype, semantic=src_dtype) for v in values]
        result = self.emit(
            "reduction",
            *values,
            dtype=acc_dtype,
            semantic=dtype,
            reduction_type=reduction_type,
            source_dtype=str(src_dtype).removeprefix("torch."),
            accumulator_dtype=DTYPES[acc_dtype],
        )
        self.replay.append(
            {
                "op": "reduction",
                "dtype": str(dtype),
                "src_dtype": str(src_dtype),
                "reduction_type": reduction_type,
                "input": values[0].ssa if len(values) == 1 else [v.ssa for v in values],
                "result": result.ssa,
            }
        )
        if components == 1:
            return result, (result,)
        return result, tuple(
            self.emit(
                "reduction_component",
                result,
                dtype=acc_dtype,
                semantic=acc_dtype,
                index=k,
            )
            for k in range(components)
        )

    def store_reduction(self, name, index, value):
        with self.disable_reduction():
            self.store(name, index, value)

    def codegen_kernel(self):
        began = time.perf_counter()

        # KernelArgs canonicalizes mutation versions to physical storage names,
        # and InplacedBuffer chains reuse dead intermediate storage (4z8.31).
        mut_map = V.graph.scheduler.mutation_real_name
        inplace_alias_to_live = {}
        live_inplaced_names = []
        seen_inplaced_ids = set()
        for val in self.args.inplace_buffers.values():
            if isinstance(val, RemovedArg) or not isinstance(val, InplacedBuffer):
                continue
            key = id(val)
            if key in seen_inplaced_ids:
                continue
            seen_inplaced_ids.add(key)
            active_others = [
                n for n in val.other_names if n not in self.removed_buffers
            ]
            if not active_others:
                continue
            live_name = val.other_names[-1]
            live_real = mut_map.get(live_name, live_name)
            if live_real in self.removed_buffers:
                raise UnsupportedCubeCL(
                    f"in-place buffer tail {live_real} removed while aliases {active_others} remain active"
                )
            live_buf = V.graph.get_buffer(live_real)
            live_layout = live_buf.get_layout()
            live_dtype = self.check_buffer(live_real)
            for other in active_others:
                other_real = mut_map.get(other, other)
                if other_real == live_real:
                    continue
                other_buf = V.graph.get_buffer(other_real)
                other_layout = other_buf.get_layout()
                other_dtype = self.check_buffer(other_real)
                # Require matching dtype and base offset so buf0 and buf1 share element 0.
                # When (size, stride) differ, Inductor's make_buffer_reuse reinterprets from
                # storage offset 0, so require live_layout.offset == 0 too; also verify
                # numel <= prod(live_layout.size) on pointwise kernels so 5% storage slack
                # cannot pass compile time only to fail unrecoverably at launch.
                same_shape_stride = (
                    len(other_layout.size) == len(live_layout.size)
                    and len(other_layout.stride) == len(live_layout.stride)
                    and all(
                        V.graph.sizevars.statically_known_equals(a, b)
                        for a, b in zip(
                            other_layout.size, live_layout.size, strict=True
                        )
                    )
                    and all(
                        V.graph.sizevars.statically_known_equals(a, b)
                        for a, b in zip(
                            other_layout.stride, live_layout.stride, strict=True
                        )
                    )
                )
                if (
                    other_dtype != live_dtype
                    or not V.graph.sizevars.statically_known_equals(
                        other_layout.offset, live_layout.offset
                    )
                    or (
                        not same_shape_stride
                        and not V.graph.sizevars.statically_known_equals(
                            live_layout.offset, 0
                        )
                    )
                ):
                    raise UnsupportedCubeCL(
                        f"incompatible in-place buffer reuse layout: "
                        f"{other_real} ({other_layout}) -> {live_real} ({live_layout})"
                    )
            if not self.reduction_kernel and not V.graph.sizevars.statically_known_leq(
                self.numels["x"], sympy.prod(live_layout.size)
            ):
                raise UnsupportedCubeCL(
                    f"in-place buffer reuse target {live_real} ({live_layout}) "
                    f"smaller than kernel domain {self.numels['x']}"
                )
            for other in val.other_names:
                inplace_alias_to_live[other] = live_real
                inplace_alias_to_live[mut_map.get(other, other)] = live_real
            if live_real not in live_inplaced_names:
                live_inplaced_names.append(live_real)

        def resolve_name(name):
            real = mut_map.get(name, name)
            return inplace_alias_to_live.get(
                real, inplace_alias_to_live.get(name, real)
            )

        def canonicalize(ops):
            for op in ops:
                if "buffer_name" in op:
                    op["buffer_name"] = resolve_name(op["buffer_name"])
                for key in ("boundaries_buffer_name", "sorter_buffer_name"):
                    if op.get(key) is not None:
                        op[key] = resolve_name(op[key])
                if "body" in op:
                    canonicalize(op["body"])

        canonicalize(self.operations)
        if diagnostics.tracing():
            TRACE.append(
                {
                    "event": "argument_bookkeeping",
                    "inputs": {
                        k: v if isinstance(v, str) else type(v).__name__
                        for k, v in self.args.input_buffers.items()
                    },
                    "outputs": {
                        k: v if isinstance(v, str) else type(v).__name__
                        for k, v in self.args.output_buffers.items()
                    },
                    "inplace": {
                        k: (
                            v.other_names[-1]
                            if isinstance(v, InplacedBuffer)
                            else type(v).__name__
                        )
                        for k, v in self.args.inplace_buffers.items()
                    },
                    "removed": list(self.removed_buffers),
                    "operations": self.operations.copy(),
                }
            )
        raw_inputs = [
            n
            for n, inner in self.args.input_buffers.items()
            if n not in self.removed_buffers
            and n not in self.args.inplace_buffers
            and not isinstance(inner, RemovedArg)
        ]
        raw_outputs = [
            n
            for n, inner in self.args.output_buffers.items()
            if n not in self.removed_buffers
            and n not in self.args.inplace_buffers
            and not isinstance(inner, RemovedArg)
        ]

        # Classify each live InplacedBuffer by its actual load/store presence in
        # the canonicalized ops so CSE-removed reads/writes stay well-typed.
        def collect_access(op_list, loads, stores):
            for op in op_list:
                bname = op.get("buffer_name")
                if bname is not None and bname not in self.removed_buffers:
                    if op.get("op") == "load":
                        loads.add(bname)
                    elif op.get("op") in ("store", "atomic_add"):
                        stores.add(bname)
                if op.get("op") == "bucketize":
                    for key in ("boundaries_buffer_name", "sorter_buffer_name"):
                        ref = op.get(key)
                        if ref is not None and ref not in self.removed_buffers:
                            loads.add(ref)
                if isinstance(op.get("body"), list):
                    collect_access(op["body"], loads, stores)

        op_loads, op_stores = set(), set()
        collect_access(self.operations, op_loads, op_stores)
        inplaced_reads = [
            n for n in live_inplaced_names if n in op_loads and n not in op_stores
        ]
        inplaced_rw = [
            n for n in live_inplaced_names if n in op_loads and n in op_stores
        ]
        inplaced_writes = [
            n for n in live_inplaced_names if n in op_stores and n not in op_loads
        ]

        raw_output_set = set(raw_outputs)
        self.read_write_names = list(
            dict.fromkeys([n for n in raw_inputs if n in raw_output_set] + inplaced_rw)
        )
        rw_set = set(self.read_write_names)
        self.read_names = list(
            dict.fromkeys([n for n in raw_inputs if n not in rw_set] + inplaced_reads)
        )
        self.write_names = list(
            dict.fromkeys([n for n in raw_outputs if n not in rw_set] + inplaced_writes)
        )
        self.input_names = self.read_names + self.read_write_names
        self.output_names = self.read_write_names + self.write_names
        self.buffer_names = self.read_names + self.read_write_names + self.write_names
        if (
            not (self.read_write_names or self.write_names)
            or len(self.buffer_names) > MAX_BUFFERS
        ):
            raise UnsupportedCubeCL(
                f"at most {MAX_BUFFERS} buffers with at least one output required: "
                f"reads={self.read_names}, read_writes={self.read_write_names}, writes={self.write_names}"
            )
        names = self.buffer_names

        def rewrite(ops):
            result = []
            for raw in ops:
                op = dict(raw)
                if "buffer_name" in op:
                    name = op.pop("buffer_name")
                    if name in self.removed_buffers:
                        if op["op"] == "store":
                            continue
                        raise UnsupportedCubeCL("unresolved fused temporary load")
                    op["buffer"] = names.index(name)
                if op.get("op") == "bucketize":
                    for src_key, dst_key in (
                        ("boundaries_buffer_name", "boundaries_buffer"),
                        ("sorter_buffer_name", "sorter_buffer"),
                    ):
                        if src_key in op:
                            ref = op.pop(src_key)
                            if ref in self.removed_buffers:
                                raise UnsupportedCubeCL(
                                    "unresolved fused temporary bucketize buffer"
                                )
                            op[dst_key] = names.index(ref)
                if "body" in op:
                    op["body"] = rewrite(op["body"])
                result.append(op)
            return result

        # Capture metadata first so every runtime symbol has a stable slot.
        layout_lifter = self.lift_positive_divisor
        numel = encode(
            self.numels["x"],
            self.symbol_slot,
            lift_positive_divisor=layout_lifter,
        )
        rewritten_ops = rewrite(self.operations)

        def iter_all_ops(op_list):
            for op in op_list:
                yield op
                if isinstance(op.get("body"), list):
                    yield from iter_all_ops(op["body"])

        all_ops = list(iter_all_ops(rewritten_ops))
        mut_reals = set(V.graph.scheduler.mutation_real_name.values())
        mutated_targets = (
            set(V.graph.mutated_inputs) | set(V.graph.mutated_buffers) | mut_reals
        )
        n_read = len(self.read_names)
        n_rw = len(self.read_write_names)
        buffers = []
        for i, n in enumerate(names):
            l = V.graph.get_buffer(n).get_layout()
            access = (
                "read"
                if i < n_read
                else ("read_write" if i < n_read + n_rw else "write")
            )
            buf_desc = {
                "access": access,
                "dtype": DTYPES[self.check_buffer(n)],
                "size": [
                    encode(s, self.symbol_slot, lift_positive_divisor=layout_lifter)
                    for s in l.size
                ],
                "stride": [
                    encode(s, self.symbol_slot, lift_positive_divisor=layout_lifter)
                    for s in l.stride
                ],
                "offset": encode(
                    l.offset, self.symbol_slot, lift_positive_divisor=layout_lifter
                ),
            }
            if access == "write" and n in mutated_targets:
                buf_ops = [
                    op
                    for op in all_ops
                    if op.get("op") in ("store", "atomic_add") and op.get("buffer") == i
                ]
                has_atomic_or_indirect = any(
                    op.get("op") == "atomic_add"
                    or descriptor_mod._index_has_indirect_value(op.get("index"))
                    for op in buf_ops
                )
                if buf_ops and not has_atomic_or_indirect:
                    if self.reduction_kernel:
                        scope = buf_ops[0].get("iteration_scope")
                        expected_domain = (
                            self.numels["x"] * self.numels["r0_"]
                            if scope == "reduction"
                            else self.numels["x"]
                        )
                    else:
                        expected_domain = self.numels["x"]
                    buf_numel = sympy.prod(l.size)
                    if not V.graph.sizevars.statically_known_equals(
                        buf_numel, expected_domain
                    ):
                        buf_desc["partial_write"] = True
            buffers.append(buf_desc)
        # Validate buffer / read_write race-freedom invariants as UnsupportedCubeCL
        # so graceful fallback can recover unsupported lowered patterns like x[1:].copy_(x[:-1]).
        try:
            descriptor_mod.check_buffers(
                buffers, rewritten_ops, reduction=self.reduction_kernel
            )
        except MalformedDescriptor as exc:
            raise UnsupportedCubeCL(str(exc)) from None
        self.descriptor = {
            "schema": 2,
            "index_dtype": "int64",
            "numel": numel,
            "scalars": self.scalar_declarations(),
            "buffers": buffers,
            "ops": rewritten_ops,
        }
        if self._has_scan:
            from torch._inductor import ir as _ir

            is_split_scan = any(
                isinstance(
                    getattr(getattr(n, "node", None), "data", None), _ir.SplitScan
                )
                for n in self.features.scheduler_nodes()
            )
            self.descriptor.update(
                kind="scan",
                schema=3,
                split_requested=bool(is_split_scan),
                outer=self.descriptor["numel"],
                reduction_extent=encode(
                    self.numels["r0_"],
                    self.symbol_slot,
                    lift_positive_divisor=layout_lifter,
                ),
            )
            self.descriptor["scalars"] = self.scalar_declarations()
        elif self._has_sort:
            self.descriptor.update(
                kind="sort",
                schema=3,
                outer=self.descriptor["numel"],
                reduction_extent=encode(
                    self.numels["r0_"],
                    self.symbol_slot,
                    lift_positive_divisor=layout_lifter,
                ),
            )
            self.descriptor["scalars"] = self.scalar_declarations()
        elif self.reduction_kernel:
            # Schema 3: the semantic reduction domain, apart from the physical plan.
            self.descriptor.update(
                schema=3,
                outer=self.descriptor["numel"],
                reduction_extent=encode(
                    self.numels["r0_"],
                    self.symbol_slot,
                    lift_positive_divisor=layout_lifter,
                ),
            )
            self.descriptor["scalars"] = self.scalar_declarations()
            # Extract static/symbolic block layouts strictly read-only against
            # the finalized ``runtime_symbols`` so layout extraction never
            # mutates or reorders the descriptor's scalar ABI.
            from cubecl_torch.inductor.operand_layout import symbolic_load_layout

            final_slots = {sym: idx for idx, sym in enumerate(self.runtime_symbols)}

            def _readonly_slot(sym):
                if sym not in final_slots:
                    raise KeyError(sym)
                return final_slots[sym]

            def _readonly_positive_lifter(div):
                raw = V.graph.sizevars.remove_precomputed_replacements(
                    sympy.sympify(div)
                )
                for candidate in (raw, div):
                    if (
                        candidate in final_slots
                        and candidate in self.positive_runtime_symbols
                    ):
                        return {"op": "scalar", "slot": final_slots[candidate]}
                return None

            def _safe_layout(idx):
                if idx is None:
                    return None
                try:
                    return symbolic_load_layout(
                        self,
                        idx,
                        symbol_slot=_readonly_slot,
                        lift_positive_divisor=_readonly_positive_lifter,
                    )
                except Exception:  # noqa: BLE001 - sympy/matcher/unbound symbol
                    return None

            for ssa, idx in self._raw_load_indices.items():
                self.load_layouts[ssa] = _safe_layout(idx)
            for raw_name, idx in self._raw_store_indices.items():
                real_name = resolve_name(raw_name)
                if real_name not in self.removed_buffers and real_name in names:
                    self.load_layouts[f"store:{names.index(real_name)}"] = _safe_layout(
                        idx
                    )
        else:
            # Schema 4: schema 2 plus the kernel's effects (recursing into masked bodies).
            self.descriptor["schema"] = 4
            self.descriptor["effects"] = {
                "rng": "explicit_seed_counter"
                if any(op["op"] in ("rand", "randn", "randint64") for op in all_ops)
                else None,
                "mutation": any(op["op"] == "atomic_add" for op in all_ops),
            }
        TRACE.append(
            {
                "event": "kernel",
                "nodes": [n.get_name() for n in self.features.scheduler_nodes()],
                "descriptor": self.descriptor,
                "physical_plan": self.physical_plan.to_dict(),
                "symbols": [str(s) for s in self.runtime_symbols],
                "replay": self.replay,
                "actual_replay_stack": self.replay_stack,
            }
        )
        result = json.dumps(self.descriptor, sort_keys=True)
        TRACE.append(
            {
                "event": "descriptor_construction",
                "elapsed_ms": (time.perf_counter() - began) * 1000,
                "scope": "layout/symbol binding, descriptor rewrite/finalization/serialization; semantic replay already ran",
            }
        )
        return result

    def call_kernel(self, name, node=None, deallocate_ws=True):
        for s in self.runtime_symbols:
            if not isinstance(s, str):
                for sym in sorted(sympy.sympify(s).free_symbols, key=str):
                    V.graph.wrapper_code.ensure_size_computed(sym)
        scalars = ", ".join(
            f"{s}.item()"
            if isinstance(s, str)
            else V.graph.wrapper_code.codegen_sizevar(s)
            for s in self.runtime_symbols
        )
        V.graph.wrapper_code.writeline(
            f"{name}(({scalars}{',' if len(self.runtime_symbols) == 1 else ''}), {', '.join(self.buffer_names)})"
        )


class CubeCLScheduling(SIMDScheduling):
    kernel_type = CubeCLKernel

    def __init__(self, scheduler, *, tuning):
        self.tuning = tuning
        super().__init__(scheduler)

    def check_backend_available(self, device):
        from cubecl_torch.inductor.availability import check_available

        check_available(device)
        TRACE.append(
            {
                "event": "availability",
                "backend": type(self).__name__,
                "device": str(device),
            }
        )

    @classmethod
    def get_backend_features(cls, device):
        return OrderedSet(
            [
                BackendFeature.BUCKETIZE,
                BackendFeature.SCAN,
                BackendFeature.SORT,
                BackendFeature.TUPLE_REDUCTION,
                BackendFeature.MASKED_SCATTER_WITH_INDEX,
                BackendFeature.INPLACE_BUFFERS,
            ]
        )

    def can_fuse(self, a, b):
        return fusion_allowed(a, b) and super().can_fuse(a, b)

    def can_fuse_vertical(self, a, b):
        if a.is_template() or b.is_template():
            return fusion_allowed(a, b)
        return self.can_fuse(a, b)

    def can_fuse_horizontal(self, a, b):
        if a.is_template() or b.is_template():
            return False
        return self.can_fuse(a, b)

    def decide_template_fusion(self, scheduler, node1, node2, multi_node):
        from cubecl_torch.inductor.templates import decide_template_fusion

        return decide_template_fusion(self, scheduler, node1, node2, multi_node)

    def finalize_cubecl_multi_template(self, scheduler, node, multi_node):
        from cubecl_torch.inductor.templates import finalize_cubecl_multi_template

        return finalize_cubecl_multi_template(self, scheduler, node, multi_node)

    def on_post_finalize_multi_template(self, nodes):
        from cubecl_torch.inductor import backend as _backend

        staged = _backend._staged_nodes.get()
        if staged is not None:
            staged[:] = list(nodes)

    @classmethod
    def get_tiling_and_scores(
        cls, node_schedule, numel, reduction_numel, coalesce_analysis=None
    ):
        TRACE.append(
            {
                "event": "schedule",
                "nodes": [
                    n.get_name() if hasattr(n, "get_name") else str(n)
                    for n in node_schedule
                ],
                "numel": str(numel),
                "reduction_numel": str(reduction_numel),
            }
        )
        return (
            {"x": numel, "r0_": reduction_numel}
            if any(getattr(n, "is_reduction", lambda: False)() for n in node_schedule)
            else {"x": numel}
        ), {}

    def codegen_combo_kernel(self, *args, **kwargs):
        raise UnsupportedCubeCL("combo kernels unsupported")

    def codegen_template(self, template_node, epilogue_nodes, prologue_nodes, **kwargs):
        from cubecl_torch.inductor.templates import codegen_matmul_template

        return codegen_matmul_template(
            self, template_node, list(epilogue_nodes), list(prologue_nodes)
        )

    def define_kernel(self, src_code, node_schedule, kernel):
        wrapper = V.graph.wrapper_code
        name = "cubecl_kernel_" + str(wrapper.next_kernel_suffix())
        # The same config switches Triton's fp fusion and division rounding.
        numerics = Numerics(
            fp_contract=not config.emulate_precision_casts,
            exact_division=config.eager_numerics.division_rounding,
        )
        wrapper.add_import_once(
            "from cubecl_torch.inductor.tuning import compile_kernel as cubecl_compile"
        )
        wrapper.add_import_once("from cubecl_torch.compiler.nvrtc import Numerics")
        from cubecl_torch.inductor.reference512_plan import (
            SHAPES,
            role,
            scheduler_context,
        )

        # Load layouts travel beside the descriptor, as reduction_context does,
        # so descriptors stay as they were.
        recorded = getattr(kernel, "load_layouts", {})
        layouts = f", layouts={recorded!r}" if recorded else ""
        if (
            self.tuning == "first_use"
            and kernel.descriptor.get("kind") is None
            and role(kernel.descriptor) is not None
        ):
            from torch._inductor.utils import DelayReplaceLine

            graph = V.graph
            if getattr(self, "_reference512_graph", None) is not graph:
                self._reference512_graph = graph
                self._reference512_records = []
            records = self._reference512_records
            nodes = [n for n in node_schedule if hasattr(n, "get_outputs")]
            record = {
                "semantic": kernel.descriptor,
                "nodes": [n.get_name() for n in nodes],
                "outputs": [o for n in nodes for o in n.get_outputs()],
                "input_names": kernel.input_names,
                "output_names": kernel.output_names,
            }
            record["symbols"] = list(kernel.runtime_symbols)
            records.append(record)
            device = V.graph.get_current_device_or_throw().index

            # Existing Inductor deferred lines resolve after both kernels exist.
            # The emitted factory is ordinary Python: no lazy warm-call wrapper.
            def factory():
                # Both descriptors must already exist before adding guards:
                # earlier equalities would specialize the final's scalar ABI.
                for producer in records:
                    if (
                        role(producer["semantic"]) != "producer"
                        or "shape_admitted" in producer
                    ):
                        continue
                    # symbol_slot order: template slot0=N, slot1=B.
                    assert (
                        len(producer["symbols"])
                        == len(producer["semantic"]["scalars"])
                        == 2
                    )
                    n, b = producer["symbols"]
                    sizes = graph.sizevars
                    selected_n = next(
                        (
                            v
                            for v in sorted({nn for _, nn in SHAPES})
                            if sizes.evaluate_expr(sympy.Eq(n, v))
                        ),
                        None,
                    )
                    selected_b = next(
                        (
                            v
                            for v in sorted({bb for bb, _ in SHAPES})
                            if sizes.evaluate_expr(sympy.Eq(b, v))
                        ),
                        None,
                    )
                    producer["shape_admitted"] = (selected_b, selected_n) in SHAPES
                ctx = scheduler_context(record, records)
                return f"cubecl_compile({kernel.descriptor!r}, {device}, policy='first_use', reduction_context={ctx!r}, numerics={numerics!r}{layouts})"

            wrapper.header.writeline(
                DelayReplaceLine(
                    "__PAIR_FACTORY__", factory, f"\n{name} = __PAIR_FACTORY__"
                )
            )
            return name
        wrapper.define_kernel(
            name,
            f"cubecl_compile({kernel.descriptor!r}, {V.graph.get_current_device_or_throw().index}, policy={self.tuning!r}, numerics={numerics!r}{layouts})",
        )
        return name
