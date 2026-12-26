"""Targeted pre-lowering (Pass 1) and bounded origin-guided (Pass 2) node-level FallbackKernel recovery.

Reuses PyTorch Inductor's native ``fallback_handler(target, add_to_fallback_set=False)``
and ``compile_fx(..., decompositions=...)`` so unsupported CUDA operations run as
ATen ``FallbackKernel`` nodes while surrounding supported operations remain fused
and compiled on CubeCL, with zero mutation of global Inductor registries.
"""

from __future__ import annotations

import contextlib
import contextvars
import re
import threading
from typing import Any

import torch
from torch.utils import _pytree as pytree

from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import fallback as _fallback

NODE_FALLBACK_META_KEY = "cubecl_node_fallback"
MAX_NODE_FALLBACK_RETRIES = 2

# Thread-local gates for our GraphLowering.call_function hook and Pass 2
# batch rejection collection. Always False in strict mode and outside graceful
# CubeCL inner_compile attempts.
_node_fallback_active: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cubecl_node_fallback_active", default=False
)
_pass2_collect_active: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cubecl_pass2_collect_active", default=False
)

_hook_lock = threading.Lock()
_hook_installed = False

# Reflect-pad ops (4z8.26) that otherwise decompose into prims.iota + Abs().
_REFLECT_PAD_OP_NAMES = frozenset(
    (
        "aten::reflection_pad1d",
        "aten::reflection_pad1d_backward",
        "aten::reflection_pad2d",
        "aten::reflection_pad2d_backward",
        "aten::reflection_pad3d",
        "aten::reflection_pad3d_backward",
    )
)

# Special math ops (4x9.4) whose Inductor lowerings emit ops.<name> unsupported by CubeCL.
_UNSUPPORTED_SPECIAL_OP_NAMES = frozenset(
    (
        "aten::digamma",
        "aten::lgamma",
        "aten::polygamma",
        "aten::erfinv",
        "aten::i0",
        "aten::special_airy_ai",
        "aten::special_bessel_j0",
        "aten::special_bessel_j1",
        "aten::special_bessel_y0",
        "aten::special_bessel_y1",
        "aten::special_chebyshev_polynomial_t",
        "aten::special_chebyshev_polynomial_u",
        "aten::special_entr",
        "aten::special_erfcx",
        "aten::special_gammainc",
        "aten::special_gammaincc",
        "aten::special_hermite_polynomial_h",
        "aten::special_hermite_polynomial_he",
        "aten::special_i0e",
        "aten::special_i1",
        "aten::special_i1e",
        "aten::special_laguerre_polynomial_l",
        "aten::special_legendre_polynomial_p",
        "aten::special_log_ndtr",
        "aten::special_modified_bessel_i0",
        "aten::special_modified_bessel_i1",
        "aten::special_modified_bessel_k0",
        "aten::special_modified_bessel_k1",
        "aten::special_ndtr",
        "aten::special_ndtri",
        "aten::special_scaled_modified_bessel_k0",
        "aten::special_scaled_modified_bessel_k1",
        "aten::special_spherical_bessel_j0",
        "aten::special_zeta",
    )
)

# Unsupported RNG op base names (4x9.5) when rng_policy="generated" (CubeCL only
# lowers uniform float32 ops.rand). Preserved from fast_random_decomps() so they
# stay ATen ops instead of decomposing into prims.inductor_random(..., "randn").
_UNSUPPORTED_RNG_BASE_NAMES = frozenset(
    (
        "aten::randn",
        "aten::randn_like",
        "aten::normal",
        "aten::normal_",
        "aten::normal_functional",
        "aten::randint",
        "aten::randint_like",
        "aten::exponential",
        "aten::exponential_",
        "aten::cauchy",
        "aten::cauchy_",
        "aten::geometric",
        "aten::geometric_",
        "aten::log_normal",
        "aten::log_normal_",
    )
)

# Reduction ops checked for multi-dim reductions with >=2 non-unit dims (4z8.7).
_MULTIDIM_REDUCTION_OP_NAMES = frozenset(
    (
        "aten::sum",
        "aten::sum.dim_IntList",
        "aten::mean",
        "aten::mean.dim",
        "aten::prod",
        "aten::max",
        "aten::min",
        "aten::amax",
        "aten::amin",
        "aten::any",
        "aten::any.dims",
        "aten::all",
        "aten::all.dims",
        "aten::var.dim",
        "aten::var.correction",
        "aten::var_mean.dim",
        "aten::var_mean.correction",
        "aten::std.dim",
        "aten::std.correction",
        "aten::std_mean.dim",
        "aten::std_mean.correction",
    )
)

# Ops checked for unsupported atomic/scatter store modes (4x9.12).
_ATOMIC_SCATTER_OP_NAMES = frozenset(
    (
        "aten::scatter_add",
        "aten::scatter_reduce.two",
        "aten::index_put",
        "aten::_unsafe_index_put",
    )
)

# Pure metadata view/alias ops: Pass 2 avoids marking these when a compute/sink
# consumer exists in the same SchedulerNode (marking a view still leaves the
# non-contiguous/Max() stride on its output).
_PURE_VIEW_BASE_NAMES = frozenset(
    (
        "aten::view",
        "aten::_unsafe_view",
        "aten::reshape",
        "aten::slice",
        "aten::select",
        "aten::permute",
        "aten::transpose",
        "aten::t",
        "aten::expand",
        "aten::unsqueeze",
        "aten::squeeze",
        "aten::as_strided",
        "aten::alias",
        "aten::detach",
        "aten::split",
        "aten::split_with_sizes",
        "aten::unbind",
        "aten::narrow",
        "aten::diagonal",
        "aten::movedim",
        "aten::swapaxes",
        "aten::swapdims",
    )
)

_INDIRECT_INDEX_BASE_NAMES = frozenset(
    (
        "aten::index",
        "aten::_unsafe_index",
        "aten::gather",
        "aten::embedding",
        "aten::index_select",
        "aten::take",
        "aten::take_along_dim",
    )
)

_REDUCTION_BASE_NAMES = frozenset(
    (
        "aten::sum",
        "aten::mean",
        "aten::prod",
        "aten::amax",
        "aten::amin",
        "aten::any",
        "aten::all",
        "aten::var",
        "aten::var_mean",
        "aten::std",
        "aten::std_mean",
        "aten::argmax",
        "aten::argmin",
        "aten::max",
        "aten::min",
        "aten::linalg_vector_norm",
        "aten::cumsum",
        "aten::cumprod",
    )
)


_LAYOUT_CREATING_BASE_NAMES = frozenset(
    (
        "aten::cat",
        "aten::stack",
        "aten::constant_pad_nd",
        "aten::replication_pad1d",
        "aten::replication_pad1d_backward",
        "aten::replication_pad2d",
        "aten::replication_pad2d_backward",
        "aten::replication_pad3d",
        "aten::replication_pad3d_backward",
        "aten::reflection_pad1d",
        "aten::reflection_pad1d_backward",
        "aten::reflection_pad2d",
        "aten::reflection_pad2d_backward",
        "aten::reflection_pad3d",
        "aten::reflection_pad3d_backward",
        "aten::repeat",
        "aten::flip",
        "aten::roll",
        "aten::upsample_nearest1d",
        "aten::upsample_nearest2d",
        "aten::upsample_nearest3d",
        "aten::upsample_bilinear2d",
        "aten::upsample_bicubic2d",
        "aten::upsample_trilinear3d",
        "aten::upsample_nearest1d_backward",
        "aten::upsample_nearest2d_backward",
        "aten::upsample_nearest3d_backward",
        "aten::upsample_bilinear2d_backward",
        "aten::upsample_bicubic2d_backward",
        "aten::upsample_trilinear3d_backward",
        "aten::im2col",
        "aten::col2im",
        "aten::unfold_backward",
    )
)

_SEMANTIC_OP_RE = re.compile(r"semantic operation ([A-Za-z0-9_]+) unsupported")


class PreFusionRejected(UnsupportedCubeCL):
    """Structured pre-fusion rejection carrying all rejected SchedulerNodes for Pass 2."""

    def __init__(self, rejected_nodes: list[tuple[Any, list[str]]]) -> None:
        first_reason = (
            rejected_nodes[0][1][0]
            if rejected_nodes and rejected_nodes[0][1]
            else "CubeCL unsupported before fusion"
        )
        super().__init__(first_reason)
        self.rejected_nodes = rejected_nodes


def _op_base_name(op: torch._ops.OpOverload) -> str:
    return op.name().split(".")[0]


def _make_fp32_only_rand_like_decomp(orig_decomp):
    def _rand_like_fp32_only(self, *args, **kwargs):
        out_dtype = kwargs.get("dtype") or getattr(self, "dtype", None)
        if out_dtype is not None and out_dtype != torch.float32:
            return NotImplemented
        return orig_decomp(self, *args, **kwargs)

    return _rand_like_fp32_only


def graceful_decompositions(rng_policy: str) -> dict[Any, Any]:
    """Return a per-compile decomposition table copy preserving Pass 1 ATen ops.

    Never mutates PyTorch's global decomposition tables. Removes reflect-pad
    decompositions (4z8.26). Under ``rng_policy="generated"``, also removes
    unsupported fast-random RNG decompositions (4x9.5) and keeps ``rand_like``
    decomposing only for ``float32`` so non-``float32`` ``rand_like`` routes to
    ``node_fallback`` while ``float32`` ``rand_like`` stays on CubeCL. Under
    ``rng_policy="aten_extern"``, RNG decompositions are left to Inductor's
    native ``fallback_random=True`` path (``inductor_extern``).
    """
    from torch._inductor import decomposition

    base = (
        decomposition.decompositions
        if rng_policy == "aten_extern"
        else decomposition.fast_random_decomps()
    )
    table = dict(base)
    for op in list(table):
        if not isinstance(op, torch._ops.OpOverload):
            continue
        base_name = _op_base_name(op)
        if base_name in _REFLECT_PAD_OP_NAMES:
            table.pop(op, None)
        elif rng_policy != "aten_extern":
            if base_name in _UNSUPPORTED_RNG_BASE_NAMES:
                table.pop(op, None)
            elif base_name == "aten::rand_like":
                table[op] = _make_fp32_only_rand_like_decomp(table[op])
    return table


def install_node_fallback_hook() -> None:
    """Install a thread-local ContextVar-gated hook on ``GraphLowering.call_function``.

    When ``_node_fallback_active`` is False (all strict compilations and
    non-CubeCL compilations), delegates immediately to the original method.
    When active and ``self.current_node`` carries ``NODE_FALLBACK_META_KEY``,
    invokes ``fallback_handler(target, add_to_fallback_set=False)`` directly
    without mutating global ``lowering.lowerings`` or ``lowering.fallbacks``.
    """
    global _hook_installed
    with _hook_lock:
        if _hook_installed:
            return
        from torch._inductor import lowering
        from torch._inductor.exc import LoweringException
        from torch._inductor.graph import GraphLowering
        from torch._inductor.lowering import (
            constrain_to_fake_tensors,
            fallback_handler,
            get_layout_constraint_tag,
            maybe_layout_constraints,
            require_contiguous,
            tag_to_layout_constraint,
        )

        orig_call_function = GraphLowering.call_function

        def cubecl_call_function(self, target, args, kwargs):
            if not _node_fallback_active.get():
                return orig_call_function(self, target, args, kwargs)
            n = getattr(self, "current_node", None)
            if (
                n is None
                or NODE_FALLBACK_META_KEY not in n.meta
                or target is not n.target
            ):
                return orig_call_function(self, target, args, kwargs)
            try:
                old_args, old_kwargs = args, kwargs
                layout_constraints = maybe_layout_constraints(target)
                if layout_constraints is None and isinstance(
                    target, torch._ops.OpOverload
                ):
                    tag = get_layout_constraint_tag(target, with_default=False)
                    if (
                        tag is None
                        and torch._library.utils.is_builtin(target)
                        and self.is_backward
                    ):
                        # Mirror GraphLowering's backward implicit-fallback safety rule
                        # (pytorch/pytorch#140452) without mutating global lowerings.
                        layout_constraints = require_contiguous
                    else:
                        default_tag = get_layout_constraint_tag(
                            target, with_default=True
                        )
                        layout_constraints = tag_to_layout_constraint(default_tag)
                if layout_constraints is not None:
                    if layout_constraints is constrain_to_fake_tensors:
                        if "eager_input_vals" in n.meta:
                            fake_args, fake_kwargs = n.meta["eager_input_vals"]
                            norm_fake = torch.fx.operator_schemas.normalize_function(
                                target, fake_args, fake_kwargs
                            )
                            norm_cur = torch.fx.operator_schemas.normalize_function(
                                target, args, kwargs
                            )
                            if norm_fake is None or norm_cur is None:
                                raise RuntimeError(
                                    f"normalize_function returned None for {target}"
                                )
                            fake_args, fake_kwargs = norm_fake
                            args, kwargs = norm_cur
                            old_args, old_kwargs = args, kwargs
                            args, kwargs = constrain_to_fake_tensors(
                                args, kwargs, fake_args, fake_kwargs
                            )
                    else:
                        args, kwargs = layout_constraints(n, *args, **kwargs)
                out = fallback_handler(target, add_to_fallback_set=False)(
                    *args, **kwargs
                )
                if layout_constraints is not None:
                    # Disable interception around propagate_mutation so synthetic
                    # aten.copy_.default calls use Inductor's native mutation lowering.
                    tok = _node_fallback_active.set(False)
                    try:
                        self.propagate_mutation(n, old_args, old_kwargs, args, kwargs)
                    finally:
                        _node_fallback_active.reset(tok)
                return out
            except Exception as exc:  # noqa: BLE001 - mirrors GraphLowering.call_function
                stack_trace = n.meta.get("stack_trace", None) if n is not None else None
                raise LoweringException(
                    exc, target, args, kwargs, stack_trace=stack_trace
                ).with_traceback(exc.__traceback__) from None

        # Keep lowering imported so lazy refs stay warm.
        _ = lowering
        GraphLowering.call_function = cubecl_call_function
        _hook_installed = True


@contextlib.contextmanager
def node_fallback_scope(*, collect_pass2: bool = False):
    """Enable the per-node FallbackKernel hook (and optionally Pass 2 batch collection)."""
    install_node_fallback_hook()
    tok_hook = _node_fallback_active.set(True)
    tok_collect = _pass2_collect_active.set(collect_pass2)
    try:
        yield
    finally:
        _pass2_collect_active.reset(tok_collect)
        _node_fallback_active.reset(tok_hook)


def is_pass2_collecting() -> bool:
    """Return True when ``pre_fusion`` should batch-collect all rejected nodes for Pass 2."""
    return _pass2_collect_active.get()


def scan_prefusion_rejections(nodes: list[Any]) -> list[tuple[Any, list[str]]]:
    """Scan every SchedulerNode in ``nodes`` and return ``[(node, reasons), ...]`` for rejections."""
    from cubecl_torch.inductor import admission

    rejected: list[tuple[Any, list[str]]] = []
    for n in nodes:
        reasons = [
            "CubeCL unsupported before fusion: " + r for r in admission.node_reasons(n)
        ]
        if reasons:
            rejected.append((n, reasons))
    return rejected


def find_shape_env(example_inputs: Any) -> Any:
    """Locate the active ``ShapeEnv`` for ``example_inputs`` / ``TracingContext``, if any."""
    from torch._guards import TracingContext, detect_fake_mode

    ctx = TracingContext.try_get()
    if (
        ctx is not None
        and ctx.fake_mode is not None
        and ctx.fake_mode.shape_env is not None
    ):
        return ctx.fake_mode.shape_env
    fake_mode = detect_fake_mode(example_inputs)
    if fake_mode is not None and fake_mode.shape_env is not None:
        return fake_mode.shape_env
    return None


def snapshot_shape_env(shape_env: Any) -> dict[str, Any] | None:
    """Snapshot mutable guard/constraint state on ``shape_env`` for failed-attempt rollback."""
    if shape_env is None:
        return None
    return {
        "guards": list(shape_env.guards),
        "deferred_runtime_asserts": {
            k: list(v) for k, v in shape_env.deferred_runtime_asserts.items()
        },
        "num_deferred_runtime_asserts": shape_env.num_deferred_runtime_asserts,
        "replacements": dict(shape_env.replacements),
        "replacements_slocs": dict(shape_env.replacements_slocs),
        "_replacements_version_counter": shape_env._replacements_version_counter,
        "var_to_range": dict(shape_env.var_to_range),
        "var_to_range_sloc": dict(shape_env.var_to_range_sloc),
        "divisible": set(shape_env.divisible),
        "size_like": set(shape_env.size_like),
        "axioms": dict(shape_env.axioms),
        "exclusion_constraints": list(shape_env.exclusion_constraints),
        "specializations": type(shape_env.specializations)(shape_env.specializations),
        "specialization_stacks": dict(shape_env.specialization_stacks),
        "_version_counter": shape_env._version_counter,
        "symbol_guard_counter": shape_env.symbol_guard_counter.copy(),
        "events": list(shape_env.events),
        "_prev_cache_key": shape_env._prev_cache_key,
        "real_tensor_prop_unbacked_vals": dict(
            getattr(shape_env, "real_tensor_prop_unbacked_vals", {})
        ),
        "_unbacked_replacements": (
            dict(shape_env._unbacked_replacements)
            if isinstance(getattr(shape_env, "_unbacked_replacements", None), dict)
            else getattr(shape_env, "_unbacked_replacements", None)
        ),
        "unbacked_renamings": dict(getattr(shape_env, "unbacked_renamings", {})),
        "pending_fresh_unbacked_symbols": list(
            getattr(shape_env, "pending_fresh_unbacked_symbols", ())
        ),
        "ignorable_fresh_unbacked_symbols": list(
            getattr(shape_env, "ignorable_fresh_unbacked_symbols", ())
        ),
        "unbacked_alloc_order": dict(getattr(shape_env, "unbacked_alloc_order", {})),
    }


def restore_shape_env(shape_env: Any, snap: dict[str, Any] | None) -> None:
    """Restore ``shape_env`` to ``snap`` and clear/invalidate all ShapeEnv caches."""
    if shape_env is None or snap is None:
        return
    shape_env.guards = list(snap["guards"])
    shape_env.deferred_runtime_asserts = {
        k: list(v) for k, v in snap["deferred_runtime_asserts"].items()
    }
    shape_env.num_deferred_runtime_asserts = snap["num_deferred_runtime_asserts"]
    shape_env.replacements = dict(snap["replacements"])
    shape_env.replacements_slocs = dict(snap["replacements_slocs"])
    # Advance version counters strictly forward so ShapeEnv._lru_cache and
    # SymNode.expr invalidate any stale entries populated during the failed attempt.
    shape_env._replacements_version_counter = (
        max(
            shape_env._replacements_version_counter,
            snap["_replacements_version_counter"],
        )
        + 1
    )
    shape_env.var_to_range = dict(snap["var_to_range"])
    shape_env.var_to_range_sloc = dict(snap["var_to_range_sloc"])
    shape_env.divisible = set(snap["divisible"])
    shape_env.size_like = set(snap["size_like"])
    shape_env.axioms = dict(snap["axioms"])
    shape_env.exclusion_constraints = list(snap["exclusion_constraints"])
    shape_env.specializations = type(shape_env.specializations)(snap["specializations"])
    shape_env.specialization_stacks = dict(snap["specialization_stacks"])
    shape_env._version_counter = (
        max(shape_env._version_counter, snap["_version_counter"]) + 1
    )
    shape_env.symbol_guard_counter = snap["symbol_guard_counter"].copy()
    shape_env.events = list(snap["events"])
    shape_env._prev_cache_key = snap["_prev_cache_key"]
    if hasattr(shape_env, "_resimplify_floor_div_axioms"):
        shape_env._resimplify_floor_div_axioms = True
    if hasattr(shape_env, "real_tensor_prop_unbacked_vals"):
        shape_env.real_tensor_prop_unbacked_vals = dict(
            snap["real_tensor_prop_unbacked_vals"]
        )
    if hasattr(shape_env, "_unbacked_replacements"):
        ur = snap["_unbacked_replacements"]
        shape_env._unbacked_replacements = dict(ur) if isinstance(ur, dict) else ur
    if hasattr(shape_env, "unbacked_renamings"):
        shape_env.unbacked_renamings = dict(snap["unbacked_renamings"])
    if hasattr(shape_env, "pending_fresh_unbacked_symbols"):
        shape_env.pending_fresh_unbacked_symbols = list(
            snap["pending_fresh_unbacked_symbols"]
        )
    if hasattr(shape_env, "ignorable_fresh_unbacked_symbols"):
        shape_env.ignorable_fresh_unbacked_symbols = list(
            snap["ignorable_fresh_unbacked_symbols"]
        )
    if hasattr(shape_env, "unbacked_alloc_order"):
        shape_env.unbacked_alloc_order = dict(snap["unbacked_alloc_order"])
    if hasattr(shape_env, "_equality_graph"):
        shape_env._equality_graph = None
    if hasattr(shape_env, "fake_tensor_cache"):
        shape_env.fake_tensor_cache.clear()
    # Clear plain @lru_cache methods on ShapeEnv (e.g., _inner_evaluate_expr,
    # _maybe_guard_rel, guard_or_defer_runtime_assert, constrain_symbol_range):
    # unlike @_lru_cache, these do not key on _version_counter, so stale hits
    # from a rolled-back attempt would otherwise skip re-emitting shape guards.
    for cls in type(shape_env).__mro__:
        for attr in vars(cls).values():
            cache_clear = getattr(attr, "cache_clear", None)
            if callable(cache_clear):
                cache_clear()


def _is_static_one(dim_size: Any) -> bool:
    if isinstance(dim_size, int):
        return dim_size == 1
    if isinstance(dim_size, torch.SymInt):
        expr = getattr(getattr(dim_size, "node", None), "expr", None)
        return expr == 1
    return False


def _is_multidim_reduction(input_val: Any, raw_dims: Any) -> bool:
    """Return True iff reducing ``raw_dims`` of ``input_val`` spans non-adjacent dims (4z8.7).

    Non-adjacent multi-dim reductions (such as Conv2d/GroupNorm bias gradients
    reducing ``[0, 2, 3]`` of NCHW or ``[0, 2]`` of NCL where an unreduced
    channel dim sits strictly between reduced dims) cannot be collapsed into a
    single logical reduction range and always fail CubeCL's ``one logical
    reduction dimension required`` check. Full-tensor and adjacent multi-dim
    reductions (which Inductor may flatten or split into 1D, as in ``moss_image``
    and ``optimizer``) are left to CubeCL in Pass 1; any unflattened case is
    caught cleanly by Pass 2 with zero false fallbacks on supported graphs.
    """
    if not isinstance(input_val, torch.Tensor) or input_val.device.type != "cuda":
        return False
    ndim = input_val.ndim
    if ndim < 2:
        return False
    if raw_dims is None:
        return False
    if isinstance(raw_dims, int):
        dims = [raw_dims % ndim]
    elif isinstance(raw_dims, (list, tuple)):
        if len(raw_dims) == 0:
            return False
        if all(isinstance(d, int) for d in raw_dims):
            dims = sorted({d % ndim for d in raw_dims})
        else:
            return False
    else:
        return False
    active_all = [d for d in range(ndim) if not _is_static_one(input_val.shape[d])]
    active_reduced = [d for d in dims if not _is_static_one(input_val.shape[d])]
    if len(active_reduced) < 2:
        return False
    reduced_set = set(active_reduced)
    lo, hi = active_reduced[0], active_reduced[-1]
    return any(lo < u < hi for u in active_all if u not in reduced_set)


def _node_input_tensor(node: torch.fx.Node, arg_index: int = 0) -> torch.Tensor | None:
    if len(node.args) <= arg_index:
        return None
    arg = node.args[arg_index]
    if isinstance(arg, torch.fx.Node):
        val = arg.meta.get("val", arg.meta.get("example_value"))
        if isinstance(val, torch.Tensor):
            return val
    return None


def _node_output_tensors(node: torch.fx.Node) -> list[torch.Tensor]:
    val = node.meta.get("val", node.meta.get("example_value"))
    return [leaf for leaf in pytree.tree_leaves(val) if isinstance(leaf, torch.Tensor)]


def classify_pass1_node(
    gm: torch.fx.GraphModule,
    node: torch.fx.Node,
    *,
    default_devices: frozenset[str],
    rng_policy: str = "generated",
) -> str | None:
    """Return a Pass 1 fallback reason if ``node`` should be pre-lowered to FallbackKernel."""
    if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
        return None
    op = node.target
    full_name = op.name()
    base_name = _op_base_name(op)

    devices, _ = _fallback._node_execution_devices(node, default_devices)
    if "cuda" not in devices:
        return None

    reason: str | None = None
    if base_name in _REFLECT_PAD_OP_NAMES:
        reason = f"4z8.26: reflect-pad Abs indexing ({full_name})"
    elif base_name in _UNSUPPORTED_SPECIAL_OP_NAMES:
        reason = f"4x9.4: unsupported special op ({full_name})"
    elif rng_policy != "aten_extern" and base_name in _UNSUPPORTED_RNG_BASE_NAMES:
        reason = f"4x9.5: unsupported RNG op ({full_name})"
    elif rng_policy != "aten_extern" and base_name in ("aten::rand", "aten::rand_like"):
        out_tensors = _node_output_tensors(node)
        if out_tensors and any(t.dtype != torch.float32 for t in out_tensors):
            reason = (
                f"4x9.5: unsupported RNG dtype {out_tensors[0].dtype} ({full_name})"
            )
    elif full_name in _MULTIDIM_REDUCTION_OP_NAMES:
        inp = _node_input_tensor(node, 0)
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        if _is_multidim_reduction(inp, dims):
            reason = f"4z8.7: multi-dimensional reduction ({full_name})"
    elif full_name in _ATOMIC_SCATTER_OP_NAMES:
        inp = _node_input_tensor(node, 0)
        inp_dtype = inp.dtype if inp is not None else None
        if full_name == "aten::scatter_add":
            if torch.are_deterministic_algorithms_enabled() or inp_dtype not in (
                torch.float32,
                torch.float64,
            ):
                reason = f"4x9.12: unsupported atomic scatter_add ({inp_dtype})"
        elif full_name == "aten::scatter_reduce.two":
            mode = node.args[4] if len(node.args) > 4 else node.kwargs.get("reduce")
            if (
                mode != "sum"
                or torch.are_deterministic_algorithms_enabled()
                or inp_dtype not in (torch.float32, torch.float64)
            ):
                reason = (
                    f"4x9.12: unsupported scatter_reduce mode={mode!r} ({inp_dtype})"
                )
        else:
            # aten::index_put / aten::_unsafe_index_put
            acc = (
                node.args[3]
                if len(node.args) > 3
                else node.kwargs.get("accumulate", False)
            )
            if acc and (
                torch.are_deterministic_algorithms_enabled()
                or inp_dtype not in (torch.float32, torch.float64)
            ):
                reason = f"4x9.12: unsupported atomic index_put ({inp_dtype})"

    if reason is None:
        return None
    # Reuse Gate B's device-aware op/node verification before marking.
    ok, _ = _fallback.verify_node_eager_replacement(
        gm, node, default_devices=default_devices
    )
    if not ok:
        return None
    return reason


def _infer_graph_devices(
    gm: torch.fx.GraphModule, example_inputs: Any = None
) -> frozenset[str]:
    inferred_devices: set[str] = set()
    if example_inputs is not None:
        inferred_devices |= _fallback._tensor_devices_from_obj(example_inputs)
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            for key in ("val", "example_value"):
                if key in node.meta:
                    inferred_devices |= _fallback._tensor_devices_from_obj(
                        node.meta[key]
                    )
    return frozenset(inferred_devices)


def compute_pass1_fallbacks(
    gm: torch.fx.GraphModule,
    *,
    example_inputs: Any = None,
    rng_policy: str = "generated",
) -> dict[str, tuple[str, str, str]]:
    """Compute Pass 1 fallback node map without mutating ``gm``."""
    default_devices = _infer_graph_devices(gm, example_inputs=example_inputs)
    marked: dict[str, tuple[str, str, str]] = {}
    for node in gm.graph.nodes:
        reason = classify_pass1_node(
            gm, node, default_devices=default_devices, rng_policy=rng_policy
        )
        if reason is not None:
            marked[node.name] = (reason, "pass1_pre_lowering", node.target.name())
    return marked


def _node_input_fx_nodes(node: torch.fx.Node) -> set[torch.fx.Node]:
    return {
        leaf
        for leaf in pytree.tree_leaves((node.args, node.kwargs))
        if isinstance(leaf, torch.fx.Node)
    }


def _has_unencodable_layout(node: torch.fx.Node) -> bool:
    """Return True iff ``node``'s fake-tensor output has a size/stride CubeCL cannot encode."""
    from torch._inductor.sizevars import SizeVarAllocator

    from cubecl_torch.compiler.indexing import encode
    from cubecl_torch.inductor.admission import make_admission_positive_lifter

    lifters: dict[object, object] = {}
    val = node.meta.get("val", node.meta.get("example_value"))
    for leaf in pytree.tree_leaves(val):
        if not isinstance(leaf, torch.Tensor) or leaf.device.type != "cuda":
            continue
        for dim_expr in (*leaf.shape, *leaf.stride()):
            if isinstance(dim_expr, int):
                continue
            sym_node = getattr(dim_expr, "node", None)
            expr = getattr(sym_node, "expr", dim_expr)
            shape_env = getattr(sym_node, "shape_env", None)
            if shape_env is not None:
                lifter = lifters.get(shape_env)
                if lifter is None:
                    lifter = make_admission_positive_lifter(
                        sizevars=SizeVarAllocator(shape_env)
                    )
                    lifters[shape_env] = lifter
            else:
                lifter = make_admission_positive_lifter()
            try:
                encode(expr, lambda _s: 0, lift_positive_divisor=lifter)
            except UnsupportedCubeCL:
                return True
    return False


def _select_minimal_for_node(
    candidates: list[torch.fx.Node],
    reasons: list[str],
) -> list[torch.fx.Node]:
    """Select the minimal subset of verified fallbackable FX origins for one rejected SchedulerNode."""
    if len(candidates) <= 1:
        return list(candidates)

    joined = " | ".join(reasons)
    # 1. Specific unsupported semantic op (e.g. "semantic operation foo unsupported").
    sem_matches = _SEMANTIC_OP_RE.findall(joined)
    if sem_matches:
        matched = [
            c
            for c in candidates
            if any(op_tok.lower() in c.target.name().lower() for op_tok in sem_matches)
        ]
        if matched:
            return matched

    # 2. Indirect-in-reduction / indirect indexing (4z8.25): realize the indirect op
    #    first so downstream reductions remain on CubeCL.
    if "indirect" in joined:
        ind = [
            c
            for c in candidates
            if _op_base_name(c.target) in _INDIRECT_INDEX_BASE_NAMES
        ]
        if ind:
            return ind
        reds = [
            c for c in candidates if _op_base_name(c.target) in _REDUCTION_BASE_NAMES
        ]
        if reds:
            return reds

    # 3. Reduction-specific rejection (4z8.7, unsupported reduction extent/type).
    if "reduction" in joined:
        reds = [
            c for c in candidates if _op_base_name(c.target) in _REDUCTION_BASE_NAMES
        ]
        if reds:
            return reds

    # 4. Atomic / scatter store mode (4x9.12).
    if "atomic" in joined or "store mode" in joined:
        atom = [
            c
            for c in candidates
            if c.target.name() in _ATOMIC_SCATTER_OP_NAMES
            or "scatter" in c.target.name()
            or "index_put" in c.target.name()
        ]
        if atom:
            return atom

    # 5. Layout / index / Max() / divisor positivity / general:
    #    First check if a sub-chain of non-view ops carries unencodable symbolic
    #    shapes/strides (e.g., Max(1, s - 1) on every tensor in a sliced sub-chain):
    #    selecting those nodes plus their immediate boundary consumer resolves the
    #    whole unencodable sub-chain in 1 retry while keeping surrounding clean-shape
    #    ops on CubeCL.
    non_views = [
        c for c in candidates if _op_base_name(c.target) not in _PURE_VIEW_BASE_NAMES
    ]
    view_set = {
        c for c in candidates if _op_base_name(c.target) in _PURE_VIEW_BASE_NAMES
    }

    if non_views:
        if any(
            tok in joined
            for tok in ("index", "Max", "positive", "layout", "stride", "Modular")
        ):
            bad_layout = {c for c in non_views if _has_unencodable_layout(c)}
            bad_inputs = bad_layout | {
                v for v in view_set if _has_unencodable_layout(v)
            }
            if bad_inputs:
                boundary = [
                    c
                    for c in non_views
                    if c in bad_layout or (_node_input_fx_nodes(c) & bad_inputs)
                ]
                if boundary:
                    return boundary

        layout_ops = [
            c
            for c in non_views
            if _op_base_name(c.target) in _LAYOUT_CREATING_BASE_NAMES
        ]
        if layout_ops:
            return layout_ops

        if view_set:
            view_consumers = [
                c for c in non_views if _node_input_fx_nodes(c) & view_set
            ]
            if view_consumers:
                return view_consumers

        non_view_set = set(non_views)
        roots = [c for c in non_views if not (_node_input_fx_nodes(c) & non_view_set)]
        if roots:
            return roots
        return [non_views[0]]

    # Only pure view ops exist in candidates: pick sinks (outermost views).
    cand_set = set(candidates)
    sinks = [c for c in candidates if not any(u in cand_set for u in c.users)]
    return sinks if sinks else [candidates[-1]]


def select_pass2_origins(
    sub_gm_orig: torch.fx.GraphModule,
    rejected_nodes: list[tuple[Any, list[str]]],
    *,
    already_forced: dict[str, tuple[str, str, str]],
    example_inputs: Any = None,
) -> tuple[dict[str, tuple[str, str, str]], list[str]]:
    """Batch-select minimal verified fallbackable FX origins across all rejected SchedulerNodes.

    Returns ``(new_forced, unresolved_reasons)``. Only returns origins that
    exist in ``sub_gm_orig``, are ``OpOverload`` ``call_function`` nodes, pass
    Gate B's device-aware ``verify_node_eager_replacement``, and were not
    already forced on an earlier attempt.
    """
    orig_nodes = list(sub_gm_orig.graph.nodes)
    orig_by_name = {n.name: n for n in orig_nodes}
    order_index = {n.name: i for i, n in enumerate(orig_nodes)}
    default_devices = _infer_graph_devices(sub_gm_orig, example_inputs=example_inputs)

    new_forced: dict[str, tuple[str, str, str]] = {}
    unresolved_reasons: list[str] = []

    for sched_node, reasons in rejected_nodes:
        ir_node = getattr(sched_node, "node", None)
        raw_origins = getattr(ir_node, "origins", None) or ()
        candidates: list[torch.fx.Node] = []
        seen_names: set[str] = set()
        for origin in raw_origins:
            name = getattr(origin, "name", None)
            if not name or name in seen_names or name in already_forced:
                continue
            seen_names.add(name)
            orig = orig_by_name.get(name)
            if (
                orig is None
                or orig.op != "call_function"
                or not isinstance(orig.target, torch._ops.OpOverload)
            ):
                continue
            ok, _ = _fallback.verify_node_eager_replacement(
                sub_gm_orig, orig, default_devices=default_devices
            )
            if ok:
                candidates.append(orig)
        candidates.sort(key=lambda n: order_index[n.name])
        if not candidates:
            unresolved_reasons.append(
                reasons[0] if reasons else "no fallbackable origin"
            )
            continue
        selected = _select_minimal_for_node(candidates, reasons)
        primary_reason = reasons[0] if reasons else "CubeCL unsupported before fusion"
        for orig in selected:
            if orig.name not in new_forced:
                new_forced[orig.name] = (
                    primary_reason,
                    "pass2_origin_guided",
                    orig.target.name(),
                )
    return new_forced, unresolved_reasons


def apply_forced_fallbacks(
    gm: torch.fx.GraphModule,
    forced: dict[str, tuple[str, str, str]],
    *,
    cpu_aten_only: bool = False,
    example_inputs: Any = None,
) -> None:
    """Attach ``NODE_FALLBACK_META_KEY`` to matching node names on a fresh FX snapshot.

    When ``cpu_aten_only`` is True (``cpu_policy`` resolved to ATen because C++
    CPU codegen is disabled or unusable), any non-placeholder CPU op directly
    feeding a forced FallbackKernel (such as a lifted 0-d CPU float64->float32
    cast) is also routed to ATen CPU ``FallbackKernel`` (tagged as
    ``cpu_scalar_ancestor``) so ``FallbackKernel.process_kernel``'s input
    realization cannot trigger ``CppScheduling`` while pure-CubeCL scalar casts
    stay lazily inlined.
    """
    if not forced:
        return
    marked_nodes: list[torch.fx.Node] = []
    for node in gm.graph.nodes:
        info = forced.get(node.name)
        if info is not None:
            node.meta[NODE_FALLBACK_META_KEY] = info
            marked_nodes.append(node)
    if not cpu_aten_only or not marked_nodes:
        return
    default_devices = _infer_graph_devices(gm, example_inputs=example_inputs)
    stack = list(marked_nodes)
    visited: set[torch.fx.Node] = set(marked_nodes)
    while stack:
        cur = stack.pop()
        for parent in _node_input_fx_nodes(cur):
            if parent in visited:
                continue
            visited.add(parent)
            if parent.op != "call_function" or not isinstance(
                parent.target, torch._ops.OpOverload
            ):
                continue
            out_tensors = _node_output_tensors(parent)
            if out_tensors and all(t.device.type == "cpu" for t in out_tensors):
                ok, _ = _fallback.verify_node_eager_replacement(
                    gm, parent, default_devices=default_devices
                )
                if ok and NODE_FALLBACK_META_KEY not in parent.meta:
                    parent.meta[NODE_FALLBACK_META_KEY] = (
                        "cpu_device_dispatch",
                        "cpu_scalar_ancestor",
                        parent.target.name(),
                    )
                stack.append(parent)


def extract_node_fallback_meta(ir_node: Any) -> tuple[str, str, str] | None:
    """Return ``(reason, pass_name, target_name)`` if ``ir_node`` came from a marked FX node.

    Deterministic across unordered ``origins`` sets: prefers genuine CUDA
    ``node_fallback`` annotations over ``cpu_scalar_ancestor`` annotations.
    """
    origins = getattr(ir_node, "origins", None)
    if not origins:
        return None
    matches: list[tuple[int, str, tuple[str, str, str]]] = []
    for origin in origins:
        meta = getattr(origin, "meta", None)
        if isinstance(meta, dict) and NODE_FALLBACK_META_KEY in meta:
            entry = meta[NODE_FALLBACK_META_KEY]
            priority = 1 if entry[1] == "cpu_scalar_ancestor" else 0
            matches.append((priority, getattr(origin, "name", ""), entry))
    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], item[1]))
    return matches[0][2]
