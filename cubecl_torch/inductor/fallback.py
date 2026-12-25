"""Layered GIL-free graceful fallback policy, eligibility gates, OutputCode adapter, and provenance.

Separates:
  - Fallback policy (``strict`` vs ``graceful``) from independent CPU execution
    policy (``strict`` | ``auto`` | ``aten`` | ``cpp``), keeping ``cpu`` device
    dispatch extensible for future CPU runtimes such as ``cubecl-cpu``.
  - Gate A exception eligibility (recognized unsupported capabilities only;
    never explicit execution policy violations, invalid configuration, or
    arbitrary compiler/runtime/control-flow errors) from Gate B replacement-path
    eligibility (verifying the target FX graph has a genuine GIL-free,
    Triton-free eager execution path rather than unconditionally wrapping
    ``gm.forward``).
  - Final accepted compilation provenance and actual runtime execution stats
    from diagnostic recovery-attempt records.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter
from typing import Any

import torch
from torch.utils import _pytree as pytree

from cubecl_torch.compiler.errors import (
    MalformedDescriptor,
    UnsupportedCubeCL,
    UnsupportedPolicyContract,
)
from cubecl_torch.inductor import rejections as _rejections
from cubecl_torch.inductor.availability import CubeCLBackendUnavailable
from cubecl_torch.runtime.launch import LaunchContractError

FALLBACK_POLICIES = ("strict", "graceful")
CPU_POLICIES = ("strict", "auto", "aten", "cpp")
PROVENANCE_CATEGORIES = (
    "inductor_extern",
    "cpu_execution",
    "node_fallback",
    "inner_graph_fallback",
    "region_fallback",
)
FALLBACK_ONLY_CATEGORIES = frozenset(
    ("node_fallback", "inner_graph_fallback", "region_fallback")
)

# Proactively constrain Inductor layout transforms under graceful fallback so
# forward saved activations match AOT fake-tensor strides even when lazy
# backward later falls back to eager, without arbitrary runtime copies.
GRACEFUL_LAYOUT_PATCHES: dict[str, Any] = {
    "layout_optimization": False,
    "force_layout_optimization": False,
    "comprehensive_padding": False,
    "pad_outputs": False,
    "keep_output_stride": True,
    "strict_output_strides": True,
}

# Verified HigherOrderOperators with genuine Triton-free eager implementations.
_VERIFIED_TRITON_FREE_HOP_NAMES = frozenset(
    (
        "flex_attention",
        "flex_attention_backward",
        "auto_functionalized",
        "auto_functionalized_v2",
        "cond",
        "while_loop",
        "switch",
        "invoke_subgraph",
    )
)

_CPU_CPP_PROBE_LOCK = threading.Lock()
_CPU_CPP_USABLE: bool | None = None


class _EscalateToRegionFallback(Exception):
    """Internal control flow: inner graph failed Gate B during synchronous compile.

    Carries the original exception so ``compile_backend`` can check Gate B on
    the pre-decomposition Dynamo region ``gm`` and either fall back at the
    region boundary or re-raise ``original``.
    """

    def __init__(self, original: Exception, reason: str) -> None:
        super().__init__(reason)
        self.original = original
        self.reason = reason


def resolve_policies(
    *,
    fallback: str = "strict",
    cpu_policy: str | None = None,
    rejections: str = "first",
) -> tuple[str, str]:
    """Validate and resolve ``(fallback, cpu_policy)``; never silently degrades."""
    if fallback not in FALLBACK_POLICIES:
        raise ValueError(
            f"unsupported fallback policy {fallback!r}; "
            f"expected one of {', '.join(FALLBACK_POLICIES)}"
        )
    if rejections not in ("first", "all"):
        raise ValueError("rejections: first or all")
    if fallback == "graceful" and rejections == "all":
        raise ValueError(
            "fallback='graceful' cannot be combined with rejections='all'; "
            "inventory scan mode requires fallback='strict'"
        )
    resolved_cpu = (
        ("strict" if fallback == "strict" else "auto")
        if cpu_policy is None
        else cpu_policy
    )
    if resolved_cpu not in CPU_POLICIES:
        raise ValueError(
            f"unsupported cpu_policy {resolved_cpu!r}; "
            f"expected one of {', '.join(CPU_POLICIES)}"
        )
    return fallback, resolved_cpu


def _probe_cpp_codegen_usable() -> bool:
    """Compile and execute a minimal CPU graph to verify usable CppScheduling.

    Checks actual Inductor C++ compilation and execution (rather than merely
    checking ``openssl`` or compiler executable presence) and rejects C++
    codegen if it fails or re-enables the GIL on free-threaded Python.
    """
    from torch._inductor import config
    from torch._inductor.compile_fx import compile_fx

    gil_before = sys._is_gil_enabled()
    cache_dir = tempfile.mkdtemp(prefix="cubecl-cpu-probe-")
    prev_cache_env = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
    try:

        def _tiny(x):
            return x + 1

        gm = torch.fx.symbolic_trace(_tiny)
        sample = torch.ones(4, dtype=torch.float32, device="cpu")
        with config.patch(
            {
                "disable_cpp_codegen": False,
                "fx_graph_cache": False,
                "compile_threads": 1,
            }
        ):
            compiled = compile_fx(gm, [sample])
            out = compiled(sample)
        if not torch.equal(out, sample + 1):
            return False
        return not (not gil_before and sys._is_gil_enabled())
    except Exception:  # noqa: BLE001 - usability probe treats any compile/run failure as unusable
        return False
    finally:
        if prev_cache_env is None:
            os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        else:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = prev_cache_env
        shutil.rmtree(cache_dir, ignore_errors=True)


def graph_needs_cpu_dispatch(gm: torch.fx.GraphModule, inputs: Any) -> bool:
    """Whether ``gm`` requires Inductor CPU backend dispatch.

    Returns ``True`` when the graph has:
      1. Any non-lifted-float64-scalar CPU tensor input;
      2. Any CPU tensor intermediate with ``ndim > 0`` (checked across both
         post-AOT ``meta['val']`` and pre-AOT Dynamo ``meta['example_value']``);
      3. Any CPU tensor returned by the graph's ``output`` node.

    Internal 0-d CPU intermediates produced by casting a Dynamo-lifted 0-d CPU
    ``float64`` scalar into a CUDA kernel (``4z8.6``) return ``False`` so
    Inductor keeps lazily inlining them without materializing a CPU buffer.
    """
    from cubecl_torch.inductor import admission

    def _meta_leaves(node: torch.fx.Node):
        for key in ("val", "example_value"):
            if key in node.meta:
                yield from pytree.tree_leaves(node.meta[key])

    for leaf in pytree.tree_leaves(inputs):
        if (
            isinstance(leaf, torch.Tensor)
            and leaf.device.type == "cpu"
            and not admission.cpu_scalar(leaf)
        ):
            return True
    for node in gm.graph.nodes:
        if node.op == "output":
            for out_node in pytree.tree_leaves(node.args):
                if isinstance(out_node, torch.fx.Node):
                    for leaf in _meta_leaves(out_node):
                        if isinstance(leaf, torch.Tensor) and leaf.device.type == "cpu":
                            return True
            continue
        for leaf in _meta_leaves(node):
            if (
                isinstance(leaf, torch.Tensor)
                and leaf.device.type == "cpu"
                and leaf.ndim > 0
            ):
                return True
    return False


def resolve_cpu_backend(cpu_policy: str) -> str:
    """Resolve ``cpu_policy`` to concrete execution mode: ``strict``, ``aten``, or ``cpp``."""
    if cpu_policy in ("strict", "aten", "cpp"):
        return cpu_policy
    if cpu_policy != "auto":
        raise ValueError(
            f"unsupported cpu_policy {cpu_policy!r}; "
            f"expected one of {', '.join(CPU_POLICIES)}"
        )
    global _CPU_CPP_USABLE
    with _CPU_CPP_PROBE_LOCK:
        if _CPU_CPP_USABLE is None:
            _CPU_CPP_USABLE = _probe_cpp_codegen_usable()
        return "cpp" if _CPU_CPP_USABLE else "aten"


def _reset_cpu_probe_cache() -> None:
    """Test helper: clear the cached ``cpu_policy='auto'`` usability probe."""
    global _CPU_CPP_USABLE
    with _CPU_CPP_PROBE_LOCK:
        _CPU_CPP_USABLE = None


def unwrap_inductor_exception(exc: Exception) -> Exception:
    """Unwrap nested ``InductorError.inner_exception`` links safely."""
    cur = exc
    for _ in range(8):
        inner = getattr(cur, "inner_exception", None)
        if inner is None or inner is cur:
            break
        cur = inner
    return cur


def classify_recoverable_exception(exc: Exception) -> tuple[str, str] | None:
    """Gate A: return ``(kind, reason)`` iff ``exc`` is a recognized capability refusal.

    Explicit execution policy violations, invalid configuration, Dynamo control
    flow, environment/build unavailability, and arbitrary compiler or runtime
    errors always return ``None`` and propagate uncaught.
    """
    from torch._dynamo.exc import RestartAnalysis
    from torch._inductor.exc import TritonMissing

    if isinstance(exc, RestartAnalysis):
        return None
    cause = unwrap_inductor_exception(exc)
    if isinstance(
        cause,
        (
            RestartAnalysis,
            UnsupportedPolicyContract,
            _rejections.Stop,
            CubeCLBackendUnavailable,
            MalformedDescriptor,
            LaunchContractError,
        ),
    ):
        return None
    if isinstance(cause, UnsupportedCubeCL):
        return ("unsupported_cubecl", str(cause))
    if isinstance(cause, TritonMissing):
        return ("triton_missing", str(cause))
    return None


def _is_triton_module_target(target: Any) -> bool:
    mod = getattr(target, "__module__", "") or ""
    return mod == "triton" or mod.startswith(
        ("triton.", "torch._higher_order_ops.triton_kernel_wrap")
    )


_CONCRETE_EAGER_DISPATCH_KEYS = (
    "CUDA",
    "CPU",
    "CompositeExplicitAutograd",
    "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd",
    "BackendSelect",
)


def _op_has_eager_kernel(op: torch._ops.OpOverload) -> bool:
    """Return True iff ``op`` has a concrete eager/composite execution kernel.

    Checks concrete execution dispatch keys rather than ``_dispatch_has_kernel``
    (which also returns True for Meta/FakeTensor-only registrations) and
    explicitly rejects Inductor-internal primitives.
    """
    name = op.name()
    if name.startswith(("prims::inductor_", "inductor::")):
        return False
    return any(
        torch._C._dispatch_has_kernel_for_dispatch_key(name, key)
        for key in _CONCRETE_EAGER_DISPATCH_KEYS
    )


def verify_eager_replacement(
    gm: torch.fx.GraphModule,
    *,
    _visited: set[int] | None = None,
) -> tuple[bool, str | None]:
    """Gate B: verify ``gm`` has a genuine GIL-free, Triton-free eager replacement path.

    Checking the absence of Triton kernel wrappers alone is insufficient: we
    also reject unverified HigherOrderOperators, Inductor-internal decomposed
    primitives (``prims::inductor_*``, ``inductor::*``), ops lacking a concrete
    PyTorch dispatch kernel, and any target originating from ``triton``.
    """
    from torch._inductor.compile_fx_ext import _graph_contains_triton_kernel_wrappers

    if _visited is None:
        _visited = set()
    gm_id = id(gm)
    if gm_id in _visited:
        return (True, None)
    _visited.add(gm_id)

    if _graph_contains_triton_kernel_wrappers(gm):
        return (
            False,
            "graph contains Triton kernel wrappers (no Triton-free eager path)",
        )

    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        if node.op == "get_attr":
            sub = _resolve_attr(gm, str(node.target))
            if isinstance(sub, torch.fx.GraphModule):
                ok, why = verify_eager_replacement(sub, _visited=_visited)
                if not ok:
                    return (False, why)
            elif _is_triton_module_target(sub):
                return (False, f"graph references Triton attribute: {node.target}")
            continue
        if node.op == "call_module":
            sub = _resolve_attr(gm, str(node.target))
            if isinstance(sub, torch.fx.GraphModule):
                ok, why = verify_eager_replacement(sub, _visited=_visited)
                if not ok:
                    return (False, why)
            elif _is_triton_module_target(type(sub)):
                return (False, f"graph invokes Triton module: {node.target}")
            continue
        target = node.target
        if _is_triton_module_target(target):
            return (False, f"graph calls Triton target: {target}")
        if isinstance(target, torch._ops.HigherOrderOperator):
            hop_name = getattr(target, "_name", "") or str(target)
            if hop_name not in _VERIFIED_TRITON_FREE_HOP_NAMES:
                return (
                    False,
                    f"unverified HigherOrderOperator for eager replacement: {hop_name}",
                )
            continue
        if isinstance(target, torch._ops.OpOverload) and not _op_has_eager_kernel(
            target
        ):
            return (
                False,
                f"op has no verified eager replacement kernel: {target.name()}",
            )
    return (True, None)


def _resolve_attr(gm: torch.fx.GraphModule, target: str) -> Any:
    obj: Any = gm
    for part in target.split("."):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
    return obj


@dataclasses.dataclass(frozen=True)
class FallbackEvent:
    """One final accepted compilation provenance record."""

    category: str
    phase: str
    reason: str
    target: str
    count: int = 1
    region_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class FallbackRecorder:
    """Thread-safe 5-way provenance recorder separating accepted records, execution, and diagnostics."""

    def __init__(self, *, nvtx: bool = False) -> None:
        self._lock = threading.Lock()
        self._accepted: list[FallbackEvent] = []
        self._execution: dict[str, dict[str, float | int]] = {}
        self._recovery_attempts: list[dict[str, Any]] = []
        self.nvtx = nvtx

    def record_accepted(
        self,
        category: str,
        *,
        phase: str,
        reason: str,
        target: str,
        count: int = 1,
        region_index: int | None = None,
    ) -> None:
        if category not in PROVENANCE_CATEGORIES:
            raise ValueError(f"unknown provenance category {category!r}")
        event = FallbackEvent(
            category=category,
            phase=phase,
            reason=reason,
            target=target,
            count=count,
            region_index=region_index,
        )
        with self._lock:
            self._accepted.append(event)

    def record_execution(self, category: str, elapsed_ms: float) -> None:
        if category not in PROVENANCE_CATEGORIES:
            raise ValueError(f"unknown provenance category {category!r}")
        with self._lock:
            entry = self._execution.setdefault(category, {"calls": 0, "host_ms": 0.0})
            entry["calls"] = int(entry["calls"]) + 1
            entry["host_ms"] = float(entry["host_ms"]) + float(elapsed_ms)

    def record_recovery_attempt(
        self,
        *,
        phase: str,
        attempt: int,
        outcome: str,
        reasons: list[str],
        region_index: int | None = None,
    ) -> None:
        """Record a diagnostic recovery attempt (never counted in accepted fallback coverage)."""
        with self._lock:
            self._recovery_attempts.append(
                {
                    "region_index": region_index,
                    "phase": phase,
                    "attempt": attempt,
                    "outcome": outcome,
                    "reasons": list(reasons),
                }
            )

    def accepted_events(self) -> list[FallbackEvent]:
        with self._lock:
            return list(self._accepted)

    def recovery_attempts(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recovery_attempts)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            by_category: dict[str, dict[str, int]] = {}
            by_reason: Counter[str] = Counter()
            for ev in self._accepted:
                bucket = by_category.setdefault(ev.category, {"events": 0, "count": 0})
                bucket["events"] += 1
                bucket["count"] += ev.count
                if ev.category in FALLBACK_ONLY_CATEGORIES:
                    by_reason[ev.reason] += ev.count
            return {
                "by_category": by_category,
                "by_reason": dict(by_reason.most_common()),
                "execution": {k: dict(v) for k, v in self._execution.items()},
                "events": [ev.to_dict() for ev in self._accepted],
                "recovery_attempts": list(self._recovery_attempts),
            }


def _extract_output_strides(gm: torch.fx.GraphModule) -> list[tuple[str, ...] | None]:
    from torch._inductor.utils import output_node
    from torch.fx.experimental.symbolic_shapes import (
        SymExprPrinter,
        free_unbacked_symbols,
    )

    out_node = output_node(gm)
    if out_node is None or not out_node.args:
        return []
    outputs = out_node.args[0]
    if not isinstance(outputs, (tuple, list)):
        outputs = (outputs,)
    printer = SymExprPrinter()
    strides: list[tuple[str, ...] | None] = []
    for item in outputs:
        val = item.meta.get("val") if isinstance(item, torch.fx.Node) else None
        if (
            isinstance(val, torch.Tensor)
            and len(free_unbacked_symbols(val.stride())) == 0
        ):
            strides.append(
                tuple(
                    printer.doprint(s.node.expr if isinstance(s, torch.SymInt) else s)
                    for s in val.stride()
                )
            )
        else:
            strides.append(None)
    return strides


def _make_output_code_class():
    """Construct ``EagerFallbackOutputCode`` lazily after Inductor overlay installation."""
    from torch._functorch._aot_autograd.autograd_cache import BypassAOTAutogradCache
    from torch._guards import TracingContext
    from torch._inductor.compile_fx import make_boxed_func
    from torch._inductor.output_code import OutputCode
    from torch._inductor.utils import BoxedBool, set_tracing_context_output_strides

    class EagerFallbackOutputCode(OutputCode):
        """Inductor ``OutputCode`` adapter for verified Triton-free inner-graph eager fallback.

        Never retries at execution time, never serializes into AOT/FX caches,
        and preserves boxed AOT calling conventions across forward, inference,
        and lazy backward compilation.
        """

        _boxed_call = True

        def __init__(
            self,
            gm: torch.fx.GraphModule,
            *,
            phase: str,
            reason: str,
            recorder: FallbackRecorder | None = None,
            region_index: int | None = None,
        ) -> None:
            # Instance attribute so functools.wraps / torch._dynamo.disable copies it.
            self._boxed_call = True
            self.gm = gm
            self.phase = phase
            self.reason = reason
            self.recorder = recorder
            self.region_index = region_index
            self.output_strides = _extract_output_strides(gm)
            self._boxed_fn = make_boxed_func(gm.forward)
            self._nvtx_label = f"cubecl_fallback:inner_graph:{phase}"

        def __call__(self, inputs: list[Any]) -> Any:
            recorder = self.recorder
            if recorder is None:
                return self._boxed_fn(inputs)
            if recorder.nvtx:
                with torch.profiler.record_function(self._nvtx_label):
                    if torch.cuda.is_available() and torch.cuda.is_initialized():
                        with torch.cuda.nvtx.range(self._nvtx_label):
                            t0 = time.perf_counter()
                            out = self._boxed_fn(inputs)
                            elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    else:
                        t0 = time.perf_counter()
                        out = self._boxed_fn(inputs)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
            else:
                t0 = time.perf_counter()
                out = self._boxed_fn(inputs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            recorder.record_execution("inner_graph_fallback", elapsed_ms)
            return out

        def post_compile(
            self,
            example_inputs: Any,
            constants: Any,
            graph_kwargs: Any,
        ) -> None:
            cudagraphs = (
                graph_kwargs.get("cudagraphs")
                if isinstance(graph_kwargs, dict)
                else None
            )
            if cudagraphs is not None:
                BoxedBool.disable(cudagraphs)
            ctx = TracingContext.try_get()
            if (
                ctx is not None
                and ctx.output_strides is not None
                and len(ctx.output_strides) == 0
            ):
                set_tracing_context_output_strides(example_inputs, self)

        def prepare_for_serialization(self) -> None:
            raise BypassAOTAutogradCache(
                "CubeCL eager fallback graph is not serializable"
            )

        def set_triton_bundle(self, triton_bundle: Any) -> None:
            pass

    return EagerFallbackOutputCode


_OUTPUT_CODE_CLS: type | None = None
_OUTPUT_CODE_LOCK = threading.Lock()


def make_eager_fallback_output_code(
    gm: torch.fx.GraphModule,
    *,
    phase: str,
    reason: str,
    recorder: FallbackRecorder | None = None,
    region_index: int | None = None,
) -> Any:
    """Create an ``EagerFallbackOutputCode`` after Inductor overlay is installed."""
    global _OUTPUT_CODE_CLS
    with _OUTPUT_CODE_LOCK:
        if _OUTPUT_CODE_CLS is None:
            _OUTPUT_CODE_CLS = _make_output_code_class()
    return _OUTPUT_CODE_CLS(
        gm,
        phase=phase,
        reason=reason,
        recorder=recorder,
        region_index=region_index,
    )


class RegionEagerWrapper:
    """Callable wrapper for Dynamo-region eager fallback; zero execution-time retry."""

    def __init__(
        self,
        gm: torch.fx.GraphModule,
        *,
        reason: str,
        recorder: FallbackRecorder | None = None,
        region_index: int | None = None,
    ) -> None:
        self.gm = gm
        self.reason = reason
        self.recorder = recorder
        self.region_index = region_index
        self._forward = gm.forward
        self._nvtx_label = "cubecl_fallback:region"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        recorder = self.recorder
        if recorder is None:
            return self._forward(*args, **kwargs)
        if recorder.nvtx:
            with torch.profiler.record_function(self._nvtx_label):
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    with torch.cuda.nvtx.range(self._nvtx_label):
                        t0 = time.perf_counter()
                        out = self._forward(*args, **kwargs)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    t0 = time.perf_counter()
                    out = self._forward(*args, **kwargs)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
        else:
            t0 = time.perf_counter()
            out = self._forward(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        recorder.record_execution("region_fallback", elapsed_ms)
        return out


def classify_extern_nodes(nodes: list[Any]) -> tuple[list[str], list[str]]:
    """Classify non-CubeCL scheduler nodes into ``(cpu_targets, inductor_extern_targets)``.

    Uses Inductor's own node/device types:
      - ``NopKernelSchedulerNode`` (no-op buffer/alias markers) are ignored.
      - CPU-device ``SchedulerNode`` (``CppScheduling``), CPU-device
        ``ExternKernelSchedulerNode``, and ``DeviceCopy`` belong to
        ``cpu_execution``.
      - All other ``ExternKernelSchedulerNode``s (cuBLAS, cuDNN, FlashAttention,
        native Inductor fallbacks such as ``aten.sort`` or ``RandomSeeds``)
        belong to ``inductor_extern``.
    """
    from torch._inductor import ir as inductor_ir
    from torch._inductor.scheduler import (
        ExternKernelSchedulerNode,
        NopKernelSchedulerNode,
        SchedulerNode,
    )

    cpu_targets: list[str] = []
    extern_targets: list[str] = []
    for n in nodes:
        if isinstance(n, NopKernelSchedulerNode):
            continue
        if isinstance(n, SchedulerNode):
            device = n.get_device() if getattr(n, "node", None) is not None else None
            if device is not None and device.type == "cpu":
                cpu_targets.append(f"cpp:{n.get_name()}")
            continue
        if not isinstance(n, ExternKernelSchedulerNode):
            continue
        ir_node = getattr(n, "node", None)
        if ir_node is None:
            continue
        op_name = str(
            getattr(ir_node, "op_overload", None)
            or getattr(ir_node, "python_kernel_name", None)
            or type(ir_node).__name__
        )
        device = n.get_device()
        if isinstance(ir_node, inductor_ir.DeviceCopy) or (
            device is not None and device.type == "cpu"
        ):
            cpu_targets.append(op_name)
        else:
            extern_targets.append(op_name)
    return cpu_targets, extern_targets
