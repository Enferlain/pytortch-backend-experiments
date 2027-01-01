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

import copy
import dataclasses
import os
import subprocess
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


_CPU_PROBE_SCRIPT = """
import sys
try:
    require_gil_free = len(sys.argv) > 1 and sys.argv[1] == "1"
    gil_before = sys._is_gil_enabled()
    if require_gil_free and gil_before:
        sys.exit(1)
    import torch
    from torch._inductor import config
    from torch._inductor.compile_fx import compile_fx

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
    ok = bool(torch.equal(out, sample + 1)) and (
        not sys._is_gil_enabled() if (require_gil_free or not gil_before) else True
    )
    sys.exit(0 if ok else 1)
except Exception:
    sys.exit(1)
"""


def _probe_cpp_codegen_usable() -> bool:
    """Compile and execute a minimal CPU graph in an isolated subprocess.

    Isolates the probe from the main process so neither
    ``TORCHINDUCTOR_CACHE_DIR`` nor main-process GIL state can be contaminated
    by an unsuccessful C++ codegen attempt, and owns the temporary cache
    directory in the parent so timeout/crash cannot leak files.

    Never injects ``PYTHON_GIL=0`` or ``-X gil=0``: when the parent has the GIL
    disabled, the child must start and stay naturally GIL-free so any C++
    extension that triggers GIL re-enablement fails the probe.
    """
    parent_gil_disabled = not sys._is_gil_enabled()
    env = os.environ.copy()
    cmd = [sys.executable]
    if parent_gil_disabled:
        # Remove any forced PYTHON_GIL override so CPython naturally enforces
        # free-threaded extension compatibility (Py_MOD_GIL_NOT_USED).
        env.pop("PYTHON_GIL", None)
    elif "gil" in sys._xoptions:
        cmd.extend(["-X", f"gil={sys._xoptions['gil']}"])
    cmd.extend(["-c", _CPU_PROBE_SCRIPT, "1" if parent_gil_disabled else "0"])
    try:
        with tempfile.TemporaryDirectory(prefix="cubecl-cpu-probe-") as cache_dir:
            env["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                timeout=60,
                check=False,
            )
            return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def snapshot_graph_module(mod: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Copy ``mod.graph`` while preserving exact live parameter/buffer/module identities.

    Unlike ``copy.deepcopy(mod)``, this never clones live ``Tensor``s,
    ``nn.Parameter``s, registered buffers, or stateful ``nn.Module`` instances,
    so in-place mutations on ``get_attr``-owned state remain visible on the
    caller's live module while isolating the FX graph from in-place passes.
    """
    if not isinstance(mod, torch.fx.GraphModule):
        return mod
    new_graph = torch.fx.Graph()
    val_map: dict[torch.fx.Node, torch.fx.Node] = {}
    ret = new_graph.graph_copy(mod.graph, val_map)
    orig_out = next((n for n in reversed(mod.graph.nodes) if n.op == "output"), None)
    if orig_out is not None:
        new_out = new_graph.output(ret, type_expr=getattr(orig_out, "type", None))
        if orig_out.meta:
            new_out.meta.update(orig_out.meta)
    new_graph._codegen = copy.deepcopy(mod.graph._codegen)
    if getattr(mod.graph, "_tracer_cls", None) is not None:
        new_graph._tracer_cls = mod.graph._tracer_cls
    if getattr(mod.graph, "_tracer_extras", None):
        new_graph._tracer_extras = dict(mod.graph._tracer_extras)
    if getattr(mod.graph, "_co_fields", None):
        new_graph._co_fields = dict(mod.graph._co_fields)

    class _ShallowRoot(torch.nn.Module):
        pass

    root = _ShallowRoot()
    extra_attrs: dict[str, Any] = {}
    skip_keys = frozenset(
        (
            "_graph",
            "_modules",
            "_parameters",
            "_buffers",
            "meta",
            "_code",
            "_replace_hooks",
            "_create_node_hooks",
            "_erase_node_hooks",
            "_deepcopy_hooks",
            "_non_persistent_buffers_set",
        )
    )
    for k, v in mod.__dict__.items():
        if k in skip_keys:
            continue
        extra_attrs[k] = v
        root.__dict__[k] = v
    root._non_persistent_buffers_set = set(mod._non_persistent_buffers_set)
    root._parameters = dict(mod._parameters)
    root._buffers = dict(mod._buffers)
    snap_modules = {
        k: (snapshot_graph_module(v) if isinstance(v, torch.fx.GraphModule) else v)
        for k, v in mod._modules.items()
    }
    root._modules = dict(snap_modules)

    snap = torch.fx.GraphModule(root, new_graph)
    # Preserve all live parameters, buffers, child modules, and plain attributes
    # owned by ``mod`` (even if only referenced from an enclosing outer graph
    # via ``get_attr("sub.attr")``) without cloning any tensors.
    for k, v in extra_attrs.items():
        if k not in snap.__dict__:
            snap.__dict__[k] = v
    snap._non_persistent_buffers_set.update(mod._non_persistent_buffers_set)
    for k, v in mod._parameters.items():
        if k not in snap._parameters:
            snap._parameters[k] = v
    for k, v in mod._buffers.items():
        if k not in snap._buffers:
            snap._buffers[k] = v
    for k, v in snap_modules.items():
        if k not in snap._modules:
            snap._modules[k] = v
    if hasattr(mod, "meta") and isinstance(mod.meta, dict):
        snap.meta = dict(mod.meta)
    return snap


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


_COMPOSITE_EAGER_DISPATCH_KEYS = (
    "CompositeExplicitAutograd",
    "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd",
    "BackendSelect",
)

_DEVICE_DISPATCH_KEYS: dict[str, tuple[str, ...]] = {
    "cuda": ("CUDA", *_COMPOSITE_EAGER_DISPATCH_KEYS),
    "cpu": ("CPU", *_COMPOSITE_EAGER_DISPATCH_KEYS),
}

# Conservative allowlist of Python callable modules verified to be Triton-free.
# Unknown user/third-party functions and Inductor/Triton internals are rejected.
_VERIFIED_CALLABLE_MODULES = frozenset(
    (
        "builtins",
        "operator",
        "_operator",
        "math",
        "functools",
        "collections",
        "torch",
        "torch._C",
        "torch._C._nn",
        "torch._C._linalg",
        "torch._C._special",
        "torch._C._fft",
        "torch._C._sparse",
        "torch._C._autograd",
        "torch._refs",
        "torch._prims",
        "torch._prims_common",
        "torch.functional",
        "torch.nn.functional",
        "torch.special",
        "torch.linalg",
        "torch.fft",
        "torch.sparse",
        "torch.utils._pytree",
        "torch.amp",
        "torch.amp.autocast_mode",
        "torch.cuda.amp",
        "torch.cuda.amp.autocast_mode",
        "torch.autograd.grad_mode",
        "torch.nn.attention.flex_attention",
        "torch.nn.attention",
        "torch._tensor",
        "torch._ops",
    )
)

_VERIFIED_CONTAINER_METHODS = frozenset(
    (
        "keys",
        "values",
        "items",
        "get",
        "copy",
        "index",
        "count",
    )
)


_MISSING = object()


def _device_type_from_str(dev_str: str) -> str | None:
    try:
        return torch.device(dev_str).type
    except (RuntimeError, TypeError, ValueError):
        return None


def _tensor_devices_from_obj(obj: Any) -> set[str]:
    devices: set[str] = set()
    for leaf in pytree.tree_leaves(obj):
        if isinstance(leaf, torch.Tensor):
            devices.add(leaf.device.type)
        elif isinstance(leaf, torch.device):
            devices.add(leaf.type)
    return devices


def _node_execution_devices(
    node: torch.fx.Node, default_devices: frozenset[str]
) -> tuple[frozenset[str], bool]:
    """Infer concrete execution device type(s) for an FX node.

    Returns ``(devices, exact)`` where ``exact`` is ``True`` when the devices
    came from the node's own metadata/arguments (so PyTorch's CUDA > CPU
    dispatch priority applies) and ``False`` when falling back to graph-level
    ``default_devices`` (so every candidate device must be verified).
    """
    devices: set[str] = set()
    for key in ("val", "example_value"):
        if key in node.meta:
            devices |= _tensor_devices_from_obj(node.meta[key])
    dev_kw = node.kwargs.get("device")
    if isinstance(dev_kw, str):
        parsed = _device_type_from_str(dev_kw)
        if parsed is not None:
            devices.add(parsed)
    for arg in pytree.tree_leaves((node.args, node.kwargs)):
        if isinstance(arg, torch.fx.Node):
            for key in ("val", "example_value"):
                if key in arg.meta:
                    devices |= _tensor_devices_from_obj(arg.meta[key])
        else:
            devices |= _tensor_devices_from_obj(arg)
    if devices:
        return (frozenset(devices), True)
    return (default_devices, False)


def verify_op_eager_replacement(
    op: torch._ops.OpOverload,
    devices: frozenset[str] = frozenset(),
    *,
    exact_devices: bool = True,
) -> tuple[bool, str | None]:
    """Verify ``op`` has a concrete eager/composite kernel applicable to ``devices``.

    Shared by Checkpoint 1 Gate B and Checkpoint 2 node-level recovery.
    Rejects Inductor-internal primitives (``prims::inductor_*``, ``inductor::*``)
    and rejects ops whose registered dispatch keys do not cover the execution
    device(s) (e.g. a CPU-only op invoked on CUDA tensors).
    """
    name = op.name()
    if name.startswith(("prims::inductor_", "inductor::")):
        return (False, f"op has no verified eager replacement kernel: {name}")
    target_devices = devices if devices else frozenset(("cpu",))
    for dev in sorted(target_devices):
        if dev not in _DEVICE_DISPATCH_KEYS:
            return (
                False,
                f"op {name} targets unverified execution device {dev!r}",
            )
    if exact_devices:
        # PyTorch's dispatcher prioritizes CUDA over CPU for mixed CUDA+CPU
        # invocations (e.g. CUDA ops with CPU scalar args or CPU philox outputs).
        required_devices = ("cuda",) if "cuda" in target_devices else ("cpu",)
    else:
        required_devices = tuple(sorted(target_devices))
    for dev in required_devices:
        keys = _DEVICE_DISPATCH_KEYS[dev]
        if not any(
            torch._C._dispatch_has_kernel_for_dispatch_key(name, key) for key in keys
        ):
            return (
                False,
                f"op {name} has no concrete eager kernel for device {dev!r}",
            )
    return (True, None)


def _is_verified_python_callable(target: Any) -> bool:
    if _is_triton_module_target(target):
        return False
    if getattr(target, "__objclass__", None) in (torch.Tensor, torch._C.TensorBase):
        return getattr(target, "__name__", None) != "apply_"
    mod = getattr(target, "__module__", None) or ""
    if mod == "torch._tensor" and getattr(target, "__name__", None) == "apply_":
        return False
    if mod in _VERIFIED_CALLABLE_MODULES:
        return True
    if mod.startswith(("torch._refs.", "torch._prims.", "torch.nn.functional.")):
        return True
    return isinstance(target, type) and issubclass(
        target, (torch.Tensor, int, float, bool, tuple, list, slice)
    )


def _verify_call_method_node(
    gm: torch.fx.GraphModule,
    node: torch.fx.Node,
    *,
    default_devices: frozenset[str],
) -> tuple[bool, str | None]:
    method_name = str(node.target)
    if not node.args:
        return (False, f"call_method missing receiver: {method_name}")
    if method_name == "apply_":
        return (False, "unverified Python callback Tensor method: apply_")
    dev_kw = node.kwargs.get("device")
    if isinstance(dev_kw, torch.device) and dev_kw.type not in _DEVICE_DISPATCH_KEYS:
        return (
            False,
            f"call_method {method_name} targets unverified device {dev_kw.type!r}",
        )
    if isinstance(dev_kw, str):
        parsed = _device_type_from_str(dev_kw)
        if parsed is None or parsed not in _DEVICE_DISPATCH_KEYS:
            return (
                False,
                f"call_method {method_name} targets unverified device {dev_kw!r}",
            )
    recv = node.args[0]
    recv_val: Any = _MISSING
    if isinstance(recv, torch.fx.Node):
        for key in ("val", "example_value"):
            if key in recv.meta:
                recv_val = recv.meta[key]
                break
        if recv_val is _MISSING and recv.op == "get_attr":
            recv_val = _resolve_attr(gm, str(recv.target))
            if recv_val is _MISSING:
                return (
                    False,
                    f"call_method receiver attribute missing: {recv.target}.{method_name}",
                )
    else:
        recv_val = recv

    if recv_val is not _MISSING:
        if isinstance(recv_val, torch.Tensor):
            if recv_val.device.type not in _DEVICE_DISPATCH_KEYS:
                return (
                    False,
                    f"call_method {method_name} targets unverified device {recv_val.device.type!r}",
                )
            if hasattr(torch.Tensor, method_name):
                return (True, None)
            return (
                False,
                f"unverified Tensor method for eager replacement: {method_name}",
            )
        if isinstance(recv_val, (dict, list, tuple)):
            if method_name in _VERIFIED_CONTAINER_METHODS:
                return (True, None)
            return (
                False,
                f"unverified container method for eager replacement: {method_name}",
            )
        return (
            False,
            f"call_method {method_name} on unverified receiver type {type(recv_val).__name__}",
        )

    for dev in default_devices:
        if dev not in _DEVICE_DISPATCH_KEYS:
            return (
                False,
                f"call_method {method_name} targets unverified device {dev!r}",
            )
    if hasattr(torch.Tensor, method_name):
        return (True, None)
    return (False, f"unverified method for eager replacement: {method_name}")


def verify_node_eager_replacement(
    gm: torch.fx.GraphModule,
    node: torch.fx.Node,
    *,
    default_devices: frozenset[str] = frozenset(),
    _visited: set[int] | None = None,
) -> tuple[bool, str | None]:
    """Verify a single FX node has a genuine device-valid, Triton-free eager replacement."""
    if node.op in ("placeholder", "output"):
        return (True, None)
    if node.op == "get_attr":
        sub = _resolve_attr(gm, str(node.target))
        if sub is _MISSING:
            return (False, f"missing attribute for eager fallback: {node.target}")
        if isinstance(sub, torch.fx.GraphModule):
            return verify_eager_replacement(
                sub, default_devices=default_devices, _visited=_visited
            )
        if _is_triton_module_target(sub):
            return (False, f"graph references Triton attribute: {node.target}")
        return (True, None)
    if node.op == "call_module":
        sub = _resolve_attr(gm, str(node.target))
        if sub is _MISSING or sub is None:
            return (
                False,
                f"missing module attribute for eager fallback: {node.target}",
            )
        if isinstance(sub, torch.fx.GraphModule):
            return verify_eager_replacement(
                sub, default_devices=default_devices, _visited=_visited
            )
        mod_type = type(sub)
        if _is_triton_module_target(mod_type):
            return (False, f"graph invokes Triton module: {node.target}")
        if (getattr(mod_type, "__module__", "") or "").startswith("torch.nn.modules."):
            return (True, None)
        return (
            False,
            f"unverified non-FX module for eager replacement: {mod_type.__module__}.{mod_type.__qualname__}",
        )
    target = node.target
    if node.op == "call_method":
        return _verify_call_method_node(gm, node, default_devices=default_devices)
    # call_function
    if _is_triton_module_target(target):
        return (False, f"graph calls Triton target: {target}")
    if isinstance(target, torch._ops.HigherOrderOperator):
        hop_name = getattr(target, "_name", "") or str(target)
        if hop_name not in _VERIFIED_TRITON_FREE_HOP_NAMES:
            return (
                False,
                f"unverified HigherOrderOperator for eager replacement: {hop_name}",
            )
        return (True, None)
    if isinstance(target, torch._ops.OpOverload):
        devices, exact = _node_execution_devices(node, default_devices)
        return verify_op_eager_replacement(target, devices, exact_devices=exact)
    if isinstance(target, torch._ops.OpOverloadPacket):
        overloads = list(target.overloads()) if hasattr(target, "overloads") else []
        if not overloads:
            return (
                False,
                f"unverified OpOverloadPacket for eager replacement: {target}",
            )
        devices, exact = _node_execution_devices(node, default_devices)
        for ov_name in overloads:
            ov = getattr(target, ov_name, None)
            if not isinstance(ov, torch._ops.OpOverload):
                return (
                    False,
                    f"unverified OpOverloadPacket overload for eager replacement: {target}.{ov_name}",
                )
            ok, why = verify_op_eager_replacement(ov, devices, exact_devices=exact)
            if not ok:
                return (False, why)
        return (True, None)
    if _is_verified_python_callable(target):
        return (True, None)
    return (
        False,
        f"unverified Python callable for eager replacement: {getattr(target, '__module__', None)}.{getattr(target, '__qualname__', repr(target))}",
    )


def verify_eager_replacement(
    gm: torch.fx.GraphModule,
    *,
    example_inputs: Any = None,
    default_devices: frozenset[str] = frozenset(),
    _visited: set[int] | None = None,
) -> tuple[bool, str | None]:
    """Gate B: verify ``gm`` has a genuine device-valid, GIL-free, Triton-free eager path.

    Checking the absence of Triton kernel wrappers alone is insufficient: we
    verify every node conservatively against device-applicable concrete PyTorch
    dispatch keys, verified Triton-free HOPs, built-in PyTorch modules/callables,
    and recursively inspect nested ``GraphModule`` subgraphs.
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

    inferred_devices = set(default_devices)
    if example_inputs is not None:
        inferred_devices |= _tensor_devices_from_obj(example_inputs)
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            for key in ("val", "example_value"):
                if key in node.meta:
                    inferred_devices |= _tensor_devices_from_obj(node.meta[key])
    eff_devices = frozenset(inferred_devices)

    for node in gm.graph.nodes:
        ok, why = verify_node_eager_replacement(
            gm, node, default_devices=eff_devices, _visited=_visited
        )
        if not ok:
            return (False, why)
    return (True, None)


def _resolve_attr(gm: torch.fx.GraphModule, target: str) -> Any:
    obj: Any = gm
    for part in target.split("."):
        if not hasattr(obj, part):
            return _MISSING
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

    def commit_staged(self, staged: FallbackRecorder) -> None:
        """Commit staged region-level accepted events and diagnostics once finalized."""
        events = staged.accepted_events()
        attempts = staged.recovery_attempts()
        if not events and not attempts:
            return
        with self._lock:
            self._accepted.extend(events)
            self._recovery_attempts.extend(attempts)

    def abandon_staged(
        self,
        staged: FallbackRecorder,
        *,
        reason: str,
        outcome: str = "abandoned_by_region_fallback",
    ) -> None:
        """Record abandoned staged inner-graph events strictly as recovery diagnostics."""
        events = staged.accepted_events()
        attempts = staged.recovery_attempts()
        if not events and not attempts:
            return
        with self._lock:
            self._recovery_attempts.extend(attempts)
            for idx, ev in enumerate(events, start=1):
                self._recovery_attempts.append(
                    {
                        "region_index": ev.region_index,
                        "phase": ev.phase,
                        "attempt": idx,
                        "outcome": outcome,
                        "abandoned_category": ev.category,
                        "abandoned_target": ev.target,
                        "reasons": [ev.reason, reason],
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


def _refuse_eager_fallback_in_manual_capture(args: Any, kwargs: Any = None) -> None:
    """Conservatively refuse graceful eager fallback execution inside an active
    caller-owned CUDA graph capture.

    Automatic Inductor capture (``mode="reduce-overhead"``) disables CUDA graphs
    for inner-graph fallbacks via ``BoxedBool.disable`` and never wraps region
    fallbacks, so they execute outside capture. Inside a caller-opened
    ``torch.cuda.graph(...)``, normal eager fallback eligibility does not imply
    capture compatibility, so refuse upfront before partially recording a graph.
    """
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return
    if torch._C._cuda_isCurrentStreamCapturing():
        raise RuntimeError(
            "CubeCL graceful eager fallback is refused inside an active manual "
            "CUDA graph capture; capture only CubeCL-supported graphs or disable "
            "capture around fallback regions"
        )
    from cubecl_torch.runtime.launch import _capturing

    checked = {torch._C._cuda_getDevice()}

    def _scan(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            if obj.device.type == "cuda" and obj.device.index is not None:
                idx = obj.device.index
                if idx not in checked:
                    checked.add(idx)
                    if _capturing(idx):
                        raise RuntimeError(
                            "CubeCL graceful eager fallback is refused inside an "
                            "active manual CUDA graph capture; capture only "
                            "CubeCL-supported graphs or disable capture around "
                            "fallback regions"
                        )
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _scan(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                _scan(item)

    _scan(args)
    if kwargs:
        _scan(kwargs)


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
            _refuse_eager_fallback_in_manual_capture(inputs)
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
        _refuse_eager_fallback_in_manual_capture(args, kwargs)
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


def _device_copy_touches_cpu(ir_node: Any, dst_device: Any) -> bool:
    """Return True when a ``DeviceCopy`` has CPU as either source or destination."""
    if dst_device is not None and dst_device.type == "cpu":
        return True
    for inp in getattr(ir_node, "inputs", ()) or ():
        get_dev = getattr(inp, "get_device", None)
        src_dev = get_dev() if callable(get_dev) else None
        if src_dev is not None and src_dev.type == "cpu":
            return True
    return False


def classify_scheduler_nodes(
    nodes: list[Any],
) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Classify non-CubeCL scheduler nodes into ``(node_fallbacks, cpu_targets, inductor_extern_targets)``.

    Uses Inductor's own node/device types and ``NODE_FALLBACK_META_KEY`` origins:
      - ``NopKernelSchedulerNode`` and ``MultiOutput`` alias wrappers are ignored.
      - CPU-device ``SchedulerNode`` (``CppScheduling``), CPU-device
        ``ExternKernelSchedulerNode``, and CPU-touching ``DeviceCopy`` belong to
        ``cpu_execution``.
      - CUDA-to-CUDA ``DeviceCopy`` (neither source nor destination is CPU)
        belongs to ``inductor_extern``.
      - ``ExternKernelSchedulerNode``s whose ``ir_node.origins`` carry
        ``cubecl_node_fallback`` metadata belong to ``node_fallback`` as
        ``(target_name, reason)`` pairs.
      - All other ``ExternKernelSchedulerNode``s (cuBLAS, cuDNN, FlashAttention,
        ``_c10d_functional`` collectives, native Inductor fallbacks such as
        ``aten.sort`` or ``RandomSeeds``) belong to ``inductor_extern``.
    """
    from torch._inductor import ir as inductor_ir
    from torch._inductor.scheduler import (
        ExternKernelSchedulerNode,
        NopKernelSchedulerNode,
        SchedulerNode,
    )

    from cubecl_torch.inductor.node_fallback import extract_node_fallback_meta

    node_fallbacks: list[tuple[str, str]] = []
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
        if ir_node is None or isinstance(ir_node, inductor_ir.MultiOutput):
            continue
        fb_meta = extract_node_fallback_meta(ir_node)
        if fb_meta is not None:
            reason, pass_name, target_name = fb_meta
            device = n.get_device()
            if pass_name == "cpu_scalar_ancestor" or (
                device is not None and device.type == "cpu"
            ):
                cpu_targets.append(target_name)
            else:
                node_fallbacks.append((target_name, reason))
            continue
        op_name = str(
            getattr(ir_node, "op_overload", None)
            or getattr(ir_node, "python_kernel_name", None)
            or type(ir_node).__name__
        )
        device = n.get_device()
        if isinstance(ir_node, inductor_ir.DeviceCopy):
            if _device_copy_touches_cpu(ir_node, device):
                cpu_targets.append(op_name)
            else:
                extern_targets.append(op_name)
        elif device is not None and device.type == "cpu":
            cpu_targets.append(op_name)
        else:
            extern_targets.append(op_name)
    return node_fallbacks, cpu_targets, extern_targets


def classify_extern_nodes(nodes: list[Any]) -> tuple[list[str], list[str]]:
    """Classify non-CubeCL, non-node-fallback scheduler nodes into ``(cpu_targets, inductor_extern_targets)``."""
    _node_fbs, cpu_targets, extern_targets = classify_scheduler_nodes(nodes)
    return cpu_targets, extern_targets
