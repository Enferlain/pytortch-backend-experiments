"""``compile_backend``: register the CubeCL scheduling for CUDA and run Inductor."""

import contextlib
import contextvars
import threading
from functools import partial

import torch
from torch._inductor import config
from torch._inductor.codegen.common import device_codegens, register_backend_for_device
from torch._inductor.virtualized import V

from cubecl_torch.compiler.errors import UnsupportedCubeCL, UnsupportedPolicyContract
from cubecl_torch.inductor import (
    POLICIES,
    admission,
    configure_backend,
    diagnostics,
    reset_cudagraphs,
)
from cubecl_torch.inductor import fallback as _fallback
from cubecl_torch.inductor import node_fallback as _node_fallback
from cubecl_torch.inductor import rejections as _rejections
from cubecl_torch.inductor.codegen import CubeCLScheduling
from cubecl_torch.runtime.launch import _capturing

_SUPPORTED_CUDAGRAPH_BOOL_OPTIONS = frozenset(
    {
        "triton.cudagraphs",
        "triton.cudagraph_trees",
        "triton.cudagraph_skip_dynamic_graphs",
        "triton.skip_cudagraph_warmup",
        "triton.cudagraph_or_error",
    }
)
_SUPPORTED_AUTOTUNE_BOOL_OPTIONS = frozenset(
    {
        "max_autotune",
        "max_autotune_gemm",
    }
)
_SUPPORTED_CUDAGRAPH_OPTIONS = (
    _SUPPORTED_CUDAGRAPH_BOOL_OPTIONS
    | _SUPPORTED_AUTOTUNE_BOOL_OPTIONS
    | frozenset(
        {
            "triton.cudagraph_dynamic_shape_warn_limit",
            "triton.cudagraph_capture_sizes",
        }
    )
)


def _any_cuda_stream_capturing(inputs):
    """True if the active CUDA device or any CUDA device referenced by ``inputs``
    is currently capturing a CUDA graph."""
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return False
    if torch._C._cuda_isCurrentStreamCapturing():
        return True
    checked = {torch._C._cuda_getDevice()}
    for item in inputs:
        if isinstance(item, torch.Tensor) and item.device.type == "cuda":
            idx = item.device.index
            if idx is not None and idx not in checked:
                checked.add(idx)
                if _capturing(idx):
                    return True
    return False


def _validate_cudagraph_option_value(key, attr_name, val):
    if (
        attr_name in _SUPPORTED_CUDAGRAPH_BOOL_OPTIONS
        or attr_name in _SUPPORTED_AUTOTUNE_BOOL_OPTIONS
    ):
        if not isinstance(val, bool):
            raise ValueError(f"option {key!r} expects bool, got {type(val).__name__}")
        return
    if attr_name == "triton.cudagraph_dynamic_shape_warn_limit":
        if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
            raise ValueError(
                f"option {key!r} expects int or None, got {type(val).__name__}"
            )
        return
    if attr_name == "triton.cudagraph_capture_sizes":
        if val is None:
            return
        if not isinstance(val, tuple) or not all(
            (not isinstance(item, bool) and isinstance(item, int))
            or (
                isinstance(item, tuple)
                and bool(item)
                and all(not isinstance(x, bool) and isinstance(x, int) for x in item)
            )
            for item in val
        ):
            raise ValueError(
                f"option {key!r} expects tuple[int | tuple[int, ...], ...] or None, "
                f"got {type(val).__name__}"
            )


def _resolve_mode_options(mode, options):
    """Validate ``mode`` and ``options`` forwarded from ``torch.compile`` and
    return the corresponding Inductor config patches."""
    if mode is not None and options is not None:
        raise ValueError(
            "Either mode or options can be specified, but both cannot be specified at the same time."
        )
    if mode is not None:
        if mode == "default":
            return {}
        if mode == "reduce-overhead":
            return {"triton.cudagraphs": True}
        if mode == "max-autotune":
            return {"max_autotune": True, "triton.cudagraphs": True}
        if mode == "max-autotune-no-cudagraphs":
            return {"max_autotune": True}
        raise UnsupportedPolicyContract(
            f"unsupported torch.compile mode {mode!r}; CubeCL supports "
            "'default', 'reduce-overhead', 'max-autotune', and 'max-autotune-no-cudagraphs'"
        )
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise TypeError("options must be a dict")
    current_config = config.get_config_copy()
    patches = {}
    for key, val in options.items():
        if not isinstance(key, str):
            raise TypeError(f"option keys must be str, got {type(key).__name__}")
        attr_name = key.replace("-", "_")
        if attr_name not in current_config:
            raise ValueError(f"unexpected optimization option {key!r}")
        if attr_name not in _SUPPORTED_CUDAGRAPH_OPTIONS:
            raise UnsupportedPolicyContract(
                f"unsupported CubeCL backend option {key!r}"
            )
        _validate_cudagraph_option_value(key, attr_name, val)
        patches[attr_name] = val
    return patches


TRACE = admission.TRACE
_registered = False
_register_lock = threading.Lock()
# Serializes Inductor compilation (including lazy AOT backward lowering) across
# threads so shared compiler/registration/hook state (device_codegens, lowering
# patches, _schedulers, _registered, synchronous_box) never races, while warm
# kernel execution stays completely lock-free.
_COMPILE_LOCK = threading.RLock()
# Inductor's cuda_backend name -> scheduling factory, one per tuning policy.
_schedulers = {}
# Set while Inductor's two-step variance rule runs (_install_two_step_variance).
_two_step_rule = contextvars.ContextVar("cubecl_two_step_rule", default=False)
# Set while Inductor's reduce_max / reduce_min lowering runs (_install_arg_with_value).
_arg_reduce_rule = contextvars.ContextVar("cubecl_arg_reduce_rule", default=False)
# Staged per-attempt extern/CPU node lists for an active inner_compile call.
_staged_nodes: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "cubecl_staged_extern_nodes", default=None
)


def compile_backend(
    gm,
    inputs,
    *,
    tuning="first_use",
    rng_policy="generated",
    split_policy="guarded",
    rejections="first",
    fallback="strict",
    cpu_policy=None,
    provenance=None,
    region_index=None,
    mode=None,
    options=None,
):
    """Compile ``gm``; ``rejections="all"`` rejects once with every reason found."""
    if tuning not in POLICIES:
        raise ValueError(
            f"unsupported tuning policy {tuning!r}; expected one of {', '.join(POLICIES)}"
        )
    if split_policy not in ("guarded", "inherited"):
        raise ValueError(
            f"unsupported split policy {split_policy!r}; expected guarded or inherited"
        )
    mode_patches = _resolve_mode_options(mode, options)
    fallback, resolved_cpu_policy = _fallback.resolve_policies(
        fallback=fallback, cpu_policy=cpu_policy, rejections=rejections
    )
    if _any_cuda_stream_capturing(inputs):
        raise RuntimeError(
            "cannot compile a new graph inside an active CUDA graph capture; "
            "compile or warm up before capture"
        )
    compile_opts = {
        "tuning": tuning,
        "rng_policy": rng_policy,
        "split_policy": split_policy,
        "fallback": fallback,
        "cpu_policy": resolved_cpu_policy,
        "provenance": provenance,
        "region_index": region_index,
        "mode_patches": mode_patches,
    }
    if rejections == "first":
        return _compile_with_policy(gm, inputs, **compile_opts)
    compiled = None
    # Stop: a boundary the scan cannot pass; ``reasons`` say why.
    with _rejections.collecting() as reasons, contextlib.suppress(_rejections.Stop):
        compiled = _compile(gm, inputs, **compile_opts)
    if reasons:
        raise _rejections.rejected(reasons)
    return compiled


def compiler_lock() -> threading.RLock:
    """Return the re-entrant lock serializing Inductor compilation."""
    return _COMPILE_LOCK


compile_backend.reset = reset_cudagraphs
__all__ = ["compile_backend", "compiler_lock", "configure_backend", "reset_cudagraphs"]


def _compile_with_policy(gm, inputs, **options):
    if options["fallback"] == "strict":
        return _compile(gm, inputs, **options)
    recorder = options["provenance"]
    region_index = options["region_index"]
    # compile_fx takes ownership of gm and may mutate it in place (pre-grad
    # passes). Snapshot only the FX graph while keeping exact live parameter,
    # buffer, and stateful module identities.
    gm_orig = _fallback.snapshot_graph_module(gm)
    escalation_box: list = [None]
    region_staged = (
        _fallback.FallbackRecorder(nvtx=recorder.nvtx) if recorder is not None else None
    )

    def _finish_region_fallback(orig_exc, reason):
        ok, _ = _fallback.verify_eager_replacement(gm_orig, example_inputs=inputs)
        if not ok:
            if recorder is not None and region_staged is not None:
                recorder.abandon_staged(
                    region_staged,
                    reason=f"region_fallback_ineligible:{reason}",
                    outcome="abandoned_before_commit",
                )
            raise orig_exc from None
        if recorder is not None:
            if region_staged is not None:
                recorder.abandon_staged(region_staged, reason=reason)
            recorder.record_accepted(
                "region_fallback",
                phase="region",
                reason=reason,
                target="gm.forward",
                count=1,
                region_index=region_index,
            )
        return _fallback.RegionEagerWrapper(
            gm_orig, reason=reason, recorder=recorder, region_index=region_index
        )

    try:
        compiled = _compile(
            gm,
            inputs,
            escalation_box=escalation_box,
            staged_recorder=region_staged,
            **options,
        )
    except _fallback._EscalateToRegionFallback as esc:
        return _finish_region_fallback(esc.original, esc.reason)
    except Exception as exc:
        classified = _fallback.classify_recoverable_exception(exc)
        if classified is None:
            if recorder is not None and region_staged is not None:
                recorder.abandon_staged(
                    region_staged,
                    reason=f"unrecoverable:{type(exc).__name__}",
                    outcome="abandoned_before_commit",
                )
            raise
        _, reason = classified
        return _finish_region_fallback(exc, reason)

    # PyTorch's aot_autograd catches and suppresses exceptions from eager
    # dynamic backward compilation when force_non_lazy_backward_lowering=False.
    # Check escalation_box so Gate B escalations are never silently swallowed.
    if escalation_box[0] is not None:
        orig_exc, reason = escalation_box[0]
        return _finish_region_fallback(orig_exc, reason)
    if recorder is not None and region_staged is not None:
        recorder.commit_staged(region_staged)
    return compiled


def _record_graph(inner):
    """Record mode: a rejected graph yields a stub, so later graphs are scanned too."""
    from torch._inductor.output_code import OutputCode

    class Unlowered(OutputCode):
        def __call__(self, inputs):
            raise RuntimeError("record mode: this graph was rejected, not compiled")

        def post_compile(self, example_inputs, constants, graph_kwargs):
            pass

        def prepare_for_serialization(self):
            pass

        def set_triton_bundle(self, triton_bundle):
            pass

    def compile_graph(*args, **kwargs):
        try:
            return inner(*args, **kwargs)
        except Exception as e:
            cause = getattr(e, "inner_exception", e)
            if not isinstance(cause, UnsupportedCubeCL):
                raise
            if not isinstance(cause, _rejections.Stop):
                # Rejected during scheduling or code generation.
                _rejections.reject(str(cause))
            return Unlowered()

    return compile_graph


def _with_cpu_dispatch(inner, *, cpu_policy):
    """Ensure AOT-created CPU ops (including lazy backward) use the resolved CPU backend."""

    def compile_graph(gm, example_inputs, *args, **kwargs):
        if _fallback.graph_needs_cpu_dispatch(gm, example_inputs):
            cpu_backend = _fallback.resolve_cpu_backend(cpu_policy)
            with config.patch({"disable_cpp_codegen": cpu_backend == "aten"}):
                return inner(gm, example_inputs, *args, **kwargs)
        return inner(gm, example_inputs, *args, **kwargs)

    return compile_graph


def _graceful_graph(
    inner,
    *,
    recorder,
    staged_recorder,
    region_index,
    synchronous_box,
    escalation_box,
    cpu_policy="auto",
    rng_policy="generated",
):
    """Graceful inner_compile boundary: independent fwd/bwd/inference fallback."""

    def compile_graph(gm, example_inputs, *args, **kwargs):
        if kwargs.get("is_backward"):
            phase = "bwd"
        elif kwargs.get("is_inference"):
            phase = "inference"
        else:
            phase = "fwd"
        # Snapshot the pre-lowering graph before post_grad_passes can mutate gm
        # in place while preserving exact live buffer/parameter/module identities.
        sub_gm_orig = _fallback.snapshot_graph_module(gm)
        target_recorder = (
            staged_recorder
            if (synchronous_box[0] and staged_recorder is not None)
            else recorder
        )
        # Pass 1: compute targeted pre-lowering ATen FallbackKernel markers.
        forced = _node_fallback.compute_pass1_fallbacks(
            sub_gm_orig, example_inputs=example_inputs, rng_policy=rng_policy
        )
        shape_env = _node_fallback.find_shape_env(example_inputs)
        se_snapshot = _node_fallback.snapshot_shape_env(shape_env)

        last_exc: Exception | None = None
        last_reason: str | None = None
        for attempt in range(_node_fallback.MAX_NODE_FALLBACK_RETRIES + 1):
            attempt_gm = _fallback.snapshot_graph_module(sub_gm_orig)
            cpu_aten_only = bool(forced) and (
                cpu_policy != "strict"
                and _fallback.resolve_cpu_backend(cpu_policy) == "aten"
            )
            _node_fallback.apply_forced_fallbacks(
                attempt_gm,
                forced,
                cpu_aten_only=cpu_aten_only,
                example_inputs=example_inputs,
            )
            staged: list = []
            token = _staged_nodes.set(staged)
            try:
                with _node_fallback.node_fallback_scope(collect_pass2=True):
                    result = inner(attempt_gm, example_inputs, *args, **kwargs)
            except Exception as exc:
                _node_fallback.restore_shape_env(shape_env, se_snapshot)
                classified = _fallback.classify_recoverable_exception(exc)
                if classified is None:
                    raise
                _, reason = classified
                last_exc, last_reason = exc, reason
                cause = _fallback.unwrap_inductor_exception(exc)
                if (
                    isinstance(cause, _node_fallback.PreFusionRejected)
                    and attempt < _node_fallback.MAX_NODE_FALLBACK_RETRIES
                ):
                    new_forced, _unresolved = _node_fallback.select_pass2_origins(
                        sub_gm_orig,
                        cause.rejected_nodes,
                        already_forced=forced,
                        example_inputs=example_inputs,
                    )
                    if target_recorder is not None:
                        target_recorder.record_recovery_attempt(
                            phase=phase,
                            attempt=attempt + 1,
                            outcome=(
                                "retrying" if new_forced else "no_fallbackable_origin"
                            ),
                            reasons=[rs[0] for _, rs in cause.rejected_nodes if rs],
                            region_index=region_index,
                        )
                    if new_forced:
                        forced.update(new_forced)
                        continue
                elif target_recorder is not None and (
                    attempt > 0 or isinstance(cause, _node_fallback.PreFusionRejected)
                ):
                    target_recorder.record_recovery_attempt(
                        phase=phase,
                        attempt=attempt + 1,
                        outcome=(
                            "retry_cap_exhausted"
                            if attempt >= _node_fallback.MAX_NODE_FALLBACK_RETRIES
                            else "non_prefusion_failure"
                        ),
                        reasons=[reason],
                        region_index=region_index,
                    )
                break
            finally:
                _staged_nodes.reset(token)

            # Commit node_fallback / cpu_execution / inductor_extern provenance
            # ONLY for final accepted compilations.
            if target_recorder is not None and staged:
                node_fbs, cpu_targets, extern_targets = (
                    _fallback.classify_scheduler_nodes(staged)
                )
                for target_name, fb_reason in node_fbs:
                    target_recorder.record_accepted(
                        "node_fallback",
                        phase=phase,
                        reason=fb_reason,
                        target=target_name,
                        count=1,
                        region_index=region_index,
                    )
                for target in cpu_targets:
                    target_recorder.record_accepted(
                        "cpu_execution",
                        phase=phase,
                        reason="cpu_device_dispatch",
                        target=target,
                        count=1,
                        region_index=region_index,
                    )
                for target in extern_targets:
                    target_recorder.record_accepted(
                        "inductor_extern",
                        phase=phase,
                        reason="inductor_extern",
                        target=target,
                        count=1,
                        region_index=region_index,
                    )
            return result

        # Node-level recovery exhausted or non-fallbackable: degrade to
        # inner_graph_fallback ONLY if Gate B approves sub_gm_orig.
        if last_exc is None or last_reason is None:
            raise RuntimeError("node-level recovery exited without an exception")
        ok, _ = _fallback.verify_eager_replacement(
            sub_gm_orig, example_inputs=example_inputs
        )
        if not ok:
            if synchronous_box[0]:
                if escalation_box is not None and escalation_box[0] is None:
                    escalation_box[0] = (last_exc, last_reason)
                raise _fallback._EscalateToRegionFallback(
                    last_exc, last_reason
                ) from None
            raise last_exc
        fallback_code = _fallback.make_eager_fallback_output_code(
            sub_gm_orig,
            phase=phase,
            reason=last_reason,
            recorder=recorder,
            region_index=region_index,
        )
        fallback_code.post_compile(example_inputs, None, kwargs)
        if target_recorder is not None:
            target_recorder.record_accepted(
                "inner_graph_fallback",
                phase=phase,
                reason=last_reason,
                target=f"{phase}_gm.forward",
                count=1,
                region_index=region_index,
            )
        return fallback_code

    return compile_graph


def _install_two_step_variance():
    """Lower variances as Inductor does for Triton (wide-reduction-workgroups 8).

    ``lowering.use_two_step_variance`` turns an unsplit 16-bit variance of
    1024 to 32768 elements into two sums only under ``is_triton()``, which our
    ``cuda_backend`` name makes False. While the rule runs, ``is_triton``
    answers True for CUDA nodes under a CubeCL backend; every other caller and
    the global config are unchanged, and the rule's split check runs under the
    real configuration that later splits (or not) the two sums. A call nested
    in the rule sees True too: today only ``_make_reduction_inner``'s argreduce
    check, whose answer the rule does not use.
    """
    from torch._inductor import lowering
    from torch._inductor.ir import get_device_type

    rule, is_triton = lowering.use_two_step_variance, lowering.is_triton

    def use_two_step_variance(*args, **kwargs):
        token = _two_step_rule.set(True)
        try:
            return rule(*args, **kwargs)
        finally:
            _two_step_rule.reset(token)

    def is_triton_or_cubecl(x):
        if (
            (_two_step_rule.get() or _arg_reduce_rule.get())
            and config.cuda_backend in _schedulers
            and get_device_type(x) == "cuda"
        ):
            return True
        return is_triton(x)

    lowering.use_two_step_variance = use_two_step_variance
    lowering.is_triton = is_triton_or_cubecl


def _install_arg_with_value():
    """Lower non-bool ``max(dim)``/``min(dim)`` as Inductor does for Triton.

    ``lowering.reduce_max`` and ``lowering.reduce_min`` emit single-pass
    ``argmax_with_value`` / ``argmin_with_value`` (or ``argmax_value`` /
    ``argmin_value``) only under ``is_triton(x) and x.get_dtype() != torch.bool``.
    Wrapping those registered lowering functions with ``_arg_reduce_rule``
    enables the same single-pass lowering for CUDA nodes under a CubeCL backend
    while keeping ``bool`` on ``(amax/amin, argmax/argmin)`` and leaving all
    other backends and callers unchanged.
    """
    from torch._inductor import lowering

    orig_max = lowering.reduce_max
    orig_min = lowering.reduce_min

    def _wrap(fn):
        def wrapped(*args, **kwargs):
            token = _arg_reduce_rule.set(True)
            try:
                return fn(*args, **kwargs)
            finally:
                _arg_reduce_rule.reset(token)

        return wrapped

    wrapped_max = _wrap(orig_max)
    wrapped_min = _wrap(orig_min)
    lowering.reduce_max = wrapped_max
    lowering.reduce_min = wrapped_min
    for key, handler in list(lowering.lowerings.items()):
        if handler is orig_max:
            lowering.lowerings[key] = wrapped_max
        elif handler is orig_min:
            lowering.lowerings[key] = wrapped_min


def _compile(
    gm,
    inputs,
    *,
    tuning,
    rng_policy,
    split_policy,
    fallback="strict",
    cpu_policy="strict",
    provenance=None,
    region_index=None,
    escalation_box=None,
    staged_recorder=None,
    mode_patches=None,
):
    if rng_policy not in ("generated", "aten_extern"):
        raise UnsupportedPolicyContract("unsupported explicit RNG execution policy")
    if _any_cuda_stream_capturing(inputs):
        raise RuntimeError(
            "cannot compile a new graph inside an active CUDA graph capture; "
            "compile or warm up before capture"
        )
    from cubecl_torch.inductor.choices import CubeCLChoices
    from cubecl_torch.inductor.index_masks import widen_mask_indices

    global _registered
    backend_name = "cubecl_torch_" + tuning
    guarded_splits = split_policy == "guarded"
    choices_factory = partial(CubeCLChoices, guarded_splits=guarded_splits)
    allow_cpu = cpu_policy != "strict"
    admission.check_graph(gm, inputs, allow_cpu=allow_cpu)
    from torch._inductor.codegen.common import init_backend_registration
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner

    with _COMPILE_LOCK:
        init_backend_registration()
        with _register_lock:
            _schedulers[backend_name] = partial(CubeCLScheduling, tuning=tuning)
            if not _registered:
                previous = device_codegens["cuda"]
                register_backend_for_device(
                    "cuda",
                    lambda scheduler: (
                        _schedulers[config.cuda_backend](scheduler)
                        if config.cuda_backend in _schedulers
                        else previous.scheduling(scheduler)
                    ),
                    previous.wrapper_codegen,
                    previous.cpp_wrapper_codegen,
                    previous.fx_wrapper_codegen,
                )
                _install_two_step_variance()
                _install_arg_with_value()
                _registered = True
        if diagnostics.tracing():
            TRACE.append({"event": "graph", "graph": str(gm.graph)})
        previous_pass = config._pre_fusion_custom_pass

        def pre_fusion(nodes):
            nodes = previous_pass(nodes) if previous_pass else nodes
            staged = _staged_nodes.get()
            if staged is not None:
                staged.extend(nodes)
            widened = widen_mask_indices(nodes)
            if _node_fallback.is_pass2_collecting():
                rejected = _node_fallback.scan_prefusion_rejections(widened)
                if rejected:
                    raise _node_fallback.PreFusionRejected(rejected)
                return widened
            return admission.pre_fusion(widened)

        extra_patches = {"inductor_choices_class": choices_factory}
        if allow_cpu and _fallback.graph_needs_cpu_dispatch(gm, inputs):
            cpu_backend = _fallback.resolve_cpu_backend(cpu_policy)
            extra_patches["disable_cpp_codegen"] = cpu_backend == "aten"
        if fallback == "graceful":
            extra_patches.update(_fallback.GRACEFUL_LAYOUT_PATCHES)

        patches = {
            **extra_patches,
            **(mode_patches or {}),
            "cuda_backend": backend_name,
            "compile_threads": 1,
            "fx_graph_cache": False,
            "fallback_random": rng_policy == "aten_extern",
            "_pre_fusion_custom_pass": pre_fusion,
            "inplace_buffers": True,
            "benchmark_kernel": False,
            "combo_kernels": False,
            "triton.coalesce_tiling_analysis": False,
            "joint_graph_constant_folding": False,
        }

        compile_options = {}
        # Initialize the caller's lazy handler before compile_fx patches the
        # factory; a scoped bind must not leave that temporary factory cached.
        _ = V.choices

        def inner_with_choices(*args, **kwargs):
            with V.set_choices_handler(choices_factory()):
                return compile_fx_inner(*args, **kwargs)

        compile_options["inner_compile"] = inner_with_choices
        if allow_cpu:
            compile_options["inner_compile"] = _with_cpu_dispatch(
                compile_options.get("inner_compile", compile_fx_inner),
                cpu_policy=cpu_policy,
            )
        if _rejections.recording():
            compile_options["inner_compile"] = _record_graph(
                compile_options.get("inner_compile", compile_fx_inner)
            )
        synchronous_box = [True]
        if fallback == "graceful":
            compile_options["decompositions"] = _node_fallback.graceful_decompositions(
                rng_policy
            )
            compile_options["inner_compile"] = _graceful_graph(
                compile_options.get("inner_compile", compile_fx_inner),
                recorder=provenance,
                staged_recorder=staged_recorder,
                region_index=region_index,
                synchronous_box=synchronous_box,
                escalation_box=escalation_box,
                cpu_policy=cpu_policy,
                rng_policy=rng_policy,
            )
        base_inner = compile_options.get("inner_compile", compile_fx_inner)

        # Apply patches inside _COMPILE_LOCK (instead of via compile_fx's
        # config_patches argument) so lazy AOT backward lowering acquires
        # _COMPILE_LOCK before entering Inductor compilation and patching config.
        def _capture_guarded_inner(sub_gm, example_inputs, *args, **kwargs):
            with _COMPILE_LOCK:
                if _any_cuda_stream_capturing(example_inputs):
                    raise RuntimeError(
                        "cannot compile a graph (including lazy AOT backward) inside an "
                        "active CUDA graph capture; compile or warm up forward and "
                        "backward before capture"
                    )
                with config.patch(patches):
                    return base_inner(sub_gm, example_inputs, *args, **kwargs)

        compile_options["inner_compile"] = _capture_guarded_inner
        try:
            with config.patch(patches):
                return compile_fx(
                    gm,
                    inputs,
                    **compile_options,
                )
        finally:
            synchronous_box[0] = False
