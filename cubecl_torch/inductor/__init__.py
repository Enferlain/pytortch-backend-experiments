"""torch.compile backend: Inductor scheduling and codegen through the descriptor compiler.

Call ``install()`` before anything imports ``torch._inductor`` (it copies and
edits Inductor into the cache root, pinned to one PyTorch wheel), then pass
``compile_backend`` (or ``configure_backend(...)``) to ``torch.compile``.
Importing this package imports neither Inductor nor the overlay.
"""

import sys

from cubecl_torch.compiler.errors import UnsupportedCubeCL, UnsupportedPolicyContract

POLICIES = (
    "first_use",
    "baseline",
    "combined_diagnostic",
    "compensated_diagnostic",
    "load_batch_diagnostic",
    "adjacent_merge_diagnostic",
    "reference512_diagnostic",
)
FALLBACK_POLICIES = ("strict", "graceful")
CPU_POLICIES = ("strict", "auto", "aten", "cpp")
MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")

__all__ = [
    "CPU_POLICIES",
    "FALLBACK_POLICIES",
    "MODES",
    "POLICIES",
    "ConfiguredBackend",
    "UnsupportedCubeCL",
    "UnsupportedPolicyContract",
    "compile_backend",
    "configure_backend",
    "install",
    "reset_cudagraphs",
]


def install(*, precision_casts=True):
    """Install the pinned Inductor overlay; idempotent."""
    from cubecl_torch.inductor import overlay

    overlay.install(precision_casts=precision_casts)


def reset_cudagraphs():
    """Reset Inductor CUDA graph trees if loaded, without importing Inductor eagerly."""
    mod = sys.modules.get("torch._inductor.cudagraph_trees")
    if mod is not None:
        mod.reset_cudagraph_trees()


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
    """``torch.compile`` backend.

    ``tuning`` is one of ``POLICIES``. ``first_use`` times the legal candidate
    plans on first launch per shape bucket and caches the choice; effectful
    kernels and kernels with one legal plan use the baseline plan.
    ``baseline`` always uses the baseline plan, without timing. The
    ``*_diagnostic`` policies force one alternative plan on reductions longer
    than ``legality.LONG_REDUCTION_THRESHOLD`` (an error where it is not legal)
    and the baseline plan elsewhere. ``split_policy="guarded"``
    (``choices.CubeCLChoices``) records shape guards on Inductor's
    split/no-split reduction regime and plans the split from a representative
    size per regime; ``"inherited"`` takes Inductor's decision unguarded.

    ``rejections="all"`` (inventory runs) scans past the first unsupported
    feature and rejects once; the ``UnsupportedCubeCL`` carries ``reasons``,
    every distinct reason with its count (see ``inductor.rejections``).

    ``fallback`` selects ``"strict"`` (default, fail-fast) or ``"graceful"``
    (layered GIL-free fallback with structured provenance). ``cpu_policy``
    controls CPU/mixed-device dispatch independently (``"strict"``, ``"auto"``,
    ``"aten"``, or ``"cpp"``; defaults to ``"strict"`` under strict fallback
    and ``"auto"`` under graceful fallback).

    ``mode`` (``None``, ``"default"``, ``"reduce-overhead"``) and ``options``
    (supported CUDA-graph Inductor options such as ``{"triton.cudagraphs": True}``)
    are forwarded by ``torch.compile``.
    """
    install()
    from cubecl_torch.inductor.backend import compile_backend as compile_cubecl

    return compile_cubecl(
        gm,
        inputs,
        tuning=tuning,
        rng_policy=rng_policy,
        split_policy=split_policy,
        rejections=rejections,
        fallback=fallback,
        cpu_policy=cpu_policy,
        provenance=provenance,
        region_index=region_index,
        mode=mode,
        options=options,
    )


compile_backend.reset = reset_cudagraphs


_CONFIGURABLE_KEYS = frozenset(
    {
        "tuning",
        "rng_policy",
        "split_policy",
        "rejections",
        "fallback",
        "cpu_policy",
        "provenance",
        "region_index",
        "mode",
        "options",
    }
)


class ConfiguredBackend:
    """Configured ``torch.compile`` backend callable preserving ``.reset()``
    and value equality for ``torch._dynamo`` / ``_TorchCompileWrapper``."""

    __name__ = "cubecl_configured_backend"

    def __init__(self, **kwargs):
        unknown = set(kwargs) - _CONFIGURABLE_KEYS
        if unknown:
            raise TypeError(
                f"unexpected configure_backend argument(s): {', '.join(sorted(unknown))}"
            )
        if kwargs.get("mode") is not None and kwargs.get("options") is not None:
            raise ValueError(
                "Either mode or options can be specified, but both cannot be specified at the same time."
            )
        if kwargs.get("options") is not None:
            if not isinstance(kwargs["options"], dict):
                raise TypeError("options must be a dict")
            kwargs["options"] = dict(kwargs["options"])
        self._kwargs = dict(kwargs)

    def __call__(self, gm, inputs, *, mode=None, options=None):
        call_kwargs = dict(self._kwargs)
        if mode is not None:
            if (
                call_kwargs.get("mode") is not None
                or call_kwargs.get("options") is not None
            ):
                raise ValueError(
                    "mode/options cannot be specified both in configure_backend and torch.compile"
                )
            call_kwargs["mode"] = mode
        if options is not None:
            if (
                call_kwargs.get("mode") is not None
                or call_kwargs.get("options") is not None
            ):
                raise ValueError(
                    "mode/options cannot be specified both in configure_backend and torch.compile"
                )
            call_kwargs["options"] = options
        return compile_backend(gm, inputs, **call_kwargs)

    def reset(self):
        reset_cudagraphs()

    def __eq__(self, other):
        return isinstance(other, ConfiguredBackend) and self._kwargs == other._kwargs

    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in sorted(self._kwargs.items()))
        return f"ConfiguredBackend({args})"


def configure_backend(**kwargs):
    """Return a configured ``compile_backend`` callable that preserves ``.reset()``
    for ``torch._dynamo.reset()`` (unlike bare ``functools.partial``)."""
    return ConfiguredBackend(**kwargs)
