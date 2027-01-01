"""Optional PEP 590 vectorcall native fast-dispatch loader and helpers.

Imports only standard library modules and ``torch`` (never Inductor, Dynamo, or
the descriptor compiler), preserving ``kernel-runtime`` layer independence.
Set ``CUBECL_TORCH_FAST_DISPATCH=0`` before import to disable the native fast
path and run pure-Python launch dispatch for A/B diagnostics or rollback
(note: this restores the Python launch execution path only; it does not revert
the conservative post-``44m`` default matmul template selection policy).
"""

import os

import torch

_ENV_ENABLED = os.environ.get("CUBECL_TORCH_FAST_DISPATCH", "1") != "0"

_EXT = None
if _ENV_ENABLED:
    try:
        from cubecl_torch.runtime import _fast_dispatch as _EXT
    except ImportError:
        _EXT = None

AVAILABLE = _EXT is not None


class _FallbackDispatchBase:
    """Pure-Python base matching FastDispatcher's helper surface when disabled."""

    def __call__(self, *args, **kwargs):
        return self._call_slow(*args, **kwargs)

    def _fast_init(self, *args):
        return False

    def _fast_register_native(self, *args):
        return False

    def _fast_register_bridged(self, *args):
        return False

    def _fast_register_scan(self, *args):
        return False

    def _fast_register_sort(self, *args):
        return False

    def _fast_invalidate(self, _version):
        return None

    def _fast_bypass_enter(self):
        return None

    def _fast_bypass_exit(self):
        return None

    def _fast_set_last_winner(self, _wid):
        return None

    def _fast_last_winner_id(self):
        return 0

    def _fast_stats(self):
        return (0, 0, 0, 0)

    def _fast_reset_selection_hits(self):
        return None

    def _fast_selection_hits(self):
        return 0

    def _fast_launch_count(self):
        return 0


class _FallbackTemplateDispatchBase:
    """Pure-Python base matching TemplateDispatcher's helper surface when disabled."""

    def __call__(self, *args, **kwargs):
        return self._call_slow(*args, **kwargs)

    def _template_init(self, *args):
        return False

    def _template_register(self, *args):
        return False

    def _fast_stats(self):
        return (0, 0, 0)


FastDispatchBase = _EXT.FastDispatcher if AVAILABLE else _FallbackDispatchBase
TemplateDispatchBase = (
    _EXT.TemplateDispatcher if AVAILABLE else _FallbackTemplateDispatchBase
)

TEMPLATE_MATMUL_STANDALONE = 0
TEMPLATE_MATMUL_FUSED = 1
TEMPLATE_CONV_STANDALONE = 2
TEMPLATE_CONV_FUSED = 3


def tracing_enter():
    if _EXT is not None:
        _EXT.tracing_enter()


def tracing_exit():
    if _EXT is not None:
        _EXT.tracing_exit()


def tracing_active():
    return int(_EXT.tracing_active()) if _EXT is not None else 0


def bridge_launch_count():
    return int(_EXT.bridge_launch_count()) if _EXT is not None else 0


def invalidate_matmul_caches():
    return int(_EXT.invalidate_matmul_caches()) if _EXT is not None else 0


def invalidate_conv_caches():
    return int(_EXT.invalidate_conv_caches()) if _EXT is not None else 0


def matmul_cache_epoch():
    return int(_EXT.matmul_cache_epoch()) if _EXT is not None else 0


def conv_cache_epoch():
    return int(_EXT.conv_cache_epoch()) if _EXT is not None else 0


_SCALAR_TYPE_CODES = None


def scalar_type_code(dtype):
    """Map a ``torch.dtype`` to its ``c10::ScalarType`` integer code."""
    global _SCALAR_TYPE_CODES
    if _EXT is None:
        return None
    if _SCALAR_TYPE_CODES is None:
        table = {}
        for dt in (
            torch.bool,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ):
            table[dt] = int(_EXT.scalar_type_code(torch.empty(0, dtype=dt)))
        _SCALAR_TYPE_CODES = table
    code = _SCALAR_TYPE_CODES.get(dtype)
    if code is None:
        code = int(_EXT.scalar_type_code(torch.empty(0, dtype=dtype)))
        _SCALAR_TYPE_CODES[dtype] = code
    return code
