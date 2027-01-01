"""Opt-in, bounded evidence recording; never changes compilation or launches.

Off by default. ``CUBECL_TORCH_TRACE=1`` enables it process-wide; ``scoped()``
enables it for the current context only (ContextVar, so independent
free-threaded callers keep separate preferences). Events go to a bounded deque.
"""

import os
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar

from cubecl_torch.runtime import fast_dispatch

LIMIT = 10000
EVENTS = deque(maxlen=LIMIT)
_DEFAULT_ENABLED = os.environ.get("CUBECL_TORCH_TRACE") == "1"
_ENABLED = ContextVar("cubecl_torch_trace", default=_DEFAULT_ENABLED)

if _DEFAULT_ENABLED:
    fast_dispatch.tracing_enter()


def enabled():
    return _ENABLED.get()


def record(event):
    if _ENABLED.get():
        EVENTS.append(event)


@contextmanager
def scoped(on=True):
    flag = bool(on)
    if flag:
        fast_dispatch.tracing_enter()
    token = _ENABLED.set(flag)
    try:
        yield
    finally:
        _ENABLED.reset(token)
        if flag:
            fast_dispatch.tracing_exit()
