"""Lightweight stdlib per-test hard timeout plugin for pytest + xdist.

Uses ``faulthandler.dump_traceback_later(timeout, exit=True)`` so even tests
blocked inside C/CUDA driver calls (where Python ``SIGALRM`` handlers cannot
run) dump all thread tracebacks and terminate the isolated xdist worker,
allowing xdist to report the exact hanging test nodeid and continue.
"""

from __future__ import annotations

import faulthandler
import os
import sys

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--per-test-timeout",
        action="store",
        type=float,
        default=float(os.environ.get("PYTEST_PER_TEST_TIMEOUT", "0")),
        help="Hard per-test timeout in seconds (0 disables).",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    timeout = float(item.config.getoption("--per-test-timeout") or 0.0)
    if timeout > 0.0:
        sys.stderr.write(
            f"[per-test-timeout] START {item.nodeid} (limit={timeout:.0f}s)\n"
        )
        sys.stderr.flush()
        faulthandler.dump_traceback_later(timeout, repeat=False, exit=True)
    try:
        yield
    finally:
        if timeout > 0.0:
            faulthandler.cancel_dump_traceback_later()
