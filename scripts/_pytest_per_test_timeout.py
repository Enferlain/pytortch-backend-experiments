"""Lightweight stdlib per-test hard timeout plugin for pytest + xdist.

Uses ``faulthandler.dump_traceback_later(timeout, exit=True)`` so even tests
blocked inside C/CUDA driver calls (where Python ``SIGALRM`` handlers cannot
run) dump all thread tracebacks and terminate the isolated xdist worker,
allowing xdist to report the exact hanging test nodeid and continue.
"""

from __future__ import annotations

import contextlib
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
    if timeout <= 0.0:
        yield
        return

    sys.stderr.write(f"[per-test-timeout] START {item.nodeid} (limit={timeout:.0f}s)\n")
    sys.stderr.flush()
    log_dir = os.environ.get("PYTEST_TIMEOUT_LOG_DIR", "").strip()
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        dump_path = os.path.join(log_dir, f"pytest-timeout-pid{os.getpid()}.log")
        with open(dump_path, "w", encoding="utf-8") as dump_file:
            dump_file.write(f"TEST: {item.nodeid}\nLIMIT_S: {timeout:.1f}\n")
            dump_file.flush()
            faulthandler.dump_traceback_later(
                timeout, repeat=False, file=dump_file, exit=True
            )
            try:
                yield
            finally:
                faulthandler.cancel_dump_traceback_later()
        with contextlib.suppress(OSError):
            os.remove(dump_path)
    else:
        faulthandler.dump_traceback_later(timeout, repeat=False, exit=True)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()
