"""Concurrency regressions for compilation during live execution (bead 9zp).

Verifies that mid-run compilation (new shapes, new regions, lazy AOT backward,
cold first-use CUPTI selection, and max-autotune template benchmarking) runs
safely alongside live GIL-free kernel execution on the same GPU:

1. No 3-way CPython 3.14t Stop-The-World deadlock between native fast dispatch,
   CubeCL bridge preparation callbacks, and GC/type-mutation STW pauses.
2. Serialized Inductor compiler service (``_COMPILE_LOCK``) prevents
   process-global ``torch._inductor.config`` races across concurrent forward
   and lazy AOT backward compilations while warm execution remains lock-free.
3. Cold ``AutotunedKernel.select()`` (CUPTI ``KernelBenchmarker`` +
   ``BridgedKernel._entry``) runs safely alongside concurrent warm execution of
   the *same* kernel and concurrent CUDA RNG activity, publishing new entries
   without disturbing in-use warm state.
4. ``max-autotune-no-cudagraphs`` template benchmarking uses thread-local CUDA
   graph capture so unrelated execution threads on the same GPU are unaffected.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_TIMEOUT = int(os.environ.get("CUBECL_TORCH_SUBPROCESS_TIMEOUT", "180"))


def _run_isolated(
    code: str,
    tmp_path: Path,
    *,
    fresh_cache: bool = False,
    timeout: int = _DEFAULT_TIMEOUT,
) -> dict:
    """Run ``code`` in a fresh GIL-free subprocess with bounded process-group kill."""
    script = tmp_path / "driver.py"
    script.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    env.pop("PYTHON_GIL", None)
    env.setdefault("PYTHONPATH", str(_REPO_ROOT))
    if fresh_cache:
        env["CUBECL_TORCH_CACHE_DIR"] = str(tmp_path / "cache")
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(_REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        raise AssertionError(
            f"subprocess timed out after {timeout}s (possible deadlock)\n"
            f"stdout:\n{out}\nstderr:\n{err}"
        ) from None
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess exited with {proc.returncode}\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )
    lines = [line for line in stdout.splitlines() if line.strip()]
    assert lines, f"no JSON output from subprocess\nstderr:\n{stderr}"
    return json.loads(lines[-1])


def test_stw_deadlock_regression_compile_during_warm_execution(tmp_path):
    """Compiling new CubeCL/CubeK regions while warm fast-dispatch runners and
    STW triggers (gc.collect + dynamic type mutation) run concurrently must not
    deadlock, corrupt outputs, or re-enable the GIL."""
    code = r"""
import faulthandler
import gc
import json
import sys
import threading
import time
from functools import partial

faulthandler.dump_traceback_later(120, exit=True)

from cubecl_torch.runtime import bridge, fast_dispatch, guard
guard.install()

import cubecl_torch.inductor as ci
ci.install()
import torch
from cubecl_torch.inductor import compile_backend

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)

# Pre-warm three distinct fast-dispatch families:
# 1. Native PTX pointwise
# 2. Bridged composed reduction (RMSNorm)
# 3. Prepared matmul template
def warm_pw_fn(x):
    return torch.sin(x) * 1.25 + 0.5

def warm_rms_fn(x, w):
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * w

def warm_mm_fn(a, b):
    return a @ b

# NOTE: PyTorch 2.14.1's torch._C._dynamo.eval_frame.set_fullgraph_compiled_frame_count
# is process-global rather than thread-local, so concurrent threads invoking
# fullgraph=True wrappers race on that counter and spuriously raise "found no
# compiled frames". Use default fullgraph=False for multi-threaded compiled
# callables here (all functions below compile cleanly with zero graph breaks).
warm_pw = torch.compile(warm_pw_fn, backend=compile_backend)
warm_rms = torch.compile(warm_rms_fn, backend=compile_backend)
warm_mm = torch.compile(warm_mm_fn, backend=compile_backend)

x_pw = torch.randn(4096, device=dev, dtype=torch.float32)
x_rms = torch.randn(128, 2048, device=dev, dtype=torch.float32)
w_rms = torch.randn(2048, device=dev, dtype=torch.float32)
a_mm = torch.randn(256, 256, device=dev, dtype=torch.float16)
b_mm = torch.randn(256, 256, device=dev, dtype=torch.float16)

exp_pw = warm_pw_fn(x_pw)
exp_rms = warm_rms_fn(x_rms, w_rms)
exp_mm = warm_mm_fn(a_mm, b_mm)

for _ in range(3):
    assert torch.allclose(warm_pw(x_pw), exp_pw, atol=1e-5, rtol=1e-5)
    assert torch.allclose(warm_rms(x_rms, w_rms), exp_rms, atol=1e-4, rtol=1e-4)
    assert torch.allclose(warm_mm(a_mm, b_mm), exp_mm, atol=2e-2, rtol=2e-2)
torch.cuda.synchronize(dev)

stop = threading.Event()
compile_started = threading.Event()
errors = []
runner_iters = [0, 0]
stw_iters = [0]
compiled_ok = [0, 0]
during_compile_iters = [0, 0]

def runner_worker(idx):
    try:
        torch.cuda.set_device(dev)
        s = torch.cuda.Stream(device=dev)
        lx_pw = x_pw.clone()
        lx_rms = x_rms.clone()
        lw_rms = w_rms.clone()
        la_mm = a_mm.clone()
        lb_mm = b_mm.clone()
        with torch.cuda.stream(s):
            while not stop.is_set():
                y_pw = warm_pw(lx_pw)
                y_rms = warm_rms(lx_rms, lw_rms)
                y_mm = warm_mm(la_mm, lb_mm)
                if runner_iters[idx] % 16 == 0:
                    s.synchronize()
                    assert torch.allclose(y_pw, exp_pw, atol=1e-5, rtol=1e-5)
                    assert torch.allclose(y_rms, exp_rms, atol=1e-4, rtol=1e-4)
                    assert torch.allclose(y_mm, exp_mm, atol=2e-2, rtol=2e-2)
                runner_iters[idx] += 1
                if compile_started.is_set():
                    during_compile_iters[idx] += 1
            s.synchronize()
    except Exception as exc:
        errors.append(f"runner-{idx}: {type(exc).__name__}: {exc}")

def stw_worker():
    try:
        # Continuously trigger CPython 3.14t Stop-The-World pauses (matching
        # gc.collect() and torch/fx/graph_module.py type.__name__ mutations).
        class _Dummy:
            pass

        n = 0
        while not stop.is_set():
            _Dummy.__name__ = f"_Dummy_{n}"
            if n % 4 == 0:
                gc.collect()
            n += 1
            stw_iters[0] = n
            time.sleep(0.002)
    except Exception as exc:
        errors.append(f"stw: {type(exc).__name__}: {exc}")

def compiler_worker(idx):
    try:
        torch.cuda.set_device(dev)
        compile_started.set()
        # Compile multiple brand-new regions including composed reductions
        # (which call bridge_prepare_composed_reduce + Python callbacks) and
        # pointwise ops under distinct policies.
        steps = 1 if idx == 0 else 2
        for step in range(steps):
            scale = 1.0 + 0.125 * (idx * 3 + step + 1)
            cols = 1536 + (idx * 3 + step) * 128

            def new_rms(t, w, sc=scale):
                norm = t * torch.rsqrt((t * t).mean(dim=-1, keepdim=True) + 1e-5)
                return norm * w * sc

            def new_pw(t, sc=scale):
                return torch.cos(t) * sc + torch.tanh(t)

            be = (
                compile_backend
                if idx == 0
                else partial(compile_backend, tuning="baseline", fallback="graceful")
            )
            c_rms = torch.compile(new_rms, backend=be)
            c_pw = torch.compile(new_pw, backend=be)

            tx = torch.randn(64, cols, device=dev, dtype=torch.float32)
            tw = torch.randn(cols, device=dev, dtype=torch.float32)
            out_rms = c_rms(tx, tw)
            ref_rms = new_rms(tx, tw)
            assert torch.allclose(out_rms, ref_rms, atol=1e-4, rtol=1e-4)

            tp = torch.randn(2048 + step * 256, device=dev, dtype=torch.float32)
            out_pw = c_pw(tp)
            ref_pw = new_pw(tp)
            assert torch.allclose(out_pw, ref_pw, atol=1e-5, rtol=1e-5)
            compiled_ok[idx] += 1
        torch.cuda.synchronize(dev)
    except Exception as exc:
        errors.append(f"compiler-{idx}: {type(exc).__name__}: {exc}")

runners = [threading.Thread(target=runner_worker, args=(i,)) for i in range(2)]
stw = threading.Thread(target=stw_worker)
compilers = [threading.Thread(target=compiler_worker, args=(i,)) for i in range(2)]

for t in runners + [stw]:
    t.start()
time.sleep(0.05)
for t in compilers:
    t.start()

for t in compilers:
    t.join(timeout=95.0)
    if t.is_alive():
        errors.append("compiler thread did not finish within 95s")
stop.set()
for t in runners + [stw]:
    t.join(timeout=15.0)
    if t.is_alive():
        errors.append("runner/stw thread did not finish within 15s")

guard.state("after_stw_compile_during_execution")
print(json.dumps({
    "errors": errors,
    "runner_iters": runner_iters,
    "during_compile_iters": during_compile_iters,
    "stw_iters": stw_iters[0],
    "compiled_ok": compiled_ok,
    "bridge_launches": bridge.launch_count(),
    "fast_bridge_launches": fast_dispatch.bridge_launch_count(),
    "fast_dispatch_available": fast_dispatch.AVAILABLE,
    "gil_enabled": sys._is_gil_enabled(),
    "triton_imported": "triton" in sys.modules,
}))
"""
    res = _run_isolated(code, tmp_path, fresh_cache=True)
    assert res["errors"] == [], res["errors"]
    assert res["compiled_ok"] == [1, 2], res
    assert all(n > 0 for n in res["during_compile_iters"]), res
    assert res["stw_iters"] > 0, res
    assert res["bridge_launches"] > 0, res
    assert res["fast_bridge_launches"] > 0, res
    assert res["fast_dispatch_available"] is True, res
    assert res["gil_enabled"] is False, res
    assert res["triton_imported"] is False, res


def test_serialized_compiler_service_and_lazy_backward_isolation(tmp_path):
    """Concurrent torch.compile calls with conflicting policies (including lazy
    AOT backward lowering) serialize cleanly through _COMPILE_LOCK without
    config cross-contamination, while warm execution continues lock-free."""
    code = r"""
import faulthandler
import json
import sys
import threading
import time
from functools import partial

faulthandler.dump_traceback_later(120, exit=True)

from cubecl_torch.runtime import guard
guard.install()

import cubecl_torch.inductor as ci
ci.install()
import torch
import torch._inductor.compile_fx as cfx
from torch._inductor import config
from cubecl_torch.inductor import compile_backend
from cubecl_torch.inductor.backend import compiler_lock

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)

# Instrument compile_fx_inner to verify strict serialization (max concurrency == 1)
# and record observed config.cuda_backend / config.fallback_random per call.
orig_inner = cfx.compile_fx_inner
counter_lock = threading.Lock()
active_compiles = 0
max_active = 0
total_inner_calls = 0
observed_configs = []

def tracked_inner(*args, **kwargs):
    global active_compiles, max_active, total_inner_calls
    with counter_lock:
        active_compiles += 1
        max_active = max(max_active, active_compiles)
        total_inner_calls += 1
        observed_configs.append({
            "tid": threading.get_ident(),
            "cuda_backend": config.cuda_backend,
            "fallback_random": config.fallback_random,
            "is_backward": bool(kwargs.get("is_backward", False)),
        })
    try:
        # Small pause widens the overlap window so unsynchronized callers would collide.
        time.sleep(0.015)
        return orig_inner(*args, **kwargs)
    finally:
        with counter_lock:
            active_compiles -= 1

cfx.compile_fx_inner = tracked_inner

# Pre-warm an unrelated kernel so we prove warm execution never waits on _COMPILE_LOCK.
def warm_fn(x):
    return (x * 2.0 + 1.0).relu()

warm_compiled = torch.compile(warm_fn, backend=compile_backend)
x_warm = torch.randn(4096, device=dev, dtype=torch.float32)
exp_warm = warm_fn(x_warm)
for _ in range(3):
    assert torch.allclose(warm_compiled(x_warm), exp_warm, atol=1e-5, rtol=1e-5)
torch.cuda.synchronize(dev)

# Verify holding _COMPILE_LOCK does not block warm execution at all.
warm_under_lock = [0]
with compiler_lock():
    t_lock = threading.Thread(
        target=lambda: [
            warm_compiled(x_warm) for _ in range(20)
        ] and warm_under_lock.__setitem__(0, 20)
    )
    t_lock.start()
    t_lock.join(timeout=5.0)
    assert not t_lock.is_alive(), "warm execution blocked on _COMPILE_LOCK"

stop = threading.Event()
barrier = threading.Barrier(3)
errors = []
runner_iters = [0]
thread_roles = {}

def warm_runner():
    try:
        torch.cuda.set_device(dev)
        s = torch.cuda.Stream(device=dev)
        lx = x_warm.clone()
        with torch.cuda.stream(s):
            while not stop.is_set():
                y = warm_compiled(lx)
                if runner_iters[0] % 32 == 0:
                    s.synchronize()
                    assert torch.allclose(y, exp_warm, atol=1e-5, rtol=1e-5)
                runner_iters[0] += 1
            s.synchronize()
    except Exception as exc:
        errors.append(f"warm_runner: {type(exc).__name__}: {exc}")

def compile_strict_first_use():
    try:
        torch.cuda.set_device(dev)
        thread_roles[threading.get_ident()] = ("cubecl_torch_first_use", False)
        be = partial(
            compile_backend,
            tuning="first_use",
            fallback="strict",
            rng_policy="generated",
        )
        def fn(x):
            return torch.sigmoid(x * 1.5 - 0.25) + x * 0.5
        c = torch.compile(fn, backend=be)
        x = torch.randn(2048, device=dev, dtype=torch.float32)
        barrier.wait(timeout=10.0)
        y = c(x)
        assert torch.allclose(y, fn(x), atol=1e-5, rtol=1e-5)
    except Exception as exc:
        errors.append(f"strict_first_use: {type(exc).__name__}: {exc}")

def compile_graceful_baseline_aten_rng():
    try:
        torch.cuda.set_device(dev)
        thread_roles[threading.get_ident()] = ("cubecl_torch_baseline", True)
        be = partial(
            compile_backend,
            tuning="baseline",
            fallback="graceful",
            rng_policy="aten_extern",
            cpu_policy="aten",
        )
        def fn(x):
            return torch.tanh(x * 0.75 + 0.1) * 2.0
        c = torch.compile(fn, backend=be)
        x = torch.randn(2048, device=dev, dtype=torch.float32)
        barrier.wait(timeout=10.0)
        y = c(x)
        assert torch.allclose(y, fn(x), atol=1e-5, rtol=1e-5)
    except Exception as exc:
        errors.append(f"graceful_baseline: {type(exc).__name__}: {exc}")

def compile_with_lazy_backward():
    try:
        torch.cuda.set_device(dev)
        thread_roles[threading.get_ident()] = ("cubecl_torch_baseline", False)
        be = partial(
            compile_backend,
            tuning="baseline",
            fallback="strict",
            rng_policy="generated",
        )
        def fn(x, w):
            h = torch.nn.functional.silu(x * w + 0.2)
            return (h * h).sum()
        c = torch.compile(fn, backend=be)
        x = torch.randn(512, 128, device=dev, dtype=torch.float32, requires_grad=True)
        w = torch.randn(128, device=dev, dtype=torch.float32, requires_grad=True)
        barrier.wait(timeout=10.0)
        loss = c(x, w)
        loss.backward()
        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        loss_ref = fn(x_ref, w_ref)
        loss_ref.backward()
        assert torch.allclose(loss.detach(), loss_ref.detach(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(w.grad, w_ref.grad, atol=1e-3, rtol=1e-3)
    except Exception as exc:
        errors.append(f"lazy_backward: {type(exc).__name__}: {exc}")

t_runner = threading.Thread(target=warm_runner)
t_comp = [
    threading.Thread(target=compile_strict_first_use),
    threading.Thread(target=compile_graceful_baseline_aten_rng),
    threading.Thread(target=compile_with_lazy_backward),
]
t_runner.start()
for t in t_comp:
    t.start()
for t in t_comp:
    t.join(timeout=45.0)
    if t.is_alive():
        errors.append("compiler thread timed out")
stop.set()
t_runner.join(timeout=15.0)

# Verify no config cross-contamination for any inner_compile invocation. Check
# is_backward first because PyTorch's autograd engine thread can reuse the tid
# of an exited forward compiler thread.
config_mismatches = []
for entry in observed_configs:
    if entry["is_backward"]:
        if (entry["cuda_backend"], entry["fallback_random"]) != (
            "cubecl_torch_baseline",
            False,
        ):
            config_mismatches.append((entry, ("cubecl_torch_baseline", False)))
    elif (expected := thread_roles.get(entry["tid"])) is not None:
        if (entry["cuda_backend"], entry["fallback_random"]) != expected:
            config_mismatches.append((entry, expected))

guard.state("after_serialized_compiler_service")
print(json.dumps({
    "errors": errors,
    "max_active": max_active,
    "total_inner_calls": total_inner_calls,
    "saw_backward": any(e["is_backward"] for e in observed_configs),
    "config_mismatches": config_mismatches,
    "warm_under_lock": warm_under_lock[0],
    "runner_iters": runner_iters[0],
    "gil_enabled": sys._is_gil_enabled(),
    "triton_imported": "triton" in sys.modules,
}))
"""
    res = _run_isolated(code, tmp_path)
    assert res["errors"] == [], res["errors"]
    assert res["max_active"] == 1, res
    assert res["total_inner_calls"] >= 4, res
    assert res["saw_backward"] is True, res
    assert res["config_mismatches"] == [], res["config_mismatches"]
    assert res["warm_under_lock"] == 20, res
    assert res["runner_iters"] > 0, res
    assert res["gil_enabled"] is False, res
    assert res["triton_imported"] is False, res


def test_concurrent_first_use_selection_and_safe_publication(tmp_path):
    """Cold first_use CUPTI selection (KernelBenchmarker + BridgedKernel._entry)
    on a new shape bucket and a second AutotunedKernel succeeds cleanly while
    other threads hammer the *same* kernel's already-selected warm shape and
    mutate process-global CUDA RNG state."""
    code = r"""
import faulthandler
import json
import sys
import threading
import time

faulthandler.dump_traceback_later(90, exit=True)

from cubecl_torch.runtime import guard
guard.install()

import cubecl_torch.inductor as ci
ci.install()
import torch
from cubecl_torch.inductor import compile_backend, tuning
from cubecl_torch.inductor.timing import KernelBenchmarker

# Explicitly opt pointwise kernels into empirical select() so this concurrency
# test exercises real cold CUPTI KernelBenchmarker + _PROFILER_LOCK contention.
tuning.POINTWISE_DETERMINISTIC = False

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)

# Track actual cold CUPTI benchmark_kernel_gpu invocations without enabling
# global tracing (so warm_hammer stays on the native C++ fast-dispatch path).
bench_lock = threading.Lock()
bench_calls = [0]
orig_benchmark_kernel_gpu = KernelBenchmarker.benchmark_kernel_gpu

def tracked_benchmark_kernel_gpu(self, kernel):
    res = orig_benchmark_kernel_gpu(self, kernel)
    with bench_lock:
        bench_calls[0] += 1
    return res

KernelBenchmarker.benchmark_kernel_gpu = tracked_benchmark_kernel_gpu

# Dynamic pointwise + dynamic reduction kernels with first_use selection.
def dyn_pw_fn(x):
    return torch.sin(x) * 1.5 + torch.cos(x) * 0.5

def dyn_red_fn(x):
    return (x * x).sum(dim=-1)

def other_pw_fn(x):
    return torch.tanh(x * 1.25 - 0.1) + x

c_pw = torch.compile(dyn_pw_fn, backend=compile_backend, dynamic=True)
c_red = torch.compile(dyn_red_fn, backend=compile_backend, dynamic=True)
c_other = torch.compile(other_pw_fn, backend=compile_backend, dynamic=True)

# Warm small shapes so both kernels have active warm fast-dispatch entries.
x_pw_warm = torch.randn(1024, device=dev, dtype=torch.float32)
x_red_warm = torch.randn(64, 512, device=dev, dtype=torch.float32)
exp_pw_warm = dyn_pw_fn(x_pw_warm)
exp_red_warm = dyn_red_fn(x_red_warm)

for _ in range(3):
    assert torch.allclose(c_pw(x_pw_warm), exp_pw_warm, atol=1e-5, rtol=1e-5)
    assert torch.allclose(c_red(x_red_warm), exp_red_warm, atol=1e-3, rtol=1e-3)
torch.cuda.synchronize(dev)

bench_calls_before = bench_calls[0]

stop = threading.Event()
errors = []
warm_iters = [0]
rng_iters = [0]
select_done = [False, False]

def warm_hammer():
    try:
        torch.cuda.set_device(dev)
        s = torch.cuda.Stream(device=dev)
        lpw = x_pw_warm.clone()
        lred = x_red_warm.clone()
        with torch.cuda.stream(s):
            while not stop.is_set():
                ypw = c_pw(lpw)
                yred = c_red(lred)
                if warm_iters[0] % 16 == 0:
                    s.synchronize()
                    assert torch.allclose(ypw, exp_pw_warm, atol=1e-5, rtol=1e-5)
                    assert torch.allclose(yred, exp_red_warm, atol=1e-3, rtol=1e-3)
                warm_iters[0] += 1
            s.synchronize()
    except Exception as exc:
        errors.append(f"warm_hammer: {type(exc).__name__}: {exc}")

def rng_worker():
    try:
        torch.cuda.set_device(dev)
        s = torch.cuda.Stream(device=dev)
        buf = torch.ones(4096, device=dev, dtype=torch.float32)
        with torch.cuda.stream(s):
            while not stop.is_set():
                _ = torch.randn(4096, device=dev, dtype=torch.float32)
                _ = torch.nn.functional.dropout(buf, p=0.2, training=True)
                rng_iters[0] += 1
                time.sleep(0.001)
            s.synchronize()
    except Exception as exc:
        errors.append(f"rng_worker: {type(exc).__name__}: {exc}")

def selector_same_kernels():
    try:
        torch.cuda.set_device(dev)
        # Brand-new unseen shape buckets on the *same* dynamic AutotunedKernels
        # being hammered by warm_hammer: triggers cold select() + CUPTI timing +
        # BridgedKernel._entry + safe publication.
        x_pw_new = torch.randn(65536, device=dev, dtype=torch.float32)
        x_red_new = torch.randn(256, 4096, device=dev, dtype=torch.float32)
        y_pw_new = c_pw(x_pw_new)
        y_red_new = c_red(x_red_new)
        assert torch.allclose(y_pw_new, dyn_pw_fn(x_pw_new), atol=1e-5, rtol=1e-5)
        assert torch.allclose(y_red_new, dyn_red_fn(x_red_new), atol=5e-3, rtol=1e-3)
        # Re-run to verify published entry works cleanly.
        assert torch.allclose(c_pw(x_pw_new), dyn_pw_fn(x_pw_new), atol=1e-5, rtol=1e-5)
        assert torch.allclose(c_red(x_red_new), dyn_red_fn(x_red_new), atol=5e-3, rtol=1e-3)
        select_done[0] = True
    except Exception as exc:
        errors.append(f"selector_same: {type(exc).__name__}: {exc}")

def selector_other_kernel():
    try:
        torch.cuda.set_device(dev)
        # Simultaneous cold first_use selection on a second kernel exercises
        # _PROFILER_LOCK serialization between concurrent Kineto sessions.
        x_other = torch.randn(32768, device=dev, dtype=torch.float32)
        y_other = c_other(x_other)
        assert torch.allclose(y_other, other_pw_fn(x_other), atol=1e-5, rtol=1e-5)
        select_done[1] = True
    except Exception as exc:
        errors.append(f"selector_other: {type(exc).__name__}: {exc}")

t_warm = threading.Thread(target=warm_hammer)
t_rng = threading.Thread(target=rng_worker)
t_sel0 = threading.Thread(target=selector_same_kernels)
t_sel1 = threading.Thread(target=selector_other_kernel)

t_warm.start()
t_rng.start()
time.sleep(0.03)
t_sel0.start()
t_sel1.start()

t_sel0.join(timeout=80.0)
t_sel1.join(timeout=80.0)
if t_sel0.is_alive() or t_sel1.is_alive():
    errors.append("selector thread timed out")
stop.set()
t_warm.join(timeout=15.0)
t_rng.join(timeout=15.0)

bench_calls_during = bench_calls[0] - bench_calls_before
guard.state("after_concurrent_first_use_selection")
print(json.dumps({
    "errors": errors,
    "select_done": select_done,
    "bench_calls_during": bench_calls_during,
    "warm_iters": warm_iters[0],
    "rng_iters": rng_iters[0],
    "gil_enabled": sys._is_gil_enabled(),
    "triton_imported": "triton" in sys.modules,
}))
"""
    res = _run_isolated(code, tmp_path, fresh_cache=True)
    assert res["errors"] == [], res["errors"]
    assert res["select_done"] == [True, True], res
    # Cold selection must actually run CUPTI KernelBenchmarker passes (not hit
    # an on-disk tuning cache): 3 rounds * multiple candidates across 3 shapes.
    assert res["bench_calls_during"] >= 6, res
    assert res["warm_iters"] > 0, res
    assert res["rng_iters"] > 0, res
    assert res["gil_enabled"] is False, res
    assert res["triton_imported"] is False, res


def test_max_autotune_thread_local_capture_during_live_execution(tmp_path):
    """Mid-run max-autotune-no-cudagraphs matmul benchmarking uses thread-local
    CUDA graph capture so live threads executing CUDA work on the same device
    continue uninterrupted without capture-mode errors."""
    code = r"""
import faulthandler
import json
import sys
import threading
import time

faulthandler.dump_traceback_later(90, exit=True)

from cubecl_torch.runtime import guard
guard.install()

import cubecl_torch.inductor as ci
ci.install()
import torch
from cubecl_torch.inductor import compile_backend
from cubecl_torch.inductor.matmul_runtime import clear_matmul_caches

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)

def live_fn(x):
    return torch.sin(x) + 1.0

live_compiled = torch.compile(live_fn, backend=compile_backend)
x_live = torch.randn(4096, device=dev, dtype=torch.float32)
exp_live = live_fn(x_live)
for _ in range(3):
    assert torch.allclose(live_compiled(x_live), exp_live, atol=1e-5, rtol=1e-5)
torch.cuda.synchronize(dev)

stop = threading.Event()
errors = []
live_iters = [0]
autotune_ok = [False]
capture_modes = []
capture_succeeded = [0]

orig_cuda_graph = torch.cuda.graph

class _TrackedGraph:
    def __init__(self, *args, **kwargs):
        capture_modes.append(kwargs.get("capture_error_mode"))
        self._inner = orig_cuda_graph(*args, **kwargs)

    def __enter__(self):
        return self._inner.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        res = self._inner.__exit__(exc_type, exc_val, exc_tb)
        if exc_type is None:
            capture_succeeded[0] += 1
        return res

torch.cuda.graph = _TrackedGraph

def live_worker():
    try:
        torch.cuda.set_device(dev)
        s = torch.cuda.Stream(device=dev)
        lx = x_live.clone()
        with torch.cuda.stream(s):
            while not stop.is_set():
                # Mix compiled fast-dispatch kernels + eager ops + stream syncs
                # (operations that global capture mode would reject).
                y = live_compiled(lx)
                _ = torch.empty(1024, device=dev, dtype=torch.float32).fill_(1.0)
                if live_iters[0] % 8 == 0:
                    s.synchronize()
                    assert torch.allclose(y, exp_live, atol=1e-5, rtol=1e-5)
                live_iters[0] += 1
            s.synchronize()
    except Exception as exc:
        errors.append(f"live_worker: {type(exc).__name__}: {exc}")

def autotune_worker():
    try:
        torch.cuda.set_device(dev)
        clear_matmul_caches()

        def fused_mm(a, b, bias):
            return torch.relu(a @ b + bias)

        c_mm = torch.compile(
            fused_mm,
            backend=compile_backend,
            mode="max-autotune-no-cudagraphs",
        )
        a = torch.randn(512, 512, device=dev, dtype=torch.float16)
        b = torch.randn(512, 512, device=dev, dtype=torch.float16)
        bias = torch.randn(512, device=dev, dtype=torch.float16)
        out = c_mm(a, b, bias)
        ref = fused_mm(a, b, bias)
        assert torch.allclose(out, ref, atol=5e-2, rtol=5e-2)
        autotune_ok[0] = True
    except Exception as exc:
        errors.append(f"autotune_worker: {type(exc).__name__}: {exc}")

t_live = threading.Thread(target=live_worker)
t_auto = threading.Thread(target=autotune_worker)
t_live.start()
time.sleep(0.03)
t_auto.start()

t_auto.join(timeout=80.0)
if t_auto.is_alive():
    errors.append("autotune thread timed out")
stop.set()
t_live.join(timeout=15.0)
if t_live.is_alive():
    errors.append("live thread timed out")

guard.state("after_max_autotune_during_live_execution")
print(json.dumps({
    "errors": errors,
    "autotune_ok": autotune_ok[0],
    "capture_modes": capture_modes,
    "capture_succeeded": capture_succeeded[0],
    "live_iters": live_iters[0],
    "gil_enabled": sys._is_gil_enabled(),
    "triton_imported": "triton" in sys.modules,
}))
"""
    res = _run_isolated(code, tmp_path, fresh_cache=True)
    assert res["errors"] == [], res["errors"]
    assert res["autotune_ok"] is True, res
    assert res["capture_succeeded"] >= 1, res
    assert res["capture_modes"] and all(
        m == "thread_local" for m in res["capture_modes"]
    ), res
    assert res["live_iters"] > 0, res
    assert res["gil_enabled"] is False, res
    assert res["triton_imported"] is False, res
