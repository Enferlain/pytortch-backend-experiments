"""Inductor warmup/events plus actual CUPTI kernel durations, excluding ranges.

TorchProfilerBenchmarker's preferred _CALLABLE GPU annotation spans driver
queue gaps on this WSL path. The narrow adapter instead reads the known physical
kernel's events and checks their count. No graph-capture or Triton API is needed.
"""

import math
import threading

import torch
from torch._inductor import config
from torch._inductor.runtime.benchmarking import InductorBenchmarker

# Serializes process-global CUPTI/Kineto profiling sessions (both
# KernelBenchmarker and BridgedKernel._entry) across threads.
_PROFILER_LOCK = threading.Lock()
_BENCH_SCOPE_NAME = "__cubecl_bench__"


def _device_index(device) -> int:
    if isinstance(device, torch.device):
        return (
            int(device.index)
            if device.index is not None
            else torch.cuda.current_device()
        )
    return int(device)


def _filter_scoped_cuda_events(all_events, dev_idx: int, scope_name: str):
    """Return ONLY CUDA events on ``dev_idx`` launched by the calling OS thread
    inside ``scope_name``.

    Kineto assigns ``start_thread_id()`` uniformly to the profiler-starting
    thread for CUPTI ``cuda_driver`` events, whereas ``device_resource_id()``
    carries the actual OS native thread ID on CPU events (both the
    ``record_function`` annotation and ``cuLaunchKernel``). Matching CPU
    ``device_resource_id()`` within the ``scope_name`` timestamp window to
    ``correlation_id()`` isolates our thread's launches even when another
    thread launches the same kernel on the same stream and device, and fails
    closed (returning ``[]``) if the annotation is missing.
    """
    scope_windows: dict[int, list[tuple[int, int]]] = {}
    for e in all_events:
        if e.device_type() == torch.autograd.DeviceType.CPU and e.name() == scope_name:
            scope_windows.setdefault(e.device_resource_id(), []).append(
                (e.start_ns(), e.end_ns())
            )
    if not scope_windows:
        return []
    bench_corrs = {
        e.correlation_id()
        for e in all_events
        if e.device_type() == torch.autograd.DeviceType.CPU
        and e.correlation_id() > 0
        and (windows := scope_windows.get(e.device_resource_id())) is not None
        and any(lo <= e.start_ns() <= hi for lo, hi in windows)
    }
    if not bench_corrs:
        return []
    return [
        e
        for e in all_events
        if e.device_type() == torch.autograd.DeviceType.CUDA
        and e.device_index() == dev_idx
        and e.activity_type() != "gpu_user_annotation"
        and e.correlation_id() in bench_corrs
    ]


def profile_scoped_cuda_events(
    device,
    fn,
    *,
    scope_name: str = _BENCH_SCOPE_NAME,
    sync_before: bool = True,
    sync_inside: bool = False,
):
    """Run ``fn`` under a serialized CUPTI session and return ONLY the CUDA
    events launched by the calling thread inside ``scope_name`` on ``device``.

    Filtering by the CPU thread's ``device_resource_id()`` and
    ``correlation_id()`` prevents unrelated concurrent GPU launches from other
    threads from polluting event counts or entry discovery.
    """
    dev_idx = _device_index(device)
    with _PROFILER_LOCK:
        if sync_before:
            torch.cuda.synchronize(dev_idx)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=False,
        ) as profiler:
            with torch.profiler.record_function(scope_name):
                fn()
            if sync_inside:
                torch.cuda.synchronize(dev_idx)
        all_events = profiler.profiler.kineto_results.events()
    return _filter_scoped_cuda_events(all_events, dev_idx, scope_name)


class KernelBenchmarker(InductorBenchmarker):
    # Target GPU execution time (ms) per CUPTI measurement pass and bounds on
    # measured launches per round: fast (<= ~21 us) kernels keep up to 384
    # launches for tight median stability, while multi-millisecond kernels
    # (e.g. 50 ms video/DiT workloads) smoothly scale down to 4 launches.
    TARGET_PASS_MS = 8.0
    MIN_LAUNCHES = 4
    MAX_LAUNCHES = 384

    def _estimate_launch_ms(self, kernel, dev_idx: int) -> float:
        """Estimate single-launch GPU duration (ms) via two warmups + one probe
        recorded explicitly on ``dev_idx``'s current stream."""
        stream = torch.cuda.current_stream(dev_idx)
        kernel.batch(2)
        stream.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        kernel.batch(1)
        end.record(stream)
        stream.synchronize()
        elapsed = float(start.elapsed_time(end))
        if not math.isfinite(elapsed) or elapsed <= 0.0:
            return 1e-4
        return max(elapsed, 1e-4)

    @classmethod
    def _adaptive_cupti_plan(cls, est_ms: float) -> tuple[int, int, int]:
        """Choose ``(passes, batch_repeat, expected_count)`` for ``est_ms``."""
        try:
            est = float(est_ms)
        except (TypeError, ValueError):
            est = 1e-4
        if not math.isfinite(est) or est <= 0.0:
            est = 1e-4
        else:
            est = max(est, 1e-4)
        target_launches = max(
            cls.MIN_LAUNCHES,
            min(cls.MAX_LAUNCHES, round(cls.TARGET_PASS_MS / est)),
        )
        if target_launches <= 128:
            return 1, target_launches, target_launches
        passes = min(3, (target_launches + 127) // 128)
        batch_repeat = max(1, min(128, round(target_launches / passes)))
        return passes, batch_repeat, passes * batch_repeat

    def benchmark_kernel_gpu(self, kernel):
        dev_idx = _device_index(kernel.device)
        with (
            _PROFILER_LOCK,
            torch.cuda.device(dev_idx),
            config.patch({"autotune_cudagraph_benchmarking": False}),
        ):
            est_ms = self._estimate_launch_ms(kernel, dev_idx)
            passes, batch_repeat, expected_count = self._adaptive_cupti_plan(est_ms)
            if est_ms >= 10.0:
                # Slow multi-millisecond kernels: a brief 3-launch warmup avoids
                # spending seconds inside InductorBenchmarker's multi-iter loop.
                kernel.batch(3)
                torch.cuda.synchronize(dev_idx)
                enqueue_intervals = [est_ms]
            else:
                warmup_repeat = max(1, min(16, int(1.0 / est_ms)))
                intervals = self.benchmark_gpu(
                    lambda: kernel.batch(warmup_repeat),
                    return_mode="all",
                    benchmark_iters=4,
                    estimation_iters=2,
                    memory_warmup_iters=2,
                    max_benchmark_duration=1.0,
                    device_type="cuda",
                )
                enqueue_intervals = [float(v) / warmup_repeat for v in intervals]
            observed = []
            events = []
            samples = []
            for _ in range(3):
                torch.cuda.synchronize(dev_idx)
                with (
                    torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ],
                        record_shapes=False,
                    ) as profiler,
                    torch.profiler.record_function(_BENCH_SCOPE_NAME),
                ):
                    for _ in range(passes):
                        kernel.batch(batch_repeat)
                all_events = profiler.profiler.kineto_results.events()
                events = [
                    e
                    for e in _filter_scoped_cuda_events(
                        all_events, dev_idx, _BENCH_SCOPE_NAME
                    )
                    if e.name() == kernel.artifact.entry
                ]
                observed.append(len(events))
                samples = [(e.end_ns() - e.start_ns()) / 1e6 for e in events]
                # Concurrent profiling on this WSL path occasionally yields a
                # non-positive CUPTI duration; like a wrong count, retry the pass.
                if len(events) == expected_count and all(v > 0 for v in samples):
                    break
            else:
                if len(events) == expected_count:
                    raise RuntimeError("invalid GPU kernel timestamp")
                raise RuntimeError(
                    f"physical benchmark expected {expected_count} kernels, observed {observed}"
                )
        return {
            "kernel_ms": samples,
            "enqueue_interval_ms": enqueue_intervals,
            "kernel_count": len(events),
            "expected_count": expected_count,
            "estimated_launch_ms": est_ms,
            "profile_attempt_counts": observed,
            "method": "Inductor event warmup + adaptive CUPTI kernel events; GPU annotations excluded",
        }
