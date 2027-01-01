"""Inductor warmup/events plus actual CUPTI kernel durations, excluding ranges.

TorchProfilerBenchmarker's preferred _CALLABLE GPU annotation spans driver
queue gaps on this WSL path. The narrow adapter instead reads the known physical
kernel's events and checks their count. No graph-capture or Triton API is needed.
"""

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
    def benchmark_kernel_gpu(self, kernel):
        dev_idx = _device_index(kernel.device)
        with _PROFILER_LOCK, config.patch({"autotune_cudagraph_benchmarking": False}):
            intervals = self.benchmark_gpu(
                lambda: kernel.batch(16),
                return_mode="all",
                benchmark_iters=6,
                estimation_iters=3,
                memory_warmup_iters=3,
                max_benchmark_duration=12,
                device_type="cuda",
            )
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
                    for _ in range(3):
                        kernel.batch(128)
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
                if len(events) == 384 and all(v > 0 for v in samples):
                    break
            else:
                if len(events) == 384:
                    raise RuntimeError("invalid GPU kernel timestamp")
                raise RuntimeError(
                    f"physical benchmark expected384 kernels, observed{observed}"
                )
        return {
            "kernel_ms": samples,
            "enqueue_interval_ms": [float(v) / 16 for v in intervals],
            "kernel_count": len(events),
            "profile_attempt_counts": observed,
            "method": "Inductor event warmup + exact CUPTI kernel events; GPU annotations excluded",
        }
