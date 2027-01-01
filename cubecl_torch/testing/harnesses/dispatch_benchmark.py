"""Reproducible layered warm-dispatch benchmark and profiling harness.

Measures warm host dispatch latency across three distinct layers (plus
free-threaded concurrent dispatch) for static, repeated dynamic, and previously
unseen dynamic geometries, with optional matched Inductor+Triton comparison:

  1. ``raw_ffi``: raw C/Rust FFI launch loops (``cuda_ptx_launch``,
     ``bridge_test_add_one``, ``bridge_reduce_launch``,
     ``bridge_composed_reduce_launch``, plus ATen ``torch.add(out=)`` floor).
  2. ``wrapper``: direct calls to Inductor's ``AutotunedKernel`` and its
     settled inner kernel (``LoadedKernel`` / ``BridgedKernel`` /
     ``ComposedKernel``), isolating Python dispatch, validation, and marshaling.
  3. ``e2e``: full ``torch.compile`` warm calls (matched between CubeCL and
     Inductor+Triton on identical functions, shapes, and pre-sliced unseen
     dynamic views).
  4. ``threaded``: concurrent 4-thread warm dispatch on separate CUDA streams
     with the GIL disabled.

Examples:
    .venv/bin/python -m cubecl_torch.testing.harnesses.dispatch_benchmark --dry-run

    .venv/bin/python -m cubecl_torch.testing.harnesses.dispatch_benchmark \\
        --device 3080 --with-triton \\
        --out cubecl_torch/testing/results/warm-dispatch-baseline-3080.json
"""

import argparse
import cProfile
import ctypes as C
import io
import json
import os
import pstats
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_TRITON_PYTHON = "/home/imi/Projects/sd-scripts/.venv-wsl/bin/python"
ALL_LAYERS = ("raw_ffi", "wrapper", "e2e", "threaded")
E2E_WORKLOADS = (
    "noop",
    "add_f32_static",
    "row_sum_f32_static",
    "softmax_f32_static",
    "ln_welford_f32_static",
    "ln_welford_f32_dynamic_repeated",
    "ln_welford_f32_dynamic_unseen",
)
WRAPPER_WORKLOADS = (
    "add_f32_static",
    "row_sum_f32_static",
    "softmax_f32_static",
    "ln_welford_f32_static",
    "ln_welford_f32_dynamic_repeated",
    "ln_welford_f32_dynamic_unseen",
    "add_f32_operand_scalar",
)
RAW_FFI_WORKLOADS = (
    "aten_add_out",
    "cuda_ptx_launch_add",
    "bridge_test_add_one",
    "bridge_reduce_launch_static",
    "bridge_reduce_launch_dynamic",
    "bridge_reduce_launch_static_prepared",
    "bridge_reduce_launch_dynamic_prepared",
    "bridge_composed_reduce_launch_static",
    "bridge_composed_reduce_launch_dynamic",
    "bridge_composed_reduce_launch_static_prepared",
    "bridge_composed_reduce_launch_dynamic_prepared",
)


def _git_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=REPO,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _git_dirty():
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=REPO,
            text=True,
        )
        return bool(out.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def _resolve_device_index(torch, spec):
    """Resolves a GPU by name substring (e.g. '3080') or explicit 'cuda:N'."""
    count = torch.cuda.device_count()
    if count == 0:
        raise RuntimeError("no CUDA devices available")
    if spec.startswith("cuda:"):
        idx = int(spec.split(":", 1)[1])
        if not 0 <= idx < count:
            raise ValueError(f"device {spec} out of range (0..{count - 1})")
        return idx
    if spec.isdigit() and int(spec) < count:
        return int(spec)
    matches = [
        i for i in range(count) if spec.lower() in torch.cuda.get_device_name(i).lower()
    ]
    if not matches:
        names = [f"cuda:{i}={torch.cuda.get_device_name(i)}" for i in range(count)]
        raise ValueError(f"no GPU matching {spec!r}; available: {', '.join(names)}")
    if len(matches) > 1:
        names = [f"cuda:{i}={torch.cuda.get_device_name(i)}" for i in matches]
        raise ValueError(f"ambiguous GPU selector {spec!r}: {', '.join(names)}")
    return matches[0]


def _summary(samples_us):
    med = statistics.median(samples_us)
    if len(samples_us) >= 4:
        q = statistics.quantiles(samples_us, n=4)
        iqr = [round(q[0], 3), round(q[2], 3)]
    else:
        iqr = [round(min(samples_us), 3), round(max(samples_us), 3)]
    return {
        "median_us": round(med, 3),
        "min_us": round(min(samples_us), 3),
        "max_us": round(max(samples_us), 3),
        "iqr_us": iqr,
        "rounds": len(samples_us),
    }


def _clock_warmup(torch, device):
    """Brings GPU and host CPU clocks out of idle before measuring host dispatch."""
    a = torch.randn((2048, 2048), device=device, dtype=torch.float32)
    b = torch.randn((2048, 2048), device=device, dtype=torch.float32)
    for _ in range(30):
        _ = a @ b
    torch.cuda.synchronize(device)
    # Short host-bound launch warm-up to ramp CPU frequency and WDDM submission path.
    s1 = torch.randn((64, 4096), device=device, dtype=torch.float32)
    s2 = torch.randn((64, 4096), device=device, dtype=torch.float32)
    so = torch.empty_like(s1)
    for _ in range(200):
        torch.add(s1, s2, out=so)
    torch.cuda.synchronize(device)


def _time_rounds(torch, device, fn, *, rounds, launches, warmup=50, nvtx_name=None):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    samples = []
    if nvtx_name:
        torch.cuda.nvtx.range_push(nvtx_name)
    try:
        for _ in range(rounds):
            t0 = time.perf_counter_ns()
            for _ in range(launches):
                fn()
            t1 = time.perf_counter_ns()
            torch.cuda.synchronize(device)
            samples.append((t1 - t0) / launches / 1000.0)
    finally:
        if nvtx_name:
            torch.cuda.nvtx.range_pop()
    return _summary(samples)


def _time_unseen_sweep(torch, device, calls, *, nvtx_name=None):
    """Times a sequence of one-shot calls with previously unseen dynamic shapes.

    Each element of ``calls`` is a zero-arg thunk targeting a distinct geometry
    that has never been executed prior to this sweep.
    """
    torch.cuda.synchronize(device)
    per_call_us = []
    if nvtx_name:
        torch.cuda.nvtx.range_push(nvtx_name)
    try:
        t0 = time.perf_counter_ns()
        for call in calls:
            c0 = time.perf_counter_ns()
            call()
            c1 = time.perf_counter_ns()
            per_call_us.append((c1 - c0) / 1000.0)
        t1 = time.perf_counter_ns()
        torch.cuda.synchronize(device)
    finally:
        if nvtx_name:
            torch.cuda.nvtx.range_pop()
    res = _summary(per_call_us)
    res["mean_us"] = round((t1 - t0) / len(calls) / 1000.0, 3)
    res["distinct_shapes"] = len(calls)
    return res


def _compile_and_capture(
    torch,
    compile_backend,
    fn,
    example_args,
    *,
    device=None,
    dynamic_dims=(),
    dynamic=None,
):
    """Compiles ``fn`` with CubeCL and returns ``(compiled_fn, autotuned_kernel)``."""
    from torch._inductor import codecache

    captured_mods = []
    orig_descriptor = codecache.PyCodeCache.__dict__["load_by_key_path"]
    orig_bound = codecache.PyCodeCache.load_by_key_path

    def spy_load(key, path, *args, **kwargs):
        mod = orig_bound(key, path, *args, **kwargs)
        captured_mods.append(mod)
        return mod

    codecache.PyCodeCache.load_by_key_path = staticmethod(spy_load)
    try:
        torch._dynamo.reset()
        args_for_compile = list(example_args)
        marked_indices = {arg_idx for arg_idx, _ in dynamic_dims}
        for arg_idx in marked_indices:
            if isinstance(args_for_compile[arg_idx], torch.Tensor):
                args_for_compile[arg_idx] = args_for_compile[arg_idx].clone()
        for arg_idx, dim in dynamic_dims:
            torch._dynamo.mark_dynamic(args_for_compile[arg_idx], dim)
        compiled = torch.compile(fn, backend=compile_backend, dynamic=dynamic)
        _ = compiled(*args_for_compile)
        torch.cuda.synchronize(device)
        kernels = []
        for mod in captured_mods:
            for name in sorted(dir(mod)):
                if name.startswith("cubecl_kernel_"):
                    kernels.append(getattr(mod, name))
        if len(kernels) != 1:
            raise RuntimeError(
                f"expected 1 cubecl_kernel_*, found {len(kernels)} across {len(captured_mods)} modules"
            )
        return compiled, kernels[0]
    finally:
        codecache.PyCodeCache.load_by_key_path = orig_descriptor


def _measure_raw_ffi(torch, device, *, rounds, launches, cuda_profiler=False):
    from cubecl_torch.compiler.nvrtc import STAGE5
    from cubecl_torch.compiler.plan import PhysicalCandidate
    from cubecl_torch.inductor import compile_backend
    from cubecl_torch.inductor.kernels import CompiledKernel
    from cubecl_torch.runtime import bridge
    from cubecl_torch.testing.fixtures import captured, tensors_for

    dev_idx = device.index
    lib = bridge.library()
    stream = torch.cuda.current_stream(device).cuda_stream

    # 1. ATen torch.add(out=) floor
    x = torch.randn((64, 4096), device=device, dtype=torch.float32)
    y = torch.randn((64, 4096), device=device, dtype=torch.float32)
    out2d = torch.empty_like(x)
    out1d = torch.empty((64,), device=device, dtype=torch.float32)

    # 2. Raw cuda_ptx_launch on compiled add kernel
    sem_add = captured("add-float32")
    plan_add = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    ck_add = CompiledKernel(sem_add, dev_idx, plan_add, numerics=STAGE5).kernel
    t_add = tensors_for(sem_add, (64 * 4096,), device=device)
    key_add, _, ptrs_add, grid_add = ck_add._validate((64 * 4096,), t_add)
    info_add, _ = ck_add._info(key_add)
    args_add = ck_add._pointer_type(*ptrs_add, info_add.data_ptr())
    err_buf = C.create_string_buffer(2048)

    def raw_cuda_ptx():
        rc = ck_add.native.cuda_ptx_launch(
            ck_add.handle,
            args_add,
            len(args_add),
            grid_add,
            ck_add._dimensions,
            ck_add._shared,
            1,
            stream,
            err_buf,
            len(err_buf),
        )
        if rc:
            raise RuntimeError(err_buf.value.decode())

    # 3. Bare bridge_test_add_one
    x_ptr = x.data_ptr()
    out2d_ptr = out2d.data_ptr()
    numel = x.numel()

    def raw_add_one():
        rc = lib.bridge_test_add_one(dev_idx, stream, x_ptr, out2d_ptr, numel)
        if rc:
            raise RuntimeError(lib.bridge_last_error().decode())

    # 4. Raw bridge_reduce_launch (static_sizes=1 and 0)
    u64_2 = C.c_uint64 * 2
    in_s = u64_2(64, 4096)
    in_st = u64_2(4096, 1)
    out_s = u64_2(64, 1)
    out_st = u64_2(1, 1)
    dt = b"float32"
    info_red = bridge.reduce_candidates(
        dev_idx,
        (64, 4096),
        (4096, 1),
        (64, 1),
        (1, 1),
        1,
        torch.float32,
        "float32",
        torch.float32,
        has_epilogue=False,
    )
    cand_red_name = info_red["cubek_selected"]
    cand_red_entry = next(
        c for c in info_red["candidates"] if c["name"] == cand_red_name
    )
    if cand_red_entry.get("requires_workspace"):
        raise RuntimeError(
            f"raw_ffi benchmark expected workspace-free candidate, got {cand_red_name!r}"
        )
    cand_red = cand_red_name.encode()
    in_b = x.numel() * 4
    out1d_ptr = out1d.data_ptr()
    out1d_b = out1d.numel() * 4

    def raw_reduce(static_flag):
        rc = lib.bridge_reduce_launch(
            dev_idx,
            stream,
            x_ptr,
            in_b,
            out1d_ptr,
            out1d_b,
            in_s,
            in_st,
            out_s,
            out_st,
            2,
            1,
            dt,
            dt,
            dt,
            cand_red,
            0,
            0,
            0,
            0,
            0,
            0,
            static_flag,
            1,
            0,
        )
        if rc:
            raise RuntimeError(lib.bridge_last_error().decode())

    # 5. Raw bridge_composed_reduce_launch (static_sizes=1 and 0) on ln_welford
    w = torch.randn((4096,), device=device, dtype=torch.float32)
    b = torch.randn((4096,), device=device, dtype=torch.float32)

    def ln_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    _, ak_ln = _compile_and_capture(
        torch, compile_backend, ln_fn, (x, w, b), device=device
    )
    # Warm once so ak_ln.last is settled to ComposedCompiled.
    out_ln_y = torch.empty_like(x)
    out_ln_m = torch.empty((64, 1), device=device, dtype=torch.float32)
    out_ln_r = torch.empty((64, 1), device=device, dtype=torch.float32)
    ln_tensors = _ordered_ln_tensors(
        ak_ln.semantic, x, w, b, out_ln_y, out_ln_m, out_ln_r
    )
    ak_ln((), *ln_tensors)
    ck_ln = ak_ln.last.kernel
    sem_bytes, lay_bytes, cand_bytes = ck_ln._prepared_bridge
    n_buf = len(ln_tensors)
    u64_n = C.c_uint64 * n_buf
    ln_ptrs = u64_n(*(t.data_ptr() for t in ln_tensors))
    ln_spans = u64_n(*(bridge._span_bytes(t) for t in ln_tensors))
    null_scalars = C.POINTER(C.c_int64)()

    def raw_composed(static_flag):
        rc = lib.bridge_composed_reduce_launch(
            dev_idx,
            stream,
            sem_bytes,
            lay_bytes,
            ln_ptrs,
            ln_spans,
            n_buf,
            null_scalars,
            0,
            cand_bytes,
            static_flag,
            1,
            0,
        )
        if rc:
            raise RuntimeError(lib.bridge_last_error().decode())

    # 6. Prepared FFI handles (reduce static/dynamic + composed static/dynamic)
    red_ptrs = (C.c_uint64 * 2)(x.data_ptr(), out1d.data_ptr())
    red_spans = (C.c_uint64 * 2)(x.numel() * 4, out1d.numel() * 4)
    prep_handles = []

    def _prep_reduce_handle(static_flag):
        hid = C.c_uint64(0)
        rc = lib.bridge_prepare_reduce(
            dev_idx,
            stream,
            x_ptr,
            in_b,
            out1d_ptr,
            out1d_b,
            in_s,
            in_st,
            out_s,
            out_st,
            2,
            1,
            dt,
            dt,
            dt,
            cand_red,
            0,
            0,
            0,
            0,
            0,
            0,
            static_flag,
            1,
            0,
            C.byref(hid),
        )
        if rc:
            raise RuntimeError(lib.bridge_last_error().decode())
        prep_handles.append(int(hid.value))
        return int(hid.value)

    def _prep_composed_handle(static_flag):
        hid = C.c_uint64(0)
        rc = lib.bridge_prepare_composed_reduce(
            dev_idx,
            stream,
            sem_bytes,
            lay_bytes,
            ln_ptrs,
            ln_spans,
            n_buf,
            null_scalars,
            0,
            cand_bytes,
            static_flag,
            1,
            0,
            C.byref(hid),
        )
        if rc:
            raise RuntimeError(lib.bridge_last_error().decode())
        prep_handles.append(int(hid.value))
        return int(hid.value)

    def _make_raw_prepared(hid, ptrs_arr, spans_arr, n_count):
        def _call():
            rc = lib.bridge_launch_prepared(
                dev_idx,
                stream,
                hid,
                ptrs_arr,
                spans_arr,
                n_count,
                null_scalars,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )
            if rc:
                raise RuntimeError(lib.bridge_last_error().decode())

        return _call

    try:
        hid_red_s = _prep_reduce_handle(1)
        hid_red_d = _prep_reduce_handle(0)
        hid_comp_s = _prep_composed_handle(1)
        hid_comp_d = _prep_composed_handle(0)

        cases = [
            ("aten_add_out", lambda: torch.add(x, y, out=out2d)),
            ("cuda_ptx_launch_add", raw_cuda_ptx),
            ("bridge_test_add_one", raw_add_one),
            ("bridge_reduce_launch_static", lambda: raw_reduce(1)),
            ("bridge_reduce_launch_dynamic", lambda: raw_reduce(0)),
            (
                "bridge_reduce_launch_static_prepared",
                _make_raw_prepared(hid_red_s, red_ptrs, red_spans, 2),
            ),
            (
                "bridge_reduce_launch_dynamic_prepared",
                _make_raw_prepared(hid_red_d, red_ptrs, red_spans, 2),
            ),
            ("bridge_composed_reduce_launch_static", lambda: raw_composed(1)),
            ("bridge_composed_reduce_launch_dynamic", lambda: raw_composed(0)),
            (
                "bridge_composed_reduce_launch_static_prepared",
                _make_raw_prepared(hid_comp_s, ln_ptrs, ln_spans, n_buf),
            ),
            (
                "bridge_composed_reduce_launch_dynamic_prepared",
                _make_raw_prepared(hid_comp_d, ln_ptrs, ln_spans, n_buf),
            ),
        ]
        out = {}
        for name, fn in cases:
            out[name] = _time_rounds(
                torch,
                device,
                fn,
                rounds=rounds,
                launches=launches,
                nvtx_name=f"raw_ffi:{name}" if cuda_profiler else None,
            )
        return out
    finally:
        for hid in prep_handles:
            bridge.release_prepared(dev_idx, hid)


def _ordered_ln_tensors(semantic, x, w, b, out_y, out_m, out_r):
    """Matches tensors to descriptor buffer declarations by shape/access."""
    reads_1d = [w, b]
    outs_1d = [out_m, out_r]
    used_1d = 0
    used_out_1d = 0
    tensors = []
    for buf in semantic["buffers"]:
        access = buf.get("access", "read")
        size = buf["size"]
        rank = len(size)
        is_full_2d = rank == 2 and (
            size[1]["op"] != "constant" or size[1]["value"] == x.shape[-1]
        )
        if access == "write":
            if is_full_2d:
                tensors.append(out_y)
            else:
                tensors.append(outs_1d[used_out_1d])
                used_out_1d += 1
        elif rank == 2:
            tensors.append(x)
        else:
            tensors.append(reads_1d[used_1d])
            used_1d += 1
    return tuple(tensors)


def _measure_wrapper(
    torch, device, *, rounds, launches, unseen_count, cuda_profiler=False
):
    from cubecl_torch.inductor import compile_backend
    from cubecl_torch.runtime import bridge

    dev_idx = device.index
    # Use host-bound (64, 4096) geometry: D=4096 still triggers Welford composed
    # reductions and CubeK row_sum/softmax, while GPU kernel time (~4-12 us) is
    # well below host dispatch latency so WDDM/CUDA queues never backpressure CPU.
    m_base = 64
    x = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
    y = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
    w = torch.randn((4096,), device=device, dtype=torch.float32)
    b = torch.randn((4096,), device=device, dtype=torch.float32)

    results = {}

    def measure_pair(label, ak, scalars, tensors):
        # Warm once to settle selection.
        ak(scalars, *tensors)
        torch.cuda.synchronize(device)
        ck = ak.last.kernel
        ak_stats = _time_rounds(
            torch,
            device,
            lambda: ak(scalars, *tensors),
            rounds=rounds,
            launches=launches,
            nvtx_name=f"wrapper:ak:{label}" if cuda_profiler else None,
        )
        ck_stats = _time_rounds(
            torch,
            device,
            lambda: ck(scalars, *tensors),
            rounds=rounds,
            launches=launches,
            nvtx_name=f"wrapper:ck:{label}" if cuda_profiler else None,
        )
        results[label] = {
            "kernel_type": type(ck).__name__,
            "autotuned_kernel": ak_stats,
            "inner_kernel": ck_stats,
            "ak_minus_ck_us": round(ak_stats["median_us"] - ck_stats["median_us"], 3),
        }

    # 1. add_f32_static
    _, ak_add = _compile_and_capture(
        torch, compile_backend, lambda a, b_: a + b_, (x, y), device=device
    )
    out_add = torch.empty_like(x)
    measure_pair("add_f32_static", ak_add, (), (x, y, out_add))

    # 2. row_sum_f32_static
    _, ak_sum = _compile_and_capture(
        torch, compile_backend, lambda a: a.sum(dim=-1), (x,), device=device
    )
    out_sum = torch.empty((m_base,), device=device, dtype=torch.float32)
    measure_pair("row_sum_f32_static", ak_sum, (), (x, out_sum))

    # 3. softmax_f32_static
    _, ak_sm = _compile_and_capture(
        torch, compile_backend, lambda a: torch.softmax(a, dim=-1), (x,), device=device
    )
    out_sm = torch.empty_like(x)
    measure_pair("softmax_f32_static", ak_sm, (), (x, out_sm))

    # 4. ln_welford_f32_static
    def ln_static_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    def ln_dynamic_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    _, ak_ln = _compile_and_capture(
        torch, compile_backend, ln_static_fn, (x, w, b), device=device
    )
    out_ln_y = torch.empty_like(x)
    out_ln_m = torch.empty((m_base, 1), device=device, dtype=torch.float32)
    out_ln_r = torch.empty((m_base, 1), device=device, dtype=torch.float32)
    ln_t = _ordered_ln_tensors(ak_ln.semantic, x, w, b, out_ln_y, out_ln_m, out_ln_r)
    measure_pair("ln_welford_f32_static", ak_ln, (), ln_t)

    # 5. ln_welford_f32_dynamic_repeated + unseen
    _, ak_ln_dyn = _compile_and_capture(
        torch,
        compile_backend,
        ln_dynamic_fn,
        (x, w, b),
        device=device,
        dynamic_dims=((0, 0),),
    )
    ln_dyn_t = _ordered_ln_tensors(
        ak_ln_dyn.semantic, x, w, b, out_ln_y, out_ln_m, out_ln_r
    )
    measure_pair("ln_welford_f32_dynamic_repeated", ak_ln_dyn, (m_base,), ln_dyn_t)

    # 6. ln_welford_f32_dynamic_unseen: strictly disjoint unseen M ranges
    # (AK: 65..65+N-1, CK: 65+N..65+2N-1; E2E uses 65+2N..65+3N-1).
    ck_ln_dyn = ak_ln_dyn.last.kernel
    unseen_rows = [m_base + 1 + i for i in range(unseen_count)]
    max_m = max(unseen_rows)
    big_x = torch.randn((max_m, 4096), device=device, dtype=torch.float32)
    big_y = torch.empty_like(big_x)
    big_m = torch.empty((max_m, 1), device=device, dtype=torch.float32)
    big_r = torch.empty((max_m, 1), device=device, dtype=torch.float32)

    compiled_during_unseen = []

    def _observer(k, _s, _b):
        compiled_during_unseen.append(k)

    bridge.set_observer(dev_idx, _observer)
    try:
        start_compiles = len(compiled_during_unseen)
        ak_unseen_calls = []
        for m in unseen_rows:
            ts = _ordered_ln_tensors(
                ak_ln_dyn.semantic,
                big_x[:m],
                w,
                b,
                big_y[:m],
                big_m[:m],
                big_r[:m],
            )
            ak_unseen_calls.append(lambda m=m, ts=ts: ak_ln_dyn((m,), *ts))
        ak_unseen_stats = _time_unseen_sweep(
            torch,
            device,
            ak_unseen_calls,
            nvtx_name="wrapper:ak:ln_welford_f32_dynamic_unseen"
            if cuda_profiler
            else None,
        )
        unseen_compiles_ak = len(compiled_during_unseen) - start_compiles

        unseen_rows_ck = [m_base + 1 + unseen_count + i for i in range(unseen_count)]
        max_m2 = max(unseen_rows_ck)
        big_x2 = torch.randn((max_m2, 4096), device=device, dtype=torch.float32)
        big_y2 = torch.empty_like(big_x2)
        big_m2 = torch.empty((max_m2, 1), device=device, dtype=torch.float32)
        big_r2 = torch.empty((max_m2, 1), device=device, dtype=torch.float32)
        start_compiles_ck = len(compiled_during_unseen)
        ck_unseen_calls = []
        for m in unseen_rows_ck:
            ts = _ordered_ln_tensors(
                ak_ln_dyn.semantic,
                big_x2[:m],
                w,
                b,
                big_y2[:m],
                big_m2[:m],
                big_r2[:m],
            )
            ck_unseen_calls.append(lambda m=m, ts=ts: ck_ln_dyn((m,), *ts))
        ck_unseen_stats = _time_unseen_sweep(
            torch,
            device,
            ck_unseen_calls,
            nvtx_name="wrapper:ck:ln_welford_f32_dynamic_unseen"
            if cuda_profiler
            else None,
        )
        unseen_compiles_ck = len(compiled_during_unseen) - start_compiles_ck
    finally:
        with bridge._OBSERVER_LOCK:
            observers = bridge._ADDED_OBSERVERS.get(dev_idx)
            if observers and _observer in observers:
                observers.remove(_observer)
    results["ln_welford_f32_dynamic_unseen"] = {
        "kernel_type": type(ck_ln_dyn).__name__,
        "autotuned_kernel": ak_unseen_stats,
        "inner_kernel": ck_unseen_stats,
        "ak_minus_ck_us": round(
            ak_unseen_stats["median_us"] - ck_unseen_stats["median_us"], 3
        ),
        "compiles_during_unseen_ak": unseen_compiles_ak,
        "compiles_during_unseen_ck": unseen_compiles_ck,
    }

    # 7. Ordinary runtime computation operand scalar (changing float64 scalar per call)
    # Under dynamic=True, Dynamo lifts Python float ``alpha`` as a runtime float64 scalar.
    c_scale, ak_scale = _compile_and_capture(
        torch,
        compile_backend,
        lambda a, b_, alpha: a * alpha + b_,
        (x, y, 0.125),
        device=device,
        dynamic=True,
    )
    scalar_decls = ak_scale.semantic.get("scalars") or ()
    float_slots = [i for i, s in enumerate(scalar_decls) if s["dtype"] == "float64"]
    if float_slots:
        # Capture the exact (scalars, tensors) ABI Inductor passes to ak_scale.
        captured_call = []
        orig_cls_call = type(ak_scale).__call__

        def spy_call(self_ak, sc, *ts):
            if self_ak is ak_scale and not captured_call:
                captured_call.append((tuple(sc), tuple(ts)))
            return orig_cls_call(self_ak, sc, *ts)

        type(ak_scale).__call__ = spy_call
        try:
            _ = c_scale(x, y, 0.125)
            torch.cuda.synchronize(device)
        finally:
            type(ak_scale).__call__ = orig_cls_call
        base_scalars, scale_tensors = captured_call[0]
        base_scalars = list(base_scalars)
        ck_sc = ak_scale.last.kernel
        fslot = float_slots[0]
        # Pre-build a bounded working set (64 distinct alpha values, well within
        # the 256-entry metadata cache) and warm every entry before timing both
        # ak and ck symmetrically so cold H2D metadata uploads never skew ak.
        scalar_tuples = []
        for i in range(64):
            sc = list(base_scalars)
            sc[fslot] = 0.001 * (i + 1)
            scalar_tuples.append(tuple(sc))
        for sc in scalar_tuples:
            ak_scale(sc, *scale_tensors)
        torch.cuda.synchronize(device)

        idx = [0]
        n_sc = len(scalar_tuples)

        def call_ak_alpha():
            sc = scalar_tuples[idx[0] % n_sc]
            idx[0] += 1
            ak_scale(sc, *scale_tensors)

        def call_ck_alpha():
            sc = scalar_tuples[idx[0] % n_sc]
            idx[0] += 1
            ck_sc(sc, *scale_tensors)

        ak_sc_stats = _time_rounds(
            torch,
            device,
            call_ak_alpha,
            rounds=rounds,
            launches=launches,
            nvtx_name="wrapper:ak:add_f32_operand_scalar" if cuda_profiler else None,
        )
        ck_sc_stats = _time_rounds(
            torch,
            device,
            call_ck_alpha,
            rounds=rounds,
            launches=launches,
            nvtx_name="wrapper:ck:add_f32_operand_scalar" if cuda_profiler else None,
        )
        results["add_f32_operand_scalar"] = {
            "kernel_type": type(ck_sc).__name__,
            "num_scalars": len(scalar_decls),
            "float_slots": float_slots,
            "distinct_scalars": n_sc,
            "autotuned_kernel": ak_sc_stats,
            "inner_kernel": ck_sc_stats,
            "ak_minus_ck_us": round(
                ak_sc_stats["median_us"] - ck_sc_stats["median_us"], 3
            ),
        }
    else:
        results["add_f32_operand_scalar"] = {
            "skipped": "no float64 scalar slot emitted"
        }

    return results


def _measure_e2e(
    torch,
    device,
    *,
    backend,
    rounds,
    launches,
    unseen_count,
    cuda_profiler=False,
    cprofile_case=None,
):
    m_base = 64
    x = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
    y = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
    w = torch.randn((4096,), device=device, dtype=torch.float32)
    b = torch.randn((4096,), device=device, dtype=torch.float32)

    # Separate code objects so Dynamo never aliases static and dynamic layer_norm.
    def ln_static_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    def ln_dynamic_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    torch._dynamo.reset()
    c_noop = torch.compile(lambda a: a, backend=backend)
    c_add = torch.compile(lambda a, b_: a + b_, backend=backend)
    c_sum = torch.compile(lambda a: a.sum(dim=-1), backend=backend)
    c_sm = torch.compile(lambda a: torch.softmax(a, dim=-1), backend=backend)
    c_ln = torch.compile(ln_static_fn, backend=backend)

    # Dynamic M layer_norm (compiled once with mark_dynamic on dim 0).
    x_dyn = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
    torch._dynamo.mark_dynamic(x_dyn, 0)
    c_ln_dyn = torch.compile(ln_dynamic_fn, backend=backend)
    _ = c_ln_dyn(x_dyn, w, b)
    torch.cuda.synchronize(device)

    static_cases = [
        ("noop", lambda: c_noop(x)),
        ("add_f32_static", lambda: c_add(x, y)),
        ("row_sum_f32_static", lambda: c_sum(x)),
        ("softmax_f32_static", lambda: c_sm(x)),
        ("ln_welford_f32_static", lambda: c_ln(x, w, b)),
        ("ln_welford_f32_dynamic_repeated", lambda: c_ln_dyn(x_dyn, w, b)),
    ]

    results = {}
    cprofile_text = None
    for name, fn in static_cases:
        results[name] = _time_rounds(
            torch,
            device,
            fn,
            rounds=rounds,
            launches=launches,
            nvtx_name=f"e2e:{name}" if cuda_profiler else None,
        )
        if cprofile_case == name:
            pr = cProfile.Profile()
            pr.enable()
            for _ in range(launches):
                fn()
            pr.disable()
            torch.cuda.synchronize(device)
            buf = io.StringIO()
            pstats.Stats(pr, stream=buf).sort_stats("cumtime").print_stats(25)
            cprofile_text = buf.getvalue()

    # Previously unseen dynamic M sweep strictly disjoint from wrapper unseen ranges.
    unseen_start = m_base + 1 + 2 * unseen_count
    unseen_rows = [unseen_start + i for i in range(unseen_count)]
    big_x = torch.randn((max(unseen_rows), 4096), device=device, dtype=torch.float32)
    views = [big_x[:m] for m in unseen_rows]
    unseen_calls = [lambda v=v: c_ln_dyn(v, w, b) for v in views]
    results["ln_welford_f32_dynamic_unseen"] = _time_unseen_sweep(
        torch,
        device,
        unseen_calls,
        nvtx_name="e2e:ln_welford_f32_dynamic_unseen" if cuda_profiler else None,
    )
    if cprofile_case == "ln_welford_f32_dynamic_unseen":
        unseen_rows2 = [unseen_start + unseen_count + i for i in range(unseen_count)]
        big_x2 = torch.randn(
            (max(unseen_rows2), 4096), device=device, dtype=torch.float32
        )
        views2 = [big_x2[:m] for m in unseen_rows2]
        pr = cProfile.Profile()
        pr.enable()
        for v in views2:
            c_ln_dyn(v, w, b)
        pr.disable()
        torch.cuda.synchronize(device)
        buf = io.StringIO()
        pstats.Stats(pr, stream=buf).sort_stats("cumtime").print_stats(25)
        cprofile_text = buf.getvalue()

    return results, cprofile_text


def _measure_threaded(torch, device, *, threads, rounds, launches):
    from cubecl_torch.inductor import compile_backend

    m_base = 64
    x = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
    y = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
    w = torch.randn((4096,), device=device, dtype=torch.float32)
    b = torch.randn((4096,), device=device, dtype=torch.float32)

    def ln_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    _, ak_add = _compile_and_capture(
        torch, compile_backend, lambda a, b_: a + b_, (x, y), device=device
    )
    _, ak_sum = _compile_and_capture(
        torch, compile_backend, lambda a: a.sum(dim=-1), (x,), device=device
    )
    _, ak_ln = _compile_and_capture(
        torch, compile_backend, ln_fn, (x, w, b), device=device
    )
    # Pre-warm single-threaded so selection settles before concurrent dispatch.
    out_add = torch.empty_like(x)
    ak_add((), x, y, out_add)
    out_sum = torch.empty((m_base,), device=device, dtype=torch.float32)
    ak_sum((), x, out_sum)
    out_y = torch.empty_like(x)
    out_m = torch.empty((m_base, 1), device=device, dtype=torch.float32)
    out_r = torch.empty((m_base, 1), device=device, dtype=torch.float32)
    ak_ln((), *_ordered_ln_tensors(ak_ln.semantic, x, w, b, out_y, out_m, out_r))
    torch.cuda.synchronize(device)

    def run_pool(make_thunk):
        barrier = threading.Barrier(threads)
        per_thread = [None] * threads
        round_starts = [[0] * threads for _ in range(rounds)]
        round_ends = [[0] * threads for _ in range(rounds)]
        errors = []

        def worker(tid):
            try:
                torch.cuda.set_device(device)
                stream = torch.cuda.Stream(device=device)
                with torch.cuda.stream(stream):
                    thunk = make_thunk(tid)
                    for _ in range(10):
                        thunk()
                    stream.synchronize()
                    vals = []
                    for r in range(rounds):
                        barrier.wait()
                        t0 = time.perf_counter_ns()
                        for _ in range(launches):
                            thunk()
                        t1 = time.perf_counter_ns()
                        round_starts[r][tid] = t0
                        round_ends[r][tid] = t1
                        stream.synchronize()
                        vals.append((t1 - t0) / launches / 1000.0)
                    per_thread[tid] = vals
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                barrier.abort()

        pool = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
        for t in pool:
            t.start()
        for t in pool:
            t.join()
        if errors:
            raise errors[0]
        flat = [v for vals in per_thread for v in vals]
        total_launches = threads * launches
        agg_us = []
        agg_lps = []
        for r in range(rounds):
            span_ns = max(round_ends[r]) - min(round_starts[r])
            agg_us.append(span_ns / total_launches / 1000.0)
            agg_lps.append(total_launches / (span_ns / 1e9))
        lps_med = statistics.median(agg_lps)
        if len(agg_lps) >= 4:
            q = statistics.quantiles(agg_lps, n=4)
            lps_iqr = [round(q[0], 1), round(q[2], 1)]
        else:
            lps_iqr = [round(min(agg_lps), 1), round(max(agg_lps), 1)]
        return {
            "threads": threads,
            "per_launch_wall": _summary(flat),
            "aggregate_us_per_launch": _summary(agg_us),
            "aggregate_launches_per_s": {
                "median": round(lps_med, 1),
                "min": round(min(agg_lps), 1),
                "max": round(max(agg_lps), 1),
                "iqr": lps_iqr,
                "rounds": len(agg_lps),
            },
        }

    def make_add(tid):
        lx = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
        ly = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
        lo = torch.empty_like(lx)
        return lambda: ak_add((), lx, ly, lo)

    def make_sum(tid):
        lx = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
        lo = torch.empty((m_base,), device=device, dtype=torch.float32)
        return lambda: ak_sum((), lx, lo)

    def make_ln(tid):
        lx = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
        lo = torch.empty_like(lx)
        lm = torch.empty((m_base, 1), device=device, dtype=torch.float32)
        lr = torch.empty((m_base, 1), device=device, dtype=torch.float32)
        ts = _ordered_ln_tensors(ak_ln.semantic, lx, w, b, lo, lm, lr)
        return lambda: ak_ln((), *ts)

    return {
        "add_f32_static": run_pool(make_add),
        "row_sum_f32_static": run_pool(make_sum),
        "ln_welford_f32_static": run_pool(make_ln),
    }


def _profile_unseen_dynamic(torch, device, *, unseen_count):
    """Phased breakdown of previously unseen dynamic geometry misses on
    ``ln_welford`` (distinguishing AutotunedKernel signature, contract
    validation, layout resolution, Rust candidate enumeration / ComposedBody
    re-parsing, qualification, and launch FFI)."""
    from cubecl_torch.compiler.plan import COMPOSED_REDUCE, PhysicalCandidate
    from cubecl_torch.inductor import compile_backend, legality
    from cubecl_torch.runtime import bridge, validation

    dev_idx = device.index
    m_base = 64
    x0 = torch.randn((m_base, 4096), device=device, dtype=torch.float32)
    w = torch.randn((4096,), device=device, dtype=torch.float32)
    b = torch.randn((4096,), device=device, dtype=torch.float32)

    def ln_unseen_profile_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    _, ak = _compile_and_capture(
        torch,
        compile_backend,
        ln_unseen_profile_fn,
        (x0, w, b),
        device=device,
        dynamic_dims=((0, 0),),
    )
    ck = ak.last.kernel
    torch.cuda.synchronize(device)

    # Disjoint unseen M range (above wrapper + e2e ranges).
    base_unseen = m_base + 1 + 4 * unseen_count
    unseen = [base_unseen + i for i in range(unseen_count)]
    max_m = max(unseen)
    big_x = torch.randn((max_m, 4096), device=device, dtype=torch.float32)
    big_y = torch.empty_like(big_x)
    big_m = torch.empty((max_m, 1), device=device, dtype=torch.float32)
    big_r = torch.empty((max_m, 1), device=device, dtype=torch.float32)

    phases = {
        "ak_signature": [],
        "ck_validate_bridge": [],
        "ck_composed_operand": [],
        "ck_validate_domain": [],
        "ck_json_dumps_layout": [],
        "ck_bridge_select_ffi": [],
        "ck_qualification": [],
        "ck_prepare_ffi": [],
        "ck_launch_ffi": [],
        "ck_total": [],
        "ak_plus_ck_total": [],
    }
    selected_cname = None
    for m in unseen:
        ts = _ordered_ln_tensors(
            ak.semantic, big_x[:m], w, b, big_y[:m], big_m[:m], big_r[:m]
        )
        scalars = (m,)

        t_ak0 = time.perf_counter_ns()
        t0 = t_ak0
        _ = legality.signature(
            ak.semantic,
            scalars,
            ts,
            column_template=ak._column_template,
            layouts=ak.layouts,
        )
        t1 = time.perf_counter_ns()
        phases["ak_signature"].append((t1 - t0) / 1000.0)

        t_ck0 = time.perf_counter_ns()
        packed, _, ptrs, span_bytes = ck.contract._validate_bridge(scalars, ts)
        t1 = time.perf_counter_ns()
        phases["ck_validate_bridge"].append((t1 - t_ck0) / 1000.0)

        t0 = time.perf_counter_ns()
        resolved_layout, reason = legality.composed_operand(
            ck._semantic, ck._raw_layouts, packed
        )
        if reason is not None:
            raise RuntimeError(reason)
        t1 = time.perf_counter_ns()
        phases["ck_composed_operand"].append((t1 - t0) / 1000.0)

        t0 = time.perf_counter_ns()
        err = validation.validate_composed_domain(ck._semantic, resolved_layout, packed)
        if err is not None:
            raise RuntimeError(err)
        t1 = time.perf_counter_ns()
        phases["ck_validate_domain"].append((t1 - t0) / 1000.0)

        t0 = time.perf_counter_ns()
        lay_json = json.dumps(resolved_layout, sort_keys=True, separators=(",", ":"))
        lay_bytes = lay_json.encode()
        t1 = time.perf_counter_ns()
        phases["ck_json_dumps_layout"].append((t1 - t0) / 1000.0)

        t0 = time.perf_counter_ns()
        selected_cname = bridge._composed_reduce_select_cached(
            dev_idx,
            ck._sem_json,
            lay_json,
            packed,
            sem_bytes=ck._sem_bytes,
            lay_bytes=lay_bytes,
        )
        t1 = time.perf_counter_ns()
        phases["ck_bridge_select_ffi"].append((t1 - t0) / 1000.0)

        t0 = time.perf_counter_ns()
        qual = legality.cubek_qualification_reason(
            PhysicalCandidate(COMPOSED_REDUCE, candidate=selected_cname),
            ck._semantic,
            packed,
        )
        if qual is not None:
            raise RuntimeError(qual)
        t1 = time.perf_counter_ns()
        phases["ck_qualification"].append((t1 - t0) / 1000.0)

        cand_bytes = selected_cname.encode()
        t0 = time.perf_counter_ns()
        hid = bridge._prepare_composed_reduce_raw(
            dev_idx,
            ck._sem_bytes,
            lay_bytes,
            cand_bytes,
            ptrs,
            span_bytes,
            packed,
            **ck._options,
        )
        t1 = time.perf_counter_ns()
        phases["ck_prepare_ffi"].append((t1 - t0) / 1000.0)

        t0 = time.perf_counter_ns()
        ok = bridge._launch_prepared_raw(
            dev_idx,
            hid,
            ts,
            ptrs,
            span_bytes,
            packed_scalars=packed,
        )
        if not ok:
            raise RuntimeError("unseen profile prepared handle stale")
        t1 = time.perf_counter_ns()
        bridge.release_prepared(dev_idx, hid)
        phases["ck_launch_ffi"].append((t1 - t0) / 1000.0)
        phases["ck_total"].append((t1 - t_ck0) / 1000.0)
        phases["ak_plus_ck_total"].append((t1 - t_ak0) / 1000.0)

    torch.cuda.synchronize(device)

    # Separate unseen M range launching directly via bridge_composed_reduce_launch
    # (without calling bridge_composed_reduce_candidates first) to separate
    # ComposedBody::new descriptor re-parsing from 20-candidate enumeration.
    direct_base = base_unseen + unseen_count
    half = max(1, unseen_count // 2)
    direct_rows = [direct_base + i for i in range(2 * half)]
    max_m2 = max(direct_rows)
    big_x2 = torch.randn((max_m2, 4096), device=device, dtype=torch.float32)
    big_y2 = torch.empty_like(big_x2)
    big_m2 = torch.empty((max_m2, 1), device=device, dtype=torch.float32)
    big_r2 = torch.empty((max_m2, 1), device=device, dtype=torch.float32)
    direct_rule = []
    direct_concrete = []
    concrete_bytes = selected_cname.encode()
    rule_bytes = b"cubek_rule"
    for i, m in enumerate(direct_rows):
        ts = _ordered_ln_tensors(
            ak.semantic, big_x2[:m], w, b, big_y2[:m], big_m2[:m], big_r2[:m]
        )
        packed, _, ptrs, span_bytes = ck.contract._validate_bridge((m,), ts)
        resolved_layout, _ = legality.composed_operand(
            ck._semantic, ck._raw_layouts, packed
        )
        lay_bytes = json.dumps(
            resolved_layout, sort_keys=True, separators=(",", ":")
        ).encode()
        use_rule = i % 2 == 0
        t0 = time.perf_counter_ns()
        bridge._composed_reduce_launch_validated(
            dev_idx,
            ck._sem_bytes,
            lay_bytes,
            rule_bytes if use_rule else concrete_bytes,
            ts,
            ptrs,
            span_bytes,
            packed,
            **ck._options,
        )
        t1 = time.perf_counter_ns()
        if use_rule:
            direct_rule.append((t1 - t0) / 1000.0)
        else:
            direct_concrete.append((t1 - t0) / 1000.0)
    torch.cuda.synchronize(device)

    out = {"distinct_shapes": unseen_count, "selected_candidate": selected_cname}
    for name, vals in phases.items():
        s = _summary(vals)
        s["mean_us"] = round(statistics.mean(vals), 3)
        out[name] = s
    for name, vals in (
        ("rust_direct_unseen_cubek_rule_no_enum", direct_rule),
        ("rust_direct_unseen_concrete_no_enum", direct_concrete),
    ):
        s = _summary(vals)
        s["mean_us"] = round(statistics.mean(vals), 3)
        out[name] = s
    return out


def _measure_triton_raw(torch, device, *, rounds, launches):
    """Measures matched direct Triton kernel launch latency (bypassing Dynamo
    and Inductor's Python call wrapper) on the exact same 64x4096 FP32 shapes."""
    import triton
    import triton.language as tl

    stream = torch.cuda.current_stream(device).cuda_stream
    x = torch.randn((64, 4096), device=device, dtype=torch.float32)
    y = torch.randn((64, 4096), device=device, dtype=torch.float32)
    out2d = torch.empty_like(x)
    out1d = torch.empty((64,), device=device, dtype=torch.float32)
    w = torch.randn((4096,), device=device, dtype=torch.float32)
    b = torch.randn((4096,), device=device, dtype=torch.float32)
    out_m = torch.empty((64,), device=device, dtype=torch.float32)
    out_r = torch.empty((64,), device=device, dtype=torch.float32)

    @triton.jit
    def _triton_add(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        tl.store(
            out_ptr + offs,
            tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask),
            mask=mask,
        )

    @triton.jit
    def _triton_row_sum(x_ptr, out_ptr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + pid * BLOCK + offs)
        tl.store(out_ptr + pid, tl.sum(vals, axis=0))

    @triton.jit
    def _triton_ln(x_ptr, w_ptr, b_ptr, y_ptr, m_ptr, r_ptr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        xv = tl.load(x_ptr + pid * BLOCK + offs)
        mean = tl.sum(xv, axis=0) / BLOCK
        diff = xv - mean
        var = tl.sum(diff * diff, axis=0) / BLOCK
        rstd = tl.rsqrt(var + 1e-5)
        wv = tl.load(w_ptr + offs)
        bv = tl.load(b_ptr + offs)
        tl.store(m_ptr + pid, mean)
        tl.store(r_ptr + pid, rstd)
        tl.store(y_ptr + pid * BLOCK + offs, diff * rstd * wv + bv)

    n = x.numel()
    add_grid = (triton.cdiv(n, 1024),)
    row_grid = (64,)

    # Compile and warm up to capture compiled Triton launcher handles directly.
    add_compiled = _triton_add[add_grid](x, y, out2d, n, BLOCK=1024)
    sum_compiled = _triton_row_sum[row_grid](x, out1d, BLOCK=4096)
    ln_compiled = _triton_ln[row_grid](x, w, b, out2d, out_m, out_r, BLOCK=4096)
    torch.cuda.synchronize(device)

    cases = [
        ("aten_add_out", lambda: torch.add(x, y, out=out2d)),
        ("triton_jit_add", lambda: _triton_add[add_grid](x, y, out2d, n, BLOCK=1024)),
        ("triton_jit_row_sum", lambda: _triton_row_sum[row_grid](x, out1d, BLOCK=4096)),
        (
            "triton_jit_ln",
            lambda: _triton_ln[row_grid](x, w, b, out2d, out_m, out_r, BLOCK=4096),
        ),
    ]

    # Also time Triton 3.x's lowest-level compiled C launcher (`CompiledKernel.run`),
    # bypassing Python `@triton.jit` argument specialization and cache lookup.
    def _triton_c_launcher(ck, gx, *kargs):
        ck._init_handles()
        run_fn = ck.run
        fn_handle = ck.function
        packed_meta = ck.packed_metadata
        return lambda: run_fn(
            gx, 1, 1, stream, fn_handle, packed_meta, None, None, None, *kargs
        )

    if hasattr(add_compiled, "run") and hasattr(add_compiled, "packed_metadata"):
        cases.append(
            (
                "triton_compiled_add",
                _triton_c_launcher(add_compiled, add_grid[0], x, y, out2d, n),
            )
        )
    if hasattr(sum_compiled, "run") and hasattr(sum_compiled, "packed_metadata"):
        cases.append(
            (
                "triton_compiled_row_sum",
                _triton_c_launcher(sum_compiled, 64, x, out1d),
            )
        )
    if hasattr(ln_compiled, "run") and hasattr(ln_compiled, "packed_metadata"):
        cases.append(
            (
                "triton_compiled_ln",
                _triton_c_launcher(ln_compiled, 64, x, w, b, out2d, out_m, out_r),
            )
        )
    out = {}
    for name, fn in cases:
        fn()
        torch.cuda.synchronize(device)
        out[name] = _time_rounds(torch, device, fn, rounds=rounds, launches=launches)
    return out


def _run_triton_subprocess(device_name, *, rounds, launches, unseen_count, triton_py):
    """Runs the matched Inductor+Triton E2E suite in the Triton venv."""
    with tempfile.NamedTemporaryFile(
        prefix="triton-dispatch-", suffix=".json", delete=False
    ) as tmp:
        out_path = Path(tmp.name)
    try:
        cmd = [
            triton_py,
            "-m",
            "cubecl_torch.testing.harnesses.dispatch_benchmark",
            "--mode",
            "triton",
            "--device",
            device_name,
            "--rounds",
            str(rounds),
            "--launches",
            str(launches),
            "--unseen-count",
            str(unseen_count),
            "--out",
            str(out_path),
        ]
        env = dict(os.environ)
        env.pop("PYTHON_GIL", None)
        existing_pp = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{REPO}{os.pathsep}{existing_pp}" if existing_pp else str(REPO)
        )
        proc = subprocess.run(
            cmd,
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"triton subprocess exited {proc.returncode}:\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(out_path.read_text())
    finally:
        out_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reproducible warm-dispatch benchmark across raw FFI, wrapper, and E2E layers."
    )
    parser.add_argument(
        "--device",
        default="3080",
        help="GPU name substring (e.g. '3080', '3090') or 'cuda:N'",
    )
    parser.add_argument(
        "--mode",
        choices=("cubecl", "triton"),
        default="cubecl",
        help="Backend mode to benchmark in this process.",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        choices=ALL_LAYERS,
        default=list(ALL_LAYERS),
        help="Which layers to run in cubecl mode.",
    )
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--launches", type=int, default=200)
    parser.add_argument("--unseen-count", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--with-triton",
        action="store_true",
        help="Also run matched Inductor+Triton E2E baseline via --triton-python.",
    )
    parser.add_argument("--triton-python", default=DEFAULT_TRITON_PYTHON)
    parser.add_argument(
        "--cuda-profiler",
        action="store_true",
        help="Bracket timed layers with cudaProfilerStart/Stop and NVTX ranges for nsys.",
    )
    parser.add_argument(
        "--cprofile",
        choices=E2E_WORKLOADS,
        default=None,
        help="Capture cProfile cumtime table for one E2E workload.",
    )
    parser.add_argument(
        "--profile-unseen",
        action="store_true",
        help="Run a phased micro-breakdown of previously unseen dynamic geometry misses.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print planned benchmark matrix without touching GPU.",
    )
    parser.add_argument("--out", help="Write JSON results to this file.")
    args = parser.parse_args(argv)

    for flag, val in (
        ("--rounds", args.rounds),
        ("--launches", args.launches),
        ("--unseen-count", args.unseen_count),
        ("--threads", args.threads),
    ):
        if val <= 0:
            parser.error(f"{flag} must be positive, got {val}")

    if args.dry_run:
        plan = {
            "dry_run": True,
            "mode": args.mode,
            "device_selector": args.device,
            "layers": ["e2e"] if args.mode == "triton" else list(args.layers),
            "rounds": args.rounds,
            "launches": args.launches,
            "unseen_count": args.unseen_count,
            "threads": args.threads,
            "with_triton": args.with_triton,
            "profile_unseen": args.profile_unseen,
            "workloads": {
                "raw_ffi": list(RAW_FFI_WORKLOADS),
                "wrapper": list(WRAPPER_WORKLOADS),
                "e2e": list(E2E_WORKLOADS),
            },
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.mode == "cubecl":
        from cubecl_torch.inductor import compile_backend, install

        install()
        backend = compile_backend
    else:
        backend = "inductor"

    import torch

    dev_idx = _resolve_device_index(torch, args.device)
    device = torch.device("cuda", dev_idx)
    torch.cuda.set_device(device)
    device_name = torch.cuda.get_device_name(device)
    _clock_warmup(torch, device)

    gil_before = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    result = {
        "schema": "warm-dispatch-benchmark-v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_head": _git_head(),
        "git_dirty": _git_dirty(),
        "mode": args.mode,
        "device": device_name,
        "device_index": dev_idx,
        "python": sys.version.split()[0],
        "gil_enabled_before": gil_before,
        "gil_enabled": gil_before,
        "torch": torch.__version__,
        "config": {
            "rounds": args.rounds,
            "launches": args.launches,
            "unseen_count": args.unseen_count,
            "threads": args.threads,
        },
        "layers": {},
    }

    if args.cuda_profiler:
        torch.cuda.cudart().cudaProfilerStart()

    try:
        if args.mode == "cubecl":
            if "raw_ffi" in args.layers:
                result["layers"]["raw_ffi"] = _measure_raw_ffi(
                    torch,
                    device,
                    rounds=args.rounds,
                    launches=args.launches,
                    cuda_profiler=args.cuda_profiler,
                )
            if "wrapper" in args.layers:
                result["layers"]["wrapper"] = _measure_wrapper(
                    torch,
                    device,
                    rounds=args.rounds,
                    launches=args.launches,
                    unseen_count=args.unseen_count,
                    cuda_profiler=args.cuda_profiler,
                )
            if "e2e" in args.layers:
                e2e_res, cprof = _measure_e2e(
                    torch,
                    device,
                    backend=backend,
                    rounds=args.rounds,
                    launches=args.launches,
                    unseen_count=args.unseen_count,
                    cuda_profiler=args.cuda_profiler,
                    cprofile_case=args.cprofile,
                )
                result["layers"]["e2e"] = e2e_res
                if cprof is not None:
                    result["cprofile"] = cprof
            if "threaded" in args.layers:
                result["layers"]["threaded"] = _measure_threaded(
                    torch,
                    device,
                    threads=args.threads,
                    rounds=args.rounds,
                    launches=args.launches,
                )
            if args.profile_unseen:
                result["unseen_dynamic_profile"] = _profile_unseen_dynamic(
                    torch,
                    device,
                    unseen_count=args.unseen_count,
                )
        else:
            result["layers"]["raw_ffi"] = _measure_triton_raw(
                torch,
                device,
                rounds=args.rounds,
                launches=args.launches,
            )
            e2e_res, cprof = _measure_e2e(
                torch,
                device,
                backend=backend,
                rounds=args.rounds,
                launches=args.launches,
                unseen_count=args.unseen_count,
                cuda_profiler=args.cuda_profiler,
                cprofile_case=args.cprofile,
            )
            result["layers"]["e2e"] = e2e_res
            if cprof is not None:
                result["cprofile"] = cprof
    finally:
        if args.cuda_profiler:
            torch.cuda.cudart().cudaProfilerStop()

    # Sample GIL state *after* compilation and launches so Triton's libtriton
    # import (which re-enables the GIL) and CubeCL's GIL-free guarantee are
    # recorded accurately.
    result["gil_enabled"] = (
        sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    )

    if args.mode == "cubecl" and args.with_triton:
        triton_res = _run_triton_subprocess(
            device_name,
            rounds=args.rounds,
            launches=args.launches,
            unseen_count=args.unseen_count,
            triton_py=args.triton_python,
        )
        result["triton"] = triton_res
        if "e2e" in result["layers"] and "e2e" in triton_res.get("layers", {}):
            ratios = {}
            for name, c_stats in result["layers"]["e2e"].items():
                t_stats = triton_res["layers"]["e2e"].get(name)
                if t_stats and t_stats["median_us"] > 0:
                    ratios[name] = {
                        "cubecl_us": c_stats["median_us"],
                        "triton_us": t_stats["median_us"],
                        "ratio": round(c_stats["median_us"] / t_stats["median_us"], 3),
                        "gap_us": round(c_stats["median_us"] - t_stats["median_us"], 3),
                    }
            result["vs_triton_e2e"] = ratios

    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
