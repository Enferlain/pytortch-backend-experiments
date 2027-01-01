"""Tests for Group 5 of warm-runtime-dispatch:
- Bounded per-device Rust bridge prepared handle table (`MAX_PREPARED_HANDLES = 1024`),
  monotonic non-reused IDs, FIFO eviction, and explicit release.
- Pre-enqueue `STALE_HANDLE_ERROR` refusal and single transparent retry in
  `BridgedKernel`, `FusedKernel`, and `ComposedKernel`.
- Recorded Welford LayerNorm, Softmax, fused reduction, and plain `sum_rows`
  prepared execution matching PyTorch eager / unprepared bridge.
- Multi-class pointer alignment transitions (16/8/4 bytes) and pre-enqueue ABI
  refusal when a misaligned pointer is passed to a vectorized prepared handle.
- Dynamic realization transitions (`M = 1` vs `M > 1`, varying `M` sweeps) with
  CubeK-owned candidate selection and bounded Python caches (cap 256).
- CUDA graph capture followed by prepared-handle eviction/release and exact replay.
- Cross-stream workspace lifetime under GPU memory pressure.
- Concurrent eviction during active launches and free-threaded 3.14t stress
  across repeated + unseen dynamic shapes.
"""

import concurrent.futures
import functools
import gc
import subprocess
import sys
import threading

import pytest
import torch

from cubecl_torch import inductor
from cubecl_torch.inductor import bridged, compile_backend, overlay
from cubecl_torch.runtime import bridge

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _needs_inductor_overlay(fn):
    """Runs ``fn`` in-process when the Inductor overlay can be installed, or in
    a fresh subprocess if another test in the same pytest worker already
    imported unpatched ``torch._inductor``."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if overlay._INSTALLED is None and any(
            n == "torch._inductor" or n.startswith("torch._inductor.")
            for n in sys.modules
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", f"{__file__}::{fn.__name__}"],
                check=False,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, (
                f"isolated subprocess failed for {fn.__name__}:\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
            return None
        return fn(*args, **kwargs)

    return wrapper


def _compile_capture(fn, example_args, *, dynamic=False, dynamic_dims=()):
    inductor.install()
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
        for arg_idx, dim in dynamic_dims:
            args_for_compile[arg_idx] = args_for_compile[arg_idx].clone()
            torch._dynamo.mark_dynamic(args_for_compile[arg_idx], dim)
        compiled = torch.compile(fn, backend=compile_backend, dynamic=dynamic)
        out = compiled(*args_for_compile)
        torch.cuda.synchronize()
        aks = []
        for mod in captured_mods:
            for name in sorted(dir(mod)):
                if name.startswith("cubecl_kernel_"):
                    aks.append(getattr(mod, name))
        return compiled, aks, out
    finally:
        codecache.PyCodeCache.load_by_key_path = orig_descriptor


@_needs_inductor_overlay
def test_prepared_welford_and_sum_rows_compile_once_and_release_on_clear():
    device = torch.device("cuda:0")
    dev_idx = 0
    x = torch.randn((32, 1024), device=device, dtype=torch.float32)
    w = torch.randn((1024,), device=device, dtype=torch.float32)
    b = torch.randn((1024,), device=device, dtype=torch.float32)

    def ln_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    compiled_ln, aks, out0 = _compile_capture(ln_fn, (x, w, b))
    ref0 = ln_fn(x, w, b)
    torch.testing.assert_close(out0, ref0, rtol=1e-4, atol=1e-5)

    ck = next(
        ak.last.kernel
        for ak in aks
        if isinstance(ak.last.kernel, bridged.ComposedKernel)
    )
    assert len(ck._prepared_handles) == 1
    count_after_first = bridge.prepared_count(dev_idx)

    # Repeated launches with fresh tensors reuse the single prepared handle without compiling.
    compiles = []

    def observer(k, _s, _b):
        compiles.append(k)

    bridge.set_observer(dev_idx, observer)
    try:
        for _ in range(5):
            x2 = torch.randn((32, 1024), device=device, dtype=torch.float32)
            got = compiled_ln(x2, w, b)
            torch.testing.assert_close(got, ln_fn(x2, w, b), rtol=1e-4, atol=1e-5)
        assert len(ck._prepared_handles) == 1
        assert bridge.prepared_count(dev_idx) == count_after_first
        assert compiles == [], f"warm prepared launches must not recompile: {compiles}"
    finally:
        if observer in bridge._ADDED_OBSERVERS.get(dev_idx, ()):
            bridge._ADDED_OBSERVERS[dev_idx].remove(observer)

    # Explicit clear releases handle from Rust table cleanly.
    ck._prepared_handles.clear()
    assert len(ck._prepared_handles) == 0
    assert bridge.prepared_count(dev_idx) == count_after_first - 1

    # Next call re-prepares transparently and matches eager.
    x3 = torch.randn((32, 1024), device=device, dtype=torch.float32)
    torch.testing.assert_close(
        compiled_ln(x3, w, b), ln_fn(x3, w, b), rtol=1e-4, atol=1e-5
    )
    assert len(ck._prepared_handles) == 1

    # Plain sum_rows via BridgedKernel also uses prepared handles.
    def sum_fn(inp):
        return inp.sum(dim=-1)

    compiled_sum, sum_aks, s0 = _compile_capture(sum_fn, (x,))
    torch.testing.assert_close(s0, sum_fn(x), rtol=1e-4, atol=1e-4)
    bk = next(
        ak.last.kernel
        for ak in sum_aks
        if type(ak.last.kernel) is bridged.BridgedKernel
    )
    assert len(bk._prepared_handles) == 1
    x4 = torch.randn((32, 1024), device=device, dtype=torch.float32)
    torch.testing.assert_close(compiled_sum(x4), sum_fn(x4), rtol=1e-4, atol=1e-4)
    assert len(bk._prepared_handles) == 1

    ck._prepared_handles.clear()
    bk._prepared_handles.clear()


@_needs_inductor_overlay
def test_prepared_fused_reduce_matches_unprepared_and_retries_stale_handle():
    device = torch.device("cuda:0")
    dev_idx = 0
    x = torch.randn((16, 1024), device=device, dtype=torch.float32)

    def fused_fn(inp):
        return (inp * inp).sum(dim=-1) * 0.5

    compiled, aks, out0 = _compile_capture(fused_fn, (x,))
    torch.testing.assert_close(out0, fused_fn(x), rtol=1e-4, atol=1e-4)

    # Locate whichever bridged kernel executed (FusedKernel or ComposedKernel).
    bk = next(
        ak.last.kernel
        for ak in aks
        if isinstance(
            ak.last.kernel,
            (bridged.FusedKernel, bridged.ComposedKernel, bridged.BridgedKernel),
        )
    )
    assert len(bk._prepared_handles) == 1
    key, (old_hid, _meta) = next(iter(bk._prepared_handles._snap.items()))

    # Evict handle on Rust side while Python cache still holds old_hid.
    bridge.release_prepared(dev_idx, old_hid)
    before_launches = bridge.launch_count()

    x2 = torch.randn((16, 1024), device=device, dtype=torch.float32)
    got = compiled(x2)
    torch.testing.assert_close(got, fused_fn(x2), rtol=1e-4, atol=1e-4)

    # Exactly one launch succeeded (pre-enqueue stale handle never double-executed).
    assert bridge.launch_count() - before_launches == 1
    new_hid, _ = bk._prepared_handles.get(key)
    assert new_hid > old_hid
    bk._prepared_handles.clear()


def test_prepared_table_bounded_eviction_and_stale_handle_pre_enqueue():
    device = torch.device("cuda:0")
    dev_idx = 0
    x = torch.randn((4, 64), device=device, dtype=torch.float32)
    y = torch.empty((4, 1), device=device, dtype=torch.float32)
    info = bridge.reduce_candidates(
        dev_idx, (4, 64), (64, 1), (4, 1), (1, 1), 1, torch.float32
    )
    cand = next(
        c["name"]
        for c in info["candidates"]
        if c["applicable"] and not c["is_atomic"] and not c["requires_workspace"]
    )

    handles = []
    try:
        # Prepare more than MAX_PREPARED_HANDLES (1024) entries on dev_idx.
        for _ in range(1040):
            _, hid, _, _ = bridge.prepare_reduce(x, y, 1, cand, static_sizes=True)
            handles.append(hid)
        assert bridge.prepared_count(dev_idx) <= 1024
        # Monotonic strictly increasing handle IDs.
        assert all(handles[i] < handles[i + 1] for i in range(len(handles) - 1))

        # Earliest handle was evicted by FIFO; pre-enqueue check returns False
        # without incrementing launch_count.
        before = bridge.launch_count()
        ok = bridge._launch_prepared_raw(
            dev_idx,
            handles[0],
            (x, y),
            (x.data_ptr(), y.data_ptr()),
            (x.numel() * 4, y.numel() * 4),
        )
        assert ok is False
        assert bridge.launch_count() == before

        # Most recent handle is live and produces exact output.
        ok = bridge._launch_prepared_raw(
            dev_idx,
            handles[-1],
            (x, y),
            (x.data_ptr(), y.data_ptr()),
            (x.numel() * 4, y.numel() * 4),
        )
        assert ok is True
        assert bridge.launch_count() == before + 1
        torch.testing.assert_close(y.squeeze(-1), x.sum(dim=-1), rtol=1e-5, atol=1e-5)
    finally:
        for hid in handles:
            bridge.release_prepared(dev_idx, hid)


@_needs_inductor_overlay
def test_prepared_composed_alignment_transitions_and_abi_refusal():
    device = torch.device("cuda:0")
    dev_idx = 0

    def softmax_fn(inp):
        return torch.softmax(inp, dim=-1)

    base = torch.randn((16, 260), device=device, dtype=torch.float32)
    x16 = base[:, :256].contiguous()
    assert x16.data_ptr() % 16 == 0

    compiled, aks, out16 = _compile_capture(softmax_fn, (x16,))
    torch.testing.assert_close(out16, softmax_fn(x16), rtol=1e-4, atol=1e-5)

    ck = next(
        ak.last.kernel
        for ak in aks
        if isinstance(ak.last.kernel, bridged.ComposedKernel)
    )
    assert len(ck._prepared_handles) == 1
    hid16, _ = next(iter(ck._prepared_handles._snap.values()))

    # 8-byte aligned view (offset by 2 float32 elements = 8 bytes) and
    # 4-byte aligned view (offset by 1 float32 element = 4 bytes).
    flat = torch.randn((16 * 256 + 4,), device=device, dtype=torch.float32)
    x8 = flat[2 : 2 + 16 * 256].view(16, 256)
    x4 = flat[1 : 1 + 16 * 256].view(16, 256)
    assert x8.data_ptr() % 16 == 8
    assert x4.data_ptr() % 8 == 4

    torch.testing.assert_close(compiled(x8), softmax_fn(x8), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(compiled(x4), softmax_fn(x4), rtol=1e-4, atol=1e-5)

    # Directly invoke the same ComposedKernel with 8-byte and 4-byte aligned inputs:
    # distinct alignment classes must map to distinct prepared handles inside `ck`.
    out8 = torch.empty_like(x16)
    out4 = torch.empty_like(x16)
    ck((), x8, out8)
    ck((), x4, out4)
    torch.testing.assert_close(out8, softmax_fn(x8), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out4, softmax_fn(x4), rtol=1e-4, atol=1e-5)
    assert len(ck._prepared_handles) == 3

    # Direct FFI ABI check: passing a 4-byte aligned pointer into the 16-byte
    # vec4 prepared handle must raise BridgeError (NOT stale-handle retry).
    out_buf = torch.empty_like(x16)
    with pytest.raises(bridge.BridgeError, match="alignment"):
        bridge._launch_prepared_raw(
            dev_idx,
            hid16,
            (x4, out_buf),
            (x4.data_ptr(), out_buf.data_ptr()),
            (x4.numel() * 4, out_buf.numel() * 4),
        )
    ck._prepared_handles.clear()

    # Also cover 2-byte alignment transitions on float16 (16 / 8 / 4 / 2 bytes).
    x16_h = torch.randn((16, 256), device=device, dtype=torch.float16)
    _compiled_h, aks_h, out_h0 = _compile_capture(softmax_fn, (x16_h,))
    torch.testing.assert_close(out_h0, softmax_fn(x16_h), rtol=1e-2, atol=1e-2)
    ck_h = next(
        ak.last.kernel
        for ak in aks_h
        if isinstance(ak.last.kernel, bridged.ComposedKernel)
    )
    flat_h = torch.randn((16 * 256 + 8,), device=device, dtype=torch.float16)
    xh8 = flat_h[4 : 4 + 16 * 256].view(16, 256)
    xh4 = flat_h[2 : 2 + 16 * 256].view(16, 256)
    xh2 = flat_h[1 : 1 + 16 * 256].view(16, 256)
    assert xh8.data_ptr() % 16 == 8
    assert xh4.data_ptr() % 8 == 4
    assert xh2.data_ptr() % 4 == 2
    for xh in (xh8, xh4, xh2):
        out_h = torch.empty_like(x16_h)
        ck_h((), xh, out_h)
        torch.testing.assert_close(out_h, softmax_fn(xh), rtol=1e-2, atol=1e-2)
    assert len(ck_h._prepared_handles) == 4
    ck_h._prepared_handles.clear()


@_needs_inductor_overlay
def test_prepared_dynamic_welford_realization_transitions_and_cache_bound():
    device = torch.device("cuda:0")
    w = torch.randn((1024,), device=device, dtype=torch.float32)
    b = torch.randn((1024,), device=device, dtype=torch.float32)

    def ln_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    x_init = torch.randn((16, 1024), device=device, dtype=torch.float32)
    compiled, aks, out0 = _compile_capture(
        ln_fn, (x_init, w, b), dynamic_dims=((0, 0),)
    )
    torch.testing.assert_close(out0, ln_fn(x_init, w, b), rtol=1e-4, atol=1e-5)

    ck = next(
        ak.last.kernel
        for ak in aks
        if isinstance(ak.last.kernel, bridged.ComposedKernel)
    )

    # Exercise M = 1 (has_outer_rows=False), M = 2..128 (has_outer_rows=True),
    # and > MAX_BRIDGED_CACHE (256) distinct dynamic rows to verify bounded eviction.
    for m in (1, 2, 7, 33, 64, 128):
        xm = torch.randn((m, 1024), device=device, dtype=torch.float32)
        got = compiled(xm, w, b)
        torch.testing.assert_close(got, ln_fn(xm, w, b), rtol=1e-4, atol=1e-5)

    # Sweep 270 distinct M values (> 256 cap) and confirm cache stays bounded <= 256.
    for m in range(10, 280):
        xm = torch.empty((m, 1024), device=device, dtype=torch.float32).fill_(0.25)
        compiled(xm, w, b)
    assert len(ck._prepared_handles) <= bridged.MAX_BRIDGED_CACHE
    assert len(ck._dynamic_layouts) <= bridged.MAX_BRIDGED_CACHE
    ck._prepared_handles.clear()


@_needs_inductor_overlay
def test_prepared_cuda_graph_capture_survives_handle_eviction_and_release():
    device = torch.device("cuda:0")
    dev_idx = 0
    w = torch.randn((1024,), device=device, dtype=torch.float32)
    b = torch.randn((1024,), device=device, dtype=torch.float32)
    static_x = torch.randn((32, 1024), device=device, dtype=torch.float32)

    def ln_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    compiled, aks, _ = _compile_capture(ln_fn, (static_x, w, b))
    ck = next(
        ak.last.kernel
        for ak in aks
        if isinstance(ak.last.kernel, bridged.ComposedKernel)
    )

    # Warm up on a side stream before CUDA graph capture.
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = compiled(static_x, w, b)
    torch.cuda.current_stream(device).wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        static_out = compiled(static_x, w, b)

    # Evict and release EVERY prepared handle from both Python and Rust BEFORE replay!
    hids = [entry[0] for entry in ck._prepared_handles._snap.values()]
    ck._prepared_handles.clear()
    for hid in hids:
        bridge.release_prepared(dev_idx, hid)
    gc.collect()

    # Replay captured graph multiple times with new inputs; must match eager exactly.
    for step in range(3):
        fresh = torch.randn((32, 1024), device=device, dtype=torch.float32) * (
            step + 1.5
        )
        static_x.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(static_out, ln_fn(fresh, w, b), rtol=1e-4, atol=1e-5)


def test_prepared_cross_stream_workspace_lifetime_under_memory_pressure():
    device = torch.device("cuda:0")
    dev_idx = 0
    shape = (4, 65536)
    x0 = torch.randn(shape, device=device, dtype=torch.float32)
    y0 = torch.empty((4, 1), device=device, dtype=torch.float32)

    info = bridge.reduce_candidates(
        dev_idx, shape, (shape[1], 1), (4, 1), (1, 1), 1, torch.float32
    )
    ws_cand = next(
        (
            c["name"]
            for c in info["candidates"]
            if c["applicable"] and c["requires_workspace"] and not c["is_atomic"]
        ),
        None,
    )
    assert ws_cand is not None, (
        "expected a workspace-requiring non-atomic reduce candidate for (4, 65536)"
    )

    _, hid, req_ws, ws_bytes = bridge.prepare_reduce(
        x0, y0, 1, ws_cand, static_sizes=False
    )
    assert req_ws and ws_bytes is not None

    s1 = torch.cuda.Stream(device=device)
    s2 = torch.cuda.Stream(device=device)
    try:
        pairs = []
        for i in range(12):
            stream = s1 if i % 2 == 0 else s2
            with torch.cuda.stream(stream):
                xi = torch.randn(shape, device=device, dtype=torch.float32)
                yi = torch.empty((4, 1), device=device, dtype=torch.float32)
                ok = bridge._launch_prepared_raw(
                    dev_idx,
                    hid,
                    (xi, yi),
                    (xi.data_ptr(), yi.data_ptr()),
                    (xi.numel() * 4, yi.numel() * 4),
                    req_ws=True,
                    ws_bytes=ws_bytes,
                )
                assert ok is True
                # Apply allocator pressure on the other stream immediately.
                junk = torch.empty((2 * 1024 * 1024,), device=device, dtype=torch.uint8)
                junk.fill_(0xA5)
                del junk
                pairs.append((xi, yi))
        torch.cuda.synchronize(device)
        for xi, yi in pairs:
            torch.testing.assert_close(
                yi.squeeze(-1), xi.sum(dim=-1), rtol=1e-4, atol=1e-3
            )
    finally:
        bridge.release_prepared(dev_idx, hid)


@_needs_inductor_overlay
def test_prepared_concurrent_eviction_and_unseen_dynamic_stress():
    device = torch.device("cuda:0")
    dev_idx = 0
    w = torch.randn((512,), device=device, dtype=torch.float32)
    b = torch.randn((512,), device=device, dtype=torch.float32)

    def ln_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    x_init = torch.randn((16, 512), device=device, dtype=torch.float32)
    compiled, aks, _ = _compile_capture(ln_fn, (x_init, w, b), dynamic_dims=((0, 0),))
    ck = next(
        ak.last.kernel
        for ak in aks
        if isinstance(ak.last.kernel, bridged.ComposedKernel)
    )

    n_workers = 4
    barrier = threading.Barrier(n_workers + 1)

    def worker(tid):
        stream = torch.cuda.Stream(device=device)
        barrier.wait()
        with torch.cuda.stream(stream):
            for step in range(25):
                # Mix repeated (16) and unseen dynamic row counts per worker.
                m = 16 if step % 2 == 0 else (20 + tid * 17 + step)
                xm = torch.randn((m, 512), device=device, dtype=torch.float32)
                got = compiled(xm, w, b)
                if step % 5 == 0:
                    ref = ln_fn(xm, w, b)
                    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
        stream.synchronize()

    def evictor():
        barrier.wait()
        for _ in range(40):
            snap = list(ck._prepared_handles._snap.values())
            for hid, _ in snap[:2]:
                bridge.release_prepared(dev_idx, hid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers + 1) as pool:
        futs = [pool.submit(worker, i) for i in range(n_workers)]
        futs.append(pool.submit(evictor))
        for fut in futs:
            fut.result()

    assert len(ck._prepared_handles) <= bridged.MAX_BRIDGED_CACHE
    assert bridge.prepared_count(dev_idx) <= 1024
    ck._prepared_handles.clear()


def test_prepared_handle_cache_invalidation_and_fifo_bound_unit(monkeypatch):
    """Regression test for tombstone desync: invalidate + re-put + eviction
    must keep cache strictly <= maxsize and never evict a live re-inserted key."""
    released = []
    monkeypatch.setattr(
        bridge, "release_prepared", lambda _dev, hid: released.append(hid)
    )
    cache = bridge._PreparedHandleCache(device=0, maxsize=4)
    cache.put("k0", 10)
    cache.put("k1", 11)
    cache.put("k2", 12)
    cache.put("k3", 13)
    assert len(cache) == 4

    # Invalidate k0 and re-insert with fresh handle 20 (moves k0 to newest).
    cache.invalidate("k0", 10)
    assert cache.get("k0") is None
    cache.put("k0", 20)
    assert len(cache) == 4

    # Invalidate k1 without re-inserting, then insert 4 new keys:
    # len(cache) must NEVER exceed maxsize=4, and k0 (handle 20) must survive until its FIFO turn.
    cache.invalidate("k1", 11)
    cache.put("k4", 21)
    assert len(cache) == 4
    assert cache.get("k0") == (20, None)
    cache.put("k5", 22)
    assert len(cache) == 4
    assert cache.get("k2") is None
    assert 12 in released
    assert cache.get("k0") == (20, None)
    assert 20 not in released

    # Replacing an existing key with a new handle releases the superseded handle.
    cache.put("k0", 30)
    assert cache.get("k0") == (30, None)
    assert 20 in released
    assert len(cache) == 4

    # put_if_absent keeps the existing live handle and releases the losing duplicate.
    assert cache.put_if_absent("k0", 40, "new") == (30, None)
    assert cache.get("k0") == (30, None)
    assert 40 in released
    assert 30 not in released
    assert len(cache) == 4


@_needs_inductor_overlay
def test_prepared_fused_column_and_bridged_stale_retry_and_no_retry_on_error(
    monkeypatch,
):
    """Exercises FusedKernel (strided column reduction), BridgedKernel stale-handle
    retry, changing ordinary operand scalar without re-preparing, and confirms
    non-stale BridgeError (code=1) is never retried."""
    device = torch.device("cuda:0")
    dev_idx = 0

    # 1. Explicit BridgedKernel stale-handle retry.
    x = torch.randn((32, 1024), device=device, dtype=torch.float32)

    def sum_fn(inp):
        return inp.sum(dim=-1)

    compiled_sum, sum_aks, out0 = _compile_capture(sum_fn, (x,))
    torch.testing.assert_close(out0, sum_fn(x), rtol=1e-4, atol=1e-4)
    bk = next(
        ak.last.kernel
        for ak in sum_aks
        if type(ak.last.kernel) is bridged.BridgedKernel
    )
    key, (old_hid, _) = next(iter(bk._prepared_handles._snap.items()))
    bridge.release_prepared(dev_idx, old_hid)
    before = bridge.launch_count()
    x2 = torch.randn((32, 1024), device=device, dtype=torch.float32)
    torch.testing.assert_close(compiled_sum(x2), sum_fn(x2), rtol=1e-4, atol=1e-4)
    assert bridge.launch_count() - before == 1
    assert bk._prepared_handles.get(key)[0] > old_hid

    # 2. Explicit FusedKernel path (strided column reduction: dim=0).
    xc = torch.randn((128, 64), device=device, dtype=torch.float32)

    def col_fused_fn(inp):
        return (inp * inp).sum(dim=0) + 1.0

    compiled_col, col_aks, cout0 = _compile_capture(col_fused_fn, (xc,))
    torch.testing.assert_close(cout0, col_fused_fn(xc), rtol=1e-4, atol=1e-4)
    fk = next(
        (
            ak.last.kernel
            for ak in col_aks
            if isinstance(ak.last.kernel, bridged.FusedKernel)
        ),
        None,
    )
    assert fk is not None, "expected FusedKernel for strided column reduction"
    fkey, (fold_hid, _) = next(iter(fk._prepared_handles._snap.items()))
    bridge.release_prepared(dev_idx, fold_hid)
    before_f = bridge.launch_count()
    xc2 = torch.randn((128, 64), device=device, dtype=torch.float32)
    torch.testing.assert_close(
        compiled_col(xc2), col_fused_fn(xc2), rtol=1e-4, atol=1e-4
    )
    assert bridge.launch_count() - before_f == 1
    assert fk._prepared_handles.get(fkey)[0] > fold_hid
    fk._prepared_handles.clear()

    # 3. Changing ordinary computation operand scalar reuses the SAME prepared handle.
    def scaled_center(inp, alpha: float):
        return (inp - inp.mean(dim=-1, keepdim=True)) * alpha

    monkeypatch.setattr(torch._dynamo.config, "specialize_float", False)
    xs = torch.randn((16, 256), device=device, dtype=torch.float32)
    compiled_sc, sc_aks, sc0 = _compile_capture(scaled_center, (xs, 1.5), dynamic=True)
    torch.testing.assert_close(sc0, scaled_center(xs, 1.5), rtol=1e-4, atol=1e-5)
    ck = next(
        (
            ak.last.kernel
            for ak in sc_aks
            if isinstance(ak.last.kernel, bridged.ComposedKernel)
        ),
        None,
    )
    assert ck is not None, "expected ComposedKernel for scaled_center"
    assert len(ck._semantic["scalars"]) > len(ck._geom_slots), (
        "expected an ordinary non-geometry operand scalar slot"
    )
    before_handles = dict(ck._prepared_handles._snap)
    for alpha in (0.5, -2.0, 3.25):
        got = compiled_sc(xs, alpha)
        torch.testing.assert_close(got, scaled_center(xs, alpha), rtol=1e-4, atol=1e-5)
    assert ck._prepared_handles._snap == before_handles
    ck._prepared_handles.clear()

    # 4. Non-stale BridgeError (code == 1) must NEVER trigger a retry/re-prepare.
    prepare_calls = []
    orig_prep = bridge._prepare_reduce_raw

    def spy_prep(*args, **kwargs):
        prepare_calls.append(1)
        return orig_prep(*args, **kwargs)

    def fail_launch(*args, **kwargs):
        raise bridge.BridgeError("simulated post-enqueue failure")

    monkeypatch.setattr(bridge, "_prepare_reduce_raw", spy_prep)
    monkeypatch.setattr(bridge, "_launch_prepared_raw", fail_launch)
    for ak in sum_aks:
        ak._on_selection_mutate()
    bk._fast_version += 1
    bk._fast_invalidate(bk._fast_version)
    with pytest.raises(bridge.BridgeError, match="simulated post-enqueue failure"):
        compiled_sum(x2)
    assert prepare_calls == [], "non-stale BridgeError must never re-prepare/retry"
    bk._prepared_handles.clear()


@_needs_inductor_overlay
def test_prepared_concurrent_cold_miss_same_key_free_threaded():
    """Stress-tests 8 concurrent threads hitting the EXACT same cold prep_key
    simultaneously under PYTHON_GIL=0 across BridgedKernel, FusedKernel, and
    ComposedKernel. Verifies put_if_absent prevents racing threads from releasing
    a sibling thread's live handle before launch (0 spurious BridgeErrors, 1 live
    handle per kernel, 0 leaked handles)."""
    device = torch.device("cuda:0")
    dev_idx = 0
    n_threads = 8
    rounds = 5

    def sum_fn(inp):
        return inp.sum(dim=-1)

    def col_fn(inp):
        return (inp * inp).sum(dim=0) + 1.0

    def ln_fn(inp, weight, bias):
        return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

    specs = [
        (
            sum_fn,
            (torch.randn((32, 1024), device=device, dtype=torch.float32),),
            lambda k: type(k) is bridged.BridgedKernel,
            1e-4,
            1e-4,
        ),
        (
            col_fn,
            (torch.randn((128, 64), device=device, dtype=torch.float32),),
            lambda k: isinstance(k, bridged.FusedKernel),
            1e-4,
            1e-4,
        ),
        (
            ln_fn,
            (
                torch.randn((32, 1024), device=device, dtype=torch.float32),
                torch.randn((1024,), device=device, dtype=torch.float32),
                torch.randn((1024,), device=device, dtype=torch.float32),
            ),
            lambda k: isinstance(k, bridged.ComposedKernel),
            1e-4,
            1e-5,
        ),
    ]

    # Compile and stress each case immediately after its own _compile_capture so
    # its Dynamo ExtraState stays warm (subsequent _compile_capture calls invoke
    # torch._dynamo.reset(), which on PyTorch 2.14.1 under GIL=0 exposes an
    # upstream unlocked std::list race in try_lookup_without_guard_eval fixed in
    # PyTorch 2.16.0 via CodeLock; see bead psp). Only _prepared_handles is cold.
    for fn, args, pred, rtol, atol in specs:
        compiled, aks, ref = _compile_capture(fn, args)
        kernel = next(ak.last.kernel for ak in aks if pred(ak.last.kernel))
        kernel._prepared_handles.clear()
        base_count = bridge.prepared_count(dev_idx)
        for _ in range(rounds):
            kernel._prepared_handles.clear()
            barrier = threading.Barrier(n_threads)

            def worker(b=barrier, f=compiled, a=args):
                stream = torch.cuda.Stream(device=device)
                b.wait()
                with torch.cuda.stream(stream):
                    out = f(*a)
                stream.synchronize()
                return out

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
                outs = list(pool.map(lambda _: worker(), range(n_threads)))
            for out in outs:
                torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
            assert len(kernel._prepared_handles) == 1
            assert bridge.prepared_count(dev_idx) == base_count + 1
        kernel._prepared_handles.clear()
        assert bridge.prepared_count(dev_idx) == base_count
