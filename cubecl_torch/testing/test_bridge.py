"""The runtime bridge on PyTorch's memory and streams (spec: runtime-bridge).

Ordering, lifetime, allocation and capture through ``runtime/bridge.py``, with
the bridge's own test kernel (``test_add_one``) and CubeK's row sum. Nothing
here synchronizes the host between the work it checks.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest
import torch

from cubecl_torch.runtime import bridge, native
from cubecl_torch.testing.fixtures import REPO
from cubecl_torch.testing.harnesses import launch_cost

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

N = 1 << 22  # Large enough that an unordered launch would be caught mid-flight.


def assert_row_sums(out, a):
    """Within a summation-order-independent bound of the exact row sums: 64
    float32 ulps of the sum of magnitudes (accuracy against Triton is the
    numerical band's to judge, not this test's)."""
    exact = a.double().sum(1)
    bound = 64 * torch.finfo(torch.float32).eps * a.double().abs().sum(1)
    assert ((out.double() - exact).abs() <= bound).all()


def test_load_creates_no_context():
    """Loading the library touches no device: only a launch does."""
    script = f"""
import ctypes as C, json
C.CDLL({str(bridge.library_path())!r})
cuda = C.CDLL("libcuda.so.1")
assert cuda.cuInit(0) == 0
dev, flags, active = C.c_int(), C.c_uint(), C.c_int()
assert cuda.cuDeviceGet(C.byref(dev), 0) == 0
assert cuda.cuDevicePrimaryCtxGetState(dev, C.byref(flags), C.byref(active)) == 0
print(json.dumps(active.value))
"""
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert json.loads(out.stdout) == 0


def test_one_nvrtc_and_pytorchs():
    """The bridge compiles with the NVRTC PyTorch ships, the one the
    descriptor compiler uses, and no other is loaded."""
    script = f"""
import json, sys, torch
sys.path.insert(0, {str(REPO)!r})
from cubecl_torch.runtime import bridge, toolkit
x = torch.ones(8, device="cuda"); y = torch.empty_like(x)
bridge.test_add_one(x, y); torch.cuda.synchronize()
maps = {{line.split()[-1] for line in open("/proc/self/maps") if "libnvrtc.so" in line}}
print(json.dumps([sorted(maps), toolkit.library_path()]))
"""
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    maps, expected = json.loads(out.stdout)
    assert maps == [expected]


def test_external_stream_refused():
    x = torch.ones(8, device="cuda")
    y = torch.empty_like(x)
    raw = torch.cuda.Stream()
    external = torch.cuda.ExternalStream(raw.cuda_stream)
    with (
        torch.cuda.stream(external),
        pytest.raises(bridge.BridgeError, match="external"),
    ):
        bridge.test_add_one(x, y)


@pytest.mark.parametrize("side", [False, True], ids=["default", "side"])
def test_same_stream_producer_and_consumer(side):
    """PyTorch writes, the bridge reads and writes, PyTorch reads, on one
    stream with no synchronization: every iteration sees the kernel's result."""
    stream = torch.cuda.Stream() if side else torch.cuda.current_stream()
    x = torch.empty(N, device="cuda")
    y = torch.empty(N, device="cuda")
    results = []
    with torch.cuda.stream(stream):
        for i in range(16):
            x.fill_(float(i))
            bridge.test_add_one(x, y)
            results.append(y.mul(2).sum())
    torch.cuda.synchronize()
    assert [r.item() for r in results] == [2.0 * (i + 1) * N for i in range(16)]


def test_cross_stream_use():
    """Produced on one stream, consumed by the bridge on another after the
    caller makes it wait: the kernel reads the produced values."""
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.empty(N, device="cuda")
    y = torch.empty(N, device="cuda")
    with torch.cuda.stream(producer):
        x.copy_(torch.arange(N, device="cuda", dtype=torch.float32))
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        bridge.test_add_one(x, y)
        total = y.sum(dtype=torch.float64)
    torch.cuda.synchronize()
    assert total.item() == N * (N - 1) / 2 + N


@pytest.mark.parametrize("recorder", ["bridge", "caller"])
def test_freed_while_queued(recorder):
    """An input allocated on the default stream is used by a launch on a side
    stream, and the caller drops it right after: the default stream must not
    reuse its memory before the side stream has run the kernel. Without a
    record on the side stream, the next default-stream allocation of its size
    takes its block at once. The bridge records it when asked (opt-in);
    by default, as with PyTorch's own ops, the caller's ``record_stream``
    suffices."""
    side = torch.cuda.Stream()
    outputs = []
    for i in range(16):
        x = torch.full((N,), float(i), device="cuda")
        y = torch.empty(N, device="cuda")
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            torch.cuda._sleep(2_000_000)  # Keep the side stream behind the host.
            bridge.test_add_one(x, y, record_stream=recorder == "bridge")
        if recorder == "caller":
            x.record_stream(side)
        del x
        # Same size, same stream as x was allocated on: its block if free.
        torch.full((N,), -7.0, device="cuda")
        outputs.append((i, y))
    torch.cuda.synchronize()
    assert all(torch.equal(y, torch.full_like(y, i + 1.0)) for i, y in outputs)


def test_record_stream_default_from_environment():
    """``CUBECL_TORCH_BRIDGE_RECORD_STREAM=1`` at load makes recording the
    default; without it, launches do not record."""
    script = "from cubecl_torch.runtime import bridge; print(bridge.RECORD_STREAM)"

    def default(env):
        out = subprocess.run(
            [sys.executable, "-c", script],
            env={**env, "PYTHONPATH": str(REPO)},
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CUBECL_TORCH_BRIDGE_RECORD_STREAM", "CUBECL_RECORD_STREAM")
    }
    assert default(env) == "False"
    assert default({**env, "CUBECL_TORCH_BRIDGE_RECORD_STREAM": "1"}) == "True"


def _pick_candidates(
    shape,
    strides,
    out_shape,
    out_strides,
    axis,
    in_dtype,
    out_dtype,
    *,
    require_workspace=None,
    limit_per_prefix=1,
):
    device = torch.cuda.current_device()
    info = bridge.reduce_candidates(
        device,
        shape,
        strides,
        out_shape,
        out_strides,
        axis,
        in_dtype,
        "float32",
        out_dtype,
        has_epilogue=False,
    )
    seen_groups = set()
    by_prefix = {}
    chosen = []
    for entry in info["candidates"]:
        if not entry["applicable"] or entry["is_atomic"]:
            continue
        if (
            require_workspace is not None
            and entry["requires_workspace"] != require_workspace
        ):
            continue
        group = entry["prepared_group"]
        if group in seen_groups:
            continue
        seen_groups.add(group)
        prefix = entry["name"].split(" ", 1)[0]
        if limit_per_prefix and by_prefix.get(prefix, 0) >= limit_per_prefix:
            continue
        by_prefix[prefix] = by_prefix.get(prefix, 0) + 1
        chosen.append(entry)
    return info, chosen


def _any_row_candidate(rows, cols, dtype="float32"):
    _, chosen = _pick_candidates(
        (rows, cols),
        (cols, 1),
        (rows, 1),
        (1, 1),
        1,
        dtype,
        dtype,
        require_workspace=False,
    )
    assert chosen
    return chosen[0]["name"]


def test_reduce_candidates_lists_generic_families():
    """CubeK reports generic ``ReduceCandidate`` entries with applicability,
    workspace bytes, estimates, and atomic metadata."""
    device = torch.cuda.current_device()
    info = bridge.reduce_candidates(
        device,
        (4, 32768),
        (32768, 1),
        (4, 1),
        (1, 1),
        1,
        "float32",
        "float32",
        "float32",
        has_epilogue=False,
    )
    assert info["workspace_bytes"]["partials"] > 0
    assert info["workspace_bytes"]["arrivals"] > 0
    applicable = [c for c in info["candidates"] if c["applicable"]]
    prefixes = {c["name"].split(" ", 1)[0] for c in applicable}
    assert "hypercube-last-arrival-reduce" in prefixes, prefixes
    assert any(c["is_atomic"] for c in info["candidates"])
    assert any(c["requires_workspace"] for c in applicable)
    assert all(c["estimate"] is not None for c in applicable)


def test_sum_rows_all_non_atomic_candidates():
    """Every applicable non-atomic CubeK candidate family sums rows accurately."""
    for rows, cols, dtype, out_dtype in (
        (300, 4096, torch.bfloat16, torch.float32),
        (4, 32768, torch.float32, torch.float32),
    ):
        a = torch.randn(rows, cols, device="cuda", dtype=dtype)
        _, chosen = _pick_candidates(
            (rows, cols),
            (cols, 1),
            (rows, 1),
            (1, 1),
            1,
            dtype,
            out_dtype,
        )
        assert len(chosen) >= 3, chosen
        for entry in chosen:
            out = torch.full((rows,), float("nan"), device="cuda", dtype=out_dtype)
            bridge.sum_rows(a, out, entry["name"])
            assert_row_sums(out, a)


def test_reduce_launch_strided_column():
    """``reduce_launch`` handles strided column reductions (axis=0) across
    applicable non-atomic CubeK candidates."""
    rows, cols = 2048, 256
    a = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    _, chosen = _pick_candidates(
        (rows, cols),
        (cols, 1),
        (1, cols),
        (cols, 1),
        0,
        torch.bfloat16,
        torch.float32,
    )
    assert chosen
    exact = a.double().sum(0)
    bound = 64 * torch.finfo(torch.float32).eps * a.double().abs().sum(0)
    for entry in chosen:
        out = torch.full((1, cols), float("nan"), device="cuda", dtype=torch.float32)
        bridge.reduce_launch(a, out, 0, entry["name"])
        assert ((out.squeeze(0).double() - exact).abs() <= bound).all(), entry["name"]


def test_workspace_arrivals_self_reset():
    """``HypercubeLastArrival`` self-resets arrival counters back to zero after
    every launch so one workspace serves sequential launches without re-zeroing."""
    rows, cols = 4, 32768
    info, chosen = _pick_candidates(
        (rows, cols),
        (cols, 1),
        (rows, 1),
        (1, 1),
        1,
        "float32",
        "float32",
        require_workspace=True,
    )
    assert chosen, "expected an applicable workspace-requiring candidate"
    cname = chosen[0]["name"]
    ws = bridge.allocate_workspace(torch.cuda.current_device(), info["workspace_bytes"])
    _, _, arrivals = ws
    assert torch.equal(arrivals, torch.zeros_like(arrivals))
    for seed in range(3):
        g = torch.Generator(device="cuda").manual_seed(seed)
        a = torch.randint(-3, 4, (rows, cols), device="cuda", generator=g).float()
        out = torch.full((rows,), float("nan"), device="cuda")
        bridge.sum_rows(a, out, cname, workspace=ws)
        torch.cuda.synchronize()
        assert torch.equal(out, a.double().sum(1).float())
        assert torch.equal(arrivals, torch.zeros_like(arrivals))


def test_workspace_async_back_to_back():
    """Back-to-back workspace-requiring launches without host sync preserve
    stream-ordered async lifetime and produce exact results."""
    rows, cols = 4, 32768
    _, chosen = _pick_candidates(
        (rows, cols),
        (cols, 1),
        (rows, 1),
        (1, 1),
        1,
        "float32",
        "float32",
        require_workspace=True,
    )
    assert chosen
    cname = chosen[0]["name"]
    pairs = []
    for k in range(20):
        a = torch.full((rows, cols), float((k % 5) - 2), device="cuda")
        out = torch.empty(rows, device="cuda")
        bridge.sum_rows(a, out, cname)
        pairs.append((a, out))
    torch.cuda.synchronize()
    for a, out in pairs:
        assert torch.equal(out, a.double().sum(1).float())


def test_workspace_concurrent_streams():
    """Concurrent multi-stream launches of a workspace-requiring candidate get
    independent non-aliasing workspaces and never corrupt each other."""
    rows, cols = 4, 32768
    _, chosen = _pick_candidates(
        (rows, cols),
        (cols, 1),
        (rows, 1),
        (1, 1),
        1,
        "float32",
        "float32",
        require_workspace=True,
    )
    assert chosen
    cname = chosen[0]["name"]
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    a1 = torch.full((rows, cols), 1.0, device="cuda")
    a2 = torch.full((rows, cols), -2.0, device="cuda")
    outs1, outs2 = [], []
    s1.wait_stream(torch.cuda.current_stream())
    s2.wait_stream(torch.cuda.current_stream())
    for _ in range(16):
        with torch.cuda.stream(s1):
            o1 = torch.empty(rows, device="cuda")
            bridge.sum_rows(a1, o1, cname)
            outs1.append(o1)
        with torch.cuda.stream(s2):
            o2 = torch.empty(rows, device="cuda")
            bridge.sum_rows(a2, o2, cname)
            outs2.append(o2)
    torch.cuda.synchronize()
    want1 = torch.full((rows,), float(cols), device="cuda")
    want2 = torch.full((rows,), float(-2 * cols), device="cuda")
    assert all(torch.equal(o, want1) for o in outs1)
    assert all(torch.equal(o, want2) for o in outs2)


def test_workspace_allocator_accounting():
    """Per-launch workspace allocations are tracked by PyTorch's CUDA caching
    allocator and released back to baseline once the launch returns."""
    device = torch.cuda.current_device()
    rows, cols = 4, 32768
    _, chosen = _pick_candidates(
        (rows, cols),
        (cols, 1),
        (rows, 1),
        (1, 1),
        1,
        "float32",
        "float32",
        require_workspace=True,
    )
    assert chosen
    cname = chosen[0]["name"]
    a = torch.ones(rows, cols, device="cuda")
    out = torch.empty(rows, device="cuda")
    # Warm compilation and metadata caches first.
    bridge.sum_rows(a, out, cname)
    torch.cuda.synchronize()
    before_bytes = torch.cuda.memory_allocated(device)
    before_allocs = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    bridge.sum_rows(a, out, cname)
    torch.cuda.synchronize()
    after_bytes = torch.cuda.memory_allocated(device)
    after_allocs = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    assert after_allocs > before_allocs
    assert after_bytes == before_bytes
    assert torch.equal(out, torch.full((rows,), float(cols), device="cuda"))


def test_workspace_cuda_graph_repeated_replay():
    """A workspace-requiring candidate captures into a PyTorch CUDA graph,
    resets arrival counters cleanly across >=10 replays, supports interleaved
    two-graph replay, and skips record_stream safely during capture."""
    rows, cols = 4, 32768
    _, chosen = _pick_candidates(
        (rows, cols),
        (cols, 1),
        (rows, 1),
        (1, 1),
        1,
        "float32",
        "float32",
        require_workspace=True,
    )
    assert chosen
    cname = chosen[0]["name"]
    a1 = torch.ones(rows, cols, device="cuda")
    out1 = torch.empty(rows, device="cuda")
    a2 = torch.ones(rows, cols, device="cuda")
    out2 = torch.empty(rows, device="cuda")
    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    # Warm compile before capture.
    with torch.cuda.stream(capture):
        bridge.sum_rows(a1, out1, cname)
    capture.synchronize()
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=capture):
        bridge.sum_rows(a1, out1, cname, record_stream=True)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, stream=capture):
        bridge.sum_rows(a2, out2, cname, record_stream=True)
    for k in range(1, 13):
        a1.fill_(float(k))
        out1.zero_()
        a2.fill_(float(-k))
        out2.zero_()
        g1.replay()
        g2.replay()
        torch.cuda.synchronize()
        assert torch.equal(out1, torch.full((rows,), float(k * cols), device="cuda"))
        assert torch.equal(out2, torch.full((rows,), float(-k * cols), device="cuda"))
    # Verify bridge skips Tensor.record_stream during capture even when requested.
    called = []
    orig_rs = torch.Tensor.record_stream

    def spy_rs(self, stream):
        called.append(self.data_ptr())
        return orig_rs(self, stream)

    torch.Tensor.record_stream = spy_rs
    try:
        g_spy = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_spy, stream=capture):
            bridge.sum_rows(a1, out1, cname, record_stream=True)
    finally:
        torch.Tensor.record_stream = orig_rs
    assert called == []


def test_workspace_validation_refuses_invalid_tensors():
    """Caller-supplied workspace tensors must be contiguous CUDA tensors on the
    launch device."""
    rows, cols = 4, 32768
    info, chosen = _pick_candidates(
        (rows, cols),
        (cols, 1),
        (rows, 1),
        (1, 1),
        1,
        "float32",
        "float32",
        require_workspace=True,
    )
    assert chosen
    cname = chosen[0]["name"]
    a = torch.ones(rows, cols, device="cuda")
    out = torch.empty(rows, device="cuda")
    partials, _, arrivals = bridge.allocate_workspace(
        torch.cuda.current_device(), info["workspace_bytes"]
    )
    with pytest.raises(bridge.BridgeError, match="CUDA tensor"):
        bridge.sum_rows(a, out, cname, workspace=(partials.cpu(), None, arrivals))
    with pytest.raises(bridge.BridgeError, match="contiguous"):
        non_contig = torch.zeros(
            arrivals.numel() * 2, dtype=torch.uint8, device="cuda"
        )[::2]
        bridge.sum_rows(a, out, cname, workspace=(partials, None, non_contig))


def test_sum_rows_refuses_misaligned_tensors():
    """CubeK vectorizes by shape and strides alone: an address off its widest
    vector would fault on the device, so the bridge refuses it."""
    cname = _any_row_candidate(64, 1024)
    a = torch.randn(64 * 1024 + 1, device="cuda")[1:].view(64, 1024)
    with pytest.raises(bridge.BridgeError, match="aligned"):
        bridge.sum_rows(a, torch.empty(64, device="cuda"), cname)
    b = torch.randn(64, 1024, device="cuda")
    with pytest.raises(bridge.BridgeError, match="aligned"):
        bridge.sum_rows(b, torch.empty(65, device="cuda")[1:], cname)


def test_bridge_allocations_are_pytorchs():
    """Memory the bridge needs on a newly bound stream (per-stream InfoMemory
    page allocation) comes from PyTorch's caching allocator on that stream."""
    device = torch.cuda.current_device()

    def allocations():
        return torch.cuda.memory_stats(device)["allocation.all.allocated"]

    cname = _any_row_candidate(301, 4093)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        a = torch.randn(301, 4093, device="cuda")
        out = torch.empty(301, device="cuda")
        before = allocations()
        bridge.sum_rows(a, out, cname)
        after = allocations()
    stream.synchronize()
    assert after > before
    assert_row_sums(out, a)


@pytest.mark.parametrize(
    "seen_before", [False, True], ids=["first_in_capture", "eager_first"]
)
def test_capture_and_replay(seen_before):
    """Bridged launches capture into a PyTorch graph and replay against the
    captured storage."""
    rows = 257 if seen_before else 263
    cname = _any_row_candidate(rows, 4099)
    a = torch.randn(rows, 4099, device="cuda")
    out = torch.empty(rows, device="cuda")
    x = torch.randn(N, device="cuda")
    y = torch.empty_like(x)
    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    if seen_before:
        with torch.cuda.stream(capture):
            bridge.sum_rows(a, out, cname)
        capture.synchronize()

    def record():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture):
            bridge.sum_rows(a, out, cname)
            bridge.test_add_one(x, y)
        return graph

    first = record()
    with torch.cuda.stream(capture):
        eager = torch.empty(rows, device="cuda")
        bridge.sum_rows(a, eager, cname)
    capture.synchronize()
    assert_row_sums(eager, a)
    second = record()
    for graph in (first, second, first):
        a.copy_(torch.randn_like(a))
        x.copy_(torch.randn_like(x))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert_row_sums(out, a)
        assert torch.equal(y, x + 1)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_each_device():
    """A tensor's device index names the same GPU to CubeCL, and a launch on
    any device leaves the thread's current device as it was, as a PyTorch
    operator does."""
    current = torch.cuda.current_device()
    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        x = torch.randn(4097, device=device)
        y = torch.empty_like(x)
        bridge.test_add_one(x, y)
        assert torch.cuda.current_device() == current
        assert torch.equal(y, x + 1)


def test_bridge_is_built_from_the_current_sources():
    from cubecl_torch.compiler import source

    assert bridge.library_path().is_file()
    assert source.check() == native.source_state()


def test_concurrent_threads():
    """Several threads issue bridged launches at once, each on its own stream,
    with no interpreter lock: every output is right, and no launch is lost or
    misordered within its stream."""
    import threading

    threads, rounds, n = 4, 64, 1 << 18
    assert not sys._is_gil_enabled()
    errors = []
    start = threading.Barrier(threads)

    def work(k):
        stream = torch.cuda.Stream()
        x = torch.empty(n, device="cuda")
        y = torch.empty(n, device="cuda")
        totals = []
        try:
            with torch.cuda.stream(stream):
                start.wait()
                for i in range(rounds):
                    x.fill_(float(k * 1000 + i))
                    bridge.test_add_one(x, y)
                    totals.append(y.sum(dtype=torch.float64))
            stream.synchronize()
            expected = [float(k * 1000 + i + 1) * n for i in range(rounds)]
            if [t.item() for t in totals] != expected:
                errors.append(f"thread {k}: wrong or misordered results")
        except Exception as error:  # noqa: BLE001 - reported to the main thread.
            errors.append(f"thread {k}: {error!r}")

    pool = [threading.Thread(target=work, args=(k,)) for k in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    assert not errors, errors


@pytest.mark.skipif(shutil.which("perf") is None, reason="needs perf")
def test_launch_host_cost_against_triton():
    """A warm bridged launch retires no more user instructions than Triton's
    raw launch with the same arguments (``results/launch-cost-instructions.json``,
    counted by ``launch_cost.py --instructions`` in Triton's environment). The
    counts vary between processes by about 15%, as time does, so both sides are
    the fewest of several processes; time is recorded in
    ``results/torch-runtime-bridge.md``."""
    reference = json.loads(
        (
            REPO
            / "cubecl_torch/testing/results/runtime-bridge/launch-cost-instructions.json"
        ).read_text()
    )
    triton = min(reference["instructions_per_launch"]["triton"])
    bridged = min(launch_cost.instructions("bridge") for _ in range(3))
    assert bridged <= triton, (bridged, triton)


def _launch_new_kernel(cols):
    """Sums rows of a width no other test uses, compiled for its sizes so the
    width makes the kernel new: its entry, source and PTX as the bridge
    observed them."""
    device = torch.cuda.current_device()
    before = set(bridge._KERNELS)
    cname = _any_row_candidate(37, cols)
    a = torch.randn(37, cols, device="cuda")
    out = torch.empty(37, device="cuda")
    bridge.sum_rows(a, out, cname, static_sizes=True)
    torch.cuda.synchronize()
    ((_, entry),) = {k for k in set(bridge._KERNELS) - before if k[0] == device}
    source, ptx = bridge.compiled_kernel(device, entry)
    return entry, source, ptx


def test_observed_source_is_what_nvrtc_compiled():
    """The source the bridge observes compiles, with CubeCL's NVRTC options
    (``cubecl-cuda`` ``compile_to_ptx``: an unnamed program), to exactly the
    PTX it observed: it is the text NVRTC took."""
    import ctypes as C

    from cubecl_torch.compiler import nvrtc

    entry, source, ptx = _launch_new_kernel(3001)
    assert entry.encode() in source
    major, minor = torch.cuda.get_device_capability()
    cc = major * 10 + minor
    # Match CubeCL's SmArch::target_cpu() (sources/cubecl/crates/cubecl-ir/src/nvidia.rs):
    # Hopper+ (sm_90 and up) target the arch-specific `a` variant.
    arch = f"sm_{cc}a" if cc >= 90 else f"sm_{cc}"
    include = os.path.join(os.environ["CUDA_PATH"], "include")
    extra = []
    if source.startswith(b"#pragma STDC FP_CONTRACT OFF\n"):
        extra.append("--fmad=false")
    for line in source.splitlines():
        if line.startswith(b"// --prec-div="):
            extra.append(line.decode().removeprefix("// ").strip())
    values = [
        f"--gpu-architecture={arch}",
        f"--include-path={include}",
        "-lineinfo",
        *(
            [f"--include-path={include}/cccl"]
            if os.path.isdir(f"{include}/cccl")
            else []
        ),
        *extra,
    ]
    lib = nvrtc._library()
    program = C.c_void_p()
    assert not lib.nvrtcCreateProgram(C.byref(program), source, None, 0, None, None)
    options = (C.c_char_p * len(values))(*(v.encode() for v in values))
    assert not lib.nvrtcCompileProgram(program, len(values), options)
    size = C.c_size_t()
    assert not lib.nvrtcGetPTXSize(program, C.byref(size))
    compiled = C.create_string_buffer(size.value)
    assert not lib.nvrtcGetPTX(program, compiled)
    lib.nvrtcDestroyProgram(C.byref(program))
    assert compiled.raw.rstrip(b"\0") == ptx.rstrip(b"\0")


def test_observed_text_ignores_compilation_logging(tmp_path):
    """With CubeCL's compilation logging at ``Full`` (``CUBECL_DEBUG_LOG``),
    which logs a formatted copy, the compiled source and PTX are the same
    (bridge.patch)."""
    script = (
        "import hashlib, torch\n"
        "from cubecl_torch.testing.test_bridge import _launch_new_kernel\n"
        "_, source, ptx = _launch_new_kernel(3003)\n"
        "print(hashlib.sha256(source).hexdigest(), hashlib.sha256(ptx).hexdigest())\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "CUBECL_DEBUG_LOG"}

    def observed(env):
        return subprocess.run(
            [sys.executable, "-c", script],
            env={**env, "PYTHONPATH": str(REPO)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[-2:]

    log = tmp_path / "cubecl.log"
    assert observed(env) == observed({**env, "CUBECL_DEBUG_LOG": str(log)})
    assert "composition_kernel" in log.read_text()
