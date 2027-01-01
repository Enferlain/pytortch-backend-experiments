"""Tests for Group 2 of warm-runtime-dispatch (unified validation, opt-in
record_stream on LoadedKernel, internal metadata survival across GC/eviction,
device restoration, and free-threaded concurrent launches).
"""

import gc
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor.kernels import CompiledKernel
from cubecl_torch.runtime import bridge, launch, validation
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.testing.fixtures import captured, physical

REPO = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _two_output_descriptor():
    """Minimal pointwise schema-4 descriptor with 1 input and 2 distinct outputs."""
    import copy

    sem = copy.deepcopy(captured("add-float32"))
    sem["buffers"].append(copy.deepcopy(sem["buffers"][1]))
    sem["ops"].extend(
        [
            {
                "args": [],
                "dtype": "float32",
                "id": "tmp3",
                "op": "constant",
                "semantic_dtype": "float32",
                "value": 2.0,
            },
            {
                "args": ["tmp0", "tmp3"],
                "dtype": "float32",
                "id": "tmp4",
                "op": "add",
                "semantic_dtype": "float32",
            },
            {
                "args": ["tmp4"],
                "buffer": 2,
                "dtype": "float32",
                "index": {"op": "linear"},
                "op": "store",
                "semantic_dtype": "float32",
            },
        ]
    )
    return sem


def test_unified_validation_output_byte_interval_overlap_and_disjoint():
    """LoadedKernel enforces the stronger byte-interval output overlap contract:
    partially overlapping output views (different start pointers in shared
    storage) are refused, while disjoint slices of shared storage succeed."""
    kernel = physical(_two_output_descriptor(), "scalar_pointwise_baseline")
    n = 64
    x = torch.arange(n, device="cuda", dtype=torch.float32)

    # Partially overlapping outputs: base[0:64] and base[32:96] have different
    # data_ptr()s, but their byte intervals overlap by 32*4 = 128 bytes.
    base = torch.zeros(128, device="cuda", dtype=torch.float32)
    with pytest.raises(LaunchContractError, match="disjoint") as exc_info:
        kernel((n,), x, base[0:n], base[32 : 32 + n])
    assert exc_info.value.kind == "alias"

    # Symmetric order (second output starts before first).
    with pytest.raises(LaunchContractError, match="disjoint") as exc_info:
        kernel((n,), x, base[32 : 32 + n], base[0:n])
    assert exc_info.value.kind == "alias"

    # Output sharing storage with input (even at a disjoint slice) is refused.
    shared = torch.arange(128, device="cuda", dtype=torch.float32)
    with pytest.raises(LaunchContractError, match="disjoint") as exc_info:
        kernel((n,), shared[0:n], shared[n : 2 * n], base[0:n])
    assert exc_info.value.kind == "alias"

    # Disjoint output slices of one shared storage are accepted.
    out1 = base[0:n]
    out2 = base[n : 2 * n]
    kernel((n,), x, out1, out2)
    torch.testing.assert_close(out1, x + 1.0)
    torch.testing.assert_close(out2, x + 2.0)


def test_unified_validation_byte_span_bounds():
    """Storage bounds check refuses a tensor whose required descriptor span
    exceeds available storage bytes from storage_offset."""
    import copy

    sem = copy.deepcopy(captured("add-float32"))
    # Declare offset=4 on buffer 0 so required span is (4 + 64) * 4 = 272 B.
    sem["buffers"][0]["offset"] = {"op": "constant", "value": 4}
    kernel = physical(sem, "scalar_pointwise_baseline")
    # 64-element storage (256 B available from offset 0) is 16 B too short.
    short_x = torch.zeros(64, device="cuda", dtype=torch.float32)
    y = torch.zeros(64, device="cuda", dtype=torch.float32)
    with pytest.raises(LaunchContractError, match="original storage") as exc_info:
        kernel((64,), short_x, y)
    assert exc_info.value.kind == "layout"

    # 68-element storage sliced at [0:64] has 272 B available -> accepted.
    long_backing = torch.zeros(68, device="cuda", dtype=torch.float32)
    kernel((64,), long_backing[:64], y)


def test_layout_cache_bounded_fifo_and_operand_scalar_hit():
    """Dynamic _layouts cache stays bounded at MAX_LAYOUT_CACHE (256), and
    varying an ordinary float64 operand scalar reuses the cached geometry
    layout without growing _layouts."""
    from cubecl_torch.testing.test_contracts_scalar_values import add_scalar

    compiled = physical(add_scalar(), "scalar_pointwise_baseline")
    lk = compiled.kernel
    # 1. Sweep > MAX_LAYOUT_CACHE distinct dynamic geometry extents.
    cap = launch.MAX_LAYOUT_CACHE
    buf_x = torch.randn(cap + 40, device="cuda", dtype=torch.float32)
    buf_y = torch.empty_like(buf_x)
    for n in range(1, cap + 30):
        lk((n, 1.5), buf_x[:n], buf_y[:n])
    assert len(lk._layouts) <= cap
    assert len(lk._layouts_snap) <= cap

    # 2. Varying ordinary float64 operand scalar on a fixed geometry must not
    # add new entries to _layouts.
    n_fixed = 64
    lk((n_fixed, 0.25), buf_x[:n_fixed], buf_y[:n_fixed])
    before = len(lk._layouts)
    for i in range(50):
        alpha = 0.01 * (i + 1)
        lk((n_fixed, alpha), buf_x[:n_fixed], buf_y[:n_fixed])
        torch.testing.assert_close(buf_y[:n_fixed], buf_x[:n_fixed] + alpha)
    assert len(lk._layouts) == before


@pytest.mark.parametrize("recorder", ["runtime", "caller"])
def test_loaded_kernel_freed_while_queued(recorder):
    """Cross-stream storage reuse under memory pressure: mirrors
    test_bridge.test_freed_while_queued for LoadedKernel.

    An input allocated on the default stream is consumed on a delayed side
    stream and immediately dropped while the default stream allocates the same
    size aggressively. Under default policy (record_stream=False) caller
    recording protects it; under opt-in policy (record_stream=True) runtime
    recording protects it.
    """
    kernel = physical(captured("add-float32"), "scalar_pointwise_baseline")
    n = 1 << 20
    side = torch.cuda.Stream()
    outputs = []
    for i in range(16):
        x = torch.full((n,), float(i), device="cuda", dtype=torch.float32)
        y = torch.empty(n, device="cuda", dtype=torch.float32)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            torch.cuda._sleep(2_000_000)
            kernel((n,), x, y, record_stream=(recorder == "runtime"))
        if recorder == "caller":
            x.record_stream(side)
        del x
        # Same size on default stream: would immediately overwrite x if unrecorded.
        torch.full((n,), -7.0, device="cuda", dtype=torch.float32)
        outputs.append((i, y))
    torch.cuda.synchronize()
    for i, y in outputs:
        torch.testing.assert_close(y, torch.full_like(y, float(i + 1)))


def test_record_stream_env_default_launch():
    """launch.RECORD_STREAM defaults to False and opts in via
    CUBECL_RECORD_STREAM=1 or CUBECL_TORCH_BRIDGE_RECORD_STREAM=1."""
    script = "from cubecl_torch.runtime import launch; print(launch.RECORD_STREAM)"

    def query(env):
        out = subprocess.run(
            [sys.executable, "-c", script],
            env={**env, "PYTHONPATH": str(REPO)},
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CUBECL_RECORD_STREAM", "CUBECL_TORCH_BRIDGE_RECORD_STREAM")
    }
    assert query(clean_env) == "False"
    assert query({**clean_env, "CUBECL_RECORD_STREAM": "1"}) == "True"
    assert query({**clean_env, "CUBECL_TORCH_BRIDGE_RECORD_STREAM": "1"}) == "True"


def test_internal_metadata_survives_gc_and_fifo_eviction():
    """Internally owned _metadata tensors remain valid beyond both LoadedKernel
    destruction and FIFO metadata cache eviction when created on the default
    stream and consumed on a delayed side stream under default (non-recording)
    caller policy."""
    from cubecl_torch.testing.test_contracts_scalar_values import add_scalar

    sem = add_scalar()
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    artifact = compile_descriptor(sem, plan).artifact

    # Part A: Create/warm metadata on default stream A, consume on delayed side
    # stream B, then destroy LoadedKernel and allocate aggressively on stream A.
    side = torch.cuda.Stream()
    outputs = []
    for i in range(8):
        lk = LoadedKernel(artifact, device=0)
        x = torch.full((4096,), float(i), device="cuda:0", dtype=torch.float32)
        y_warm = torch.empty_like(x)
        y = torch.empty_like(x)
        alpha = 0.25 * (i + 1)
        # Populate _metadata on default stream A.
        lk((4096, alpha), x, y_warm, record_stream=False)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            torch.cuda._sleep(3_000_000)
            lk((4096, alpha), x, y, record_stream=False)
        x.record_stream(side)
        del lk, y_warm
        gc.collect()
        # Same-stream (default stream A) allocations of metadata size would
        # immediately recycle info's block if info.record_stream(side) were missing.
        for _ in range(16):
            torch.full((16,), 0xDEAD, dtype=torch.uint64, device="cuda:0")
        outputs.append((i, alpha, y))
    torch.cuda.synchronize()
    for i, alpha, y in outputs:
        torch.testing.assert_close(y, torch.full_like(y, float(i) + alpha))

    # Part B: Populate _metadata on default stream A, consume cached entries on
    # delayed side stream B, then force FIFO eviction (> MAX_METADATA_CACHE) and
    # allocate aggressively on default stream A while side stream B is queued.
    lk = LoadedKernel(artifact, device=0)
    cap = launch.MAX_METADATA_CACHE
    x_buf = torch.ones(4096, device="cuda:0", dtype=torch.float32)
    y_warm = torch.empty_like(x_buf)
    first_alphas = [0.001 * (i + 1) for i in range(16)]
    for alpha in first_alphas:
        lk((4096, alpha), x_buf, y_warm, record_stream=False)
    queued = []
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(5_000_000)
        for alpha in first_alphas:
            y = torch.empty_like(x_buf)
            lk((4096, alpha), x_buf, y, record_stream=False)
            queued.append((alpha, y))
    x_buf.record_stream(side)
    # Evict the first 16 entries on default stream A while side stream B runs.
    for i in range(16, cap + 32):
        alpha = 0.001 * (i + 1)
        lk((4096, alpha), x_buf, y_warm, record_stream=False)
    for _ in range(64):
        torch.full((16,), 0xBEEF, dtype=torch.uint64, device="cuda:0")
    assert len(lk._metadata) <= cap
    assert len(lk._metadata_snap) <= cap
    torch.cuda.synchronize()
    for alpha, y in queued:
        torch.testing.assert_close(y, torch.full_like(y, 1.0 + alpha))


def test_cross_device_preserves_current_device():
    """Launching a LoadedKernel on another GPU leaves the calling thread's
    current device unchanged on both valid and refused launches."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    torch.cuda.set_device(0)
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    kernel_dev1 = CompiledKernel(captured("add-float32"), 1, plan).kernel
    x1 = torch.randn(256, device="cuda:1", dtype=torch.float32)
    y1 = torch.empty_like(x1)
    kernel_dev1((256,), x1, y1)
    assert torch.cuda.current_device() == 0
    torch.cuda.synchronize(1)
    torch.testing.assert_close(y1, x1 + 1.0)

    # Refused launch on cuda:1 must also leave current_device == 0.
    x0 = torch.randn(256, device="cuda:0", dtype=torch.float32)
    with pytest.raises(LaunchContractError, match="device"):
        kernel_dev1((256,), x0, y1)
    assert torch.cuda.current_device() == 0


def test_free_threaded_concurrent_loaded_kernel_valid_and_errors():
    """Concurrent free-threaded launches (valid + erroring threads on brand-new
    threads and separate streams) never race on launch args or error scratch."""
    assert not sys._is_gil_enabled()
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    kernel = CompiledKernel(captured("add-float32"), 0, plan).kernel
    start_count = kernel.launch_count
    n_threads = 6
    iters = 40
    barrier = threading.Barrier(n_threads)
    failures = []

    def worker(tid):
        try:
            # Brand-new thread: deliberately do NOT call torch.cuda.set_device
            # before first launch so LoadedKernel's per-thread context binding
            # is exercised.
            stream = torch.cuda.Stream(device=0)
            barrier.wait()
            with torch.cuda.stream(stream):
                for step in range(iters):
                    if tid % 2 == 0:
                        n = 128 + tid * 16 + (step % 8)
                        x = torch.full((n,), float(tid * 100 + step), device="cuda:0")
                        y = torch.empty_like(x)
                        kernel((n,), x, y)
                        stream.synchronize()
                        torch.testing.assert_close(y, x + 1.0)
                    else:
                        # Trigger deterministic contract errors concurrently.
                        x = torch.randn(128, device="cuda:0", dtype=torch.float16)
                        y = torch.empty(128, device="cuda:0", dtype=torch.float32)
                        with pytest.raises(LaunchContractError) as exc_info:
                            kernel((128,), x, y)
                        assert exc_info.value.kind == "dtype"
                        # Also exercise valid launch on erroring threads so
                        # scratch state after error is cleanly reusable.
                        xv = torch.full((128,), float(step), device="cuda:0")
                        yv = torch.empty_like(xv)
                        kernel((128,), xv, yv)
                        stream.synchronize()
                        torch.testing.assert_close(yv, xv + 1.0)
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failures, f"worker failure: {failures[0]!r}"
    assert kernel.launch_count == start_count + n_threads * iters


def test_runtime_validation_layer_independence():
    """Importing runtime.launch and runtime.validation loads no compiler,
    Inductor, or Dynamo modules."""
    script = (
        "import sys; "
        "import cubecl_torch.runtime.launch, cubecl_torch.runtime.validation; "
        "bad = [m for m in sys.modules if m.startswith(("
        "'torch._inductor', 'torch._dynamo', 'cubecl_torch.compiler', 'cubecl_torch.inductor'"
        "))]; "
        "assert not bad, bad; print('OK')"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "OK"


def test_bridge_and_loaded_kernel_validation_parity():
    """Shared validation helpers enforce consistent aliasing and domain checks."""
    # Direct check_output_aliasing unit parity.
    assert validation.check_output_aliasing(
        [100, 100], [1000, 1064], [128, 128], (0, 1), frozenset({0, 1})
    ) == ("output_overlap", 0, 1)
    assert (
        validation.check_output_aliasing(
            [100, 100], [1000, 1128], [128, 128], (0, 1), frozenset({0, 1})
        )
        is None
    )
    assert validation.check_output_aliasing(
        [100, 100], [1000, 2000], [128, 128], (1,), frozenset({1})
    ) == ("input_alias", 1, 0)
    assert bridge.RECORD_STREAM == launch.RECORD_STREAM


def test_static_layout_with_float_operand_scalar_and_nonzero_offset():
    """Static-geometry kernel with a runtime float64 operand scalar uses
    _static_layout while still validating scalars and binding updated operand
    values; non-zero storage_offset byte-span bounds are enforced."""
    import copy

    from cubecl_torch.testing.test_contracts_scalar_values import add_scalar

    sem = copy.deepcopy(add_scalar())
    # Make geometry static (constant 64) while keeping float64 operand slot 1.
    c64 = {"op": "constant", "value": 64}
    sem["numel"] = c64
    for b in sem["buffers"]:
        b["size"] = [c64]
    # Remove unused int slot 0 and reindex float64 slot to 0.
    sem["scalars"] = [{"id": 0, "dtype": "float64", "positive": False}]
    for op_node in sem["ops"]:
        if op_node.get("op") == "scalar_value":
            op_node["slot"] = 0
    lk = physical(sem, "scalar_pointwise_baseline").kernel
    assert lk._static_layout is not None
    assert lk._geom_slots == ()

    backing = torch.arange(80, device="cuda", dtype=torch.float32)
    x_view = backing[16:80]  # non-zero storage_offset=16
    y = torch.empty(64, device="cuda", dtype=torch.float32)
    for alpha in (0.5, -2.25, 3.75):
        lk((alpha,), x_view, y)
        torch.testing.assert_close(y, x_view + alpha)
    # Invalid scalar type still refused on static-layout path.
    with pytest.raises(LaunchContractError) as exc_info:
        lk(("not-a-float",), x_view, y)
    assert exc_info.value.kind == "scalar"


def test_prepared_concurrent_call_does_not_leak_prepared_state():
    """Concurrent ordinary __call__ during prepared() does not stall on
    prepared() or leak tensor refs into self._prepared after prepared exits."""
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    lk = CompiledKernel(captured("add-float32"), 0, plan).kernel
    x = torch.randn(256, device="cuda:0")
    y = torch.empty_like(x)
    entered = threading.Event()
    done_other = threading.Event()
    errors = []

    def other():
        try:
            entered.wait()
            x2 = torch.full((256,), 5.0, device="cuda:0")
            y2 = torch.empty_like(x2)
            lk((256,), x2, y2)
            torch.cuda.synchronize(0)
            torch.testing.assert_close(y2, x2 + 1.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            done_other.set()

    t = threading.Thread(target=other)
    t.start()
    with lk.prepared((256,), x, y):
        entered.set()
        assert done_other.wait(timeout=5.0), "concurrent __call__ blocked on prepared()"
        lk.batch(2)
    t.join()
    assert not errors, f"concurrent call failed: {errors[0]!r}"
    assert lk._prepared is None
    assert lk._in_prepared is False
    assert lk._for_batch_tid == 0


def test_cuda1_only_launch_does_not_create_cuda0_primary_context():
    """Launching a LoadedKernel on cuda:1 in a fresh process that never touches
    cuda:0 must not eagerly initialize cuda:0's primary context on exit."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    script = """
import torch
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor.kernels import CompiledKernel
from cubecl_torch.testing.fixtures import captured

plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
lk = CompiledKernel(captured("add-float32"), 1, plan).kernel
x = torch.randn(64, device="cuda:1", dtype=torch.float32)
y = torch.empty_like(x)
lk((64,), x, y)
torch.cuda.synchronize(1)
assert not torch._C._cuda_hasPrimaryContext(0), "cuda:0 primary context created!"
print("OK")
"""
    out = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().endswith("OK")


def test_strided_views_disjoint_unit_and_oracle():
    """Periodic modular residue check proves disjoint strided output views
    (cat along inner dims, interleaved slices, transposed views, GCD periods,
    mixed dtypes) while never falsely accepting overlapping byte sets."""
    # 1. MOSS Image SwiGLU backward cat([d_gate, d_up], dim=-1) geometry:
    # parent (1, 4296, 16384), stride (70385664, 16384, 1), bf16 (elem=2).
    view_a = ((1, 4296, 8192), (70385664, 16384, 1), 2, 0)
    view_b = ((1, 4296, 8192), (70385664, 16384, 1), 2, 0)
    span = ((4295 * 16384 + 8191) + 1) * 2
    assert (
        validation.check_output_aliasing(
            [0x1000, 0x1000],
            [0x1000 + 16384, 0x1000],
            [span, span],
            (0, 1),
            frozenset({0, 1}),
            views=(view_a, view_b),
        )
        is None
    )
    # Off-by-one overlap into the same row must still be refused.
    assert validation.check_output_aliasing(
        [0x1000, 0x1000],
        [0x1000 + 16382, 0x1000],
        [span, span],
        (0, 1),
        frozenset({0, 1}),
        views=(view_a, view_b),
    ) == ("output_overlap", 0, 1)

    # 2. 4D NCHW three-way cat along dim=1 (channels):
    # parent (2, 96, 8, 8), strides (6144, 64, 8, 1), bf16.
    v_ch = ((2, 32, 8, 8), (6144, 64, 8, 1), 2, 0)
    ch_span = ((1 * 6144 + 31 * 64 + 7 * 8 + 7) + 1) * 2
    assert (
        validation.check_output_aliasing(
            [1, 1, 1],
            [0, 32 * 64 * 2, 64 * 64 * 2],
            [ch_span, ch_span, ch_span],
            (0, 1, 2),
            frozenset({0, 1, 2}),
            views=(v_ch, v_ch, v_ch),
        )
        is None
    )

    # 3. Even/odd interleaved slices (e.g. RoPE pairs): [::2] vs [1::2].
    v_step2 = ((128,), (2,), 2, 0)
    assert validation.strided_views_disjoint(0, v_step2, 2, v_step2) is True
    assert validation.strided_views_disjoint(0, v_step2, 1, v_step2) is False

    # 4. GCD period: stride 6 at offset 0 vs stride 4 at offset 1 (disjoint)
    #    vs offset 2 (overlaps at element 6).
    assert (
        validation.strided_views_disjoint(0, ((8,), (6,), 4, 0), 4, ((8,), (4,), 4, 0))
        is True
    )
    assert (
        validation.strided_views_disjoint(0, ((8,), (6,), 4, 0), 8, ((8,), (4,), 4, 0))
        is False
    )

    # 5. Non-zero descriptor offset and negative strides stay conservative.
    assert (
        validation.strided_views_disjoint(
            0, ((4, 4), (8, 1), 4, 1), 16, ((4, 4), (8, 1), 4, 0)
        )
        is False
    )
    assert (
        validation.strided_views_disjoint(
            0, ((0, 4), (1, -1), 4, 0), 16, ((4, 4), (8, 1), 4, 0)
        )
        is False
    )

    # 6. Input sharing storage with disjoint strided output is STILL refused.
    assert validation.check_output_aliasing(
        [0x1000, 0x1000],
        [0x1000, 0x1000 + 16384],
        [span, span],
        (1,),
        frozenset({1}),
        views=(view_a, view_b),
    ) == ("input_alias", 1, 0)

    # 7. Exact byte-set brute-force soundness oracle over small 2D/3D strided pairs.
    import itertools

    def exact_bytes(ptr, size, stride, elem):
        out = set()
        for idx in itertools.product(*(range(s) for s in size)):
            base = ptr + sum(i * st for i, st in zip(idx, stride, strict=True)) * elem
            for b in range(elem):
                out.add(base + b)
        return out

    oracle_views = [
        # (ptr, size, stride, elem)
        (0, (3, 4), (8, 1), 2),
        (8, (3, 4), (8, 1), 2),
        (6, (3, 4), (8, 1), 2),
        (0, (3, 3), (8, 1), 2),
        (6, (3, 3), (8, 1), 2),
        (0, (4, 3), (1, 8), 2),  # transposed inner/outer
        (6, (4, 3), (1, 8), 2),
        (0, (6,), (2,), 4),
        (4, (6,), (2,), 4),
        (2, (6,), (2,), 2),  # mixed dtype
        (0, (2, 2, 3), (12, 6, 1), 2),
        (6, (2, 2, 3), (12, 6, 1), 2),
        (4, (2, 2, 3), (12, 6, 1), 2),
        (0, (4,), (6,), 2),
        (2, (4,), (4,), 2),
        (4, (4,), (4,), 2),
        (0, (0, 4), (8, 1), 2),  # empty view
        (0, (1, 4), (8, 1), 2),  # size-1 outer dim
        (8, (3, 4), (0, 1), 2),  # broadcast stride-0 outer dim
    ]
    for a, b in itertools.product(oracle_views, oracle_views):
        pa, sa, sta, ea = a
        pb, sb, stb, eb = b
        claimed_disjoint = validation.strided_views_disjoint(
            pa, (sa, sta, ea, 0), pb, (sb, stb, eb, 0)
        )
        if claimed_disjoint:
            assert exact_bytes(pa, sa, sta, ea).isdisjoint(
                exact_bytes(pb, sb, stb, eb)
            ), (a, b)


def test_strided_disjoint_outputs_gpu_compiled_and_bridged(tmp_path):
    """End-to-end GPU verification of disjoint strided outputs in both:
    (1) torch.compile SwiGLU backward / inner-dim cat (MOSS Image pattern), and
    (2) bridge.composed_reduce_launch with disjoint vs overlapping strided outputs."""
    from cubecl_torch.testing.fixtures import run_python

    code = """
import torch.nn.functional as F
from cubecl_torch.compiler.plan import CUBEK_RULE
from cubecl_torch.runtime import bridge
from cubecl_torch.testing.fixtures import native_launches

# 1. SwiGLU forward + backward (Inductor lowers cat([d_gate, d_up], dim=-1)
#    as a single multi-output kernel writing two strided halves of one buffer).
torch.manual_seed(0)
x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
w1 = (torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
w2 = (torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
grad_out = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16)

def swiglu(inp, lin1_w, lin2_w):
    h = F.linear(inp, lin1_w)
    gate, up = h.chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, lin2_w)

# Eager reference
x_e = x.detach().clone().requires_grad_(True)
w1_e = w1.detach().clone().requires_grad_(True)
w2_e = w2.detach().clone().requires_grad_(True)
y_e = swiglu(x_e, w1_e, w2_e)
y_e.backward(grad_out)

# Compiled CubeCL
torch._dynamo.reset()
compiled = torch.compile(swiglu, backend=ci.compile_backend)
before = native_launches()
y_c = compiled(x, w1, w2)
y_c.backward(grad_out)
swiglu_launches = native_launches() - before

# 2. Direct 4D NCHW cat along channel dim=1 compiled into one multi-output kernel.
a = torch.randn(2, 16, 8, 8, device="cuda", dtype=torch.bfloat16)
b = torch.randn(2, 16, 8, 8, device="cuda", dtype=torch.bfloat16)
torch._dynamo.reset()
cat_fn = torch.compile(lambda u, v: torch.cat([u + 1.0, v * 2.0, u - v], dim=1), backend=ci.compile_backend)
cat_before = native_launches()
cat_got = cat_fn(a, b)
cat_launches = native_launches() - cat_before
cat_want = torch.cat([a + 1.0, b * 2.0, a - b], dim=1)

# 3. Bridged composed reduction with strided disjoint vs overlapping output slices.
rows, cols = 8, 64
c = lambda v: {"op": "constant", "value": v}
strided_idx = {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, c(2 * cols)]}, {"op": "reduction"}]}
buf_in = {"access": "read", "dtype": "float32", "size": [c(rows), c(cols)], "stride": [c(2 * cols), c(1)], "offset": c(0)}
buf_out = {"access": "write", "dtype": "float32", "size": [c(rows), c(cols)], "stride": [c(2 * cols), c(1)], "offset": c(0)}
desc = {
    "schema": 3,
    "index_dtype": "int64",
    "effects": {"rng": None, "mutation": False},
    "outer": c(rows),
    "reduction_extent": c(cols),
    "numel": c(rows),
    "scalars": [],
    "buffers": [buf_in, buf_out, buf_out],
    "ops": [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "index": strided_idx, "dtype": "float32", "semantic_dtype": "float32"},
        {"id": "s", "op": "reduction", "args": ["x"], "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
        {"id": "inv", "op": "constant", "args": [], "value": 1.0 / cols, "dtype": "float32", "semantic_dtype": "float32"},
        {"id": "m", "op": "mul", "args": ["s", "inv"], "dtype": "float32", "semantic_dtype": "float32"},
        {"id": "y1", "op": "sub", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
        {"id": "y2", "op": "add", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
        {"op": "store", "args": ["y1"], "buffer": 1, "index": strided_idx, "iteration_scope": "reduction", "dtype": "float32", "semantic_dtype": "float32"},
        {"op": "store", "args": ["y2"], "buffer": 2, "index": strided_idx, "iteration_scope": "reduction", "dtype": "float32", "semantic_dtype": "float32"},
    ],
}
layout = {
    "outer": {"dims": [rows], "strides": [2 * cols]},
    "reduction": {"dims": [cols], "strides": [1]},
    "offset": 0,
}
in_parent = torch.randn(rows, 2 * cols, device="cuda", dtype=torch.float32)
rx = in_parent[:, :cols]
parent = torch.empty(rows, 2 * cols, device="cuda", dtype=torch.float32)
out_left = parent[:, :cols]
out_right = parent[:, cols:]
bridge.composed_reduce_launch(desc, layout, (rx, out_left, out_right), CUBEK_RULE)
torch.cuda.synchronize()
mean = rx.mean(-1, keepdim=True)
bridge_ok = bool(
    torch.allclose(out_left, rx - mean, atol=1e-5, rtol=1e-5)
    and torch.allclose(out_right, rx + mean, atol=1e-5, rtol=1e-5)
)
overlap_refused = False
try:
    bridge.composed_reduce_launch(
        desc, layout, (rx, parent[:, :cols], parent[:, cols // 2 : cols // 2 + cols]), CUBEK_RULE
    )
except bridge.BridgeError as err:
    overlap_refused = "overlap" in str(err)

def rel_l2(a, b):
    a, b = a.float(), b.float()
    return float(((a - b).norm() / b.norm().clamp_min(1e-30)).item())

print(json.dumps({
    "swiglu_launches": swiglu_launches,
    "swiglu_y_rel": rel_l2(y_c, y_e),
    "swiglu_dx_rel": rel_l2(x.grad, x_e.grad),
    "swiglu_dw1_rel": rel_l2(w1.grad, w1_e.grad),
    "swiglu_dw2_rel": rel_l2(w2.grad, w2_e.grad),
    "cat_launches": cat_launches,
    "cat_ok": bool(torch.equal(cat_got, cat_want)),
    "bridge_ok": bridge_ok,
    "overlap_refused": overlap_refused,
}))
"""
    res = run_python(code, tmp_path)
    assert res["swiglu_launches"] >= 2, res
    assert res["swiglu_y_rel"] < 1e-2, res
    assert res["swiglu_dx_rel"] < 1e-2, res
    assert res["swiglu_dw1_rel"] < 1e-2, res
    assert res["swiglu_dw2_rel"] < 1e-2, res
    assert res["cat_launches"] >= 1, res
    assert res["cat_ok"] is True, res
    assert res["bridge_ok"] is True, res
    assert res["overlap_refused"] is True, res


def test_store_indices_confined_to_view_unit_and_oracle():
    """Verify store_indices_confined_to_view proves legitimate strided store
    ASTs confined while failing closed on unconfined/overlapping store ASTs."""
    import itertools

    c = lambda v: {"op": "constant", "value": v}  # noqa: E731
    lin = {"op": "linear"}
    red = {"op": "reduction"}

    # 1. MOSS Image SwiGLU backward cat([d_gate, d_up], dim=-1) store AST.
    moss_idx = {
        "op": "add",
        "args": [
            {
                "op": "mul",
                "args": [c(16384), {"op": "floor_div", "args": [lin, c(8192)]}],
            },
            {"op": "mod", "args": [lin, c(8192)]},
        ],
    }
    assert (
        validation.store_indices_confined_to_view(
            ({"index": moss_idx, "scope": "linear"},),
            (1, 4296, 8192),
            (70385664, 16384, 1),
            0,
            (),
            4296 * 8192,
        )
        is True
    )

    # 2. 4D NCHW cat along dim=1 (both coalesced and uncoalesced ASTs).
    nchw_coal = {
        "op": "add",
        "args": [
            {
                "op": "mul",
                "args": [c(6144), {"op": "floor_div", "args": [lin, c(2048)]}],
            },
            {"op": "mod", "args": [lin, c(2048)]},
        ],
    }
    nchw_uncoal = {
        "op": "add",
        "args": [
            {
                "op": "mul",
                "args": [c(6144), {"op": "floor_div", "args": [lin, c(2048)]}],
            },
            {
                "op": "mul",
                "args": [
                    c(64),
                    {
                        "op": "mod",
                        "args": [{"op": "floor_div", "args": [lin, c(64)]}, c(32)],
                    },
                ],
            },
            {
                "op": "mul",
                "args": [
                    c(8),
                    {
                        "op": "mod",
                        "args": [{"op": "floor_div", "args": [lin, c(8)]}, c(8)],
                    },
                ],
            },
            {"op": "mod", "args": [lin, c(8)]},
        ],
    }
    for ast in (nchw_coal, nchw_uncoal):
        assert (
            validation.store_indices_confined_to_view(
                ({"index": ast, "scope": "linear"},),
                (2, 32, 8, 8),
                (6144, 64, 8, 1),
                0,
                (),
                2 * 32 * 8 * 8,
            )
            is True
        )

    # 3. Dynamic scalar stride/size confinement.
    dyn_idx = {
        "op": "add",
        "args": [
            {
                "op": "mul",
                "args": [
                    {"op": "scalar", "slot": 1},
                    {"op": "floor_div", "args": [lin, {"op": "scalar", "slot": 0}]},
                ],
            },
            {"op": "mod", "args": [lin, {"op": "scalar", "slot": 0}]},
        ],
    }
    assert (
        validation.store_indices_confined_to_view(
            ({"index": dyn_idx, "scope": "linear"},),
            (8, 16),
            (32, 1),
            0,
            (16, 32),
            8 * 16,
        )
        is True
    )

    # 4. Fail-closed negative cases: flat linear over strided view, constant shift
    #    into gap, wrong stride, indirect value, missing write_indices, nonzero offset,
    #    and reduction var in linear scope.
    assert (
        validation.store_indices_confined_to_view(
            ({"index": lin, "scope": "linear"},), (4, 4), (8, 1), 0, (), 16
        )
        is False
    )
    shifted_gap = {
        "op": "add",
        "args": [
            {"op": "mul", "args": [c(8), {"op": "floor_div", "args": [lin, c(4)]}]},
            {"op": "mod", "args": [lin, c(4)]},
            c(4),
        ],
    }
    assert (
        validation.store_indices_confined_to_view(
            ({"index": shifted_gap, "scope": "linear"},), (4, 4), (8, 1), 0, (), 16
        )
        is False
    )
    assert (
        validation.store_indices_confined_to_view(
            ({"index": c(4), "scope": "linear"},), (4, 4), (8, 1), 0, (), 16
        )
        is False
    )
    assert (
        validation.store_indices_confined_to_view(
            ({"index": {"op": "value", "id": "idx0"}, "scope": "linear"},),
            (4, 4),
            (8, 1),
            0,
            (),
            16,
        )
        is False
    )
    assert (
        validation.store_indices_confined_to_view((), (4, 4), (8, 1), 0, (), 16)
        is False
    )
    assert (
        validation.store_indices_confined_to_view(
            ({"index": lin, "scope": "linear"},), (4, 4), (4, 1), 1, (), 16
        )
        is False
    )
    assert (
        validation.store_indices_confined_to_view(
            ({"index": red, "scope": "linear"},), (4, 4), (8, 1), 0, (), 4, 4
        )
        is False
    )

    # 4b. Signed int64 intermediate overflow and mul-by-0 short-circuit defenses.
    i64_overflow_bypass = {
        "op": "add",
        "args": [
            {"op": "mul", "args": [c(16), {"op": "floor_div", "args": [lin, c(8)]}]},
            {
                "op": "floor_div",
                "args": [
                    {
                        "op": "mul",
                        "args": [c(1 << 61), {"op": "mod", "args": [lin, c(8)]}],
                    },
                    c(1 << 61),
                ],
            },
        ],
    }
    assert (
        validation.store_indices_confined_to_view(
            ({"index": i64_overflow_bypass, "scope": "linear"},),
            (4, 8),
            (16, 1),
            0,
            (),
            32,
        )
        is False
    )
    cancelling_add_overflow = {
        "op": "add",
        "args": [c(1 << 62), c(1 << 62), c(-(1 << 62)), c(-(1 << 62))],
    }
    assert (
        validation.store_indices_confined_to_view(
            ({"index": cancelling_add_overflow, "scope": "linear"},),
            (4, 4),
            (8, 1),
            0,
            (),
            16,
        )
        is False
    )
    for bad_zero_mul in (
        {"op": "mul", "args": [c(0), {"op": "value", "id": "idx0"}]},
        {"op": "mul", "args": [c(0), {"op": "mul", "args": [c(1 << 62), lin]}]},
        {"op": "mul", "args": [c(0), red]},
    ):
        assert (
            validation.store_indices_confined_to_view(
                ({"index": bad_zero_mul, "scope": "linear"},),
                (4, 4),
                (8, 1),
                0,
                (),
                16,
                4,
            )
            is False
        )
    for bad_typed in (
        {"op": "constant", "value": False},
        {"op": "constant", "value": 0.0},
        {"op": "scalar", "slot": -1},
        {"op": "scalar", "slot": True},
    ):
        assert (
            validation.store_indices_confined_to_view(
                ({"index": bad_typed, "scope": "linear"},),
                (4, 4),
                (8, 1),
                0,
                (0, 0),
                16,
            )
            is False
        )

    # 5. Brute-force confinement oracle over small strided footprints.
    def eval_idx(node, lv, rv):
        op = node["op"]
        if op == "constant":
            return node["value"]
        if op == "linear":
            return lv
        if op == "reduction":
            return rv
        args = [eval_idx(a, lv, rv) for a in node["args"]]
        if op == "add":
            return sum(args)
        if op == "mul":
            p = 1
            for x in args:
                p *= x
            return p
        if op == "floor_div":
            return args[0] // args[1]
        if op == "mod":
            return args[0] % args[1]
        raise AssertionError(op)

    def footprint(size, stride):
        return {
            sum(i * st for i, st in zip(idx, stride, strict=True))
            for idx in itertools.product(*(range(s) for s in size))
        }

    # (size, stride, linear_bound, red_bound, scope, ast)
    oracle_cases = [
        (
            (4, 4),
            (8, 1),
            16,
            None,
            "linear",
            {
                "op": "add",
                "args": [
                    {
                        "op": "mul",
                        "args": [c(8), {"op": "floor_div", "args": [lin, c(4)]}],
                    },
                    {"op": "mod", "args": [lin, c(4)]},
                ],
            },
        ),
        ((4, 4), (8, 1), 16, None, "linear", lin),
        ((4, 4), (8, 1), 16, None, "linear", shifted_gap),
        ((4, 4), (8, 1), 16, None, "linear", {"op": "mul", "args": [c(2), lin]}),
        (
            (4, 4),
            (8, 1),
            4,
            4,
            "reduction",
            {"op": "add", "args": [{"op": "mul", "args": [c(8), lin]}, red]},
        ),
        (
            (4, 4),
            (8, 1),
            4,
            4,
            "reduction",
            {"op": "add", "args": [{"op": "mul", "args": [c(4), lin]}, red]},
        ),
        (
            (4, 4),
            (8, 1),
            4,
            4,
            "reduction",
            {"op": "add", "args": [{"op": "mul", "args": [c(8), lin]}, red, c(4)]},
        ),
        ((6,), (2,), 6, None, "linear", {"op": "mul", "args": [c(2), lin]}),
        ((6,), (2,), 6, None, "linear", lin),
        (
            (2, 2, 3),
            (12, 6, 1),
            12,
            None,
            "linear",
            {
                "op": "add",
                "args": [
                    {
                        "op": "mul",
                        "args": [c(12), {"op": "floor_div", "args": [lin, c(6)]}],
                    },
                    {
                        "op": "mul",
                        "args": [
                            c(6),
                            {
                                "op": "mod",
                                "args": [
                                    {"op": "floor_div", "args": [lin, c(3)]},
                                    c(2),
                                ],
                            },
                        ],
                    },
                    {"op": "mod", "args": [lin, c(3)]},
                ],
            },
        ),
    ]
    for size, stride, l_bound, r_bound, scope, ast in oracle_cases:
        claimed = validation.store_indices_confined_to_view(
            ({"index": ast, "scope": scope},), size, stride, 0, (), l_bound, r_bound
        )
        if claimed:
            fp = footprint(size, stride)
            r_vals = range(r_bound) if scope == "reduction" else (0,)
            for lv in range(l_bound):
                for rv in r_vals:
                    off = eval_idx(ast, lv, rv)
                    assert off in fp, (size, stride, ast, lv, rv, off)


def test_unconfined_store_over_disjoint_strided_views_refused(tmp_path):
    """Negative regression: direct compile_descriptor and public
    bridge.composed_reduce_launch with two disjoint strided output views whose
    descriptor store expressions address overlapping bytes within their bounding
    spans MUST be refused as aliasing violations, while properly confined
    strided stores succeed."""
    from cubecl_torch.testing.fixtures import run_python

    code = """
from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import CUBEK_RULE, PhysicalCandidate
from cubecl_torch.runtime import bridge
from cubecl_torch.runtime.artifact import KernelArtifact
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel

c = lambda v: {"op": "constant", "value": v}
lin = {"op": "linear"}
red = {"op": "reduction"}

strided_pw_idx = {
    "op": "add",
    "args": [
        {"op": "mul", "args": [c(8), {"op": "floor_div", "args": [lin, c(4)]}]},
        {"op": "mod", "args": [lin, c(4)]},
    ],
}
shifted_overlap_idx = {
    "op": "add",
    "args": [
        {"op": "mul", "args": [c(8), {"op": "floor_div", "args": [lin, c(4)]}]},
        {"op": "mod", "args": [lin, c(4)]},
        c(4),
    ],
}

def make_pw_desc(store1_idx):
    buf_in = {"access": "read", "dtype": "float32", "size": [c(4), c(4)], "stride": [c(4), c(1)], "offset": c(0)}
    buf_out = {"access": "write", "dtype": "float32", "size": [c(4), c(4)], "stride": [c(8), c(1)], "offset": c(0)}
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": c(16),
        "scalars": [],
        "buffers": [buf_in, buf_out, buf_out],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "index": lin, "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "one", "op": "constant", "args": [], "value": 1.0, "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "two", "op": "constant", "args": [], "value": 2.0, "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "y1", "op": "add", "args": ["x", "one"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "y2", "op": "add", "args": ["x", "two"], "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "args": ["y1"], "buffer": 1, "index": store1_idx, "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "args": ["y2"], "buffer": 2, "index": strided_pw_idx, "dtype": "float32", "semantic_dtype": "float32"},
        ],
    }

plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
parent = torch.zeros(4, 8, device="cuda", dtype=torch.float32)
left, right = parent[:, :4], parent[:, 4:]

# 1. Legitimate strided store on both outputs: accepted & exact, contract round-trips.
good_comp = compile_descriptor(make_pw_desc(strided_pw_idx), plan)
rt_art = KernelArtifact.from_contract(good_comp.artifact.contract(), good_comp.artifact.ptx)
good_kern = LoadedKernel(rt_art)
good_kern((), x, left, right)
torch.cuda.synchronize()
good_ok = bool(torch.equal(left, x + 1.0) and torch.equal(right, x + 2.0))

# 2. Stripped contract (no write_indices / loop_bounds): fails closed -> alias refused!
stripped_c = good_comp.artifact.contract()
for t in stripped_c["tensors"]:
    t.pop("write_indices", None)
stripped_c.pop("loop_bounds", None)
stripped_kern = LoadedKernel(KernelArtifact.from_contract(stripped_c, good_comp.artifact.ptx))
stripped_refused = False
try:
    stripped_kern((), x, left, right)
except LaunchContractError as err:
    stripped_refused = err.kind == "alias"

# 3. Direct compile_descriptor with flat linear store on strided output 1 (overlaps right at 4..7): refused!
flat_kern = LoadedKernel(compile_descriptor(make_pw_desc(lin), plan).artifact)
flat_refused = False
try:
    flat_kern((), x, left, right)
except LaunchContractError as err:
    flat_refused = err.kind == "alias"

# 4. Direct compile_descriptor with +4 shifted store on output 1 (overwrites right directly): refused!
shift_kern = LoadedKernel(compile_descriptor(make_pw_desc(shifted_overlap_idx), plan).artifact)
shift_refused = False
try:
    shift_kern((), x, left, right)
except LaunchContractError as err:
    shift_refused = err.kind == "alias"

# 5. Public bridge.composed_reduce_launch with overlapping store AST over disjoint strided views: refused!
rows, cols = 8, 64
good_ridx = {"op": "add", "args": [{"op": "mul", "args": [lin, c(2 * cols)]}, red]}
bad_stride_ridx = {"op": "add", "args": [{"op": "mul", "args": [lin, c(cols)]}, red]}
bad_shift_ridx = {"op": "add", "args": [{"op": "mul", "args": [lin, c(2 * cols)]}, red, c(cols)]}
buf_in_r = {"access": "read", "dtype": "float32", "size": [c(rows), c(cols)], "stride": [c(2 * cols), c(1)], "offset": c(0)}
buf_out_r = {"access": "write", "dtype": "float32", "size": [c(rows), c(cols)], "stride": [c(2 * cols), c(1)], "offset": c(0)}

def make_comp_desc(store1_idx):
    return {
        "schema": 3,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "outer": c(rows),
        "reduction_extent": c(cols),
        "numel": c(rows),
        "scalars": [],
        "buffers": [buf_in_r, buf_out_r, buf_out_r],
        "ops": [
            {"id": "x", "op": "load", "args": [], "buffer": 0, "index": good_ridx, "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "s", "op": "reduction", "args": ["x"], "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
            {"id": "inv", "op": "constant", "args": [], "value": 1.0 / cols, "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "m", "op": "mul", "args": ["s", "inv"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "y1", "op": "sub", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
            {"id": "y2", "op": "add", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "args": ["y1"], "buffer": 1, "index": store1_idx, "iteration_scope": "reduction", "dtype": "float32", "semantic_dtype": "float32"},
            {"op": "store", "args": ["y2"], "buffer": 2, "index": good_ridx, "iteration_scope": "reduction", "dtype": "float32", "semantic_dtype": "float32"},
        ],
    }

layout = {
    "outer": {"dims": [rows], "strides": [2 * cols]},
    "reduction": {"dims": [cols], "strides": [1]},
    "offset": 0,
}
in_parent = torch.randn(rows, 2 * cols, device="cuda", dtype=torch.float32)
rx = in_parent[:, :cols]
out_parent = torch.empty(rows, 2 * cols, device="cuda", dtype=torch.float32)
r_left, r_right = out_parent[:, :cols], out_parent[:, cols:]

bridge_bad_stride_refused = False
try:
    bridge.composed_reduce_launch(make_comp_desc(bad_stride_ridx), layout, (rx, r_left, r_right), CUBEK_RULE)
except bridge.BridgeError as err:
    bridge_bad_stride_refused = "overlap" in str(err)

bridge_bad_shift_refused = False
try:
    bridge.composed_reduce_launch(make_comp_desc(bad_shift_ridx), layout, (rx, r_left, r_right), CUBEK_RULE)
except bridge.BridgeError as err:
    bridge_bad_shift_refused = "overlap" in str(err)

print(json.dumps({
    "good_ok": good_ok,
    "stripped_refused": stripped_refused,
    "flat_refused": flat_refused,
    "shift_refused": shift_refused,
    "bridge_bad_stride_refused": bridge_bad_stride_refused,
    "bridge_bad_shift_refused": bridge_bad_shift_refused,
}))
"""
    res = run_python(code, tmp_path)
    assert res == {
        "good_ok": True,
        "stripped_refused": True,
        "flat_refused": True,
        "shift_refused": True,
        "bridge_bad_stride_refused": True,
        "bridge_bad_shift_refused": True,
    }, res


def test_metadata_eviction_invalidates_completion_and_preserves_cross_stream_readiness():
    """Evicting a completed metadata key must invalidate completion for that
    generation: re-inserting the key on a delayed stream creates a fresh
    incomplete _MetadataEntry whose ready event a concurrent stream waits on,
    and FastDispatcher only re-registers after the new generation completes."""
    from cubecl_torch.testing.test_contracts_scalar_values import add_scalar

    sem = add_scalar()
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    artifact = compile_descriptor(sem, plan).artifact
    lk = LoadedKernel(artifact, device=0)
    cap = launch.MAX_METADATA_CACHE

    x = torch.ones(4096, device="cuda:0", dtype=torch.float32)
    y_a = torch.empty_like(x)
    y_b = torch.empty_like(x)
    alpha0 = 1.25

    # 1. Warm key K0 until its generation is marked complete and fast-dispatched.
    lk((4096, alpha0), x, y_a)
    torch.cuda.synchronize(0)
    lk((4096, alpha0), x, y_a)
    torch.cuda.synchronize(0)
    assert len(lk._metadata_snap) == 1
    k0, entry_gen1 = next(iter(lk._metadata_snap.items()))
    assert entry_gen1.complete is True
    dyn_hits_before = lk._fast_stats()[1]
    fallbacks_before = lk._fast_stats()[2]
    lk((4096, alpha0), x, y_a)
    torch.cuda.synchronize(0)
    assert lk._fast_stats()[1] > dyn_hits_before
    assert lk._fast_stats()[2] == fallbacks_before

    # 2. Force eviction of K0 from BOTH _metadata (cap 256) and FastDispatcher
    # (cap 256) by warming distinct float64 scalar keys in batches smaller than
    # cap so every key completes while still in _metadata and registers into
    # FastDispatcher, evicting K0 from both caches.
    batch = 64
    total_evict = cap + 32
    for base in range(1, total_evict + 1, batch):
        hi = min(base + batch, total_evict + 1)
        for i in range(base, hi):
            lk((4096, 10.0 + 0.01 * i), x, y_a)
        torch.cuda.synchronize(0)
        for i in range(base, hi):
            lk((4096, 10.0 + 0.01 * i), x, y_a)
    torch.cuda.synchronize(0)
    assert k0 not in lk._metadata_snap
    assert len(lk._metadata) == cap
    assert len(lk._metadata_snap) == cap
    assert lk._fast_stats()[3] == cap

    # 3. Re-insert K0 after eviction: eviction must have invalidated completion
    # so a brand-new incomplete _MetadataEntry is created.
    stream_a = torch.cuda.Stream(device=0)
    stream_b = torch.cuda.Stream(device=0)
    with torch.cuda.stream(stream_a):
        entry_gen2 = lk._info_entry(k0)
    assert entry_gen2 is not entry_gen1
    assert entry_gen2.complete is False

    # Attach a deterministic in-flight CUDA event on stream A so ready.query()
    # is guaranteed False when stream B launches (pageable H2D in torch.tensor
    # can otherwise finish before stream B runs).
    delayed_ready = torch.cuda.Event()
    with torch.cuda.stream(stream_a):
        torch.cuda._sleep(100_000_000)
        delayed_ready.record(stream_a)
    entry_gen2.ready = delayed_ready

    waits_observed = []
    orig_wait = torch.cuda.Stream.wait_event

    def tracked_wait(self_stream, event):
        waits_observed.append((self_stream.cuda_stream, event))
        return orig_wait(self_stream, event)

    torch.cuda.Stream.wait_event = tracked_wait
    try:
        # 4. Stream B immediately launches K0 while entry_gen2 is still pending:
        # _enqueue must wait on entry_gen2.ready, keep complete == False, and
        # NOT register into FastDispatcher prematurely.
        dyn_hits_mid = lk._fast_stats()[1]
        with torch.cuda.stream(stream_b):
            lk((4096, alpha0), x, y_b)
        assert entry_gen2.complete is False
        assert lk._fast_stats()[1] == dyn_hits_mid
        stream_b.synchronize()
        stream_a.synchronize()
    finally:
        torch.cuda.Stream.wait_event = orig_wait

    assert any(
        s_ptr == stream_b.cuda_stream and ev is delayed_ready
        for s_ptr, ev in waits_observed
    ), "stream B did not wait on re-inserted metadata generation's ready event"
    torch.testing.assert_close(y_b, torch.full_like(y_b, 1.0 + alpha0))

    # 5. Once stream A has finished, next call marks gen2 complete & re-registers fast.
    lk((4096, alpha0), x, y_a)
    assert entry_gen2.complete is True
    dyn_hits_after = lk._fast_stats()[1]
    fallbacks_after = lk._fast_stats()[2]
    lk((4096, alpha0), x, y_a)
    torch.cuda.synchronize(0)
    assert lk._fast_stats()[1] > dyn_hits_after
    assert lk._fast_stats()[2] == fallbacks_after
    torch.testing.assert_close(y_a, torch.full_like(y_a, 1.0 + alpha0))


def test_prepared_batch_survives_metadata_fifo_eviction_and_exit_under_pressure():
    """LoadedKernel.prepared() retains ownership of its metadata tensor across
    FIFO eviction, and record_stream keeps it valid after prepared() exits while
    batch() launches are still queued on a delayed stream."""
    from cubecl_torch.testing.test_contracts_scalar_values import add_scalar

    sem = add_scalar()
    plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    artifact = compile_descriptor(sem, plan).artifact
    lk = LoadedKernel(artifact, device=0)
    cap = launch.MAX_METADATA_CACHE

    x = torch.ones(4096, device="cuda:0", dtype=torch.float32)
    y = torch.empty_like(x)
    y_evict = torch.empty_like(x)
    alpha0 = 2.75

    delayed = torch.cuda.Stream(device=0)
    evict_stream = torch.cuda.Stream(device=0)

    # Allocate alpha0's metadata on evict_stream so post-exit churn on
    # evict_stream genuinely tests cross-stream record_stream(delayed) safety
    # (if record_stream were missing, evict_stream would immediately recycle
    # alpha0's metadata block while delayed's batch(32) is still queued).
    with torch.cuda.stream(evict_stream):
        lk((4096, alpha0), x, y_evict)
    evict_stream.synchronize()
    k0 = next(iter(lk._metadata_snap.keys()))

    with torch.cuda.stream(delayed):
        torch.cuda._sleep(15_000_000)
        with lk.prepared((4096, alpha0), x, y):
            # Evict alpha0's metadata entry on evict_stream while prepared() is open.
            with torch.cuda.stream(evict_stream):
                for i in range(1, cap + 32):
                    lk((4096, 100.0 + 0.01 * i), x, y_evict)
            evict_stream.synchronize()
            assert k0 not in lk._metadata_snap
            assert len(lk._metadata) == cap
            # Pressure _metadata_pool on evict_stream while prepared() holds entry.
            with torch.cuda.stream(evict_stream), launch._use_metadata_pool(0):
                for _ in range(32):
                    torch.full((16,), 0xDEAD, dtype=torch.uint64, device="cuda:0")
            evict_stream.synchronize()
            y.zero_()
            lk.batch(32)
    # prepared() has exited (self._prepared = None) while 32 batch launches
    # remain queued behind the sleep on `delayed`. Churn _metadata_pool on
    # evict_stream (the allocating stream, NOT delayed) to verify record_stream.
    with torch.cuda.stream(evict_stream), launch._use_metadata_pool(0):
        for _ in range(64):
            torch.full((16,), 0xBEEF, dtype=torch.uint64, device="cuda:0")
    evict_stream.synchronize()

    delayed.synchronize()
    torch.testing.assert_close(y, torch.full_like(y, 1.0 + alpha0))


def test_metadata_retention_bounded_under_changing_float64_scalars_and_signed_zero(
    tmp_path,
):
    """Per-step changing float64 runtime scalars (e.g. decaying lr in an
    optimizer step, plus +0.0/-0.0 InfoBuilder identity) keep CUDA metadata
    allocations and reserved memory strictly bounded without re-tuning."""
    from cubecl_torch.testing.fixtures import run_python

    code = r"""
import gc, json, math, torch
from cubecl_torch.inductor import tuning
from cubecl_torch.runtime import launch, native

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
cap = launch.MAX_METADATA_CACHE

# 1. Compiled optimizer-like step with 1,500 distinct per-step float64 lr values.
def opt_step(w, g, lr):
    return w - g * lr

c_opt = torch.compile(opt_step, backend=ci.compile_backend, dynamic=True)
w = torch.randn(4096, device=dev, dtype=torch.float32)
g = torch.randn(4096, device=dev, dtype=torch.float32)
_ = c_opt(w, g, 0.01)
torch.cuda.synchronize(dev)
gc.collect()
baseline_alloc = torch.cuda.memory_allocated(dev)

mems = {}
for step in range(1500):
    lr = 1e-3 * (0.9995 ** step)
    out = c_opt(w, g, lr)
    if step in (300, 900, 1499):
        torch.cuda.synchronize(dev)
        gc.collect()
        assert torch.allclose(out, w - g * lr, atol=1e-6, rtol=1e-6)
        mems[step] = (torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev))

opt_aks = [
    ak for ak in tuning.CACHE.values() if hasattr(ak.last.kernel, "_metadata")
]
assert opt_aks, "expected native LoadedKernel for opt_step"
ak = opt_aks[-1]
lk = ak.last.kernel

# 2. Signed-zero (+0.0 vs -0.0) InfoBuilder identity produces distinct metadata keys
# and distinct encoded metadata words (canonical float64 bit pattern).
before_keys = set(lk._metadata_snap.keys())
_ = c_opt(w, g, 0.0)
after_pos = set(lk._metadata_snap.keys()) - before_keys
_ = c_opt(w, g, -0.0)
after_neg = set(lk._metadata_snap.keys()) - before_keys - after_pos
assert len(after_pos) == 1 and len(after_neg) == 1
k_pos = next(iter(after_pos))
k_neg = next(iter(after_neg))
signed_zero_distinct = (
    k_pos != k_neg
    and native.metadata_words(*k_pos) != native.metadata_words(*k_neg)
    and math.copysign(1.0, 0.0) != math.copysign(1.0, -0.0)
)

# 3. Composed CubeK reduction with 350 distinct float64 scalars stays flat.
def rms_scale(x, weight, sc):
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * weight * sc

c_rms = torch.compile(rms_scale, backend=ci.compile_backend)
xr = torch.randn(64, 2048, device=dev, dtype=torch.float32)
wr = torch.randn(2048, device=dev, dtype=torch.float32)
_ = c_rms(xr, wr, 1.0)
torch.cuda.synchronize(dev)
gc.collect()
rms_alloc_start = torch.cuda.memory_allocated(dev)
for step in range(350):
    sc = 1.0 + 0.001 * step
    r_out = c_rms(xr, wr, sc)
torch.cuda.synchronize(dev)
assert torch.allclose(r_out, rms_scale(xr, wr, 1.0 + 0.001 * 349), atol=1e-4, rtol=1e-4)
del r_out
gc.collect()
rms_alloc_end = torch.cuda.memory_allocated(dev)
composed_fast_hits = max(
    (
        ak._fast_stats()[0] + ak._fast_stats()[1]
        for ak in tuning.CACHE.values()
        if type(ak.last.kernel).__name__ == "ComposedKernel"
    ),
    default=0,
)

print(json.dumps({
    "cap": cap,
    "baseline_alloc": baseline_alloc,
    "alloc_300": mems[300][0],
    "alloc_900": mems[900][0],
    "alloc_1499": mems[1499][0],
    "reserved_300": mems[300][1],
    "reserved_1499": mems[1499][1],
    "meta_len": len(lk._metadata),
    "meta_snap_len": len(lk._metadata_snap),
    "layout_len": len(lk._layouts),
    "sel_len": len(ak._selections),
    "lk_fast_entries": lk._fast_stats()[3],
    "ak_fast_entries": ak._fast_stats()[3],
    "signed_zero_distinct": signed_zero_distinct,
    "rms_alloc_delta": rms_alloc_end - rms_alloc_start,
    "composed_fast_hits": composed_fast_hits,
}))
"""
    res = run_python(code, tmp_path)
    cap = res["cap"]
    assert res["meta_len"] <= cap, res
    assert res["meta_snap_len"] <= cap, res
    assert res["layout_len"] == 1, res
    assert res["sel_len"] == 1, res
    assert res["lk_fast_entries"] <= cap, res
    assert res["ak_fast_entries"] <= cap, res
    # Hard ceiling: at most cap entries in _metadata + cap entries in FastDispatcher
    # (512-byte allocator granularity per small metadata tensor + tiny slack).
    max_expected_alloc = res["baseline_alloc"] + (cap * 2 + 16) * 512
    assert res["alloc_1499"] <= max_expected_alloc, res
    # Allow at most one 2 MiB small-pool segment boundary crossing as FastDispatcher fills.
    assert res["reserved_1499"] - res["reserved_300"] <= 2 * 1024 * 1024, res
    assert res["signed_zero_distinct"] is True, res
    assert res["rms_alloc_delta"] <= 4096, res
    assert res["composed_fast_hits"] >= 300, res
