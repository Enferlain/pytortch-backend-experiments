"""Ported live selection/cache contracts from the frozen gates (contract_inventory.md).

Sources: stage5/proof_controls.py, stage5/cache_probe.py, stage5/controls.py,
stage5/launch_controls.py, stage5/components.py.
"""

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

TUNING_PRELUDE = """
import json, sys
from cubecl_torch.runtime import guard, trace
guard.install()
import torch
from cubecl_torch.inductor import kernels, tuning
from cubecl_torch.testing.fixtures import captured
"""


def test_deterministic_cold_cache_and_failed_selection_retry(tmp_path):
    code = """
tuning.POINTWISE_DETERMINISTIC = False
cold = captured("add-float32")
next(o for o in cold["ops"] if o["op"] == "constant")["value"] = 1.125
x = torch.randn(1001, device="cuda")
y = torch.empty_like(x)
c = tuning.compile_kernel(cold, 0)
state = torch.cuda.get_rng_state().clone()
torch.use_deterministic_algorithms(True)
with trace.scoped():
    start = len(trace.EVENTS)
    try:
        c((1001,), x, y)
    finally:
        torch.use_deterministic_algorithms(False)
    events = [e["event"] for e in list(trace.EVENTS)[start:]]
exact = torch.equal(y, x + 1.125)
rng = torch.equal(state, torch.cuda.get_rng_state())

retry_semantic = captured("add-float32")
next(o for o in retry_semantic["ops"] if o["op"] == "constant")["value"] = 1.0625
retry = tuning.compile_kernel(retry_semantic, 0)
original = retry.select
attempts = []
def fail_once(key, key_data, *args):
    assert isinstance(key_data, dict)
    attempts.append(key)
    if len(attempts) == 1:
        raise RuntimeError("injected profiler failure")
    return original(key, key_data, *args)
retry.select = fail_once
torch.use_deterministic_algorithms(True)
try:
    try:
        retry((1001,), x, y)
        observed = None
    except RuntimeError as error:
        observed = str(error)
    retry((1001,), x, y)
finally:
    torch.use_deterministic_algorithms(False)
print(json.dumps({
    "deterministic_baseline": "deterministic_baseline" in events,
    "tuned": "tune" in events,
    "exact": exact, "rng": rng,
    "observed": observed,
    "same_key": len(attempts) == 2 and attempts[0] == attempts[1],
    "retry_exact": torch.equal(y, x + 1.0625),
}))
"""
    result = run_python(code, tmp_path, prelude=TUNING_PRELUDE)
    assert result == {
        "deterministic_baseline": True,
        "tuned": False,
        "exact": True,
        "rng": True,
        "observed": "injected profiler failure",
        "same_key": True,
        "retry_exact": True,
    }


CACHE_PROBE = """
tuning.POINTWISE_DETERMINISTIC = False
c = tuning.compile_kernel(captured("add-float32"), 0)
x = torch.randn(1001, device="cuda")
y = torch.empty_like(x)
with trace.scoped():
    start = len(trace.EVENTS)
    c((1001,), x, y)
    events = list(trace.EVENTS)[start:]
guard.state("after_cache_probe")
print(json.dumps({
    "exact": torch.allclose(y, x + 1),
    "compiles": kernels.COMPILER_INVOCATIONS,
    "tuning_cache_hit": any(e["event"] == "tuning_cache_hit" for e in events),
    "artifact_hits": [e["cache_hit"] for e in events if e["event"] == "artifact"],
}))
"""


def test_fresh_process_reload_reuses_artifacts_and_selection(tmp_path):
    first = run_python(CACHE_PROBE, tmp_path, prelude=TUNING_PRELUDE)
    assert first["exact"] and first["compiles"] > 0
    second = run_python(CACHE_PROBE, tmp_path, prelude=TUNING_PRELUDE)
    assert second["exact"] and second["compiles"] == 0
    assert second["tuning_cache_hit"] and all(second["artifact_hits"])


def test_backend_dynamic_buckets_streams_dropout_and_rank0(tmp_path):
    code = """
from functools import partial
from cubecl_torch.inductor import kernels, tuning
compiled = torch.compile(lambda x: x + 1, backend=ci.compile_backend, fullgraph=True, dynamic=True)
counts = []
for n in (257, 259, 1001, 4099, 4101):
    before = kernels.COMPILER_INVOCATIONS
    x = torch.randn(n, device="cuda")
    assert torch.allclose(compiled(x), x + 1)
    counts.append(kernels.COMPILER_INVOCATIONS - before)

stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    torch.cuda._sleep(3000000)
    x = torch.randn(1048583, device="cuda")
    expected = x + 1
    out = compiled(x)
    del x
    trash = [torch.empty(1048583, device="cuda") for _ in range(8)]
    done = torch.cuda.Event()
    done.record()
torch.cuda.current_stream().wait_event(done)
stream_ok = torch.allclose(out, expected)

f = lambda x: torch.nn.functional.dropout(torch.sin(x) + 1, 0.25, True)
a = torch.compile(f, backend=partial(ci.compile_backend, tuning="baseline"), fullgraph=True, dynamic=True)
b = torch.compile(f, backend=ci.compile_backend, fullgraph=True, dynamic=True)
x = torch.randn(257, device="cuda")
state = torch.cuda.get_rng_state().clone()
ya = a(x)
after_a = torch.cuda.get_rng_state().clone()
torch.cuda.set_rng_state(state)
yb = b(x)
after_b = torch.cuda.get_rng_state().clone()

rank0 = torch.compile(lambda z: z + 1, backend=ci.compile_backend, fullgraph=True, dynamic=True)
z = torch.randn((), device="cuda")
from cubecl_torch.testing.fixtures import native_launches
launches = native_launches()
rank0_ok = torch.allclose(rank0(z), z + 1)
rank0_launched = native_launches() > launches
hits = sum(c.selection_hits for c in tuning.CACHE.values())
rank0(z)
print(json.dumps({
    "counts": counts,
    "stream": stream_ok,
    "dropout_exact": torch.equal(ya, yb),
    "rng_advance_equal": torch.equal(after_a, after_b),
    "rank0": rank0_ok,
    "rank0_launched": rank0_launched,
    "selection_hit": sum(c.selection_hits for c in tuning.CACHE.values()) > hits,
}))
"""
    result = run_python(code, tmp_path)
    counts = result.pop("counts")
    assert counts[1] == counts[2] == counts[4] == 0, counts
    assert all(result.values()), result


def test_every_catalog_plan_tails_and_rejections():
    """stage5/components.py: each enabled plan, ten tails, three dtypes."""
    from cubecl_torch.compiler.column_plan import STRATEGY as COLUMN
    from cubecl_torch.compiler.column_plan import semantic_reason as column_reason
    from cubecl_torch.compiler.final_plan import STRATEGY as FINAL9
    from cubecl_torch.compiler.final_plan import semantic_reason
    from cubecl_torch.compiler.plan import catalog
    from cubecl_torch.inductor.legality import reason
    from cubecl_torch.testing.fixtures import captured, physical

    torch.manual_seed(6142)
    checked = 0
    for dtype in ("float32", "float16", "bfloat16"):
        td = getattr(torch, dtype)
        tolerance = {
            "float32": (2e-5, 2e-5),
            "float16": (0.002, 0.001),
            "bfloat16": (0.016, 0.008),
        }[dtype]
        for family in ("add", "row_sum"):
            semantic = captured(f"{family}-{dtype}")
            for plan in catalog():
                if (family == "add") != ("pointwise" in plan.strategy):
                    continue
                if dtype == "float32" and plan.vector_width > 4:
                    continue
                if plan.strategy in (FINAL9, COLUMN):
                    assert (
                        semantic_reason if plan.strategy == FINAL9 else column_reason
                    )(semantic)
                    continue
                k = physical(
                    semantic,
                    plan.strategy,
                    plan.workgroup,
                    plan.vector_width,
                    plan.elements_per_unit,
                    plan.outputs_per_workgroup,
                    plan.plane_width,
                    private_accumulators=plan.private_accumulators,
                    private_merge=plan.private_merge,
                )
                if plan.strategy == "independent_planes":
                    assert k.kernel.attributes["static_shared_bytes"] == 0
                for n in (0, 1, 31, 32, 33, 255, 256, 257, 4099, 65539):
                    outer = (
                        (1 if plan.vector_width > 1 and n % plan.vector_width else 3)
                        if family == "row_sum"
                        else 1
                    )
                    x = (
                        (torch.arange(outer * n, device="cuda") % 17 - 8).to(td) / 8
                    ).reshape((outer, n) if family == "row_sum" else (n,))
                    if family == "row_sum":
                        x = x.as_strided((outer, n), (n, 1))
                    y = torch.empty(
                        outer if family == "row_sum" else n, device="cuda", dtype=td
                    )
                    scalars, expected = (
                        ((n, outer), x.view(outer, n).sum(-1))
                        if family == "row_sum"
                        else ((n,), x + 1)
                    )
                    why = reason(plan, semantic, scalars, (x, y), k.kernel.resources)
                    if plan.vector_width > 1 and why:
                        with pytest.raises(ValueError) as error:
                            k(scalars, x, y)
                        assert why in str(error.value)
                        continue
                    k(scalars, x, y)
                    torch.testing.assert_close(
                        y,
                        expected,
                        rtol=tolerance[0],
                        atol=tolerance[1],
                        equal_nan=True,
                    )
                    checked += 1
    assert checked > 300


def test_injected_timings_drive_selection(tmp_path):
    code = """
from cubecl_torch.compiler.plan import PhysicalCandidate
target = PhysicalCandidate("vector_pointwise", (128, 1, 1), 4).identity
tuning.INJECTED_TIMINGS = lambda identity, round_id: [1.0 if identity == target else 10.0] * 5
c = tuning.compile_kernel(captured("add-float32"), 0)
x = torch.randn(4096, device="cuda")
y = torch.empty_like(x)
c((4096,), x, y)
print(json.dumps({"winner": [p.identity for p in c.selections.values()], "exact": torch.equal(y, x + 1)}))
"""
    result = run_python(code, tmp_path, prelude=TUNING_PRELUDE)
    from cubecl_torch.compiler.plan import PhysicalCandidate

    assert result["exact"]
    assert result["winner"] == [
        PhysicalCandidate("vector_pointwise", (128, 1, 1), 4).identity
    ]


def test_selection_compares_with_the_baseline_round_by_round(tmp_path):
    """Bead 4z8.28: a per-round clock factor (round 0 at 2.5x, as a cold SM
    clock) moves every candidate together. A plan 1% faster in every round wins;
    one that is slower than the baseline in one round does not. Near-equal plans
    that split the round wins do not keep the baseline."""
    code = """
from cubecl_torch.compiler.plan import PhysicalCandidate
base = PhysicalCandidate("scalar_pointwise_baseline").identity
target = PhysicalCandidate("vector_pointwise", (128, 1, 1), 4).identity
rivals = {
    PhysicalCandidate("vector_pointwise", (256, 1, 1), 4).identity: (0.85, 0.95, 0.95),
    PhysicalCandidate("vector_pointwise", (64, 1, 1), 4).identity: (0.95, 0.85, 0.95),
}
CLOCK = (2.5, 1.0, 1.1)
def table(margins, split=False, spread=0.1):
    def timings(identity, r):
        if identity == base:
            ms = 1.0
        elif identity == target:
            ms = 1.0 - margins[r]
        elif split and identity in rivals:
            ms = rivals[identity][r]
        else:
            ms = 1.5
        # By default samples spread far wider than the 1% margin, as at
        # short kernels; tight samples isolate the split round wins.
        steps = (-1.0, -0.5, 0.0, 0.5, 1.0)
        return [CLOCK[r] * ms * (1 + spread * f) for f in steps]
    return timings
winners = []
cases = (
    (1.25, (0.01, 0.01, 0.01), False, 0.1),
    (1.375, (0.01, -0.002, 0.01), False, 0.1),
    (1.5, (0.1, 0.1, 0.1), True, 0.001),
)
legal = []
for constant, margins, split, spread in cases:
    tuning.INJECTED_TIMINGS = table(margins, split, spread)
    semantic = captured("add-float32")
    next(o for o in semantic["ops"] if o["op"] == "constant")["value"] = constant
    c = tuning.compile_kernel(semantic, 0)
    x = torch.randn(4096, device="cuda")
    y = torch.empty_like(x)
    c((4096,), x, y)
    winners.append([p.identity for p in c.selections.values()])
    legal.append(all(
        r in [p.identity for plans, _ in c._legality.values() for p in plans]
        for r in [target, *rivals]
    ))
print(json.dumps({"winners": winners, "legal": legal}))
"""
    result = run_python(code, tmp_path, prelude=TUNING_PRELUDE)
    from cubecl_torch.compiler.plan import PhysicalCandidate

    assert result["legal"] == [True] * 3
    assert result["winners"] == [
        [PhysicalCandidate("vector_pointwise", (128, 1, 1), 4).identity],
        [PhysicalCandidate("scalar_pointwise_baseline").identity],
        [PhysicalCandidate("vector_pointwise", (128, 1, 1), 4).identity],
    ]


SUM_SEMANTIC = {
    "schema": 3,
    "ops": [
        {"id": "r", "op": "reduction", "reduction_type": "sum", "args": []},
        {"op": "store", "args": ["r"]},
    ],
}


def test_sum_corruption_guard_scales_with_the_output():
    """Bead 4z8.29: a reordered float sum passes; a dropped term does not."""
    from cubecl_torch.inductor import tuning

    expected = torch.tensor([200.0, 0.0588, -150.0])
    # kohaku rms_norm backward: a cancelling row moves by ~4e-5 under another order.
    tuning.compare(expected + torch.tensor([0.0, 4.2e-5, 0.0]), expected, SUM_SEMANTIC)
    with pytest.raises(AssertionError, match="corruption guard"):
        tuning.compare(expected + torch.tensor([0.0, 1.0, 0.0]), expected, SUM_SEMANTIC)
    # Never tighter than the elementwise tolerance it replaces.
    largest, guard = tuning.sum_guard(expected, expected, 2e-5, 2e-5)
    assert largest == 0 and guard >= 2e-5 + 2e-5 * 200


EXCLUSION = """
import os
from cubecl_torch.compiler.plan import PhysicalCandidate
compare = tuning.compare
def failing(actual, expected, semantic, plan=None):
    if plan is not None and plan.strategy == "plane_shared":
        raise AssertionError("injected mismatch")
    return compare(actual, expected, semantic, plan)
tuning.compare = failing
# The failing plans would win on time.
tuning.INJECTED_TIMINGS = lambda identity, r: [1.0 if '"plane_shared"' in identity else 10.0] * 5
from cubecl_torch.inductor import legality
legality.cubek_qualification_reason = lambda plan, *a: "test legacy tuning exclusion"
c = tuning.compile_kernel(captured("row_sum-float32"), 0)
x = torch.randn(64, 1024, device="cuda")
y = torch.empty(64, device="cuda")
with trace.scoped():
    try:
        c((1024, 64), x, y)
        error = None
    except AssertionError as e:
        error = str(e).splitlines()[0]
    events = [e for e in trace.EVENTS if e.get("event") == "candidate_excluded"]
root = os.environ["CUBECL_TORCH_CACHE_DIR"]
selections = [json.loads(open(p).read()) for p in __import__("glob").glob(root + "/tuning/*/selection.json")]
rows = [r for s in selections for r in s["candidates"]]
# A fresh selection object reads the saved selection back (cached inf timings).
if error is None:
    tuning.CACHE.clear()
    again = tuning.compile_kernel(captured("row_sum-float32"), 0)
    z = torch.empty(64, device="cuda")
    again((1024, 64), x, z)
    reload = {"winner": [p.strategy for p in again.selections.values()], "equal": torch.equal(z, y)}
else:
    reload = None
print(json.dumps({
    "reload": reload,
    "error": error,
    "close": error is None and bool(torch.allclose(y, x.sum(-1), rtol=1e-5, atol=1e-4)),
    "winner": [p.strategy for p in c.selections.values()],
    "excluded": sorted({r["plan"]["strategy"] for r in rows if r.get("excluded")}),
    "record": next((r for r in rows if r.get("excluded")), None),
    "events": len(events),
}))
"""


def test_failing_candidate_is_excluded_not_fatal(tmp_path):
    """Bead 4z8.29: outside tests a mismatching candidate is excluded and recorded."""
    result = run_python(
        EXCLUSION,
        tmp_path,
        prelude=TUNING_PRELUDE,
        env={"CUBECL_TORCH_STRICT_CANDIDATES": "0"},
    )
    assert result["error"] is None and result["close"]
    assert result["excluded"] == ["plane_shared"]
    assert "plane_shared" not in result["winner"]
    assert result["events"] > 0
    record = result["record"]
    assert record["correctness"] is False
    assert record["excluded"] == "runtime_corruption_guard"
    assert record["reason"] == "injected mismatch"
    # The injected mismatch is not a numerical one: the outputs agree.
    assert record["max_abs_difference"] < record["guard"]
    assert record["guard_version"] == "sum-scale-v1"
    assert result["reload"] == {"winner": result["winner"], "equal": True}


def test_failing_candidate_is_fatal_in_strict_mode(tmp_path):
    """The suite (conftest.py) and the corpus run strict: mismatches stay loud."""
    result = run_python(
        EXCLUSION,
        tmp_path,
        prelude=TUNING_PRELUDE,
        env={"CUBECL_TORCH_STRICT_CANDIDATES": "1"},
    )
    assert result["error"].startswith("physical candidate correctness:")
    assert '"plane_shared"' in result["error"]


def test_compare_chunked_preserves_semantics_and_bounds_memory(monkeypatch):
    """Bead zf1: chunked comparison avoids nonzero() int64 coordinate explosions
    while preserving exact finite, NaN, signed-inf, and signed-zero semantics."""
    from cubecl_torch.inductor import tuning

    pointwise = {"schema": 4, "ops": [{"op": "store", "args": ["x"]}]}
    exact_max = {
        "schema": 3,
        "ops": [
            {"id": "r", "op": "reduction", "reduction_type": "max", "args": []},
            {"op": "store", "args": ["r"]},
        ],
    }
    welford = {
        "schema": 3,
        "ops": [
            {
                "id": "r",
                "op": "reduction",
                "reduction_type": "welford_reduce",
                "args": [],
            },
            {"id": "m", "op": "welford_component", "args": ["r", 0]},
            {"op": "store", "args": ["m"]},
        ],
    }

    with monkeypatch.context() as mp:
        mp.setattr(tuning, "_COMPARE_CHUNK_ELEMS", 64)

        # Contiguous and non-contiguous multi-D tensors spanning several chunks.
        base = torch.linspace(-5.0, 5.0, 240, dtype=torch.float32).reshape(2, 3, 4, 10)
        base[0, 0, 0, 0] = float("nan")
        base[0, 1, 2, 3] = float("inf")
        base[1, 0, 1, 4] = float("-inf")
        base[1, 2, 3, 5] = 0.0
        base[1, 2, 3, 6] = -0.0

        for a, e in (
            (base.clone(), base.clone()),
            (base.transpose(1, 3), base.clone().transpose(1, 3)),
        ):
            tuning.compare(a, e, pointwise)
            tuning.compare(a, e, exact_max)

        # Signed-zero mismatch in a later chunk is caught on pointwise.
        neg_zero = base.clone()
        neg_zero[1, 2, 3, 5] = -0.0
        with pytest.raises(AssertionError):
            tuning.compare(neg_zero, base, pointwise)

        # Signed-infinity mismatch in a later chunk is caught.
        bad_inf = base.clone()
        bad_inf[1, 0, 1, 4] = float("inf")
        with pytest.raises(AssertionError):
            tuning.compare(bad_inf, base, pointwise)

        # Exact max catches non-NaN bit difference (signed zero) across chunks,
        # including on non-contiguous views, while ignoring NaN payload.
        with pytest.raises(AssertionError):
            tuning.compare(neg_zero.transpose(1, 3), base.transpose(1, 3), exact_max)

        # Welford combines scale and delta across distinct chunks.
        wf_exp = torch.zeros(160, dtype=torch.float32)
        wf_exp[0] = 100.0  # chunk 0 sets scale = 100 -> limit 1.0 + atol
        wf_exp[150] = 1.0  # chunk 2 holds the finite perturbation
        wf_ok = wf_exp.clone()
        wf_ok[150] = 1.5
        tuning.compare(wf_ok, wf_exp, welford)
        wf_bad = wf_exp.clone()
        wf_bad[150] = 3.0
        with pytest.raises(AssertionError, match="Welford candidate"):
            tuning.compare(wf_bad, wf_exp, welford)

        # Sum corruption guard and exclusion record across chunks.
        sum_exp = torch.zeros(160, dtype=torch.float32)
        sum_exp[0] = 200.0
        sum_bad = sum_exp.clone()
        sum_bad[150] = 1.0
        with pytest.raises(AssertionError, match="corruption guard") as exc:
            tuning.compare(sum_bad, sum_exp, SUM_SEMANTIC)
        rec = tuning.exclusion(sum_bad, sum_exp, SUM_SEMANTIC, exc.value)
        assert rec["max_abs_difference"] == pytest.approx(1.0)
        assert rec["guard"] == pytest.approx(2e-5 + 2e-5 * 200.0)

        # Empty tensors pass cleanly.
        empty = torch.empty((0, 4), dtype=torch.float32)
        tuning.compare(empty, empty.clone(), pointwise)
        tuning.compare(empty, empty.clone(), SUM_SEMANTIC)
        tuning.compare(empty, empty.clone(), exact_max)
        tuning.compare(empty, empty.clone(), welford)

    # GPU memory bound: a large 5D all-zero bf16 tensor (8M elements, 16 MiB)
    # previously spiked >320 MiB in actual[finite_zero] via nonzero() int64 coords.
    if torch.cuda.is_available():
        a = torch.zeros((1, 8, 64, 128, 128), device="cuda", dtype=torch.bfloat16)
        e = torch.zeros_like(a)
        torch.cuda.synchronize()
        base_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        tuning.compare(a, e, pointwise)
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - base_bytes
        assert peak_delta < 96 * 1024 * 1024, (
            f"compare() allocated {peak_delta / (1024 * 1024):.1f} MiB temporary VRAM"
        )


def test_adaptive_cupti_budget_scales_with_kernel_duration():
    """Bead zah.11: KernelBenchmarker smoothly scales CUPTI launch counts
    inversely with estimated single-launch duration and guards NaN/inf inputs."""
    from cubecl_torch.inductor.timing import KernelBenchmarker

    # Fast (<= ~21 us) keeps 3 * 128 = 384 launches.
    assert KernelBenchmarker._adaptive_cupti_plan(0.01) == (3, 128, 384)
    # ~25 us smoothly scales to 3 * 107 = 321 (~8 ms).
    assert KernelBenchmarker._adaptive_cupti_plan(0.025) == (3, 107, 321)
    # ~50 us smoothly scales to 2 * 80 = 160 (~8 ms).
    assert KernelBenchmarker._adaptive_cupti_plan(0.05) == (2, 80, 160)
    # ~0.5 ms -> 16 launches (~8 ms pass).
    assert KernelBenchmarker._adaptive_cupti_plan(0.5) == (1, 16, 16)
    # ~1.0 ms -> 8 launches (~8 ms pass).
    assert KernelBenchmarker._adaptive_cupti_plan(1.0) == (1, 8, 8)
    # Slow video/DiT kernels (~5-50 ms) clamp to MIN_LAUNCHES = 4.
    assert KernelBenchmarker._adaptive_cupti_plan(5.0) == (1, 4, 4)
    assert KernelBenchmarker._adaptive_cupti_plan(50.0) == (1, 4, 4)
    # Non-finite or non-positive durations fall back safely to MAX_LAUNCHES.
    assert KernelBenchmarker._adaptive_cupti_plan(float("nan")) == (3, 128, 384)
    assert KernelBenchmarker._adaptive_cupti_plan(float("inf")) == (3, 128, 384)
    assert KernelBenchmarker._adaptive_cupti_plan(0.0) == (3, 128, 384)


def test_zero_tuning_pointwise_and_bridged_skip_unused_baseline_and_git_churn(
    tmp_path,
):
    """Bead zah.11: pure pointwise uses deterministic 16B vector_pointwise
    (1 native compile, 0 select() calls), zero-tuning CubeK reductions compile
    0 native baseline PTX modules, and availability.check_available caches
    source.check() across repeated compiles while still catching env changes."""
    code = r"""
import os, subprocess, torch
from cubecl_torch.compiler import source
from cubecl_torch.inductor import availability, kernels, timing, tuning

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)

# 1. Pure pointwise: deterministic 16B vector_pointwise, exactly 1 compile (no unused baseline).
before_pw = kernels.COMPILER_INVOCATIONS
c_pw = torch.compile(lambda a, b: a + b * 2.0, backend=ci.compile_backend, fullgraph=True)
x = torch.randn(4096, device=dev)
y = torch.randn(4096, device=dev)
out_pw = c_pw(x, y)
assert torch.allclose(out_pw, x + y * 2.0, atol=1e-5, rtol=1e-5)
pw_compiles = kernels.COMPILER_INVOCATIONS - before_pw
pw_ak = next(iter(tuning.CACHE.values()))
pw_winner = pw_ak.last.plan

# Unaligned pointwise falls back cleanly to scalar_pointwise_baseline (1 compile, 0 select()).
before_pwu = kernels.COMPILER_INVOCATIONS
xu = torch.randn(4097, device=dev)[1:]
yu = torch.randn(4097, device=dev)[1:]
c_pwu = torch.compile(lambda a, b: a - b, backend=ci.compile_backend, fullgraph=True)
out_pwu = c_pwu(xu, yu)
assert torch.allclose(out_pwu, xu - yu, atol=1e-5, rtol=1e-5)
pwu_compiles = kernels.COMPILER_INVOCATIONS - before_pwu
pwu_ak = list(tuning.CACHE.values())[-1]
pwu_strategy = pwu_ak.last.plan.strategy

# 2. Zero-tuning CubeK bridged reduction: 0 native Rust/NVRTC baseline compiles,
# and its contract-only LoadedKernel refuses direct launches cleanly.
before_red = kernels.COMPILER_INVOCATIONS
xr = torch.randn(128, 2048, device=dev)
wr = torch.randn(2048, device=dev)
c_rms = torch.compile(
    lambda t, w: t * torch.rsqrt((t * t).mean(-1, keepdim=True) + 1e-6) * w,
    backend=ci.compile_backend,
    fullgraph=True,
)
out_rms = c_rms(xr, wr)
ref_rms = xr * torch.rsqrt((xr * xr).mean(-1, keepdim=True) + 1e-6) * wr
assert torch.allclose(out_rms, ref_rms, atol=1e-4, rtol=1e-4)
red_compiles = kernels.COMPILER_INVOCATIONS - before_red
rms_ak = list(tuning.CACHE.values())[-1]
contract_refused = False
try:
    rms_ak._bridge_contract()((), xr, wr, out_rms)
except RuntimeError as exc:
    contract_refused = "contract-only" in str(exc)

# 3. availability.check_available caches source.check() across repeated calls
# (0 subprocesses on hit) while still catching env changes and monkeypatches.
availability.clear_cache()
availability.check_available(dev)
orig_sub_run = subprocess.run
hit_subprocs = [0]
def spy_sub(*a, **kw):
    hit_subprocs[0] += 1
    return orig_sub_run(*a, **kw)
subprocess.run = spy_sub
try:
    availability.check_available(dev)
finally:
    subprocess.run = orig_sub_run

os.environ["CUBECL_TORCH_SOURCE_STATE"] = "/nonexistent/source-state.json"
env_caught = False
try:
    availability.check_available(dev)
except availability.CubeCLBackendUnavailable:
    env_caught = True
finally:
    del os.environ["CUBECL_TORCH_SOURCE_STATE"]

orig_check = source.check
calls = [0]
def spy_check(*a, **kw):
    calls[0] += 1
    return orig_check(*a, **kw)
source.check = spy_check
try:
    availability.check_available(dev)
finally:
    source.check = orig_check

# 4. Cross-device KernelBenchmarker (when >= 2 GPUs exist): benchmarking a
# cuda:1 kernel while cuda:0 is the current device must measure on cuda:1's
# stream and restore current device cleanly.
cross_dev_ok = True
if torch.cuda.device_count() >= 2:
    from cubecl_torch.compiler.plan import PhysicalCandidate
    from cubecl_torch.testing.fixtures import captured
    k1 = kernels.CompiledKernel(
        captured("add-float32"), 1, PhysicalCandidate("scalar_pointwise_baseline").to_dict()
    ).kernel
    x1 = torch.randn(4096, device="cuda:1")
    y1 = torch.empty_like(x1)
    torch.cuda.set_device(0)
    with k1.prepared((4096,), x1, y1):
        m1 = timing.KernelBenchmarker().benchmark_kernel_gpu(k1)
    cross_dev_ok = (
        torch.cuda.current_device() == 0
        and m1["kernel_count"] == m1["expected_count"]
        and 4 <= m1["kernel_count"] <= 384
        and m1["estimated_launch_ms"] > 0
    )

print(json.dumps({
    "pw_compiles": pw_compiles,
    "pw_strategy": pw_winner.strategy,
    "pw_vw": pw_winner.vector_width,
    "pw_wg": list(pw_winner.workgroup),
    "pwu_compiles": pwu_compiles,
    "pwu_strategy": pwu_strategy,
    "red_compiles": red_compiles,
    "contract_refused": contract_refused,
    "hit_subprocs": hit_subprocs[0],
    "env_caught": env_caught,
    "spy_calls": calls[0],
    "cross_dev_ok": cross_dev_ok,
}))
"""
    res = run_python(code, tmp_path)
    assert res == {
        "pw_compiles": 1,
        "pw_strategy": "vector_pointwise",
        "pw_vw": 4,
        "pw_wg": [256, 1, 1],
        "pwu_compiles": 1,
        "pwu_strategy": "scalar_pointwise_baseline",
        "red_compiles": 0,
        "contract_refused": True,
        "hit_subprocs": 0,
        "env_caught": True,
        "spy_calls": 1,
        "cross_dev_ok": True,
    }, res


def test_column_coalesced_legality_and_gpu_parity(tmp_path):
    """Bead 4z8.41: warp-coalesced column legality (direct, masked, split-K
    mod/div), numerical qualification (16-bit vs TwoSum compensated fp32),
    deterministic zero-tuning column selection, and GPU correctness/accuracy
    across multi-output, pre-store fusion, non-multiple-of-32 tails, and
    dependent 2-layer column reductions."""
    from cubecl_torch.compiler.plan import PhysicalCandidate
    from cubecl_torch.inductor import legality
    from cubecl_torch.inductor.reduction_predicates import (
        column_coalesced_access,
        warp_linear_step,
    )

    # 1. Warp linear-step algebra: direct, split-K (C % 32 == 0), negative controls.
    direct_idx = {
        "op": "add",
        "args": [
            {"op": "linear"},
            {
                "op": "mul",
                "args": [{"op": "constant", "value": 5120}, {"op": "reduction"}],
            },
        ],
    }
    splitk_idx = {
        "op": "add",
        "args": [
            {
                "op": "mul",
                "args": [{"op": "constant", "value": 3072}, {"op": "reduction"}],
            },
            {
                "op": "mul",
                "args": [
                    {"op": "constant", "value": 777216},
                    {
                        "op": "floor_div",
                        "args": [{"op": "linear"}, {"op": "constant", "value": 3072}],
                    },
                ],
            },
            {
                "op": "mod",
                "args": [{"op": "linear"}, {"op": "constant", "value": 3072}],
            },
        ],
    }
    odd_splitk_idx = {
        "op": "add",
        "args": [
            {
                "op": "mul",
                "args": [{"op": "constant", "value": 17}, {"op": "reduction"}],
            },
            {"op": "mod", "args": [{"op": "linear"}, {"op": "constant", "value": 17}]},
        ],
    }
    row_idx = {
        "op": "add",
        "args": [
            {
                "op": "mul",
                "args": [{"op": "constant", "value": 5120}, {"op": "linear"}],
            },
            {"op": "reduction"},
        ],
    }
    assert warp_linear_step(direct_idx, ()) == 1
    assert warp_linear_step(splitk_idx, ()) == 1
    assert warp_linear_step(odd_splitk_idx, ()) is None
    assert warp_linear_step(row_idx, ()) == 5120

    def _col_sem(idx, dtype="bfloat16", extent=4096, masked=False):
        load_op = {"id": "t0", "op": "load", "buffer": 0, "dtype": dtype, "index": idx}
        ops = (
            [
                {
                    "id": "t0",
                    "op": "masked",
                    "body": [load_op],
                    "result": "t0",
                }
            ]
            if masked
            else [load_op]
        )
        ops += [
            {
                "id": "r0",
                "op": "reduction",
                "reduction_type": "sum",
                "accumulator_dtype": "float32",
                "dtype": "float32",
                "args": ["t0"],
            },
            {
                "op": "store",
                "buffer": 1,
                "dtype": dtype,
                "iteration_scope": "outer",
                "index": {"op": "linear"},
                "args": ["r0"],
            },
        ]
        return {
            "schema": 3,
            "outer": {"op": "constant", "value": 5120},
            "reduction_extent": {"op": "constant", "value": extent},
            "scalars": [],
            "buffers": [
                {"dtype": dtype, "access": "read"},
                {"dtype": dtype, "access": "write"},
            ],
            "ops": ops,
        }

    assert column_coalesced_access(_col_sem(direct_idx, masked=True), ())
    assert column_coalesced_access(_col_sem(splitk_idx, masked=True), ())
    assert not column_coalesced_access(_col_sem(odd_splitk_idx), ())
    assert not column_coalesced_access(_col_sem(row_idx), ())
    # Negative controls (Helium review): outer <= 1 and unit-stride reduction must not match.
    single_col = _col_sem(direct_idx)
    single_col["outer"] = {"op": "constant", "value": 1}
    assert not column_coalesced_access(single_col, ())
    unit_red_idx = {
        "op": "add",
        "args": [
            {"op": "reduction"},
            {"op": "mod", "args": [{"op": "linear"}, {"op": "constant", "value": 32}]},
        ],
    }
    assert not column_coalesced_access(_col_sem(unit_red_idx), ())

    # Numerical policy: bf16 long column admits coalesced_columns (not compensated);
    # fp32 long column admits coalesced_columns_compensated (not uncompensated).
    bf16_sem = _col_sem(direct_idx, dtype="bfloat16", extent=4096)
    fp32_sem = _col_sem(direct_idx, dtype="float32", extent=4352)
    p_plain16 = PhysicalCandidate(
        "coalesced_columns", (32, 16, 1), outputs_per_workgroup=32
    )
    p_comp16 = PhysicalCandidate(
        "coalesced_columns_compensated", (32, 16, 1), outputs_per_workgroup=32
    )
    assert legality.numerical_reason(p_plain16, bf16_sem, ()) is None
    assert legality.numerical_reason(p_comp16, bf16_sem, ()) is not None
    assert legality.numerical_reason(p_plain16, fp32_sem, ()) is not None
    assert legality.numerical_reason(p_comp16, fp32_sem, ()) is None

    # Dynamic signature() boundaries match column_reduction_deterministic_plan (255/256, 511/512)
    # and _policy_fallback_plan never overrides Welford with coalesced_columns.
    from cubecl_torch.inductor import tuning as _tuning

    dyn_sem = _col_sem(direct_idx, dtype="bfloat16", extent=4096)
    dyn_sem["outer"] = {"op": "constant", "value": 1024}
    dyn_sem["reduction_extent"] = {"op": "scalar", "slot": 0}
    dummy_t = (torch.empty(1), torch.empty(1))
    assert legality.signature(dyn_sem, (255,), dummy_t) != legality.signature(
        dyn_sem, (256,), dummy_t
    )
    assert legality.signature(dyn_sem, (511,), dummy_t) != legality.signature(
        dyn_sem, (512,), dummy_t
    )
    welford_col = _col_sem(direct_idx, dtype="float32", extent=256)
    welford_col["ops"][1]["reduction_type"] = "welford_reduce"
    welford_plane = PhysicalCandidate(
        "plane_shared", (256, 1, 1), plane_width=32, private_accumulators=4
    )
    welford_plans = [p_plain16, welford_plane]
    assert _tuning._policy_fallback_plan(welford_col, welford_plans) == welford_plane

    # 2. GPU correctness, accuracy, non-multiple-of-32 outer tails, and zero-tuning selection.
    code = r"""
import torch
from cubecl_torch.inductor import kernels, tuning

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
g = torch.Generator(dev).manual_seed(7)

# (a) Direct schema-3 fused bf16 column sum + reduction-scope store (outer=67 tail, red=4096):
# exercises coalesced_columns [32, 16, 1] + pre_store single-pass fusion + valid tail guard.
col_idx = {
    "op": "add",
    "args": [
        {"op": "linear"},
        {"op": "mul", "args": [{"op": "constant", "value": 67}, {"op": "reduction"}]},
    ],
}
fused_col_sem = {
    "schema": 3,
    "entrypoint": "cubecl5_test_col_prestore",
    "index_dtype": "int64",
    "outer": {"op": "constant", "value": 67},
    "numel": {"op": "constant", "value": 67},
    "reduction_extent": {"op": "constant", "value": 4096},
    "scalars": [],
    "buffers": [
        {"dtype": "bfloat16", "access": "read", "size": [{"op": "constant", "value": 4096}, {"op": "constant", "value": 67}], "stride": [{"op": "constant", "value": 67}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"dtype": "bfloat16", "access": "read", "size": [{"op": "constant", "value": 4096}, {"op": "constant", "value": 67}], "stride": [{"op": "constant", "value": 67}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"dtype": "bfloat16", "access": "write", "size": [{"op": "constant", "value": 4096}, {"op": "constant", "value": 67}], "stride": [{"op": "constant", "value": 67}, {"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
        {"dtype": "bfloat16", "access": "write", "size": [{"op": "constant", "value": 67}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}},
    ],
    "ops": [
        {"id": "t0", "op": "load", "args": [], "buffer": 0, "dtype": "bfloat16", "semantic_dtype": "bfloat16", "index": col_idx},
        {"id": "t1", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["t0"]},
        {"id": "t2", "op": "load", "args": [], "buffer": 1, "dtype": "bfloat16", "semantic_dtype": "bfloat16", "index": col_idx},
        {"id": "t3", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["t2"]},
        {"id": "t4", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["t1", "t3"]},
        {"id": "t5", "op": "cast", "dtype": "bfloat16", "semantic_dtype": "bfloat16", "args": ["t4"]},
        {"op": "store", "buffer": 2, "dtype": "bfloat16", "semantic_dtype": "bfloat16", "iteration_scope": "reduction", "index": col_idx, "args": ["t5"]},
        {"id": "r0", "op": "reduction", "reduction_type": "sum", "accumulator_dtype": "float32", "source_dtype": "float32", "dtype": "float32", "semantic_dtype": "float32", "args": ["t4"]},
        {"id": "r1", "op": "cast", "dtype": "bfloat16", "semantic_dtype": "bfloat16", "args": ["r0"]},
        {"op": "store", "buffer": 3, "dtype": "bfloat16", "semantic_dtype": "bfloat16", "iteration_scope": "outer", "index": {"op": "linear"}, "args": ["r1"]},
    ],
}
x_bf16 = torch.randn((4096, 67), generator=g, device=dev, dtype=torch.bfloat16)
y_bf16 = torch.randn((4096, 67), generator=g, device=dev, dtype=torch.bfloat16)
dx_out = torch.empty_like(x_bf16)
db_out = torch.empty(67, device=dev, dtype=torch.bfloat16)
before = kernels.COMPILER_INVOCATIONS
ak_pre = tuning.compile_kernel(fused_col_sem, 0)
ak_pre((), x_bf16, y_bf16, dx_out, db_out)
geglu_compiles = kernels.COMPILER_INVOCATIONS - before
prod_f32 = x_bf16.float() * y_bf16.float()
geglu_dx_err = (dx_out.float() - prod_f32.to(torch.bfloat16).float()).abs().max().item()
geglu_db_err = (db_out.float() - prod_f32.double().sum(dim=0).to(torch.bfloat16).float()).abs().max().item()
geglu_strat = ak_pre.last.plan.strategy
geglu_wg = list(ak_pre.last.plan.workgroup)

# (b) End-to-end torch.compile multi-output fp32 column reduction (4 independent sums,
# red=4352, outer=2048) -> 1 fused kernel using coalesced_columns_compensated [32, 16, 1].
x_f32 = torch.randn((4352, 2048), generator=g, device=dev, dtype=torch.float32) + 0.5
y_f32 = torch.randn((4352, 2048), generator=g, device=dev, dtype=torch.float32)

def multi4_col(a, b):
    return a.sum(dim=0), (a + b).sum(dim=0), (a * b).sum(dim=0), (a * a).sum(dim=0)

cache_before = len(tuning.CACHE)
before_m4 = kernels.COMPILER_INVOCATIONS
c_m4 = torch.compile(multi4_col, backend=ci.compile_backend, fullgraph=True)
outs = c_m4(x_f32, y_f32)
m4_compiles = kernels.COMPILER_INVOCATIONS - before_m4
refs = (
    x_f32.double().sum(dim=0),
    (x_f32 + y_f32).double().sum(dim=0),
    (x_f32 * y_f32).double().sum(dim=0),
    (x_f32 * x_f32).double().sum(dim=0),
)
m4_rels = [
    ((o.double() - r).norm() / r.norm().clamp_min(1e-30)).item()
    for o, r in zip(outs, refs)
]
m4_max_rel = max(m4_rels)
m4_strats = [ak.last.plan.strategy for ak in list(tuning.CACHE.values())[cache_before:]]

# (c) Split-K column reduction via torch.compile (Inductor splits dim=0 when outer=128 is small,
# emitting (linear % 128) + masked -> Stage 0 coalesced_columns_compensated + Stage 1 final sum).
x_sk = torch.randn((2048, 128), generator=g, device=dev, dtype=torch.float32) + 0.25
sk_cache_before = len(tuning.CACHE)
c_sk = torch.compile(
    lambda a: (a.sum(dim=0), (a * a).sum(dim=0)),
    backend=ci.compile_backend,
    fullgraph=True,
)
sk0, sk1 = c_sk(x_sk)
sk_ref0 = x_sk.double().sum(dim=0)
sk_ref1 = (x_sk * x_sk).double().sum(dim=0)
sk_rel = max(
    ((sk0.double() - sk_ref0).norm() / sk_ref0.norm().clamp_min(1e-30)).item(),
    ((sk1.double() - sk_ref1).norm() / sk_ref1.norm().clamp_min(1e-30)).item(),
)
sk_strats = [ak.last.plan.strategy for ak in list(tuning.CACHE.values())[sk_cache_before:]]

# (d) Dependent 2-layer fp32 column reduction (centered variance over dim=0, red=2048, outer=96).
x_v = torch.randn((2048, 96), generator=g, device=dev, dtype=torch.float32) + 1.0
c_var = torch.compile(
    lambda a: ((a - a.mean(dim=0, keepdim=True)) ** 2).sum(dim=0),
    backend=ci.compile_backend,
    fullgraph=True,
)
v_out = c_var(x_v)
v_ref = ((x_v.double() - x_v.double().mean(dim=0, keepdim=True)) ** 2).sum(dim=0)
v_rel = ((v_out.double() - v_ref).norm() / v_ref.norm().clamp_min(1e-30)).item()

print(json.dumps({
    "geglu_compiles": geglu_compiles,
    "geglu_strat": geglu_strat,
    "geglu_wg": geglu_wg,
    "geglu_dx_err": geglu_dx_err,
    "geglu_db_err": geglu_db_err,
    "m4_compiles": m4_compiles,
    "m4_strats": m4_strats,
    "m4_max_rel": m4_max_rel,
    "sk_rel": sk_rel,
    "sk_strats": sk_strats,
    "v_rel": v_rel,
}))
"""
    res = run_python(code, tmp_path)
    assert res["geglu_compiles"] == 1, res
    assert res["geglu_strat"] == "coalesced_columns", res
    assert res["geglu_wg"] == [32, 16, 1], res
    assert res["geglu_dx_err"] == 0.0, res
    assert res["geglu_db_err"] <= 0.5, res
    assert res["m4_compiles"] == 1, res
    assert "coalesced_columns_compensated" in res["m4_strats"], res
    assert set(res["m4_strats"]) <= {
        "coalesced_columns_compensated",
        "cubek_fused_reduce",
    }, res
    # TwoSum compensated fp32 outputs stay within ~1-2 ULPs (<= 5e-7 relative error).
    assert res["m4_max_rel"] < 5e-7, res
    assert any("coalesced_columns" in s for s in res["sk_strats"]), res
    assert res["sk_rel"] < 5e-7, res
    assert res["v_rel"] < 5e-7, res
