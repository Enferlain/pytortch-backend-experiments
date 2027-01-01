"""Bridged ``cubek_reduce`` kernels behind ``AutotunedKernel.compile``: the call
interface of a compiled plan, the frozen plan's launch contract, generic CubeK
candidate enumeration, and the benchmarker's CUPTI measurement."""

import pytest
import torch

from cubecl_torch.compiler.plan import CUBEK_REDUCE, PhysicalCandidate
from cubecl_torch.inductor import tuning
from cubecl_torch.inductor.timing import KernelBenchmarker
from cubecl_torch.runtime import bridge
from cubecl_torch.runtime.launch import LaunchContractError

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def row_sum(rows, cols, dtype, out):
    """``x.sum(-1)`` as Inductor describes it for static ``[rows, cols]``."""
    constant = lambda value: {"op": "constant", "value": value}  # noqa: E731
    ops = [
        {
            "id": "x",
            "op": "load",
            "args": [],
            "dtype": dtype,
            "semantic_dtype": dtype,
            "buffer": 0,
            "index": {
                "op": "add",
                "args": [
                    {"op": "reduction"},
                    {"op": "mul", "args": [constant(cols), {"op": "linear"}]},
                ],
            },
        }
    ]
    value = "x"
    if dtype != "float32":
        ops.append(
            {"id": "f", "op": "cast", "args": ["x"], "dtype": "float32"}
            | {"semantic_dtype": dtype}
        )
        value = "f"
    ops.append(
        {
            "id": "s",
            "op": "reduction",
            "args": [value],
            "dtype": "float32",
            "semantic_dtype": dtype,
            "reduction_type": "sum",
            "source_dtype": dtype,
            "accumulator_dtype": "float32",
        }
    )
    value = "s"
    if out != "float32":
        ops.append(
            {
                "id": "o",
                "op": "cast",
                "args": ["s"],
                "dtype": out,
                "semantic_dtype": out,
            }
        )
        value = "o"
    ops.append(
        {
            "op": "store",
            "args": [value],
            "dtype": out,
            "semantic_dtype": out,
            "index": {"op": "linear"},
            "iteration_scope": "outer",
            "buffer": 1,
        }
    )
    return {
        "schema": 3,
        "ops": ops,
        "buffers": [
            {
                "access": "read",
                "dtype": dtype,
                "size": [constant(rows), constant(cols)],
                "stride": [constant(cols), constant(1)],
                "offset": constant(0),
            },
            {
                "access": "write",
                "dtype": out,
                "size": [constant(rows)],
                "stride": [constant(1)],
                "offset": constant(0),
            },
        ],
        "outer": constant(rows),
        "reduction_extent": constant(cols),
        "numel": constant(rows),
        "index_dtype": "int64",
        "scalars": [],
    }


def _applicable_plans(rows, cols, dtype, out, *, limit_per_prefix=1):
    """Deduplicated applicable non-atomic CubeK candidates queried generically."""
    device = torch.cuda.current_device()
    info = bridge.reduce_candidates(
        device,
        (rows, cols),
        (cols, 1),
        (rows, 1),
        (1, 1),
        1,
        dtype,
        "float32",
        out,
        has_epilogue=False,
    )
    seen_groups = set()
    by_prefix = {}
    plans = []
    for entry in info["candidates"]:
        if not entry["applicable"] or entry["is_atomic"]:
            continue
        group = entry["prepared_group"]
        if group in seen_groups:
            continue
        seen_groups.add(group)
        prefix = entry["name"].split(" ", 1)[0]
        if limit_per_prefix and by_prefix.get(prefix, 0) >= limit_per_prefix:
            continue
        by_prefix[prefix] = by_prefix.get(prefix, 0) + 1
        plans.append(PhysicalCandidate(CUBEK_REDUCE, candidate=entry["name"]))
    assert plans, (
        f"no applicable non-atomic candidates for {rows}x{cols} {dtype}->{out}"
    )
    return plans


def assert_row_sums(out, x):
    exact = x.double().sum(1)
    bound = 64 * torch.finfo(torch.float32).eps * x.double().abs().sum(1)
    bound += exact.abs() * torch.finfo(out.dtype).eps
    assert ((out.double() - exact).abs() <= bound).all()


SHAPES = [(2048, 8192), (300, 4096), (7, 2049), (64, 31)]
DTYPES = [
    ("float32", "float32"),
    ("bfloat16", "bfloat16"),
    ("float16", "float16"),
    ("bfloat16", "float32"),
]


@pytest.mark.parametrize(("rows", "cols"), SHAPES, ids=[f"{r}x{c}" for r, c in SHAPES])
@pytest.mark.parametrize(("dtype", "out"), DTYPES, ids=["-".join(d) for d in DTYPES])
def test_bridged_plans_compute_row_sums(rows, cols, dtype, out):
    kernel = tuning.compile_kernel(
        row_sum(rows, cols, dtype, out), torch.device("cuda")
    )
    x = torch.randn(rows, cols, device="cuda", dtype=getattr(torch, dtype))
    for plan in _applicable_plans(rows, cols, dtype, out):
        result = torch.full(
            (rows,), float("nan"), device="cuda", dtype=getattr(torch, out)
        )
        compiled = kernel.compile(plan)
        assert compiled.plan == plan and compiled.directory is None
        assert compiled((), x, result) is result
        assert_row_sums(result, x)


def test_launch_contract_is_the_frozen_plans():
    """A tensor that does not match the descriptor's layout is refused as it
    would be by the frozen plan, before anything is launched."""
    kernel = tuning.compile_kernel(
        row_sum(64, 1024, "float32", "float32"), torch.device("cuda")
    )
    plan = _applicable_plans(64, 1024, "float32", "float32")[0]
    compiled = kernel.compile(plan)
    x = torch.randn(64, 1024, device="cuda")
    with pytest.raises(LaunchContractError, match="layout"):
        compiled((), x.t().contiguous().t(), torch.empty(64, device="cuda"))
    with pytest.raises(LaunchContractError, match="dtype"):
        compiled((), x.half(), torch.empty(64, device="cuda"))
    with pytest.raises(LaunchContractError, match="alias"):
        compiled((), x, x.view(-1)[:64])


def test_benchmarker_times_bridged_kernels():
    """The tuner's measurement (exact CUPTI durations of the named kernel)
    works on bridged kernels, including workspace-using candidates."""
    for rows, cols, dtype, require_ws in (
        (2048, 8192, "bfloat16", False),
        (4, 32768, "float32", True),
    ):
        kernel = tuning.compile_kernel(
            row_sum(rows, cols, dtype, dtype), torch.device("cuda")
        )
        x = torch.randn(rows, cols, device="cuda", dtype=getattr(torch, dtype))
        out = torch.empty(rows, device="cuda", dtype=getattr(torch, dtype))
        info = bridge.reduce_candidates(
            torch.cuda.current_device(),
            (rows, cols),
            (cols, 1),
            (rows, 1),
            (1, 1),
            1,
            dtype,
            "float32",
            dtype,
            has_epilogue=False,
        )
        cname = next(
            c["name"]
            for c in info["candidates"]
            if c["applicable"]
            and not c["is_atomic"]
            and c["requires_workspace"] == require_ws
        )
        compiled = kernel.compile(PhysicalCandidate(CUBEK_REDUCE, candidate=cname))
        with compiled.kernel.prepared((), x, out):
            assert "composition_kernel" in compiled.kernel.artifact.entry
            measurement = KernelBenchmarker().benchmark_kernel_gpu(compiled.kernel)
        assert measurement["kernel_count"] == measurement["expected_count"]
        assert 4 <= measurement["kernel_count"] <= 384
        assert all(v > 0 for v in measurement["kernel_ms"])
        assert_row_sums(out, x)


def test_direct_calls_check_the_runtime_facts():
    """Outside the tuner, a launch is refused before the device when the
    addresses are off CubeK's vector alignment."""
    kernel = tuning.compile_kernel(
        row_sum(64, 1024, "float32", "float32"), torch.device("cuda")
    )
    plan = _applicable_plans(64, 1024, "float32", "float32")[0]
    compiled = kernel.compile(plan)
    x = torch.randn(64 * 1024 + 1, device="cuda")[1:].view(64, 1024)
    with pytest.raises(LaunchContractError, match="aligned"):
        compiled((), x, torch.empty(64, device="cuda"))


REFUSAL = """
import glob, os
from cubecl_torch.compiler.plan import CUBEK_REDUCE, PhysicalCandidate
from cubecl_torch.inductor import legality
from cubecl_torch.runtime import bridge
info = bridge.reduce_candidates(0, (64, 4096), (4096, 1), (64, 1), (1, 1), 1, "float32", "float32", "float32")
applicable = [c["name"] for c in info["candidates"] if c["applicable"] and not c["is_atomic"]]
first_name = applicable[0]
second_name = next(n for n in applicable[1:] if n != first_name)
orig_candidates = tuning.candidates
def offer_both(semantic, scalars, tensors, target, **kw):
    accepted, rejected = orig_candidates(semantic, scalars, tensors, target, **kw)
    baseline = PhysicalCandidate("shared_tree_reduction_baseline")
    extras = [
        baseline,
        PhysicalCandidate(CUBEK_REDUCE, candidate=first_name),
        PhysicalCandidate(CUBEK_REDUCE, candidate=second_name),
    ]
    return extras, rejected
tuning.candidates = offer_both
orig_prepare = bridge._prepare_reduce_raw
def refusing(*args, **kw):
    if args[8] == first_name:
        raise bridge.BridgeError("injected refusal")
    return orig_prepare(*args, **kw)
bridge._prepare_reduce_raw = refusing
tuning.INJECTED_TIMINGS = lambda identity, r: [10.0] * 5
c = tuning.compile_kernel(captured("row_sum-float32"), 0)
x = torch.randn(64, 4096, device="cuda")
y = torch.empty(64, device="cuda")
c((4096, 64), x, y)
root = os.environ["CUBECL_TORCH_CACHE_DIR"]
rows = [r for p in glob.glob(root + "/tuning/*/selection.json") for r in json.load(open(p))["candidates"]]
print(json.dumps({
    "close": bool(torch.allclose(y, x.sum(-1), rtol=1e-5, atol=1e-4)),
    "expected_refused": first_name,
    "refused": sorted({r["plan"]["candidate"] for r in rows if r.get("excluded")}),
    "reasons": sorted({r["reason"] for r in rows if r.get("excluded")}),
    "timed_count": sum(1 for r in rows if r["plan"]["strategy"] == "cubek_reduce" and not r.get("excluded")),
}))
"""


def test_cubek_refusal_excludes_the_candidate(tmp_path):
    """A candidate CubeK refuses at launch is excluded with CubeK's reason;
    the selection completes with the others."""
    from cubecl_torch.testing.fixtures import run_python
    from cubecl_torch.testing.test_contracts_tuning import TUNING_PRELUDE

    result = run_python(
        REFUSAL,
        tmp_path,
        prelude=TUNING_PRELUDE,
        env={"CUBECL_TORCH_STRICT_CANDIDATES": "0"},
    )
    assert result["close"]
    assert result["refused"] == [result["expected_refused"]]
    assert result["reasons"] == ["CubeK refused: injected refusal"]
    assert result["timed_count"] >= 1


DYNAMIC_RULE = """
from cubecl_torch.compiler.plan import CUBEK_REDUCE
from cubecl_torch.inductor import tuning
from cubecl_torch.runtime import bridge
from cubecl_torch.testing.fixtures import captured

launched = []
hid_meta = {}
orig_prepare = bridge._prepare_reduce_raw
orig_launch = bridge._launch_prepared_raw
def spy_prepare(*args, **kw):
    hid, ws_meta = orig_prepare(*args, **kw)
    hid_meta[hid] = (args[3][0], args[3][1], args[8])
    return hid, ws_meta
def spy_launch(*args, **kw):
    ok = orig_launch(*args, **kw)
    if ok and args[1] in hid_meta:
        launched.append(hid_meta[args[1]])
    return ok
bridge._prepare_reduce_raw = spy_prepare
bridge._launch_prepared_raw = spy_launch

# One single dynamic AutotunedKernel reused across shapes that exercise all
# four CubeK routine families (UnitDirect, PlaneShuffle, CubeStaged planes=4/8/16,
# and workspace-backed HypercubeLastArrival), including a return transition,
# plus unaligned inputs that must fall back to native plans.
kernel = tuning.compile_kernel(captured("row_sum-float32"), 0)
shapes = [
    (64, 31),
    (64, 2048),
    (2048, 8192),
    (4096, 128),
    (131072, 32),
    (2, 65536),
    (64, 31),
]
ok = []
for rows, cols in shapes:
    x = torch.randn(rows, cols, device="cuda")
    y = torch.empty(rows, device="cuda")
    kernel((cols, rows), x, y)
    torch.cuda.synchronize()
    ref = x.double().sum(-1).float()
    ok.append(bool(torch.allclose(y, ref, rtol=1e-4, atol=1e-4)))

selected_candidates = sorted({
    p.candidate for p in kernel.selections.values() if p.strategy == CUBEK_REDUCE
})

# Unaligned dynamic input on the SAME AutotunedKernel must NOT reuse the
# bridged cache entry.
raw = torch.randn(64 * 128 + 1, device="cuda")
unaligned = raw[1:].view(64, 128)
y_unaligned = torch.empty(64, device="cuda")
before_unaligned = len(launched)
kernel((128, 64), unaligned, y_unaligned)
torch.cuda.synchronize()
unaligned_bridged = len(launched) - before_unaligned
unaligned_ok = bool(torch.allclose(y_unaligned, unaligned.sum(-1), rtol=1e-4, atol=1e-4))

print(json.dumps({
    "ok": ok,
    "launched": launched,
    "selected_candidates": selected_candidates,
    "unaligned_ok": unaligned_ok,
    "unaligned_bridged": unaligned_bridged,
}))
"""


def test_dynamic_shape_cubek_rule_resolves_per_shape_without_cache_aliasing(tmp_path):
    """A single dynamic-shape compiled reduction caches ``CUBEK_RULE`` (never
    a shape-specific CubeK candidate), resolves distinct CubeK ``select.rs``
    routines across all four routine families (UnitDirect, PlaneShuffle,
    CubeStaged planes=4/8/16, and workspace-backed HypercubeLastArrival)
    including return transitions, and falls back to native plans on unaligned
    inputs."""
    from cubecl_torch.testing.fixtures import run_python

    result = run_python(DYNAMIC_RULE, tmp_path)
    assert all(result["ok"]), result
    assert result["selected_candidates"] == ["cubek_rule"], result
    assert result["unaligned_ok"] and result["unaligned_bridged"] == 0, result
    launched = result["launched"]
    assert len(launched) == 7, launched
    by_shape = {(r, c): name for r, c, name in launched}
    assert "cube-staged-reduce planes=4" in by_shape[(64, 31)], by_shape
    assert "cube-staged-reduce planes=8" in by_shape[(64, 2048)], by_shape
    assert "cube-staged-reduce planes=16" in by_shape[(2048, 8192)], by_shape
    assert "plane-shuffle-reduce" in by_shape[(4096, 128)], by_shape
    assert "unit-direct-reduce" in by_shape[(131072, 32)], by_shape
    assert "hypercube-last-arrival" in by_shape[(2, 65536)], by_shape
    # Return transition back to (64, 31) after HypercubeLastArrival picks planes=4 again.
    assert launched[0] == launched[-1], launched
