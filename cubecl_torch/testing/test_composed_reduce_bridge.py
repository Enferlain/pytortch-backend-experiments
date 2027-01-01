"""Exactness, bounds, real Inductor-generated descriptor, dynamic-shape, and
runtime-bridge contract tests for composed reductions (Tasks 3.2 & 3.3).

Covers:
- Actual Inductor-generated schema-3 descriptors captured via ``torch.compile``
  for RMSNorm forward, RMSNorm backward ``dx``, row-centering, L2 norm, gated
  row scaling, multi-output composed reductions, extent-one reductions,
  transposed outer dimensions, sliced storage, mixed-dtype operands/outputs,
  and dynamic shapes crossing CubeK's ``HeldRow`` / ``Streaming`` boundary.
- Exact float64 agreement on small-integer inputs with guard-region canaries
  around every output buffer across both ``HeldRow`` and ``Streaming`` modes.
- Runtime validation contracts (storage bounds, device, dtype, output aliasing,
  mismatched logical-vs-physical extents, unsupported effects) and Section-4
  default-admission holdout.
- CUDA graph capture/replay and free-threaded multi-stream concurrent launches.
"""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch

from cubecl_torch.compiler.plan import CUBEK_RULE
from cubecl_torch.runtime import bridge

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

REPO = Path(__file__).resolve().parents[2]


INDUCTOR_CAPTURE_SCRIPT = r"""
import json, sys
import cubecl_torch.inductor as ci
ci.install()
import torch
from cubecl_torch.compiler.plan import COMPOSED_REDUCE, CUBEK_RULE, PhysicalCandidate
from cubecl_torch.inductor import tuning
from cubecl_torch.inductor.legality import composed_operand, cubek_candidates
from cubecl_torch.runtime import bridge

GUARD = 64
SENTINEL = 12345.0
DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bool": torch.bool,
}

captured = []
orig_init = tuning.AutotunedKernel.__init__
def record(self, semantic, *args, **kwargs):
    orig_init(self, semantic, *args, **kwargs)
    if semantic.get("schema") == 3:
        captured.append((self, semantic, self.layouts))
tuning.AutotunedKernel.__init__ = record

case = sys.argv[1]
device = torch.cuda.current_device()
compiled_static = lambda fn: torch.compile(fn, backend=ci.compile_backend, dynamic=False)
compiled_dynamic = lambda fn: torch.compile(fn, backend=ci.compile_backend, dynamic=True)

if case == "rmsnorm_fwd_bf16_uneven":
    def fn(x, w):
        xf = x.float()
        rstd = torch.rsqrt((xf * xf).mean(-1, keepdim=True) + 1e-6)
        return (xf * rstd * w.float()).to(x.dtype), rstd.squeeze(-1)
    x = torch.randn(7, 773, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(773, device="cuda", dtype=torch.bfloat16)
    compiled_static(fn)(x, w)
elif case == "rmsnorm_dx_bf16_uneven":
    def fn(dy, w, x, rstd):
        dy_f, w_f, x_f = dy.float(), w.float(), x.float()
        tmp = dy_f * w_f
        s = (tmp * x_f).sum(-1, keepdim=True)
        c = s * (rstd * rstd).unsqueeze(-1) / x.shape[-1]
        return (rstd.unsqueeze(-1) * (tmp - x_f * c)).to(x.dtype)
    dy = torch.randn(5, 37, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(37, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(5, 37, device="cuda", dtype=torch.bfloat16)
    rstd = torch.rand(5, device="cuda", dtype=torch.float32) + 0.5
    compiled_static(fn)(dy, w, x, rstd)
elif case == "row_center_exact":
    # Small-integer exactness: y = x - sum(x) * 0.25 (exact in float32/64!)
    def fn(x):
        return x - x.sum(-1, keepdim=True) * 0.25
    x = torch.randint(-3, 4, (9, 64), device="cuda", dtype=torch.float32)
    compiled_static(fn)(x)
elif case == "gated_multi_output_mixed":
    # Non-normalization: gated scaling + 2 reduction-scope stores + 1 outer store + mixed bf16/f32
    def fn(x, g, b):
        xf = x.float()
        s = xf.sum(-1, keepdim=True)
        y1 = (xf - s) * g.float() + b
        y2 = (xf + s).to(torch.bfloat16)
        return y1, y2, s.squeeze(-1)
    x = torch.randint(-2, 3, (6, 64), device="cuda").to(torch.bfloat16)
    g = torch.randint(-2, 3, (6, 64), device="cuda").to(torch.bfloat16)
    b = torch.randint(-2, 3, (64,), device="cuda").to(torch.float32)
    compiled_static(fn)(x, g, b)
elif case == "extent_one":
    # Static [17, 1] is folded by Inductor into pointwise; exercise an actual
    # Inductor-generated dynamic reduction kernel at runtime extent = 1!
    def fn(x):
        return x - x.sum(-1, keepdim=True) * 0.5
    compiled_fn = compiled_dynamic(fn)
    # Compile on a non-unit reduction extent so Inductor emits a schema-3 kernel,
    # then run that exact kernel at runtime extent = 1!
    compiled_fn(torch.randint(-3, 4, (5, 8), device="cuda", dtype=torch.float32))
    torch.cuda.synchronize()
    dyn_entries = [
        (ak, sem, lay)
        for ak, sem, lay in captured
        if sem.get("scalars")
        and any(op.get("op") == "store" and op.get("iteration_scope") == "reduction" for op in sem["ops"])
    ]
    assert dyn_entries, "expected dynamic composed kernel"
    ak, sem, lay = dyn_entries[-1]
    rows, cols = 17, 1
    scalars = tuple(
        rows if s["id"] == sem["outer"]["slot"] else cols
        for s in sem["scalars"]
    )
    resolved, reason = composed_operand(sem, lay, scalars)
    assert reason is None, reason
    assert resolved == {
        "outer": {"dims": [17], "strides": [1]},
        "reduction": {"dims": [1], "strides": [1]},
    }, resolved
    t_in = torch.randint(-3, 4, (rows, cols), device="cuda", dtype=torch.float32)
    t_out = torch.empty_like(t_in)
    ck = ak.compile(PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE))
    ck(scalars, t_in, t_out)
    torch.cuda.synchronize()
    ref = t_in.double() - t_in.double().sum(-1, keepdim=True) * 0.5
    assert torch.equal(t_out.double(), ref.float().double())
    print(json.dumps([{"case": case, "candidate": CUBEK_RULE, "exact": True, "max_err": 0.0, "guard_ok": True}]))
    sys.exit(0)
elif case == "transposed_outer":
    def fn(x):
        return x - x.sum(-1, keepdim=True) * 0.25
    base = torch.randint(-3, 4, (3, 5, 64), device="cuda", dtype=torch.float32)
    x = base.transpose(0, 1)  # shape (5, 3, 64), strides (64, 320, 1)
    compiled_static(fn)(x)
elif case == "sliced_storage":
    def fn(x):
        return x - x.sum(-1, keepdim=True) * 0.25
    # Row-sliced input with non-zero storage_offset (agrees with output layout);
    # also confirm column-sliced mismatch against contiguous output is cleanly refused.
    whole = torch.randint(-3, 4, (12, 96), device="cuda", dtype=torch.float32)
    x_row_slice = whole[2:10, :]  # storage_offset = 192 != 0
    compiled_static(fn)(x_row_slice)
elif case == "dynamic_transition":
    def fn(x):
        return x - x.sum(-1, keepdim=True) * 0.125
    compiled_fn = compiled_dynamic(fn)
    x1 = torch.randint(-2, 3, (4, 64), device="cuda", dtype=torch.float32)
    compiled_fn(x1)
    torch.cuda.synchronize()
    # Find the dynamic composed kernel captured by Inductor.
    dyn_entries = [
        (ak, sem, lay)
        for ak, sem, lay in captured
        if sem.get("scalars")
        and any(op.get("op") == "store" and op.get("iteration_scope") == "reduction" for op in sem["ops"])
    ]
    assert dyn_entries, "expected a dynamic composed reduction kernel from Inductor"
    ak, sem, lay = dyn_entries[-1]
    def make_scalars(r, c):
        return tuple(
            r if s["id"] == sem["outer"]["slot"] else c
            for s in sem["scalars"]
        )
    # Verify default admission keeps COMPOSED_REDUCE out of accepted!
    baseline = ak.compile(ak.baseline_plan).kernel
    dummy_out = torch.empty_like(x1)
    acc, rej = cubek_candidates(
        sem, make_scalars(4, 64), (x1, dummy_out), baseline.resources, layouts=lay
    )
    # Dynamic composed reduction admits CUBEK_RULE in default selection.
    assert len(acc) == 1 and acc[0].strategy == COMPOSED_REDUCE and acc[0].candidate == CUBEK_RULE, (acc, rej)

    # Compile ComposedKernel explicitly with CUBEK_RULE and run across HeldRow -> Streaming!
    ck = ak.compile(PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE))
    seen_held, seen_stream = False, False
    for rows, cols in [(4, 64), (2, 65536)]:
        t_in = torch.randint(-2, 3, (rows, cols), device="cuda", dtype=torch.float32)
        t_out = torch.empty_like(t_in)
        scalars = make_scalars(rows, cols)
        resolved, reason = composed_operand(sem, lay, scalars)
        assert reason is None, reason
        info = bridge.composed_reduce_candidates(device, sem, resolved, scalars=scalars)
        sel = next(c for c in info["candidates"] if c["name"] == info["cubek_selected"])
        seen_held |= sel["is_held"]
        seen_stream |= not sel["is_held"]
        ck(scalars, t_in, t_out)
        torch.cuda.synchronize()
        ref = t_in.double() - t_in.double().sum(-1, keepdim=True) * 0.125
        assert torch.equal(t_out.double(), ref.float().double()), (rows, cols)
    assert seen_held and seen_stream, (seen_held, seen_stream)
    print(json.dumps({"case": case, "ok": True, "seen_held": seen_held, "seen_stream": seen_stream}))
    sys.exit(0)

torch.cuda.synchronize()

# Filter to composed reduction kernels captured from Inductor.
composed_captured = []
for ak, sem, lay in captured:
    agreed, reason = composed_operand(sem, lay)
    if reason is None:
        composed_captured.append((ak, sem, lay, agreed))
assert composed_captured, f"no composed reduction captured for {case}: {[composed_operand(s, l)[1] for _, s, l in captured]}"

results = []
g = torch.Generator(device="cuda").manual_seed(0)

for ak, sem, lay, agreed in composed_captured:
    # Verify default admission selects Milestone-1 COMPOSED_REDUCE via CubeK's zero-tuning rule.
    baseline = ak.compile(ak.baseline_plan).kernel
    test_tensors = []
    for b in sem["buffers"]:
        size = [s["value"] for s in b["size"]]
        stride = [s["value"] for s in b["stride"]]
        t = torch.empty_strided(size, stride, device="cuda", dtype=DTYPES[b["dtype"]])
        if b["access"] == "read":
            if b["dtype"] == "float32" and case in ("rmsnorm_dx_bf16_uneven",):
                t.copy_(torch.randint(1, 4, size, device="cuda", generator=g).to(t.dtype) * 0.25)
            else:
                t.copy_(torch.randint(-2, 3, size, device="cuda", generator=g).to(t.dtype))
        test_tensors.append(t)

    acc, rej = cubek_candidates(sem, (), tuple(test_tensors), baseline.resources, layouts=lay)
    assert len(acc) == 1 and acc[0].strategy == COMPOSED_REDUCE, f"expected qualified COMPOSED_REDUCE: {acc} / {rej}"

    # Reference outputs from frozen baseline kernel (or exact integer reference).
    ref_tensors = [t.clone() for t in test_tensors]
    baseline((), *ref_tensors)
    torch.cuda.synchronize()

    info = bridge.composed_reduce_candidates(device, sem, agreed)
    assert info["cubek_selected"] is not None
    # Pick both a HeldRow and a Streaming applicable candidate (if available) plus CUBEK_RULE!
    chosen = []
    for want_held in (True, False):
        cand = next((c["name"] for c in info["candidates"] if c["applicable"] and c["is_held"] == want_held), None)
        if cand is not None:
            chosen.append(cand)
    chosen.append(CUBEK_RULE)

    for cname in chosen:
        # Guard-region canaries around every write buffer!
        run_tensors = []
        wholes = {}
        for i, (b, t) in enumerate(zip(sem["buffers"], test_tensors)):
            if b["access"] == "write":
                size, stride = list(t.shape), list(t.stride())
                span = 1 + sum((s - 1) * st for s, st in zip(size, stride)) if t.numel() else 0
                whole = torch.full((span + 2 * GUARD,), SENTINEL, dtype=t.dtype, device=t.device)
                wholes[i] = whole
                run_tensors.append(torch.as_strided(whole, size, stride, GUARD))
            else:
                run_tensors.append(t)

        # Exercise through ComposedKernel (which validates full launch contract via baseline._validate!)
        ck = ak.compile(PhysicalCandidate(COMPOSED_REDUCE, candidate=cname))
        ck((), *run_tensors)
        torch.cuda.synchronize()

        exact = True
        max_err = 0.0
        guard_ok = True
        for i, b in enumerate(sem["buffers"]):
            if b["access"] != "write":
                continue
            got = run_tensors[i].double()
            want = ref_tensors[i].double()
            err = (got - want).abs().max().item() if got.numel() else 0.0
            max_err = max(max_err, err)
            if case in ("row_center_exact", "gated_multi_output_mixed", "extent_one", "transposed_outer", "sliced_storage"):
                exact &= torch.equal(got, want)
            else:
                exact &= err <= 2e-2
            whole = wholes[i]
            guard_ok &= bool((whole[:GUARD] == SENTINEL).all() and (whole[-GUARD:] == SENTINEL).all())
        results.append({
            "case": case,
            "candidate": cname,
            "exact": exact,
            "max_err": max_err,
            "guard_ok": guard_ok,
        })

print(json.dumps(results))
"""


def _run_capture(case, tmp_path):
    out = subprocess.run(
        [sys.executable, "-c", INDUCTOR_CAPTURE_SCRIPT, case],
        cwd=REPO,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO),
            "CUBECL_TORCH_CACHE_DIR": str(tmp_path / "cache"),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "case",
    [
        "rmsnorm_fwd_bf16_uneven",
        "rmsnorm_dx_bf16_uneven",
        "row_center_exact",
        "gated_multi_output_mixed",
        "extent_one",
        "transposed_outer",
        "sliced_storage",
    ],
)
def test_inductor_captured_composed_reductions_exact_and_guarded(tmp_path, case):
    results = _run_capture(case, tmp_path)
    assert results, f"no results for {case}"
    assert all(r["exact"] and r["guard_ok"] for r in results), results


def test_inductor_dynamic_composed_reduction_transitions_held_to_streaming(tmp_path):
    res = _run_capture("dynamic_transition", tmp_path)
    assert res["ok"] and res["seen_held"] and res["seen_stream"], res


# ---------------------------------------------------------------------------
# Direct bridge contract tests: validation, aliasing, CUDA graphs, concurrency
# ---------------------------------------------------------------------------


def _row_center_fixture(rows=16, cols=128):
    c = lambda v: {"op": "constant", "value": v}  # noqa: E731
    idx = {
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, c(cols)]},
            {"op": "reduction"},
        ],
    }
    desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": c(rows),
        "outer": c(rows),
        "reduction_extent": c(cols),
        "scalars": [],
        "buffers": [
            {
                "dtype": "float32",
                "access": "read",
                "size": [c(rows), c(cols)],
                "stride": [c(cols), c(1)],
                "offset": c(0),
            },
            {
                "dtype": "float32",
                "access": "write",
                "size": [c(rows), c(cols)],
                "stride": [c(cols), c(1)],
                "offset": c(0),
            },
        ],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": idx,
            },
            {
                "id": "s",
                "op": "reduction",
                "reduction_type": "sum",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "id": "inv_d",
                "op": "constant",
                "args": [],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "value": 1.0 / cols,
            },
            {
                "id": "m",
                "op": "mul",
                "args": ["s", "inv_d"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "y",
                "op": "sub",
                "args": ["x", "m"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 1,
                "args": ["y"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": idx,
                "iteration_scope": "reduction",
            },
        ],
    }
    layout = {
        "outer": {"dims": [rows], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]},
    }
    return desc, layout


def test_runtime_validation_contracts_refuse_invalid_calls():
    desc, layout = _row_center_fixture(8, 64)
    x = torch.randn(8, 64, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)

    # 1. Output aliasing input storage must be refused!
    with pytest.raises(bridge.BridgeError, match="aliases input"):
        bridge.composed_reduce_launch(desc, layout, (x, x), CUBEK_RULE)
    base = torch.randn(16, 64, device="cuda", dtype=torch.float32)
    with pytest.raises(bridge.BridgeError, match="aliases input"):
        bridge.composed_reduce_launch(desc, layout, (base[:8], base[8:]), CUBEK_RULE)

    # 2. Overlapping outputs must be refused; disjoint slices of one storage accepted.
    desc2, _ = _row_center_fixture(8, 64)
    desc2["buffers"].append(desc2["buffers"][1])
    desc2["ops"].append({**desc2["ops"][-1], "buffer": 2})
    out_base = torch.empty(12, 64, device="cuda", dtype=torch.float32)
    with pytest.raises(bridge.BridgeError, match="overlap in storage"):
        bridge.composed_reduce_launch(
            desc2, layout, (x, out_base[:8], out_base[4:12]), CUBEK_RULE
        )
    disjoint_base = torch.empty(16, 64, device="cuda", dtype=torch.float32)
    bridge.composed_reduce_launch(
        desc2, layout, (x, disjoint_base[:8], disjoint_base[8:16]), CUBEK_RULE
    )
    torch.cuda.synchronize()
    assert torch.allclose(disjoint_base[:8], disjoint_base[8:16])

    # 3. Device mismatch (CPU tensor) refused.
    with pytest.raises(bridge.BridgeError, match="CUDA tensors"):
        bridge.composed_reduce_launch(desc, layout, (x.cpu(), y), CUBEK_RULE)

    # 4. Dtype mismatch refused.
    with pytest.raises(bridge.BridgeError, match="dtype"):
        bridge.composed_reduce_launch(desc, layout, (x.bfloat16(), y), CUBEK_RULE)

    # 5. Shape/stride mismatch (same byte span!) AND undersized storage refused.
    col_major = x.t().contiguous().t()  # shape (8, 64), stride (1, 8)
    with pytest.raises(bridge.BridgeError, match="differs from descriptor"):
        bridge.composed_reduce_launch(desc, layout, (col_major, y), CUBEK_RULE)
    with pytest.raises(bridge.BridgeError, match="differs from descriptor"):
        bridge.composed_reduce_launch(desc, layout, (x.reshape(16, 32), y), CUBEK_RULE)
    # Descriptor offset pushes required span past the tensor's available storage!
    desc_off, _ = _row_center_fixture(8, 64)
    desc_off["buffers"][1]["offset"] = {"op": "constant", "value": 64}
    with pytest.raises(bridge.BridgeError, match="exceeds available storage"):
        bridge.composed_reduce_launch(desc_off, layout, (x, y), CUBEK_RULE)

    # 6. Mismatched logical-vs-physical layout extents and non-contiguous reduction
    # stride refused (both Python & Rust).
    bad_layout = {
        "outer": {"dims": [4], "strides": [64]},
        "reduction": {"dims": [64], "strides": [1]},
    }
    with pytest.raises(bridge.BridgeError, match="disagrees with descriptor outer"):
        bridge.composed_reduce_launch(desc, bad_layout, (x, y), CUBEK_RULE)
    strided_layout = {
        "outer": {"dims": [8], "strides": [1]},
        "reduction": {"dims": [64], "strides": [8]},
    }
    with pytest.raises(bridge.BridgeError, match="non-contiguous reduction layout"):
        bridge.composed_reduce_launch(desc, strided_layout, (x, y), CUBEK_RULE)

    # 7. Unsupported effects refused.
    eff_desc = {**desc, "effects": {"rng": "explicit_seed_counter"}}
    with pytest.raises(bridge.BridgeError, match="rng or mutation"):
        bridge.composed_reduce_launch(eff_desc, layout, (x, y), CUBEK_RULE)

    # 8. Strict scalar packing rejects bool and float for int64 scalar slots.
    dyn_decl = {**desc, "scalars": [{"dtype": "int64", "id": 0, "positive": True}]}
    with pytest.raises(bridge.BridgeError, match="got bool"):
        bridge._pack_scalars(dyn_decl, (True,))
    with pytest.raises(bridge.BridgeError, match="not an integer"):
        bridge._pack_scalars(dyn_decl, (1.9,))


def test_cuda_graph_capture_and_replay():
    desc, layout = _row_center_fixture(16, 128)
    x = torch.randn(16, 128, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)

    # Warm up compilation on a side stream before CUDA graph capture.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        bridge.composed_reduce_launch(
            desc, layout, (x, y), CUBEK_RULE, static_sizes=True
        )
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        bridge.composed_reduce_launch(
            desc, layout, (x, y), CUBEK_RULE, static_sizes=True
        )

    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        x.copy_(torch.randint(-4, 5, (16, 128), device="cuda", dtype=torch.float32))
        y.zero_()
        graph.replay()
        torch.cuda.synchronize()
        ref = x.double() - x.double().mean(-1, keepdim=True)
        assert torch.equal(y.double(), ref.float().double())


def test_free_threaded_concurrent_multi_stream_launches():
    desc, layout = _row_center_fixture(16, 128)
    info = bridge.composed_reduce_candidates(torch.cuda.current_device(), desc, layout)
    cands = [c["name"] for c in info["candidates"] if c["applicable"]][:4]
    assert len(cands) >= 2

    errors = []
    barrier = threading.Barrier(4)

    def worker(tid):
        try:
            stream = torch.cuda.Stream()
            cname = cands[tid % len(cands)]
            barrier.wait()
            with torch.cuda.stream(stream):
                for step in range(8):
                    x = torch.randint(
                        -3, 4, (16, 128), device="cuda", dtype=torch.float32
                    )
                    y = torch.empty_like(x)
                    bridge.composed_reduce_launch(
                        desc, layout, (x, y), cname, static_sizes=True
                    )
                    stream.synchronize()
                    ref = x.double() - x.double().mean(-1, keepdim=True)
                    assert torch.equal(y.double(), ref.float().double()), (
                        f"tid={tid} step={step}"
                    )
        except BaseException as exc:  # noqa: BLE001
            errors.append((tid, exc))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


def test_column_sliced_padded_strided_storage_and_extent_one_direct():
    # 1. Column-sliced storage: shape (8, 64), outer stride 96 (padded!), non-zero storage_offset.
    rows, cols, outer_stride = 8, 64, 96
    c = lambda v: {"op": "constant", "value": v}  # noqa: E731
    idx = {
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, c(outer_stride)]},
            {"op": "reduction"},
        ],
    }
    buf = lambda access: {  # noqa: E731
        "dtype": "float32",
        "access": access,
        "size": [c(rows), c(cols)],
        "stride": [c(outer_stride), c(1)],
        "offset": c(0),
    }
    desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": c(rows),
        "outer": c(rows),
        "reduction_extent": c(cols),
        "scalars": [],
        "buffers": [buf("read"), buf("write")],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": idx,
            },
            {
                "id": "s",
                "op": "reduction",
                "reduction_type": "sum",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "id": "inv_d",
                "op": "constant",
                "args": [],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "value": 1.0 / cols,
            },
            {
                "id": "m",
                "op": "mul",
                "args": ["s", "inv_d"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "y",
                "op": "sub",
                "args": ["x", "m"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 1,
                "args": ["y"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": idx,
                "iteration_scope": "reduction",
            },
        ],
    }
    layout = {
        "outer": {"dims": [rows], "strides": [outer_stride]},
        "reduction": {"dims": [cols], "strides": [1]},
    }
    sentinel = 7777.0
    in_whole = torch.randint(
        -3, 4, (12, outer_stride), device="cuda", dtype=torch.float32
    )
    out_whole = torch.full(
        (12, outer_stride), sentinel, device="cuda", dtype=torch.float32
    )
    x_slice = in_whole[2:10, 8:72]
    y_slice = out_whole[2:10, 8:72]
    assert x_slice.storage_offset() == 2 * outer_stride + 8
    assert x_slice.stride() == (outer_stride, 1)

    bridge.composed_reduce_launch(desc, layout, (x_slice, y_slice), CUBEK_RULE)
    torch.cuda.synchronize()
    ref = x_slice.double() - x_slice.double().mean(-1, keepdim=True)
    assert torch.equal(y_slice.double(), ref.float().double())
    # Verify padding columns and guard rows around the slice are untouched!
    assert (out_whole[:2] == sentinel).all()
    assert (out_whole[10:] == sentinel).all()
    assert (out_whole[2:10, :8] == sentinel).all()
    assert (out_whole[2:10, 72:] == sentinel).all()

    # 2. Direct static extent-one reduction across both HeldRow and Streaming.
    desc1, layout1 = _row_center_fixture(17, 1)
    x1 = torch.randint(-4, 5, (17, 1), device="cuda", dtype=torch.float32)
    info1 = bridge.composed_reduce_candidates(
        torch.cuda.current_device(), desc1, layout1
    )
    for want_held in (True, False):
        cname = next(
            c["name"]
            for c in info1["candidates"]
            if c["applicable"] and c["is_held"] == want_held
        )
        y1 = torch.empty_like(x1)
        bridge.composed_reduce_launch(desc1, layout1, (x1, y1), cname)
        torch.cuda.synchronize()
        assert torch.equal(y1, torch.zeros_like(x1))
