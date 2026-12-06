"""Comprehensive Milestone 2A multi-reduction integration & contract tests (Task 3.2).

Covers:
- Exact small-integer outputs with guard-region canaries across ``HeldRow``,
  ``Streaming``, and ``CUBEK_RULE`` for ``K = 2`` dependent barriers and
  ``M = 2`` parallel reductions (including outer-only outputs).
- Non-power-of-two ``div_rn`` zero-variance constant rows (``D = 307``,
  ``D = 787``) verifying IEEE nearest-even division is never peeled into
  multiply-by-reciprocal (self-checked against ``float32(D) * float32(1/D) != 1``).
- ``Max``/``Min`` ``NaN`` and ``±inf`` preservation checked independently on
  both outputs and via ``minmax_norm`` across topologies and modes.
- Real ``torch.compile`` Inductor-captured multi-reduction workloads
  (``softmax_fwd`` bf16, ``log_softmax_fwd``, ``logsumexp``,
  ``layernorm_fwd``, ``cosine_sim``, ``var_mean``) verifying gated default
  admission vs pinned ``COMPOSED_REDUCE`` / ``CUBEK_RULE`` execution.
- Dynamic ``AutotunedKernel`` transitions: ``HeldRow <-> Streaming`` on live
  ``torch.compile(..., dynamic=True)`` and
  ``supported (contiguous) -> unsupported (strided) -> supported (contiguous)``
  on a single symbolic-stride ``AutotunedKernel`` without recompilation.
- CUDA graph capture/replay (reduction-scope and outer-only ``K = 2`` kernels).
- Free-threaded multi-stream concurrent launches across multi-reduction graphs.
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
FIXTURES_PATH = Path(__file__).parent / "data" / "multi_reduction_fixtures.json"
GUARD = 64
SENTINEL = 12345.0


def _load_fixtures():
    return json.loads(FIXTURES_PATH.read_text())["fixtures"]


def _first_layout(fx):
    first = next(iter(fx["layouts"].values()))
    return {"outer": first["outer"], "reduction": first["reduction"]}


def _c(v):
    return {"op": "constant", "value": v}


def _idx_2d(cols):
    return {
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, _c(cols)]},
            {"op": "reduction"},
        ],
    }


def _buf_2d(rows, cols, dtype, access):
    return {
        "dtype": dtype,
        "access": access,
        "size": [_c(rows), _c(cols)],
        "stride": [_c(cols), _c(1)],
        "offset": _c(0),
    }


def _buf_1d(length, dtype, access):
    return {
        "dtype": dtype,
        "access": access,
        "size": [_c(length)],
        "stride": [_c(1)],
        "offset": _c(0),
    }


def _guarded_output(shape, dtype, device="cuda"):
    numel = 1
    for d in shape:
        numel *= d
    whole = torch.full((numel + 2 * GUARD,), SENTINEL, dtype=dtype, device=device)
    view = whole[GUARD : GUARD + numel].view(*shape)
    return whole, view


def _check_guard(whole):
    assert bool((whole[:GUARD] == SENTINEL).all()), "leading guard corrupted"
    assert bool((whole[-GUARD:] == SENTINEL).all()), "trailing guard corrupted"


def _pick_modes(desc, layout):
    info = bridge.composed_reduce_candidates(torch.cuda.current_device(), desc, layout)
    assert info["cubek_selected"] is not None
    chosen = []
    for want_held in (True, False):
        cand = next(
            (
                c["name"]
                for c in info["candidates"]
                if c["applicable"] and c["is_held"] == want_held
            ),
            None,
        )
        if cand is not None:
            chosen.append(cand)
    chosen.append(CUBEK_RULE)
    return info, chosen


# ---------------------------------------------------------------------------
# 1. Direct bridge tests: exact small integers, div_rn D=300/773, Max/Min NaN
# ---------------------------------------------------------------------------


def test_exact_small_integers_k2_variance_and_m2_outer_only():
    # A. K = 2 two-pass mean + variance + centered output on small integers (D = 64 -> exact!)
    rows, cols = 17, 64
    desc_k2 = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": _c(rows),
        "outer": _c(rows),
        "reduction_extent": _c(cols),
        "scalars": [],
        "buffers": [
            _buf_2d(rows, cols, "float32", "read"),
            _buf_1d(rows, "float32", "write"),
            _buf_1d(rows, "float32", "write"),
            _buf_2d(rows, cols, "float32", "write"),
        ],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": _idx_2d(cols),
            },
            {
                "id": "s1",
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
                "id": "mean",
                "op": "mul",
                "args": ["s1", "inv_d"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 1,
                "args": ["mean"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "id": "d",
                "op": "sub",
                "args": ["x", "mean"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "d2",
                "op": "mul",
                "args": ["d", "d"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "s2",
                "op": "reduction",
                "reduction_type": "sum",
                "args": ["d2"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "id": "var",
                "op": "mul",
                "args": ["s2", "inv_d"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 2,
                "args": ["var"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "id": "y",
                "op": "add",
                "args": ["d", "var"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 3,
                "args": ["y"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": _idx_2d(cols),
                "iteration_scope": "reduction",
            },
        ],
    }
    layout = {
        "outer": {"dims": [rows], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]},
    }
    info, cands = _pick_modes(desc_k2, layout)
    assert info["barrier_count"] == 2
    assert info["max_items_per_barrier"] == 1
    assert info["has_final_element_stage"] is True
    assert info["held_slots"] == 1  # dead-slot reuse: x [0,1] and d [1,2] share 1 slot
    assert info["live_bytes_per_elem"] == 4

    x = torch.randint(-3, 4, (rows, cols), device="cuda", dtype=torch.float32)
    ref_mean = x.double().mean(dim=-1)
    ref_var = ((x.double() - ref_mean.unsqueeze(-1)) ** 2).mean(dim=-1)
    ref_y = (x.double() - ref_mean.unsqueeze(-1)) + ref_var.unsqueeze(-1)
    for cname in cands:
        w_m, m_out = _guarded_output((rows,), torch.float32)
        w_v, v_out = _guarded_output((rows,), torch.float32)
        w_y, y_out = _guarded_output((rows, cols), torch.float32)
        bridge.composed_reduce_launch(
            desc_k2, layout, (x, m_out, v_out, y_out), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        assert torch.equal(m_out.double(), ref_mean), cname
        assert torch.equal(v_out.double(), ref_var), cname
        assert torch.equal(y_out.double(), ref_y), cname
        for w in (w_m, w_v, w_y):
            _check_guard(w)

    # B. K = 1, M = 2 outer-only `two_sum_stats` (exact on small integers, 0 held bytes!)
    fx_two = _load_fixtures()["two_sum_stats"]
    desc_two = fx_two["descriptor"]
    lay_two = _first_layout(fx_two)
    info2, cands2 = _pick_modes(desc_two, lay_two)
    assert info2["barrier_count"] == 1
    assert info2["max_items_per_barrier"] == 2
    assert info2["has_final_element_stage"] is False
    assert info2["live_bytes_per_elem"] == 0

    r2, c2 = 64, 512
    x2 = torch.randint(-2, 3, (r2, c2), device="cuda", dtype=torch.float32)
    ref_s1 = x2.double().sum(dim=-1)
    ref_s2 = (x2.double() ** 2).sum(dim=-1)
    for cname in cands2:
        w1, s1_out = _guarded_output((r2,), torch.float32)
        w2, s2_out = _guarded_output((r2,), torch.float32)
        bridge.composed_reduce_launch(
            desc_two, lay_two, (x2, s1_out, s2_out), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        assert torch.equal(s1_out.double(), ref_s1), cname
        assert torch.equal(s2_out.double(), ref_s2), cname
        _check_guard(w1)
        _check_guard(w2)


@pytest.mark.parametrize("cols", [307, 787])
def test_div_rn_zero_variance_constant_rows_non_pow2(cols):
    # Non-power-of-two D where `float32(D) * float32(1/D) != 1.0`, so peeling
    # `div_rn(sum, D)` into `mul(sum, float32(1/D))` would provably fail, while
    # `div_rn` keeps exact `mean == c` and `var == 0.0` under EVERY summation order!
    f32 = lambda v: torch.tensor(v, dtype=torch.float32)  # noqa: E731
    assert (f32(float(cols)) * (f32(1.0) / f32(float(cols)))).item() != 1.0, (
        f"D={cols} does not discriminate div_rn from mul(1/D)"
    )
    rows = 8
    desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": _c(rows),
        "outer": _c(rows),
        "reduction_extent": _c(cols),
        "scalars": [],
        "buffers": [
            _buf_2d(rows, cols, "float32", "read"),
            _buf_1d(rows, "float32", "write"),
            _buf_1d(rows, "float32", "write"),
        ],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": _idx_2d(cols),
            },
            {
                "id": "s1",
                "op": "reduction",
                "reduction_type": "sum",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "id": "n_c",
                "op": "constant",
                "args": [],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "value": float(cols),
            },
            {
                "id": "mean",
                "op": "div_rn",
                "args": ["s1", "n_c"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "d",
                "op": "sub",
                "args": ["x", "mean"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "d2",
                "op": "mul",
                "args": ["d", "d"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "s2",
                "op": "reduction",
                "reduction_type": "sum",
                "args": ["d2"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 1,
                "args": ["mean"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "id": "var",
                "op": "truediv",
                "args": ["s2", "n_c"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 2,
                "args": ["var"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }
    layout = {
        "outer": {"dims": [rows], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]},
    }
    _, cands = _pick_modes(desc, layout)
    # Exact dyadic/integer constants: `sum(cols * [c]) == float32(c * cols)` in EVERY
    # summation order, `div_rn(c * cols, cols) == c` exactly, and `mul(c * cols, 1/cols)` drifts!
    x = torch.empty((rows, cols), device="cuda", dtype=torch.float32)
    consts = [1.0, 2.0, -0.5, 0.25, 0.125, -1.5, 3.0, -4.0]
    for r, val in enumerate(consts):
        x[r].fill_(val)
    for cname in cands:
        mean_out = torch.empty((rows,), device="cuda", dtype=torch.float32)
        var_out = torch.empty((rows,), device="cuda", dtype=torch.float32)
        bridge.composed_reduce_launch(
            desc, layout, (x, mean_out, var_out), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        for r, val in enumerate(consts):
            assert mean_out[r].item() == f32(val).item(), (
                f"{cname} D={cols} row {r} mean={mean_out[r].item()}"
            )
            assert var_out[r].item() == 0.0, (
                f"{cname} D={cols} row {r} var={var_out[r].item()}"
            )


def test_minmax_nan_and_inf_preservation_all_modes():
    # A. Direct outer-only parallel [min(x), max(x)] verifies min and max INDEPENDENTLY
    #    on NaN, all -inf, all +inf, finite+-inf, and finite++inf!
    rows_s, cols_s = 8, 64
    desc_mm = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": _c(rows_s),
        "outer": _c(rows_s),
        "reduction_extent": _c(cols_s),
        "scalars": [],
        "buffers": [
            _buf_2d(rows_s, cols_s, "float32", "read"),
            _buf_1d(rows_s, "float32", "write"),
            _buf_1d(rows_s, "float32", "write"),
        ],
        "ops": [
            {
                "id": "x",
                "op": "load",
                "args": [],
                "buffer": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": _idx_2d(cols_s),
            },
            {
                "id": "mn",
                "op": "reduction",
                "reduction_type": "min",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "id": "mx",
                "op": "reduction",
                "reduction_type": "max",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 1,
                "args": ["mn"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "buffer": 2,
                "args": ["mx"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }
    lay_mm = {
        "outer": {"dims": [rows_s], "strides": [cols_s]},
        "reduction": {"dims": [cols_s], "strides": [1]},
    }
    _, cands_mm = _pick_modes(desc_mm, lay_mm)
    xs = torch.randint(-5, 6, (rows_s, cols_s), device="cuda", dtype=torch.float32)
    xs[0, 17] = float("nan")
    xs[1, :] = float("-inf")
    xs[2, :] = float("inf")
    xs[3, 5] = float("-inf")
    xs[4, 29] = float("inf")
    for cname in cands_mm:
        w_mn, mn_out = _guarded_output((rows_s,), torch.float32)
        w_mx, mx_out = _guarded_output((rows_s,), torch.float32)
        bridge.composed_reduce_launch(
            desc_mm, lay_mm, (xs, mn_out, mx_out), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        _check_guard(w_mn)
        _check_guard(w_mx)
        assert torch.isnan(mn_out[0]) and torch.isnan(mx_out[0]), f"{cname} dropped NaN"
        assert mn_out[1].item() == float("-inf") and mx_out[1].item() == float("-inf")
        assert mn_out[2].item() == float("inf") and mx_out[2].item() == float("inf")
        assert mn_out[3].item() == float("-inf")
        assert mx_out[3].item() == xs[3].amax().item()
        assert mn_out[4].item() == xs[4].amin().item()
        assert mx_out[4].item() == float("inf")
        assert torch.equal(mn_out[5:], xs[5:].amin(dim=-1))
        assert torch.equal(mx_out[5:], xs[5:].amax(dim=-1))

    # B. Captured `minmax_norm` fixture (reduction-scope consumer using both min & max).
    fx = _load_fixtures()["minmax_norm"]
    desc = fx["descriptor"]
    layout = _first_layout(fx)
    info, cands = _pick_modes(desc, layout)
    assert info["barrier_count"] == 1
    assert info["max_items_per_barrier"] == 2

    rows, cols = 64, 512
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    x[0, 17] = float("nan")
    x[1, :] = float("-inf")
    x[2, :] = float("inf")
    x[3, 5] = float("-inf")
    x[3, 200] = float("inf")

    for cname in cands:
        w, y = _guarded_output((rows, cols), torch.float32)
        bridge.composed_reduce_launch(desc, layout, (x, y), cname, static_sizes=True)
        torch.cuda.synchronize()
        _check_guard(w)
        # Rows 0..4 all yield NaN under `(x - min) / (max - min + 1e-6)` (`inf - inf` or `NaN`).
        assert torch.isnan(y[0:4]).all(), f"{cname} unexpected non-NaN in rows 0..4"
        # Finite rows match double-precision reference.
        xf = x[4:].double()
        mn = xf.amin(dim=-1, keepdim=True)
        mx = xf.amax(dim=-1, keepdim=True)
        ref = (xf - mn) / (mx - mn + 1e-6)
        assert (y[4:].double() - ref).abs().max().item() < 1e-5, cname


# ---------------------------------------------------------------------------
# 2. Real torch.compile Inductor-captured multi-reduction & dynamic tests
# ---------------------------------------------------------------------------

INDUCTOR_M2A_SCRIPT = r"""
import json, sys
import cubecl_torch.inductor as ci
ci.install()
import torch
import torch.nn.functional as F
from cubecl_torch.compiler.plan import COMPOSED_REDUCE, CUBEK_RULE, PhysicalCandidate
from cubecl_torch.inductor import legality, tuning
from cubecl_torch.runtime import bridge

GUARD = 64
SENTINEL = 12345.0

captured = []
orig_init = tuning.AutotunedKernel.__init__
def record(self, semantic, *args, **kwargs):
    orig_init(self, semantic, *args, **kwargs)
    if self.semantic.get("schema") == 3:
        captured.append((self, self.semantic, self.layouts))
tuning.AutotunedKernel.__init__ = record

case = sys.argv[1]
device = torch.cuda.current_device()
compiled_static = lambda fn: torch.compile(fn, backend=ci.compile_backend, dynamic=False)
compiled_dynamic = lambda fn: torch.compile(fn, backend=ci.compile_backend, dynamic=True)


def _pin_m2a_cubek_rule():
    orig_qual = legality.cubek_qualification_reason
    def _allow_m2a(plan, semantic, scalars):
        if plan.strategy == COMPOSED_REDUCE:
            return None
        return orig_qual(plan, semantic, scalars)
    legality.cubek_qualification_reason = _allow_m2a
    return orig_qual


if case == "dynamic_m2a_transitions":
    # Part A: Dynamic torch.compile softmax crossing HeldRow <-> Streaming on ONE AutotunedKernel
    # without recompiling, verifying per-step launch_count deltas and live `_resolved` modes.
    orig_qual = _pin_m2a_cubek_rule()
    try:
        def fn(x):
            return torch.softmax(x, dim=-1)

        # Stay in the unsplit regime (`outer >= 2 * SM_count`) so Inductor emits ONE
        # dynamic reduction kernel across both short (HeldRow) and long (Streaming) rows.
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        base_outer = max(256, 2 * sm_count)
        compiled_fn = compiled_dynamic(fn)
        x_short = torch.randn(base_outer, 64, device="cuda", dtype=torch.float32)
        y_short = compiled_fn(x_short)
        torch.cuda.synchronize()
        assert torch.allclose(y_short, torch.softmax(x_short, dim=-1), atol=1e-5, rtol=1e-5)

        dyn_entries = [
            (ak, sem, lay)
            for ak, sem, lay in captured
            if sem.get("scalars")
            and len([op for op in sem["ops"] if op.get("op") == "reduction"]) == 2
        ]
        assert dyn_entries, f"expected dynamic softmax kernel, got {len(captured)}"
        ak, sem, lay = dyn_entries[-1]
        n_captured_after_compile = len(captured)
        assert ak.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE), ak.last.plan
        ck = ak.last.kernel
        assert ck.launch_count == 1, ck.launch_count

        # Long row crosses HeldRow -> Streaming on the SAME AutotunedKernel (no recompile!).
        x_long = torch.randn(base_outer + 4, 65536, device="cuda", dtype=torch.float32)
        y_long = compiled_fn(x_long)
        torch.cuda.synchronize()
        assert len(captured) == n_captured_after_compile, "unexpected recompile on x_long"
        assert ak.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE)
        assert ck.launch_count == 2, ck.launch_count
        assert torch.allclose(y_long, torch.softmax(x_long, dim=-1), atol=1e-5, rtol=1e-5)

        # Back to short contiguous (HeldRow) on the SAME AutotunedKernel!
        x_short2 = torch.randn(base_outer + 8, 128, device="cuda", dtype=torch.float32)
        y_short2 = compiled_fn(x_short2)
        torch.cuda.synchronize()
        assert len(captured) == n_captured_after_compile, "unexpected recompile on x_short2"
        assert ak.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE)
        assert ck.launch_count == 3, ck.launch_count
        assert torch.allclose(y_short2, torch.softmax(x_short2, dim=-1), atol=1e-5, rtol=1e-5)

        resolved_names = [v[0] for v in ck._resolved.values()]
        assert any("-held" in n for n in resolved_names), resolved_names
        assert any("-streaming" in n for n in resolved_names), resolved_names

        # Part B: Single symbolic-stride AutotunedKernel transitioning
        #   supported (contiguous) -> unsupported (non-contiguous strided) -> supported (contiguous)
        # without Dynamo recompilation!
        c = lambda v: {"op": "constant", "value": v}
        dyn_lse = {
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "scalar", "slot": 0},
            "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [
                {"id": 0, "dtype": "int64", "positive": True},
                {"id": 1, "dtype": "int64", "positive": True},
                {"id": 2, "dtype": "int64", "positive": True},
                {"id": 3, "dtype": "int64", "positive": True},
            ],
            "buffers": [
                {
                    "dtype": "float32",
                    "access": "read",
                    "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                    "stride": [{"op": "scalar", "slot": 2}, {"op": "scalar", "slot": 3}],
                    "offset": c(0),
                },
                {
                    "dtype": "float32",
                    "access": "write",
                    "size": [{"op": "scalar", "slot": 0}],
                    "stride": [c(1)],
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
                    "index": {
                        "op": "add",
                        "args": [
                            {"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 2}]},
                            {"op": "mul", "args": [{"op": "reduction"}, {"op": "scalar", "slot": 3}]},
                        ],
                    },
                },
                {
                    "id": "m",
                    "op": "reduction",
                    "reduction_type": "max",
                    "args": ["x"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "source_dtype": "float32",
                    "accumulator_dtype": "float32",
                },
                {"id": "d", "op": "sub", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "e", "op": "exp", "args": ["d"], "dtype": "float32", "semantic_dtype": "float32"},
                {
                    "id": "s",
                    "op": "reduction",
                    "reduction_type": "sum",
                    "args": ["e"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "source_dtype": "float32",
                    "accumulator_dtype": "float32",
                },
                {"id": "ls", "op": "log", "args": ["s"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "out", "op": "add", "args": ["m", "ls"], "dtype": "float32", "semantic_dtype": "float32"},
                {
                    "op": "store",
                    "buffer": 1,
                    "args": ["out"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "index": {"op": "linear"},
                    "iteration_scope": "outer",
                },
            ],
        }
        dyn_layouts = {
            "x": {
                "outer": {"dims": [{"op": "scalar", "slot": 0}], "strides": [{"op": "scalar", "slot": 2}]},
                "reduction": {"dims": [{"op": "scalar", "slot": 1}], "strides": [{"op": "scalar", "slot": 3}]},
                "offset": c(0),
                "symbolic": True,
            }
        }
        ak_fb = tuning.AutotunedKernel(
            dyn_lse, torch.device(f"cuda:{device}"), "default", layouts=dyn_layouts
        )
        # Step B1: supported contiguous (8, 64), stride (64, 1) -> COMPOSED_REDUCE CUBEK_RULE
        xb1 = torch.randn(8, 64, device="cuda", dtype=torch.float32)
        yb1 = torch.empty((8,), device="cuda", dtype=torch.float32)
        ak_fb((8, 64, 64, 1), xb1, yb1)
        torch.cuda.synchronize()
        assert ak_fb.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE), ak_fb.last.plan
        fb_ck = ak_fb.last.kernel
        assert fb_ck.launch_count == 1
        assert torch.allclose(yb1, torch.logsumexp(xb1, dim=-1), atol=1e-5, rtol=1e-5)

        # Step B2: unsupported strided transpose (8, 64), stride (1, 8) -> native fallback!
        xb2 = torch.randn(64, 8, device="cuda", dtype=torch.float32).t()
        yb2 = torch.empty((8,), device="cuda", dtype=torch.float32)
        ak_fb((8, 64, 1, 8), xb2, yb2)
        torch.cuda.synchronize()
        assert ak_fb.last.plan.strategy != COMPOSED_REDUCE, ak_fb.last.plan
        assert fb_ck.launch_count == 1, "composed kernel must not launch on unsupported strided layout"
        assert torch.allclose(yb2, torch.logsumexp(xb2, dim=-1), atol=1e-5, rtol=1e-5)

        # Step B3: back to supported contiguous (8, 64), stride (64, 1) -> COMPOSED_REDUCE CUBEK_RULE!
        xb3 = torch.randn(8, 64, device="cuda", dtype=torch.float32)
        yb3 = torch.empty((8,), device="cuda", dtype=torch.float32)
        ak_fb((8, 64, 64, 1), xb3, yb3)
        torch.cuda.synchronize()
        assert ak_fb.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE), ak_fb.last.plan
        assert fb_ck.launch_count == 2
        assert torch.allclose(yb3, torch.logsumexp(xb3, dim=-1), atol=1e-5, rtol=1e-5)

        print(json.dumps({
            "ok": True,
            "resolved": resolved_names,
            "fallback_plan": ak_fb.last.plan.strategy,
        }))
    finally:
        legality.cubek_qualification_reason = orig_qual
    sys.exit(0)


# Static Inductor-captured multi-reduction cases (verifies default holdout + pinned execution!)
if case == "softmax_fwd_bf16":
    def fn(x):
        return torch.softmax(x, dim=-1)
    inputs = (torch.randn(16, 256, device="cuda", dtype=torch.bfloat16),)
elif case == "log_softmax_fwd":
    def fn(x):
        return F.log_softmax(x, dim=-1)
    inputs = (torch.randn(16, 256, device="cuda", dtype=torch.float32),)
elif case == "logsumexp_inf":
    def fn(x):
        return torch.logsumexp(x, dim=-1)
    x = torch.randn(16, 256, device="cuda", dtype=torch.float32)
    x[0, :] = float("-inf")
    x[1, 13] = float("inf")
    inputs = (x,)
elif case == "layernorm_fwd_d307":
    w = torch.randn(307, device="cuda", dtype=torch.float32)
    b = torch.randn(307, device="cuda", dtype=torch.float32)
    def fn(x, w, b):
        return F.layer_norm(x, (307,), w, b, 1e-5)
    x = torch.randn(16, 307, device="cuda", dtype=torch.float32)
    x[0, :] = 1.0  # exact div_rn constant row (307 * float32(1/307) != 1.0!)
    inputs = (x, w, b)
elif case == "cosine_sim":
    def fn(a, b):
        return F.cosine_similarity(a, b, dim=-1)
    inputs = (
        torch.randn(16, 256, device="cuda", dtype=torch.float32),
        torch.randn(16, 256, device="cuda", dtype=torch.float32),
    )
elif case == "var_mean_d307":
    def fn(x):
        return torch.var_mean(x, dim=-1, correction=0)
    x = torch.randn(16, 307, device="cuda", dtype=torch.float32)
    x[0, :] = 1.0  # exact div_rn constant row (307 * float32(1/307) != 1.0!)
    inputs = (x,)
else:
    raise ValueError(f"unknown case {case}")

# 1. Under default admission, Milestone 2A multi-reductions stay gated (native path runs).
compiled_fn = compiled_static(fn)
ref_out = compiled_fn(*inputs)
torch.cuda.synchronize()
m2a_kernels = [
    (ak, sem, lay)
    for ak, sem, lay in captured
    if legality.composed_operand(sem, lay)[1] is None
]
assert m2a_kernels, f"no composed M2A kernel captured for {case}"
for ak, sem, lay in m2a_kernels:
    assert ak.last.plan.strategy != COMPOSED_REDUCE, (
        f"{case} must stay gated under default admission, got {ak.last.plan}"
    )

# 2. Under experimental pinning, execute each captured kernel through HeldRow, Streaming, & CUBEK_RULE!
orig_qual = _pin_m2a_cubek_rule()
try:
    ak, sem, lay = m2a_kernels[-1]
    agreed, why = legality.composed_operand(sem, lay)
    assert why is None, why
    info = bridge.composed_reduce_candidates(device, sem, agreed)
    cands = []
    for want_held in (True, False):
        c = next((e["name"] for e in info["candidates"] if e["applicable"] and e["is_held"] == want_held), None)
        if c is not None:
            cands.append(c)
    cands.append(CUBEK_RULE)

    # Run compiled function with pinned candidate via tuning.candidates override!
    orig_cands = tuning.candidates
    tol = 2e-2 if case == "softmax_fwd_bf16" else 1e-4
    for cname in cands:
        def _pinned(s, sc, ts, tgt, **kw):
            if s is sem:
                return [PhysicalCandidate(COMPOSED_REDUCE, candidate=cname)], []
            return orig_cands(s, sc, ts, tgt, **kw)
        tuning.candidates = _pinned
        ak._legality.clear()
        ak._local_keys.clear()
        ak.selections.clear()
        try:
            got = compiled_fn(*inputs)
            torch.cuda.synchronize()
        finally:
            tuning.candidates = orig_cands
        assert ak.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=cname), ak.last.plan
        if isinstance(ref_out, tuple):
            for g_t, r_t in zip(got, ref_out):
                assert torch.allclose(g_t, r_t, atol=tol, rtol=tol, equal_nan=True), (case, cname)
            if case == "var_mean_d307":
                assert got[0][0].item() == 0.0, f"{cname} var_mean D=307 const row var={got[0][0].item()}"
                assert got[1][0].item() == 1.0, f"{cname} var_mean D=307 const row mean={got[1][0].item()}"
        else:
            assert torch.allclose(got, ref_out, atol=tol, rtol=tol, equal_nan=True), (case, cname)
            if case == "layernorm_fwd_d307":
                # Row 0 is constant 1.0 -> exact `mean == 1.0`, exact `x - mean == 0.0`, so `out[0] == b`!
                assert torch.equal(got[0], b), f"{cname} layernorm_fwd D=307 const row drifted from b"
            if case == "logsumexp_inf":
                assert got[0].item() == float("-inf")
                assert got[1].item() == float("inf")
finally:
    legality.cubek_qualification_reason = orig_qual

print(json.dumps({"case": case, "ok": True, "candidates": cands}))
"""


def _run_m2a_capture(case, tmp_path):
    out = subprocess.run(
        [sys.executable, "-c", INDUCTOR_M2A_SCRIPT, case],
        cwd=REPO,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO),
            "CUBECL_TORCH_CACHE_DIR": str(tmp_path / "cache"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise AssertionError(
            f"case {case} subprocess failed (rc={out.returncode}):\n"
            f"STDOUT:\n{out.stdout}\nSTDERR:\n{out.stderr}"
        )
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "case",
    [
        "softmax_fwd_bf16",
        "log_softmax_fwd",
        "logsumexp_inf",
        "layernorm_fwd_d307",
        "cosine_sim",
        "var_mean_d307",
    ],
)
def test_inductor_captured_m2a_gated_and_pinned_all_modes(tmp_path, case):
    res = _run_m2a_capture(case, tmp_path)
    assert res["ok"] and len(res["candidates"]) >= 2, res


def test_inductor_dynamic_m2a_held_streaming_and_layout_fallback(tmp_path):
    res = _run_m2a_capture("dynamic_m2a_transitions", tmp_path)
    assert res["ok"], res


# ---------------------------------------------------------------------------
# 3. CUDA graph capture & free-threaded multi-stream concurrency (M2A)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture_name", ["softmax_fwd", "logsumexp"])
def test_m2a_cuda_graph_capture_and_replay(fixture_name):
    fx = _load_fixtures()[fixture_name]
    desc = fx["descriptor"]
    layout = _first_layout(fx)
    rows, cols = 64, 512
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    y = (
        torch.empty((rows, cols), device="cuda", dtype=torch.float32)
        if fixture_name == "softmax_fwd"
        else torch.empty((rows,), device="cuda", dtype=torch.float32)
    )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        bridge.composed_reduce_launch(
            desc, layout, (x, y), CUBEK_RULE, static_sizes=True
        )
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bridge.composed_reduce_launch(
            desc, layout, (x, y), CUBEK_RULE, static_sizes=True
        )

    for seed in (11, 22, 33):
        torch.manual_seed(seed)
        x.copy_(torch.randn(rows, cols, device="cuda", dtype=torch.float32))
        y.zero_()
        graph.replay()
        torch.cuda.synchronize()
        ref = (
            torch.softmax(x.double(), dim=-1).float()
            if fixture_name == "softmax_fwd"
            else torch.logsumexp(x.double(), dim=-1).float()
        )
        assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5), (fixture_name, seed)


def test_m2a_free_threaded_concurrent_multi_stream_launches():
    fixtures = _load_fixtures()
    workloads = ["softmax_fwd", "logsumexp", "minmax_norm", "two_sum_stats"]
    errors = []
    barrier = threading.Barrier(len(workloads))

    def worker(tid, name):
        try:
            fx = fixtures[name]
            desc = fx["descriptor"]
            layout = _first_layout(fx)
            info = bridge.composed_reduce_candidates(
                torch.cuda.current_device(), desc, layout
            )
            cands = [c["name"] for c in info["candidates"] if c["applicable"]][:3]
            assert cands
            stream = torch.cuda.Stream()
            barrier.wait(timeout=30.0)
            with torch.cuda.stream(stream):
                for step in range(6):
                    cname = cands[step % len(cands)]
                    x = torch.randn(64, 512, device="cuda", dtype=torch.float32)
                    if name == "softmax_fwd":
                        y = torch.empty_like(x)
                        bridge.composed_reduce_launch(
                            desc, layout, (x, y), cname, static_sizes=True
                        )
                        stream.synchronize()
                        ref = torch.softmax(x.double(), dim=-1).float()
                        assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
                    elif name == "logsumexp":
                        y = torch.empty((64,), device="cuda", dtype=torch.float32)
                        bridge.composed_reduce_launch(
                            desc, layout, (x, y), cname, static_sizes=True
                        )
                        stream.synchronize()
                        ref = torch.logsumexp(x.double(), dim=-1).float()
                        assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
                    elif name == "minmax_norm":
                        y = torch.empty_like(x)
                        bridge.composed_reduce_launch(
                            desc, layout, (x, y), cname, static_sizes=True
                        )
                        stream.synchronize()
                        xd = x.double()
                        mn = xd.amin(dim=-1, keepdim=True)
                        mx = xd.amax(dim=-1, keepdim=True)
                        ref = ((xd - mn) / (mx - mn + 1e-6)).float()
                        assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
                    else:  # two_sum_stats
                        s1 = torch.empty((64,), device="cuda", dtype=torch.float32)
                        s2 = torch.empty((64,), device="cuda", dtype=torch.float32)
                        bridge.composed_reduce_launch(
                            desc, layout, (x, s1, s2), cname, static_sizes=True
                        )
                        stream.synchronize()
                        assert torch.allclose(
                            s1, x.double().sum(-1).float(), atol=1e-4, rtol=1e-4
                        )
                        assert torch.allclose(
                            s2, (x.double() ** 2).sum(-1).float(), atol=1e-3, rtol=1e-4
                        )
        except BaseException as exc:  # noqa: BLE001
            barrier.abort()
            errors.append((tid, name, exc))

    threads = [
        threading.Thread(target=worker, args=(i, name))
        for i, name in enumerate(workloads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
