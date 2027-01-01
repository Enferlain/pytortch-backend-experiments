"""Comprehensive Milestone 2B coupled-Welford integration & contract tests (Task 3.2).

Covers:
- Exact weights up to ``2**24`` via ``welford_combine`` and exact element
  counts across ``welford_reduce`` (``D = 1..8192``).
- Constant rows (``m2 == 0.0`` under default ``div.full``), including huge and
  non-power-of-two extents (``D = 307``, ``D = 787``, ``3e19``).
- Singleton ``D = 1`` ``NaN`` and single-nonempty-partial ``NaN`` propagation
  into BOTH ``mean`` and ``m2`` across ``HeldRow``, ``Streaming``, and
  ``CUBEK_RULE``.
- ``±inf`` and exact zero-weight partial identity semantics in BOTH operand
  positions (valid, dirty ``1e38``, ``±inf``, and ``NaN`` payloads).
- One-value-per-row broadcast consistency in fused normalization epilogues
  (``layernorm_fwd_welford_train_{f32,bf16}``) with guard-region canaries.
- Mixed ``welford_reduce + sum`` barrier (``welford_plus_sum``).
- Split ``GroupNorm`` and ``var_mean`` stages BOTH independently and end-to-end,
  including **mixed native masked-producer + ecosystem ``welford_combine``
  execution** (``GroupNorm 1x640x32x32`` and ``var_mean 8x300000``).
- Dynamic ``AutotunedKernel`` transitions (``HeldRow <-> Streaming`` and
  ``supported (contiguous) -> unsupported (strided) -> supported (contiguous)``)
  on a single dynamic Welford ``AutotunedKernel`` without recompilation.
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


def _guarded_output(shape, dtype, device="cuda", *, stride=None):
    numel = 1
    for d in shape:
        numel *= d
    whole = torch.full((numel + 2 * GUARD,), SENTINEL, dtype=dtype, device=device)
    if stride is None:
        view = whole[GUARD : GUARD + numel].view(*shape)
    else:
        view = torch.as_strided(whole, shape, stride, storage_offset=GUARD)
    return whole, view


def _buf_shape_stride(decl):
    return (
        tuple(int(v["value"]) for v in decl["size"]),
        tuple(int(v["value"]) for v in decl["stride"]),
    )


def _check_guard(whole):
    assert bool((whole[:GUARD] == SENTINEL).all()), "leading guard corrupted"
    assert bool((whole[-GUARD:] == SENTINEL).all()), "trailing guard corrupted"


def _pick_modes(desc, layout, *, require_both=True):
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
    if require_both:
        assert len(chosen) == 2, f"expected both HeldRow and Streaming, got {chosen}"
    chosen.append(CUBEK_RULE)
    return info, chosen


def _welford_reduce_desc(rows, cols):
    return {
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
                "id": "w",
                "op": "reduction",
                "reduction_type": "welford_reduce",
                "args": ["x"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "id": "m",
                "op": "reduction_component",
                "args": ["w"],
                "index": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "q",
                "op": "reduction_component",
                "args": ["w"],
                "index": 1,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "cnt",
                "op": "reduction_component",
                "args": ["w"],
                "index": 2,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 1,
                "args": ["m"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "buffer": 2,
                "args": ["q"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "buffer": 3,
                "args": ["cnt"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }


def _welford_combine_desc(rows, splits):
    return {
        "schema": 3,
        "index_dtype": "int64",
        "numel": _c(rows),
        "outer": _c(rows),
        "reduction_extent": _c(splits),
        "scalars": [],
        "buffers": [
            _buf_2d(rows, splits, "float32", "read"),
            _buf_2d(rows, splits, "float32", "read"),
            _buf_2d(rows, splits, "float32", "read"),
            _buf_1d(rows, "float32", "write"),
            _buf_1d(rows, "float32", "write"),
            _buf_1d(rows, "float32", "write"),
        ],
        "ops": [
            {
                "id": "pm",
                "op": "load",
                "args": [],
                "buffer": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": _idx_2d(splits),
            },
            {
                "id": "pq",
                "op": "load",
                "args": [],
                "buffer": 1,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": _idx_2d(splits),
            },
            {
                "id": "pw",
                "op": "load",
                "args": [],
                "buffer": 2,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": _idx_2d(splits),
            },
            {
                "id": "w",
                "op": "reduction",
                "reduction_type": "welford_combine",
                "args": ["pm", "pq", "pw"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "source_dtype": "float32",
                "accumulator_dtype": "float32",
            },
            {
                "id": "m",
                "op": "reduction_component",
                "args": ["w"],
                "index": 0,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "q",
                "op": "reduction_component",
                "args": ["w"],
                "index": 1,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "cnt",
                "op": "reduction_component",
                "args": ["w"],
                "index": 2,
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 3,
                "args": ["m"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "buffer": 4,
                "args": ["q"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
            {
                "op": "store",
                "buffer": 5,
                "args": ["cnt"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }


# ---------------------------------------------------------------------------
# 1. Numerical contracts: weights up to 2^24, constant rows, singleton NaN,
#    ±inf, and zero-weight partial identity in both operand positions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cols", [1, 5, 31, 33, 307, 787, 1280])
def test_welford_reduce_constant_rows_singleton_nan_and_inf(cols):
    rows = 12
    desc = _welford_reduce_desc(rows, cols)
    layout = {
        "outer": {"dims": [rows], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]},
    }
    _, cands = _pick_modes(desc, layout)

    torch.manual_seed(cols)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32) * 2.0 + 17.5
    # Row 0: non-power-of-two constant 0.3 -> exact mean == 0.3, exact m2 == 0.0 under div.full
    x[0, :] = 0.3
    # Row 1: negative constant -0.375
    x[1, :] = -0.375
    # Row 2: huge constant 3e19
    x[2, :] = 3e19
    # Row 3: NaN at index 0 (covers D == 1 singleton NaN!)
    x[3, 0] = float("nan")
    # Row 4: NaN at last element
    x[4, -1] = float("nan")
    # Row 5: +inf at index 0
    x[5, 0] = float("inf")
    # Row 6: -inf at last element
    x[6, -1] = float("-inf")
    # Row 7: all +inf (D == 1 -> exact (+inf, 0.0); D > 1 -> nonfinite matching eager/Triton)
    x[7, :] = float("inf")

    for cname in cands:
        wm, m_out = _guarded_output((rows,), torch.float32)
        wq, q_out = _guarded_output((rows,), torch.float32)
        ww, w_out = _guarded_output((rows,), torch.float32)
        bridge.composed_reduce_launch(
            desc, layout, (x, m_out, q_out, w_out), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        _check_guard(wm)
        _check_guard(wq)
        _check_guard(ww)

        # Exact weights across all rows.
        assert torch.equal(w_out, torch.full((rows,), float(cols), device="cuda")), (
            cols,
            cname,
        )
        # Constant rows: exact mean and exact m2 == 0.0!
        assert m_out[0].item() == x[0, 0].item(), (cols, cname)
        assert q_out[0].item() == 0.0, (cols, cname, q_out[0].item())
        assert m_out[1].item() == x[1, 0].item() and q_out[1].item() == 0.0, (
            cols,
            cname,
        )
        assert m_out[2].item() == x[2, 0].item() and q_out[2].item() == 0.0, (
            cols,
            cname,
        )
        # NaN rows (including D == 1 singleton): BOTH mean and m2 MUST be NaN!
        for r in (3, 4):
            assert torch.isnan(m_out[r]) and torch.isnan(q_out[r]), (
                cols,
                cname,
                r,
                m_out[r].item(),
                q_out[r].item(),
            )
        # ±inf rows: D == 1 has exact (±inf, NaN, 1.0) matching PyTorch eager; D > 1 MUST have BOTH mean and m2 nonfinite.
        if cols == 1:
            assert m_out[5].item() == float("inf") and torch.isnan(q_out[5])
            assert m_out[6].item() == float("-inf") and torch.isnan(q_out[6])
        else:
            for r in (5, 6):
                assert not torch.isfinite(m_out[r]) and not torch.isfinite(q_out[r]), (
                    cols,
                    cname,
                    r,
                    m_out[r].item(),
                    q_out[r].item(),
                )
        # All +inf row: D == 1 is (+inf, NaN); D > 1 has BOTH mean and m2 nonfinite.
        if cols == 1:
            assert m_out[7].item() == float("inf") and torch.isnan(q_out[7]), (
                cols,
                cname,
            )
        else:
            assert not torch.isfinite(m_out[7]) and not torch.isfinite(q_out[7]), (
                cols,
                cname,
                m_out[7].item(),
                q_out[7].item(),
            )
        # General finite rows 8..12 match float64 reference.
        xd = x[8:].double()
        ref_m = xd.mean(dim=-1)
        ref_q = ((xd - ref_m.unsqueeze(-1)) ** 2).sum(dim=-1)
        assert (m_out[8:].double() - ref_m).abs().max().item() < 1e-4, (cols, cname)
        assert (q_out[8:].double() - ref_q).abs().max().item() < 1e-2, (cols, cname)


def test_welford_combine_exact_2_to_24_and_zero_weight_both_positions():
    # 10 rows x 37 splits testing:
    # - Row 0: exact total weight == 2**24 (16,777,216) across 32 active + 5 dirty empty splits.
    # - Row 1: dirty zero-weight LHS prefix (NaN, ±inf, 1e38) + valid finite RHS.
    # - Row 2: valid finite LHS + dirty zero-weight RHS suffix (NaN, ±inf, 1e38).
    # - Row 3: singleton +inf at split 0 + 36 dirty zero-weight splits -> (+inf, 0.0, 1.0).
    # - Row 4: 36 dirty zero-weight splits + singleton -inf at split 36 -> (-inf, 0.0, 1.0).
    # - Row 5: singleton NaN partial (NaN, 0.0, 1.0) at split 7 + 36 empty -> (NaN, NaN, 1.0).
    # - Row 6: all zero-weight dirty partials (NaN, ±inf, 1e38) -> exact (0.0, 0.0, 0.0).
    # - Row 7: alternating dirty zero-weight and constant 1.25 -> exact (1.25, 0.0, w).
    # - Row 8: +inf partial + -inf partial -> mean == NaN, m2 == NaN.
    # - Row 9: general finite partials.
    rows, splits = 10, 37
    desc = _welford_combine_desc(rows, splits)
    layout = {
        "outer": {"dims": [rows], "strides": [splits]},
        "reduction": {"dims": [splits], "strides": [1]},
    }
    _, cands = _pick_modes(desc, layout)

    pm = torch.zeros((rows, splits), device="cuda", dtype=torch.float32)
    pq = torch.zeros((rows, splits), device="cuda", dtype=torch.float32)
    pw = torch.zeros((rows, splits), device="cuda", dtype=torch.float32)

    # Row 0: 32 splits * 524,288 = 16,777,216 == 2**24 exactly!
    for s in range(32):
        pm[0, s] = 2.0 + (s % 4) * 0.25
        pq[0, s] = 128.0 * (s + 1)
        pw[0, s] = float(1 << 19)
    for s in range(32, splits):
        pm[0, s] = float("nan") if s % 2 == 0 else float("inf")
        pq[0, s] = 1e38
        pw[0, s] = 0.0

    # Row 1: dirty LHS prefix (0..18) + finite RHS (18..37)
    for s in range(18):
        pm[1, s] = [float("nan"), float("inf"), float("-inf"), 1e38][s % 4]
        pq[1, s] = [float("inf"), float("nan"), -1e38, 1e38][s % 4]
        pw[1, s] = 0.0
    for s in range(18, splits):
        pm[1, s] = (s - 25) * 0.5
        pq[1, s] = 10.0 + s
        pw[1, s] = 12.0

    # Row 2: finite LHS (0..19) + dirty RHS suffix (19..37)
    for s in range(19):
        pm[2, s] = (s - 9) * 0.5
        pq[2, s] = 20.0 + s
        pw[2, s] = 12.0
    for s in range(19, splits):
        pm[2, s] = [float("nan"), float("inf"), float("-inf"), 1e38][s % 4]
        pq[2, s] = [float("inf"), float("nan"), -1e38, 1e38][s % 4]
        pw[2, s] = 0.0

    # Row 3: singleton +inf at 0 + dirty empty elsewhere
    pm[3, :] = float("nan")
    pq[3, :] = float("inf")
    pw[3, :] = 0.0
    pm[3, 0] = float("inf")
    pq[3, 0] = 0.0
    pw[3, 0] = 1.0

    # Row 4: dirty empty prefix + singleton -inf at last
    pm[4, :] = 1e38
    pq[4, :] = float("nan")
    pw[4, :] = 0.0
    pm[4, splits - 1] = float("-inf")
    pq[4, splits - 1] = 0.0
    pw[4, splits - 1] = 1.0

    # Row 5: singleton NaN partial (NaN, 0.0, 1.0) + empty -> MUST yield (NaN, NaN, 1.0)
    pm[5, 7] = float("nan")
    pq[5, 7] = 0.0
    pw[5, 7] = 1.0

    # Row 6: all dirty zero-weight -> exact (0.0, 0.0, 0.0)
    for s in range(splits):
        pm[6, s] = [float("nan"), float("inf"), float("-inf"), 1e38][s % 4]
        pq[6, s] = [float("inf"), float("nan"), 1e38, -1e38][s % 4]
        pw[6, s] = 0.0

    # Row 7: alternating dirty zero-weight and constant 1.25
    active_count_7 = 0
    for s in range(splits):
        if s % 2 == 0:
            pm[7, s] = float("nan")
            pq[7, s] = float("inf")
            pw[7, s] = 0.0
        else:
            pm[7, s] = 1.25
            pq[7, s] = 0.0
            pw[7, s] = 16.0
            active_count_7 += 16

    # Row 8: +inf partial + -inf partial
    pm[8, 2] = float("inf")
    pw[8, 2] = 4.0
    pm[8, 20] = float("-inf")
    pw[8, 20] = 4.0

    # Row 9: general finite
    for s in range(splits):
        pm[9, s] = ((s * 7 + 3) % 19) - 9.0
        pq[9, s] = (s + 1) * 25.0
        pw[9, s] = 64.0

    def _ref_combine_row(r):
        w_acc = 0.0
        m_acc = 0.0
        q_acc = 0.0
        for s in range(splits):
            w = float(pw[r, s].item())
            if w == 0.0:
                continue
            m = float(pm[r, s].item())
            q = float(pq[r, s].item())
            if w_acc == 0.0:
                w_acc, m_acc, q_acc = w, m, q
            else:
                nw = w_acc + w
                delta = m - m_acc
                m_acc += delta * (w / nw)
                q_acc += q + delta * delta * w_acc * (w / nw)
                w_acc = nw
        return m_acc, q_acc, w_acc

    for cname in cands:
        wm, m_out = _guarded_output((rows,), torch.float32)
        wq, q_out = _guarded_output((rows,), torch.float32)
        ww, w_out = _guarded_output((rows,), torch.float32)
        bridge.composed_reduce_launch(
            desc, layout, (pm, pq, pw, m_out, q_out, w_out), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        _check_guard(wm)
        _check_guard(wq)
        _check_guard(ww)

        # Row 0: exact 2**24 weight!
        rm0, rq0, rw0 = _ref_combine_row(0)
        assert w_out[0].item() == float(1 << 24) == rw0, (cname, w_out[0].item(), rw0)
        assert abs(m_out[0].item() - rm0) < 1e-4, cname
        assert abs(q_out[0].item() - rq0) / max(rq0, 1.0) < 1e-4, cname

        # Rows 1, 2, 9: finite matches fp64 ignoring dirty zero-weight slots.
        for r in (1, 2, 9):
            rm, rq, rw = _ref_combine_row(r)
            assert w_out[r].item() == rw, (cname, r)
            assert abs(m_out[r].item() - rm) < 1e-4, (cname, r)
            assert abs(q_out[r].item() - rq) / max(rq, 1.0) < 1e-4, (cname, r)

        # Rows 3, 4: singleton ±inf preserved cleanly despite dirty empty splits!
        assert (m_out[3].item(), q_out[3].item(), w_out[3].item()) == (
            float("inf"),
            0.0,
            1.0,
        ), cname
        assert (m_out[4].item(), q_out[4].item(), w_out[4].item()) == (
            float("-inf"),
            0.0,
            1.0,
        ), cname

        # Row 5: singleton nonempty NaN partial -> BOTH mean and m2 are NaN!
        assert (
            torch.isnan(m_out[5]) and torch.isnan(q_out[5]) and w_out[5].item() == 1.0
        ), (cname, m_out[5].item(), q_out[5].item(), w_out[5].item())

        # Row 6: all zero-weight dirty partials -> exact (0.0, 0.0, 0.0).
        assert (m_out[6].item(), q_out[6].item(), w_out[6].item()) == (
            0.0,
            0.0,
            0.0,
        ), cname

        # Row 7: alternating dirty zero-weight + constant 1.25 -> exact (1.25, 0.0, w).
        assert (m_out[7].item(), q_out[7].item(), w_out[7].item()) == (
            1.25,
            0.0,
            float(active_count_7),
        ), cname

        # Row 8: +inf + -inf -> mean == NaN and m2 is nonfinite (never finite!).
        assert torch.isnan(m_out[8]) and not torch.isfinite(q_out[8]), (
            cname,
            m_out[8].item(),
            q_out[8].item(),
        )


# ---------------------------------------------------------------------------
# 2. Fused normalization broadcast consistency, mixed Welford+Sum, and
#    independent + end-to-end unmasked split GroupNorm fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name,dtype",
    [
        ("layernorm_fwd_welford_train_f32", torch.float32),
        ("layernorm_fwd_welford_train_bf16", torch.bfloat16),
    ],
)
def test_fused_layernorm_broadcast_consistency_and_guard_canaries(fixture_name, dtype):
    fx = _load_fixtures()[fixture_name]
    desc = fx["descriptor"]
    layout = _first_layout(fx)
    _, cands = _pick_modes(desc, layout)

    rows, cols = 64, 1280
    torch.manual_seed(42)
    x = torch.randn(rows, cols, device="cuda", dtype=dtype) * 1.5 + 10.0
    # Row 0: constant 1.0 -> every output column MUST equal bias[c] (proves identical broadcast!)
    x[0, :] = 1.0
    # Row 1: asymmetric large-offset non-power-of-two row where different reduction
    # orders round differently by ULPs, with identical values placed across all warps
    # at indices 0::32 so every warp must observe the EXACT same broadcast (mean, rstd).
    x[1] = (torch.randn(cols, device="cuda", dtype=torch.float32) * 3.1 + 1000.3).to(
        dtype
    )
    x[1, 0::32] = 1.25
    w = torch.ones(cols, device="cuda", dtype=dtype)
    b = torch.linspace(-1.0, 1.0, cols, device="cuda", dtype=dtype)

    for cname in cands:
        wm, m_out = _guarded_output((rows, 1), torch.float32)
        wr, r_out = _guarded_output((rows, 1), torch.float32)
        wy, y_out = _guarded_output((rows, cols), dtype)
        bridge.composed_reduce_launch(
            desc, layout, (x, w, b, m_out, r_out, y_out), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        _check_guard(wm)
        _check_guard(wr)
        _check_guard(wy)

        # Row 0: exact constant 1.0 -> y[0, :] == b[:] bit-for-bit across all lanes/warps!
        assert m_out[0, 0].item() == 1.0, (fixture_name, cname)
        assert torch.equal(y_out[0], b), (fixture_name, cname)
        # Row 1: verify bit-exact broadcast across warps on asymmetric large-offset data
        # for BOTH float32 and bfloat16 (using w=1, b=0 so identical inputs at 0::32 must
        # produce bit-identical normalized outputs across all warps).
        b_zero = torch.zeros_like(b)
        wm_z, m_z = _guarded_output((rows, 1), torch.float32)
        wr_z, r_z = _guarded_output((rows, 1), torch.float32)
        wy_z, y_z = _guarded_output((rows, cols), dtype)
        bridge.composed_reduce_launch(
            desc, layout, (x, w, b_zero, m_z, r_z, y_z), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        _check_guard(wm_z)
        _check_guard(wr_z)
        _check_guard(wy_z)
        strided_z = y_z[1, 0::32]
        assert torch.equal(strided_z, strided_z[:1].expand_as(strided_z)), (
            fixture_name,
            cname,
        )
        expected_125 = ((1.25 - m_z[1, 0]) * r_z[1, 0]).to(dtype)
        assert torch.allclose(
            strided_z,
            expected_125.expand_as(strided_z),
            atol=1e-2 if dtype == torch.bfloat16 else 1e-6,
            rtol=1e-2 if dtype == torch.bfloat16 else 1e-6,
        ), (fixture_name, cname)
        if dtype == torch.float32:
            want_r1 = (x[1] - m_out[1, 0]) * r_out[1, 0] * w + b
            assert torch.allclose(y_out[1], want_r1, atol=1e-5, rtol=1e-5), cname
        # General rows match fp64 reference.
        xd = x[2:].double()
        rm = xd.mean(dim=-1, keepdim=True)
        rv = ((xd - rm) ** 2).mean(dim=-1, keepdim=True)
        rr = torch.rsqrt(rv + 1e-5)
        ry = (xd - rm) * rr * w.double() + b.double()
        tol = 3e-2 if dtype == torch.bfloat16 else 1e-4
        assert (m_out[2:, 0].double() - rm.squeeze(-1)).abs().max().item() < 1e-3
        assert (r_out[2:, 0].double() - rr.squeeze(-1)).abs().max().item() < 1e-3
        assert (y_out[2:].double() - ry).abs().max().item() < tol


def test_mixed_welford_plus_sum_and_unmasked_split_group_norm():
    fixtures = _load_fixtures()

    # A. Mixed [sum, welford_reduce] in a single barrier (300x4096)
    fx_mix = fixtures["welford_plus_sum"]
    desc_mix = fx_mix["descriptor"]
    lay_mix = _first_layout(fx_mix)
    info_mix, cands_mix = _pick_modes(desc_mix, lay_mix)
    assert info_mix["barrier_count"] == 1
    assert info_mix["max_items_per_barrier"] == 2

    rows, cols = 300, 4096
    torch.manual_seed(7)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32) + 5.0
    xd = x.double()
    ref_s = xd.sum(dim=-1)
    ref_m = ref_s / cols
    ref_v = ((xd - ref_m.unsqueeze(-1)) ** 2).mean(dim=-1)
    ref_y = (xd - ref_m.unsqueeze(-1)) / (ref_v.sqrt().unsqueeze(-1) + 1e-5)
    for cname in cands_mix:
        ws, s_out = _guarded_output((rows,), torch.float32)
        wy, y_out = _guarded_output((rows, cols), torch.float32)
        bridge.composed_reduce_launch(
            desc_mix, lay_mix, (x, s_out, y_out), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        _check_guard(ws)
        _check_guard(wy)
        assert (
            s_out.double() - ref_s
        ).abs().max().item() / ref_s.abs().max().item() < 1e-5
        assert (y_out.double() - ref_y).abs().max().item() < 1e-4

    # B. Unmasked 2-stage GroupNorm (1x320x64x64 -> stage0 160x8192 -> stage1 32x5):
    #    verify stage 0 independently, stage 1 independently, AND end-to-end!
    fx0 = fixtures["group_norm_stage0"]
    fx1 = fixtures["group_norm_stage1"]
    desc0, lay0 = fx0["descriptor"], _first_layout(fx0)
    desc1, lay1 = fx1["descriptor"], _first_layout(fx1)
    _, cands0 = _pick_modes(desc0, lay0)
    _, cands1 = _pick_modes(desc1, lay1)

    torch.manual_seed(13)
    xg = torch.randn(1, 320, 64, 64, device="cuda", dtype=torch.float32) * 2.0 - 3.0
    xg_d = xg.view(160, 8192).double()
    ref_pm = xg_d.mean(dim=-1)
    ref_pq = ((xg_d - ref_pm.unsqueeze(-1)) ** 2).sum(dim=-1)
    s0_shape, s0_stride = _buf_shape_stride(desc0["buffers"][1])
    s1_shape, s1_stride = _buf_shape_stride(desc1["buffers"][3])

    # Independent stage 0 verification across Held/Streaming/CUBEK_RULE
    pm_final = pq_final = pw_final = None
    for cname in cands0:
        w0, pm = _guarded_output(s0_shape, torch.float32, stride=s0_stride)
        w1, pq = _guarded_output(s0_shape, torch.float32, stride=s0_stride)
        w2, pw = _guarded_output(s0_shape, torch.float32, stride=s0_stride)
        bridge.composed_reduce_launch(
            desc0, lay0, (xg, pm, pq, pw), cname, static_sizes=True
        )
        torch.cuda.synchronize()
        _check_guard(w0)
        _check_guard(w1)
        _check_guard(w2)
        assert torch.equal(pw.reshape(-1), torch.full((160,), 8192.0, device="cuda")), (
            cname
        )
        assert (pm.reshape(-1).double() - ref_pm).abs().max().item() < 1e-4, cname
        assert (
            pq.reshape(-1).double() - ref_pq
        ).abs().max().item() / ref_pq.abs().max().item() < 1e-4
        pm_final, pq_final, pw_final = pm, pq, pw

    # Independent stage 1 verification on synthetic partials (including dirty zero-weight split!)
    syn_pm_2d = torch.zeros((32, 5), device="cuda", dtype=torch.float32)
    syn_pq_2d = torch.zeros((32, 5), device="cuda", dtype=torch.float32)
    syn_pw_2d = torch.zeros((32, 5), device="cuda", dtype=torch.float32)
    for g in range(32):
        for s in range(5):
            syn_pm_2d[g, s] = (g - 15) * 0.5 + s * 0.25
            syn_pq_2d[g, s] = (g + s + 1) * 10.0
            syn_pw_2d[g, s] = 0.0 if (g == 0 and s == 4) else 8192.0
    syn_pm_2d[0, 4] = float("nan")
    syn_pq_2d[0, 4] = float("inf")
    syn_pm = torch.as_strided(syn_pm_2d, s0_shape, s0_stride)
    syn_pq = torch.as_strided(syn_pq_2d, s0_shape, s0_stride)
    syn_pw = torch.as_strided(syn_pw_2d, s0_shape, s0_stride)
    syn_pm_d = syn_pm_2d.double()
    syn_pq_d = syn_pq_2d.double()
    syn_pw_d = syn_pw_2d.double()
    syn_pm_clean = torch.where(syn_pw_d == 0.0, 0.0, syn_pm_d)
    syn_pq_clean = torch.where(syn_pw_d == 0.0, 0.0, syn_pq_d)
    syn_ref_m = (syn_pm_clean * syn_pw_d).sum(-1) / syn_pw_d.sum(-1)
    syn_ref_q = syn_pq_clean.sum(-1) + (
        syn_pw_d * (syn_pm_clean - syn_ref_m.unsqueeze(-1)) ** 2
    ).sum(-1)
    for cname in cands1:
        wm, gm = _guarded_output(s1_shape, torch.float32, stride=s1_stride)
        wq, gq = _guarded_output(s1_shape, torch.float32, stride=s1_stride)
        bridge.composed_reduce_launch(
            desc1,
            lay1,
            (syn_pm, syn_pq, syn_pw, gm, gq),
            cname,
            static_sizes=True,
        )
        torch.cuda.synchronize()
        _check_guard(wm)
        _check_guard(wq)
        assert (gm.reshape(-1).double() - syn_ref_m).abs().max().item() < 1e-4, cname
        assert (
            gq.reshape(-1).double() - syn_ref_q
        ).abs().max().item() / syn_ref_q.abs().max().item() < 1e-4

    # End-to-end stage 0 -> stage 1 verification across all stage 1 modes
    xg_groups = xg.view(32, 5 * 8192).double()
    ref_gm = xg_groups.mean(dim=-1)
    ref_gq = ((xg_groups - ref_gm.unsqueeze(-1)) ** 2).sum(dim=-1)
    for cname in cands1:
        wm, gm = _guarded_output(s1_shape, torch.float32, stride=s1_stride)
        wq, gq = _guarded_output(s1_shape, torch.float32, stride=s1_stride)
        bridge.composed_reduce_launch(
            desc1,
            lay1,
            (pm_final, pq_final, pw_final, gm, gq),
            cname,
            static_sizes=True,
        )
        torch.cuda.synchronize()
        _check_guard(wm)
        _check_guard(wq)
        assert (gm.reshape(-1).double() - ref_gm).abs().max().item() < 1e-4, cname
        assert (
            gq.reshape(-1).double() - ref_gq
        ).abs().max().item() / ref_gq.abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# 3. Live torch.compile Inductor tests (all exercising default M2B admission):
#    - Default-admitted native_layer_norm (training mode, D=1280)
#    - Mixed native masked-producer + ecosystem welford_combine end-to-end
#      (GroupNorm 1x640x32x32 & var_mean 8x300000)
#    - Dynamic AutotunedKernel HeldRow <-> Streaming & contiguous <-> strided
# ---------------------------------------------------------------------------

INDUCTOR_M2B_SCRIPT = r"""
import json, sys
import cubecl_torch.inductor as ci
ci.install()
import torch
import torch.nn.functional as F
from cubecl_torch.compiler.plan import COMPOSED_REDUCE, CUBEK_RULE, PhysicalCandidate
from cubecl_torch.inductor import legality, tuning
from cubecl_torch.runtime import bridge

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


if case == "mixed_masked_producer_and_ecosystem_combine":
    # Mixed split execution under default Milestone 2B admission:
    # - GroupNorm 1x640x37x59 (groups=32 -> 32x43660 > 32768, split_factor=6 with
    #   remainder 4 across SM8x/SM9x/SM100/SM120): Stage 0 is MASKED welford_combine
    #   (must be refused by composed_operand with 'masked' and execute on native path),
    #   while Stage 1 is UNMASKED contiguous welford_combine (executes on COMPOSED_REDUCE)!
    # - var_mean 8x300000: Stage 0 is MASKED welford_combine (native path),
    #   while Stage 1 is UNMASKED contiguous welford_combine (COMPOSED_REDUCE)!
    # Part 1: GroupNorm 1x640x37x59 (32 groups x 43660 elements per group)
    torch.manual_seed(101)
    x_gn = torch.randn(1, 640, 37, 59, device="cuda", dtype=torch.float32)
    w_gn = torch.randn(640, device="cuda", dtype=torch.float32)
    b_gn = torch.randn(640, device="cuda", dtype=torch.float32)
    def gn_fn(x, w, b):
        return F.group_norm(x, 32, w, b, 1e-5)
    ref_gn = gn_fn(x_gn.double(), w_gn.double(), b_gn.double()).float()
    c_gn = compiled_static(gn_fn)
    got_gn = c_gn(x_gn, w_gn, b_gn)
    torch.cuda.synchronize()
    assert torch.allclose(got_gn, ref_gn, atol=1e-4, rtol=1e-4)

    gn_masked = []
    gn_comb = []
    for ak, sem, lay in captured:
        agreed, why = legality.composed_operand(sem, lay)
        if why is not None and "masked" in why:
            gn_masked.append((ak, why))
        elif why is None and any(
            op.get("op") == "reduction" and op.get("reduction_type") == "welford_combine"
            for op in sem["ops"]
        ):
            gn_comb.append((ak, sem, lay))
    assert gn_masked, "expected masked Stage 0 refused with 'masked'"
    assert gn_comb, "expected unmasked Stage 1 welford_combine admitted to COMPOSED_REDUCE"
    for ak, _ in gn_masked:
        assert ak.last.plan.strategy != COMPOSED_REDUCE, ak.last.plan
    for ak, _, _ in gn_comb:
        assert ak.last.plan.strategy == COMPOSED_REDUCE, ak.last.plan

    # Part 2: var_mean 8x300000 (masked Stage 0 on native + unmasked Stage 1 on COMPOSED_REDUCE)
    captured.clear()
    torch.manual_seed(202)
    x_vm = torch.randn(8, 300000, device="cuda", dtype=torch.float32) + 3.0
    def vm_fn(x):
        return torch.var_mean(x, dim=-1, correction=0)
    ref_v, ref_m = torch.var_mean(x_vm.double(), dim=-1, correction=0)
    c_vm = compiled_static(vm_fn)
    got_v, got_m = c_vm(x_vm)
    torch.cuda.synchronize()
    assert (got_m.double() - ref_m).abs().max().item() < 1e-4
    assert (got_v.double() - ref_v).abs().max().item() < 1e-3

    vm_masked = []
    vm_comb = []
    for ak, sem, lay in captured:
        agreed, why = legality.composed_operand(sem, lay)
        if why is not None and "masked" in why:
            vm_masked.append((ak, why))
        elif why is None and any(
            op.get("op") == "reduction" and op.get("reduction_type") == "welford_combine"
            for op in sem["ops"]
        ):
            vm_comb.append((ak, sem, lay))
    assert vm_masked, "expected masked var_mean Stage 0 refused with 'masked'"
    assert vm_comb, "expected unmasked var_mean Stage 1 welford_combine on COMPOSED_REDUCE"
    for ak, _ in vm_masked:
        assert ak.last.plan.strategy != COMPOSED_REDUCE, ak.last.plan
    for ak, _, _ in vm_comb:
        assert ak.last.plan.strategy == COMPOSED_REDUCE, ak.last.plan

    print(json.dumps({
        "ok": True,
        "gn_stage0_plan": gn_masked[-1][0].last.plan.strategy,
        "gn_stage1_plan": gn_comb[-1][0].last.plan.candidate,
        "vm_stage0_plan": vm_masked[-1][0].last.plan.strategy,
        "vm_stage1_plan": vm_comb[-1][0].last.plan.candidate,
    }))
    sys.exit(0)


if case == "dynamic_welford_transitions":
    # Runs directly under default Milestone 2B admission (no qualification override).
    if True:
        # Part A: Dynamic torch.compile LayerNorm (training mode -> welford_reduce!)
        # crossing HeldRow (D=64) -> Streaming (D=32768) -> HeldRow (D=128) on ONE AutotunedKernel.
        def ln_fn(x):
            return torch.ops.aten.native_layer_norm.default(x, [x.shape[-1]], None, None, 1e-5)

        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        base_outer = max(128, 2 * sm_count)
        c_ln = compiled_dynamic(ln_fn)

        x_short = torch.randn(base_outer, 64, device="cuda", dtype=torch.float32)
        y_s, m_s, r_s = c_ln(x_short)
        torch.cuda.synchronize()
        ry_s, rm_s, rr_s = ln_fn(x_short)
        assert torch.allclose(y_s, ry_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(m_s, rm_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(r_s, rr_s, atol=1e-4, rtol=1e-4)

        welford_dyn = [
            (ak, sem, lay)
            for ak, sem, lay in captured
            if sem.get("scalars")
            and any(
                op.get("op") == "reduction" and op.get("reduction_type") == "welford_reduce"
                for op in sem["ops"]
            )
        ]
        assert welford_dyn, f"expected dynamic welford_reduce kernel, got {len(captured)}"
        ak, sem, lay = welford_dyn[-1]
        n_after_compile = len(captured)
        assert ak.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE), ak.last.plan
        ck = ak.last.kernel
        assert ck.launch_count == 1, ck.launch_count

        # Long row forces HeldRow -> Streaming on the SAME AutotunedKernel!
        x_long = torch.randn(base_outer + 2, 32768, device="cuda", dtype=torch.float32)
        y_l, m_l, r_l = c_ln(x_long)
        torch.cuda.synchronize()
        assert len(captured) == n_after_compile, "unexpected recompile on x_long"
        assert ak.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE)
        assert ck.launch_count == 2, ck.launch_count
        ry_l, rm_l, rr_l = ln_fn(x_long)
        assert torch.allclose(y_l, ry_l, atol=1e-4, rtol=1e-4)
        assert torch.allclose(m_l, rm_l, atol=1e-4, rtol=1e-4)
        assert torch.allclose(r_l, rr_l, atol=1e-4, rtol=1e-4)

        # Back to HeldRow on the SAME AutotunedKernel!
        x_short2 = torch.randn(base_outer + 4, 128, device="cuda", dtype=torch.float32)
        y_s2, m_s2, r_s2 = c_ln(x_short2)
        torch.cuda.synchronize()
        assert len(captured) == n_after_compile, "unexpected recompile on x_short2"
        assert ak.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE)
        assert ck.launch_count == 3, ck.launch_count
        ry_s2, rm_s2, rr_s2 = ln_fn(x_short2)
        assert torch.allclose(y_s2, ry_s2, atol=1e-4, rtol=1e-4)
        assert torch.allclose(m_s2, rm_s2, atol=1e-4, rtol=1e-4)
        assert torch.allclose(r_s2, rr_s2, atol=1e-4, rtol=1e-4)

        resolved_names = [v[0] for v in ck._resolved.values()]
        assert len(resolved_names) == 3, resolved_names
        assert "-held" in resolved_names[0], resolved_names
        assert "-streaming" in resolved_names[1], resolved_names
        assert "-held" in resolved_names[2], resolved_names

        # Part B: Single symbolic-stride Welford AutotunedKernel transitioning
        #   contiguous (COMPOSED_REDUCE) -> strided (native fallback) -> contiguous (COMPOSED_REDUCE)
        c = lambda v: {"op": "constant", "value": v}
        dyn_welford = {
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
                    "id": "w",
                    "op": "reduction",
                    "reduction_type": "welford_reduce",
                    "args": ["x"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "source_dtype": "float32",
                    "accumulator_dtype": "float32",
                },
                {
                    "id": "m",
                    "op": "reduction_component",
                    "args": ["w"],
                    "index": 0,
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                },
                {
                    "id": "q",
                    "op": "reduction_component",
                    "args": ["w"],
                    "index": 1,
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                },
                {
                    "op": "store",
                    "buffer": 1,
                    "args": ["m"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "index": {"op": "linear"},
                    "iteration_scope": "outer",
                },
                {
                    "op": "store",
                    "buffer": 2,
                    "args": ["q"],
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
            dyn_welford, torch.device(f"cuda:{device}"), "default", layouts=dyn_layouts
        )
        # B1: contiguous (8, 64), stride (64, 1) -> COMPOSED_REDUCE CUBEK_RULE
        xb1 = torch.randn(8, 64, device="cuda", dtype=torch.float32)
        mb1 = torch.empty((8,), device="cuda", dtype=torch.float32)
        qb1 = torch.empty((8,), device="cuda", dtype=torch.float32)
        ak_fb((8, 64, 64, 1), xb1, mb1, qb1)
        torch.cuda.synchronize()
        assert ak_fb.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE)
        fb_ck = ak_fb.last.kernel
        assert fb_ck.launch_count == 1
        assert torch.allclose(mb1, xb1.mean(-1), atol=1e-4, rtol=1e-4)
        ref_qb1 = ((xb1.double() - xb1.double().mean(-1, keepdim=True)) ** 2).sum(-1)
        assert (qb1.double() - ref_qb1).abs().max().item() < 1e-2

        # B2: strided transpose (8, 64), stride (1, 8) -> native fallback!
        xb2 = torch.randn(64, 8, device="cuda", dtype=torch.float32).t()
        mb2 = torch.empty((8,), device="cuda", dtype=torch.float32)
        qb2 = torch.empty((8,), device="cuda", dtype=torch.float32)
        ak_fb((8, 64, 1, 8), xb2, mb2, qb2)
        torch.cuda.synchronize()
        assert ak_fb.last.plan.strategy != COMPOSED_REDUCE, ak_fb.last.plan
        assert fb_ck.launch_count == 1
        assert torch.allclose(mb2, xb2.mean(-1), atol=1e-4, rtol=1e-4)
        ref_qb2 = ((xb2.double() - xb2.double().mean(-1, keepdim=True)) ** 2).sum(-1)
        assert (qb2.double() - ref_qb2).abs().max().item() < 1e-2

        # B3: back to contiguous -> COMPOSED_REDUCE CUBEK_RULE!
        xb3 = torch.randn(8, 64, device="cuda", dtype=torch.float32)
        mb3 = torch.empty((8,), device="cuda", dtype=torch.float32)
        qb3 = torch.empty((8,), device="cuda", dtype=torch.float32)
        ak_fb((8, 64, 64, 1), xb3, mb3, qb3)
        torch.cuda.synchronize()
        assert ak_fb.last.plan == PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE)
        assert fb_ck.launch_count == 2
        assert torch.allclose(mb3, xb3.mean(-1), atol=1e-4, rtol=1e-4)
        ref_qb3 = ((xb3.double() - xb3.double().mean(-1, keepdim=True)) ** 2).sum(-1)
        assert (qb3.double() - ref_qb3).abs().max().item() < 1e-2

    print(json.dumps({"ok": True, "resolved": resolved_names}))
    sys.exit(0)


if case == "default_admitted_layernorm_welford":
    # Verify default admission routes native_layer_norm (training mode, D=1280)
    # directly through COMPOSED_REDUCE without any experimental qualification override,
    # and matches eager PyTorch output.
    w = torch.randn(1280, device="cuda", dtype=torch.float32)
    b = torch.randn(1280, device="cuda", dtype=torch.float32)
    x = torch.randn(64, 1280, device="cuda", dtype=torch.float32)
    def ln_fn(x, w, b):
        return torch.ops.aten.native_layer_norm.default(x, [1280], w, b, 1e-5)

    y_ref, m_ref, r_ref = ln_fn(x, w, b)
    c_ln = compiled_static(ln_fn)
    y_def, m_def, r_def = c_ln(x, w, b)
    torch.cuda.synchronize()
    welf_ks = [
        (ak, sem, lay)
        for ak, sem, lay in captured
        if legality.composed_operand(sem, lay)[1] is None
        and any(op.get("op") == "reduction" and op.get("reduction_type") == "welford_reduce" for op in sem["ops"])
    ]
    assert welf_ks, "expected welford_reduce kernel"
    ak, sem, lay = welf_ks[-1]
    default_plan = ak.last.plan.strategy
    assert default_plan == COMPOSED_REDUCE, (
        f"Welford must be admitted by default after Section 4, got {default_plan}"
    )
    assert torch.allclose(y_def, y_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(m_def, m_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(r_def, r_ref, atol=1e-4, rtol=1e-4)
    print(json.dumps({"ok": True, "default_plan": default_plan, "candidate": ak.last.plan.candidate}))
    sys.exit(0)

raise ValueError(f"unknown case {case}")
"""


def _run_m2b_capture(case, tmp_path):
    import contextlib
    import signal
    import tempfile

    raw_t = os.environ.get("CUBECL_TORCH_SUBPROCESS_TIMEOUT", "120")
    eff_timeout = float(raw_t) if raw_t and float(raw_t) > 0 else None
    with (
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as out_f,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as err_f,
    ):
        proc = subprocess.Popen(
            [sys.executable, "-c", INDUCTOR_M2B_SCRIPT, case],
            cwd=REPO,
            env={
                **os.environ,
                "PYTHONPATH": str(REPO),
                "CUBECL_TORCH_CACHE_DIR": str(tmp_path / "cache"),
            },
            stdout=out_f,
            stderr=err_f,
            start_new_session=True,
        )
        timed_out = False
        try:
            proc.wait(timeout=eff_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5.0)
        out_f.flush()
        err_f.flush()
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read()
        stderr = err_f.read()

    if timed_out:
        raise AssertionError(
            f"case {case} subprocess timed out after {eff_timeout:.1f}s:\n"
            f"STDOUT:\n{stdout[-4000:]}\nSTDERR:\n{stderr[-4000:]}"
        )
    if proc.returncode != 0:
        raise AssertionError(
            f"case {case} subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )
    return json.loads(stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "case",
    [
        "default_admitted_layernorm_welford",
        "mixed_masked_producer_and_ecosystem_combine",
        "dynamic_welford_transitions",
    ],
)
def test_inductor_m2b_split_mixed_and_dynamic_transitions(tmp_path, case):
    res = _run_m2b_capture(case, tmp_path)
    assert res["ok"], res


# ---------------------------------------------------------------------------
# 4. CUDA graph capture/replay & free-threaded multi-stream concurrency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name", ["layernorm_fwd_welford_train_f32", "var_mean_stage1"]
)
def test_m2b_cuda_graph_capture_and_replay(fixture_name):
    fx = _load_fixtures()[fixture_name]
    desc = fx["descriptor"]
    layout = _first_layout(fx)

    if fixture_name == "layernorm_fwd_welford_train_f32":
        rows, cols = 64, 1280
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        w = torch.randn(cols, device="cuda", dtype=torch.float32)
        b = torch.randn(cols, device="cuda", dtype=torch.float32)
        m_out = torch.empty((rows, 1), device="cuda", dtype=torch.float32)
        r_out = torch.empty((rows, 1), device="cuda", dtype=torch.float32)
        y_out = torch.empty((rows, cols), device="cuda", dtype=torch.float32)
        tensors = (x, w, b, m_out, r_out, y_out)
    else:
        rows, splits = 8, 37
        pm = torch.randn(rows, splits, device="cuda", dtype=torch.float32)
        pq = torch.rand(rows, splits, device="cuda", dtype=torch.float32) * 50.0
        pw = torch.full((rows, splits), 8108.0, device="cuda", dtype=torch.float32)
        pw[:, -1] = 300000.0 - 36 * 8108.0
        m_out = torch.empty((rows,), device="cuda", dtype=torch.float32)
        v_out = torch.empty((rows,), device="cuda", dtype=torch.float32)
        tensors = (pm, pq, pw, m_out, v_out)

    # Warm-up on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        bridge.composed_reduce_launch(
            desc, layout, tensors, CUBEK_RULE, static_sizes=True
        )
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        bridge.composed_reduce_launch(
            desc, layout, tensors, CUBEK_RULE, static_sizes=True
        )

    for seed in (11, 22, 33):
        torch.manual_seed(seed)
        if fixture_name == "layernorm_fwd_welford_train_f32":
            x.copy_(torch.randn(rows, cols, device="cuda", dtype=torch.float32))
            m_out.zero_()
            r_out.zero_()
            y_out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            xd = x.double()
            rm = xd.mean(-1, keepdim=True)
            rr = torch.rsqrt(((xd - rm) ** 2).mean(-1, keepdim=True) + 1e-5)
            ry = (xd - rm) * rr * w.double() + b.double()
            assert (m_out.double() - rm).abs().max().item() < 1e-4
            assert (r_out.double() - rr).abs().max().item() < 1e-4
            assert (y_out.double() - ry).abs().max().item() < 1e-4
        else:
            pm.copy_(torch.randn(rows, splits, device="cuda", dtype=torch.float32))
            pq.copy_(
                torch.rand(rows, splits, device="cuda", dtype=torch.float32) * 50.0
            )
            m_out.zero_()
            v_out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            pmd, pqd, pwd = pm.double(), pq.double(), pw.double()
            rm = (pmd * pwd).sum(-1) / pwd.sum(-1)
            rv = (
                pqd.sum(-1) + (pwd * (pmd - rm.unsqueeze(-1)) ** 2).sum(-1)
            ) / 300000.0
            assert (m_out.double() - rm).abs().max().item() < 1e-4
            assert (v_out.double() - rv).abs().max().item() < 1e-3


def test_m2b_free_threaded_concurrent_multi_stream_launches():
    fixtures = _load_fixtures()
    workloads = [
        "layernorm_fwd_welford_train_f32",
        "var_mean_welford",
        "welford_plus_sum",
        "var_mean_stage1",
    ]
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
                for step in range(5):
                    cname = cands[step % len(cands)]
                    if name == "layernorm_fwd_welford_train_f32":
                        x = torch.randn(64, 1280, device="cuda", dtype=torch.float32)
                        w = torch.randn(1280, device="cuda", dtype=torch.float32)
                        b = torch.randn(1280, device="cuda", dtype=torch.float32)
                        m = torch.empty((64, 1), device="cuda", dtype=torch.float32)
                        r = torch.empty((64, 1), device="cuda", dtype=torch.float32)
                        y = torch.empty_like(x)
                        bridge.composed_reduce_launch(
                            desc, layout, (x, w, b, m, r, y), cname, static_sizes=True
                        )
                        stream.synchronize()
                        xd = x.double()
                        rm = xd.mean(-1, keepdim=True)
                        rr = torch.rsqrt(((xd - rm) ** 2).mean(-1, keepdim=True) + 1e-5)
                        assert (m.double() - rm).abs().max().item() < 1e-4
                        assert (r.double() - rr).abs().max().item() < 1e-4
                        assert (
                            y.double() - ((xd - rm) * rr * w.double() + b.double())
                        ).abs().max().item() < 1e-4
                    elif name == "var_mean_welford":
                        x = torch.randn(300, 4096, device="cuda", dtype=torch.float32)
                        m = torch.empty((300,), device="cuda", dtype=torch.float32)
                        v = torch.empty((300,), device="cuda", dtype=torch.float32)
                        bridge.composed_reduce_launch(
                            desc, layout, (x, m, v), cname, static_sizes=True
                        )
                        stream.synchronize()
                        xd = x.double()
                        rm = xd.mean(-1)
                        rv = ((xd - rm.unsqueeze(-1)) ** 2).mean(-1)
                        assert (m.double() - rm).abs().max().item() < 1e-4
                        assert (v.double() - rv).abs().max().item() < 1e-3
                    elif name == "welford_plus_sum":
                        x = torch.randn(300, 4096, device="cuda", dtype=torch.float32)
                        s = torch.empty((300,), device="cuda", dtype=torch.float32)
                        y = torch.empty_like(x)
                        bridge.composed_reduce_launch(
                            desc, layout, (x, s, y), cname, static_sizes=True
                        )
                        stream.synchronize()
                        xd = x.double()
                        rs = xd.sum(-1)
                        rm = rs / 4096.0
                        rv = ((xd - rm.unsqueeze(-1)) ** 2).mean(-1)
                        ry = (xd - rm.unsqueeze(-1)) / (rv.sqrt().unsqueeze(-1) + 1e-5)
                        assert torch.allclose(s, rs.float(), atol=1e-2, rtol=1e-4)
                        assert (y.double() - ry).abs().max().item() < 1e-4
                    else:  # var_mean_stage1
                        pm = torch.randn(8, 37, device="cuda", dtype=torch.float32)
                        pq = (
                            torch.rand(8, 37, device="cuda", dtype=torch.float32) * 50.0
                        )
                        pw = torch.full(
                            (8, 37), 8108.0, device="cuda", dtype=torch.float32
                        )
                        pw[:, -1] = 300000.0 - 36 * 8108.0
                        m = torch.empty((8,), device="cuda", dtype=torch.float32)
                        v = torch.empty((8,), device="cuda", dtype=torch.float32)
                        bridge.composed_reduce_launch(
                            desc, layout, (pm, pq, pw, m, v), cname, static_sizes=True
                        )
                        stream.synchronize()
                        pmd, pqd, pwd = pm.double(), pq.double(), pw.double()
                        rm = (pmd * pwd).sum(-1) / pwd.sum(-1)
                        rv = (
                            pqd.sum(-1) + (pwd * (pmd - rm.unsqueeze(-1)) ** 2).sum(-1)
                        ) / 300000.0
                        assert (m.double() - rm).abs().max().item() < 1e-4
                        assert (v.double() - rv).abs().max().item() < 1e-3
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
