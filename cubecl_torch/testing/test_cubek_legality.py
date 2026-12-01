"""Semantic admission and generic CubeK candidate policy for bridged reductions.

Runs without a GPU: CubeK's dynamic candidate query is exercised with synthetic
candidate lists (including unknown future routine names) to verify that Python
never hardcodes a CubeK routine-family catalog.
"""

import copy

import pytest
import torch

from cubecl_torch.compiler.plan import (
    CUBEK_REDUCE,
    FUSED_REDUCE,
    PhysicalCandidate,
)
from cubecl_torch.inductor import legality

TARGET = {"device_max_threads": 1024, "plane_width": 32}
ROWS, EXTENT = 64, 1024
SAMPLE_PLAN = PhysicalCandidate(CUBEK_REDUCE, candidate="unit-direct-reduce unit=1")


def row_sum(dtype="float32", out=None, *, kind="sum", reductions=1):
    """``x.sum(-1)`` over ``[outer, extent]`` as Inductor describes it: scalar 0
    is outer, 1 the extent."""
    out = out or dtype
    index = {
        "op": "add",
        "args": [
            {"op": "reduction"},
            {"op": "mul", "args": [{"op": "scalar", "slot": 1}, {"op": "linear"}]},
        ],
    }
    ops = [{"id": "x", "op": "load", "args": [], "dtype": dtype, "index": index}]
    value = "x"
    if dtype != "float32":
        ops.append({"id": "f", "op": "cast", "args": ["x"], "dtype": "float32"})
        value = "f"
    for i in range(reductions):
        ops.append(
            {
                "id": f"s{i}",
                "op": "reduction",
                "args": [value],
                "dtype": "float32",
                "reduction_type": kind,
                "accumulator_dtype": "float32",
            }
        )
    result = "s0"
    if out != "float32":
        ops.append({"id": "o", "op": "cast", "args": ["s0"], "dtype": out})
        result = "o"
    ops.append(
        {
            "op": "store",
            "args": [result],
            "dtype": out,
            "index": {"op": "linear"},
            "iteration_scope": "outer",
        }
    )
    for i, op in enumerate(o for o in ops if o["op"] in ("load", "store")):
        op["buffer"] = i
    return {
        "schema": 3,
        "ops": ops,
        "outer": {"op": "scalar", "slot": 0},
        "reduction_extent": {"op": "scalar", "slot": 1},
        "scalars": [
            {"dtype": "int64", "id": 0, "positive": True},
            {"dtype": "int64", "id": 1, "positive": True},
        ],
        "buffers": [],
    }


def tensors(semantic, rows=ROWS, extent=EXTENT, *, misaligned=False):
    load = next(legality.memory_ops(semantic["ops"], "load"))["dtype"]
    store = next(legality.memory_ops(semantic["ops"], "store"))["dtype"]
    x = torch.empty(rows * extent + 1, dtype=getattr(torch, load))
    x = x[1:] if misaligned else x[: rows * extent]
    return [x.view(rows, extent), torch.empty(rows, dtype=getattr(torch, store))]


def structural(semantic, **options):
    args = tensors(semantic, **options)
    if any(op.get("buffer") == 2 for op in semantic["ops"]):
        args.append(torch.empty(ROWS))
    return legality.structural_reason(
        SAMPLE_PLAN, semantic, (ROWS, EXTENT), args, TARGET
    )


def test_opaque_bridged_plan_round_trips_without_hardcoded_catalog():
    """Any opaque CubeK candidate name round-trips through ``PhysicalCandidate``
    without needing Python-side registration; empty names or modified native
    fields are rejected."""
    for strategy in (CUBEK_REDUCE, FUSED_REDUCE):
        plan = PhysicalCandidate(strategy, candidate="future-upstream-reduce width=16")
        assert PhysicalCandidate.from_dict(plan.to_dict()) == plan
        with pytest.raises(ValueError, match="unsupported physical plan"):
            PhysicalCandidate.from_dict(PhysicalCandidate(strategy).to_dict())
        bad = plan.to_dict() | {"workgroup": [512, 1, 1]}
        with pytest.raises(ValueError, match="unsupported physical plan"):
            PhysicalCandidate.from_dict(bad)


def test_native_plan_identities_are_unchanged():
    """The bridged candidate field is left out of native plans' dictionaries."""
    for plan in legality.catalog():
        assert "candidate" not in plan.to_dict()


@pytest.mark.parametrize(
    ("dtype", "out"),
    [
        ("float32", None),
        ("float16", None),
        ("bfloat16", None),
        ("bfloat16", "float32"),
        ("float32", "bfloat16"),
    ],
)
def test_plain_row_sums_are_structurally_legal(dtype, out):
    assert structural(row_sum(dtype, out)) is None


def test_load_without_cast_is_legal():
    """A 16-bit load summed directly (the load widens it) is the same kernel."""
    semantic = row_sum("bfloat16")
    semantic["ops"] = [op for op in semantic["ops"] if op.get("id") != "f"]
    semantic["ops"][1]["args"] = ["x"]
    assert structural(semantic) is None


def fused_body():
    semantic = row_sum()
    semantic["ops"].insert(
        1, {"id": "q", "op": "mul", "args": ["x", "x"], "dtype": "float32"}
    )
    semantic["ops"][2]["args"] = ["q"]
    return semantic


def narrowed_before_sum():
    semantic = row_sum("float32", "float32")
    semantic["ops"][1:1] = [
        {"id": "b", "op": "cast", "args": ["x"], "dtype": "bfloat16"},
        {"id": "f", "op": "cast", "args": ["b"], "dtype": "float32"},
    ]
    semantic["ops"][3]["args"] = ["f"]
    return semantic


def masked():
    semantic = row_sum()
    load = semantic["ops"][0]
    semantic["ops"][0] = {"op": "masked", "id": "m", "args": [], "body": [load]}
    return semantic


def offset_rows():
    semantic = row_sum()
    semantic["ops"][0]["index"]["args"].append({"op": "constant", "value": 1})
    return semantic


def strided_rows():
    semantic = row_sum()
    semantic["ops"][0]["index"]["args"][1]["args"][0] = {
        "op": "constant",
        "value": 2048,
    }
    return semantic


def two_outputs():
    semantic = row_sum()
    store = copy.deepcopy(semantic["ops"][-1])
    store["buffer"] = 2
    semantic["ops"].append(store)
    return semantic


@pytest.mark.parametrize(
    ("semantic", "reason"),
    [
        (
            fused_body(),
            "cubek_reduce sums a loaded input with nothing else in the body",
        ),
        (
            narrowed_before_sum(),
            "cubek_reduce sums a loaded input with nothing else in the body",
        ),
        (masked(), "cubek_reduce takes no mask region"),
        (row_sum(reductions=2), "cubek_reduce reduces exactly one sum"),
        (offset_rows(), "cubek_reduce requires contiguous non-empty rows"),
        (strided_rows(), "cubek_reduce requires contiguous non-empty rows"),
        (two_outputs(), "cubek_reduce sums one loaded input into one output"),
        (
            row_sum(kind="max"),
            "strategy cubek_reduce does not support reduction type max",
        ),
        (
            row_sum(kind="welford_reduce"),
            "strategy cubek_reduce does not support reduction type welford_reduce",
        ),
    ],
    ids=[
        "fused_body",
        "narrowing_cast",
        "mask_region",
        "several_reductions",
        "row_offset",
        "row_stride",
        "two_outputs",
        "max",
        "welford",
    ],
)
def test_other_kernels_are_refused(semantic, reason):
    assert structural(semantic) == reason


def test_effectful_and_in_place_kernels_are_refused():
    semantic = row_sum()
    semantic["effects"] = {"mutation": True}
    assert structural(semantic) == (
        "effectful/checked-indirect automatic tuning stays frozen"
    )
    semantic = row_sum()
    semantic["ops"][-1]["buffer"] = 0
    assert (
        legality.structural_reason(
            SAMPLE_PLAN, semantic, (ROWS, EXTENT), tensors(semantic)[:1], TARGET
        )
        == "cubek_reduce writes an output apart from its input"
    )


def test_misaligned_rows_are_refused():
    assert (
        structural(row_sum(), misaligned=True)
        == "cubek_reduce requires 16-byte aligned rows and output"
    )


def test_empty_rows_are_refused():
    semantic = row_sum()
    assert (
        legality.structural_reason(
            SAMPLE_PLAN, semantic, (ROWS, 0), tensors(semantic, extent=0), TARGET
        )
        == "cubek_reduce requires contiguous non-empty rows"
    )


def test_generic_candidate_layers_and_stage2_holdout(monkeypatch):
    """CubeK physical applicability, atomic hold-out, prepared-kernel
    deduplication, and Stage 2 qualification hold-out are layered cleanly
    without any hardcoded CubeK routine names."""
    from cubecl_torch.runtime import bridge

    synthetic_entries = [
        {
            "name": "future-routine-a mode=1",
            "applicable": True,
            "decline_reason": None,
            "is_atomic": False,
            "requires_workspace": False,
            "prepared_group": 0,
        },
        {
            "name": "future-routine-a mode=2",
            "applicable": True,
            "decline_reason": None,
            "is_atomic": False,
            "requires_workspace": False,
            "prepared_group": 0,
        },
        {
            "name": "hypercube-last-arrival-reduce unit_lines=8",
            "applicable": True,
            "decline_reason": None,
            "is_atomic": False,
            "requires_workspace": True,
            "prepared_group": 1,
        },
        {
            "name": "hypercube-atomic-reduce unit_lines=8",
            "applicable": True,
            "decline_reason": None,
            "is_atomic": True,
            "requires_workspace": False,
            "prepared_group": 2,
        },
        {
            "name": "declined-routine",
            "applicable": False,
            "decline_reason": "too few elements per part",
            "is_atomic": False,
            "requires_workspace": False,
        },
    ]
    monkeypatch.setattr(
        bridge,
        "reduce_candidates",
        lambda *a, **kw: {
            "workspace_bytes": {},
            "cubek_selected": "future-routine-a mode=1",
            "candidates": synthetic_entries,
        },
    )
    semantic = row_sum()
    target = TARGET | {"device_index": 0}
    accepted, rejected = legality.candidates(
        semantic, (ROWS, EXTENT), tensors(semantic), target
    )
    # Stage 3 default on dynamic-shape row_sum(): admits CUBEK_RULE (superseding
    # legacy native plans for zero-tuning selection) while preserving generic
    # deduplication, atomic hold-out, and decline reasons.
    assert [p.to_dict() for p in accepted] == [
        PhysicalCandidate(CUBEK_REDUCE, candidate="cubek_rule").to_dict()
    ]
    cubek_rej = {
        r["plan"]["candidate"]: r["reason"]
        for r in rejected
        if r["plan"]["strategy"] == CUBEK_REDUCE
    }
    assert (
        cubek_rej["future-routine-a mode=2"]
        == "duplicate prepared kernel of future-routine-a mode=1"
    )
    assert (
        cubek_rej["hypercube-last-arrival-reduce unit_lines=8"]
        == "not selected by cubek-reduce rule (selected future-routine-a mode=1)"
    )
    assert (
        cubek_rej["hypercube-atomic-reduce unit_lines=8"]
        == legality.ATOMIC_HOLD_OUT_REASON
    )
    assert cubek_rej["declined-routine"] == "too few elements per part"

    # On static shapes, the concrete opaque ``cubek_selected`` name is admitted.
    static_sem = row_sum()
    static_sem["outer"] = {"op": "constant", "value": ROWS}
    static_sem["reduction_extent"] = {"op": "constant", "value": EXTENT}
    static_sem["scalars"] = []
    static_sem["ops"][0]["index"] = {
        "op": "add",
        "args": [
            {"op": "reduction"},
            {
                "op": "mul",
                "args": [{"op": "constant", "value": EXTENT}, {"op": "linear"}],
            },
        ],
    }
    accepted_static, _ = legality.candidates(static_sem, (), tensors(semantic), target)
    assert [p.candidate for p in accepted_static] == ["future-routine-a mode=1"]

    # When qualification holds out a candidate, legacy native plans remain legal
    # and no CubeK candidate is admitted.
    monkeypatch.setattr(
        legality, "cubek_qualification_reason", lambda *a: "held out for test"
    )
    accepted2, rejected2 = legality.candidates(
        semantic, (ROWS, EXTENT), tensors(semantic), target
    )
    assert not [p for p in accepted2 if p.strategy == CUBEK_REDUCE]
    atomic_rej = [
        r
        for r in rejected2
        if r["plan"]["strategy"] == CUBEK_REDUCE
        and r["plan"]["candidate"] == "hypercube-atomic-reduce unit_lines=8"
    ]
    assert (
        len(atomic_rej) == 1
        and atomic_rej[0]["reason"] == legality.ATOMIC_HOLD_OUT_REASON
    )


def test_reference512_split_pairs_are_refused():
    semantic = row_sum()
    _, rejected = legality.candidates(
        semantic,
        (ROWS, EXTENT),
        tensors(semantic),
        TARGET,
        reduction_context={"role": "producer"},
    )
    assert {r["reason"] for r in rejected if r["plan"]["strategy"] == CUBEK_REDUCE} == {
        "reference512 split pairs are not bridged kernels"
    }


def test_signature_separates_bridged_rows():
    semantic = row_sum()
    index = semantic["ops"][0]["index"]
    index["args"][1]["args"][0] = {"op": "scalar", "slot": 2}
    semantic["scalars"].append({"dtype": "int64", "id": 2, "positive": True})
    t = tensors(semantic)
    contiguous = legality.signature(semantic, (ROWS, EXTENT, EXTENT), t)
    strided = legality.signature(semantic, (ROWS, EXTENT, 2 * EXTENT), t)
    assert contiguous[-1] is True and strided[-1] is False
