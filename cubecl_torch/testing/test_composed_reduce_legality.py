"""Unit tests for composed-reduction layout agreement, semantic admission,
opaque candidate evaluation, and Section-4 qualification holdout.

Runs without a GPU.
"""

import copy

from cubecl_torch.compiler.plan import (
    COMPOSED_REDUCE,
    CUBEK_RULE,
    PhysicalCandidate,
)
from cubecl_torch.inductor import legality
from cubecl_torch.inductor.legality import (
    COMPOSED_UNQUALIFIED_REASON,
    _evaluate_cubek_entries,
    composed_operand,
    composed_reduce_reason,
    cubek_qualification_reason,
    fused_reduce_reason,
)
from cubecl_torch.inductor.operand_layout import (
    composed_operand_layout,
    resolve_layout,
)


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


def _buf_1d(n, dtype, access):
    return {
        "dtype": dtype,
        "access": access,
        "size": [_c(n)],
        "stride": [_c(1)],
        "offset": _c(0),
    }


def _layout_2d(rows, cols, *, outer_stride=None, red_stride=1, offset=0):
    return {
        "outer": {
            "dims": [rows],
            "strides": [cols if outer_stride is None else outer_stride],
        },
        "reduction": {"dims": [cols], "strides": [red_stride]},
        "offset": offset,
    }


def _rmsnorm_fwd(rows=16, cols=128, dtype="bfloat16"):
    ops = [
        {
            "id": "x_raw",
            "op": "load",
            "args": [],
            "buffer": 0,
            "dtype": dtype,
            "semantic_dtype": dtype,
            "index": _idx_2d(cols),
        },
        {
            "id": "x_f32",
            "op": "cast",
            "args": ["x_raw"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "sq",
            "op": "mul",
            "args": ["x_f32", "x_f32"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "s",
            "op": "reduction",
            "reduction_type": "sum",
            "args": ["sq"],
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
            "id": "msq",
            "op": "mul",
            "args": ["s", "inv_d"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "eps",
            "op": "constant",
            "args": [],
            "dtype": "float32",
            "semantic_dtype": "float32",
            "value": 1e-6,
        },
        {
            "id": "ve",
            "op": "add",
            "args": ["msq", "eps"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "rstd",
            "op": "rsqrt",
            "args": ["ve"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "op": "store",
            "buffer": 2,
            "args": ["rstd"],
            "dtype": "float32",
            "semantic_dtype": "float32",
            "index": {"op": "linear"},
            "iteration_scope": "outer",
        },
        {
            "id": "w_raw",
            "op": "load",
            "args": [],
            "buffer": 1,
            "dtype": dtype,
            "semantic_dtype": dtype,
            "index": {"op": "reduction"},
        },
        {
            "id": "w_f32",
            "op": "cast",
            "args": ["w_raw"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "n",
            "op": "mul",
            "args": ["x_f32", "rstd"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "sc",
            "op": "mul",
            "args": ["n", "w_f32"],
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
        {
            "id": "oc",
            "op": "cast",
            "args": ["sc"],
            "dtype": dtype,
            "semantic_dtype": dtype,
        },
        {
            "op": "store",
            "buffer": 3,
            "args": ["oc"],
            "dtype": dtype,
            "semantic_dtype": dtype,
            "index": _idx_2d(cols),
            "iteration_scope": "reduction",
        },
    ]
    desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": _c(rows),
        "outer": _c(rows),
        "reduction_extent": _c(cols),
        "scalars": [],
        "buffers": [
            _buf_2d(rows, cols, dtype, "read"),
            _buf_1d(cols, dtype, "read"),
            _buf_1d(rows, "float32", "write"),
            _buf_2d(rows, cols, dtype, "write"),
        ],
        "ops": ops,
    }
    layouts = {
        "x_raw": _layout_2d(rows, cols),
        "w_raw": _layout_2d(rows, cols, outer_stride=0, red_stride=1),
        "store:3": _layout_2d(rows, cols),
    }
    return desc, layouts


def _row_center(rows=16, cols=128):
    desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": _c(rows),
        "outer": _c(rows),
        "reduction_extent": _c(cols),
        "scalars": [],
        "buffers": [
            _buf_2d(rows, cols, "float32", "read"),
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
                "index": _idx_2d(cols),
                "iteration_scope": "reduction",
            },
        ],
    }
    layouts = {
        "x": _layout_2d(rows, cols),
        "store:1": _layout_2d(rows, cols),
    }
    return desc, layouts


# ---------------------------------------------------------------------------
# Task 3.1: composed_operand_layout unit tests
# ---------------------------------------------------------------------------


def test_composed_layout_agrees_with_broadcast_loads():
    full = _layout_2d(16, 128)
    outer_bcast = _layout_2d(16, 128, outer_stride=0, red_stride=1)  # w[r]
    red_bcast = _layout_2d(16, 128, outer_stride=1, red_stride=0)  # rstd[x]
    agreed, reason = composed_operand_layout(
        [full, outer_bcast, red_bcast],
        [full],
        expected_outer=16,
        expected_reduction=128,
    )
    assert reason is None
    assert agreed == {
        "outer": {"dims": [16], "strides": [128]},
        "reduction": {"dims": [128], "strides": [1]},
    }


def test_composed_layout_rejects_disagreeing_loads_or_stores():
    full = _layout_2d(16, 128)
    transposed = _layout_2d(16, 128, outer_stride=1, red_stride=16)

    agreed, reason = composed_operand_layout([full, transposed], [full])
    assert agreed is None
    assert "disagree on layout" in reason

    agreed, reason = composed_operand_layout([full], [transposed])
    assert agreed is None
    assert "disagree on layout" in reason


def test_composed_layout_rejects_mismatched_logical_extents():
    full = _layout_2d(16, 128)
    agreed, reason = composed_operand_layout(
        [full], [full], expected_outer=8, expected_reduction=128
    )
    assert agreed is None
    assert "layout outer extent 16 disagrees with descriptor outer 8" in reason

    agreed, reason = composed_operand_layout(
        [full], [full], expected_outer=16, expected_reduction=64
    )
    assert agreed is None
    assert (
        "layout reduction extent 128 disagrees with descriptor reduction_extent 64"
        in reason
    )


def test_composed_layout_handles_extent_one_and_transposed_outer():
    # Extent-1 reduction preserves a single unit reduction axis [1]/[1].
    unit_red = _layout_2d(17, 1, outer_stride=1, red_stride=1)
    agreed, reason = composed_operand_layout(
        [unit_red], [unit_red], expected_outer=17, expected_reduction=1
    )
    assert reason is None
    assert agreed == {
        "outer": {"dims": [17], "strides": [1]},
        "reduction": {"dims": [1], "strides": [1]},
    }

    # Transposed multi-dim outer layout ([5, 3] with strides [64, 320]) is accepted.
    trans_outer = {
        "outer": {"dims": [5, 3], "strides": [64, 320]},
        "reduction": {"dims": [64], "strides": [1]},
        "offset": 0,
    }
    agreed, reason = composed_operand_layout(
        [trans_outer], [trans_outer], expected_outer=15, expected_reduction=64
    )
    assert reason is None
    assert agreed == {
        "outer": {"dims": [5, 3], "strides": [64, 320]},
        "reduction": {"dims": [64], "strides": [1]},
    }


def test_composed_layout_rejects_broadcast_store_overlapping_and_missing():
    bcast_store = _layout_2d(16, 128, outer_stride=0, red_stride=1)
    agreed, reason = composed_operand_layout([_layout_2d(16, 128)], [bcast_store])
    assert agreed is None
    assert "broadcasts over a non-unit axis" in reason

    overlap = {
        "outer": {"dims": [16], "strides": [64]},
        "reduction": {"dims": [128], "strides": [1]},
        "offset": 0,
    }
    agreed, reason = composed_operand_layout([overlap], [overlap])
    assert agreed is None
    assert "overlap" in reason

    agreed, reason = composed_operand_layout([_layout_2d(16, 128)], [None])
    assert agreed is None
    assert "no block layout" in reason


def test_composed_layout_resolves_symbolic_layouts():
    sym = {
        "outer": {
            "dims": [{"op": "scalar", "slot": 0}],
            "strides": [{"op": "scalar", "slot": 1}],
        },
        "reduction": {
            "dims": [{"op": "scalar", "slot": 1}],
            "strides": [_c(1)],
        },
        "offset": _c(0),
        "symbolic": True,
    }
    resolved = resolve_layout(sym, (12, 256))
    assert resolved == {
        "outer": {"dims": [12], "strides": [256]},
        "reduction": {"dims": [256], "strides": [1]},
        "offset": 0,
    }
    agreed, reason = composed_operand_layout(
        [sym], [sym], expected_outer=12, expected_reduction=256, scalars=(12, 256)
    )
    assert reason is None
    assert agreed == {
        "outer": {"dims": [12], "strides": [256]},
        "reduction": {"dims": [256], "strides": [1]},
    }


# ---------------------------------------------------------------------------
# Task 3.2: semantic admission, rejections, fused_reduce isolation, and holdout
# ---------------------------------------------------------------------------


def test_composed_admits_rmsnorm_and_non_normalization_while_fused_refuses():
    rms_desc, rms_layouts = _rmsnorm_fwd()
    agreed, reason = composed_operand(rms_desc, rms_layouts)
    assert reason is None
    assert agreed == {
        "outer": {"dims": [16], "strides": [128]},
        "reduction": {"dims": [128], "strides": [1]},
    }
    # fused_reduce MUST continue to refuse reduction-scope stores!
    assert "reduction-scope store" in fused_reduce_reason(rms_desc, rms_layouts)

    rc_desc, rc_layouts = _row_center()
    assert composed_reduce_reason(rc_desc, rc_layouts) is None
    assert "reduction-scope store" in fused_reduce_reason(rc_desc, rc_layouts)


def test_composed_named_rejections():
    desc, layouts = _row_center()

    # Multiple scalar reductions (e.g. parallel or dependent barriers) are
    # structurally admitted by `composed_operand` and qualified in default admission.
    multi = copy.deepcopy(desc)
    multi["ops"].insert(
        2,
        {
            "id": "s2",
            "op": "reduction",
            "reduction_type": "sum",
            "args": ["x"],
            "dtype": "float32",
            "semantic_dtype": "float32",
            "source_dtype": "float32",
            "accumulator_dtype": "float32",
        },
    )
    assert composed_reduce_reason(multi, layouts) is None
    plan = PhysicalCandidate(COMPOSED_REDUCE, candidate="cube-held planes=4")
    assert cubek_qualification_reason(plan, multi, ()) is None

    # Frontend-admitted scalar reductions (sum/max/min/fmax/prod) and
    # online_softmax_reduce are admitted and qualified, while reduction types
    # outside frontend and shared schema-3 descriptor validation (mean/dot)
    # are refused with a named reason.
    for scalar_rt in ("max", "min", "fmax", "prod"):
        rt_d = copy.deepcopy(desc)
        rt_d["ops"][1]["reduction_type"] = scalar_rt
        assert composed_reduce_reason(rt_d, layouts) is None
        assert cubek_qualification_reason(plan, rt_d, ()) is None

    os_d = copy.deepcopy(desc)
    os_d["ops"][1]["reduction_type"] = "online_softmax_reduce"
    assert composed_reduce_reason(os_d, layouts) is None
    assert cubek_qualification_reason(plan, os_d, ()) is None

    # Argmax/argmin (index output int64, value accumulator float32) and
    # argmax_value/argmin_value/argmax_with_value/argmin_with_value are admitted
    # and qualified on composed reduce, while malformed dtypes are refused.
    for arg_idx_rt in ("argmax", "argmin"):
        arg_d = copy.deepcopy(desc)
        arg_d["ops"][1]["reduction_type"] = arg_idx_rt
        arg_d["ops"][1]["dtype"] = "int64"
        arg_d["ops"][1]["semantic_dtype"] = "int64"
        assert composed_reduce_reason(arg_d, layouts) is None
        assert cubek_qualification_reason(plan, arg_d, ()) is None
        bad_arg_d = copy.deepcopy(desc)
        bad_arg_d["ops"][1]["reduction_type"] = arg_idx_rt
        assert "reduction dtype int64 required" in composed_reduce_reason(
            bad_arg_d, layouts
        )
        assert (
            cubek_qualification_reason(plan, bad_arg_d, ())
            == COMPOSED_UNQUALIFIED_REASON
        )

    for arg_val_rt in (
        "argmax_value",
        "argmin_value",
        "argmax_with_value",
        "argmin_with_value",
    ):
        arg_d = copy.deepcopy(desc)
        arg_d["ops"][1]["reduction_type"] = arg_val_rt
        assert composed_reduce_reason(arg_d, layouts) is None
        assert cubek_qualification_reason(plan, arg_d, ()) is None

    for unsupported_rt in ("mean", "dot"):
        bad_red = copy.deepcopy(desc)
        bad_red["ops"][1]["reduction_type"] = unsupported_rt
        assert f"{unsupported_rt} reduction" in composed_reduce_reason(bad_red, layouts)
        assert (
            cubek_qualification_reason(plan, bad_red, ()) == COMPOSED_UNQUALIFIED_REASON
        )

    # Coupled Welford and arg*_with_value reductions & reduction_component
    # projections: structurally admitted and qualified when valid, while
    # malformed projections/arities/integer dtypes are refused.
    welf_bad_comp = copy.deepcopy(desc)
    welf_bad_comp["ops"].insert(
        2,
        {
            "id": "wc",
            "op": "reduction_component",
            "args": ["s"],
            "index": 0,
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
    )
    assert (
        "reduction_component requires a Welford, online_softmax_reduce, or arg*_with_value reduction"
        in composed_reduce_reason(welf_bad_comp, layouts)
    )

    welf_op = copy.deepcopy(desc)
    welf_op["ops"][1]["reduction_type"] = "welford_reduce"
    assert composed_reduce_reason(welf_op, layouts) is None
    assert cubek_qualification_reason(plan, welf_op, ()) is None

    welf_bad_idx = copy.deepcopy(welf_op)
    welf_bad_idx["ops"].insert(
        2,
        {
            "id": "wc",
            "op": "reduction_component",
            "args": ["s"],
            "index": 3,
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
    )
    assert "out of range" in composed_reduce_reason(welf_bad_idx, layouts)

    welf_bad_arity = copy.deepcopy(desc)
    welf_bad_arity["ops"][1]["reduction_type"] = "welford_combine"
    assert "takes 3 operand(s), got 1" in composed_reduce_reason(
        welf_bad_arity, layouts
    )

    welf_int = copy.deepcopy(welf_op)
    welf_int["ops"][1]["dtype"] = "int32"
    welf_int["ops"][1]["accumulator_dtype"] = "int32"
    assert "requires float32/float64 accumulator" in composed_reduce_reason(
        welf_int, layouts
    )

    # Masked / indirect / RNG / mutation
    for op_name in ("masked", "indirect", "rand", "load_seed", "atomic_add"):
        bad = copy.deepcopy(desc)
        bad["ops"].insert(
            0, {"id": "bad", "op": op_name, "args": [], "dtype": "float32"}
        )
        assert op_name in composed_reduce_reason(bad, layouts)

    eff = copy.deepcopy(desc)
    eff["effects"] = {"rng": "explicit_seed_counter"}
    assert "random numbers or mutation" in composed_reduce_reason(eff, layouts)

    # Outer-only reduction (0 reduction-scope stores) is structurally admitted
    # and qualified on a contiguous full-domain load layout, while refusing an
    # outer-scope store whose index references `reduction`.
    outer_only = copy.deepcopy(desc)
    outer_only["ops"][-1]["iteration_scope"] = "outer"
    assert "outer-scope store index references reduction" in composed_reduce_reason(
        outer_only, layouts
    )
    outer_only["ops"][-1]["index"] = {"op": "linear"}
    outer_only["ops"][-1]["args"] = ["s"]
    assert composed_reduce_reason(outer_only, {"x": layouts["x"]}) is None
    assert cubek_qualification_reason(plan, outer_only, ()) is None

    # Non-contiguous reduction stride refused with named error.
    strided_layouts = {
        "x": _layout_2d(16, 128, outer_stride=1, red_stride=16),
        "store:1": _layout_2d(16, 128, outer_stride=1, red_stride=16),
    }
    assert "non-contiguous reduction layout" in composed_reduce_reason(
        desc, strided_layouts
    )

    # Mismatched layout vs descriptor extent
    bad_layouts = {"x": _layout_2d(16, 64), "store:1": _layout_2d(16, 64)}
    assert "disagrees with descriptor reduction_extent" in composed_reduce_reason(
        desc, bad_layouts
    )


def test_composed_qualified_in_default_admission_and_supports_rule_and_holdout(
    monkeypatch,
):
    desc, _ = _row_center()
    plan = PhysicalCandidate(COMPOSED_REDUCE, candidate="plane-held planes_per_cube=4")
    # Milestone-1 single float32-accumulated sum composed reduction is qualified in default admission.
    assert cubek_qualification_reason(plan, desc, ()) is None

    # Out-of-scope composed descriptors (e.g. float16 accumulator or unsupported reduction) stay held out.
    non_acc = copy.deepcopy(desc)
    non_acc["ops"][1]["accumulator_dtype"] = "float16"
    assert cubek_qualification_reason(plan, non_acc, ()) == COMPOSED_UNQUALIFIED_REASON
    bad_red = copy.deepcopy(desc)
    bad_red["ops"][1]["reduction_type"] = "dot"
    assert cubek_qualification_reason(plan, bad_red, ()) == COMPOSED_UNQUALIFIED_REASON
    # Milestone 2B coupled Welford reduction with `reduction_component` is qualified in default admission.
    welf_desc = copy.deepcopy(desc)
    welf_desc["ops"][1]["reduction_type"] = "welford_reduce"
    welf_desc["ops"].insert(
        2,
        {
            "id": "wm",
            "op": "reduction_component",
            "args": ["s"],
            "index": 0,
            "dtype": "float32",
            "semantic_dtype": "float32",
        },
    )
    assert cubek_qualification_reason(plan, welf_desc, ()) is None
    welf_bad_comp_dtype = copy.deepcopy(welf_desc)
    welf_bad_comp_dtype["ops"][2]["dtype"] = "float64"
    assert (
        cubek_qualification_reason(plan, welf_bad_comp_dtype, ())
        == COMPOSED_UNQUALIFIED_REASON
    )

    raw_entries = [
        {
            "name": "plane-held planes_per_cube=4",
            "applicable": True,
            "is_held": True,
            "prepared_group": 0,
        },
        {
            "name": "plane-held planes_per_cube=8",
            "applicable": True,
            "is_held": True,
            "prepared_group": 0,  # duplicate prepared_group
        },
        {
            "name": "cube-held planes=4",
            "applicable": False,
            "decline_reason": "row exceeds HeldRow budget",
            "is_held": True,
        },
        {
            "name": "cube-streaming planes=4",
            "applicable": True,
            "is_held": False,
            "prepared_group": 1,
        },
    ]

    # Default qualified gate: deduplicates prepared_group, pins static selection,
    # and emits CUBEK_RULE for dynamic-shape descriptors.
    acc_static, rej_static = _evaluate_cubek_entries(
        COMPOSED_REDUCE,
        raw_entries,
        desc,
        (),
        selected="plane-held planes_per_cube=4",
        dynamic=False,
    )
    assert acc_static == [
        PhysicalCandidate(COMPOSED_REDUCE, candidate="plane-held planes_per_cube=4")
    ]
    reasons_static = {r["plan"]["candidate"]: r["reason"] for r in rej_static}
    assert "duplicate prepared kernel" in reasons_static["plane-held planes_per_cube=8"]
    assert "HeldRow budget" in reasons_static["cube-held planes=4"]

    acc_dyn, _ = _evaluate_cubek_entries(
        COMPOSED_REDUCE,
        raw_entries,
        desc,
        (),
        selected="plane-held planes_per_cube=4",
        dynamic=True,
    )
    assert acc_dyn == [PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE)]

    # Explicit hold-out rejects all applicable candidates cleanly with zero admitted.
    monkeypatch.setattr(
        legality,
        "cubek_qualification_reason",
        lambda *a, **k: COMPOSED_UNQUALIFIED_REASON,
    )
    acc_held, rej_held = _evaluate_cubek_entries(
        COMPOSED_REDUCE,
        raw_entries,
        desc,
        (),
        selected="plane-held planes_per_cube=4",
        dynamic=False,
    )
    assert acc_held == []
    reasons_held = {r["plan"]["candidate"]: r["reason"] for r in rej_held}
    assert reasons_held["plane-held planes_per_cube=4"] == COMPOSED_UNQUALIFIED_REASON
    assert "duplicate prepared kernel" in reasons_held["plane-held planes_per_cube=8"]
    assert "HeldRow budget" in reasons_held["cube-held planes=4"]
    assert reasons_held["cube-streaming planes=4"] == COMPOSED_UNQUALIFIED_REASON


def test_review_regressions_extent_one_outer_load_signature_and_bridge_error(
    monkeypatch,
):
    # 1. Extent-1 reduction on strided full-domain tensor + outer-domain load rstd[x]:
    # outer-domain load must NOT falsely disagree with strided full-domain layout.
    desc, _ = _row_center(rows=16, cols=1)
    desc["buffers"][0]["stride"] = [_c(64), _c(1)]
    desc["buffers"][1]["stride"] = [_c(64), _c(1)]
    desc["buffers"].insert(1, _buf_1d(16, "float32", "read"))
    desc["ops"][0]["index"] = {
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, _c(64)]},
            {"op": "reduction"},
        ],
    }
    desc["ops"][-1]["buffer"] = 2
    desc["ops"][-1]["index"] = desc["ops"][0]["index"]
    desc["ops"].insert(
        1,
        {
            "id": "rstd",
            "op": "load",
            "args": [],
            "buffer": 1,
            "dtype": "float32",
            "semantic_dtype": "float32",
            "index": {"op": "linear"},
        },
    )
    layouts = {
        "x": _layout_2d(16, 1, outer_stride=64, red_stride=1),
        "rstd": _layout_2d(16, 1, outer_stride=1, red_stride=0),
        "store:2": _layout_2d(16, 1, outer_stride=64, red_stride=1),
    }
    agreed, reason = composed_operand(desc, layouts)
    assert reason is None, reason
    assert agreed == {
        "outer": {"dims": [16], "strides": [64]},
        "reduction": {"dims": [1], "strides": [1]},
    }

    # 2. Malformed static layout returns None cleanly from resolve_layout.
    assert (
        resolve_layout(
            {
                "outer": {"dims": [4], "strides": [1, 2]},
                "reduction": {"dims": [1], "strides": [1]},
            }
        )
        is None
    )
    assert (
        resolve_layout(
            {
                "outer": {"dims": [-1], "strides": [1]},
                "reduction": {"dims": [1], "strides": [1]},
            }
        )
        is None
    )

    # 3. legality.signature(..., layouts=...) distinguishes agreeing vs disagreeing
    # dynamic strides even when both have stride % 8 == 0!
    class _FakeTensor:
        def data_ptr(self):
            return 256

    sym_desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": {"op": "scalar", "slot": 0},
        "outer": {"op": "scalar", "slot": 0},
        "reduction_extent": {"op": "scalar", "slot": 1},
        "scalars": [
            {"dtype": "int64", "id": 0, "positive": True},
            {"dtype": "int64", "id": 1, "positive": True},
            {"dtype": "int64", "id": 2, "positive": True},
        ],
        "buffers": [
            {
                "dtype": "float32",
                "access": "read",
                "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                "stride": [{"op": "scalar", "slot": 2}, _c(1)],
                "offset": _c(0),
            },
            {
                "dtype": "float32",
                "access": "write",
                "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                "stride": [{"op": "scalar", "slot": 1}, _c(1)],
                "offset": _c(0),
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
                        {
                            "op": "mul",
                            "args": [{"op": "linear"}, {"op": "scalar", "slot": 2}],
                        },
                        {"op": "reduction"},
                    ],
                },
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
                "id": "y",
                "op": "sub",
                "args": ["x", "s"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 1,
                "args": ["y"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {
                    "op": "add",
                    "args": [
                        {
                            "op": "mul",
                            "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}],
                        },
                        {"op": "reduction"},
                    ],
                },
                "iteration_scope": "reduction",
            },
        ],
    }
    sym_layouts = {
        "x": {
            "outer": {
                "dims": [{"op": "scalar", "slot": 0}],
                "strides": [{"op": "scalar", "slot": 2}],
            },
            "reduction": {"dims": [{"op": "scalar", "slot": 1}], "strides": [_c(1)]},
            "offset": _c(0),
            "symbolic": True,
        },
        "store:1": {
            "outer": {
                "dims": [{"op": "scalar", "slot": 0}],
                "strides": [{"op": "scalar", "slot": 1}],
            },
            "reduction": {"dims": [{"op": "scalar", "slot": 1}], "strides": [_c(1)]},
            "offset": _c(0),
            "symbolic": True,
        },
    }
    t = (_FakeTensor(), _FakeTensor())
    sig_agree = legality.signature(sym_desc, (4, 64, 64), t, layouts=sym_layouts)
    sig_disagree = legality.signature(sym_desc, (4, 64, 72), t, layouts=sym_layouts)
    assert sig_agree != sig_disagree

    # 3b. signature() also distinguishes agreeing-but-contiguous vs agreeing-but-noncontiguous
    # reduction layouts so cached dynamic legality never admits CUBEK_RULE when CubeK's
    # physical preparation declines stride != 1 (even if loads are non-affine in signature).
    noncontig_desc = {
        **sym_desc,
        "scalars": [
            {"slot": 0, "dtype": "int64", "positive": True},  # M
            {"slot": 1, "dtype": "int64", "positive": True},  # N
            {"slot": 2, "dtype": "int64", "positive": True},  # outer_stride
            {"slot": 3, "dtype": "int64", "positive": True},  # red_stride
        ],
        "ops": [
            {
                **sym_desc["ops"][0],
                "index": {
                    "op": "add",
                    "args": [
                        {
                            "op": "mul",
                            "args": [{"op": "linear"}, {"op": "scalar", "slot": 2}],
                        },
                        {
                            "op": "mul",
                            "args": [{"op": "reduction"}, {"op": "scalar", "slot": 3}],
                        },
                    ],
                },
            },
            sym_desc["ops"][1],
            sym_desc["ops"][2],
            {
                **sym_desc["ops"][3],
                "index": {
                    "op": "add",
                    "args": [
                        {
                            "op": "mul",
                            "args": [{"op": "linear"}, {"op": "scalar", "slot": 2}],
                        },
                        {
                            "op": "mul",
                            "args": [{"op": "reduction"}, {"op": "scalar", "slot": 3}],
                        },
                    ],
                },
            },
        ],
    }
    sym_agree_layout = {
        "outer": {
            "dims": [{"op": "scalar", "slot": 0}],
            "strides": [{"op": "scalar", "slot": 2}],
        },
        "reduction": {
            "dims": [{"op": "scalar", "slot": 1}],
            "strides": [{"op": "scalar", "slot": 3}],
        },
        "offset": _c(0),
        "symbolic": True,
    }
    noncontig_layouts = {"x": sym_agree_layout, "store:1": sym_agree_layout}
    sig_contig = legality.signature(
        noncontig_desc, (4, 64, 64, 1), t, layouts=noncontig_layouts
    )
    sig_noncontig = legality.signature(
        noncontig_desc, (4, 64, 1, 4), t, layouts=noncontig_layouts
    )
    assert sig_contig != sig_noncontig
    # Specifically the trailing composed_operand / contiguous_red flags must flip.
    assert sig_contig[-2:] == (True, True)
    assert sig_noncontig[-2:] == (False, False)
    # Extent-1 reduction with non-unit stride stays contiguous for CubeK.
    sig_extent1 = legality.signature(
        noncontig_desc, (4, 1, 1, 4), t, layouts=noncontig_layouts
    )
    assert sig_extent1[-2:] == (True, True)

    # 4. BridgeError from bridge.composed_reduce_candidates is caught cleanly in cubek_candidates.
    from cubecl_torch.runtime import bridge

    rc_desc, rc_layouts = _row_center(8, 64)
    monkeypatch.setattr(
        bridge,
        "composed_reduce_candidates",
        lambda *a, **k: (_ for _ in ()).throw(
            bridge.BridgeError(
                "composed reduce: outer_live broadcast requires 17 words (limit 16)"
            )
        ),
    )
    acc, rej = legality.cubek_candidates(
        rc_desc, (), (), {"device_index": 0}, layouts=rc_layouts
    )
    assert acc == []
    assert any(
        r["plan"]["strategy"] == COMPOSED_REDUCE and "17 words" in r["reason"]
        for r in rej
    ), rej


def test_milestone2a_fixtures_outer_only_dynamic_and_gated_admission():
    import json
    from pathlib import Path

    fixture_path = Path(__file__).parent / "data" / "multi_reduction_fixtures.json"
    fixtures = json.loads(fixture_path.read_text())["fixtures"]
    assert len(fixtures) == 22

    plan = PhysicalCandidate(COMPOSED_REDUCE, candidate="cube-held planes=4")
    for name, fx in fixtures.items():
        desc = fx["descriptor"]
        layouts = fx["layouts"]
        agreed, why = composed_operand(desc, layouts, ())
        if fx["expected_admitted_m2a"]:
            assert why is None, f"fixture {name} refused unexpectedly: {why}"
            assert agreed is not None
            assert agreed["reduction"]["strides"] == [1] or agreed["reduction"][
                "dims"
            ] == [1]
            # Qualified Milestone 2A fixtures are admitted directly in default admission.
            assert cubek_qualification_reason(plan, desc, ()) is None, (
                f"qualified fixture {name} should be admitted by default after Section 4"
            )
        elif fx["expected_admitted_m2b"]:
            assert why is None, (
                f"M2B Welford fixture {name} refused unexpectedly: {why}"
            )
            assert agreed is not None
            assert agreed["reduction"]["strides"] == [1] or agreed["reduction"][
                "dims"
            ] == [1]
            # Milestone 2B Welford fixtures are admitted directly in default admission after Section 4.
            assert cubek_qualification_reason(plan, desc, ()) is None, (
                f"M2B fixture {name} should be admitted by default after Section 4"
            )
        else:
            assert agreed is None, f"negative fixture {name} should be refused"
            if name == "layernorm_bwd_k1_strided":
                assert "non-contiguous reduction layout" in why
            elif name == "group_norm_masked_stage0":
                assert "masked" in why, f"expected masked refusal, got: {why}"
            else:
                raise AssertionError(f"unexpected negative fixture {name}: {why}")

    # Outer-only disagreeing full-domain loads (cosine_sim with transposed 2nd load) refused.
    cos = copy.deepcopy(fixtures["cosine_sim"])
    cos["layouts"]["tmp3"] = _layout_2d(64, 512, outer_stride=1, red_stride=64)
    _, dis_why = composed_operand(cos["descriptor"], cos["layouts"], ())
    assert "disagree on layout" in dis_why

    # Outer-only with no full-domain loads at all (only outer-broadcast load) refused.
    lse = copy.deepcopy(fixtures["logsumexp"])
    lse["layouts"]["tmp0"] = _layout_2d(64, 512, outer_stride=0, red_stride=1)
    _, no_full_why = composed_operand(lse["descriptor"], lse["layouts"], ())
    assert "no full-domain load" in no_full_why

    # Dynamic outer-only multi-reduction descriptor with symbolic layout:
    # transitions cleanly between contiguous and non-contiguous layouts in signature(),
    # and rejects mismatched logical vs layout extents.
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
                "offset": _c(0),
            },
            {
                "dtype": "float32",
                "access": "write",
                "size": [{"op": "scalar", "slot": 0}],
                "stride": [_c(1)],
                "offset": _c(0),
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
                        {
                            "op": "mul",
                            "args": [{"op": "linear"}, {"op": "scalar", "slot": 2}],
                        },
                        {
                            "op": "mul",
                            "args": [{"op": "reduction"}, {"op": "scalar", "slot": 3}],
                        },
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
            {
                "id": "d",
                "op": "sub",
                "args": ["x", "m"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "e",
                "op": "exp",
                "args": ["d"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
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
            {
                "id": "ls",
                "op": "log",
                "args": ["s"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "out",
                "op": "add",
                "args": ["m", "ls"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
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
            "outer": {
                "dims": [{"op": "scalar", "slot": 0}],
                "strides": [{"op": "scalar", "slot": 2}],
            },
            "reduction": {
                "dims": [{"op": "scalar", "slot": 1}],
                "strides": [{"op": "scalar", "slot": 3}],
            },
            "offset": _c(0),
            "symbolic": True,
        }
    }
    agreed, why = composed_operand(dyn_lse, dyn_layouts, (16, 256, 256, 1))
    assert why is None
    assert agreed == {
        "outer": {"dims": [16], "strides": [256]},
        "reduction": {"dims": [256], "strides": [1]},
    }
    _, strided_why = composed_operand(dyn_lse, dyn_layouts, (16, 256, 1, 16))
    assert "non-contiguous reduction layout" in strided_why

    class _FakeTensor:
        def data_ptr(self):
            return 256

    t = (_FakeTensor(), _FakeTensor())
    sig_ok = legality.signature(dyn_lse, (16, 256, 256, 1), t, layouts=dyn_layouts)
    sig_bad = legality.signature(dyn_lse, (16, 256, 1, 16), t, layouts=dyn_layouts)
    assert sig_ok != sig_bad
    assert sig_ok[-2:] == (True, True)
    assert sig_bad[-2:] == (False, False)

    # Mismatched symbolic layout reduction dim vs descriptor reduction_extent refused.
    bad_dyn_layouts = copy.deepcopy(dyn_layouts)
    bad_dyn_layouts["x"]["reduction"]["dims"] = [_c(128)]
    _, mis_why = composed_operand(dyn_lse, bad_dyn_layouts, (16, 256, 256, 1))
    assert "disagrees with descriptor reduction_extent" in mis_why
