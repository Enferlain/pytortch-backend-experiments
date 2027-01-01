"""Tests for Group 3 of warm-runtime-dispatch:
- Unified strict scalar packing across LoadedKernel, AutotunedKernel,
  ComposedKernel, and bridge._pack_scalars.
- Bounded thread-safe fast dispatch caching in AutotunedKernel (exact 5-class
  pointer alignment, geometry-only scalar keying, selection-mutation
  invalidation, bounded FIFO eviction).
- Single-pass unified validation, bounded caching, and complete
  direct-vs-wrapper validation parity in ComposedKernel / BridgedKernel.
- Free-threaded concurrent dispatch across AutotunedKernel, BridgedKernel,
  and ComposedKernel with the GIL disabled.
"""

import copy

import pytest
import torch

from cubecl_torch.compiler.nvrtc import DEFAULT
from cubecl_torch.compiler.plan import COMPOSED_REDUCE, CUBEK_RULE, PhysicalCandidate
from cubecl_torch.inductor import bridged, kernels, tuning
from cubecl_torch.runtime import bridge, validation
from cubecl_torch.runtime.launch import LaunchContractError
from cubecl_torch.testing.fixtures import captured, physical, run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _dual_output_composed_fixture(rows=8, cols=64, *, dynamic=False):
    """Minimal schema-3 composed descriptor with 1 input and 2 outputs
    (per-element centered ``y`` and per-row ``mean``) plus matching layout."""
    if dynamic:
        outer_expr = {"op": "scalar", "slot": 0}
        scalars = [{"dtype": "int64", "id": 0, "positive": True}]
        row_layout = {
            "outer": {
                "dims": [{"op": "scalar", "slot": 0}],
                "strides": [{"op": "constant", "value": cols}],
            },
            "reduction": {
                "dims": [{"op": "constant", "value": cols}],
                "strides": [{"op": "constant", "value": 1}],
            },
            "offset": {"op": "constant", "value": 0},
            "symbolic": True,
        }
    else:
        outer_expr = {"op": "constant", "value": rows}
        scalars = []
        row_layout = {
            "outer": {"dims": [rows], "strides": [cols]},
            "reduction": {"dims": [cols], "strides": [1]},
            "offset": 0,
        }
    col_expr = {"op": "constant", "value": cols}
    one = {"op": "constant", "value": 1}
    zero = {"op": "constant", "value": 0}
    idx_2d = {
        "op": "add",
        "args": [
            {"op": "mul", "args": [{"op": "linear"}, col_expr]},
            {"op": "reduction"},
        ],
    }
    desc = {
        "schema": 3,
        "index_dtype": "int64",
        "numel": outer_expr,
        "outer": outer_expr,
        "reduction_extent": col_expr,
        "scalars": scalars,
        "effects": {"rng": None, "mutation": False},
        "buffers": [
            {
                "id": 0,
                "access": "read",
                "dtype": "float32",
                "size": [outer_expr, col_expr],
                "stride": [col_expr, one],
                "offset": zero,
            },
            {
                "id": 1,
                "access": "write",
                "dtype": "float32",
                "size": [outer_expr, col_expr],
                "stride": [col_expr, one],
                "offset": zero,
            },
            {
                "id": 2,
                "access": "write",
                "dtype": "float32",
                "size": [outer_expr],
                "stride": [one],
                "offset": zero,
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
                "index": idx_2d,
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
                "id": "inv",
                "op": "constant",
                "value": 1.0 / cols,
                "dtype": "float32",
                "semantic_dtype": "float32",
                "args": [],
            },
            {
                "id": "m",
                "op": "mul",
                "args": ["s", "inv"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "id": "c",
                "op": "sub",
                "args": ["x", "m"],
                "dtype": "float32",
                "semantic_dtype": "float32",
            },
            {
                "op": "store",
                "buffer": 1,
                "args": ["c"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": idx_2d,
                "iteration_scope": "reduction",
            },
            {
                "op": "store",
                "buffer": 2,
                "args": ["m"],
                "dtype": "float32",
                "semantic_dtype": "float32",
                "index": {"op": "linear"},
                "iteration_scope": "outer",
            },
        ],
    }
    layouts = {"x": copy.deepcopy(row_layout), "store:1": copy.deepcopy(row_layout)}
    concrete_layout = {
        "outer": {"dims": [rows], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]},
        "offset": 0,
    }
    return desc, layouts, concrete_layout


def _build_composed_kernel(desc, layouts, *, candidate=CUBEK_RULE):
    dev_idx = torch.cuda.current_device()
    baseline = kernels.CompiledKernel(
        desc,
        dev_idx,
        PhysicalCandidate("shared_tree_reduction_baseline").to_dict(),
        numerics=DEFAULT,
    ).kernel
    plan = PhysicalCandidate(COMPOSED_REDUCE, candidate=candidate)
    return bridged.ComposedKernel(desc, plan, layouts, baseline, DEFAULT)


def test_align_class_table_matches_legality_formula():
    """ALIGN_CLASS[p & 15] matches legality.signature's exact 5-class formula."""
    for p in range(128):
        expected = 16 if not p else min(16, p & -p)
        assert validation.ALIGN_CLASS[p & 15] == expected, (p, expected)


def test_strict_scalar_packing_parity_across_native_autotuned_and_bridge():
    """LoadedKernel, AutotunedKernel, ComposedKernel, and bridge._pack_scalars
    all enforce operator.index() and explicitly reject bool/float/str for int64
    slots and bool/str for float64 slots."""
    # Native LoadedKernel with positive=True int64 slot.
    sem_add = copy.deepcopy(captured("add-float32"))
    sem_add["scalars"][0]["positive"] = True
    lk = physical(sem_add, "scalar_pointwise_baseline").kernel
    x = torch.zeros(16, device="cuda", dtype=torch.float32)
    y = torch.zeros(16, device="cuda", dtype=torch.float32)
    for bad in ((True,), (False,), (16.0,), ("16",), (0,), (-4,), (1 << 63,)):
        with pytest.raises(LaunchContractError) as exc:
            lk(bad, x, y)
        assert exc.value.kind == "scalar", (bad, exc.value)
    # Valid __index__ object is accepted.
    assert lk.slots((torch.tensor(16).item(),)) == (16,)

    # Float64 slot rejects bool and string uniformly in validation.pack_scalars
    # and bridge._pack_scalars.
    f64_desc = {
        "scalars": [
            {"id": 0, "dtype": "int64", "positive": True},
            {"id": 1, "dtype": "float64", "positive": False},
        ]
    }
    for bad in (
        (True, 1.0),
        (False, 1.0),
        (8.0, 1.0),
        ("8", 1.0),
        (8, True),
        (8, False),
        (8, "1.5"),
        (0, 1.0),
        (1 << 63, 1.0),
    ):
        with pytest.raises(bridge.BridgeError):
            bridge._pack_scalars(f64_desc, bad)
        with pytest.raises((TypeError, ValueError)):
            validation.pack_scalars(bad, (False, True), (True, False))

    # AutotunedKernel delegates malformed scalars cleanly to LaunchContractError.
    ak = tuning.AutotunedKernel(sem_add, torch.device("cuda"), "first_use")
    ak((16,), x, y)
    for bad in ((True,), (False,), (16.0,), ("16",), (0,), (-4,), (16, 16)):
        with pytest.raises(LaunchContractError) as exc:
            ak(bad, x, y)
        assert exc.value.kind in ("scalar", "arguments"), (bad, exc.value)


def test_autotuned_multi_class_alignment_transitions(tmp_path):
    """AutotunedKernel preserves the complete 5-class {1, 2, 4, 8, 16}-byte
    alignment classification: shifting an FP16 tensor across 16-, 8-, 4-, and
    2-byte alignment produces distinct fast-dispatch entries and exact results."""
    code = """
from cubecl_torch.runtime import validation
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

device = torch.device("cuda")
base_a = torch.randn(512, device=device, dtype=torch.float16)
base_b = torch.randn(512, device=device, dtype=torch.float16)
_, ak = _compile_and_capture(
    torch,
    ci.compile_backend,
    lambda a, b: a + b,
    (base_a[:256], base_b[:256]),
    device=device,
    dynamic_dims=((0, 0), (1, 0)),
)
n = 256
offsets_and_expected = [(0, 16), (4, 8), (2, 4), (1, 2)]
seen_aligns = []
plans_by_align = {}
for off, expected_align in offsets_and_expected:
    a = base_a[off : off + n]
    b = base_b[off : off + n]
    out = torch.empty(n + 16, device=device, dtype=torch.float16)[off : off + n]
    actual_align = validation.ALIGN_CLASS[a.data_ptr() & 15]
    assert actual_align == expected_align, (off, actual_align, expected_align)
    seen_aligns.append(actual_align)
    ak((n,), a, b, out)
    torch.testing.assert_close(out, a + b, rtol=0, atol=0)
    plans_by_align[actual_align] = ak.last.plan.identity
    hits_before = ak.selection_hits
    ak((n,), a, b, out)
    assert ak.selection_hits > hits_before
    torch.testing.assert_close(out, a + b, rtol=0, atol=0)

# Re-visiting 16B after 2B restores the 16B winner cleanly.
out16 = torch.empty(n, device=device, dtype=torch.float16)
ak((n,), base_a[:n], base_b[:n], out16)
torch.testing.assert_close(out16, base_a[:n] + base_b[:n], rtol=0, atol=0)
print(json.dumps({
    "seen_aligns": seen_aligns,
    "fast_entries": len(ak._fast_dispatch),
    "restored_16": ak.last.plan.identity == plans_by_align[16],
}))
"""
    result = run_python(code, tmp_path)
    assert result == {
        "seen_aligns": [16, 8, 4, 2],
        "fast_entries": 4,
        "restored_16": True,
    }


def test_autotuned_operand_scalar_changes_do_not_miss_cache(tmp_path):
    """Changing an ordinary runtime float64 computation operand scalar on every
    call hits AutotunedKernel's fast dispatch cache without growing entries or
    re-running legality, while binding each new scalar accurately."""
    code = """
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

device = torch.device("cuda")
x = torch.randn((32, 256), device=device, dtype=torch.float32)
y = torch.randn((32, 256), device=device, dtype=torch.float32)

c_fn, ak = _compile_and_capture(
    torch,
    ci.compile_backend,
    lambda a, b, alpha: a * alpha + b,
    (x, y, 0.25),
    device=device,
    dynamic=True,
)
decls = ak.semantic.get("scalars") or ()
float_slots = [i for i, s in enumerate(decls) if s["dtype"] == "float64"]
assert float_slots, "expected a lifted float64 operand scalar slot"
for slot in float_slots:
    assert slot not in ak._geom_slots

captured_call = []
orig_call = type(ak).__call__

def spy(self_ak, sc, *ts):
    if self_ak is ak and not captured_call:
        captured_call.append((tuple(sc), tuple(ts)))
    return orig_call(self_ak, sc, *ts)

type(ak).__call__ = spy
try:
    _ = c_fn(x, y, 0.25)
finally:
    type(ak).__call__ = orig_call

base_scalars, tensors = captured_call[0]
fslot = float_slots[0]
entries_before = len(ak._fast_dispatch)
hits_before = ak.selection_hits
out_tensor = tensors[-1]

for i in range(1, 41):
    alpha = 0.05 * i - 1.0
    sc = list(base_scalars)
    sc[fslot] = alpha
    ak(tuple(sc), *tensors)
    expected = x * alpha + y
    torch.testing.assert_close(out_tensor, expected, rtol=1e-5, atol=1e-5)

print(json.dumps({
    "entries_delta": len(ak._fast_dispatch) - entries_before,
    "hits_delta": ak.selection_hits - hits_before,
}))
"""
    result = run_python(code, tmp_path)
    assert result["entries_delta"] == 0
    assert result["hits_delta"] >= 40


def test_autotuned_selection_mutation_invalidation():
    """Mutating, replacing, deleting, or clearing ``ak.selections`` invalidates
    the fast-dispatch snapshot and immediately observes the new selection."""
    sem = captured("add-float32")
    ak = tuning.AutotunedKernel(sem, torch.device("cuda"), "first_use")
    n = 256
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    ak((n,), x, y)
    assert len(ak._fast_dispatch) == 1
    assert len(ak.selections) == 1
    sel_key = next(iter(ak.selections))
    original_plan = ak.selections[sel_key]
    v0 = ak._selection_version

    # 1. Replacing an entry in ak.selections switches the executed plan.
    alt_plan = (
        PhysicalCandidate("scalar_pointwise_baseline")
        if original_plan != PhysicalCandidate("scalar_pointwise_baseline")
        else PhysicalCandidate("scalar_pointwise", (64, 1, 1))
    )
    ak.selections[sel_key] = alt_plan
    assert ak._selection_version > v0
    assert ak._fast_dispatch_snap[1] == {}
    ak((n,), x, y)
    assert ak.last.plan == alt_plan
    torch.testing.assert_close(y, x + 1.0)

    # 2. Clearing ak.selections forces re-selection cleanly.
    v1 = ak._selection_version
    ak.selections.clear()
    assert ak._selection_version > v1
    assert ak._fast_dispatch_snap[1] == {}
    ak((n,), x, y)
    assert sel_key in ak.selections
    assert len(ak._fast_dispatch) == 1
    torch.testing.assert_close(y, x + 1.0)

    # 3. Reassigning ak.selections = {} also invalidates cleanly.
    v2 = ak._selection_version
    ak.selections = {}
    assert ak._selection_version > v2
    ak((n,), x, y)
    assert len(ak.selections) == 1
    torch.testing.assert_close(y, x + 1.0)


def test_autotuned_bounded_fifo_eviction():
    """Dynamic AutotunedKernel caches remain bounded at MAX_DISPATCH_CACHE (256)
    across >256 distinct runtime geometries and re-run evicted shapes cleanly."""
    sem = captured("add-float32")
    ak = tuning.AutotunedKernel(sem, torch.device("cuda"), "first_use")
    cap = tuning.MAX_DISPATCH_CACHE
    total = cap + 48
    big_x = torch.randn(total + 32, device="cuda", dtype=torch.float32)
    big_y = torch.empty_like(big_x)

    for m in range(16, 16 + total):
        ak((m,), big_x[:m], big_y[:m])
        assert len(ak._fast_dispatch) <= cap
        assert len(ak._local_keys) <= cap
        assert len(ak._legality) <= cap

    assert len(ak._fast_dispatch) == cap
    # Re-calling an evicted early shape still succeeds and produces exact output.
    ak((16,), big_x[:16], big_y[:16])
    assert len(ak._fast_dispatch) == cap
    torch.testing.assert_close(big_y[:16], big_x[:16] + 1.0)


def test_composed_direct_vs_wrapper_validation_parity():
    """Complete end-to-end validation parity between direct
    ``bridge.composed_reduce_launch`` and ``ComposedKernel`` across malformed
    runtime scalars, device/dtype/layout/storage-bounds mismatches, output
    aliasing (input alias, overlapping output byte intervals, disjoint output
    slices), effects refusal, and logical-vs-physical domain disagreement."""
    rows, cols = 8, 64
    desc, layouts, concrete_layout = _dual_output_composed_fixture(
        rows, cols, dynamic=False
    )
    ck = _build_composed_kernel(desc, layouts)
    x = torch.randn((rows, cols), device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    m = torch.empty((rows,), device="cuda", dtype=torch.float32)

    # Sanity: valid launch succeeds on both direct and wrapper.
    bridge.composed_reduce_launch(desc, concrete_layout, (x, y, m), CUBEK_RULE)
    ref_y, ref_m = y.clone(), m.clone()
    y.zero_()
    m.zero_()
    ck((), x, y, m)
    torch.testing.assert_close(y, ref_y, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(m, ref_m, rtol=1e-5, atol=1e-5)

    # 1. Disjoint output slices of ONE shared storage succeed on BOTH.
    shared_out = torch.zeros(rows * cols + rows, device="cuda", dtype=torch.float32)
    out_y_disjoint = shared_out[: rows * cols].view(rows, cols)
    out_m_disjoint = shared_out[rows * cols :]
    bridge.composed_reduce_launch(
        desc, concrete_layout, (x, out_y_disjoint, out_m_disjoint), CUBEK_RULE
    )
    torch.testing.assert_close(out_y_disjoint, ref_y, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_m_disjoint, ref_m, rtol=1e-5, atol=1e-5)
    shared_out.zero_()
    ck((), x, out_y_disjoint, out_m_disjoint)
    torch.testing.assert_close(out_y_disjoint, ref_y, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_m_disjoint, ref_m, rtol=1e-5, atol=1e-5)

    # 2. Overlapping output byte intervals with DIFFERENT data_ptr()s refused by BOTH.
    overlap_base = torch.zeros(rows * cols + 32, device="cuda", dtype=torch.float32)
    ov_y = overlap_base[: rows * cols].view(rows, cols)
    ov_m = overlap_base[32 : 32 + rows]  # different ptr, overlaps ov_y bytes!
    with pytest.raises(bridge.BridgeError, match="overlap"):
        bridge.composed_reduce_launch(
            desc, concrete_layout, (x, ov_y, ov_m), CUBEK_RULE
        )
    with pytest.raises(LaunchContractError, match="disjoint") as exc:
        ck((), x, ov_y, ov_m)
    assert exc.value.kind == "alias"

    # 3. Output sharing storage with input (even at disjoint slice) refused by BOTH.
    io_shared = torch.randn(rows * cols * 2, device="cuda", dtype=torch.float32)
    in_slice = io_shared[: rows * cols].view(rows, cols)
    out_slice = io_shared[rows * cols :].view(rows, cols)
    with pytest.raises(bridge.BridgeError, match="aliases input"):
        bridge.composed_reduce_launch(
            desc, concrete_layout, (in_slice, out_slice, m), CUBEK_RULE
        )
    with pytest.raises(LaunchContractError, match="disjoint") as exc:
        ck((), in_slice, out_slice, m)
    assert exc.value.kind == "alias"

    # 4. Wrong buffer count, wrong device (CPU), wrong dtype, wrong shape/stride.
    with pytest.raises(bridge.BridgeError):
        bridge.composed_reduce_launch(desc, concrete_layout, (x, y), CUBEK_RULE)
    with pytest.raises(LaunchContractError) as exc:
        ck((), x, y)
    assert exc.value.kind == "arguments"

    with pytest.raises(bridge.BridgeError):
        bridge.composed_reduce_launch(
            desc, concrete_layout, (x.cpu(), y, m), CUBEK_RULE
        )
    with pytest.raises(LaunchContractError) as exc:
        ck((), x.cpu(), y, m)
    assert exc.value.kind == "device"

    with pytest.raises(bridge.BridgeError, match="dtype"):
        bridge.composed_reduce_launch(
            desc, concrete_layout, (x.bfloat16(), y, m), CUBEK_RULE
        )
    with pytest.raises(LaunchContractError) as exc:
        ck((), x.bfloat16(), y, m)
    assert exc.value.kind == "dtype"

    col_major = x.t().contiguous().t()
    with pytest.raises(bridge.BridgeError, match="differs from descriptor"):
        bridge.composed_reduce_launch(
            desc, concrete_layout, (col_major, y, m), CUBEK_RULE
        )
    with pytest.raises(LaunchContractError) as exc:
        ck((), col_major, y, m)
    assert exc.value.kind == "layout"

    # 5. Byte-accurate storage bounds (descriptor offset exceeds backing storage).
    desc_off = copy.deepcopy(desc)
    desc_off["buffers"][1]["offset"] = {"op": "constant", "value": 64}
    ck_off = _build_composed_kernel(desc_off, layouts)
    with pytest.raises(bridge.BridgeError, match="exceeds available storage"):
        bridge.composed_reduce_launch(desc_off, concrete_layout, (x, y, m), CUBEK_RULE)
    with pytest.raises(LaunchContractError, match="original storage") as exc:
        ck_off((), x, y, m)
    assert exc.value.kind == "layout"

    # 6. Effects refusal (rng and mutation) on direct, constructor, AND mutated wrapper.
    for eff in (
        {"rng": "explicit_seed_counter", "mutation": False},
        {"rng": None, "mutation": True},
    ):
        eff_desc = {**copy.deepcopy(desc), "effects": eff}
        with pytest.raises(bridge.BridgeError, match="rng or mutation"):
            bridge.composed_reduce_launch(
                eff_desc, concrete_layout, (x, y, m), CUBEK_RULE
            )
        with pytest.raises(ValueError, match="rng or mutation"):
            bridged.ComposedKernel(
                eff_desc,
                PhysicalCandidate(COMPOSED_REDUCE, candidate=CUBEK_RULE),
                layouts,
                ck.contract,
                DEFAULT,
            )
        # Even if effects are mutated post-construction on a ComposedKernel,
        # launch is still refused.
        ck_mut = _build_composed_kernel(desc, layouts)
        ck_mut._semantic = {**ck_mut._semantic, "effects": eff}
        with pytest.raises(LaunchContractError, match="rng or mutation") as exc:
            ck_mut((), x, y, m)
        assert exc.value.kind == "effects"

    # 7. Dynamic malformed runtime scalars parity (bool, float, str, 0, -1, overflow, wrong count).
    dyn_desc, dyn_layouts, dyn_concrete = _dual_output_composed_fixture(
        rows, cols, dynamic=True
    )
    ck_dyn = _build_composed_kernel(dyn_desc, dyn_layouts)
    # Warm once on valid scalar (8,) so caches exist, then verify every bad scalar refuses.
    ck_dyn((rows,), x, y, m)
    for bad_scalars in (
        (True,),
        (False,),
        (8.0,),
        ("8",),
        (0,),
        (-2,),
        (1 << 63,),
        (),
        (rows, rows),
    ):
        with pytest.raises(bridge.BridgeError):
            bridge.composed_reduce_launch(
                dyn_desc, dyn_concrete, (x, y, m), CUBEK_RULE, scalars=bad_scalars
            )
        with pytest.raises(LaunchContractError) as exc:
            ck_dyn(bad_scalars, x, y, m)
        assert exc.value.kind in ("scalar", "arguments"), (bad_scalars, exc.value)

    # 8. Logical-vs-physical domain disagreement refused by BOTH direct and wrapper.
    bad_outer_layout = {
        "outer": {"dims": [4], "strides": [cols]},
        "reduction": {"dims": [cols], "strides": [1]},
        "offset": 0,
    }
    with pytest.raises(bridge.BridgeError, match="disagrees with descriptor outer"):
        bridge.composed_reduce_launch(desc, bad_outer_layout, (x, y, m), CUBEK_RULE)
    bad_dyn_layouts = {
        "x": {
            "outer": {
                "dims": [{"op": "constant", "value": 4}],
                "strides": [{"op": "constant", "value": cols}],
            },
            "reduction": {
                "dims": [{"op": "constant", "value": cols}],
                "strides": [{"op": "constant", "value": 1}],
            },
            "offset": {"op": "constant", "value": 0},
            "symbolic": True,
        },
        "store:1": {
            "outer": {
                "dims": [{"op": "constant", "value": 4}],
                "strides": [{"op": "constant", "value": cols}],
            },
            "reduction": {
                "dims": [{"op": "constant", "value": cols}],
                "strides": [{"op": "constant", "value": 1}],
            },
            "offset": {"op": "constant", "value": 0},
            "symbolic": True,
        },
    }
    ck_bad_domain = _build_composed_kernel(dyn_desc, bad_dyn_layouts)
    with pytest.raises(LaunchContractError) as exc:
        ck_bad_domain((rows,), x, y, m)
    assert exc.value.kind == "layout"

    # Non-contiguous reduction stride refused by BOTH direct and wrapper.
    strided_layout = {
        "outer": {"dims": [rows], "strides": [1]},
        "reduction": {"dims": [cols], "strides": [rows]},
        "offset": 0,
    }
    with pytest.raises(bridge.BridgeError, match="non-contiguous reduction layout"):
        bridge.composed_reduce_launch(desc, strided_layout, (x, y, m), CUBEK_RULE)
    strided_dyn_layouts = {
        "x": {
            "outer": {
                "dims": [{"op": "scalar", "slot": 0}],
                "strides": [{"op": "constant", "value": 1}],
            },
            "reduction": {
                "dims": [{"op": "constant", "value": cols}],
                "strides": [{"op": "scalar", "slot": 0}],
            },
            "offset": {"op": "constant", "value": 0},
            "symbolic": True,
        },
        "store:1": {
            "outer": {
                "dims": [{"op": "scalar", "slot": 0}],
                "strides": [{"op": "constant", "value": 1}],
            },
            "reduction": {
                "dims": [{"op": "constant", "value": cols}],
                "strides": [{"op": "scalar", "slot": 0}],
            },
            "offset": {"op": "constant", "value": 0},
            "symbolic": True,
        },
    }
    ck_strided = _build_composed_kernel(dyn_desc, strided_dyn_layouts)
    with pytest.raises(LaunchContractError) as exc:
        ck_strided((rows,), x, y, m)
    assert exc.value.kind == "layout"


def test_composed_dynamic_cache_eviction_and_operand_scalar_hit():
    """Dynamic ComposedKernel bounds _dynamic_layouts and _resolved at
    MAX_BRIDGED_CACHE (256), and a runtime float64 operand scalar hits the
    cached layout/candidate while binding each new float value accurately."""
    cols = 64
    dyn_desc, dyn_layouts, _ = _dual_output_composed_fixture(8, cols, dynamic=True)
    # Add a float64 operand scalar (slot 1) scaling the centered output: c * scale.
    dyn_desc["scalars"].append({"dtype": "float64", "id": 1, "positive": False})
    dyn_desc["ops"].insert(
        -2,
        {
            "id": "sc_f64",
            "op": "scalar_value",
            "dtype": "float64",
            "semantic_dtype": "float64",
            "slot": 1,
            "args": [],
        },
    )
    dyn_desc["ops"].insert(
        -2,
        {
            "id": "sc_f32",
            "op": "cast",
            "dtype": "float32",
            "semantic_dtype": "float32",
            "args": ["sc_f64"],
        },
    )
    dyn_desc["ops"].insert(
        -2,
        {
            "id": "scaled",
            "op": "mul",
            "dtype": "float32",
            "semantic_dtype": "float32",
            "args": ["c", "sc_f32"],
        },
    )
    dyn_desc["ops"][-2]["args"] = ["scaled"]

    ck = _build_composed_kernel(dyn_desc, dyn_layouts)
    assert ck._geom_slots == (0,)

    # 1. Varying float64 operand scalar at fixed M=16 hits the single cache entry.
    x = torch.randn((16, cols), device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    m_out = torch.empty((16,), device="cuda", dtype=torch.float32)
    for scale in (0.5, -2.0, 3.25, 0.125, -0.75):
        ck((16, scale), x, y, m_out)
        ref_mean = x.mean(-1)
        ref_y = (x - ref_mean.unsqueeze(-1)) * scale
        torch.testing.assert_close(m_out, ref_mean, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(y, ref_y, rtol=1e-5, atol=1e-5)
    assert len(ck._dynamic_layouts) == 1
    assert len(ck._resolved) == 1

    # 2. Sweep > MAX_BRIDGED_CACHE distinct geometries to verify FIFO bounds.
    cap = bridged.MAX_BRIDGED_CACHE
    total = cap + 24
    big_x = torch.randn((total + 4, cols), device="cuda", dtype=torch.float32)
    big_y = torch.empty_like(big_x)
    big_m = torch.empty((total + 4,), device="cuda", dtype=torch.float32)
    for rows in range(2, 2 + total):
        ck((rows, 1.5), big_x[:rows], big_y[:rows], big_m[:rows])
        assert len(ck._dynamic_layouts) <= cap
        assert len(ck._resolved) <= cap
    assert len(ck._dynamic_layouts) == cap
    assert len(ck._resolved) == cap
    # Re-calling evicted geometry rows=2 still computes exact result.
    ck((2, -1.25), big_x[:2], big_y[:2], big_m[:2])
    ref_m2 = big_x[:2].mean(-1)
    ref_y2 = (big_x[:2] - ref_m2.unsqueeze(-1)) * -1.25
    torch.testing.assert_close(big_m[:2], ref_m2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(big_y[:2], ref_y2, rtol=1e-5, atol=1e-5)


def test_free_threaded_concurrent_autotuned_and_bridged_dispatch(tmp_path):
    """Concurrent 4-thread free-threaded dispatch across AutotunedKernel ->
    LoadedKernel, BridgedKernel, and ComposedKernel (static + dynamic repeated
    & unseen + concurrent selection clear) completes with zero races and exact
    numerical outputs."""
    code = """
import sys
import threading
from cubecl_torch.runtime import bridge
from cubecl_torch.testing.harnesses.dispatch_benchmark import (
    _compile_and_capture,
    _ordered_ln_tensors,
)

device = torch.device("cuda", torch.cuda.current_device())
m_base = 32
x = torch.randn((m_base, 1024), device=device, dtype=torch.float32)
y = torch.randn((m_base, 1024), device=device, dtype=torch.float32)
w = torch.randn((1024,), device=device, dtype=torch.float32)
b = torch.randn((1024,), device=device, dtype=torch.float32)

def ln_dyn_fn(inp, weight, bias):
    return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)

_, ak_add = _compile_and_capture(
    torch, ci.compile_backend, lambda a, b_: a + b_, (x, y), device=device
)
_, ak_sum = _compile_and_capture(
    torch, ci.compile_backend, lambda a: a.sum(dim=-1), (x,), device=device
)
_, ak_ln = _compile_and_capture(
    torch,
    ci.compile_backend,
    ln_dyn_fn,
    (x, w, b),
    device=device,
    dynamic_dims=((0, 0),),
)

# Settle initial selections single-threaded.
ak_add((), x, y, torch.empty_like(x))
ak_sum((), x, torch.empty((m_base,), device=device, dtype=torch.float32))
ak_ln(
    (m_base,),
    *_ordered_ln_tensors(
        ak_ln.semantic,
        x,
        w,
        b,
        torch.empty_like(x),
        torch.empty((m_base, 1), device=device, dtype=torch.float32),
        torch.empty((m_base, 1), device=device, dtype=torch.float32),
    ),
)
torch.cuda.synchronize(device)

threads = 4
iters = 20
barrier = threading.Barrier(threads)
errors = []
bridge_before = bridge.launch_count()

def worker(tid):
    try:
        torch.cuda.set_device(device)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            lx = torch.randn((m_base, 1024), device=device, dtype=torch.float32)
            ly = torch.randn((m_base, 1024), device=device, dtype=torch.float32)
            lo_add = torch.empty_like(lx)
            lo_sum = torch.empty((m_base,), device=device, dtype=torch.float32)

            max_m = m_base + (tid + 1) * 8
            big_x = torch.randn((max_m, 1024), device=device, dtype=torch.float32)
            big_y = torch.empty_like(big_x)
            big_m = torch.empty((max_m, 1), device=device, dtype=torch.float32)
            big_r = torch.empty((max_m, 1), device=device, dtype=torch.float32)

            barrier.wait()
            for step in range(iters):
                if tid == 0 and step in (5, 12):
                    ak_add.selections.clear()
                    ak_ln.selections.clear()
                ak_add((), lx, ly, lo_add)
                ak_sum((), lx, lo_sum)
                m_cur = m_base + tid * 4 + (step % 5)
                ts = _ordered_ln_tensors(
                    ak_ln.semantic,
                    big_x[:m_cur],
                    w,
                    b,
                    big_y[:m_cur],
                    big_m[:m_cur],
                    big_r[:m_cur],
                )
                ak_ln((m_cur,), *ts)
            stream.synchronize()

            torch.testing.assert_close(lo_add, lx + ly, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(lo_sum, lx.sum(dim=-1), rtol=2e-5, atol=2e-5)
            last_m = m_base + tid * 4 + ((iters - 1) % 5)
            ref_ln = torch.nn.functional.layer_norm(big_x[:last_m], (1024,), w, b, 1e-5)
            torch.testing.assert_close(big_y[:last_m], ref_ln, rtol=2e-4, atol=2e-4)
    except BaseException as exc:
        errors.append(f"tid={tid}: {type(exc).__name__}: {exc}")
        barrier.abort()

pool = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
for t in pool:
    t.start()
for t in pool:
    t.join()
assert not errors, errors
print(json.dumps({
    "bridge_delta": bridge.launch_count() - bridge_before,
    "expected_min": 2 * threads * iters,
    "gil_enabled": sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else None,
}))
"""
    result = run_python(code, tmp_path)
    assert result["bridge_delta"] >= result["expected_min"]
    if result["gil_enabled"] is not None:
        assert not result["gil_enabled"]


def test_custom_index_and_float64_malformed_scalars_live():
    """Live __index__ scalar objects succeed across LoadedKernel, AutotunedKernel
    (cold slow path and warm fast path), ComposedKernel, and bridge; malformed
    float64 scalars (bool, bool tensor, str, bytes, memoryview) are refused
    everywhere without inflating AutotunedKernel.selection_hits."""

    class _Idx:
        def __init__(self, v):
            self.v = v

        def __index__(self):
            return self.v

    # 1. Non-int __index__ on cold + warm AutotunedKernel and LoadedKernel.
    sem_add = captured("add-float32")
    ak_add = tuning.AutotunedKernel(sem_add, torch.device("cuda"), "first_use")
    x = torch.randn(16, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    ak_add((_Idx(16),), x, y)
    torch.testing.assert_close(y, x + 1.0)
    ak_add((_Idx(16),), x, y)
    torch.testing.assert_close(y, x + 1.0)

    # 2. Live float64 + __index__ on dynamic ComposedKernel, AutotunedKernel, and bridge.
    cols = 64
    dyn_desc, dyn_layouts, dyn_concrete = _dual_output_composed_fixture(
        8, cols, dynamic=True
    )
    dyn_desc["scalars"].append({"dtype": "float64", "id": 1, "positive": False})
    dyn_desc["ops"].insert(
        -2,
        {
            "id": "sc_f64",
            "op": "scalar_value",
            "dtype": "float64",
            "semantic_dtype": "float64",
            "slot": 1,
            "args": [],
        },
    )
    dyn_desc["ops"].insert(
        -2,
        {
            "id": "sc_f32",
            "op": "cast",
            "dtype": "float32",
            "semantic_dtype": "float32",
            "args": ["sc_f64"],
        },
    )
    dyn_desc["ops"].insert(
        -2,
        {
            "id": "scaled",
            "op": "mul",
            "dtype": "float32",
            "semantic_dtype": "float32",
            "args": ["c", "sc_f32"],
        },
    )
    dyn_desc["ops"][-2]["args"] = ["scaled"]

    ck = _build_composed_kernel(dyn_desc, dyn_layouts)
    ak_c = tuning.AutotunedKernel(
        dyn_desc, torch.device("cuda"), "first_use", layouts=dyn_layouts
    )
    xc = torch.randn((8, cols), device="cuda", dtype=torch.float32)
    yc = torch.empty_like(xc)
    mc = torch.empty((8,), device="cuda", dtype=torch.float32)

    # Custom __index__ object succeeds on direct bridge, ComposedKernel, and AutotunedKernel.
    bridge.composed_reduce_launch(
        dyn_desc, dyn_concrete, (xc, yc, mc), CUBEK_RULE, scalars=(_Idx(8), 2.0)
    )
    ref_m = xc.mean(-1)
    ref_y = (xc - ref_m.unsqueeze(-1)) * 2.0
    torch.testing.assert_close(yc, ref_y, rtol=1e-5, atol=1e-5)
    yc.zero_()
    ck((_Idx(8), 2.0), xc, yc, mc)
    torch.testing.assert_close(yc, ref_y, rtol=1e-5, atol=1e-5)
    yc.zero_()
    ak_c((_Idx(8), 2.0), xc, yc, mc)
    torch.testing.assert_close(yc, ref_y, rtol=1e-5, atol=1e-5)

    # Malformed float64 scalars refused live across all layers; selection_hits unchanged.
    hits_before = ak_c.selection_hits
    for bad_f64 in (
        True,
        False,
        "1.5",
        b"1.5",
        memoryview(b"1.5"),
        torch.tensor(True),
    ):
        with pytest.raises(bridge.BridgeError):
            bridge.composed_reduce_launch(
                dyn_desc, dyn_concrete, (xc, yc, mc), CUBEK_RULE, scalars=(8, bad_f64)
            )
        with pytest.raises(LaunchContractError) as exc:
            ck((8, bad_f64), xc, yc, mc)
        assert exc.value.kind == "scalar"
        with pytest.raises(LaunchContractError) as exc:
            ck.contract((8, bad_f64), xc, yc, mc)
        assert exc.value.kind == "scalar"
        with pytest.raises(LaunchContractError) as exc:
            ak_c((8, bad_f64), xc, yc, mc)
        assert exc.value.kind == "scalar"
    assert ak_c.selection_hits == hits_before


def test_composed_qualification_rejection_not_sticky():
    """A rejected candidate during dynamic CUBEK_RULE resolution is not cached
    in ComposedKernel._resolved."""
    from cubecl_torch.inductor import legality

    rows, cols = 8, 64
    dyn_desc, dyn_layouts, _ = _dual_output_composed_fixture(rows, cols, dynamic=True)
    ck = _build_composed_kernel(dyn_desc, dyn_layouts)
    x = torch.randn((rows, cols), device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    m = torch.empty((rows,), device="cuda", dtype=torch.float32)

    orig = legality.cubek_qualification_reason
    legality.cubek_qualification_reason = lambda *a, **k: "temporary holdout"
    try:
        with pytest.raises(bridge.BridgeError, match="temporary holdout"):
            ck((rows,), x, y, m)
        assert len(ck._resolved) == 0
        assert len(ck._dynamic_layouts) == 0
    finally:
        legality.cubek_qualification_reason = orig

    # After restoring qualification, the same geometry succeeds cleanly.
    ck((rows,), x, y, m)
    assert len(ck._resolved) == 1
    assert len(ck._dynamic_layouts) == 1


def test_sharded_counter_folds_exited_threads_without_leak():
    """ShardedCounter preserves counts from exited threads without leaking slots."""
    import gc
    import threading

    counter = validation.ShardedCounter()
    # Spawn > 64 ephemeral threads to exercise auto-pruning in _register_thread
    # as well as lossless retirement on value read.
    threads = 80
    per_thread = 25

    def work():
        for _ in range(per_thread):
            counter.inc()

    for batch in range(0, threads, 16):
        pool = [threading.Thread(target=work) for _ in range(min(16, threads - batch))]
        for t in pool:
            t.start()
        for t in pool:
            t.join(timeout=10.0)
            assert not t.is_alive()
        del pool
        gc.collect()

    assert counter.value == threads * per_thread
    assert len(counter._entries) == 0


def test_sharded_counter_concurrent_reads_retirement_and_resets():
    """Stress test: concurrent readers + GC, ephemeral worker retirement, and
    concurrent resets never deadlock, never lose post-reset increments, and
    preserve safe reset semantics under free-threaded CPython."""
    import gc
    import threading

    counter = validation.ShardedCounter()
    stop = threading.Event()
    errors = []

    def reader():
        try:
            while not stop.is_set():
                _ = counter.value
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def gc_driver():
        try:
            while not stop.is_set():
                gc.collect()
                stop.wait(0.01)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def resetter():
        try:
            count = 0
            while not stop.is_set() or count < 80:
                counter.set(0)
                _ = counter.value
                count += 1
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def ephemeral_spawner():
        try:
            for _ in range(30):
                batch = []
                for _ in range(4):
                    t = threading.Thread(
                        target=lambda: [counter.inc() for _ in range(40)]
                    )
                    batch.append(t)
                    t.start()
                for t in batch:
                    t.join(timeout=10.0)
                    if t.is_alive():
                        raise TimeoutError("ephemeral worker hung")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    readers = [threading.Thread(target=reader) for _ in range(2)]
    gc_thread = threading.Thread(target=gc_driver)
    res = threading.Thread(target=resetter)
    spawner = threading.Thread(target=ephemeral_spawner)
    all_threads = (*readers, gc_thread, res, spawner)
    for t in all_threads:
        t.start()
    spawner.join(timeout=15.0)
    stop.set()
    for t in (*readers, gc_thread, res):
        t.join(timeout=15.0)
    assert not any(t.is_alive() for t in all_threads), "counter deadlocked"
    assert not errors, errors

    # Safe reset semantics under concurrent live increments:
    # Start persistent workers that do pre-reset increments, pause at a barrier
    # while set(0) runs, then do post-reset increments — verifying the reset is
    # never clobbered by live threads' pre-reset slot values.
    counter2 = validation.ShardedCounter()
    n_workers = 4
    pre_n = 100
    post_n = 75
    b_pre = threading.Barrier(n_workers + 1)
    b_post = threading.Barrier(n_workers + 1)
    w_errors = []

    def persistent_worker():
        try:
            for _ in range(pre_n):
                counter2.inc()
            b_pre.wait(timeout=10.0)
            b_post.wait(timeout=10.0)
            for _ in range(post_n):
                counter2.inc()
        except BaseException as exc:  # noqa: BLE001
            w_errors.append(exc)
            b_pre.abort()
            b_post.abort()

    workers = [threading.Thread(target=persistent_worker) for _ in range(n_workers)]
    for t in workers:
        t.start()
    b_pre.wait(timeout=10.0)
    assert counter2.value == n_workers * pre_n
    counter2.set(0)
    assert counter2.value == 0
    b_post.wait(timeout=10.0)
    for t in workers:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert not w_errors, w_errors
    assert counter2.value == n_workers * post_n
    gc.collect()
    assert counter2.value == n_workers * post_n
    assert len(counter2._entries) == 0


def test_bridged_kernel_bounded_fifo_eviction():
    """Dynamic BridgedKernel bounds _rows and _resolved at MAX_BRIDGED_CACHE (256)."""
    from cubecl_torch.compiler.plan import CUBEK_REDUCE

    sem = captured("row_sum-float32")
    dev_idx = torch.cuda.current_device()
    contract = kernels.CompiledKernel(
        sem,
        dev_idx,
        PhysicalCandidate("shared_tree_reduction_baseline").to_dict(),
        numerics=DEFAULT,
    ).kernel
    bk = bridged.BridgedKernel(
        sem, PhysicalCandidate(CUBEK_REDUCE, candidate=CUBEK_RULE), contract, DEFAULT
    )
    cap = bridged.MAX_BRIDGED_CACHE
    total = cap + 16
    cols = 64
    big_x = torch.randn((total + 4, cols), device="cuda", dtype=torch.float32)
    big_y = torch.empty((total + 4,), device="cuda", dtype=torch.float32)

    for rows in range(2, 2 + total):
        bk((cols, rows), big_x[:rows], big_y[:rows])
        assert len(bk._rows) <= cap
        assert len(bk._resolved) <= cap
    assert len(bk._rows) == cap
    assert len(bk._resolved) == cap
    # Re-calling evicted geometry rows=2 succeeds with exact output.
    bk((cols, 2), big_x[:2], big_y[:2])
    torch.testing.assert_close(big_y[:2], big_x[:2].sum(-1), rtol=1e-4, atol=1e-4)
