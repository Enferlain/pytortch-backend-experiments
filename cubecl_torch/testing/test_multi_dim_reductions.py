"""Stage 1 native-scalar (and later Stage 2/3) tests for multi-dim-reductions (4z8.7)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import torch

from cubecl_torch.testing.fixtures import REPO, run_python

NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
TRITON_PYTHON = Path("/home/imi/Projects/sd-scripts/.venv-wsl/bin/python")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("multi-dim-reductions-cache")


@NEEDS_CUDA
def test_stage1_native_scalar_multidim_reductions_across_layouts_and_types(cache_dir):
    """4z8.7 Stage 1: Native scalar realizations (tuning=baseline, vector_width=1) across layouts, dtypes, splits."""
    result = run_python(
        """
import functools
import sys
import torch.nn.functional as F
from cubecl_torch.inductor import kernels
from cubecl_torch.runtime import bridge

# Explicitly force native scalar realizations (vector_width == 1, no CubeK).
strict_scalar = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="strict"
)

def verify_case(name, fn, inputs, *, dynamic=False, bwd=False, exact=False, atol=1e-4, rtol=1e-4):
    torch._dynamo.reset()
    bridge_before = bridge.launch_count()
    before = kernels.COMPILER_INVOCATIONS
    red_plans = []
    orig_init = kernels.CompiledKernel.__init__
    def spy_init(self, semantic, device, plan, *a, **kw):
        if semantic.get("schema") == 3:
            red_plans.append((plan["strategy"], plan["vector_width"]))
        return orig_init(self, semantic, device, plan, *a, **kw)
    kernels.CompiledKernel.__init__ = spy_init
    try:
        compiled = torch.compile(fn, backend=strict_scalar, dynamic=dynamic)
        matches = []
        for sample in inputs:
            args = tuple(
                t.detach().clone().requires_grad_(bwd and t.is_floating_point())
                for t in sample
            )
            refs = tuple(
                t.detach().clone().requires_grad_(bwd and t.is_floating_point())
                for t in sample
            )
            y = compiled(*args)
            y_ref = fn(*refs)
            ys = y if isinstance(y, tuple) else (y,)
            y_refs = y_ref if isinstance(y_ref, tuple) else (y_ref,)
            if exact:
                fwd_ok = all(torch.equal(a, b) for a, b in zip(ys, y_refs, strict=True))
            else:
                fwd_ok = all(
                    torch.allclose(a, b, atol=atol, rtol=rtol)
                    for a, b in zip(ys, y_refs, strict=True)
                )
            bwd_ok = True
            if bwd:
                torch.manual_seed(777 + sum(t.numel() for t in ys))
                loss = sum((a * torch.randn_like(a)).sum() for a in ys if a.requires_grad)
                torch.manual_seed(777 + sum(t.numel() for t in ys))
                loss_ref = sum((b * torch.randn_like(b)).sum() for b in y_refs if b.requires_grad)
                loss.backward()
                loss_ref.backward()
                for a, b in zip(args, refs, strict=True):
                    if a.requires_grad:
                        bwd_ok = bwd_ok and bool(
                            torch.allclose(a.grad, b.grad, atol=atol, rtol=rtol)
                        )
            matches.append(bool(fwd_ok and bwd_ok))
    finally:
        kernels.CompiledKernel.__init__ = orig_init
    return {
        "ok": matches,
        "compiled": kernels.COMPILER_INVOCATIONS - before,
        "red_plans": red_plans,
        "bridge_launches": bridge.launch_count() - bridge_before,
    }

outcomes = {}
torch.manual_seed(42)

# 1. Non-contiguous multi-segment Conv2d bias gradients: sum(dim=(0, 2, 3)) static & dynamic,
#    including SDXL Downsample2D shapes and odd/ragged held-out shapes.
outcomes["sum_023_static"] = verify_case(
    "sum_023_static",
    lambda x: x.sum(dim=(0, 2, 3)),
    [(torch.randn(2, 320, 64, 64, device="cuda"),)],
    atol=1e-2,
    rtol=1e-3,
)
outcomes["sum_023_dyn"] = verify_case(
    "sum_023_dyn",
    lambda x: x.sum(dim=(0, 2, 3)),
    [
        (torch.randn(2, 16, 8, 12, device="cuda"),),
        (torch.randn(3, 32, 7, 11, device="cuda"),),
        (torch.randn(2, 16, 3, 5, device="cuda"),),
        (torch.randn(2, 64, 16, 16, device="cuda"),),
    ],
    dynamic=True,
    atol=1e-3,
    rtol=1e-3,
)
outcomes["sum_023_bf16"] = verify_case(
    "sum_023_bf16",
    lambda x: x.sum(dim=(0, 2, 3)),
    [(torch.randn(2, 64, 16, 12, device="cuda", dtype=torch.bfloat16),)],
    atol=2e-1,
    rtol=2e-2,
)
outcomes["sum_02_3d"] = verify_case(
    "sum_02_3d",
    lambda x: x.sum(dim=(0, 2)),
    [(torch.randn(4, 32, 17, device="cuda"),)],
    atol=1e-3,
    rtol=1e-3,
)

# 2. Full Conv2d + bias forward and backward (bias grad reduces (0, 2, 3)).
conv = torch.nn.Conv2d(8, 16, 3, padding=1, bias=True, device="cuda")
outcomes["conv2d_bwd"] = verify_case(
    "conv2d_bwd",
    lambda x, w, b: F.conv2d(x, w, b, padding=1).relu(),
    [(torch.randn(2, 8, 11, 13, device="cuda"), conv.weight.detach(), conv.bias.detach())],
    bwd=True,
    atol=1e-3,
    rtol=1e-3,
)

# 3. Contiguous multi-axis LayerNorm over (H, W) forward & backward (static & dynamic).
outcomes["layer_norm_hw_dyn"] = verify_case(
    "layer_norm_hw_dyn",
    lambda x: F.layer_norm(x, (x.shape[2], x.shape[3])),
    [
        (torch.randn(2, 8, 8, 12, device="cuda"),),
        (torch.randn(3, 8, 7, 11, device="cuda"),),
    ],
    dynamic=True,
    bwd=True,
    atol=1e-3,
    rtol=1e-3,
)

# 4. BatchNorm2d training forward & backward (mean/var & dgamma/dbeta over (N, H, W)).
outcomes["batch_norm_train"] = verify_case(
    "batch_norm_train",
    lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True),
    [
        (
            torch.randn(2, 16, 9, 11, device="cuda"),
            torch.randn(16, device="cuda"),
            torch.randn(16, device="cuda"),
        )
    ],
    bwd=True,
    atol=1e-3,
    rtol=1e-3,
)

# 5. Strided column multi-dim reduction: dim=(0, 1) on (N, C, H, W) -> (H, W).
outcomes["col_sum_01"] = verify_case(
    "col_sum_01",
    lambda x: x.sum(dim=(0, 1)),
    [(torch.randn(3, 16, 7, 9, device="cuda"),)],
    atol=1e-3,
    rtol=1e-3,
)

# 6. Full-tensor & transposed multi-dim reductions across admitted combiners.
outcomes["full_sum_transposed"] = verify_case(
    "full_sum_transposed",
    lambda x: x.transpose(1, 2).sum(),
    [(torch.randn(2, 16, 8, 12, device="cuda"),)],
    atol=1e-2,
    rtol=1e-3,
)
outcomes["amax_023"] = verify_case(
    "amax_023",
    lambda x: x.amax(dim=(0, 2, 3)),
    [(torch.randn(2, 16, 8, 12, device="cuda"),)],
    exact=True,
)
outcomes["amin_int32_02"] = verify_case(
    "amin_int32_02",
    lambda x: x.amin(dim=(0, 2)),
    [(torch.randint(-1000, 1000, (4, 12, 15), device="cuda", dtype=torch.int32),)],
    exact=True,
)
outcomes["sum_int64_023"] = verify_case(
    "sum_int64_023",
    lambda x: x.sum(dim=(0, 2, 3)),
    [(torch.randint(-50, 50, (3, 12, 7, 5), device="cuda", dtype=torch.int32),)],
    exact=True,
)
outcomes["any_all_bool_023"] = verify_case(
    "any_all_bool_023",
    lambda x: (x.any(dim=(0, 2, 3)), x.all(dim=(0, 2, 3))),
    [(torch.randint(0, 2, (2, 16, 5, 7), device="cuda", dtype=torch.bool),)],
    exact=True,
)
outcomes["var_mean_023"] = verify_case(
    "var_mean_023",
    lambda x: torch.var_mean(x, dim=(0, 2, 3)),
    [(torch.randn(2, 16, 8, 12, device="cuda"),)],
    atol=1e-3,
    rtol=1e-3,
)
outcomes["prod_f64_02"] = verify_case(
    "prod_f64_02",
    lambda x: (x.transpose(0, 1) * 0.01 + 1.0).prod(),
    [(torch.randn(4, 8, 16, device="cuda", dtype=torch.float64),)],
    atol=1e-10,
    rtol=1e-10,
)

# 7. Split long multi-dim reductions (> 65536 elements, including ragged non-power-of-two).
outcomes["split_sum_023"] = verify_case(
    "split_sum_023",
    lambda x: x.sum(dim=(0, 2, 3)),
    [(torch.randn(2, 4, 256, 256, device="cuda"),)],
    atol=5e-2,
    rtol=1e-3,
)
outcomes["split_ragged_amax_023"] = verify_case(
    "split_ragged_amax_023",
    lambda x: x.amax(dim=(0, 2, 3)),
    [(torch.randn(3, 4, 127, 131, device="cuda"),)],
    exact=True,
)

print(json.dumps({
    "outcomes": outcomes,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
        env={"CUBECL_TORCH_TRACE": "1"},
    )
    for name, info in result["outcomes"].items():
        assert all(info["ok"]), f"{name} numerical mismatch: {info}"
        assert info["compiled"] > 0, f"{name} compiled 0 kernels"
        assert info["red_plans"], f"{name} emitted no schema-3 reduction kernel"
        assert info["bridge_launches"] == 0, f"{name} used CubeK bridge in Stage 1"
        for strat, width in info["red_plans"]:
            assert (
                strat in ("shared_tree_reduction_baseline", "plane_shared")
                and width == 1
            ), f"{name} did not run native scalar baseline: {(strat, width)}"
    assert result["gil"] is False
    assert result["triton_loaded"] is False


@NEEDS_CUDA
def test_stage1_multidim_arg_reduction_logical_index_preservation(cache_dir):
    """4z8.7 F02: Multi-dim argmax/argmin preserve row-major logical indices on transposed/permuted inputs."""
    result = run_python(
        """
import functools
import sys
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import kernels

strict_scalar = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="strict"
)

def check_arg(name, fn, tensor):
    torch._dynamo.reset()
    before = kernels.COMPILER_INVOCATIONS
    compiled = torch.compile(fn, backend=strict_scalar)
    got = compiled(tensor)
    ref = fn(tensor)
    return {
        "got": int(got.item()),
        "ref": int(ref.item()),
        "equal": bool(torch.equal(got, ref)),
        "compiled": kernels.COMPILER_INVOCATIONS - before,
    }

outcomes = {}

# 1. Transposed (0, 2) tensor where logical order [7, 5, 3] and physical order [3, 5, 7] disagree!
#    Place tied maxima at t[0, 0, 2] (logical idx 2, physical offset 70) and
#    t[1, 0, 0] (logical idx 15, physical offset 1).
#    Physical-order traversal would WRONGLY return 1; logical row-major order MUST return 2!
base_tie = torch.zeros(3, 5, 7, device="cuda", dtype=torch.float32)
base_tie[2, 0, 0] = 99.0  # -> t[0, 0, 2], logical index 2
base_tie[0, 0, 1] = 99.0  # -> t[1, 0, 0], logical index 15
outcomes["transpose02_tie_argmax"] = check_arg(
    "transpose02_tie_argmax", lambda a: a.transpose(0, 2).argmax(), base_tie
)
assert outcomes["transpose02_tie_argmax"]["ref"] == 2

# Same setup for argmin with negative ties.
base_min = torch.zeros(3, 5, 7, device="cuda", dtype=torch.float32)
base_min[2, 0, 0] = -42.0  # logical index 2
base_min[0, 0, 1] = -42.0  # logical index 15
outcomes["transpose02_tie_argmin"] = check_arg(
    "transpose02_tie_argmin", lambda a: a.transpose(0, 2).argmin(), base_min
)
assert outcomes["transpose02_tie_argmin"]["ref"] == 2

# 2. Permuted (2, 0, 1) tensor with distinct NaNs at differing logical vs physical positions.
#    base shape (3, 5, 7) -> p = base.permute(2, 0, 1) has shape (7, 3, 5).
#    p[0, 2, 0] = base[2, 0, 0] (logical idx 10, physical offset 70)
#    p[1, 0, 0] = base[0, 0, 1] (logical idx 15, physical offset 1)
#    Lowest logical NaN is 10 (physical order would wrongly return 1!).
base_nan = torch.randn(3, 5, 7, device="cuda", dtype=torch.float32)
base_nan[2, 0, 0] = float("nan")
base_nan[0, 0, 1] = float("nan")
outcomes["permute201_nan_argmax"] = check_arg(
    "permute201_nan_argmax", lambda a: a.permute(2, 0, 1).argmax(), base_nan
)
assert outcomes["permute201_nan_argmax"]["ref"] == 10
outcomes["permute201_nan_argmin"] = check_arg(
    "permute201_nan_argmin", lambda a: a.permute(2, 0, 1).argmin(), base_nan
)
assert outcomes["permute201_nan_argmin"]["ref"] == 10

# 3. Signed zeros [-0.0, +0.0] tie on transposed (1, 2) tensor + int32 ties.
base_zero = torch.full((3, 5, 7), -1.0, device="cuda", dtype=torch.float32)
base_zero[0, 3, 0] = -0.0  # -> t = transpose(1, 2) shape (3, 7, 5): t[0, 0, 3], logical idx 3
base_zero[0, 0, 1] = +0.0  # -> t[0, 1, 0], logical idx 5 (physical offset 1 < 21!)
outcomes["transpose12_negzero_argmax"] = check_arg(
    "transpose12_negzero_argmax", lambda a: a.transpose(1, 2).argmax(), base_zero
)
assert outcomes["transpose12_negzero_argmax"]["ref"] == 3

base_i32 = torch.zeros(3, 5, 7, device="cuda", dtype=torch.int32)
base_i32[2, 0, 0] = 77  # t[0, 0, 2], logical idx 2
base_i32[0, 0, 1] = 77  # t[1, 0, 0], logical idx 15
outcomes["transpose02_i32_argmax"] = check_arg(
    "transpose02_i32_argmax", lambda a: a.transpose(0, 2).argmax(), base_i32
)
assert outcomes["transpose02_i32_argmax"]["ref"] == 2

# 4. Contiguous multi-dim argmax/argmin.
base_contig = torch.randn(4, 6, 8, device="cuda")
outcomes["contig_argmax"] = check_arg(
    "contig_argmax", lambda a: a.argmax(), base_contig
)

# 5. Indexed extent limit (> 1_048_576) and 2-tuple logical-index arg* still refused cleanly.
from cubecl_torch.inductor import admission
tuple_refused = all(
    not admission.reduction_supported(
        torch.int64 if rt in admission.ARG_INDEX_REDUCTIONS else torch.float32,
        torch.float32,
        rt,
        [torch.float32, torch.int64],
    )
    for rt in admission.ARG_REDUCTIONS
)

torch._dynamo.reset()
extent_refused = False
try:
    x_big = torch.zeros(16, 256, 257, device="cuda")  # 1_052_672 > 1_048_576
    torch.compile(lambda a: a.argmax(), backend=strict_scalar)(x_big)
except Exception as exc:
    cur = exc
    while cur is not None and not isinstance(cur, UnsupportedCubeCL):
        cur = getattr(cur, "inner_exception", None) or cur.__cause__
    extent_refused = isinstance(cur, UnsupportedCubeCL) and "1048576" in str(cur)

print(json.dumps({
    "outcomes": outcomes,
    "tuple_refused": tuple_refused,
    "extent_refused": extent_refused,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    for name, info in result["outcomes"].items():
        assert info["equal"] is True, f"{name} mismatch: {info}"
        assert info["compiled"] > 0, f"{name} compiled 0 kernels"
    assert result["tuple_refused"] is True
    assert result["extent_refused"] is True
    assert result["gil"] is False
    assert result["triton_loaded"] is False


@NEEDS_CUDA
def test_stage1_dynamic_groupnorm_strict_and_graceful_zero_fallback(cache_dir):
    """4z8.7 Stage 1: Dynamic GroupNorm fwd+bwd (N>=1, non-square) compiles strictly & gracefully with 0 fallbacks."""
    result = run_python(
        """
import functools
import sys
import torch.nn.functional as F
from cubecl_torch.inductor import kernels
from cubecl_torch.inductor.fallback import FallbackRecorder

strict_scalar = functools.partial(
    ci.compile_backend, tuning="baseline", fallback="strict"
)

# 1. Dynamic GroupNorm forward + backward strictly across N>=1, dynamic C, and non-square (H, W).
torch._dynamo.reset()
before = kernels.COMPILER_INVOCATIONS
def gn_fn(x, w, b):
    return F.group_norm(x, 8, w, b).relu()

compiled_gn = torch.compile(gn_fn, backend=strict_scalar, dynamic=True)
strict_matches = []
for sh in ((1, 32, 8, 12), (2, 64, 13, 9), (3, 32, 7, 11), (2, 16, 5, 5)):
    torch.manual_seed(sum(sh))
    x = torch.randn(sh, device="cuda", requires_grad=True)
    w = torch.randn(sh[1], device="cuda", requires_grad=True)
    b = torch.randn(sh[1], device="cuda", requires_grad=True)
    xr, wr, br = (t.detach().clone().requires_grad_(True) for t in (x, w, b))
    y = compiled_gn(x, w, b)
    yr = gn_fn(xr, wr, br)
    torch.manual_seed(sum(sh) + 99)
    gw = torch.randn_like(yr)
    (y * gw).sum().backward()
    (yr * gw).sum().backward()
    strict_matches.append(
        bool(
            torch.allclose(y, yr, atol=1e-3, rtol=1e-3)
            and torch.allclose(x.grad, xr.grad, atol=1e-3, rtol=1e-3)
            and torch.allclose(w.grad, wr.grad, atol=1e-3, rtol=1e-3)
            and torch.allclose(b.grad, br.grad, atol=1e-3, rtol=1e-3)
        )
    )
strict_compiled = kernels.COMPILER_INVOCATIONS - before

# C < groups still triggers guard failure / error cleanly.
invalid_raised = None
try:
    compiled_gn(
        torch.randn(2, 4, 8, 8, device="cuda"),
        torch.randn(4, device="cuda"),
        torch.randn(4, device="cuda"),
    )
except (RuntimeError, ValueError) as exc:
    invalid_raised = type(exc).__name__

# 2. Graceful mode compiles GroupNorm, BatchNorm, LayerNorm(H, W), and Conv2d bwd with 0 fallbacks.
graceful_fallbacks = {}
for name, fn, sample in (
    (
        "group_norm",
        lambda x, w, b: F.group_norm(x, 8, w, b).relu(),
        (
            torch.randn(2, 32, 9, 13, device="cuda", requires_grad=True),
            torch.randn(32, device="cuda", requires_grad=True),
            torch.randn(32, device="cuda", requires_grad=True),
        ),
    ),
    (
        "batch_norm",
        lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True),
        (
            torch.randn(2, 16, 9, 11, device="cuda", requires_grad=True),
            torch.randn(16, device="cuda", requires_grad=True),
            torch.randn(16, device="cuda", requires_grad=True),
        ),
    ),
    (
        "layer_norm_hw",
        lambda x: F.layer_norm(x, (x.shape[2], x.shape[3])),
        (torch.randn(2, 8, 9, 11, device="cuda", requires_grad=True),),
    ),
):
    torch._dynamo.reset()
    rec = FallbackRecorder()
    graceful = functools.partial(
        ci.compile_backend, tuning="baseline", fallback="graceful", provenance=rec
    )
    y = torch.compile(fn, backend=graceful, dynamic=True)(*sample)
    (y * torch.randn_like(y)).sum().backward()
    graceful_fallbacks[name] = [
        (e.category, e.reason)
        for e in rec.accepted_events()
        if e.category in ("node_fallback", "inner_graph_fallback", "region_fallback")
    ]

print(json.dumps({
    "strict_matches": strict_matches,
    "strict_compiled": strict_compiled,
    "invalid_raised": invalid_raised,
    "graceful_fallbacks": graceful_fallbacks,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    assert result["strict_matches"] == [True, True, True, True]
    assert result["strict_compiled"] > 0
    assert result["invalid_raised"] in (
        "RuntimeError",
        "TorchRuntimeError",
        "ValueError",
    )
    for name, fbs in result["graceful_fallbacks"].items():
        assert fbs == [], f"graceful {name} had unexpected fallbacks: {fbs}"
    assert result["gil"] is False
    assert result["triton_loaded"] is False


def test_stage2_python_multi_segment_layout_and_domain_validation():
    """4z8.7 Stage 2 CPU unit checks: multi-segment layout agreement, overlap, and domain validation."""
    from cubecl_torch.inductor.operand_layout import composed_operand_layout
    from cubecl_torch.runtime.validation import validate_composed_domain

    sdxl = {
        "outer": {"dims": [320], "strides": [4096]},
        "reduction": {"dims": [2, 4096], "strides": [1310720, 1]},
        "offset": 0,
    }
    agreed, reason = composed_operand_layout(
        [sdxl], [], expected_outer=320, expected_reduction=8192
    )
    assert reason is None
    assert agreed == {
        "outer": {"dims": [320], "strides": [4096]},
        "reduction": {"dims": [2, 4096], "strides": [1310720, 1]},
    }

    # Overlapping multi-segment layout rejected.
    overlap = {
        "outer": {"dims": [320], "strides": [4096]},
        "reduction": {"dims": [2, 4096], "strides": [2048, 1]},
        "offset": 0,
    }
    _, reason = composed_operand_layout(
        [overlap], [], expected_outer=320, expected_reduction=8192
    )
    assert reason is not None and "overlap" in reason

    # Reduction extent product mismatch rejected.
    _, reason = composed_operand_layout(
        [sdxl], [], expected_outer=320, expected_reduction=4096
    )
    assert reason is not None and "disagrees" in reason

    sem = {
        "outer": {"op": "constant", "value": 320},
        "reduction_extent": {"op": "constant", "value": 8192},
    }
    assert validate_composed_domain(sem, agreed, ()) is None

    # Trailing singleton axis does not mask stride-1 innermost active segment.
    trail_one = {
        "outer": {"dims": [320], "strides": [4096]},
        "reduction": {"dims": [2, 4096, 1], "strides": [1310720, 1, 999]},
    }
    assert validate_composed_domain(sem, trail_one, ()) is None

    # Non-contiguous innermost reduction stride refused cleanly.
    bad_stride = {
        "outer": {"dims": [320], "strides": [1]},
        "reduction": {"dims": [2, 4096], "strides": [2621440, 320]},
    }
    err = validate_composed_domain(sem, bad_stride, ())
    assert err is not None and "non-contiguous" in err


@NEEDS_CUDA
def test_stage2_composed_reduce_multi_segment_vectorization_and_controls(cache_dir):
    """4z8.7 Stage 2 GPU: COMPOSED_REDUCE multi-segment selection, strict width caps, and dynamic transitions."""
    result = run_python(
        """
import functools
import json
import sys
import torch.nn.functional as F
from cubecl_torch.inductor import bridged
from cubecl_torch.runtime import bridge

strict_default = functools.partial(ci.compile_backend, fallback="strict")

def run_and_check(fn, sample, *, dynamic=False, bwd=False, atol=1e-2, rtol=1e-3):
    torch._dynamo.reset()
    bridge_before = bridge.launch_count()
    composed_info = []
    orig_composed_init = bridged.ComposedKernel.__init__
    def spy_composed(self, semantic, plan, layouts, contract, numerics):
        orig_composed_init(self, semantic, plan, layouts, contract, numerics)
        lane_count = None
        if self._static_layout is not None:
            cand_info = bridge.composed_reduce_candidates(
                self._device_index, semantic, self._static_layout
            )
            sel = cand_info.get("cubek_selected")
            entry = next(
                (c for c in cand_info["candidates"] if c["name"] == sel), None
            )
            lane_count = entry["lane_count"] if entry else None
        composed_info.append(
            {"strategy": plan.strategy, "candidate": plan.candidate, "lane_count": lane_count}
        )
    bridged.ComposedKernel.__init__ = spy_composed
    try:
        compiled = torch.compile(fn, backend=strict_default, dynamic=dynamic)
        if bwd:
            args = tuple(
                t.detach().clone().requires_grad_(t.is_floating_point()) for t in sample
            )
            refs = tuple(
                t.detach().clone().requires_grad_(t.is_floating_point()) for t in sample
            )
        else:
            args = sample
            refs = sample
        y = compiled(*args)
        y_ref = fn(*refs)
        ys = y if isinstance(y, tuple) else (y,)
        y_refs = y_ref if isinstance(y_ref, tuple) else (y_ref,)
        ok = all(
            torch.allclose(a, b, atol=atol, rtol=rtol)
            for a, b in zip(ys, y_refs, strict=True)
        )
        if bwd:
            torch.manual_seed(123)
            loss = sum((a * torch.randn_like(a)).sum() for a in ys if a.requires_grad)
            torch.manual_seed(123)
            loss_ref = sum((b * torch.randn_like(b)).sum() for b in y_refs if b.requires_grad)
            loss.backward()
            loss_ref.backward()
            for a, b in zip(args, refs, strict=True):
                if a.requires_grad:
                    ok = ok and bool(torch.allclose(a.grad, b.grad, atol=atol, rtol=rtol))
    finally:
        bridged.ComposedKernel.__init__ = orig_composed_init
    return {
        "ok": bool(ok),
        "bridge_launches": bridge.launch_count() - bridge_before,
        "composed": composed_info,
    }

torch.manual_seed(7)
out = {}

# 1. SDXL Downsample2D bias grad (2, 320, 64, 64) in f32, bf16, fp16 -> COMPOSED_REDUCE.
for tag, dtype, atol, rtol in (
    ("sdxl_f32", torch.float32, 1e-2, 1e-3),
    ("sdxl_bf16", torch.bfloat16, 2.0, 2e-2),
    ("sdxl_fp16", torch.float16, 1.0, 2e-2),
):
    x = torch.randn(2, 320, 64, 64, device="cuda", dtype=dtype)
    out[tag] = run_and_check(lambda a: a.sum(dim=(0, 2, 3)), (x,), atol=atol, rtol=rtol)

# 2. Fused prologue + epilogue & dual-scope centering over multi-segment (0, 2, 3).
x = torch.randn(2, 64, 16, 16, device="cuda")
y = torch.randn(2, 64, 16, 16, device="cuda")
b = torch.randn(64, device="cuda")
out["fused_epilogue_023"] = run_and_check(
    lambda a, w, bias: (a * w).sum(dim=(0, 2, 3)) * 0.5 + bias,
    (x, y, b),
    atol=1e-3,
    rtol=1e-3,
)
out["dual_scope_center_023"] = run_and_check(
    lambda a: a - a.mean(dim=(0, 2, 3), keepdim=True),
    (x,),
    atol=1e-3,
    rtol=1e-3,
)

# 3. Dynamic GroupNorm fwd+bwd & LayerNorm(H, W) fwd+bwd on default COMPOSED_REDUCE path.
out["group_norm_bwd"] = run_and_check(
    lambda a, w, bias: F.group_norm(a, 8, w, bias).relu(),
    (
        torch.randn(2, 32, 12, 16, device="cuda"),
        torch.randn(32, device="cuda"),
        torch.randn(32, device="cuda"),
    ),
    dynamic=True,
    bwd=True,
    atol=1e-3,
    rtol=1e-3,
)
out["layer_norm_hw_bwd"] = run_and_check(
    lambda a: F.layer_norm(a, (a.shape[2], a.shape[3])),
    (torch.randn(2, 8, 12, 16, device="cuda"),),
    dynamic=True,
    bwd=True,
    atol=1e-3,
    rtol=1e-3,
)

# 4. Negative boundary/stride controls with poison sentinels in stride gaps!
#    (a) [2, 6] / [100, 1] (total extent 12 divisible by 4, inner segment 6 -> lane_count == 2).
storage_2_6 = torch.full((256,), 1e9, device="cuda", dtype=torch.float32)
view_2_6 = storage_2_6.as_strided((16, 2, 6), (6, 100, 1))
view_2_6.copy_(torch.randn(16, 2, 6, device="cuda"))
out["neg_2_6_stride100"] = run_and_check(
    lambda a: a.sum(dim=(1, 2)), (view_2_6,), atol=1e-4, rtol=1e-4
)

#    (b) [2, 4] / [6, 1] (inner segment 4 divisible by 4, segment stride 6 -> lane_count == 2).
storage_2_4 = torch.full((256,), 1e9, device="cuda", dtype=torch.float32)
view_2_4 = storage_2_4.as_strided((10, 2, 4), (12, 6, 1))
view_2_4.copy_(torch.randn(10, 2, 4, device="cuda"))
out["neg_2_4_stride6"] = run_and_check(
    lambda a: a.sum(dim=(1, 2)), (view_2_4,), atol=1e-4, rtol=1e-4
)

#    (c) Odd inner segment [3, 5] -> lane_count == 1 (scalar).
x_3_5 = torch.randn(3, 8, 5, device="cuda")
out["neg_3_5_odd"] = run_and_check(
    lambda a: a.sum(dim=(0, 2)), (x_3_5,), atol=1e-4, rtol=1e-4
)

#    (d) Misaligned pointer slice (+1 f32 element = 4B aligned, not 16B aligned).
base_mis = torch.randn(2 * 16 * 16 + 1, device="cuda")
x_mis = base_mis[1:].view(2, 16, 4, 4)
out["neg_misaligned_slice"] = run_and_check(
    lambda a: a.sum(dim=(0, 2, 3)), (x_mis,), atol=1e-4, rtol=1e-4
)

#    (e) Secondary outer-broadcast buffer beside multi-segment primary (lane_count == 4);
#        note `.reshape(1, 8)` may materialize contiguous storage in PyTorch, so true
#        gapped `SegmentedVector { width: 2 }` load+store inside `lane_count == 4` with
#        poison-gap canaries is directly qualified in Rust bridge GPU test
#        `gpu_segmented_vector_width2_inside_lane4_poison_gap_load_and_store`.
sec_storage = torch.full((64,), 1e9, device="cuda", dtype=torch.float32)
sec_view = sec_storage.as_strided((4, 2), (10, 1))
sec_view.copy_(torch.randn(4, 2, device="cuda"))
prim = torch.randn(2, 16, 4, device="cuda")
out["neg_secondary_per_lt_lanes"] = run_and_check(
    lambda a, b_sec: (a.permute(1, 0, 2).reshape(16, 8) + b_sec.reshape(1, 8)).sum(dim=1),
    (prim, sec_view),
    atol=1e-4,
    rtol=1e-4,
)

#    (f) SegmentedVector store & load on agreed multi-segment [2, 6] / [96, 1] dual-scope centering
#        (total extent 12 divisible by 4, inner segment 6 -> lane_count == 2 on both loads and stores).
x_2_6_store = torch.randn(2, 16, 6, device="cuda")
out["neg_2_6_segmented_store"] = run_and_check(
    lambda a: a - a.mean(dim=(0, 2), keepdim=True),
    (x_2_6_store,),
    atol=1e-4,
    rtol=1e-4,
)

# 5. Dynamic equal-extent segment transitions ([3, 4] -> [2, 6] -> [4, 3] -> [3, 4] -> [2, 6],
#    all total reduction extent 12!) spying on live resolved lane_count per shape!
torch._dynamo.reset()
bridge_before = bridge.launch_count()
dyn_lane_counts = []
dyn_composed = []
orig_resolve = bridged.ComposedKernel._resolve_candidate_fast
def spy_resolve(self, device, resolved_layout, lay_json, packed, *, lay_bytes=None):
    cname, cbytes = orig_resolve(
        self, device, resolved_layout, lay_json, packed, lay_bytes=lay_bytes
    )
    cand_info = bridge.composed_reduce_candidates(
        device, self._semantic, resolved_layout, scalars=packed
    )
    entry = next((c for c in cand_info["candidates"] if c["name"] == cname), None)
    dyn_lane_counts.append(entry["lane_count"] if entry else None)
    dyn_composed.append({"strategy": "composed_reduce", "candidate": cname})
    return cname, cbytes
bridged.ComposedKernel._resolve_candidate_fast = spy_resolve
try:
    compiled_dyn = torch.compile(lambda a: a.sum(dim=(0, 2, 3)), backend=strict_default, dynamic=True)
    dyn_matches = []
    for sh in ((3, 16, 1, 4), (2, 16, 2, 3), (4, 16, 1, 3), (3, 16, 2, 2), (2, 16, 2, 3)):
        t = torch.randn(sh, device="cuda")
        got = compiled_dyn(t)
        ref = t.sum(dim=(0, 2, 3))
        dyn_matches.append(bool(torch.allclose(got, ref, atol=1e-4, rtol=1e-4)))
finally:
    bridged.ComposedKernel._resolve_candidate_fast = orig_resolve
out["dyn_equal_extent_transitions"] = {
    "ok": all(dyn_matches),
    "matches": dyn_matches,
    "lane_counts": dyn_lane_counts,
    "bridge_launches": bridge.launch_count() - bridge_before,
    "composed": dyn_composed,
}

# 6. Strided column multi-dim reductions:
#    (a) contiguous dim=(0, 1) -> refuses COMPOSED_REDUCE (uses FUSED_REDUCE strided columns).
#    (b) non-contiguous strided-innermost dim=(0, 2) on (3, 7, 16, 9) -> refuses both COMPOSED & FUSED (native).
x_col = torch.randn(3, 16, 7, 9, device="cuda")
out["strided_col_01"] = run_and_check(
    lambda a: a.sum(dim=(0, 1)), (x_col,), atol=1e-4, rtol=1e-4
)
x_col_multi = torch.randn(3, 7, 16, 9, device="cuda")
out["strided_multidim_02_native"] = run_and_check(
    lambda a: a.sum(dim=(0, 2)), (x_col_multi,), atol=1e-4, rtol=1e-4
)

print(json.dumps({
    "out": out,
    "gil": sys._is_gil_enabled(),
    "triton_loaded": "triton" in sys.modules,
}))
""",
        cache_dir,
    )
    out = result["out"]
    for name, info in out.items():
        assert info["ok"] is True, f"{name} mismatch: {info}"
    # Verify COMPOSED_REDUCE actually handled aligned multi-segment & dynamic workloads.
    for composed_name in (
        "sdxl_f32",
        "sdxl_bf16",
        "sdxl_fp16",
        "fused_epilogue_023",
        "dual_scope_center_023",
        "group_norm_bwd",
        "layer_norm_hw_bwd",
        "neg_2_6_stride100",
        "neg_2_4_stride6",
        "neg_3_5_odd",
        "neg_misaligned_slice",
        "neg_secondary_per_lt_lanes",
        "neg_2_6_segmented_store",
        "dyn_equal_extent_transitions",
    ):
        assert out[composed_name]["bridge_launches"] > 0, (
            f"{composed_name} did not run via COMPOSED_REDUCE: {out[composed_name]}"
        )
        assert out[composed_name]["composed"], (
            f"{composed_name} did not instantiate ComposedKernel: {out[composed_name]}"
        )
    # Exact proven vector widths on SDXL and negative boundary/stride controls.
    assert out["sdxl_f32"]["composed"][0]["lane_count"] == 4
    assert out["sdxl_bf16"]["composed"][0]["lane_count"] == 8
    assert out["sdxl_fp16"]["composed"][0]["lane_count"] == 8
    assert out["neg_2_6_stride100"]["composed"][0]["lane_count"] == 2
    assert out["neg_2_4_stride6"]["composed"][0]["lane_count"] == 2
    assert out["neg_3_5_odd"]["composed"][0]["lane_count"] == 1
    assert out["neg_secondary_per_lt_lanes"]["composed"][0]["lane_count"] == 4
    assert out["neg_2_6_segmented_store"]["composed"][0]["lane_count"] == 2
    # Dynamic equal-extent transitions resolve exact lane counts 4 -> 2 -> 1 (then cache-hit 4 & 2).
    assert out["dyn_equal_extent_transitions"]["lane_counts"][:3] == [4, 2, 1]
    # Strided innermost reductions never select COMPOSED_REDUCE; multi-segment strided stays native.
    assert out["strided_col_01"]["composed"] == []
    assert out["strided_multidim_02_native"]["composed"] == []
    assert out["strided_multidim_02_native"]["bridge_launches"] == 0
    assert result["gil"] is False
    assert result["triton_loaded"] is False


@NEEDS_CUDA
@pytest.mark.skipif(
    not TRITON_PYTHON.exists(), reason="pinned Triton reference venv not installed"
)
def test_stage3_triton_differential_parity(cache_dir, tmp_path):
    """4z8.7 Stage 3: Differential parity against pinned Inductor+Triton on default COMPOSED_REDUCE."""
    triton_out = tmp_path / "triton_ref.pt"
    cubecl_out = tmp_path / "cubecl_out.pt"

    workload = """
import torch
import torch.nn.functional as F

def run_all(compile_fn):
    results = {}

    # 1. SDXL Downsample2D Conv2d bias gradients in f32 and bf16.
    for sh in ((2, 320, 64, 64), (2, 640, 32, 32), (2, 1280, 16, 16)):
        for dtag, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
            name = f"sdxl_bias_{sh[1]}x{sh[2]}_{dtag}"
            torch._dynamo.reset()
            compiled = compile_fn(lambda x: x.sum(dim=(0, 2, 3)), False)
            torch.manual_seed(100 + sh[1] + (1 if dtype == torch.bfloat16 else 0))
            x = torch.randn(sh, device="cuda", dtype=dtype)
            y = compiled(x)
            results[name] = (y.detach().cpu(), None)

    # 2. Dynamic GroupNorm fwd+bwd across N > 1 and non-square spatial sizes.
    torch._dynamo.reset()
    compiled_gn = compile_fn(
        lambda x, w, b: F.group_norm(x, 8, w, b).relu(), True
    )
    for idx, sh in enumerate(((2, 32, 13, 9), (3, 64, 7, 11))):
        torch.manual_seed(200 + idx)
        x = torch.randn(sh, device="cuda", requires_grad=True)
        w = torch.randn(sh[1], device="cuda", requires_grad=True)
        b = torch.randn(sh[1], device="cuda", requires_grad=True)
        y = compiled_gn(x, w, b)
        torch.manual_seed(300 + idx)
        (y * torch.randn_like(y)).sum().backward()
        results[f"group_norm_dyn_{idx}"] = (
            y.detach().cpu(),
            (x.grad.detach().cpu(), w.grad.detach().cpu(), b.grad.detach().cpu()),
        )

    # 3. BatchNorm2d training fwd+bwd.
    torch._dynamo.reset()
    compiled_bn = compile_fn(
        lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True), False
    )
    torch.manual_seed(400)
    xb = torch.randn(2, 64, 16, 12, device="cuda", requires_grad=True)
    wb = torch.randn(64, device="cuda", requires_grad=True)
    bb = torch.randn(64, device="cuda", requires_grad=True)
    yb = compiled_bn(xb, wb, bb)
    torch.manual_seed(401)
    (yb * torch.randn_like(yb)).sum().backward()
    results["batch_norm_train"] = (
        yb.detach().cpu(),
        (xb.grad.detach().cpu(), wb.grad.detach().cpu(), bb.grad.detach().cpu()),
    )

    # 4. Contiguous multi-axis LayerNorm(H, W) fwd+bwd.
    torch._dynamo.reset()
    compiled_ln = compile_fn(
        lambda x: F.layer_norm(x, (x.shape[2], x.shape[3])), False
    )
    torch.manual_seed(500)
    xl = torch.randn(2, 32, 16, 12, device="cuda", requires_grad=True)
    yl = compiled_ln(xl)
    torch.manual_seed(501)
    (yl * torch.randn_like(yl)).sum().backward()
    results["layer_norm_hw"] = (yl.detach().cpu(), (xl.grad.detach().cpu(),))

    # 5. Held-out odd/ragged non-contiguous sum + transposed argmax/argmin with ties.
    torch._dynamo.reset()
    compiled_odd = compile_fn(lambda x: x.sum(dim=(0, 2, 3)), False)
    torch.manual_seed(600)
    xo = torch.randn(3, 17, 7, 11, device="cuda")
    results["odd_ragged_023"] = (compiled_odd(xo).detach().cpu(), None)

    torch._dynamo.reset()
    compiled_arg = compile_fn(
        lambda a: (a.transpose(0, 2).argmax(), a.transpose(0, 2).argmin()), False
    )
    base_arg = torch.zeros(3, 5, 7, device="cuda", dtype=torch.float32)
    base_arg[2, 0, 0] = 99.0
    base_arg[0, 0, 1] = 99.0
    base_arg[1, 2, 0] = -42.0
    base_arg[0, 2, 3] = -42.0
    am, an = compiled_arg(base_arg)
    results["transposed_arg_ties"] = ((am.cpu(), an.cpu()), None)

    return results
"""
    triton_script = (
        workload
        + f"""
out = run_all(lambda fn, dyn: torch.compile(fn, backend="inductor", dynamic=dyn))
torch.save(out, {str(triton_out)!r})
print(json.dumps({{"done": True}}))
"""
    )
    proc = subprocess.run(
        [str(TRITON_PYTHON), "-c", "import json\n" + triton_script],
        cwd=REPO,
        env={k: v for k, v in os.environ.items() if k != "PYTHON_GIL"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Triton ref failed:\n{proc.stderr[-3000:]}"

    cubecl_script = (
        "import functools\nimport sys\n"
        + workload
        + f"""
strict = functools.partial(ci.compile_backend, fallback="strict")
out = run_all(lambda fn, dyn: torch.compile(fn, backend=strict, dynamic=dyn))
torch.save(out, {str(cubecl_out)!r})
print(json.dumps({{"gil": sys._is_gil_enabled(), "triton_loaded": "triton" in sys.modules}}))
"""
    )
    res = run_python(cubecl_script, cache_dir)
    assert res["gil"] is False
    assert res["triton_loaded"] is False

    ref = torch.load(triton_out, weights_only=False)
    got = torch.load(cubecl_out, weights_only=False)
    assert set(ref) == set(got)
    for name in sorted(ref):
        r_y, r_g = ref[name]
        g_y, g_g = got[name]
        if name == "transposed_arg_ties":
            assert torch.equal(g_y[0], r_y[0]) and torch.equal(g_y[1], r_y[1]), (
                f"{name}: got={g_y} ref={r_y}"
            )
            continue
        if name.endswith("_bf16"):
            # bf16 output rounds f32 accumulator (sum over 8192/2048/512 elems -> 1-2 bf16 ULP).
            assert torch.allclose(g_y, r_y, atol=1.0, rtol=2e-2), (
                f"{name} max_diff={(g_y - r_y).abs().max().item()}"
            )
        else:
            assert torch.allclose(g_y, r_y, atol=1e-4, rtol=1e-4), (
                f"{name} fwd max_diff={(g_y - r_y).abs().max().item()}"
            )
        if r_g is not None:
            for gi, (ga, ra) in enumerate(zip(g_g, r_g, strict=True)):
                assert torch.allclose(ga, ra, atol=1e-4, rtol=1e-4), (
                    f"{name} grad[{gi}] max_diff={(ga - ra).abs().max().item()}"
                )
