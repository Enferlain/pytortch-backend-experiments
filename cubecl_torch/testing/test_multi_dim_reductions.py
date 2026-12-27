"""Stage 1 native-scalar (and later Stage 2/3) tests for multi-dim-reductions (4z8.7)."""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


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
