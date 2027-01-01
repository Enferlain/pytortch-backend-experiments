"""End-to-end Inductor tests for CubeCL matmul templates, fused epilogues,
zero-extent semantics, deferred selection, max-autotune, CUDA graphs, and
free-threaded multi-stream concurrency (OpenSpec 4x9.14 Checkpoint 2).

Each test executes in an isolated subprocess via ``run_python`` so the pinned
Inductor overlay installs cleanly before ``torch._inductor`` is imported,
matching ``test_cuda_graph_capture.py`` and ``test_inductor_overlay.py`` across
arbitrary ``pytest -n 4`` worker collection orders.
"""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_HELPER_PRELUDE = """
import concurrent.futures
import json
import sys
import torch
import torch.nn.functional as F
import cubecl_torch.inductor as ci
from cubecl_torch.compiler.errors import UnsupportedPolicyContract

ci.install()

from torch._inductor import config as inductor_config
from cubecl_torch.inductor import compile_backend, configure_backend
from cubecl_torch.inductor.fallback import FallbackRecorder
from cubecl_torch.inductor.matmul_runtime import (
    _AUTOTUNE_BENCH_CACHE,
    _FUSED_HANDLE_CACHE,
    _STANDALONE_HANDLE_CACHE,
    clear_matmul_caches,
)
from cubecl_torch.inductor.templates import force_cubecl_matmul_template

def _device():
    for idx in range(torch.cuda.device_count()):
        if "3080" in torch.cuda.get_device_name(idx):
            return torch.device("cuda", idx)
    return torch.device("cuda", 0)

def _tol(dtype, tf32=False):
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    if dtype == torch.float16:
        return 5e-3, 5e-3
    if tf32:
        return 5e-3, 5e-3
    return 1e-4, 1e-4
"""


@pytest.mark.parametrize(
    ("dtype_name", "tf32"),
    [
        ("float16", False),
        ("bfloat16", False),
        ("float32", False),
        ("float32", True),
    ],
)
def test_matmul_all_four_ops_and_precision_modes(tmp_path, dtype_name, tf32):
    code = f"""
dtype = getattr(torch, {dtype_name!r})
tf32 = {tf32!r}
dev = _device()
torch._dynamo.reset()
prev_tf32 = torch.backends.cuda.matmul.allow_tf32
torch.backends.cuda.matmul.allow_tf32 = tf32
try:
    torch.manual_seed(10)
    a = torch.randn(64, 128, device=dev, dtype=dtype) * 0.1
    b = torch.randn(128, 96, device=dev, dtype=dtype) * 0.1
    b_t = torch.randn(96, 128, device=dev, dtype=dtype).t() * 0.1
    bias_1d = torch.randn(96, device=dev, dtype=dtype) * 0.1
    bias_2d = torch.randn(64, 96, device=dev, dtype=dtype) * 0.1
    res = torch.randn(64, 96, device=dev, dtype=dtype) * 0.1
    atol, rtol = _tol(dtype, tf32=tf32)

    def fn_mm(x, y):
        return torch.mm(x, y)

    def fn_addmm_1d(bi, x, y, r):
        return F.silu(torch.addmm(bi, x, y, beta=1.25, alpha=0.75)) + r

    def fn_addmm_2d(bi, x, y):
        return torch.addmm(bi, x, y, beta=0.5, alpha=1.5)

    with force_cubecl_matmul_template(True):
        out_mm = torch.compile(fn_mm, backend=compile_backend)(a, b_t)
        out_addmm_1d = torch.compile(fn_addmm_1d, backend=compile_backend)(
            bias_1d, a, b, res
        )
        out_addmm_2d = torch.compile(fn_addmm_2d, backend=compile_backend)(
            bias_2d, a, b
        )

    torch.testing.assert_close(out_mm, fn_mm(a, b_t), atol=atol, rtol=rtol)
    torch.testing.assert_close(
        out_addmm_1d, fn_addmm_1d(bias_1d, a, b, res), atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        out_addmm_2d, fn_addmm_2d(bias_2d, a, b), atol=atol, rtol=rtol
    )

    ba = torch.randn(4, 32, 64, device=dev, dtype=dtype) * 0.1
    bb = torch.randn(4, 64, 48, device=dev, dtype=dtype) * 0.1
    bbi = torch.randn(4, 32, 48, device=dev, dtype=dtype) * 0.1

    def fn_bmm(x, y):
        return F.relu(torch.bmm(x, y))

    def fn_baddbmm(bi, x, y):
        return F.gelu(torch.baddbmm(bi, x, y, beta=1.5, alpha=0.5))

    with force_cubecl_matmul_template(True):
        out_bmm = torch.compile(fn_bmm, backend=compile_backend)(ba, bb)
        out_baddbmm = torch.compile(fn_baddbmm, backend=compile_backend)(bbi, ba, bb)

    torch.testing.assert_close(out_bmm, fn_bmm(ba, bb), atol=atol, rtol=rtol)
    torch.testing.assert_close(
        out_baddbmm, fn_baddbmm(bbi, ba, bb), atol=atol, rtol=rtol
    )
finally:
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
print(json.dumps({{"ok": True}}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_store_output_rounding_boundary_and_emulate_precision_casts(tmp_path):
    code = """
dev = _device()
torch._dynamo.reset()
torch.manual_seed(42)

for dtype in (torch.bfloat16, torch.float16):
    a = torch.randn(128, 256, device=dev, dtype=dtype) * 0.1
    b = torch.randn(256, 256, device=dev, dtype=dtype) * 0.1
    res_fp32 = torch.randn(128, 256, device=dev, dtype=torch.float32) * 0.1

    def fn(x, y, r):
        return (x @ y).to(torch.float32) + r

    with (
        inductor_config.patch({"emulate_precision_casts": False}),
        force_cubecl_matmul_template(True),
    ):
        out = torch.compile(fn, backend=compile_backend)(a, b, res_fp32)

    ref_eager = fn(a, b, res_fp32)
    ref_unrounded = (a.float() @ b.float()) + res_fp32
    mean_eager = (out - ref_eager).abs().mean().item()
    mean_unrounded = (out - ref_unrounded).abs().mean().item()
    assert mean_eager < mean_unrounded, (
        f"{dtype}: expected rounding boundary closer to eager ({mean_eager}) "
        f"than unrounded fp32 ({mean_unrounded})"
    )
    sub_ulp = 2.0**-10 if dtype == torch.bfloat16 else 2.0**-12
    a_det = torch.tensor([[1.0, 1.0]], device=dev, dtype=dtype).expand(32, 2).contiguous()
    b_det = torch.tensor([[1.0], [sub_ulp]], device=dev, dtype=dtype).expand(2, 32).contiguous()
    r_det = torch.zeros(32, 32, device=dev, dtype=torch.float32)
    torch._dynamo.reset()
    with (
        inductor_config.patch({"emulate_precision_casts": False}),
        force_cubecl_matmul_template(True),
    ):
        out_det = torch.compile(fn, backend=compile_backend)(a_det, b_det, r_det)
    assert torch.equal(out_det, torch.ones_like(out_det))

a = torch.randn(64, 128, device=dev, dtype=torch.bfloat16) * 0.1
b = torch.randn(128, 128, device=dev, dtype=torch.bfloat16) * 0.1
bias = torch.randn(128, device=dev, dtype=torch.bfloat16) * 0.1
res = torch.randn(64, 128, device=dev, dtype=torch.bfloat16) * 0.1

def fn_chain(bi, x, y, r):
    return F.silu(torch.addmm(bi, x, y)) + r

for emu in (False, True):
    torch._dynamo.reset()
    with (
        inductor_config.patch({"emulate_precision_casts": emu}),
        force_cubecl_matmul_template(True),
    ):
        out = torch.compile(fn_chain, backend=compile_backend)(bias, a, b, res)
    torch.testing.assert_close(out, fn_chain(bias, a, b, res), atol=2e-2, rtol=2e-2)
print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_dual_output_and_inplace_aliased_residual(tmp_path):
    code = """
dev = _device()
torch._dynamo.reset()
torch.manual_seed(7)
a = torch.randn(64, 128, device=dev, dtype=torch.bfloat16) * 0.1
b = torch.randn(128, 64, device=dev, dtype=torch.bfloat16) * 0.1
res = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1

def fn_dual(x, y, r):
    m = x @ y
    return m, F.silu(m) + r

with force_cubecl_matmul_template(True):
    m_out, epi_out = torch.compile(fn_dual, backend=compile_backend)(a, b, res)
m_ref, epi_ref = fn_dual(a, b, res)
torch.testing.assert_close(m_out, m_ref, atol=2e-2, rtol=2e-2)
torch.testing.assert_close(epi_out, epi_ref, atol=2e-2, rtol=2e-2)

def fn_inplace(x, y, r):
    r.add_(F.silu(x @ y))
    return r

r_ref = res.clone()
r_cmp = res.clone()
with force_cubecl_matmul_template(True):
    out_ip = torch.compile(fn_inplace, backend=compile_backend)(a, b, r_cmp)
ref_ip = fn_inplace(a, b, r_ref)
assert out_ip.data_ptr() == r_cmp.data_ptr()
torch.testing.assert_close(out_ip, ref_ip, atol=2e-2, rtol=2e-2)
print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_zero_extent_static_and_dynamic(tmp_path):
    code = """
dev = _device()
torch._dynamo.reset()
dt = torch.bfloat16

def fn_mm_epi(x, y, r):
    return F.relu(x @ y) + r

def fn_bmm_epi(x, y, r):
    return F.relu(torch.bmm(x, y)) + r

with force_cubecl_matmul_template(True):
    c_mm = torch.compile(fn_mm_epi, backend=compile_backend)
    o_m0 = c_mm(
        torch.empty((0, 64), device=dev, dtype=dt),
        torch.empty((64, 32), device=dev, dtype=dt),
        torch.empty((0, 32), device=dev, dtype=dt),
    )
    assert o_m0.shape == (0, 32) and o_m0.dtype == dt

    o_n0 = c_mm(
        torch.empty((32, 64), device=dev, dtype=dt),
        torch.empty((64, 0), device=dev, dtype=dt),
        torch.empty((32, 0), device=dev, dtype=dt),
    )
    assert o_n0.shape == (32, 0) and o_n0.dtype == dt

    c_bmm = torch.compile(fn_bmm_epi, backend=compile_backend)
    o_b0 = c_bmm(
        torch.empty((0, 16, 32), device=dev, dtype=dt),
        torch.empty((0, 32, 16), device=dev, dtype=dt),
        torch.empty((0, 16, 16), device=dev, dtype=dt),
    )
    assert o_b0.shape == (0, 16, 16) and o_b0.dtype == dt

def fn_addmm_b0(bi, x, y, r):
    return torch.addmm(bi, x, y, beta=0.0, alpha=1.0) + r

def fn_addmm_b2(bi, x, y, r):
    return torch.addmm(bi, x, y, beta=2.5, alpha=3.0) + r

def fn_baddbmm_b0(bi, x, y, r):
    return torch.baddbmm(bi, x, y, beta=0.0, alpha=1.0) + r

def fn_baddbmm_b2(bi, x, y, r):
    return torch.baddbmm(bi, x, y, beta=2.0, alpha=0.5) + r

torch._dynamo.reset()
with force_cubecl_matmul_template(True):
    c_mm_dyn = torch.compile(fn_mm_epi, backend=compile_backend, dynamic=True)
    _ = c_mm_dyn(
        torch.randn((16, 32), device=dev, dtype=dt) * 0.1,
        torch.randn((32, 32), device=dev, dtype=dt) * 0.1,
        torch.randn((16, 32), device=dev, dtype=dt) * 0.1,
    )
    r_val = torch.full((16, 32), 4.0, device=dev, dtype=dt)
    out_mm_k0 = c_mm_dyn(
        torch.empty((16, 0), device=dev, dtype=dt),
        torch.empty((0, 32), device=dev, dtype=dt),
        r_val,
    )
    assert torch.equal(out_mm_k0, r_val)

    c_b0 = torch.compile(fn_addmm_b0, backend=compile_backend, dynamic=True)
    _ = c_b0(
        torch.ones((16, 32), device=dev, dtype=dt),
        torch.ones((16, 32), device=dev, dtype=dt) * 0.1,
        torch.ones((32, 32), device=dev, dtype=dt) * 0.1,
        r_val,
    )
    nan_inf = torch.full((16, 32), float("nan"), device=dev, dtype=dt)
    nan_inf[:, 1::2] = float("inf")
    out_b0_k0 = c_b0(
        nan_inf,
        torch.empty((16, 0), device=dev, dtype=dt),
        torch.empty((0, 32), device=dev, dtype=dt),
        r_val,
    )
    assert torch.isfinite(out_b0_k0).all()
    assert torch.equal(out_b0_k0, r_val)

    c_b2 = torch.compile(fn_addmm_b2, backend=compile_backend, dynamic=True)
    _ = c_b2(
        torch.ones((16, 32), device=dev, dtype=dt),
        torch.ones((16, 32), device=dev, dtype=dt) * 0.1,
        torch.ones((32, 32), device=dev, dtype=dt) * 0.1,
        r_val,
    )
    bi_val = torch.full((16, 32), 2.0, device=dev, dtype=dt)
    out_b2_k0 = c_b2(
        bi_val,
        torch.empty((16, 0), device=dev, dtype=dt),
        torch.empty((0, 32), device=dev, dtype=dt),
        r_val,
    )
    assert torch.equal(out_b2_k0, torch.full((16, 32), 9.0, device=dev, dtype=dt))

    c_bb0 = torch.compile(fn_baddbmm_b0, backend=compile_backend, dynamic=True)
    _ = c_bb0(
        torch.ones((2, 16, 32), device=dev, dtype=dt),
        torch.ones((2, 16, 32), device=dev, dtype=dt) * 0.1,
        torch.ones((2, 32, 32), device=dev, dtype=dt) * 0.1,
        torch.ones((2, 16, 32), device=dev, dtype=dt),
    )
    r_b = torch.full((2, 16, 32), 5.0, device=dev, dtype=dt)
    out_bb0 = c_bb0(
        torch.full((2, 16, 32), float("nan"), device=dev, dtype=dt),
        torch.empty((2, 16, 0), device=dev, dtype=dt),
        torch.empty((2, 0, 32), device=dev, dtype=dt),
        r_b,
    )
    assert torch.equal(out_bb0, r_b)

    c_bb2 = torch.compile(fn_baddbmm_b2, backend=compile_backend, dynamic=True)
    _ = c_bb2(
        torch.ones((2, 16, 32), device=dev, dtype=dt),
        torch.ones((2, 16, 32), device=dev, dtype=dt) * 0.1,
        torch.ones((2, 32, 32), device=dev, dtype=dt) * 0.1,
        r_b,
    )
    out_bb2 = c_bb2(
        torch.full((2, 16, 32), 3.0, device=dev, dtype=dt),
        torch.empty((2, 16, 0), device=dev, dtype=dt),
        torch.empty((2, 0, 32), device=dev, dtype=dt),
        r_b,
    )
    assert torch.equal(out_bb2, torch.full((2, 16, 32), 11.0, device=dev, dtype=dt))
print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_deferred_selection_default_mode_provenance_and_max_autotune(tmp_path):
    code = """
dev = _device()
torch._dynamo.reset()
clear_matmul_caches()
torch.manual_seed(1)

# 1. Large standalone GEMM in default mode -> cuBLAS extern, zero CubeK prepares!
a_big = torch.randn(512, 512, device=dev, dtype=torch.bfloat16) * 0.1
b_big = torch.randn(512, 512, device=dev, dtype=torch.bfloat16) * 0.1
recorder = FallbackRecorder()
backend_rec = configure_backend(fallback="graceful", provenance=recorder)
out_big = torch.compile(lambda x, y: x @ y, backend=backend_rec)(a_big, b_big)
torch.testing.assert_close(out_big, a_big @ b_big, atol=2e-2, rtol=2e-2)
assert len(_STANDALONE_HANDLE_CACHE) == 0
assert len(_FUSED_HANDLE_CACHE) == 0
summary = recorder.summary()
by_cat = summary["by_category"]
assert by_cat.get("inductor_extern", {}).get("count", 0) >= 1
assert by_cat.get("node_fallback", {}).get("count", 0) == 0
assert by_cat.get("inner_graph_fallback", {}).get("count", 0) == 0
assert by_cat.get("region_fallback", {}).get("count", 0) == 0

torch._dynamo.reset()
out_strict = torch.compile(lambda x, y: x @ y, backend=compile_backend)(a_big, b_big)
torch.testing.assert_close(out_strict, a_big @ b_big, atol=2e-2, rtol=2e-2)

# 2. Standalone small-M GEMM in default mode also stays on cuBLAS extern (zero
#    CubeK compile); standalone CubeK is selected only via competitive max_autotune.
torch._dynamo.reset()
clear_matmul_caches()
a_tiny = torch.randn(4, 1024, device=dev, dtype=torch.bfloat16) * 0.05
b_tiny = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16) * 0.05
out_tiny = torch.compile(lambda x, y: x @ y, backend=compile_backend)(a_tiny, b_tiny)
torch.testing.assert_close(out_tiny, a_tiny @ b_tiny, atol=2e-2, rtol=2e-2)
assert len(_STANDALONE_HANDLE_CACHE) == 0

# 3. Default mode conservative gate (44m post-eza):
#    - Tiny-M (m <= 16, bf16) fusible epilogue -> fused CubeCL template!
#    - Medium/large GEMM (128x256x256) -> cuBLAS extern + fast-dispatched CubeCL
#      epilogue in default mode (defers template fusion to competitive max_autotune).
torch._dynamo.reset()
clear_matmul_caches()
a_small = torch.randn(16, 256, device=dev, dtype=torch.bfloat16) * 0.1
b_med = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) * 0.1
bias_med = torch.randn(256, device=dev, dtype=torch.bfloat16) * 0.1
res_small = torch.randn(16, 256, device=dev, dtype=torch.bfloat16) * 0.1

def fn_fused(bi, x, y, r):
    return F.silu(torch.addmm(bi, x, y)) + r

out_def_small = torch.compile(fn_fused, backend=compile_backend)(
    bias_med, a_small, b_med, res_small
)
torch.testing.assert_close(
    out_def_small, fn_fused(bias_med, a_small, b_med, res_small), atol=2e-2, rtol=2e-2
)
assert len(_FUSED_HANDLE_CACHE) >= 1

torch._dynamo.reset()
clear_matmul_caches()
a_med = torch.randn(128, 256, device=dev, dtype=torch.bfloat16) * 0.1
res_med = torch.randn(128, 256, device=dev, dtype=torch.bfloat16) * 0.1
out_def = torch.compile(fn_fused, backend=compile_backend)(
    bias_med, a_med, b_med, res_med
)
torch.testing.assert_close(
    out_def, fn_fused(bias_med, a_med, b_med, res_med), atol=2e-2, rtol=2e-2
)
assert len(_FUSED_HANDLE_CACHE) == 0

# 4. max-autotune-no-cudagraphs and options={"max_autotune_gemm": True}
torch._dynamo.reset()
clear_matmul_caches()
out_at = torch.compile(
    fn_fused, backend=compile_backend, mode="max-autotune-no-cudagraphs"
)(bias_med, a_med, b_med, res_med)
torch.testing.assert_close(
    out_at, fn_fused(bias_med, a_med, b_med, res_med), atol=2e-2, rtol=2e-2
)
assert len(_AUTOTUNE_BENCH_CACHE) >= 1
assert "triton" not in sys.modules
assert not sys._is_gil_enabled()

torch._dynamo.reset()
out_gemm_opt = torch.compile(
    fn_fused,
    backend=compile_backend,
    options={"max_autotune_gemm": True},
)(bias_med, a_med, b_med, res_med)
torch.testing.assert_close(
    out_gemm_opt, fn_fused(bias_med, a_med, b_med, res_med), atol=2e-2, rtol=2e-2
)

# 5. Unsupported options still raise UnsupportedPolicyContract.
try:
    torch.compile(
        lambda x: x + 1,
        backend=compile_backend,
        options={"max_autotune_pointwise": True},
    )(bias_med)
    raise AssertionError("expected UnsupportedPolicyContract")
except (UnsupportedPolicyContract, torch._dynamo.exc.BackendCompilerFailed) as err:
    cause = getattr(err, "inner_exception", err)
    assert isinstance(cause, UnsupportedPolicyContract), f"got {type(cause)}: {cause}"
print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_cuda_graph_interleaved_splitk_and_stride0_capture_safety(tmp_path):
    code = """
dev = _device()
torch._dynamo.reset()
torch.manual_seed(99)

a1 = torch.randn(64, 256, device=dev, dtype=torch.bfloat16) * 0.1
b1 = torch.randn(256, 128, device=dev, dtype=torch.bfloat16) * 0.1
bi1 = torch.randn(128, device=dev, dtype=torch.bfloat16) * 0.1
r1 = torch.randn(64, 128, device=dev, dtype=torch.bfloat16) * 0.1

def fn_ro(bi, x, y, r):
    return F.silu(torch.addmm(bi, x, y)) + r

with force_cubecl_matmul_template(True):
    c_ro = torch.compile(fn_ro, backend=compile_backend, mode="reduce-overhead")
    o_ro_1 = c_ro(bi1, a1, b1, r1).clone()
    o_ro_2 = c_ro(bi1, a1, b1, r1).clone()
assert torch.equal(o_ro_1, o_ro_2)
torch.testing.assert_close(o_ro_1, fn_ro(bi1, a1, b1, r1), atol=2e-2, rtol=2e-2)

torch._dynamo.reset()
a_sk = torch.randn(64, 4096, device=dev, dtype=torch.bfloat16) * 0.05
b_sk = torch.randn(4096, 64, device=dev, dtype=torch.bfloat16) * 0.05
r_sk = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1

row_base = torch.randn(1, 128, device=dev, dtype=torch.bfloat16) * 0.1
a_s0 = row_base.expand(64, 128)
b_s0 = torch.randn(128, 64, device=dev, dtype=torch.bfloat16) * 0.1
r_s0 = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1

def fn_sk(x, y, r):
    return F.silu(x @ y) + r

def fn_s0(x, y, r):
    return F.relu(x @ y) + r

with force_cubecl_matmul_template(True):
    c_sk = torch.compile(fn_sk, backend=compile_backend)
    c_s0 = torch.compile(fn_s0, backend=compile_backend)
    ref_sk = c_sk(a_sk, b_sk, r_sk).clone()
    ref_s0 = c_s0(a_s0, b_s0, r_s0).clone()
    torch.cuda.synchronize(dev)

    cap_stream = torch.cuda.Stream(device=dev)
    cap_stream.wait_stream(torch.cuda.current_stream(dev))
    g_a = torch.cuda.CUDAGraph()
    with torch.cuda.device(dev), torch.cuda.graph(g_a, stream=cap_stream):
        out_a = c_sk(a_sk, b_sk, r_sk)

    g_b = torch.cuda.CUDAGraph()
    with torch.cuda.device(dev), torch.cuda.graph(g_b, stream=cap_stream):
        out_b = c_s0(a_s0, b_s0, r_s0)

    for _ in range(5):
        out_a.zero_()
        out_b.zero_()
        g_a.replay()
        g_b.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(out_a, ref_sk), "split-K CUDA graph replay drifted!"
        assert torch.equal(out_b, ref_s0), "stride-0 CUDA graph replay drifted!"
print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_free_threaded_multi_stream_concurrency(tmp_path):
    code = """
assert not sys._is_gil_enabled(), "expected free-threaded Python with GIL disabled"
dev = _device()
torch._dynamo.reset()
torch.manual_seed(123)

a = torch.randn(64, 4096, device=dev, dtype=torch.bfloat16) * 0.05
b = torch.randn(4096, 64, device=dev, dtype=torch.bfloat16) * 0.05
bi = torch.randn(64, device=dev, dtype=torch.bfloat16) * 0.1
r = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1

def fn_concurrent(bias, x, y, res):
    return F.silu(torch.addmm(bias, x, y)) + res

captured = []
def _capture_backend(gm, example_inputs):
    compiled_graph = compile_backend(gm, example_inputs)
    captured.append(compiled_graph)
    return compiled_graph

with force_cubecl_matmul_template(True):
    compiled = torch.compile(fn_concurrent, backend=_capture_backend)
    expected = compiled(bi, a, b, r).clone()
    torch.cuda.synchronize(dev)

assert len(captured) == 1
compiled_graph = captured[0]

# Invoke the compiled Inductor graph directly across 4 concurrent free-threaded
# CUDA streams (bypassing Dynamo's eval_frame wrapper, which can fall back to
# eager under multi-threaded contention in 3.14t) so every launch exercises our
# compiled CubeK fused-matmul runtime and handle cache.
streams = [torch.cuda.Stream(device=dev) for _ in range(4)]

def worker(tid):
    s = streams[tid]
    outs = []
    with torch.cuda.device(dev), torch.cuda.stream(s):
        for _ in range(16):
            res = compiled_graph(bi, a, b, r)
            outs.append(res[0] if isinstance(res, (list, tuple)) else res)
    s.synchronize()
    return all(torch.equal(o, expected) for o in outs)

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(worker, range(4)))
assert all(results), f"multi-stream concurrent mismatch: {results}"
print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_dynamic_k_gt_0_fused_1d_bias_and_self_alias_matmul(tmp_path):
    """Regression tests for:
    1. Dynamic shapes (K > 0) with 1D broadcast bias + epilogue whose index AST
       contains runtime int64 shape/stride scalars folded via
       `specialize_epilogue_descriptor` (`"op": "constant"`), in both default
       and max-autotune modes across multiple runtime shapes.
    2. Self-aliased matmul `(lhs == rhs)` followed by a read-only epilogue
       referencing `x` (and subsequent call with distinct `lhs != rhs`),
       verifying Python/Rust alias map agreement (`lhs=0, rhs=1`).
    """
    code = """
dev = _device()
torch._dynamo.reset()
torch.manual_seed(55)

def fn_dyn_bias(bi, x, y, r):
    return F.silu(torch.addmm(bi, x, y)) + r

# 1. Dynamic shapes K > 0 with 1D broadcast bias (index has Mod(linear, s0)).
with force_cubecl_matmul_template(True):
    c_dyn = torch.compile(fn_dyn_bias, backend=compile_backend, dynamic=True)
    for (m, k, n) in ((32, 64, 96), (48, 128, 64)):
        bi = torch.randn(n, device=dev, dtype=torch.bfloat16) * 0.1
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.1
        y = torch.randn(k, n, device=dev, dtype=torch.bfloat16) * 0.1
        r = torch.randn(m, n, device=dev, dtype=torch.bfloat16) * 0.1
        out = c_dyn(bi, x, y, r)
        ref = fn_dyn_bias(bi, x, y, r)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

# Also verify max-autotune-no-cudagraphs with dynamic=True and 1D broadcast bias.
torch._dynamo.reset()
c_dyn_at = torch.compile(
    fn_dyn_bias, backend=compile_backend, dynamic=True, mode="max-autotune-no-cudagraphs"
)
bi = torch.randn(96, device=dev, dtype=torch.bfloat16) * 0.1
x = torch.randn(32, 64, device=dev, dtype=torch.bfloat16) * 0.1
y = torch.randn(64, 96, device=dev, dtype=torch.bfloat16) * 0.1
r = torch.randn(32, 96, device=dev, dtype=torch.bfloat16) * 0.1
torch.testing.assert_close(
    c_dyn_at(bi, x, y, r), fn_dyn_bias(bi, x, y, r), atol=2e-2, rtol=2e-2
)

# 2. Self-aliased lhs == rhs + read-only epilogue reading lhs, followed by lhs != rhs.
torch._dynamo.reset()
def fn_self_alias(a, b):
    return F.silu(a @ b) + a

with force_cubecl_matmul_template(True):
    c_sa = torch.compile(fn_self_alias, backend=compile_backend)
    sq1 = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1
    sq2 = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1
    out1 = c_sa(sq1, sq1)
    torch.testing.assert_close(out1, fn_self_alias(sq1, sq1), atol=2e-2, rtol=2e-2)
    out2 = c_sa(sq1, sq2)
    torch.testing.assert_close(out2, fn_self_alias(sq1, sq2), atol=2e-2, rtol=2e-2)

print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_beta0_addmm_and_strided_epilogue_max_autotune(tmp_path):
    """Regression test for External Review 2/3 F03:
    - competitive max-autotune benchmarks actual vendor `torch.addmm` for
      `beta=0.0, alpha!=1.0` (instead of `mm` + `mul_`);
    - synthetic epilogue tensors reproduce declared non-contiguous strides.
    """
    code = """
dev = _device()
torch._dynamo.reset()
torch.manual_seed(77)

bias = torch.randn(64, device=dev, dtype=torch.bfloat16) * 0.1
a = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1
b = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1
# Non-contiguous strided residual (transposed 64x64 view -> strides (1, 64))
res_base = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1
res_strided = res_base.t()
assert res_strided.stride() == (1, 64)

def fn_beta0_strided(bi, x, y, r):
    return F.silu(torch.addmm(bi, x, y, beta=0.0, alpha=2.5)) + r

addmm_calls = []
orig_addmm = torch.addmm
def _spy_addmm(*args, **kwargs):
    addmm_calls.append((kwargs.get("beta"), kwargs.get("alpha")))
    return orig_addmm(*args, **kwargs)

import cubecl_torch.inductor.templates as _tmpl
bench_strides = []
orig_alloc = _tmpl._allocate_strided_bench_tensor
def _spy_alloc(shape, strides, dtype, device):
    t = orig_alloc(shape, strides, dtype, device)
    bench_strides.append((tuple(t.shape), tuple(t.stride())))
    return t

torch.addmm = _spy_addmm
_tmpl._allocate_strided_bench_tensor = _spy_alloc
try:
    c_at = torch.compile(
        fn_beta0_strided, backend=compile_backend, mode="max-autotune-no-cudagraphs"
    )
    out = c_at(bias, a, b, res_strided)
finally:
    torch.addmm = orig_addmm
    _tmpl._allocate_strided_bench_tensor = orig_alloc

assert any(be == 0.0 and al == 2.5 for be, al in addmm_calls), (
    f"expected vendor torch.addmm(beta=0.0, alpha=2.5) in competitive baseline, got {addmm_calls}"
)
assert ((64, 64), (1, 64)) in bench_strides, (
    f"expected synthetic epilogue tensor with declared stride (1, 64), got {bench_strides}"
)
ref = fn_beta0_strided(bias, a, b, res_strided)
torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}
