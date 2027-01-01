"""End-to-end Inductor tests for CubeCL native NHWC Conv2d templates, fused
epilogues, backward dX/dW, dynamic shapes, NCHW/FP32-IEEE extern deferral,
max-autotune, and CUDA graphs (OpenSpec 4x9.14 Checkpoint 3 Task 3.3).

Each test runs in an isolated subprocess via ``run_python`` so the pinned
Inductor overlay installs cleanly before ``torch._inductor`` is imported.
"""

from __future__ import annotations

import pytest
import torch

from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_HELPER_PRELUDE = """
import json
import sys
import torch
import torch.nn.functional as F
import cubecl_torch.inductor as ci

ci.install()

from torch._inductor import config as inductor_config
from cubecl_torch.inductor import compile_backend, configure_backend
from cubecl_torch.inductor.conv_runtime import (
    _CONV_AUTOTUNE_BENCH_CACHE,
    _FUSED_CONV_HANDLE_CACHE,
    _STANDALONE_CONV_HANDLE_CACHE,
    clear_conv_caches,
)
from cubecl_torch.inductor.fallback import FallbackRecorder
from cubecl_torch.inductor.templates import force_cubecl_conv_template

def _device():
    for idx in range(torch.cuda.device_count()):
        if "3080" in torch.cuda.get_device_name(idx):
            return torch.device("cuda", idx)
    return torch.device("cuda", 0)

def _tol(dtype, tf32=False):
    if dtype == torch.bfloat16:
        return 3e-2, 3e-2
    if dtype == torch.float16:
        return 1e-2, 1e-2
    if tf32:
        return 2e-2, 2e-2
    return 1e-4, 1e-4
"""


@pytest.mark.parametrize(
    ("dtype_name", "tf32"),
    [
        ("bfloat16", False),
        ("float16", False),
        ("float32", True),
    ],
)
def test_conv2d_forward_fused_epilogues_and_backward_dx_dw(tmp_path, dtype_name, tf32):
    code = f"""
dtype = getattr(torch, {dtype_name!r})
tf32 = {tf32!r}
dev = _device()
torch._dynamo.reset()
clear_conv_caches()
prev_tf32 = torch.backends.cudnn.allow_tf32
torch.backends.cudnn.allow_tf32 = tf32
try:
    torch.manual_seed(11)
    atol, rtol = _tol(dtype, tf32=tf32)
    x = (torch.randn(2, 64, 16, 16, device=dev, dtype=dtype) * 0.1).to(
        memory_format=torch.channels_last
    )
    w = (torch.randn(64, 64, 3, 3, device=dev, dtype=dtype) * 0.1).to(
        memory_format=torch.channels_last
    )
    bias = torch.randn(64, device=dev, dtype=dtype) * 0.1
    res = (torch.randn(2, 64, 16, 16, device=dev, dtype=dtype) * 0.1).to(
        memory_format=torch.channels_last
    )

    def fn_silu_res(inp, wt, bi, r):
        return F.silu(F.conv2d(inp, wt, bi, padding=1)) + r

    def fn_lrelu(inp, wt, bi):
        return F.leaky_relu(F.conv2d(inp, wt, bi, stride=2, padding=1), 0.1)

    with force_cubecl_conv_template(True):
        out_sr = torch.compile(fn_silu_res, backend=compile_backend)(x, w, bias, res)
        out_lr = torch.compile(fn_lrelu, backend=compile_backend)(x, w, bias)

    torch.testing.assert_close(out_sr, fn_silu_res(x, w, bias, res), atol=atol, rtol=rtol)
    torch.testing.assert_close(out_lr, fn_lrelu(x, w, bias), atol=atol, rtol=rtol)
    assert len(_FUSED_CONV_HANDLE_CACHE) >= 2

    # Autograd forward + backward (dX, dW, db) for stride=1 and stride=2!
    for st in (1, 2):
        torch._dynamo.reset()
        clear_conv_caches()
        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        b_ref = bias.detach().clone().requires_grad_(True)
        y_ref = F.silu(F.conv2d(x_ref, w_ref, b_ref, stride=st, padding=1))
        go = (torch.randn_like(y_ref) * 0.1).to(memory_format=torch.channels_last)
        y_ref.backward(go)

        x_cmp = x.detach().clone().requires_grad_(True)
        w_cmp = w.detach().clone().requires_grad_(True)
        b_cmp = bias.detach().clone().requires_grad_(True)

        def fn_train(inp, wt, bi):
            return F.silu(F.conv2d(inp, wt, bi, stride=st, padding=1))

        with force_cubecl_conv_template(True):
            y_cmp = torch.compile(fn_train, backend=compile_backend)(x_cmp, w_cmp, b_cmp)
            y_cmp.backward(go)

        torch.testing.assert_close(y_cmp, y_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(x_cmp.grad, x_ref.grad, atol=atol * 2, rtol=rtol * 2)
        torch.testing.assert_close(w_cmp.grad, w_ref.grad, atol=atol * 3, rtol=rtol * 3)
        torch.testing.assert_close(b_cmp.grad, b_ref.grad, atol=atol * 3, rtol=rtol * 3)
finally:
    torch.backends.cudnn.allow_tf32 = prev_tf32
print(json.dumps({{"ok": True}}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_conv2d_dual_output_inplace_rounding_and_dynamic_shapes(tmp_path):
    code = """
dev = _device()
torch._dynamo.reset()
torch.manual_seed(23)

x = (torch.randn(2, 64, 16, 16, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
w = (torch.randn(64, 64, 3, 3, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
b = torch.randn(64, device=dev, dtype=torch.bfloat16) * 0.1
r = (torch.randn(2, 64, 16, 16, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)

# 1. Dual output (raw conv + fused epilogue)
def fn_dual(inp, wt, bi, res):
    y = F.conv2d(inp, wt, padding=1)
    return y, F.silu(y + bi.view(1, -1, 1, 1)) + res

with force_cubecl_conv_template(True):
    y_c, e_c = torch.compile(fn_dual, backend=compile_backend)(x, w, b, r)
y_ref, e_ref = fn_dual(x, w, b, r)
torch.testing.assert_close(y_c, y_ref, atol=3e-2, rtol=3e-2)
torch.testing.assert_close(e_c, e_ref, atol=3e-2, rtol=3e-2)

# 2. In-place aliased residual
def fn_ip(inp, wt, bi, res):
    res.add_(F.silu(F.conv2d(inp, wt, bi, padding=1)))
    return res

r_ref = r.clone()
r_cmp = r.clone()
with force_cubecl_conv_template(True):
    out_ip = torch.compile(fn_ip, backend=compile_backend)(x, w, b, r_cmp)
ref_ip = fn_ip(x, w, b, r_ref)
assert out_ip.data_ptr() == r_cmp.data_ptr()
torch.testing.assert_close(out_ip, ref_ip, atol=3e-2, rtol=3e-2)

# 3. Store-output rounding boundary: (conv(x, w)).to(fp32) + res_fp32
x_det = torch.zeros((1, 16, 8, 8), device=dev, dtype=torch.bfloat16).to(
    memory_format=torch.channels_last
)
x_det[:, 0, :, :] = 1.0
x_det[:, 1, :, :] = 1.0
w_det = torch.zeros((16, 16, 3, 3), device=dev, dtype=torch.bfloat16).to(
    memory_format=torch.channels_last
)
w_det[:, 0, 1, 1] = 1.0
w_det[:, 1, 1, 1] = 2.0**-10
r_fp32 = torch.zeros((1, 16, 8, 8), device=dev, dtype=torch.float32).to(
    memory_format=torch.channels_last
)

def fn_round(inp, wt, rf):
    return F.conv2d(inp, wt, padding=1).to(torch.float32) + rf

torch._dynamo.reset()
with (
    inductor_config.patch({"emulate_precision_casts": False}),
    force_cubecl_conv_template(True),
):
    out_r = torch.compile(fn_round, backend=compile_backend)(x_det, w_det, r_fp32)
assert torch.equal(out_r, torch.ones_like(out_r))

# 4. Dynamic shapes across multiple batch & spatial extents + zero-batch,
#    plus two distinct dynamic-scalar epilogues with identical shapes/scalars
#    (guards against _FUSED_CONV_HANDLE_CACHE collisions) and grouped conv.
torch._dynamo.reset()
clear_conv_caches()
def fn_dyn(inp, wt, bi, res):
    return F.silu(F.conv2d(inp, wt, bi, padding=1)) + res

def fn_dyn_alt(inp, wt, bi, res):
    return F.leaky_relu(F.conv2d(inp, wt, bi, padding=1), 0.2) - res

with force_cubecl_conv_template(True):
    c_dyn = torch.compile(fn_dyn, backend=compile_backend, dynamic=True)
    c_dyn_alt = torch.compile(fn_dyn_alt, backend=compile_backend, dynamic=True)
    for (n, h, w_sz) in ((1, 16, 16), (2, 24, 20), (0, 16, 16)):
        xi = (torch.randn(n, 64, h, w_sz, device=dev, dtype=torch.bfloat16) * 0.1).to(
            memory_format=torch.channels_last
        )
        ri = (torch.randn(n, 64, h, w_sz, device=dev, dtype=torch.bfloat16) * 0.1).to(
            memory_format=torch.channels_last
        )
        oi = c_dyn(xi, w, b, ri)
        ref_i = fn_dyn(xi, w, b, ri)
        assert oi.shape == ref_i.shape
        oi_alt = c_dyn_alt(xi, w, b, ri)
        ref_alt = fn_dyn_alt(xi, w, b, ri)
        assert oi_alt.shape == ref_alt.shape
        if n > 0:
            torch.testing.assert_close(oi, ref_i, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(oi_alt, ref_alt, atol=3e-2, rtol=3e-2)

# 5. Grouped NHWC fused conv (groups=2, C_in/groups=16 <= 16 -> default mode!)
torch._dynamo.reset()
clear_conv_caches()
xg = (torch.randn(2, 32, 16, 16, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
wg = (torch.randn(64, 16, 3, 3, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
rg = (torch.randn(2, 64, 16, 16, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
def fn_grouped(inp, wt, bi, res):
    return F.silu(F.conv2d(inp, wt, bi, padding=1, groups=2)) + res

out_g = torch.compile(fn_grouped, backend=compile_backend)(xg, wg, b, rg)
torch.testing.assert_close(out_g, fn_grouped(xg, wg, b, rg), atol=3e-2, rtol=3e-2)
assert len(_FUSED_CONV_HANDLE_CACHE) >= 1
print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}


def test_conv2d_default_policies_provenance_max_autotune_and_cudagraphs(tmp_path):
    code = """
dev = _device()
torch._dynamo.reset()
clear_conv_caches()
torch.manual_seed(31)

# 1. NCHW conv in default mode -> clean inductor_extern cuDNN, zero CubeK compiles!
x_nchw = torch.randn(1, 64, 16, 16, device=dev, dtype=torch.bfloat16) * 0.1
w_nchw = torch.randn(64, 64, 3, 3, device=dev, dtype=torch.bfloat16) * 0.1
b_64 = torch.randn(64, device=dev, dtype=torch.bfloat16) * 0.1
recorder = FallbackRecorder()
backend_rec = configure_backend(fallback="graceful", provenance=recorder)
out_nchw = torch.compile(
    lambda inp, wt, bi: F.silu(F.conv2d(inp, wt, bi, padding=1)),
    backend=backend_rec,
)(x_nchw, w_nchw, b_64)
torch.testing.assert_close(
    out_nchw, F.silu(F.conv2d(x_nchw, w_nchw, b_64, padding=1)), atol=3e-2, rtol=3e-2
)
assert len(_STANDALONE_CONV_HANDLE_CACHE) == 0
assert len(_FUSED_CONV_HANDLE_CACHE) == 0
by_cat = recorder.summary()["by_category"]
assert by_cat.get("inductor_extern", {}).get("count", 0) >= 1
assert by_cat.get("node_fallback", {}).get("count", 0) == 0
assert by_cat.get("inner_graph_fallback", {}).get("count", 0) == 0

# 2. FP32 IEEE conv (allow_tf32=False) in NHWC -> clean inductor_extern cuDNN!
torch._dynamo.reset()
clear_conv_caches()
x_f32 = (torch.randn(1, 32, 16, 16, device=dev, dtype=torch.float32) * 0.1).to(
    memory_format=torch.channels_last
)
w_f32 = (torch.randn(32, 32, 3, 3, device=dev, dtype=torch.float32) * 0.1).to(
    memory_format=torch.channels_last
)
prev_tf32 = torch.backends.cudnn.allow_tf32
torch.backends.cudnn.allow_tf32 = False
try:
    out_f32 = torch.compile(
        lambda inp, wt: F.silu(F.conv2d(inp, wt, padding=1)),
        backend=compile_backend,
    )(x_f32, w_f32)
    torch.testing.assert_close(
        out_f32, F.silu(F.conv2d(x_f32, w_f32, padding=1)), atol=1e-4, rtol=1e-4
    )
    assert len(_STANDALONE_CONV_HANDLE_CACHE) == 0
    assert len(_FUSED_CONV_HANDLE_CACHE) == 0
finally:
    torch.backends.cudnn.allow_tf32 = prev_tf32

# 3a. Default-mode small-channel NHWC stem (C_in=4 <= 16) -> CubeK fused template!
torch._dynamo.reset()
clear_conv_caches()
x_stem = (torch.randn(1, 4, 32, 32, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
w_stem = (torch.randn(64, 4, 3, 3, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
r_cl = (torch.randn(1, 64, 32, 32, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
def fn_fused_cl(inp, wt, bi, res):
    return F.silu(F.conv2d(inp, wt, bi, padding=1)) + res

out_stem = torch.compile(fn_fused_cl, backend=compile_backend)(
    x_stem, w_stem, b_64, r_cl
)
torch.testing.assert_close(
    out_stem, fn_fused_cl(x_stem, w_stem, b_64, r_cl), atol=3e-2, rtol=3e-2
)
assert len(_FUSED_CONV_HANDLE_CACHE) >= 1

# 3b. Default-mode large-channel NHWC ResNet (C_in=64) -> clean cuDNN extern + CubeCL epilogue!
torch._dynamo.reset()
clear_conv_caches()
x_cl = (torch.randn(1, 64, 32, 32, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
w_cl = (torch.randn(64, 64, 3, 3, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
out_def = torch.compile(fn_fused_cl, backend=compile_backend)(x_cl, w_cl, b_64, r_cl)
torch.testing.assert_close(
    out_def, fn_fused_cl(x_cl, w_cl, b_64, r_cl), atol=3e-2, rtol=3e-2
)
assert len(_FUSED_CONV_HANDLE_CACHE) == 0

# 4. max-autotune-no-cudagraphs GIL-free and Triton-free (fwd + bwd dX/dW)!
torch._dynamo.reset()
clear_conv_caches()
out_at = torch.compile(
    fn_fused_cl, backend=compile_backend, mode="max-autotune-no-cudagraphs"
)(x_cl, w_cl, b_64, r_cl)
torch.testing.assert_close(
    out_at, fn_fused_cl(x_cl, w_cl, b_64, r_cl), atol=3e-2, rtol=3e-2
)
assert len(_CONV_AUTOTUNE_BENCH_CACHE) >= 1
assert "triton" not in sys.modules
assert not sys._is_gil_enabled()

torch._dynamo.reset()
go_cl = (torch.randn(1, 64, 32, 32, device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
def fn_bwd_both(go, inp, wt):
    dx, dw, _ = torch.ops.aten.convolution_backward(
        go, inp, wt, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1, (True, True, False)
    )
    return dx, dw

dx_at, dw_at = torch.compile(
    fn_bwd_both, backend=compile_backend, mode="max-autotune-no-cudagraphs"
)(go_cl, x_cl, w_cl)
dx_ref, dw_ref = fn_bwd_both(go_cl, x_cl, w_cl)
torch.testing.assert_close(dx_at, dx_ref, atol=4e-2, rtol=4e-2)
torch.testing.assert_close(dw_at, dw_ref, atol=6e-2, rtol=6e-2)

# 5. CUDA graph capture/replay (reduce-overhead + manual interleaved graphs)
torch._dynamo.reset()
with force_cubecl_conv_template(True):
    c_ro = torch.compile(fn_fused_cl, backend=compile_backend, mode="reduce-overhead")
    o1 = c_ro(x_cl, w_cl, b_64, r_cl).clone()
    o2 = c_ro(x_cl, w_cl, b_64, r_cl).clone()
assert torch.equal(o1, o2)
torch.testing.assert_close(o1, fn_fused_cl(x_cl, w_cl, b_64, r_cl), atol=3e-2, rtol=3e-2)

torch._dynamo.reset()
with force_cubecl_conv_template(True):
    c_man = torch.compile(fn_fused_cl, backend=compile_backend)
    ref_man = c_man(x_cl, w_cl, b_64, r_cl).clone()
    torch.cuda.synchronize(dev)
    cap_stream = torch.cuda.Stream(device=dev)
    cap_stream.wait_stream(torch.cuda.current_stream(dev))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.device(dev), torch.cuda.graph(g, stream=cap_stream):
        out_g = c_man(x_cl, w_cl, b_64, r_cl)
    for _ in range(4):
        out_g.zero_()
        g.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(out_g, ref_man)
print(json.dumps({"ok": True}))
"""
    assert run_python(code, tmp_path, prelude=_HELPER_PRELUDE) == {"ok": True}
