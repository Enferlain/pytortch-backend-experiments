"""Unit and live CUDA tests for bridged CubeK native NHWC Conv2d (forward,
dX, dW) and fused-epilogue templates on shared CompiledComposeLaunch
(OpenSpec 4x9.14 Checkpoint 3 Task 3.2)."""

from __future__ import annotations

import concurrent.futures
import sys

import pytest
import torch
import torch.nn.functional as F

from cubecl_torch.runtime import bridge

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _device() -> torch.device:
    for idx in range(torch.cuda.device_count()):
        if "3080" in torch.cuda.get_device_name(idx):
            return torch.device("cuda", idx)
    return torch.device("cuda", 0)


def _tol(dtype: torch.dtype, tf32: bool = False) -> tuple[float, float]:
    if dtype == torch.bfloat16:
        return 3e-2, 3e-2
    if dtype == torch.float16:
        return 1e-2, 1e-2
    if tf32:
        return 2e-2, 2e-2
    return 1e-4, 1e-4


def _make_bias_silu_res_descriptor(
    co: int, out_dtype_str: str, *, include_dual_out: bool = False
) -> dict:
    """Epilogue on FP32 acc (`v_acc`):
    rounded = cast(v_acc -> out_dtype -> fp32)
    b = load(buf0, linear % co) -> fp32
    r = load(buf1, linear) -> fp32
    y = silu(rounded + b) + r -> out_dtype -> store(buf2, linear)
    (and optionally store rounded -> buf3 when include_dual_out=True).
    """
    buffers = [
        {"dtype": out_dtype_str},  # 0: bias [co]
        {"dtype": out_dtype_str},  # 1: residual [N*H*W*co]
        {"dtype": out_dtype_str},  # 2: main out [N*H*W*co]
    ]
    if include_dual_out:
        buffers.append({"dtype": out_dtype_str})  # 3: raw conv out
    ops = [
        {
            "id": "v_round",
            "op": "cast",
            "dtype": out_dtype_str,
            "args": ["v_acc"],
        },
        {
            "id": "v_conv",
            "op": "cast",
            "dtype": "float32",
            "args": ["v_round"],
        },
        {
            "id": "v_b_raw",
            "op": "load",
            "buffer": 0,
            "dtype": out_dtype_str,
            "index": {
                "op": "mod",
                "args": [{"op": "linear"}, {"op": "constant", "value": co}],
            },
            "args": [],
        },
        {
            "id": "v_b",
            "op": "cast",
            "dtype": "float32",
            "args": ["v_b_raw"],
        },
        {
            "id": "v_sum",
            "op": "add",
            "dtype": "float32",
            "args": ["v_conv", "v_b"],
        },
        {
            "id": "v_neg",
            "op": "neg",
            "dtype": "float32",
            "args": ["v_sum"],
        },
        {
            "id": "v_exp",
            "op": "exp",
            "dtype": "float32",
            "args": ["v_neg"],
        },
        {
            "id": "v_one",
            "op": "constant",
            "dtype": "float32",
            "value": 1.0,
            "args": [],
        },
        {
            "id": "v_den",
            "op": "add",
            "dtype": "float32",
            "args": ["v_one", "v_exp"],
        },
        {
            "id": "v_sig",
            "op": "truediv",
            "dtype": "float32",
            "args": ["v_one", "v_den"],
        },
        {
            "id": "v_silu",
            "op": "mul",
            "dtype": "float32",
            "args": ["v_sum", "v_sig"],
        },
        {
            "id": "v_r_raw",
            "op": "load",
            "buffer": 1,
            "dtype": out_dtype_str,
            "index": {"op": "linear"},
            "args": [],
        },
        {
            "id": "v_r",
            "op": "cast",
            "dtype": "float32",
            "args": ["v_r_raw"],
        },
        {
            "id": "v_out_f",
            "op": "add",
            "dtype": "float32",
            "args": ["v_silu", "v_r"],
        },
        {
            "id": "v_out",
            "op": "cast",
            "dtype": out_dtype_str,
            "args": ["v_out_f"],
        },
        {
            "op": "store",
            "buffer": 2,
            "dtype": out_dtype_str,
            "index": {"op": "linear"},
            "args": ["v_out"],
        },
    ]
    if include_dual_out:
        ops.append(
            {
                "op": "store",
                "buffer": 3,
                "dtype": out_dtype_str,
                "index": {"op": "linear"},
                "args": ["v_round"],
            }
        )
    return {"buffers": buffers, "ops": ops}


def test_conv_candidates_ranking_bias_vectorization_and_policies():
    dev = _device()
    # sdxl_l0_res: B=1, H=64, W=64, CI=320, CO=320, 3x3, pad=1, stride=1, BF16
    x_shape = (1, 64, 64, 320)
    x_strides = (64 * 64 * 320, 64 * 320, 320, 1)
    w_shape = (320, 3, 3, 320)
    w_strides = (3 * 3 * 320, 3 * 320, 320, 1)

    cands_nobias = bridge.conv_candidates(
        dev,
        "forward",
        x_shape,
        x_strides,
        w_shape,
        w_strides,
        x_shape,
        x_strides,
        (1, 1),
        (1, 1),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_bias=False,
        has_sink=True,
    )
    assert 1 <= len(cands_nobias) <= bridge.DEFAULT_CONV_SHORTLIST_BUDGET
    assert all(c["supports_sink"] for c in cands_nobias)
    assert all(c["out_width"] > 1 for c in cands_nobias)

    # Vectorized per-channel bias (Task 3.1): out_width must be > 1!
    cands_bias = bridge.conv_candidates(
        dev,
        "forward",
        x_shape,
        x_strides,
        w_shape,
        w_strides,
        x_shape,
        x_strides,
        (1, 1),
        (1, 1),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_bias=True,
        has_sink=False,
    )
    assert len(cands_bias) >= 1
    assert all(c["out_width"] > 1 for c in cands_bias)
    assert all(not c["supports_sink"] for c in cands_bias)

    # FP32 IEEE (reading_tf32=False) cleanly yields empty shortlist on Ampere.
    cands_ieee = bridge.conv_candidates(
        dev,
        "forward",
        x_shape,
        x_strides,
        w_shape,
        w_strides,
        x_shape,
        x_strides,
        (1, 1),
        (1, 1),
        (1, 1),
        torch.float32,
        torch.float32,
        torch.float32,
        reading_tf32=False,
    )
    assert cands_ieee == []

    # FP32 TF32 (reading_tf32=True) succeeds on Ampere.
    cands_tf32 = bridge.conv_candidates(
        dev,
        "forward",
        x_shape,
        x_strides,
        w_shape,
        w_strides,
        x_shape,
        x_strides,
        (1, 1),
        (1, 1),
        (1, 1),
        torch.float32,
        torch.float32,
        torch.float32,
        reading_tf32=True,
        has_sink=True,
    )
    assert len(cands_tf32) >= 1

    # Strided BackwardData (stride=2) is phased: supports standalone, declines sink.
    go_shape = (1, 32, 32, 320)
    go_strides = (32 * 32 * 320, 32 * 320, 320, 1)
    cands_dx_s2 = bridge.conv_candidates(
        dev,
        "backward_data",
        go_shape,
        go_strides,
        w_shape,
        w_strides,
        x_shape,
        x_strides,
        (2, 2),
        (1, 1),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_sink=False,
    )
    assert len(cands_dx_s2) >= 1
    assert all(not c["supports_sink"] for c in cands_dx_s2)
    cands_dx_s2_sink = bridge.conv_candidates(
        dev,
        "backward_data",
        go_shape,
        go_strides,
        w_shape,
        w_strides,
        x_shape,
        x_strides,
        (2, 2),
        (1, 1),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_sink=True,
    )
    assert cands_dx_s2_sink == []


@pytest.mark.parametrize(
    ("dtype", "tf32"),
    [
        (torch.bfloat16, False),
        (torch.float16, False),
        (torch.float32, True),
    ],
)
def test_standalone_conv_forward_dx_dw_and_grouped(dtype, tf32):
    dev = _device()
    torch.manual_seed(17)
    atol, rtol = _tol(dtype, tf32=tf32)

    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = tf32
    try:
        for groups, stride, pad, dil in [
            (1, (1, 1), (1, 1), (1, 1)),
            (1, (2, 2), (1, 1), (1, 1)),
            (2, (1, 1), (1, 1), (1, 1)),
            (1, (1, 1), (2, 2), (2, 2)),
        ]:
            n, ci, co, hi, wi, kh, kw = 2, 64, 64, 16, 16, 3, 3
            x_nchw = (torch.randn(n, ci, hi, wi, device=dev, dtype=dtype) * 0.1).to(
                memory_format=torch.channels_last
            )
            w_nchw = (
                torch.randn(co, ci // groups, kh, kw, device=dev, dtype=dtype) * 0.1
            ).to(memory_format=torch.channels_last)
            b_1d = torch.randn(co, device=dev, dtype=dtype) * 0.1

            ref_fwd = F.conv2d(
                x_nchw,
                w_nchw,
                b_1d,
                stride=stride,
                padding=pad,
                dilation=dil,
                groups=groups,
            )
            x_nhwc = x_nchw.permute(0, 2, 3, 1)
            w_nhwc = w_nchw.permute(0, 2, 3, 1)
            ho, wo = ref_fwd.shape[2], ref_fwd.shape[3]
            out_nhwc = torch.empty((n, ho, wo, co), device=dev, dtype=dtype)

            # 1. Forward WITH vectorized bias
            cands = bridge.conv_candidates(
                dev,
                "forward",
                x_nhwc.shape,
                x_nhwc.stride(),
                w_nhwc.shape,
                w_nhwc.stride(),
                out_nhwc.shape,
                out_nhwc.stride(),
                stride,
                pad,
                dil,
                dtype,
                dtype,
                dtype,
                has_bias=True,
                reading_tf32=tf32,
            )
            assert cands, (
                f"no fwd candidates for groups={groups}, stride={stride}, dil={dil}"
            )
            hid = bridge.prepare_conv(
                "forward",
                x_nhwc,
                w_nhwc,
                out_nhwc,
                stride,
                pad,
                dil,
                cands[0]["name"],
                bias=b_1d,
                reading_tf32=tf32,
            )
            try:
                assert (
                    bridge.launch_prepared_conv(
                        hid, x_nhwc, w_nhwc, bias=b_1d, out=out_nhwc
                    )
                    == 0
                )
            finally:
                bridge.release_prepared(dev, hid)
            torch.testing.assert_close(
                out_nhwc.permute(0, 3, 1, 2), ref_fwd, atol=atol, rtol=rtol
            )

            # 2. BackwardData (dX) & BackwardWeight (dW)
            go_nchw = (torch.randn(n, co, ho, wo, device=dev, dtype=dtype) * 0.1).to(
                memory_format=torch.channels_last
            )
            ref_dx, ref_dw, _ = torch.ops.aten.convolution_backward(
                go_nchw,
                x_nchw,
                w_nchw,
                None,
                list(stride),
                list(pad),
                list(dil),
                False,
                [0, 0],
                groups,
                (True, True, False),
            )
            go_nhwc = go_nchw.permute(0, 2, 3, 1)

            # dX
            dx_nhwc = torch.empty_like(x_nhwc)
            cands_dx = bridge.conv_candidates(
                dev,
                "backward_data",
                go_nhwc.shape,
                go_nhwc.stride(),
                w_nhwc.shape,
                w_nhwc.stride(),
                dx_nhwc.shape,
                dx_nhwc.stride(),
                stride,
                pad,
                dil,
                dtype,
                dtype,
                dtype,
                reading_tf32=tf32,
            )
            assert cands_dx
            hid_dx = bridge.prepare_conv(
                "backward_data",
                go_nhwc,
                w_nhwc,
                dx_nhwc,
                stride,
                pad,
                dil,
                cands_dx[0]["name"],
                reading_tf32=tf32,
            )
            try:
                assert (
                    bridge.launch_prepared_conv(hid_dx, go_nhwc, w_nhwc, out=dx_nhwc)
                    == 0
                )
            finally:
                bridge.release_prepared(dev, hid_dx)
            torch.testing.assert_close(
                dx_nhwc.permute(0, 3, 1, 2), ref_dx, atol=atol, rtol=rtol
            )

            # dW
            dw_nhwc = torch.empty_like(w_nhwc)
            cands_dw = bridge.conv_candidates(
                dev,
                "backward_weight",
                x_nhwc.shape,
                x_nhwc.stride(),
                go_nhwc.shape,
                go_nhwc.stride(),
                dw_nhwc.shape,
                dw_nhwc.stride(),
                stride,
                pad,
                dil,
                dtype,
                dtype,
                dtype,
                reading_tf32=tf32,
            )
            assert cands_dw
            hid_dw = bridge.prepare_conv(
                "backward_weight",
                x_nhwc,
                go_nhwc,
                dw_nhwc,
                stride,
                pad,
                dil,
                cands_dw[0]["name"],
                reading_tf32=tf32,
            )
            try:
                assert (
                    bridge.launch_prepared_conv(hid_dw, x_nhwc, go_nhwc, out=dw_nhwc)
                    == 0
                )
            finally:
                bridge.release_prepared(dev, hid_dw)
            torch.testing.assert_close(
                dw_nhwc.permute(0, 3, 1, 2), ref_dw, atol=atol * 2, rtol=rtol * 2
            )
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def test_fused_conv_epilogue_dual_output_inplace_and_rounding_boundary():
    dev = _device()
    torch.manual_seed(42)
    n, ci, co, hi, wi = 2, 64, 96, 16, 16
    x_nchw = (torch.randn(n, ci, hi, wi, device=dev, dtype=torch.bfloat16) * 0.1).to(
        memory_format=torch.channels_last
    )
    w_nchw = (torch.randn(co, ci, 3, 3, device=dev, dtype=torch.bfloat16) * 0.1).to(
        memory_format=torch.channels_last
    )
    bias = torch.randn(co, device=dev, dtype=torch.bfloat16) * 0.1
    res_nchw = (torch.randn(n, co, hi, wi, device=dev, dtype=torch.bfloat16) * 0.1).to(
        memory_format=torch.channels_last
    )

    x_nhwc = x_nchw.permute(0, 2, 3, 1)
    w_nhwc = w_nchw.permute(0, 2, 3, 1)
    res_nhwc = res_nchw.permute(0, 2, 3, 1)
    out_shape = (n, hi, wi, co)
    out_strides = (hi * wi * co, wi * co, co, 1)

    cands = bridge.conv_candidates(
        dev,
        "forward",
        x_nhwc.shape,
        x_nhwc.stride(),
        w_nhwc.shape,
        w_nhwc.stride(),
        out_shape,
        out_strides,
        (1, 1),
        (1, 1),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        torch.float32,
        has_sink=True,
    )
    assert cands

    # 1. Dual output: main = silu(conv(x, w) + bias) + res, aux = conv(x, w)
    desc_dual = _make_bias_silu_res_descriptor(co, "bfloat16", include_dual_out=True)
    out_main = torch.empty(out_shape, device=dev, dtype=torch.bfloat16)
    out_aux = torch.empty(out_shape, device=dev, dtype=torch.bfloat16)
    hid = bridge.prepare_fused_conv(
        "forward",
        x_nhwc,
        w_nhwc,
        out_shape,
        (1, 1),
        (1, 1),
        (1, 1),
        desc_dual,
        "v_acc",
        (bias, res_nhwc, out_main, out_aux),
        cands[0]["name"],
        acc_dtype=torch.float32,
    )
    try:
        assert (
            bridge.launch_prepared_conv(
                hid,
                x_nhwc,
                w_nhwc,
                epilogue_tensors=(bias, res_nhwc, out_main, out_aux),
            )
            == 0
        )
    finally:
        bridge.release_prepared(dev, hid)

    ref_conv = F.conv2d(x_nchw, w_nchw, padding=1)
    ref_main = F.silu(ref_conv + bias.view(1, co, 1, 1)) + res_nchw
    torch.testing.assert_close(
        out_aux.permute(0, 3, 1, 2), ref_conv, atol=3e-2, rtol=3e-2
    )
    torch.testing.assert_close(
        out_main.permute(0, 3, 1, 2), ref_main, atol=3e-2, rtol=3e-2
    )

    # 2. In-place aliased residual: res_ip += silu(conv(x, w) + bias)
    desc_ip = _make_bias_silu_res_descriptor(co, "bfloat16", include_dual_out=False)
    res_ip = res_nhwc.clone()
    hid_ip = bridge.prepare_fused_conv(
        "forward",
        x_nhwc,
        w_nhwc,
        out_shape,
        (1, 1),
        (1, 1),
        (1, 1),
        desc_ip,
        "v_acc",
        (bias, res_ip, res_ip),
        cands[0]["name"],
        acc_dtype=torch.float32,
    )
    try:
        assert (
            bridge.launch_prepared_conv(
                hid_ip, x_nhwc, w_nhwc, epilogue_tensors=(bias, res_ip, res_ip)
            )
            == 0
        )
    finally:
        bridge.release_prepared(dev, hid_ip)
    torch.testing.assert_close(
        res_ip.permute(0, 3, 1, 2), ref_main, atol=3e-2, rtol=3e-2
    )

    # 3. Store-output rounding boundary: (conv(x, w)).to(bf16).to(fp32) == 1.0
    #    when true fp32 dot is 1.0 + 2^-10 (sub-ULP for bf16).
    x_det = torch.zeros((1, 8, 8, 16), device=dev, dtype=torch.bfloat16)
    x_det[..., 0] = 1.0
    x_det[..., 1] = 1.0
    w_det = torch.zeros((16, 1, 1, 16), device=dev, dtype=torch.bfloat16)
    w_det[:, 0, 0, 0] = 1.0
    w_det[:, 0, 0, 1] = 2.0**-10
    out_fp32 = torch.empty((1, 8, 8, 16), device=dev, dtype=torch.float32)
    desc_round = {
        "buffers": [{"dtype": "float32"}],
        "ops": [
            {"id": "v_r", "op": "cast", "dtype": "bfloat16", "args": ["v_acc"]},
            {"id": "v_f", "op": "cast", "dtype": "float32", "args": ["v_r"]},
            {
                "op": "store",
                "buffer": 0,
                "dtype": "float32",
                "index": {"op": "linear"},
                "args": ["v_f"],
            },
        ],
    }
    c_det = bridge.conv_candidates(
        dev,
        "forward",
        x_det.shape,
        x_det.stride(),
        w_det.shape,
        w_det.stride(),
        out_fp32.shape,
        out_fp32.stride(),
        (1, 1),
        (0, 0),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        torch.float32,
        has_sink=True,
    )
    assert c_det
    hid_r = bridge.prepare_fused_conv(
        "forward",
        x_det,
        w_det,
        out_fp32.shape,
        (1, 1),
        (0, 0),
        (1, 1),
        desc_round,
        "v_acc",
        (out_fp32,),
        c_det[0]["name"],
        acc_dtype=torch.float32,
    )
    try:
        assert (
            bridge.launch_prepared_conv(
                hid_r, x_det, w_det, epilogue_tensors=(out_fp32,)
            )
            == 0
        )
    finally:
        bridge.release_prepared(dev, hid_r)
    assert torch.equal(out_fp32, torch.ones_like(out_fp32))


def test_conv_cudagraph_interleaved_and_multistream_concurrency():
    assert not sys._is_gil_enabled()
    dev = _device()
    torch.manual_seed(99)

    x1 = torch.randn((1, 16, 16, 64), device=dev, dtype=torch.bfloat16) * 0.1
    w1 = torch.randn((64, 3, 3, 64), device=dev, dtype=torch.bfloat16) * 0.1
    b1 = torch.randn(64, device=dev, dtype=torch.bfloat16) * 0.1
    r1 = torch.randn((1, 16, 16, 64), device=dev, dtype=torch.bfloat16) * 0.1
    out1 = torch.empty_like(x1)

    # Graph B: strided dX (phased runtime_map rebinding under CUDA graph capture!)
    go2 = torch.randn((1, 8, 8, 64), device=dev, dtype=torch.bfloat16) * 0.1
    dx2 = torch.empty_like(x1)

    c_fwd = bridge.conv_candidates(
        dev,
        "forward",
        x1.shape,
        x1.stride(),
        w1.shape,
        w1.stride(),
        x1.shape,
        x1.stride(),
        (1, 1),
        (1, 1),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        torch.float32,
        has_sink=True,
    )
    c_dx = bridge.conv_candidates(
        dev,
        "backward_data",
        go2.shape,
        go2.stride(),
        w1.shape,
        w1.stride(),
        dx2.shape,
        dx2.stride(),
        (2, 2),
        (1, 1),
        (1, 1),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_sink=False,
    )
    desc = _make_bias_silu_res_descriptor(64, "bfloat16")
    hid_fwd = bridge.prepare_fused_conv(
        "forward",
        x1,
        w1,
        x1.shape,
        (1, 1),
        (1, 1),
        (1, 1),
        desc,
        "v_acc",
        (b1, r1, out1),
        c_fwd[0]["name"],
        acc_dtype=torch.float32,
    )
    hid_dx = bridge.prepare_conv(
        "backward_data",
        go2,
        w1,
        dx2,
        (2, 2),
        (1, 1),
        (1, 1),
        c_dx[0]["name"],
    )
    try:
        # Warm references
        assert (
            bridge.launch_prepared_conv(
                hid_fwd, x1, w1, epilogue_tensors=(b1, r1, out1)
            )
            == 0
        )
        assert bridge.launch_prepared_conv(hid_dx, go2, w1, out=dx2) == 0
        torch.cuda.synchronize(dev)
        ref1 = out1.clone()
        ref2 = dx2.clone()

        # Interleaved CUDA graphs (explicit capture stream on `dev` so we never
        # pin PyTorch's process-global `torch.cuda.graph.default_capture_stream`).
        cap_stream = torch.cuda.Stream(device=dev)
        cap_stream.wait_stream(torch.cuda.current_stream(dev))
        g_a = torch.cuda.CUDAGraph()
        with torch.cuda.device(dev), torch.cuda.graph(g_a, stream=cap_stream):
            bridge.launch_prepared_conv(
                hid_fwd, x1, w1, epilogue_tensors=(b1, r1, out1)
            )
        g_b = torch.cuda.CUDAGraph()
        with torch.cuda.device(dev), torch.cuda.graph(g_b, stream=cap_stream):
            bridge.launch_prepared_conv(hid_dx, go2, w1, out=dx2)

        for _ in range(5):
            out1.zero_()
            dx2.zero_()
            g_a.replay()
            g_b.replay()
            torch.cuda.synchronize(dev)
            assert torch.equal(out1, ref1)
            assert torch.equal(dx2, ref2)

        # Free-threaded 4-stream concurrency
        streams = [torch.cuda.Stream(device=dev) for _ in range(4)]

        def worker(tid: int) -> bool:
            s = streams[tid]
            o_local = torch.empty_like(x1)
            with torch.cuda.device(dev), torch.cuda.stream(s):
                for _ in range(6):
                    assert (
                        bridge.launch_prepared_conv(
                            hid_fwd, x1, w1, epilogue_tensors=(b1, r1, o_local)
                        )
                        == 0
                    )
                    if not torch.equal(o_local, ref1):
                        return False
            s.synchronize()
            return True

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            assert all(pool.map(worker, range(4)))
    finally:
        bridge.release_prepared(dev, hid_fwd)
        bridge.release_prepared(dev, hid_dx)


def test_fused_conv_grouped_and_backward_weight_epilogues() -> None:
    """Verify CoordMapping unpermutes grouped Forward ([G,N,H,W,CO/G]) and
    BackwardWeight ([KH,KW,CI/G,CO]) sink views into physical row-major order."""
    dev = _device()
    torch.manual_seed(97)
    dt = torch.bfloat16

    # 1. Grouped forward (groups=2) with fused bias + silu + residual
    n, ci, co, h, w, groups = 2, 32, 64, 16, 16, 2
    x_nchw = (torch.randn(n, ci, h, w, device=dev, dtype=dt) * 0.1).to(
        memory_format=torch.channels_last
    )
    w_nchw = (torch.randn(co, ci // groups, 3, 3, device=dev, dtype=dt) * 0.1).to(
        memory_format=torch.channels_last
    )
    b = torch.randn(co, device=dev, dtype=dt) * 0.1
    res_nchw = (torch.randn(n, co, h, w, device=dev, dtype=dt) * 0.1).to(
        memory_format=torch.channels_last
    )
    ref_g = F.silu(F.conv2d(x_nchw, w_nchw, b, padding=1, groups=groups)) + res_nchw

    x_nhwc = x_nchw.permute(0, 2, 3, 1)
    w_nhwc = w_nchw.permute(0, 2, 3, 1)
    res_nhwc = res_nchw.permute(0, 2, 3, 1)
    out_nhwc = torch.empty_like(res_nhwc)
    cands_g = bridge.conv_candidates(
        dev,
        "forward",
        x_nhwc.shape,
        x_nhwc.stride(),
        w_nhwc.shape,
        w_nhwc.stride(),
        out_nhwc.shape,
        out_nhwc.stride(),
        (1, 1),
        (1, 1),
        (1, 1),
        dt,
        dt,
        dt,
        has_sink=True,
    )
    assert cands_g
    desc_g = _make_bias_silu_res_descriptor(co, "bfloat16")
    hid_g = bridge.prepare_fused_conv(
        "forward",
        x_nhwc,
        w_nhwc,
        out_nhwc.shape,
        (1, 1),
        (1, 1),
        (1, 1),
        desc_g,
        "v_acc",
        (b, res_nhwc, out_nhwc),
        cands_g[0]["name"],
    )
    try:
        assert (
            bridge.launch_prepared_conv(
                hid_g, x_nhwc, w_nhwc, epilogue_tensors=(b, res_nhwc, out_nhwc)
            )
            == 0
        )
    finally:
        bridge.release_prepared(dev, hid_g)
    torch.testing.assert_close(
        out_nhwc.permute(0, 3, 1, 2), ref_g, atol=3e-2, rtol=3e-2
    )

    # 2. BackwardWeight (dW) with fused scale + residual on [CO, KH, KW, CI]
    x_dw_nchw = (torch.randn(2, 32, 16, 16, device=dev, dtype=dt) * 0.1).to(
        memory_format=torch.channels_last
    )
    go_dw_nchw = (torch.randn(2, 64, 16, 16, device=dev, dtype=dt) * 0.1).to(
        memory_format=torch.channels_last
    )
    w_dummy = (torch.randn(64, 32, 3, 3, device=dev, dtype=dt) * 0.1).to(
        memory_format=torch.channels_last
    )
    _, ref_dw, _ = torch.ops.aten.convolution_backward(
        go_dw_nchw,
        x_dw_nchw,
        w_dummy,
        None,
        [1, 1],
        [1, 1],
        [1, 1],
        False,
        [0, 0],
        1,
        (False, True, False),
    )
    res_dw_nchw = (torch.randn_like(ref_dw) * 0.1).to(memory_format=torch.channels_last)
    ref_dw_fused = (ref_dw.float() * 0.5 + res_dw_nchw.float()).to(dt)

    x_dw = x_dw_nchw.permute(0, 2, 3, 1)
    go_dw = go_dw_nchw.permute(0, 2, 3, 1)
    res_dw = res_dw_nchw.permute(0, 2, 3, 1)
    out_dw = torch.empty_like(res_dw)
    cands_dw = bridge.conv_candidates(
        dev,
        "backward_weight",
        x_dw.shape,
        x_dw.stride(),
        go_dw.shape,
        go_dw.stride(),
        out_dw.shape,
        out_dw.stride(),
        (1, 1),
        (1, 1),
        (1, 1),
        dt,
        dt,
        dt,
        has_sink=True,
    )
    assert cands_dw
    desc_dw = {
        "schema": 4,
        "buffers": [
            {"dtype": "bfloat16"},
            {"dtype": "bfloat16"},
        ],
        "ops": [
            {"id": "v_bf", "op": "cast", "args": ["v_acc"], "dtype": "bfloat16"},
            {"id": "v_f32", "op": "cast", "args": ["v_bf"], "dtype": "float32"},
            {
                "id": "v_half",
                "op": "constant",
                "args": [],
                "value": 0.5,
                "dtype": "float32",
            },
            {
                "id": "v_sc",
                "op": "mul",
                "args": ["v_f32", "v_half"],
                "dtype": "float32",
            },
            {
                "id": "v_res",
                "op": "load",
                "args": [],
                "buffer": 0,
                "index": {"op": "linear"},
                "dtype": "bfloat16",
            },
            {"id": "v_res32", "op": "cast", "args": ["v_res"], "dtype": "float32"},
            {
                "id": "v_sum",
                "op": "add",
                "args": ["v_sc", "v_res32"],
                "dtype": "float32",
            },
            {"id": "v_out", "op": "cast", "args": ["v_sum"], "dtype": "bfloat16"},
            {
                "id": "st",
                "op": "store",
                "args": ["v_out"],
                "buffer": 1,
                "index": {"op": "linear"},
                "dtype": "bfloat16",
            },
        ],
    }
    hid_dw = bridge.prepare_fused_conv(
        "backward_weight",
        x_dw,
        go_dw,
        out_dw.shape,
        (1, 1),
        (1, 1),
        (1, 1),
        desc_dw,
        "v_acc",
        (res_dw, out_dw),
        cands_dw[0]["name"],
    )
    try:
        assert (
            bridge.launch_prepared_conv(
                hid_dw, x_dw, go_dw, epilogue_tensors=(res_dw, out_dw)
            )
            == 0
        )
    finally:
        bridge.release_prepared(dev, hid_dw)
    torch.testing.assert_close(
        out_dw.permute(0, 3, 1, 2), ref_dw_fused, atol=4e-2, rtol=4e-2
    )


def test_conv_bias_and_public_relaunch_and_epilogue_safety() -> None:
    """Regression tests for External Review 3/3 F01 & F02:
    - prepare_conv & launch_prepared_conv validate bias dtype & channel extent;
    - launch_prepared_conv validates prepared tensor dtype, shape, stride, device;
    - prepare_fused_conv inherits shared epilogue write-safety & confinement checks.
    """
    dev = _device()
    torch.manual_seed(101)
    dt = torch.bfloat16
    x = torch.randn(1, 16, 16, 32, device=dev, dtype=dt) * 0.1
    w = torch.randn(64, 3, 3, 32, device=dev, dtype=dt) * 0.1
    out = torch.empty(1, 16, 16, 64, device=dev, dtype=dt)
    bias_ok = torch.randn(64, device=dev, dtype=dt) * 0.1

    cands = bridge.conv_candidates(
        dev,
        "forward",
        x.shape,
        x.stride(),
        w.shape,
        w.stride(),
        out.shape,
        out.stride(),
        (1, 1),
        (1, 1),
        (1, 1),
        dt,
        dt,
        dt,
        has_bias=True,
    )
    assert cands
    cname = cands[0]["name"]

    # 1. F02: wrong bias dtype or channel count must be rejected at prepare_conv.
    bias_wrong_dt = torch.randn(64, device=dev, dtype=torch.float16)
    bias_wrong_len = torch.randn(32, device=dev, dtype=dt)
    with pytest.raises(bridge.BridgeError, match="dtype"):
        bridge.prepare_conv(
            "forward", x, w, out, (1, 1), (1, 1), (1, 1), cname, bias=bias_wrong_dt
        )
    with pytest.raises(bridge.BridgeError, match="channels"):
        bridge.prepare_conv(
            "forward", x, w, out, (1, 1), (1, 1), (1, 1), cname, bias=bias_wrong_len
        )

    # 2. Public launch_prepared_conv validates bias & operand dtype/layout/device.
    hid = bridge.prepare_conv(
        "forward", x, w, out, (1, 1), (1, 1), (1, 1), cname, bias=bias_ok
    )
    try:
        with pytest.raises(bridge.BridgeError, match="dtype"):
            bridge.launch_prepared_conv(hid, x, w, bias=bias_wrong_dt, out=out)
        with pytest.raises(bridge.BridgeError, match="layout"):
            bridge.launch_prepared_conv(hid, x, w, bias=bias_wrong_len, out=out)
        with pytest.raises(bridge.BridgeError, match="requires bias"):
            bridge.launch_prepared_conv(hid, x, w, bias=None, out=out)
        # Equal-span transposed spatial view (H/W swapped)
        x_swapped = x.transpose(1, 2)
        assert x_swapped.shape == x.shape and x_swapped.nbytes == x.nbytes
        with pytest.raises(bridge.BridgeError, match="layout"):
            bridge.launch_prepared_conv(hid, x_swapped, w, bias=bias_ok, out=out)
        # Equal-span different dtype (float16 vs bfloat16)
        with pytest.raises(bridge.BridgeError, match="dtype"):
            bridge.launch_prepared_conv(
                hid, x.to(torch.float16), w, bias=bias_ok, out=out
            )

        # Missing contract metadata must fail closed rather than falling through
        # to the unchecked launcher (even while the native handle is still live).
        from cubecl_torch.runtime.bridge import prepared as _prepared

        _prepared.pop_prepared_contract(dev, hid)
        with pytest.raises(bridge.BridgeError, match="missing prepared conv contract"):
            bridge.launch_prepared_conv(hid, x, w, bias=bias_ok, out=out)
    finally:
        bridge.release_prepared(dev, hid)

    # Released / unknown handle ID also fails closed.
    with pytest.raises(bridge.BridgeError, match="missing prepared conv contract"):
        bridge.launch_prepared_conv(hid, x, w, bias=bias_ok, out=out)

    # 2b. Fused conv runtime cache identity includes epilogue tensor shape/stride/dtype.
    from cubecl_torch.inductor import conv_runtime as _conv_rt

    _conv_rt.clear_conv_caches()
    x_nchw = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
    w_nchw = w.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
    lin_ep = {
        "buffers": [{"dtype": "bfloat16"}],
        "ops": [
            {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["v_acc"]},
            {
                "op": "store",
                "buffer": 0,
                "dtype": "bfloat16",
                "index": {"op": "linear"},
                "args": ["o"],
            },
        ],
    }
    runner = _conv_rt.compile_conv_template(
        op_name="conv2d",
        device_index=dev.index,
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        out_dtype="bfloat16",
        acc_dtype="float32",
        allow_tf32=False,
        epilogue_descriptor=lin_ep,
        epilogue_input_id="v_acc",
    )
    out_nhwc_a = torch.empty((1, 16, 16, 64), device=dev, dtype=dt)
    out_flat_b = torch.empty((1 * 16 * 16 * 64,), device=dev, dtype=dt)
    out_nchw_c = torch.empty((1, 64, 16, 16), device=dev, dtype=dt)
    out_wrong_dt = torch.empty((1, 16, 16, 64), device=dev, dtype=torch.float16)
    runner(x_nchw, w_nchw, (1, 64, 16, 16), (), out_nhwc_a)
    assert len(_conv_rt._FUSED_CONV_HANDLE_CACHE) == 1
    runner(x_nchw, w_nchw, (1, 64, 16, 16), (), out_flat_b)
    assert len(_conv_rt._FUSED_CONV_HANDLE_CACHE) == 2
    runner(x_nchw, w_nchw, (1, 64, 16, 16), (), out_nchw_c)
    assert len(_conv_rt._FUSED_CONV_HANDLE_CACHE) == 3
    with pytest.raises(bridge.BridgeError, match="dtype"):
        runner(x_nchw, w_nchw, (1, 64, 16, 16), (), out_wrong_dt)
    torch.testing.assert_close(out_nhwc_a.reshape(-1), out_flat_b, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        out_nhwc_a.reshape(-1), out_nchw_c.reshape(-1), atol=0.0, rtol=0.0
    )
    _conv_rt.clear_conv_caches()

    # 3. F01 (shared): fused conv inherits injective-write & confinement checks.
    sink_cands = bridge.conv_candidates(
        dev,
        "forward",
        x.shape,
        x.stride(),
        w.shape,
        w.stride(),
        out.shape,
        out.stride(),
        (1, 1),
        (1, 1),
        (1, 1),
        dt,
        dt,
        dt,
        has_sink=True,
    )
    assert sink_cands
    scname = sink_cands[0]["name"]
    const0_desc = {
        "buffers": [{"dtype": "bfloat16"}],
        "ops": [
            {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["v_acc"]},
            {
                "op": "store",
                "buffer": 0,
                "dtype": "bfloat16",
                "index": {"op": "constant", "value": 0},
                "args": ["o"],
            },
        ],
    }
    with pytest.raises(bridge.BridgeError, match="injective"):
        bridge.prepare_fused_conv(
            "forward",
            x,
            w,
            out.shape,
            (1, 1),
            (1, 1),
            (1, 1),
            const0_desc,
            "v_acc",
            [out],
            scname,
        )
