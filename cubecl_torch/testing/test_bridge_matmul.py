"""GPU correctness, alias, split-K, multi-stream, and CUDA graph tests for bridged CubeK matmul."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from cubecl_torch.runtime import bridge

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for bridged matmul tests"
)


def _device():
    return torch.device("cuda", 0)


def _bias_silu_descriptor(n: int, dtype: str = "bfloat16") -> dict:
    """Descriptor for `out = silu(acc + bias[col]).to(dtype)` with explicit
    `acc -> dtype -> acc` boundary matching Inductor `store_output`."""
    return {
        "buffers": [
            {"dtype": dtype},  # 0: bias [N]
            {"dtype": dtype},  # 1: out [M, N]
        ],
        "ops": [
            {
                "id": "b",
                "op": "load",
                "buffer": 0,
                "dtype": dtype,
                "args": [],
                "index": {
                    "op": "mod",
                    "args": [{"op": "linear"}, {"op": "constant", "value": n}],
                },
            },
            {"id": "bf", "op": "cast", "dtype": "float32", "args": ["b"]},
            {"id": "s", "op": "add", "dtype": "float32", "args": ["acc", "bf"]},
            {"id": "r0", "op": "cast", "dtype": dtype, "args": ["s"]},
            {"id": "r1", "op": "cast", "dtype": "float32", "args": ["r0"]},
            {"id": "neg", "op": "neg", "dtype": "float32", "args": ["r1"]},
            {"id": "ex", "op": "exp", "dtype": "float32", "args": ["neg"]},
            {
                "id": "one",
                "op": "constant",
                "dtype": "float32",
                "value": 1.0,
                "args": [],
            },
            {"id": "den", "op": "add", "dtype": "float32", "args": ["one", "ex"]},
            {"id": "sig", "op": "truediv", "dtype": "float32", "args": ["one", "den"]},
            {"id": "silu", "op": "mul", "dtype": "float32", "args": ["r1", "sig"]},
            {"id": "out_v", "op": "cast", "dtype": dtype, "args": ["silu"]},
            {
                "op": "store",
                "buffer": 1,
                "dtype": dtype,
                "index": {"op": "linear"},
                "args": ["out_v"],
            },
        ],
    }


def _cast_fp32_residual_descriptor(
    matmul_out_dtype: str = "bfloat16", *, round_boundary: bool = True
) -> dict:
    """Descriptor for `out_fp32 = (a @ b).to(matmul_out_dtype).to(float32) + res_fp32`."""
    ops = []
    if round_boundary:
        ops.append(
            {"id": "m_low", "op": "cast", "dtype": matmul_out_dtype, "args": ["acc"]}
        )
        ops.append({"id": "m_f32", "op": "cast", "dtype": "float32", "args": ["m_low"]})
        mat_id = "m_f32"
    else:
        mat_id = "acc"
    ops.extend(
        [
            {
                "id": "res",
                "op": "load",
                "buffer": 0,
                "dtype": "float32",
                "args": [],
                "index": {"op": "linear"},
            },
            {"id": "sum", "op": "add", "dtype": "float32", "args": [mat_id, "res"]},
            {
                "op": "store",
                "buffer": 1,
                "dtype": "float32",
                "index": {"op": "linear"},
                "args": ["sum"],
            },
        ]
    )
    return {
        "buffers": [{"dtype": "float32"}, {"dtype": "float32"}],
        "ops": ops,
    }


def test_matmul_candidates_shortlist_and_layouts():
    dev = _device()
    cands = bridge.matmul_candidates(
        dev,
        (256, 512),
        (512, 1),
        (512, 256),
        (1, 512),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_sink=True,
        budget=6,
    )
    assert 1 <= len(cands) <= 6
    assert all(c["supports_sink"] for c in cands)
    assert all(c["predicted_ns"] > 0 for c in cands)

    # FewRows (M=2)
    few = bridge.matmul_candidates(
        dev,
        (2, 512),
        (512, 1),
        (512, 1024),
        (1, 512),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        budget=6,
    )
    assert len(few) >= 1

    # Zero-extent returns empty list cleanly
    assert (
        bridge.matmul_candidates(
            dev,
            (0, 64),
            (64, 1),
            (64, 64),
            (64, 1),
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
        )
        == []
    )

    # Stride-0 on matrix axis is rejected cleanly
    with pytest.raises(bridge.BridgeError, match="stride-0"):
        bridge.matmul_candidates(
            dev,
            (64, 64),
            (0, 1),
            (64, 64),
            (64, 1),
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
        )


@pytest.mark.parametrize(
    "dtype,tf32,atol,rtol",
    [
        (torch.bfloat16, False, 2e-2, 2e-2),
        (torch.float16, False, 1e-2, 1e-2),
        (torch.float32, False, 1e-4, 1e-4),
        (torch.float32, True, 2e-2, 2e-2),
    ],
)
@pytest.mark.parametrize("layout", ["NN", "NT", "TN", "TT", "BMM", "BCAST_RHS"])
def test_prepared_standalone_matmul_dtypes_and_layouts(dtype, tf32, atol, rtol, layout):
    dev = _device()
    torch.manual_seed(42)
    m, n, k, b = 128, 192, 256, 4
    if layout == "NN":
        a = torch.randn(m, k, device=dev, dtype=dtype) * 0.25
        w = torch.randn(k, n, device=dev, dtype=dtype) * 0.25
        out = torch.empty(m, n, device=dev, dtype=dtype)
        ref = a @ w
    elif layout == "NT":
        a = torch.randn(m, k, device=dev, dtype=dtype) * 0.25
        w = (torch.randn(n, k, device=dev, dtype=dtype) * 0.25).t()
        out = torch.empty(m, n, device=dev, dtype=dtype)
        ref = a @ w
    elif layout == "TN":
        a = (torch.randn(k, m, device=dev, dtype=dtype) * 0.25).t()
        w = torch.randn(k, n, device=dev, dtype=dtype) * 0.25
        out = torch.empty(m, n, device=dev, dtype=dtype)
        ref = a @ w
    elif layout == "TT":
        a = (torch.randn(k, m, device=dev, dtype=dtype) * 0.25).t()
        w = (torch.randn(n, k, device=dev, dtype=dtype) * 0.25).t()
        out = torch.empty(m, n, device=dev, dtype=dtype)
        ref = a @ w
    elif layout == "BMM":
        a = torch.randn(b, m, k, device=dev, dtype=dtype) * 0.25
        w = (torch.randn(b, n, k, device=dev, dtype=dtype) * 0.25).transpose(-1, -2)
        out = torch.empty(b, m, n, device=dev, dtype=dtype)
        ref = torch.bmm(a, w)
    else:  # BCAST_RHS
        a = torch.randn(b, m, k, device=dev, dtype=dtype) * 0.25
        w_base = (torch.randn(1, n, k, device=dev, dtype=dtype) * 0.25).transpose(
            -1, -2
        )
        w = w_base.expand(b, k, n)
        out = torch.empty(b, m, n, device=dev, dtype=dtype)
        ref = torch.matmul(a, w_base)

    cands = bridge.matmul_candidates(
        dev,
        a.shape,
        a.stride(),
        w.shape,
        w.stride(),
        dtype,
        dtype,
        dtype,
        reading_tf32=tf32,
        budget=6,
    )
    assert cands, f"no candidates for {dtype} tf32={tf32} {layout}"
    cand = cands[0]
    ws = bridge.get_matmul_workspace(
        dev,
        cand["partials_bytes"] if cand["requires_workspace"] else 0,
        cand["arrivals_bytes"] if cand["requires_workspace"] else 0,
    )
    handle = bridge.prepare_matmul(
        a, w, out, cand["name"], reading_tf32=tf32, workspace=ws
    )
    try:
        assert bridge.launch_prepared_matmul(handle, a, w, out=out, workspace=ws) == 0
        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

        # Warm re-launch with fresh tensors (rebind fast path)
        a2 = a * 0.5
        out2 = torch.empty_like(out)
        assert bridge.launch_prepared_matmul(handle, a2, w, out=out2, workspace=ws) == 0
        torch.testing.assert_close(out2, ref * 0.5, atol=atol, rtol=rtol)
    finally:
        bridge.release_prepared(dev, handle)


def test_prepared_fused_matmul_epilogues_and_rounding_boundary():
    dev = _device()
    torch.manual_seed(7)
    m, n, k = 256, 384, 512
    a = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.25
    w = (torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.25).t()
    bias = torch.randn(n, device=dev, dtype=torch.bfloat16) * 0.25
    out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)

    cands = bridge.matmul_candidates(
        dev,
        a.shape,
        a.stride(),
        w.shape,
        w.stride(),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_sink=True,
        budget=6,
    )
    cand = next(c for c in cands if not c["requires_workspace"])

    # 1. Fused bias + SiLU (vectorized bias[linear % N] load + out[linear] store)
    desc = _bias_silu_descriptor(n, "bfloat16")
    handle = bridge.prepare_fused_matmul(
        a, w, desc, "acc", [bias, out], cand["name"], acc_dtype=torch.float32
    )
    try:
        assert (
            bridge.launch_prepared_matmul(handle, a, w, epilogue_tensors=[bias, out])
            == 0
        )
        ref = torch.nn.functional.silu(torch.addmm(bias, a, w))
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    finally:
        bridge.release_prepared(dev, handle)

    # 2. (a @ b).to(fp32) + res_fp32 enforcing exact BF16 rounding boundary
    res_fp32 = torch.randn(m, n, device=dev, dtype=torch.float32) * 0.25
    out_fp32 = torch.empty(m, n, device=dev, dtype=torch.float32)
    desc_round = _cast_fp32_residual_descriptor("bfloat16", round_boundary=True)
    h_round = bridge.prepare_fused_matmul(
        a,
        w,
        desc_round,
        "acc",
        [res_fp32, out_fp32],
        cand["name"],
        acc_dtype=torch.float32,
    )
    try:
        assert (
            bridge.launch_prepared_matmul(
                h_round, a, w, epilogue_tensors=[res_fp32, out_fp32]
            )
            == 0
        )
        ref_fp32 = (a @ w).to(torch.float32) + res_fp32
        torch.testing.assert_close(out_fp32, ref_fp32, atol=2e-2, rtol=2e-2)
    finally:
        bridge.release_prepared(dev, h_round)

    # 3. In-place aliased residual: res_fp32 += (a @ b).to(bf16).to(fp32)
    res_inplace = res_fp32.clone()
    h_alias = bridge.prepare_fused_matmul(
        a,
        w,
        desc_round,
        "acc",
        [res_inplace, res_inplace],
        cand["name"],
        acc_dtype=torch.float32,
    )
    try:
        assert (
            bridge.launch_prepared_matmul(
                h_alias, a, w, epilogue_tensors=[res_inplace, res_inplace]
            )
            == 0
        )
        torch.testing.assert_close(res_inplace, out_fp32, atol=0.0, rtol=0.0)
    finally:
        bridge.release_prepared(dev, h_alias)


def test_splitk_hypercube_interleaved_cudagraphs_and_multistream():
    dev = _device()
    torch.manual_seed(11)
    m, n, k = 256, 256, 2048
    a1 = (torch.randn(k, m, device=dev, dtype=torch.bfloat16) * 0.1).t()
    b1 = torch.randn(k, n, device=dev, dtype=torch.bfloat16) * 0.1
    a2 = (torch.randn(k, m, device=dev, dtype=torch.bfloat16) * 0.1).t()
    b2 = torch.randn(k, n, device=dev, dtype=torch.bfloat16) * 0.1
    out1 = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
    out2 = torch.empty(m, n, device=dev, dtype=torch.bfloat16)

    cands = bridge.matmul_candidates(
        dev,
        a1.shape,
        a1.stride(),
        b1.shape,
        b1.stride(),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        budget=0,  # full catalog to locate a hypercube split-K candidate
    )
    hyper = next((c for c in cands if c["scope"] == "hypercube"), None)
    assert hyper is not None, "expected at least one hypercube split-K candidate"
    assert hyper["requires_workspace"]

    # Warm up and prepare outside capture on a dedicated stream
    cap_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(cap_stream):
        ws_warm = bridge.get_matmul_workspace(
            dev, hyper["partials_bytes"], hyper["arrivals_bytes"]
        )
        handle = bridge.prepare_matmul(a1, b1, out1, hyper["name"], workspace=ws_warm)
        bridge.launch_prepared_matmul(handle, a1, b1, out=out1, workspace=ws_warm)
        ref1 = out1.clone()
        bridge.launch_prepared_matmul(handle, a2, b2, out=out2, workspace=ws_warm)
        ref2 = out2.clone()
    cap_stream.synchronize()
    torch.testing.assert_close(ref1, a1 @ b1, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(ref2, a2 @ b2, atol=3e-2, rtol=3e-2)

    try:
        # Interleaved two-graph CUDA graph capture & replay sharing self-resetting arrivals
        g1 = torch.cuda.CUDAGraph()
        g2 = torch.cuda.CUDAGraph()
        g1_out = torch.empty_like(out1)
        g2_out = torch.empty_like(out2)

        with torch.cuda.graph(g1, stream=cap_stream):
            ws1 = bridge.get_matmul_workspace(
                dev, hyper["partials_bytes"], hyper["arrivals_bytes"]
            )
            bridge.launch_prepared_matmul(handle, a1, b1, out=g1_out, workspace=ws1)

        with torch.cuda.graph(g2, stream=cap_stream):
            ws2 = bridge.get_matmul_workspace(
                dev, hyper["partials_bytes"], hyper["arrivals_bytes"]
            )
            bridge.launch_prepared_matmul(handle, a2, b2, out=g2_out, workspace=ws2)

        for _ in range(3):
            g1_out.zero_()
            g2_out.zero_()
            g1.replay()
            g2.replay()
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(g1_out, ref1, atol=0.0, rtol=0.0)
            torch.testing.assert_close(g2_out, ref2, atol=0.0, rtol=0.0)

        # Free-threaded multi-stream concurrency: 4 streams simultaneously
        def _worker(idx: int):
            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                la = a1 if idx % 2 == 0 else a2
                lb = b1 if idx % 2 == 0 else b2
                lout = torch.empty_like(out1)
                for _ in range(4):
                    lws = bridge.get_matmul_workspace(
                        dev, hyper["partials_bytes"], hyper["arrivals_bytes"]
                    )
                    bridge.launch_prepared_matmul(
                        handle, la, lb, out=lout, workspace=lws
                    )
            s.synchronize()
            return lout, (ref1 if idx % 2 == 0 else ref2)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, range(4)))
        for got, exp in results:
            torch.testing.assert_close(got, exp, atol=0.0, rtol=0.0)
    finally:
        bridge.release_prepared(dev, handle)


def test_capture_safe_stride0_materialization():
    dev = _device()
    torch.manual_seed(3)
    a_row = torch.randn(1, 128, device=dev, dtype=torch.bfloat16) * 0.25
    a_bcast = a_row.expand(64, 128)  # stride-0 along M!
    w = (torch.randn(128, 128, device=dev, dtype=torch.bfloat16) * 0.25).t()
    out = torch.empty(64, 128, device=dev, dtype=torch.bfloat16)

    a_safe = bridge.materialize_capture_safe_matmul_operand(a_bcast)
    assert a_safe.is_contiguous()
    cands = bridge.matmul_candidates(
        dev,
        a_safe.shape,
        a_safe.stride(),
        w.shape,
        w.stride(),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        budget=4,
    )
    cand = next(c for c in cands if not c["requires_workspace"])
    handle = bridge.prepare_matmul(a_safe, w, out, cand["name"])
    try:
        cap_stream = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(cap_stream):
            bridge.launch_prepared_matmul(handle, a_safe, w, out=out)
        cap_stream.synchronize()

        g = torch.cuda.CUDAGraph()
        g_out = torch.empty_like(out)
        with torch.cuda.graph(g, stream=cap_stream):
            a_mat = bridge.materialize_capture_safe_matmul_operand(a_bcast)
            bridge.launch_prepared_matmul(handle, a_mat, w, out=g_out)
        g_out.zero_()
        g.replay()
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(g_out, a_bcast @ w, atol=2e-2, rtol=2e-2)
    finally:
        bridge.release_prepared(dev, handle)


def test_public_bridge_validation_and_epilogue_write_safety():
    """Regression tests for External Review 2/3 F01 & F02:
    - address confinement, injective writes, and compatible aliased reads in fused epilogues;
    - public launch_prepared_matmul dtype/shape/stride/device/workspace checks;
    - standalone output/input non-aliasing and workspace overlap checks.
    """
    dev = _device()
    torch.manual_seed(17)
    a = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1
    b = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.1
    out = torch.empty(64, 64, device=dev, dtype=torch.bfloat16)

    cands = bridge.matmul_candidates(
        dev,
        a.shape,
        a.stride(),
        b.shape,
        b.stride(),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        budget=4,
    )
    cand = next(c for c in cands if not c["requires_workspace"])

    # 1. Standalone output aliasing lhs/rhs must be refused at prepare.
    with pytest.raises(bridge.BridgeError, match="alias"):
        bridge.prepare_matmul(a, b, a, cand["name"])
    with pytest.raises(bridge.BridgeError, match="alias"):
        bridge.prepare_matmul(a, b, b, cand["name"])

    # 2. Half-specified or CPU workspace must be refused.
    ws_p = torch.empty(4096, dtype=torch.uint8, device=dev)
    ws_a_cpu = torch.zeros(16, dtype=torch.int32)
    with pytest.raises(bridge.BridgeError):
        bridge.prepare_matmul(a, b, out, cand["name"], workspace=(ws_p, None))
    with pytest.raises(bridge.BridgeError):
        bridge.prepare_matmul(a, b, out, cand["name"], workspace=(ws_p, ws_a_cpu))

    # 3. Public launch_prepared_matmul must validate dtype, shape, stride, device, and aliasing.
    hid = bridge.prepare_matmul(a, b, out, cand["name"])
    try:
        # Equal-span transposed tensor (stride (1, 64) vs prepared (64, 1))
        a_t = a.t()
        assert a_t.shape == a.shape and a_t.nbytes == a.nbytes
        with pytest.raises(bridge.BridgeError, match="layout"):
            bridge.launch_prepared_matmul(hid, a_t, b, out=out)

        # Equal-span different dtype (float16 vs bfloat16)
        a_f16 = a.to(torch.float16)
        with pytest.raises(bridge.BridgeError, match="dtype"):
            bridge.launch_prepared_matmul(hid, a_f16, b, out=out)

        # Wrong device (CPU)
        with pytest.raises(bridge.BridgeError, match="CUDA"):
            bridge.launch_prepared_matmul(hid, a.cpu(), b, out=out)

        # Runtime output aliasing input
        with pytest.raises(bridge.BridgeError, match="alias"):
            bridge.launch_prepared_matmul(hid, a, b, out=a)

        # Missing contract metadata must fail closed rather than falling through
        # to the unchecked launcher (even while the native handle is still live).
        from cubecl_torch.runtime.bridge import prepared as _prepared

        _prepared.pop_prepared_contract(dev, hid)
        with pytest.raises(
            bridge.BridgeError, match="missing prepared matmul contract"
        ):
            bridge.launch_prepared_matmul(hid, a, b, out=out)
    finally:
        bridge.release_prepared(dev, hid)

    # Released / unknown handle ID also fails closed.
    with pytest.raises(bridge.BridgeError, match="missing prepared matmul contract"):
        bridge.launch_prepared_matmul(hid, a, b, out=out)

    # 4. Fused epilogue address confinement, injective writes, and aliased read-write races.
    sink_cands = bridge.matmul_candidates(
        dev,
        a.shape,
        a.stride(),
        b.shape,
        b.stride(),
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        has_sink=True,
        budget=4,
    )
    scand = next(c for c in sink_cands if not c["requires_workspace"])

    # 4a. Constant index 0 store (cross-coordinate race) -> refused.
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
        bridge.prepare_fused_matmul(a, b, const0_desc, "v_acc", [out], scand["name"])

    # 4b. Colliding modulo store (`linear % 64` for 4096 elements) -> refused.
    mod_store_desc = {
        "buffers": [{"dtype": "bfloat16"}],
        "ops": [
            {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["v_acc"]},
            {
                "op": "store",
                "buffer": 0,
                "dtype": "bfloat16",
                "index": {
                    "op": "mod",
                    "args": [{"op": "linear"}, {"op": "constant", "value": 64}],
                },
                "args": ["o"],
            },
        ],
    }
    with pytest.raises(bridge.BridgeError, match="injective"):
        bridge.prepare_fused_matmul(a, b, mod_store_desc, "v_acc", [out], scand["name"])

    # 4c. Non-injective broadcast writable epilogue tensor -> refused.
    bcast_out = torch.empty(1, 64, device=dev, dtype=torch.bfloat16).expand(64, 64)
    lin_store_desc = {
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
    with pytest.raises(bridge.BridgeError, match="non-injective"):
        bridge.prepare_fused_matmul(
            a, b, lin_store_desc, "v_acc", [bcast_out], scand["name"]
        )

    # 4d. Undersized load buffer (address confinement) -> refused.
    small_res = torch.randn(32, device=dev, dtype=torch.bfloat16)
    lin_rw_desc = {
        "buffers": [{"dtype": "bfloat16"}, {"dtype": "bfloat16"}],
        "ops": [
            {
                "id": "r",
                "op": "load",
                "buffer": 0,
                "dtype": "bfloat16",
                "index": {"op": "linear"},
                "args": [],
            },
            {"id": "rf", "op": "cast", "dtype": "float32", "args": ["r"]},
            {"id": "s", "op": "add", "dtype": "float32", "args": ["v_acc", "rf"]},
            {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["s"]},
            {
                "op": "store",
                "buffer": 1,
                "dtype": "bfloat16",
                "index": {"op": "linear"},
                "args": ["o"],
            },
        ],
    }
    with pytest.raises(bridge.BridgeError, match="out of bounds"):
        bridge.prepare_fused_matmul(
            a, b, lin_rw_desc, "v_acc", [small_res, out], scand["name"]
        )

    # 4e. Aliased read-write with mismatched load/store index -> refused.
    race_rw_desc = {
        "buffers": [{"dtype": "bfloat16"}, {"dtype": "bfloat16"}],
        "ops": [
            {
                "id": "r",
                "op": "load",
                "buffer": 0,
                "dtype": "bfloat16",
                "index": {
                    "op": "mod",
                    "args": [
                        {
                            "op": "add",
                            "args": [
                                {"op": "linear"},
                                {"op": "constant", "value": 1},
                            ],
                        },
                        {"op": "constant", "value": 4096},
                    ],
                },
                "args": [],
            },
            {"id": "rf", "op": "cast", "dtype": "float32", "args": ["r"]},
            {"id": "s", "op": "add", "dtype": "float32", "args": ["v_acc", "rf"]},
            {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["s"]},
            {
                "op": "store",
                "buffer": 1,
                "dtype": "bfloat16",
                "index": {"op": "linear"},
                "args": ["o"],
            },
        ],
    }
    with pytest.raises(bridge.BridgeError, match="load index does not match store"):
        bridge.prepare_fused_matmul(
            a, b, race_rw_desc, "v_acc", [out, out], scand["name"]
        )
