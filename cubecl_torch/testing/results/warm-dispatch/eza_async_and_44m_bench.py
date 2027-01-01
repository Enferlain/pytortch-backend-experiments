"""Reproducible Checkpoint 3 qualification benchmark for native-vectorcall-dispatch (eza)
and bead 44m default non-CUDA-graph matmul policy re-evaluation.

Measures on pinned GPU (`--device 3080` / `3090`):
  1. Matmul standalone & fused template wrapper latency (FAST_DISPATCH=1 vs 0).
  2. Conv2d standalone & fused template wrapper latency (FAST_DISPATCH=1 vs 0).
  3. 8-layer async pointwise+LayerNorm block (add + LN x 8): CubeCL fast vs slow vs Triton.
  4. 8-layer async fused matmul block (8x silu(addmm(b, x, w)) + res) at B=256 and B=1024,
     in BOTH non-CUDA-graph and CUDA-graph (`reduce-overhead`) modes, comparing:
       - default_fused (current default policy -> fused CubeK matmul template)
       - conservative_cublas_epi (cuBLAS ExternKernelOut + fast-dispatched CubeCL epilogue)
       - Inductor+Triton reference (in `--mode triton` subprocess)
  5. Representative compiled training step (4-layer BF16 MLP+LayerNorm fwd+bwd+AdamW).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def _pick_device(spec: str) -> torch.device:
    if spec.startswith("cuda:"):
        return torch.device(spec)
    for idx in range(torch.cuda.device_count()):
        if spec.lower() in torch.cuda.get_device_name(idx).lower():
            return torch.device(f"cuda:{idx}")
    raise RuntimeError(f"no CUDA device matching {spec!r}")


def _warmup_clocks(dev: torch.device, seconds: float = 0.25) -> None:
    with torch.cuda.device(dev):
        a = torch.ones((2048, 2048), device=dev, dtype=torch.bfloat16) * 0.01
        b = torch.ones((2048, 2048), device=dev, dtype=torch.bfloat16) * 0.01
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < seconds:
            for _ in range(8):
                torch.mm(a, b)
            torch.cuda.synchronize(dev)


def _time_wall_us(fn, dev: torch.device, *, rounds: int = 7, iters: int = 40) -> dict:
    for _ in range(5):
        fn()
    torch.cuda.synchronize(dev)
    samples = []
    for _ in range(rounds):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(dev)
        dt = (time.perf_counter() - t0) * 1e6 / iters
        samples.append(dt)
    samples.sort()
    return {
        "median_us": round(statistics.median(samples), 3),
        "min_us": round(samples[0], 3),
        "max_us": round(samples[-1], 3),
        "rounds": rounds,
        "iters": iters,
    }


def _bench_template_wrappers(dev: torch.device) -> dict:
    import cubecl_torch.inductor as ci

    ci.install()
    from cubecl_torch.inductor import conv_runtime as cr
    from cubecl_torch.inductor import matmul_runtime as mr
    from cubecl_torch.inductor.templates import (
        force_cubecl_conv_template,
        force_cubecl_matmul_template,
    )

    dev_idx = dev.index
    mr.clear_matmul_caches()
    cr.clear_conv_caches()
    out: dict = {}

    # 1. Matmul standalone
    a = torch.randn((256, 512), device=dev, dtype=torch.bfloat16) * 0.05
    b = torch.randn((512, 512), device=dev, dtype=torch.bfloat16) * 0.05
    mm_o = torch.empty((256, 512), device=dev, dtype=torch.bfloat16)
    mm_runner = mr.compile_matmul_template(
        op_name="mm", device_index=dev_idx, out_dtype=torch.bfloat16
    )
    mm_runner(a, b, mm_o)
    torch.cuda.synchronize(dev)
    out["matmul_standalone_wrapper"] = _time_wall_us(
        lambda: mm_runner(a, b, mm_o), dev, rounds=7, iters=100
    )
    out["matmul_standalone_stats"] = mm_runner._fast_stats()

    # 2. Matmul fused (addmm + silu + residual)
    captured = []
    orig_cm = mr.compile_matmul_template

    def spy_cm(*args, **kwargs):
        r = orig_cm(*args, **kwargs)
        if kwargs.get("epilogue_descriptor") is not None:
            captured.append(r)
        return r

    bias = torch.randn((512,), device=dev, dtype=torch.bfloat16) * 0.05
    res = torch.randn((256, 512), device=dev, dtype=torch.bfloat16) * 0.05

    def fused_mm(bi, x, y, r):
        return F.silu(torch.addmm(bi, x, y)) + r

    mr.compile_matmul_template = spy_cm
    try:
        with force_cubecl_matmul_template(True):
            c_mm = torch.compile(fused_mm, backend=ci.compile_backend)
            _ = c_mm(bias, a, b, res)
        torch.cuda.synchronize(dev)
    finally:
        mr.compile_matmul_template = orig_cm
    out["matmul_fused_e2e"] = _time_wall_us(
        lambda: c_mm(bias, a, b, res), dev, rounds=7, iters=100
    )
    if captured:
        out["matmul_fused_stats"] = captured[0]._fast_stats()

    # 3. Conv2d standalone (channels-last)
    cx = (torch.randn((2, 64, 32, 32), device=dev, dtype=torch.bfloat16) * 0.05).to(
        memory_format=torch.channels_last
    )
    cw = (torch.randn((64, 64, 3, 3), device=dev, dtype=torch.bfloat16) * 0.05).to(
        memory_format=torch.channels_last
    )
    co = torch.empty(
        (2, 64, 32, 32),
        device=dev,
        dtype=torch.bfloat16,
        memory_format=torch.channels_last,
    )
    conv_runner = cr.compile_conv_template(
        op_name="conv2d",
        device_index=dev_idx,
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        out_dtype="bfloat16",
    )
    conv_runner(cx, cw, co)
    torch.cuda.synchronize(dev)
    out["conv_standalone_wrapper"] = _time_wall_us(
        lambda: conv_runner(cx, cw, co), dev, rounds=7, iters=100
    )
    out["conv_standalone_stats"] = conv_runner._fast_stats()

    # 4. Conv2d fused (conv2d + bias + silu + residual)
    captured_c = []
    orig_cc = cr.compile_conv_template

    def spy_cc(*args, **kwargs):
        r = orig_cc(*args, **kwargs)
        if kwargs.get("epilogue_descriptor") is not None:
            captured_c.append(r)
        return r

    cb = torch.randn((64,), device=dev, dtype=torch.bfloat16) * 0.05
    cres = (torch.randn((2, 64, 32, 32), device=dev, dtype=torch.bfloat16) * 0.05).to(
        memory_format=torch.channels_last
    )

    def fused_cv(inp, wt, bi, r):
        return F.silu(F.conv2d(inp, wt, bi, padding=1)) + r

    cr.compile_conv_template = spy_cc
    try:
        with force_cubecl_conv_template(True):
            c_cv = torch.compile(fused_cv, backend=ci.compile_backend)
            _ = c_cv(cx, cw, cb, cres)
        torch.cuda.synchronize(dev)
    finally:
        cr.compile_conv_template = orig_cc
    out["conv_fused_e2e"] = _time_wall_us(
        lambda: c_cv(cx, cw, cb, cres), dev, rounds=7, iters=100
    )
    if captured_c:
        out["conv_fused_stats"] = captured_c[0]._fast_stats()

    return out


def _bench_async_blocks(dev: torch.device, mode: str) -> dict:
    if mode == "cubecl":
        import cubecl_torch.inductor as ci

        ci.install()
        from cubecl_torch.inductor import templates as _tpl

        backend_default = ci.compile_backend
        backend_cg = ci.configure_backend(mode="reduce-overhead")
    else:
        backend_default = "inductor"
        backend_cg = "inductor"

    results: dict = {}

    # 1. 8-layer async pointwise + LayerNorm (add + LN x 8)
    x0 = torch.randn((32, 1024), device=dev, dtype=torch.float32)
    ws = [torch.randn((1024,), device=dev, dtype=torch.float32) for _ in range(8)]
    bs = [torch.randn((1024,), device=dev, dtype=torch.float32) for _ in range(8)]
    adds = [torch.randn((32, 1024), device=dev, dtype=torch.float32) for _ in range(8)]

    def ln8(x):
        h = x
        for i in range(8):
            h = F.layer_norm(h + adds[i], (1024,), ws[i], bs[i], 1e-5)
        return h

    torch._dynamo.reset()
    c_ln8 = torch.compile(ln8, backend=backend_default)
    ref_ln8 = ln8(x0)
    got_ln8 = c_ln8(x0)
    torch.cuda.synchronize(dev)
    torch.testing.assert_close(got_ln8, ref_ln8, rtol=2e-3, atol=2e-3)
    results["async_8layer_add_ln"] = _time_wall_us(
        lambda: c_ln8(x0), dev, rounds=7, iters=60
    )

    # 2. 8-layer async fused matmul block (bead 44m evaluation) at B=256 and B=1024
    #    Shapes: 8x (silu(addmm(b, x, w)) + x), hidden=1024, BF16
    results["async_8layer_matmul_44m"] = {}
    for B in (256, 1024):
        H = 1024
        xm = torch.randn((B, H), device=dev, dtype=torch.bfloat16) * 0.05
        wms = [
            torch.randn((H, H), device=dev, dtype=torch.bfloat16) * 0.03
            for _ in range(8)
        ]
        bms = [
            torch.randn((H,), device=dev, dtype=torch.bfloat16) * 0.01 for _ in range(8)
        ]

        def mm8(x, _wms=wms, _bms=bms):
            h = x
            for i in range(8):
                h = F.silu(torch.addmm(_bms[i], h, _wms[i])) + h
            return h

        b_res: dict = {}
        ref_mm8 = mm8(xm)
        if mode == "cubecl":
            # 2a. Non-CUDA-graph: forced fused CubeK vs conservative default (cuBLAS + CubeCL epilogue)
            with _tpl.force_cubecl_matmul_template(True):
                torch._dynamo.reset()
                c_def = torch.compile(mm8, backend=backend_default)
                got_d = c_def(xm)
                torch.cuda.synchronize(dev)
                torch.testing.assert_close(got_d, ref_mm8, rtol=5e-2, atol=5e-2)
                b_res["eager_forced_fused"] = _time_wall_us(
                    lambda _fn=c_def, _x=xm: _fn(_x), dev, rounds=7, iters=40
                )

            torch._dynamo.reset()
            c_cons = torch.compile(mm8, backend=backend_default)
            got_c = c_cons(xm)
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(got_c, ref_mm8, rtol=5e-2, atol=5e-2)
            b_res["eager_default_cublas_epi"] = _time_wall_us(
                lambda _fn=c_cons, _x=xm: _fn(_x), dev, rounds=7, iters=40
            )

            # 2b. CUDA-graph mode: default (already conservative under cudagraphs) vs forced fused
            torch._dynamo.reset()
            c_cg_def = torch.compile(mm8, backend=backend_cg)
            got_cgd = c_cg_def(xm)
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(got_cgd, ref_mm8, rtol=5e-2, atol=5e-2)
            b_res["cudagraph_default_cublas_epi"] = _time_wall_us(
                lambda _fn=c_cg_def, _x=xm: _fn(_x), dev, rounds=7, iters=60
            )

            with _tpl.force_cubecl_matmul_template(True):
                torch._dynamo.reset()
                c_cg_fused = torch.compile(mm8, backend=backend_cg)
                got_cgf = c_cg_fused(xm)
                torch.cuda.synchronize(dev)
                torch.testing.assert_close(got_cgf, ref_mm8, rtol=5e-2, atol=5e-2)
                b_res["cudagraph_forced_fused"] = _time_wall_us(
                    lambda _fn=c_cg_fused, _x=xm: _fn(_x), dev, rounds=7, iters=60
                )
        else:
            torch._dynamo.reset()
            c_tr = torch.compile(mm8, backend="inductor")
            _ = c_tr(xm)
            torch.cuda.synchronize(dev)
            b_res["triton_eager"] = _time_wall_us(
                lambda _fn=c_tr, _x=xm: _fn(_x), dev, rounds=7, iters=40
            )
            torch._dynamo.reset()
            c_tr_cg = torch.compile(mm8, backend="inductor", mode="reduce-overhead")
            _ = c_tr_cg(xm)
            torch.cuda.synchronize(dev)
            b_res["triton_cudagraph"] = _time_wall_us(
                lambda _fn=c_tr_cg, _x=xm: _fn(_x), dev, rounds=7, iters=60
            )
        results["async_8layer_matmul_44m"][f"B={B}"] = b_res

    # 3. Representative training step (4-layer BF16 MLP+LayerNorm fwd+bwd+AdamW)
    torch.manual_seed(42)
    B_tr, H_tr = 128, 512

    class _MLPBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norms = torch.nn.ModuleList(
                [torch.nn.LayerNorm(H_tr) for _ in range(4)]
            )
            self.fcs = torch.nn.ModuleList(
                [torch.nn.Linear(H_tr, H_tr) for _ in range(4)]
            )

        def forward(self, x):
            h = x
            for norm, fc in zip(self.norms, self.fcs, strict=True):
                h = h + F.silu(fc(norm(h)))
            return h

    model = _MLPBlock().to(device=dev, dtype=torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
    x_tr = torch.randn((B_tr, H_tr), device=dev, dtype=torch.bfloat16)
    target_tr = torch.randn((B_tr, H_tr), device=dev, dtype=torch.bfloat16)

    torch._dynamo.reset()
    c_model = torch.compile(model, backend=backend_default)

    def train_step():
        opt.zero_grad(set_to_none=True)
        out_t = c_model(x_tr)
        loss = F.mse_loss(out_t, target_tr)
        loss.backward()
        opt.step()
        return loss

    for _ in range(3):
        loss0 = train_step()
    torch.cuda.synchronize(dev)
    assert torch.isfinite(loss0).item()
    results["train_step_4layer_mlp_ln"] = _time_wall_us(
        train_step, dev, rounds=7, iters=20
    )
    results["gil_enabled"] = (
        sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else None
    )
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="3080")
    ap.add_argument("--mode", choices=("cubecl", "triton"), default="cubecl")
    ap.add_argument("--include-slow", action="store_true")
    ap.add_argument("--with-triton", action="store_true")
    ap.add_argument(
        "--triton-python",
        default="/home/imi/Projects/sd-scripts/.venv-wsl/bin/python",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = _pick_device(args.device)
    torch.cuda.set_device(dev)
    _warmup_clocks(dev)

    payload: dict = {
        "device": torch.cuda.get_device_name(dev),
        "mode": args.mode,
        "fast_dispatch_env": os.environ.get("CUBECL_TORCH_FAST_DISPATCH", "1"),
    }
    if args.mode == "cubecl":
        payload["templates"] = _bench_template_wrappers(dev)
    payload["async_and_44m"] = _bench_async_blocks(dev, args.mode)

    if args.include_slow and args.mode == "cubecl":
        env = dict(os.environ, CUBECL_TORCH_FAST_DISPATCH="0")
        proc = subprocess.run(
            [sys.executable, __file__, "--device", args.device, "--mode", "cubecl"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        payload["cubecl_fast_dispatch_0"] = json.loads(proc.stdout)

    if args.with_triton and args.mode == "cubecl":
        proc = subprocess.run(
            [
                args.triton_python,
                __file__,
                "--device",
                args.device,
                "--mode",
                "triton",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload["triton"] = json.loads(proc.stdout)

    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
