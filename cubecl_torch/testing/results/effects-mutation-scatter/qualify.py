"""Dual-GPU CUPTI intrinsic parity & VRAM qualification harness for effects-mutation-scatter.

Run sequentially on RTX 3080 (cuda:1) and RTX 3090 (cuda:0) across both CubeCL (.venv)
and Inductor+Triton (/home/imi/Projects/sd-scripts/.venv-wsl/bin/python):

  .venv/bin/python cubecl_torch/testing/results/effects-mutation-scatter/qualify.py --backend cubecl --device 1 --out ...
  /home/imi/Projects/sd-scripts/.venv-wsl/bin/python cubecl_torch/testing/results/effects-mutation-scatter/qualify.py --backend triton --device 1 --out ...
"""

import argparse
import json
import sys
from pathlib import Path


def _is_generated_kernel(name: str, backend: str) -> bool:
    if backend == "triton":
        return "triton_" in name
    return (
        (
            "cubecl" in name.lower()
            or "kernel_" in name
            or "pointwise" in name
            or "reduce" in name
            or "compose" in name
            or "elementwise" in name
            or name.startswith("entry_")
        )
        and "cublas" not in name.lower()
        and "cutlass" not in name.lower()
        and "ampere_" not in name.lower()
        and "gemm" not in name.lower()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cubecl", "triton"), required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.backend == "cubecl":
        from cubecl_torch import inductor as ci

        ci.install()
        compile_backend = ci.compile_backend
    else:
        compile_backend = "inductor"

    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda", args.device)
    torch.cuda.set_device(dev)
    gpu_name = torch.cuda.get_device_name(dev)

    # Clock warm-up helper run right before each case's CUPTI capture so
    # compilation pauses never leave the GPU in P8 (210 MHz) idle clocks.
    a_warm = torch.randn(2048, 2048, device=dev)
    b_warm = torch.randn(2048, 2048, device=dev)

    def warm_clocks():
        for _ in range(25):
            _ = a_warm @ b_warm
        torch.cuda.synchronize(dev)

    warm_clocks()

    def adamw_step(p, g, m, v):
        p.mul_(0.99999)
        m.mul_(0.9).add_(g, alpha=0.1)
        v.mul_(0.999).addcmul_(g, g, value=0.001)
        denom = (v.sqrt() / 0.1).add_(1e-8)
        p.addcdiv_(m, denom, value=-0.01)

    def mlp_chain(x, w1, w2, w3):
        h1 = F.silu(x @ w1) + 0.5
        h2 = F.gelu(h1 @ w2) * 1.25
        return torch.tanh(h2 @ w3) - 0.25

    N4 = 4 * 1024 * 1024
    N1 = 1024 * 1024
    M = 1024
    torch.manual_seed(0)

    cases = [
        (
            "adamw_4m_f32",
            adamw_step,
            lambda: (
                torch.randn(N4, device=dev),
                torch.randn(N4, device=dev),
                torch.randn(N4, device=dev),
                torch.rand(N4, device=dev) + 0.01,
            ),
            True,
        ),
        (
            "add_4m_f32",
            lambda x: x.add_(1.0),
            lambda: (torch.randn(N4, device=dev),),
            True,
        ),
        (
            "add_4m_f16",
            lambda x: x.add_(1.0),
            lambda: (torch.randn(N4, device=dev, dtype=torch.float16),),
            True,
        ),
        (
            "scatter_1m_f32",
            lambda b, i, s: b.scatter_add(0, i, s),
            lambda: (
                torch.zeros(65536, device=dev, dtype=torch.float32),
                torch.randint(0, 65536, (N1,), device=dev, dtype=torch.int64),
                torch.randn(N1, device=dev, dtype=torch.float32),
            ),
            False,
        ),
        (
            "scatter_1m_f64",
            lambda b, i, s: b.scatter_add(0, i, s),
            lambda: (
                torch.zeros(65536, device=dev, dtype=torch.float64),
                torch.randint(0, 65536, (N1 // 4,), device=dev, dtype=torch.int64),
                torch.randn(N1 // 4, device=dev, dtype=torch.float64),
            ),
            False,
        ),
        (
            "scatter_1m_f16",
            lambda b, i, s: b.scatter_add(0, i, s),
            lambda: (
                torch.zeros(65536, device=dev, dtype=torch.float16),
                torch.randint(0, 65536, (N1,), device=dev, dtype=torch.int64),
                torch.randn(N1, device=dev, dtype=torch.float16),
            ),
            False,
        ),
        (
            "scatter_1m_i32",
            lambda b, i, s: b.scatter_add(0, i, s),
            lambda: (
                torch.zeros(65536, device=dev, dtype=torch.int32),
                torch.randint(0, 65536, (N1,), device=dev, dtype=torch.int64),
                torch.randint(-3, 4, (N1,), device=dev, dtype=torch.int32),
            ),
            False,
        ),
        (
            "masked_scatter_1m_f32",
            lambda d, m, s: d.masked_scatter(m, s),
            lambda: (
                torch.randn(N1, device=dev),
                torch.rand(N1, device=dev) > 0.5,
                torch.randn(N1, device=dev),
            ),
            False,
        ),
        (
            "mlp_chain_1024",
            mlp_chain,
            lambda: (
                torch.randn(M, M, device=dev),
                torch.randn(M, M, device=dev) * 0.02,
                torch.randn(M, M, device=dev) * 0.02,
                torch.randn(M, M, device=dev) * 0.02,
            ),
            False,
        ),
        (
            "layernorm_after_mm",
            lambda a, w: F.layer_norm(a @ w, (1024,)),
            lambda: (
                torch.randn(1024, 1024, device=dev),
                torch.randn(1024, 1024, device=dev) * 0.02,
            ),
            False,
        ),
        (
            "softmax_after_mm",
            lambda a, w: F.softmax(a @ w, dim=-1),
            lambda: (
                torch.randn(1024, 1024, device=dev),
                torch.randn(1024, 1024, device=dev) * 0.02,
            ),
            False,
        ),
        (
            "groupnorm_after_act",
            lambda x: F.group_norm(F.silu(x), 32),
            lambda: (torch.randn(8, 64, 32, 32, device=dev),),
            False,
        ),
        (
            "var_mean_after_mm",
            lambda a, w: torch.var_mean(a @ w, dim=-1),
            lambda: (
                torch.randn(1024, 1024, device=dev),
                torch.randn(1024, 1024, device=dev) * 0.02,
            ),
            False,
        ),
    ]

    results = {}
    for name, fn, mk_args, _mut in cases:
        torch._dynamo.reset()
        inputs = mk_args()
        compiled = torch.compile(fn, backend=compile_backend)
        for _ in range(args.warmup):
            _ = compiled(*inputs)
        torch.cuda.synchronize(dev)

        # Peak VRAM delta for one warm invocation.
        torch.cuda.reset_peak_memory_stats(dev)
        base_mem = torch.cuda.memory_allocated(dev)
        _ = compiled(*inputs)
        torch.cuda.synchronize(dev)
        peak_delta_bytes = torch.cuda.max_memory_allocated(dev) - base_mem

        # Boost GPU clocks right before CUPTI capture, then re-warm case cache.
        warm_clocks()
        for _ in range(5):
            _ = compiled(*inputs)
        torch.cuda.synchronize(dev)

        # CUPTI intrinsic GPU kernel durations.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            for _ in range(args.iters):
                _ = compiled(*inputs)
            torch.cuda.synchronize(dev)

        gen_us = 0.0
        all_us = 0.0
        gen_names = []
        for evt in prof.key_averages():
            dt = getattr(evt, "self_device_time_total", 0.0)
            if dt <= 0:
                continue
            all_us += dt / args.iters
            if _is_generated_kernel(evt.key, args.backend):
                gen_us += dt / args.iters
                gen_names.append((evt.key, round(dt / args.iters, 3), evt.count))

        results[name] = {
            "gen_us": round(gen_us, 3),
            "all_us": round(all_us, 3),
            "peak_delta_bytes": int(peak_delta_bytes),
            "gen_kernels": gen_names,
        }
        print(
            f"[{args.backend} {gpu_name}] {name:24s} gen={gen_us:8.2f} us  "
            f"all={all_us:8.2f} us  peak={peak_delta_bytes / (1024 * 1024):6.2f} MiB",
            flush=True,
        )

    payload = {
        "backend": args.backend,
        "device": args.device,
        "gpu_name": gpu_name,
        "python": sys.version,
        "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: True)(),
        "iters": args.iters,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
