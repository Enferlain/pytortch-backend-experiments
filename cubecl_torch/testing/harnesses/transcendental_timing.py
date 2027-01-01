"""Device time of transcendental and activation kernels under CubeCL and Inductor+Triton.

Dual-GPU timing qualification for OpenSpec transcendental-float-math (bead 4x9.3):
measures 14 representative 4M-element float32 kernels (exp2, expm1, log2, log10,
tanh, sigmoid, erf, erfc, erfinv, lgamma, pow, hypot, gelu, silu) using the
established alternating-round PyTorch profiler protocol from ``extrema_timing``::

    .venv/bin/python -m cubecl_torch.testing.harnesses.transcendental_timing run \\
        --rounds 3 --gpu 3080 \\
        --out cubecl_torch/testing/results/transcendental-timing-3080.json
"""

import argparse
import os
import sys

from cubecl_torch.testing.harnesses import extrema_timing
from cubecl_torch.testing.harnesses.extrema_timing import CALLS, DEVICES, PYTHON

SIZES = {"large": 1 << 22}


def graphs(torch):
    import torch.nn.functional as F

    def unary_unit(op):
        def make(n):
            # Values strictly in (-0.95, 0.95) so erfinv/atanh/asin stay finite.
            x = torch.rand(n, device="cuda") * 1.9 - 0.95
            return op, (x,)

        return make

    def unary_pos(op):
        def make(n):
            x = torch.rand(n, device="cuda") * 10.0 + 0.1
            return op, (x,)

        return make

    def unary_norm(op):
        def make(n):
            x = torch.randn(n, device="cuda") * 2.0
            return op, (x,)

        return make

    def pow_case(n):
        a = torch.rand(n, device="cuda") * 4.0 + 0.2
        b = torch.randn(n, device="cuda") * 2.0
        return torch.pow, (a, b)

    def hypot_case(n):
        a = torch.randn(n, device="cuda") * 10.0
        b = torch.randn(n, device="cuda") * 10.0
        return torch.hypot, (a, b)

    return {
        "exp2": unary_norm(torch.exp2),
        "expm1": unary_norm(torch.expm1),
        "log2": unary_pos(torch.log2),
        "log10": unary_pos(torch.log10),
        "tanh": unary_norm(torch.tanh),
        "sigmoid": unary_norm(torch.sigmoid),
        "erf": unary_norm(torch.erf),
        "erfc": unary_norm(torch.erfc),
        "erfinv": unary_unit(torch.erfinv),
        "lgamma": unary_pos(torch.lgamma),
        "pow": pow_case,
        "hypot": hypot_case,
        "gelu": unary_norm(F.gelu),
        "silu": unary_norm(F.silu),
    }


def measure(backend, gpu):
    if backend == "cubecl":
        import cubecl_torch.inductor as ci

        ci.install()
        compile_backend = ci.compile_backend
    else:
        compile_backend = "inductor"
    import torch
    from torch.profiler import ProfilerActivity, profile

    device = next(
        i
        for i in range(torch.cuda.device_count())
        if torch.cuda.get_device_name(i) == DEVICES[gpu]
    )
    torch.cuda.set_device(device)
    spin = extrema_timing.spin_for(torch)
    spin(3.0)
    selected = os.environ.get("CUBECL_TIMING_CASES")
    only = {c.strip() for c in selected.split(",") if c.strip()} if selected else None
    results = {}
    for name, make in graphs(torch).items():
        if only is not None and name not in only:
            continue
        for size, n in SIZES.items():
            torch._dynamo.reset()
            torch.manual_seed(0)
            fn, args = make(n)
            f = torch.compile(fn, backend=compile_backend)
            for _ in range(20):
                f(*args)
            spin(0.5)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(CALLS):
                    f(*args)
                torch.cuda.synchronize()
            total = sum(
                e.device_time
                for e in prof.events()
                if e.device_type.name == "CUDA" and e.device_time > 0
            )
            results[f"{name}-{size}"] = total / CALLS
    return {"backend": backend, "device": DEVICES[gpu], "us": results}


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure")
    m.add_argument("backend", choices=sorted(PYTHON))
    m.add_argument("gpu", choices=sorted(DEVICES))
    r = sub.add_parser("run")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--out", required=True)
    r.add_argument("--gpu", choices=sorted(DEVICES), default="3080")
    args = parser.parse_args(argv)
    if args.command == "measure":
        import json

        print(json.dumps(measure(args.backend, args.gpu)))
        return 0
    summary = extrema_timing.run(
        args.rounds,
        args.out,
        args.gpu,
        module="cubecl_torch.testing.harnesses.transcendental_timing",
    )
    for case, row in summary.items():
        print(case, row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
