"""Device time of representative 4M-element narrow-integer kernels under CubeCL
and Inductor+Triton (OpenSpec narrow-integer-storage, bead 4x9.11.1 Task 4.1).

Follows ``integer_timing`` / ``extrema_timing``: one process measures one
backend, summing generated CUDA kernel device time per call (PyTorch profiler)
over ``CALLS`` back-to-back calls after clock warm-up; backends alternate over
rounds::

    .venv/bin/python -m cubecl_torch.testing.narrow_integer_timing run \\
        --rounds 3 --gpu 3080 \\
        --out cubecl_torch/testing/results/coverage-families/narrow-integer-storage-3080.json
"""

import argparse
import sys

from cubecl_torch.testing import extrema_timing
from cubecl_torch.testing.extrema_timing import CALLS, DEVICES, PYTHON

N = 1 << 22  # 4M elements


def graphs(torch):
    def int32_add_mul():
        a = torch.randint(-10000, 10000, (N,), device="cuda", dtype=torch.int32)
        b = torch.randint(-10000, 10000, (N,), device="cuda", dtype=torch.int32)
        return lambda x, y: (x + y) * 3, (a, b)

    def int16_add_mul():
        a = torch.randint(-1000, 1000, (N,), device="cuda", dtype=torch.int16)
        b = torch.randint(-1000, 1000, (N,), device="cuda", dtype=torch.int16)
        return lambda x, y: (x + y) * 3, (a, b)

    def int8_add_mul():
        a = torch.randint(-50, 50, (N,), device="cuda", dtype=torch.int8)
        b = torch.randint(-50, 50, (N,), device="cuda", dtype=torch.int8)
        return lambda x, y: (x + y) * 3, (a, b)

    def uint8_add():
        a = torch.randint(0, 200, (N,), device="cuda", dtype=torch.uint8)
        b = torch.randint(0, 200, (N,), device="cuda", dtype=torch.uint8)
        return lambda x, y: x + y, (a, b)

    def uint8_dequant_f16():
        x = torch.randint(0, 256, (N,), device="cuda", dtype=torch.uint8)
        return lambda t: (t.to(torch.float32) * 0.015625 - 2.0).to(torch.float16), (x,)

    def f32_to_int8():
        x = torch.randn(N, device="cuda", dtype=torch.float32) * 50.0
        return lambda t: t.to(torch.int8), (x,)

    def frexp_f32_direct():
        x = torch.randn(N, device="cuda", dtype=torch.float32)
        return torch.frexp, (x,)

    def int8_sum_rows():
        x = torch.randint(-50, 50, (1024, 4096), device="cuda", dtype=torch.int8)
        return lambda t: t.float().sum(-1), (x,)

    return {
        "int32_add_mul": int32_add_mul,
        "int16_add_mul": int16_add_mul,
        "int8_add_mul": int8_add_mul,
        "uint8_add": uint8_add,
        "uint8_dequant_f16": uint8_dequant_f16,
        "f32_to_int8": f32_to_int8,
        "frexp_f32_direct": frexp_f32_direct,
        "int8_sum_rows": int8_sum_rows,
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
    results = {}
    for name, make in graphs(torch).items():
        torch._dynamo.reset()
        torch.manual_seed(0)
        fn, args = make()
        f = torch.compile(fn, backend=compile_backend)
        for _ in range(20):  # compile, first-use tuning, warm-up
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
        results[name] = total / CALLS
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
        module="cubecl_torch.testing.narrow_integer_timing",
    )
    for case, row in summary.items():
        print(case, row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
