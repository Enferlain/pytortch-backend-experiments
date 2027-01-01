"""Inductor+Triton and eager CUDA reference outputs for the transcendental family
(OpenSpec transcendental-float-math, spec float-transcendental, bead 4x9.3).

Covers all 23 newly supported transcendental operations across float32, float16,
and bfloat16:
  pow, exp2, expm1, log2, log10, log1p,
  tan, tanh, sigmoid, sinh, cosh,
  asin, acos, atan, atan2, asinh, acosh, atanh,
  erf, erfc, erfinv, lgamma, hypot.

Inputs are rebuilt deterministically from seeds with the CPU generator and fixed
special-value tables, so only their SHA-256 digest and the recorded outputs
(Inductor+Triton, eager CUDA, and float64 truth) are stored.

Regenerate the reference data file with the Triton environment from the repo root::

    /home/imi/Projects/sd-scripts/.venv-wsl/bin/python -m cubecl_torch.testing.harnesses.transcendental_reference

Imports only torch and stdlib: the CubeCL backend never loads here.
"""

import hashlib
import io
import itertools
import sys
from pathlib import Path

import torch

DATA = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "transcendental-float-math"
    / "transcendental-reference.pt"
)
FLOATS = (torch.float32, torch.float16, torch.bfloat16)
N = 2048
INF, NAN = float("inf"), float("nan")
BITS = {
    torch.float32: torch.int32,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
}

UNARIES = (
    "exp2",
    "expm1",
    "log2",
    "log10",
    "log1p",
    "tan",
    "tanh",
    "sigmoid",
    "sinh",
    "cosh",
    "asin",
    "acos",
    "atan",
    "asinh",
    "acosh",
    "atanh",
    "erf",
    "erfc",
    "erfinv",
    "lgamma",
)
BINARIES = ("pow", "atan2", "hypot")
ALL_OPS = (*UNARIES, *BINARIES)


def name(dtype):
    return str(dtype).removeprefix("torch.")


def generator(seed):
    return torch.Generator().manual_seed(seed)


def bits(t):
    return t.view(BITS[t.dtype])


def signed_nans(dtype):
    raw = {
        torch.float32: [0x7FC00000, -0x400000],
        torch.float16: [0x7E00, -0x200],
        torch.bfloat16: [0x7FC0, -0x40],
    }[dtype]
    return torch.tensor(raw, dtype=BITS[dtype]).view(dtype)


def smallest_subnormal(dtype):
    info = torch.finfo(dtype)
    return info.smallest_normal * info.eps


def largest_subnormal(dtype):
    info = torch.finfo(dtype)
    return info.smallest_normal - smallest_subnormal(dtype)


def values(dtype, xs):
    return torch.tensor(xs, dtype=torch.float32).to(dtype)


def pad(head, tail):
    return torch.cat([head, tail[: N - len(head)]])


def unary_head(dtype):
    info = torch.finfo(dtype)
    sub = smallest_subnormal(dtype)
    lsub = largest_subnormal(dtype)
    eps = info.eps
    xs = [
        -0.0,
        0.0,
        INF,
        -INF,
        sub,
        -sub,
        lsub,
        -lsub,
        info.smallest_normal,
        -info.smallest_normal,
        info.max,
        -info.max,
        -1000.0,
        -150.0,
        -149.0,
        -130.0,
        -126.0,
        -89.0,
        -88.72284,
        -88.5,
        -88.0,
        -10.0,
        -5.0,
        -4.0,
        -3.0,
        -2.5,
        -2.0,
        -1.5,
        -1.0 - eps,
        -1.0,
        -1.0 + eps,
        -0.999,
        -0.5,
        -1e-3,
        -1e-6,
        1e-6,
        1e-3,
        0.5,
        0.999,
        1.0 - eps,
        1.0,
        1.0 + eps,
        1.5,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        20.0,
        88.0,
        100.0,
        127.0,
        128.0,
        1000.0,
    ]
    return torch.cat([signed_nans(dtype), values(dtype, xs)])


def unary_tail(op, dtype, seed):
    g = generator(seed)
    count = N
    if op in ("asin", "acos", "atanh", "erfinv"):
        # Dense coverage in (-1, 1) plus a slice outside [-1, 1] for domain NaNs.
        in_dom = (torch.rand(count, generator=g) * 2.0 - 1.0) * 0.9995
        near_edge = torch.sign(torch.randn(count // 8, generator=g)) * (
            1.0 - torch.pow(10.0, -torch.rand(count // 8, generator=g) * 5.0)
        )
        out_dom = torch.randn(count // 8, generator=g) * 3.0
        raw = torch.cat([near_edge, out_dom, in_dom])[:count]
    elif op == "acosh":
        # [1, 1e4] on log scale plus a slice < 1 for domain NaNs.
        pos = 1.0 + torch.pow(10.0, torch.rand(count, generator=g) * 5.0 - 2.0)
        neg = torch.rand(count // 8, generator=g) * 2.0 - 1.0
        raw = torch.cat([neg, pos])[:count]
    elif op in ("log2", "log10"):
        # Positive values over many decades plus negatives.
        hi = 35.0 if dtype != torch.float16 else 4.5
        lo = -35.0 if dtype != torch.float16 else -4.5
        pos = torch.pow(10.0, torch.rand(count, generator=g) * (hi - lo) + lo)
        neg = -torch.rand(count // 8, generator=g) * 10.0
        raw = torch.cat([neg, pos])[:count]
    elif op == "log1p":
        # Dense near 0, (-1, 0), and positive decades, plus < -1.
        small = torch.randn(count // 4, generator=g) * 1e-4
        mid = torch.rand(count // 4, generator=g) * 2.0 - 0.999
        hi = 20.0 if dtype != torch.float16 else 4.0
        pos = torch.pow(10.0, torch.rand(count // 2, generator=g) * hi)
        bad = -1.0 - torch.rand(count // 8, generator=g) * 5.0
        raw = torch.cat([small, mid, bad, pos])[:count]
    elif op == "exp2":
        # Span subnormal output range [-149, -126], normal range, and overflow.
        hi = 128.0 if dtype != torch.float16 else 16.0
        lo = -150.0 if dtype != torch.float16 else -25.0
        raw = torch.rand(count, generator=g) * (hi - lo) + lo
    elif op == "expm1":
        small = torch.randn(count // 3, generator=g) * 1e-4
        hi = 88.0 if dtype != torch.float16 else 11.0
        wide = torch.rand(count, generator=g) * (hi + 40.0) - 40.0
        raw = torch.cat([small, wide])[:count]
    elif op == "sigmoid":
        hi = 90.0 if dtype != torch.float16 else 16.0
        raw = torch.rand(count, generator=g) * (2.0 * hi) - hi
    elif op in ("sinh", "cosh"):
        hi = 88.0 if dtype != torch.float16 else 11.0
        raw = torch.rand(count, generator=g) * (2.0 * hi) - hi
    elif op in ("erf", "erfc"):
        # Focus on [-6, 9] including large positive erfc tails where 1 - erf fails.
        tails = torch.rand(count // 4, generator=g) * 5.0 + 4.0
        core = torch.randn(count, generator=g) * 2.5
        raw = torch.cat([tails, core])[:count]
    elif op == "lgamma":
        # Positive real line, negative non-integers, and small magnitudes near 0.
        pos = torch.pow(10.0, torch.rand(count // 2, generator=g) * 4.0 - 2.0)
        neg = -(torch.rand(count // 2, generator=g) * 20.0 + 0.05)
        raw = torch.cat([pos, neg])[:count]
    else:
        # tan, tanh, atan, asinh: small, moderate, and large finite magnitudes.
        small = torch.randn(count // 4, generator=g) * 1e-4
        mod = torch.randn(count // 2, generator=g) * 5.0
        big = torch.randn(count, generator=g) * (
            1e3 if dtype != torch.float16 else 100.0
        )
        raw = torch.cat([small, mod, big])[:count]
    return raw.to(dtype)


def unary_inputs(op, dtype, seed):
    head = unary_head(dtype)
    tail = unary_tail(op, dtype, seed)
    return (pad(head, tail),)


def binary_inputs(op, dtype, seed):
    info = torch.finfo(dtype)
    sub = smallest_subnormal(dtype)
    big = min(1e38, info.max * 0.8) if dtype != torch.float16 else info.max * 0.8
    grid_vals = [
        NAN,
        -INF,
        -big,
        -2.5,
        -2.0,
        -1.0,
        -0.5,
        -sub,
        -0.0,
        0.0,
        sub,
        0.5,
        1.0,
        2.0,
        2.5,
        big,
        INF,
    ]
    a_g, b_g = zip(*itertools.product(grid_vals, grid_vals), strict=True)
    head_a = values(dtype, list(a_g))
    head_b = values(dtype, list(b_g))

    g = generator(seed)
    rem = N - len(head_a)
    if op == "pow":
        # Positive bases with fractional exponents + negative bases with integer exponents.
        half = rem // 2
        pos_a = torch.pow(
            10.0,
            torch.rand(half, generator=g) * (4.0 if dtype != torch.float16 else 2.0)
            - 2.0,
        )
        frac_b = torch.rand(half, generator=g) * 6.0 - 3.0
        neg_a = -(torch.rand(rem - half, generator=g) * 5.0 + 0.1)
        int_b = torch.randint(-6, 7, (rem - half,), generator=g).to(torch.float32)
        tail_a = torch.cat([pos_a, neg_a]).to(dtype)
        tail_b = torch.cat([frac_b, int_b]).to(dtype)
    elif op == "hypot":
        # Include overflow-prone large pairs and underflow-prone tiny pairs.
        exp_hi = 36.0 if dtype != torch.float16 else 4.0
        exp_lo = -36.0 if dtype != torch.float16 else -4.0
        scale = torch.pow(
            10.0, torch.rand(rem, generator=g) * (exp_hi - exp_lo) + exp_lo
        )
        tail_a = (torch.randn(rem, generator=g) * scale).to(dtype)
        tail_b = (torch.randn(rem, generator=g) * scale).to(dtype)
    else:  # atan2
        exp_hi = 10.0 if dtype != torch.float16 else 3.0
        scale = torch.pow(10.0, torch.rand(rem, generator=g) * (2.0 * exp_hi) - exp_hi)
        tail_a = (torch.randn(rem, generator=g) * scale).to(dtype)
        tail_b = (torch.randn(rem, generator=g) * scale).to(dtype)

    return (torch.cat([head_a, tail_a]), torch.cat([head_b, tail_b]))


def cases():
    items = []
    for i, op in enumerate(ALL_OPS):
        for j, dtype in enumerate(FLOATS):
            items.append(
                {
                    "name": f"{op}-{name(dtype)}",
                    "op": op,
                    "dtype": dtype,
                    "seed": 1000 + i * 16 + j,
                }
            )
    return items


def case_inputs(case):
    op, dtype, seed = case["op"], case["dtype"], case["seed"]
    if op in UNARIES:
        return unary_inputs(op, dtype, seed)
    return binary_inputs(op, dtype, seed)


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        buf = io.BytesIO()
        torch.save(t.contiguous().cpu(), buf)
        h.update(buf.getvalue())
    return h.hexdigest()


def operation(case):
    return getattr(torch, case["op"])


def f64_truth(case, args):
    fn = operation(case)
    f64_args = tuple(a.to(torch.float64) for a in args)
    return fn(*f64_args).to(case["dtype"])


def ulp_distance(a, b):
    """Monotonic-ordered integer ULP distance for matching finite non-NaN elements."""
    assert a.dtype == b.dtype and a.dtype in BITS
    bi = BITS[a.dtype]
    nbits = 32 if a.dtype == torch.float32 else 16
    sign_mask = 1 << (nbits - 1)
    full_mask = (1 << nbits) - 1

    def ordered(t):
        u = t.view(bi).to(torch.int64) & full_mask
        neg = (u & sign_mask) != 0
        return torch.where(neg, -(u & (sign_mask - 1)), u)

    return (ordered(a) - ordered(b)).abs()


def differences(actual, reference):
    """Indices where non-NaN bits differ or NaN classification disagrees."""
    both_nan = actual.isnan() & reference.isnan()
    one_nan = actual.isnan() ^ reference.isnan()
    bit_diff = (bits(actual) != bits(reference)) & ~both_nan
    return {
        "values": (bit_diff | one_nan).nonzero().flatten().tolist(),
        "nan_mismatch": one_nan.nonzero().flatten().tolist(),
    }


def compile_code(names, out_path):
    """Python snippet run in the CubeCL environment to compile every named case."""
    return f"""
import torch
from cubecl_torch.testing.harnesses import transcendental_reference as ref
from cubecl_torch.testing.fixtures import native_launches

data = torch.load(ref.DATA)["cases"]
wanted = set({list(names)!r})
out = {{}}
for case in ref.cases():
    if case["name"] not in wanted:
        continue
    args = ref.case_inputs(case)
    if ref.digest(args) != data[case["name"]]["digest"]:
        out[case["name"]] = None
        continue
    torch._dynamo.reset()
    fn = torch.compile(ref.operation(case), backend=ci.compile_backend)
    cuda_args = tuple(a.cuda() for a in args)
    before = native_launches()
    res = fn(*cuda_args).cpu()
    assert native_launches() > before, f"{{case['name']}}: no CubeCL native launch recorded"
    out[case["name"]] = res
torch.save(out, {str(out_path)!r})
print(json.dumps({{"compiled": len(out)}}))
"""


def record():
    assert torch.cuda.is_available(), "CUDA required to record Triton/eager references"
    device = torch.device("cuda:0")
    records = {}
    summary = {}
    for case in cases():
        args = case_inputs(case)
        cuda_args = tuple(a.to(device) for a in args)
        fn = operation(case)
        eager = fn(*cuda_args).cpu()
        torch._dynamo.reset()
        compiled = torch.compile(fn)
        triton_out = compiled(*cuda_args).cpu()
        truth = f64_truth(case, args)

        # Measure paired ULP stats on elements finite in all three.
        finite = eager.isfinite() & triton_out.isfinite() & truth.isfinite()
        eager_ulp = (
            ulp_distance(eager[finite], truth[finite])
            if finite.any()
            else torch.zeros(1, dtype=torch.int64)
        )
        triton_ulp = (
            ulp_distance(triton_out[finite], truth[finite])
            if finite.any()
            else torch.zeros(1, dtype=torch.int64)
        )
        diff = differences(triton_out, eager)
        records[case["name"]] = {
            "digest": digest(args),
            "output": triton_out,
            "eager": eager,
            "truth": truth,
        }
        summary[case["name"]] = {
            "triton_vs_eager_diffs": len(diff["values"]),
            "triton_vs_eager_nan_mismatch": len(diff["nan_mismatch"]),
            "eager_max_ulp_vs_f64": int(eager_ulp.max().item()),
            "triton_max_ulp_vs_f64": int(triton_ulp.max().item()),
        }

    DATA.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(device),
            "cases": records,
            "summary": summary,
        },
        DATA,
    )
    print(f"wrote {DATA} ({len(records)} cases)")
    for cname, row in summary.items():
        if cname.endswith("-float32"):
            print(
                f"  {cname:18s} triton_vs_eager={row['triton_vs_eager_diffs']:4d} "
                f"eager_max_ulp={row['eager_max_ulp_vs_f64']:4d} "
                f"triton_max_ulp={row['triton_max_ulp_vs_f64']:4d}"
            )


if __name__ == "__main__":
    record()
    sys.exit(0)
