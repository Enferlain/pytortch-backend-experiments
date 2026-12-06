"""Section 4 qualification harness for composed multi-stage CubeK reductions.

Reuses the established Stage 3 / ``welford_band`` methodology:
- Independent float64 reference computation on identical inputs (SHA-256 verified).
- Paired Inductor+Triton numerical-band qualification on the same GPU
  (one-sided per-row sign test + paired per-row mean difference at p < 0.01,
  with zero tolerance margins).
- Separate nonfinite classification checks (``NaN``, ``+inf``, ``-inf``, finite).
- Separate native-only (``__native_only__``) comparison (never conflated with
  structural exactness or Triton numerical-band acceptance).
- Deduplication of ``ComposeCandidate`` strictly by ``prepared_group`` across
  all distinct applicable non-atomic realizations (``HeldRow`` and ``Streaming``),
  plus CubeK's zero-tuning ``select_by_rule``.
- Verified execution checks (``bridge_launches``, ``chosen_stages``, CUDA kernel
  names) on every timed/evaluated run.
- Dual-GPU measurements: fixed-clock ``ncu`` kernel-only time + memory
  transaction efficiency + register/local-memory spill counters, CUPTI complete
  device time (including memsets), warm host dispatch latency, and cold
  first-call compile time.

Run with ``stage0/.venv/bin/python -m cubecl_torch.testing.composed_qualify``.
Triton reference generation/timing invokes ``PYTHON['triton']`` in an isolated
subprocess.
"""

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import signal
import statistics
import subprocess
import tempfile
from pathlib import Path

from cubecl_torch.testing.extrema_timing import DEVICES, PYTHON, REPO
from cubecl_torch.testing.stage3_qualify import distinct_prepared
from cubecl_torch.testing.welford_band import (
    ALPHA,
    mean_abs,
    mean_difference,
    outside,
    sign_test,
)

NCU_COMPOSE_METRICS = (
    "gpu__time_duration.sum",
    "launch__grid_size",
    "launch__block_size",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_static",
    "launch__shared_mem_per_block_dynamic",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
    "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio",
    "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_st.ratio",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
)


# ---------------------------------------------------------------------------
# Workload definitions (Torch eager / compiled + independent float64 reference)
# ---------------------------------------------------------------------------


def _rmsnorm_fwd(x, w):
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    return (xf * rstd * w.float()).to(x.dtype)


def _rmsnorm_fwd_fp64(x, w):
    xd = x.double()
    rstd = torch.rsqrt((xd * xd).mean(dim=-1, keepdim=True) + 1e-6)
    return (xd * rstd * w.double(),)


def _rmsnorm_dx(x, dy, w, rstd):
    xf = x.float()
    dyw = dy.float() * w.float()
    dot = (dyw * xf).mean(dim=-1, keepdim=True)
    rs = rstd.float()
    return (rs * (dyw - xf * (dot * (rs * rs)))).to(x.dtype)


def _rmsnorm_dx_fp64(x, dy, w, rstd):
    xd = x.double()
    dyw = dy.double() * w.double()
    dot = (dyw * xd).mean(dim=-1, keepdim=True)
    rs = rstd.double()
    return (rs * (dyw - xd * (dot * (rs * rs))),)


def _row_center(x):
    xf = x.float()
    return (xf - xf.mean(dim=-1, keepdim=True)).to(x.dtype)


def _row_center_fp64(x):
    xd = x.double()
    return (xd - xd.mean(dim=-1, keepdim=True),)


def _l2_norm(x):
    xf = x.float()
    inv = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + 1e-6)
    return (xf * inv).to(x.dtype)


def _l2_norm_fp64(x):
    xd = x.double()
    inv = torch.rsqrt((xd * xd).sum(dim=-1, keepdim=True) + 1e-6)
    return (xd * inv,)


def _gated_rms(x, gate):
    xf = x.float()
    inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    return (gate.float() * xf * inv).to(x.dtype)


def _gated_rms_fp64(x, gate):
    xd = x.double()
    inv = torch.rsqrt((xd * xd).mean(dim=-1, keepdim=True) + 1e-6)
    return (gate.double() * xd * inv,)


def _multi_output(x, w):
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    y_norm = (xf * rstd * w.float()).to(x.dtype)
    y_scaled = (xf * rstd).to(x.dtype)
    return y_norm, y_scaled, rstd.squeeze(-1)


def _multi_output_fp64(x, w):
    xd = x.double()
    rstd = torch.rsqrt((xd * xd).mean(dim=-1, keepdim=True) + 1e-6)
    return xd * rstd * w.double(), xd * rstd, rstd.squeeze(-1)


def _mixed_dtype(x, w):
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    return xf * rstd * w


def _mixed_dtype_fp64(x, w):
    xd = x.double()
    rstd = torch.rsqrt((xd * xd).mean(dim=-1, keepdim=True) + 1e-6)
    return (xd * rstd * w.double(),)


def _high_live_norm(x, a, b, c, w):
    xf, af, bf, cf = x.float(), a.float(), b.float(), c.float()
    s = (xf * xf + af * af + bf * bf + cf * cf).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(s + 1e-6)
    return ((xf * w.float() + af * 0.5 + bf * 0.25 - cf * 0.125) * rstd).to(x.dtype)


def _high_live_norm_fp64(x, a, b, c, w):
    xd, ad, bd, cd = x.double(), a.double(), b.double(), c.double()
    s = (xd * xd + ad * ad + bd * bd + cd * cd).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(s + 1e-6)
    return ((xd * w.double() + ad * 0.5 + bd * 0.25 - cd * 0.125) * rstd,)


def _high_live9(x, t1, t2, t3, t4, t5, t6, t7, t8):
    xs = [t.float() for t in (x, t1, t2, t3, t4, t5, t6, t7, t8)]
    s = sum(t * t for t in xs).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(s + 1e-6)
    out = (
        xs[0]
        + xs[1] * 0.9
        + xs[2] * 0.8
        + xs[3] * 0.7
        + xs[4] * 0.6
        + xs[5] * 0.5
        + xs[6] * 0.4
        + xs[7] * 0.3
        + xs[8] * 0.2
    ) * rstd
    return out.to(x.dtype)


def _high_live9_fp64(x, t1, t2, t3, t4, t5, t6, t7, t8):
    xs = [t.double() for t in (x, t1, t2, t3, t4, t5, t6, t7, t8)]
    s = sum(t * t for t in xs).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(s + 1e-6)
    out = (
        xs[0]
        + xs[1] * 0.9
        + xs[2] * 0.8
        + xs[3] * 0.7
        + xs[4] * 0.6
        + xs[5] * 0.5
        + xs[6] * 0.4
        + xs[7] * 0.3
        + xs[8] * 0.2
    ) * rstd
    return (out,)


WORKLOAD_FUNCS = {
    "rmsnorm_fwd": (_rmsnorm_fwd, _rmsnorm_fwd_fp64, ("y",)),
    "rmsnorm_dx": (_rmsnorm_dx, _rmsnorm_dx_fp64, ("dx",)),
    "row_center": (_row_center, _row_center_fp64, ("y",)),
    "l2_norm": (_l2_norm, _l2_norm_fp64, ("y",)),
    "gated_rms": (_gated_rms, _gated_rms_fp64, ("y",)),
    "multi_output": (_multi_output, _multi_output_fp64, ("y_norm", "y_scaled", "rstd")),
    "mixed_dtype": (_mixed_dtype, _mixed_dtype_fp64, ("y",)),
    "high_live_norm": (_high_live_norm, _high_live_norm_fp64, ("y",)),
    "high_live9": (_high_live9, _high_live9_fp64, ("y",)),
}


def qualification_cases():
    """Returns the complete Section 4 composed-reduction qualification matrix."""
    cases = []

    def add(
        kind,
        dtype,
        shape,
        *,
        dist="normal",
        sweep=False,
        timing=False,
        dynamic=False,
    ):
        rows, cols = shape
        name = f"{kind}-{dtype}-{rows}x{cols}-{dist}"
        if dynamic:
            name += "-dyn"
        cases.append(
            {
                "name": name,
                "kind": kind,
                "dtype": dtype,
                "shape": [rows, cols],
                "dist": dist,
                "sweep": sweep,
                "timing": timing,
                "dynamic": dynamic,
            }
        )

    # 1. RMSNorm forward across dtypes, short/medium/long/uneven rows, HeldRow & Streaming.
    for dt in ("float32", "bfloat16", "float16"):
        add(
            "rmsnorm_fwd",
            dt,
            (4096, 37),
            sweep=(dt == "float32"),
            timing=(dt != "float16"),
        )
        add("rmsnorm_fwd", dt, (4096, 64), timing=(dt != "float16"))
        add(
            "rmsnorm_fwd",
            dt,
            (2048, 773),
            sweep=(dt == "bfloat16"),
            timing=(dt != "float16"),
        )
        add("rmsnorm_fwd", dt, (2048, 1024), timing=(dt != "float16"))
        add("rmsnorm_fwd", dt, (2048, 2048), timing=(dt != "float16"))
        add("rmsnorm_fwd", dt, (2048, 4096), sweep=(dt == "float32"), timing=True)
        add(
            "rmsnorm_fwd",
            dt,
            (512, 8192),
            sweep=(dt == "bfloat16"),
            timing=(dt != "float16"),
        )
        add(
            "rmsnorm_fwd",
            dt,
            (256, 16384),
            sweep=(dt == "float32"),
            timing=(dt != "float16"),
        )
    add("rmsnorm_fwd", "float32", (2048, 4096), dist="offset")
    add("rmsnorm_fwd", "float32", (256, 16384), dist="offset")

    # 2. RMSNorm backward dx across dtypes & regimes.
    for dt in ("float32", "bfloat16", "float16"):
        add(
            "rmsnorm_dx",
            dt,
            (2048, 773),
            sweep=(dt == "float32"),
            timing=(dt != "float16"),
        )
        add("rmsnorm_dx", dt, (2048, 1024), timing=(dt != "float16"))
        add("rmsnorm_dx", dt, (2048, 4096), sweep=(dt == "bfloat16"), timing=True)
        add("rmsnorm_dx", dt, (512, 8192), timing=(dt != "float16"))
        add(
            "rmsnorm_dx",
            dt,
            (256, 16384),
            sweep=(dt == "float32"),
            timing=(dt != "float16"),
        )

    # 3. Varied non-normalization workloads.
    # row_center (normal + high-cancellation offset)
    add("row_center", "float32", (2048, 773), sweep=True)
    add("row_center", "float32", (2048, 1024), timing=True)
    add("row_center", "float32", (2048, 4096), dist="offset", sweep=True, timing=True)
    add("row_center", "float32", (256, 16384), dist="offset", sweep=True, timing=True)
    add("row_center", "bfloat16", (2048, 4096), timing=True)
    add("row_center", "float16", (2048, 4096))

    # l2_norm
    add("l2_norm", "float32", (2048, 1024), sweep=True, timing=True)
    add("l2_norm", "float32", (512, 8192), timing=True)
    add("l2_norm", "bfloat16", (2048, 1024), timing=True)
    add("l2_norm", "float16", (512, 8192))

    # gated_rms (Stage-1-only full-domain input)
    add("gated_rms", "float32", (2048, 2048), sweep=True, timing=True)
    add("gated_rms", "bfloat16", (512, 8192), timing=True)

    # multi_output (2 reduction-scope stores + 1 outer-scope store)
    add("multi_output", "float32", (1024, 2048), sweep=True, timing=True)
    add("multi_output", "bfloat16", (1024, 2048), timing=True)

    # mixed_dtype (bf16 input + f32 weight -> f32 output)
    add("mixed_dtype", "bfloat16", (1024, 2048), sweep=True, timing=True)
    add("mixed_dtype", "bfloat16", (256, 8192), timing=True)

    # 4. Extended unseen selected-policy geometries: short-row, large-outer-domain,
    #    high-live-value, reachable UnitHeld, and reachable narrow Streaming regimes
    #    (covering all 8 CubeK routine families live through select_by_rule).
    # Reachable UnitHeld (ultra-short lines <= 3, large outer domain filling 68/82 SMs):
    add("rmsnorm_fwd", "float32", (65536, 8), timing=True)
    # Coalesced short-row CubeGroupsHeld (lines = 4..16, large outer domain):
    add("rmsnorm_fwd", "float32", (65536, 16), timing=True)
    add("rmsnorm_fwd", "float32", (32768, 32), timing=True)
    add("rmsnorm_fwd", "bfloat16", (65536, 32), timing=True)
    add("rmsnorm_fwd", "bfloat16", (32768, 64), timing=True)
    add("row_center", "float32", (65536, 32), dist="offset", timing=True)
    add("rmsnorm_dx", "float32", (65536, 32), timing=True)
    add("rmsnorm_fwd", "float32", (16384, 48), timing=True)
    add("rmsnorm_fwd", "bfloat16", (16384, 128), timing=True)
    add("rmsnorm_dx", "float32", (8192, 128), timing=True)
    # High-live-value (4 cross-barrier live inputs -> 16 B/elem f32, 8 B/elem bf16):
    add("high_live_norm", "float32", (32768, 32), timing=True)
    add("high_live_norm", "float32", (16384, 128), timing=True)
    add("high_live_norm", "float32", (2048, 4096), timing=True)
    add("high_live_norm", "float32", (512, 8192), timing=True)
    add("high_live_norm", "bfloat16", (512, 8192), timing=True)
    # Reachable narrow Streaming (9 cross-barrier live bf16 inputs -> 18 B/elem,
    # 72 unpacked regs/line > 64 -> HeldRow declines across all cube sizes):
    add("high_live9", "bfloat16", (65536, 16), timing=True)
    add("high_live9", "bfloat16", (32768, 32), timing=True)
    add("high_live9", "bfloat16", (16384, 128), timing=True)
    add("high_live9", "bfloat16", (8192, 256), timing=True)

    return cases


def _gpu_index(torch_mod, gpu):
    return next(
        i
        for i in range(torch_mod.cuda.device_count())
        if torch_mod.cuda.get_device_name(i) == DEVICES[gpu]
    )


def make_inputs(torch_mod, case, *, seed=None, batch_count=None):
    """Deterministically constructs ``batch_count`` CPU input tuples for ``case``."""
    kind = case["kind"]
    dtype = getattr(torch_mod, case["dtype"])
    rows, cols = case["shape"]
    dist = case["dist"]
    seed = case.get("seed", 0) if seed is None else seed
    batch_count = case.get("batch_count", 3) if batch_count is None else batch_count
    batches = []
    for b in range(batch_count):
        g = torch_mod.Generator(device="cpu").manual_seed(
            seed * 100 + b * 17 + rows + cols
        )
        x = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32)
        if dist == "offset":
            x = x + 100.0
        x = x.to(dtype)
        if kind in ("rmsnorm_fwd", "multi_output"):
            w = (
                torch_mod.randn((cols,), generator=g, dtype=torch_mod.float32) * 0.5
                + 1.0
            ).to(dtype)
            batches.append((x, w))
        elif kind == "mixed_dtype":
            w = (
                torch_mod.randn((cols,), generator=g, dtype=torch_mod.float32) * 0.5
                + 1.0
            )
            batches.append((x, w))
        elif kind == "rmsnorm_dx":
            dy = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                dtype
            )
            w = (
                torch_mod.randn((cols,), generator=g, dtype=torch_mod.float32) * 0.5
                + 1.0
            ).to(dtype)
            rstd = (
                torch_mod.rand((rows, 1), generator=g, dtype=torch_mod.float32) * 0.8
                + 0.4
            ).to(dtype)
            batches.append((x, dy, w, rstd))
        elif kind == "gated_rms":
            gate = torch_mod.randn(
                (rows, cols), generator=g, dtype=torch_mod.float32
            ).to(dtype)
            batches.append((x, gate))
        elif kind == "high_live_norm":
            a = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                dtype
            )
            b_ = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                dtype
            )
            c_ = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                dtype
            )
            w = (
                torch_mod.randn((cols,), generator=g, dtype=torch_mod.float32) * 0.5
                + 1.0
            ).to(dtype)
            batches.append((x, a, b_, c_, w))
        elif kind == "high_live9":
            extra = [
                torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                    dtype
                )
                for _ in range(8)
            ]
            batches.append((x, *extra))
        elif kind in ("row_center", "l2_norm"):
            batches.append((x,))
        else:
            raise ValueError(f"unknown kind {kind}")
    return batches


def tensor_digest(t):
    import ctypes

    raw = t.detach().cpu().contiguous()
    nbytes = raw.numel() * raw.element_size()
    if nbytes == 0:
        return hashlib.sha256(b"").hexdigest()[:16]
    buf = (ctypes.c_ubyte * nbytes).from_address(raw.data_ptr())
    return hashlib.sha256(buf).hexdigest()[:16]


def row_errors(value, reference):
    """Per-row mean absolute error against ``reference`` (1D or 2D)."""
    diff = (value.double() - reference.double()).abs()
    if diff.ndim == 1:
        return diff
    return diff.reshape(diff.shape[0], -1).mean(dim=-1)


def _pin_composed(target_name, *, allow_qualification=True):
    """Pins ``COMPOSED_REDUCE`` candidate (``'__cubek_rule__'``, concrete opaque
    name, or ``'__native_only__'``) inside ``tuning.candidates``."""
    from cubecl_torch.compiler.plan import (
        COMPOSED_REDUCE,
        CUBEK_RULE,
        PhysicalCandidate,
    )
    from cubecl_torch.inductor import legality, tuning
    from cubecl_torch.runtime import bridge

    orig_candidates = tuning.candidates
    orig_qual = legality.cubek_qualification_reason
    chosen_log = []

    if allow_qualification:

        def _qual_composed(plan, semantic, scalars):
            if plan.strategy == COMPOSED_REDUCE:
                return None
            return orig_qual(plan, semantic, scalars)

        legality.cubek_qualification_reason = _qual_composed

    def forced(semantic, scalars, tensors, target, **kwargs):
        if semantic.get("schema") != 3:
            return orig_candidates(semantic, scalars, tensors, target, **kwargs)
        agreed, why = legality.composed_operand(
            semantic, kwargs.get("layouts"), scalars
        )
        if why is not None:
            return orig_candidates(semantic, scalars, tensors, target, **kwargs)

        if target_name in (None, "__native_only__"):
            orig_cubek = legality.cubek_candidates
            legality.cubek_candidates = lambda *a, **kw: ([], [])
            try:
                accepted, rejected = orig_candidates(
                    semantic, scalars, tensors, target, **kwargs
                )
            finally:
                legality.cubek_candidates = orig_cubek
            chosen_log.append(
                {
                    "pin": "__native_only__",
                    "status": "native",
                    "native_plans": [p.strategy for p in accepted],
                }
            )
            return accepted, rejected

        device = legality._cubek_device(tensors, target)
        info = bridge.composed_reduce_candidates(
            device, semantic, agreed, scalars=scalars
        )
        is_dyn = (not legality._is_static_reduction(semantic)) or bool(
            semantic.get("scalars")
        )
        sel = info.get("cubek_selected")
        cname = sel if target_name == "__cubek_rule__" else target_name
        entry = (
            next((c for c in info["candidates"] if c["name"] == cname), None)
            if cname is not None
            else None
        )
        if entry is None or not entry["applicable"] or entry.get("is_atomic", False):
            chosen_log.append(
                {
                    "pin": target_name,
                    "resolved": cname,
                    "status": "not_applicable",
                    "reason": (
                        "unknown candidate"
                        if entry is None
                        else entry.get("decline_reason") or "not applicable"
                    ),
                }
            )
            return orig_candidates(semantic, scalars, tensors, target, **kwargs)

        accepted, rejected = orig_candidates(
            semantic, scalars, tensors, target, **kwargs
        )
        plan = PhysicalCandidate(
            COMPOSED_REDUCE,
            candidate=(
                CUBEK_RULE if (target_name == "__cubek_rule__" and is_dyn) else cname
            ),
        )
        chosen_log.append(
            {
                "pin": target_name,
                "resolved": cname,
                "admitted_candidate": plan.candidate,
                "status": "pinned",
                "prepared_group": entry["prepared_group"],
                "is_held": entry.get("is_held"),
                "lane_count": entry.get("lane_count"),
                "cube_count": entry["cube_count"],
                "cube_dim": entry["cube_dim"],
                "cubek_selected": sel,
            }
        )
        return [plan], [r for r in rejected if r["plan"] != plan.to_dict()]

    tuning.candidates = forced

    def restore():
        tuning.candidates = orig_candidates
        legality.cubek_qualification_reason = orig_qual

    return restore, chosen_log


# ---------------------------------------------------------------------------
# Triton reference capture (runs in Triton venv subprocess)
# ---------------------------------------------------------------------------


def _triton_ref_worker(gpu, cases_json, out_pt):
    global torch
    import torch

    cases = json.loads(cases_json)
    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)

    saved = {"gpu": gpu, "device": torch.cuda.get_device_name(dev), "cases": {}}
    for case in cases:
        fn, fn64, out_names = WORKLOAD_FUNCS[case["kind"]]
        batches = make_inputs(torch, case)
        digests = [[tensor_digest(a) for a in args] for args in batches]
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="inductor", dynamic=case["dynamic"])
        # Compile & warm once on first batch (for dynamic extent-1, prime on D=64
        # first so PyTorch's 0/1 specialization does not fold the reduction).
        if case["dynamic"] and case["shape"][1] == 1:
            prime_case = {**case, "shape": [case["shape"][0], 64]}
            prime_args = tuple(
                a.cuda() for a in make_inputs(torch, prime_case, batch_count=1)[0]
            )
            torch._dynamo.mark_dynamic(prime_args[0], 1, min=1, max=4096)
            torch._dynamo.mark_dynamic(prime_args[1], 0, min=1, max=4096)
            _ = compiled(*prime_args)
        else:
            _ = compiled(*(a.cuda() for a in batches[0]))
        torch.cuda.synchronize()

        per_batch = []
        for args in batches:
            got = compiled(*(a.cuda() for a in args))
            torch.cuda.synchronize()
            got_tuple = got if isinstance(got, tuple) else (got,)
            ref64 = fn64(*args)
            rec = {}
            for oname, g_val, r_val in zip(out_names, got_tuple, ref64, strict=True):
                g_cpu = g_val.detach().cpu()
                rec[oname] = {
                    "mean_abs": mean_abs(g_cpu, r_val),
                    "row_err": row_errors(g_cpu, r_val).to(torch.float64),
                }
            per_batch.append(rec)
        saved["cases"][case["name"]] = {"digests": digests, "batches": per_batch}

    torch.save(saved, out_pt)


def capture_triton_reference(gpu, cases, out_pt):
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run(
        [
            PYTHON["triton"],
            "-m",
            "cubecl_torch.testing.composed_qualify",
            "_triton_ref_worker",
            gpu,
            json.dumps(cases),
            str(out_pt),
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Triton reference capture failed ({proc.returncode}):\n"
            f"{proc.stdout[-800:]}\n{proc.stderr[-800:]}"
        )


# ---------------------------------------------------------------------------
# Band evaluation (Task 4.1)
# ---------------------------------------------------------------------------


def _capture_composed_info(torch_mod, dev, case):
    """Runs one compile pass to capture the Inductor semantic descriptor and
    layout, then queries ``bridge.composed_reduce_candidates``."""
    import cubecl_torch.inductor as ci
    from cubecl_torch.inductor import legality, tuning
    from cubecl_torch.runtime import bridge

    fn, _, _ = WORKLOAD_FUNCS[case["kind"]]
    batches = make_inputs(torch_mod, case, batch_count=1)
    torch_mod._dynamo.reset()
    tuning.CACHE.clear()
    captured = []
    orig = tuning.candidates

    def spy(semantic, scalars, tensors, target, **kwargs):
        if semantic.get("schema") == 3:
            agreed, why = legality.composed_operand(
                semantic, kwargs.get("layouts"), scalars
            )
            info = None
            if why is None:
                try:
                    info = bridge.composed_reduce_candidates(
                        dev, semantic, agreed, scalars=scalars
                    )
                except bridge.BridgeError as exc:
                    why = str(exc)
            captured.append(
                {
                    "outer": semantic["outer"],
                    "extent": semantic["reduction_extent"],
                    "scalars": list(scalars),
                    "agreed": agreed,
                    "why": why,
                    "info": info,
                }
            )
            raise _CaptureDone()
        return orig(semantic, scalars, tensors, target, **kwargs)

    class _CaptureDone(Exception):
        pass

    tuning.candidates = spy
    try:
        compiled = torch_mod.compile(
            fn, backend=ci.compile_backend, dynamic=case["dynamic"]
        )
        if case["dynamic"] and case["shape"][1] == 1:
            prime_case = {**case, "shape": [case["shape"][0], 64]}
            prime_args = tuple(
                a.cuda() for a in make_inputs(torch_mod, prime_case, batch_count=1)[0]
            )
            torch_mod._dynamo.mark_dynamic(prime_args[0], 1, min=1, max=4096)
            torch_mod._dynamo.mark_dynamic(prime_args[1], 0, min=1, max=4096)
            _ = compiled(*prime_args)
        else:
            _ = compiled(*(a.cuda() for a in batches[0]))
        torch_mod.cuda.synchronize()
    except _CaptureDone:
        pass
    finally:
        tuning.candidates = orig
    return captured


def _eval_band_one(torch_mod, case, triton_rec, pin_name):
    """Evaluates one pinned composed candidate (or ``__cubek_rule__`` or
    ``__native_only__``) against the independent float64 reference and Triton's
    recorded per-row errors."""
    import cubecl_torch.inductor as ci
    from cubecl_torch.inductor import tuning
    from cubecl_torch.runtime import bridge

    fn, fn64, out_names = WORKLOAD_FUNCS[case["kind"]]
    batches = make_inputs(torch_mod, case)
    digests = [[tensor_digest(a) for a in args] for args in batches]
    if digests != triton_rec["digests"]:
        return {"status": "missing_measurement", "error": "input digest mismatch"}

    torch_mod._dynamo.reset()
    tuning.CACHE.clear()
    restore, chosen_log = _pin_composed(pin_name, allow_qualification=True)
    try:
        compiled = torch_mod.compile(
            fn, backend=ci.compile_backend, dynamic=case["dynamic"]
        )
        if case["dynamic"] and case["shape"][1] == 1:
            prime_case = {**case, "shape": [case["shape"][0], 64]}
            prime_args = tuple(
                a.cuda() for a in make_inputs(torch_mod, prime_case, batch_count=1)[0]
            )
            torch_mod._dynamo.mark_dynamic(prime_args[0], 1, min=1, max=4096)
            torch_mod._dynamo.mark_dynamic(prime_args[1], 0, min=1, max=4096)
            _ = compiled(*prime_args)
            torch_mod.cuda.synchronize()
        before = bridge.launch_count()
        outputs = []
        for args in batches:
            got = compiled(*(a.cuda() for a in args))
            torch_mod.cuda.synchronize()
            got_tuple = got if isinstance(got, tuple) else (got,)
            outputs.append([g.detach().cpu() for g in got_tuple])
        launches = bridge.launch_count() - before
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "compile_failed",
            "error": f"{type(exc).__name__}: {exc}"[:400],
            "chosen": chosen_log,
        }
    finally:
        restore()

    expected_impl = "native" if pin_name in (None, "__native_only__") else "cubek"
    if expected_impl == "cubek" and launches < len(batches):
        return {
            "status": "execution_mismatch",
            "error": f"expected >= {len(batches)} bridge launches, got {launches}",
            "chosen": chosen_log,
        }
    if expected_impl == "native" and launches != 0:
        return {
            "status": "execution_mismatch",
            "error": f"expected 0 bridge launches for native, got {launches}",
            "chosen": chosen_log,
        }

    per_out = {}
    outside_outs = []
    for oi, oname in enumerate(out_names):
        c_rows = []
        t_rows = []
        c_means = []
        t_means = []
        for args, got_list, t_batch in zip(
            batches, outputs, triton_rec["batches"], strict=True
        ):
            r64 = fn64(*args)[oi]
            g_cpu = got_list[oi]
            c_means.append(mean_abs(g_cpu, r64))
            t_means.append(t_batch[oname]["mean_abs"])
            c_rows.extend(row_errors(g_cpu, r64).tolist())
            t_rows.extend(t_batch[oname]["row_err"].tolist())
        st = sign_test(c_rows, t_rows)
        st["p_mean"] = mean_difference(c_rows, t_rows)
        is_out = outside(st)
        if is_out:
            outside_outs.append(oname)
        c_m = statistics.mean(c_means)
        t_m = statistics.mean(t_means)
        ratio = round(c_m / t_m, 4) if t_m > 0 else (1.0 if c_m == 0.0 else None)
        per_out[oname] = {
            "outside": is_out,
            "mean_ratio": ratio,
            "cubecl_mean": c_m,
            "triton_mean": t_m,
            "wins": st["wins"],
            "losses": st["losses"],
            "ties": st["ties"],
            "nonfinite": st["nonfinite"],
            "p": st["p"],
            "p_mean": st["p_mean"],
        }

    return {
        "status": "numerical_failed" if outside_outs else "pass",
        "outside": outside_outs,
        "bridge_launches": launches,
        "outputs": per_out,
        "chosen": chosen_log,
    }


NONFINITE_SPECS = (
    ("rmsnorm_fwd", "float32", (16, 64)),
    ("rmsnorm_fwd", "bfloat16", (16, 773)),
    ("rmsnorm_fwd", "float16", (16, 1024)),
    ("rmsnorm_fwd", "bfloat16", (256, 16384)),
    ("rmsnorm_dx", "float32", (16, 64)),
    ("rmsnorm_dx", "bfloat16", (256, 16384)),
    ("row_center", "float32", (16, 64)),
    ("row_center", "float32", (256, 32768)),
    ("l2_norm", "float32", (16, 128)),
    ("l2_norm", "float16", (16, 1024)),
)


def _make_nonfinite_inputs(torch_mod, kind, dt_name, rows, cols):
    dtype = getattr(torch_mod, dt_name)
    g = torch_mod.Generator(device="cpu").manual_seed(1234 + cols)
    x = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(dtype)
    # Inject structured special rows alongside normal finite rows:
    x[0, 0] = float("nan")
    x[1, cols // 2] = float("inf")
    x[2, cols - 1] = float("-inf")
    x[3, :] = 0.0
    x[4, 0] = float("inf")
    x[4, 1] = float("-inf")
    if dt_name == "float32":
        # Large finite value whose square overflows f32 to +inf.
        x[5, 0] = 1e30
    if kind == "rmsnorm_fwd":
        w = torch_mod.ones((cols,), dtype=dtype)
        return (x, w)
    if kind == "rmsnorm_dx":
        dy = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
            dtype
        )
        dy[6, 0] = float("nan")
        dy[7, 0] = float("inf")
        w = torch_mod.ones((cols,), dtype=dtype)
        rstd = torch_mod.ones((rows, 1), dtype=dtype)
        rstd[8, 0] = float("inf")
        return (x, dy, w, rstd)
    return (x,)


def _classify_nonfinite(torch_mod, t):
    """Per-element IEEE-754 class tensor (uint8): 0=finite, 1=+inf, 2=-inf, 3=nan."""
    c = torch_mod.zeros(t.shape, dtype=torch_mod.uint8)
    c[torch_mod.isposinf(t)] = 1
    c[torch_mod.isneginf(t)] = 2
    c[torch_mod.isnan(t)] = 3
    return c


def _class_counts(cls_t):
    return {
        "finite": int((cls_t == 0).sum().item()),
        "pos_inf": int((cls_t == 1).sum().item()),
        "neg_inf": int((cls_t == 2).sum().item()),
        "nan": int((cls_t == 3).sum().item()),
    }


def _triton_nonfinite_worker(gpu, out_pt):
    global torch
    import torch

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)
    saved = {"gpu": gpu, "device": torch.cuda.get_device_name(dev), "cases": {}}
    for kind, dt_name, (rows, cols) in NONFINITE_SPECS:
        name = f"{kind}-{dt_name}-{rows}x{cols}-nonfinite"
        fn, _, out_names = WORKLOAD_FUNCS[kind]
        args = _make_nonfinite_inputs(torch, kind, dt_name, rows, cols)
        digests = [tensor_digest(a) for a in args]
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="inductor", dynamic=False)
        got = compiled(*(a.cuda() for a in args))
        torch.cuda.synchronize()
        got_t = got if isinstance(got, tuple) else (got,)
        outs = {}
        for oname, gv in zip(out_names, got_t, strict=True):
            cls_t = _classify_nonfinite(torch, gv.detach().cpu())
            outs[oname] = {"cls": cls_t, "counts": _class_counts(cls_t)}
        saved["cases"][name] = {"digests": digests, "outputs": outs}
    torch.save(saved, out_pt)


def capture_triton_nonfinite(gpu, out_pt):
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run(
        [
            PYTHON["triton"],
            "-m",
            "cubecl_torch.testing.composed_qualify",
            "_triton_nonfinite_worker",
            gpu,
            str(out_pt),
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Triton nonfinite capture failed ({proc.returncode}):\n"
            f"{proc.stdout[-800:]}\n{proc.stderr[-800:]}"
        )


def _run_nonfinite_checks(torch_mod, gpu):
    """Nonfinite classification checks (NaN, +inf, -inf, finite, overflow, zero)
    directly comparing Inductor+Triton and ``cubecl_torch`` (``cubek_rule``)
    element-by-element on identical inputs across HeldRow and Streaming regimes."""
    import cubecl_torch.inductor as ci
    from cubecl_torch.inductor import tuning
    from cubecl_torch.runtime import bridge

    with tempfile.TemporaryDirectory() as scratch:
        nf_pt = Path(scratch) / f"triton-nonfinite-{gpu}.pt"
        capture_triton_nonfinite(gpu, nf_pt)
        triton_nf = torch_mod.load(nf_pt, weights_only=False)["cases"]

    results = []
    for kind, dt_name, (rows, cols) in NONFINITE_SPECS:
        name = f"{kind}-{dt_name}-{rows}x{cols}-nonfinite"
        fn, fn64, out_names = WORKLOAD_FUNCS[kind]
        args = _make_nonfinite_inputs(torch_mod, kind, dt_name, rows, cols)
        digests = [tensor_digest(a) for a in args]
        t_rec = triton_nf[name]
        if digests != t_rec["digests"]:
            results.append(
                {
                    "case": name,
                    "reference": "inductor+triton",
                    "status": "missing_measurement",
                    "error": "input digest mismatch",
                }
            )
            continue

        torch_mod._dynamo.reset()
        tuning.CACHE.clear()
        restore, chosen_log = _pin_composed("__cubek_rule__", allow_qualification=True)
        try:
            compiled = torch_mod.compile(fn, backend=ci.compile_backend, dynamic=False)
            before = bridge.launch_count()
            got = compiled(*(a.cuda() for a in args))
            torch_mod.cuda.synchronize()
            launches = bridge.launch_count() - before
        finally:
            restore()

        got_t = got if isinstance(got, tuple) else (got,)
        ref64_t = fn64(*args)

        mismatches = []
        per_out = {}
        for oname, gv, r64 in zip(out_names, got_t, ref64_t, strict=True):
            g_cpu = gv.detach().cpu()
            g_cls = _classify_nonfinite(torch_mod, g_cpu)
            t_cls = t_rec["outputs"][oname]["cls"]
            t_counts = t_rec["outputs"][oname]["counts"]
            g_counts = _class_counts(g_cls)
            triton_exact = bool(torch_mod.equal(g_cls, t_cls))
            n_diff = int((g_cls != t_cls).sum().item())
            # On rows 0..4 (explicit NaN/+inf/-inf/zero), fp64 nonfinite class must match too.
            r64_cls = _classify_nonfinite(torch_mod, r64[:5])
            r64_nan_ok = bool(torch_mod.equal(g_cls[:5] == 3, r64_cls == 3))
            r64_fin_ok = bool(torch_mod.equal(g_cls[:5] == 0, r64_cls == 0))
            per_out[oname] = {
                "elements": int(g_cls.numel()),
                "triton_counts": t_counts,
                "cubecl_counts": g_counts,
                "diff_elements": n_diff,
                "triton_exact": triton_exact,
                "r64_nan_ok": r64_nan_ok,
                "r64_fin_ok": r64_fin_ok,
            }
            if not (triton_exact and r64_nan_ok and r64_fin_ok):
                mismatches.append({"out": oname, **per_out[oname]})
        composed_ok = (
            launches == 1
            and bool(chosen_log)
            and all(c.get("status") == "pinned" for c in chosen_log)
        )
        results.append(
            {
                "case": name,
                "reference": "inductor+triton",
                "status": "pass"
                if (not mismatches and composed_ok)
                else "numerical_failed",
                "bridge_launches": launches,
                "chosen": chosen_log,
                "outputs": per_out,
                "mismatches": mismatches,
            }
        )
    return results


def _run_dynamic_transition_check(torch_mod):
    """Verifies dynamic AutotunedKernel transitions:
    1. HeldRow (D=64) -> CubeHeld (D=2048) -> CubeStreaming (D=32768) -> HeldRow (D=64).
    2. supported (contiguous) -> unsupported (agreeing-but-noncontiguous) -> supported (contiguous)
       preserving native fallback without cache poisoning."""
    import cubecl_torch.inductor as ci
    from cubecl_torch.compiler.plan import COMPOSED_REDUCE, CUBEK_RULE
    from cubecl_torch.inductor import tuning
    from cubecl_torch.runtime import bridge

    # Default Milestone-1 admission qualifies COMPOSED_REDUCE directly (no override).
    if True:
        # Part A: dynamic realization transition through ONE ordinary AutotunedKernel
        # Use rows=256 (>= SM count) so Inductor keeps a single dynamic composed kernel
        # across cols=64 -> 2048 -> 32768 -> 64 without split-reduction recompilation.
        torch_mod._dynamo.reset()
        tuning.CACHE.clear()
        compiled = torch_mod.compile(
            _row_center, backend=ci.compile_backend, dynamic=True
        )
        transitions = []
        for rows, cols in [(256, 64), (256, 2048), (256, 32768), (256, 64)]:
            g = torch_mod.Generator(device="cpu").manual_seed(rows + cols)
            x = torch_mod.randn(
                (rows, cols), generator=g, dtype=torch_mod.float32
            ).cuda()
            before = bridge.launch_count()
            y = compiled(x)
            torch_mod.cuda.synchronize()
            launches = bridge.launch_count() - before
            ref = _row_center_fp64(x.cpu())[0]
            max_err = (y.cpu().double() - ref).abs().max().item()
            k = next(v for v in tuning.CACHE.values() if v.semantic.get("schema") == 3)
            resolved = {}
            if k.last is not None and hasattr(k.last.kernel, "_resolved"):
                resolved = {
                    str(kk): vv[0] for kk, vv in k.last.kernel._resolved.items()
                }
            transitions.append(
                {
                    "shape": [rows, cols],
                    "bridge_launches": launches,
                    "max_err": max_err,
                    "plan": k.last.plan.to_dict() if k.last else None,
                    "resolved_cache": resolved,
                    "kernel_count": len(tuning.CACHE),
                }
            )

        # Part B: supported -> unsupported (agreeing noncontiguous) -> supported
        # Construct an explicit dynamic AutotunedKernel whose symbolic layout accepts
        # arbitrary (M, N, outer_stride, red_stride) so we directly exercise
        # AutotunedKernel._legality caching across agreeing-but-noncontiguous strides.
        c0 = {"op": "constant", "value": 0}
        s0 = {"op": "scalar", "slot": 0}
        s1 = {"op": "scalar", "slot": 1}
        s2 = {"op": "scalar", "slot": 2}
        s3 = {"op": "scalar", "slot": 3}
        sym_desc = {
            "schema": 3,
            "numel": s0,
            "index_dtype": "int64",
            "outer": s0,
            "reduction_extent": s1,
            "scalars": [
                {"id": 0, "dtype": "int64", "positive": True},
                {"id": 1, "dtype": "int64", "positive": True},
                {"id": 2, "dtype": "int64", "positive": True},
                {"id": 3, "dtype": "int64", "positive": True},
            ],
            "buffers": [
                {
                    "access": "read",
                    "dtype": "float32",
                    "size": [s0, s1],
                    "stride": [s2, s3],
                    "offset": c0,
                },
                {
                    "access": "write",
                    "dtype": "float32",
                    "size": [s0, s1],
                    "stride": [s2, s3],
                    "offset": c0,
                },
            ],
            "ops": [
                {
                    "id": "x",
                    "op": "load",
                    "args": [],
                    "buffer": 0,
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "index": {
                        "op": "add",
                        "args": [
                            {
                                "op": "mul",
                                "args": [{"op": "linear"}, {"op": "scalar", "slot": 2}],
                            },
                            {
                                "op": "mul",
                                "args": [
                                    {"op": "reduction"},
                                    {"op": "scalar", "slot": 3},
                                ],
                            },
                        ],
                    },
                },
                {
                    "id": "s",
                    "op": "reduction",
                    "reduction_type": "sum",
                    "args": ["x"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "source_dtype": "float32",
                    "accumulator_dtype": "float32",
                },
                {
                    "id": "y",
                    "op": "sub",
                    "args": ["x", "s"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                },
                {
                    "op": "store",
                    "buffer": 1,
                    "args": ["y"],
                    "dtype": "float32",
                    "semantic_dtype": "float32",
                    "index": {
                        "op": "add",
                        "args": [
                            {
                                "op": "mul",
                                "args": [{"op": "linear"}, {"op": "scalar", "slot": 2}],
                            },
                            {
                                "op": "mul",
                                "args": [
                                    {"op": "reduction"},
                                    {"op": "scalar", "slot": 3},
                                ],
                            },
                        ],
                    },
                    "iteration_scope": "reduction",
                },
            ],
        }
        sym_layout = {
            "outer": {
                "dims": [{"op": "scalar", "slot": 0}],
                "strides": [{"op": "scalar", "slot": 2}],
            },
            "reduction": {
                "dims": [{"op": "scalar", "slot": 1}],
                "strides": [{"op": "scalar", "slot": 3}],
            },
            "offset": c0,
            "symbolic": True,
        }
        ak = tuning.AutotunedKernel(
            sym_desc,
            torch_mod.device(f"cuda:{torch_mod.cuda.current_device()}"),
            "first_use",
            layouts={"x": sym_layout, "store:1": sym_layout},
        )
        layout_seq = []
        for label, (m, n, os_, rs_) in [
            ("supported_contig_1", (16, 64, 64, 1)),
            ("unsupported_noncontig", (16, 64, 1, 16)),
            ("supported_extent1", (16, 1, 1, 1)),
            ("supported_contig_2", (16, 64, 64, 1)),
        ]:
            x_flat = torch_mod.randn((m * n,), device="cuda", dtype=torch_mod.float32)
            y_flat = torch_mod.empty_like(x_flat)
            x_view = x_flat.as_strided((m, n), (os_, rs_))
            y_view = y_flat.as_strided((m, n), (os_, rs_))
            before = bridge.launch_count()
            ak((m, n, os_, rs_), x_view, y_view)
            torch_mod.cuda.synchronize()
            launches = bridge.launch_count() - before
            # Compute reference with exact index formula.
            ref_view = x_view.double() - x_view.double().sum(dim=-1, keepdim=True)
            got_view = y_view.double()
            max_err = (got_view - ref_view).abs().max().item()
            layout_seq.append(
                {
                    "step": label,
                    "scalars": [m, n, os_, rs_],
                    "bridge_launches": launches,
                    "selected_strategy": ak.last.plan.strategy,
                    "selected_candidate": ak.last.plan.candidate,
                    "max_err": max_err,
                }
            )

        final_resolved = set(transitions[-1]["resolved_cache"].values())
        ok_a = (
            all(
                t["bridge_launches"] == 1
                and t["max_err"] < 1e-4
                and t["kernel_count"] == 1
                for t in transitions
            )
            and all(
                t["plan"]["strategy"] == COMPOSED_REDUCE
                and t["plan"]["candidate"] == CUBEK_RULE
                for t in transitions
            )
            and any("-held" in c for c in final_resolved)
            and any("-streaming" in c for c in final_resolved)
            and len(transitions[-1]["resolved_cache"]) >= 3
        )
        ok_b = (
            layout_seq[0]["selected_strategy"] == COMPOSED_REDUCE
            and layout_seq[0]["bridge_launches"] == 1
            and layout_seq[1]["selected_strategy"] != COMPOSED_REDUCE
            and layout_seq[1]["bridge_launches"] == 0
            and layout_seq[2]["selected_strategy"] == COMPOSED_REDUCE
            and layout_seq[2]["bridge_launches"] == 1
            and layout_seq[3]["selected_strategy"] == COMPOSED_REDUCE
            and layout_seq[3]["bridge_launches"] == 1
            and all(s["max_err"] < 1e-4 for s in layout_seq)
        )
        return {
            "status": "pass" if (ok_a and ok_b) else "failed",
            "realization_transitions": transitions,
            "layout_fallback_sequence": layout_seq,
        }


def cmd_band(gpu, case_names, out_path, *, sweep_all=False, skip_special=False):
    global torch
    from cubecl_torch.runtime import guard

    guard.install()
    import torch

    import cubecl_torch.inductor as ci

    ci.install()

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)

    all_cases = qualification_cases()
    if case_names:
        cases = [c for c in all_cases if c["name"] in case_names]
    else:
        cases = all_cases

    report = {
        "gpu": gpu,
        "device": torch.cuda.get_device_name(dev),
        "alpha": ALPHA,
        "cases": {},
        "large_sample_checks": {},
        "nonfinite": [],
        "dynamic_transitions": None,
    }

    with tempfile.TemporaryDirectory() as scratch:
        ref_pt = Path(scratch) / f"triton-ref-{gpu}.pt"
        print(
            f"[composed {gpu}] capturing Triton reference for {len(cases)} cases...",
            flush=True,
        )
        capture_triton_reference(gpu, cases, ref_pt)
        triton_data = torch.load(ref_pt, weights_only=False)["cases"]

        for case in cases:
            name = case["name"]
            t_rec = triton_data[name]
            captured = _capture_composed_info(torch, dev, case)
            comp_stages = [s for s in captured if s["info"] is not None]
            if not comp_stages:
                reasons = [s["why"] for s in captured]
                report["cases"][name] = {
                    "case": case,
                    "status": "not_applicable",
                    "reasons": reasons,
                }
                print(
                    f"[composed {gpu}] {name}: NOT_APPLICABLE ({reasons})", flush=True
                )
                continue

            info = comp_stages[0]["info"]
            distinct, declined, atomics = distinct_prepared(info)
            rule_res = _eval_band_one(torch, case, t_rec, "__cubek_rule__")
            native_res = _eval_band_one(torch, case, t_rec, "__native_only__")

            case_rec = {
                "case": case,
                "cubek_selected": info.get("cubek_selected"),
                "distinct_count": len(distinct),
                "declined_count": len(declined),
                "atomic_count": len(atomics),
                "cubek_rule": rule_res,
                "native_only": native_res,
                "candidates": {},
            }

            if sweep_all or case["sweep"]:
                for entry in distinct:
                    cname = entry["name"]
                    res = _eval_band_one(torch, case, t_rec, cname)
                    res.update(
                        {
                            "prepared_group": entry["prepared_group"],
                            "is_held": entry.get("is_held"),
                            "lane_count": entry.get("lane_count"),
                            "cube_count": entry["cube_count"],
                            "cube_dim": entry["cube_dim"],
                            "is_cubek_selected": cname == info.get("cubek_selected"),
                        }
                    )
                    case_rec["candidates"][cname] = res

            report["cases"][name] = case_rec
            first_out = next(iter(rule_res.get("outputs", {}).values()), {})
            cand_summary = ""
            if case_rec["candidates"]:
                n_pass = sum(
                    1 for r in case_rec["candidates"].values() if r["status"] == "pass"
                )
                cand_summary = f" | distinct={n_pass}/{len(case_rec['candidates'])}"
            print(
                f"[composed {gpu}] {name}: rule={rule_res['status']} "
                f"(sel={info.get('cubek_selected')!r}, ratio={first_out.get('mean_ratio')}) "
                f"native={native_res['status']}{cand_summary}",
                flush=True,
            )

    if not skip_special:
        # Independent larger-sample (10-batch, seed=200) verification for cases
        # that draw a 1-in-100 binomial coin-flip outlier on the 3-batch seed,
        # separating finite-sample noise from systematic bias.
        large_cases = [
            {
                "name": "multi_output-bfloat16-1024x2048-normal-large10",
                "kind": "multi_output",
                "dtype": "bfloat16",
                "shape": [1024, 2048],
                "dist": "normal",
                "sweep": False,
                "timing": False,
                "dynamic": False,
                "seed": 200,
                "batch_count": 10,
            },
            {
                "name": "rmsnorm_fwd-float32-2048x1024-normal-large10",
                "kind": "rmsnorm_fwd",
                "dtype": "float32",
                "shape": [2048, 1024],
                "dist": "normal",
                "sweep": False,
                "timing": False,
                "dynamic": False,
                "seed": 200,
                "batch_count": 10,
            },
        ]
        with tempfile.TemporaryDirectory() as scratch_lg:
            lg_pt = Path(scratch_lg) / f"triton-large-{gpu}.pt"
            capture_triton_reference(gpu, large_cases, lg_pt)
            lg_triton = torch.load(lg_pt, weights_only=False)["cases"]
            for lc in large_cases:
                lr = _eval_band_one(torch, lc, lg_triton[lc["name"]], "__cubek_rule__")
                ln = _eval_band_one(torch, lc, lg_triton[lc["name"]], "__native_only__")
                report["large_sample_checks"][lc["name"]] = {
                    "case": lc,
                    "rows_evaluated": lc["shape"][0] * lc["batch_count"],
                    "cubek_rule": lr,
                    "native_only": ln,
                }
                print(
                    f"[composed {gpu}] large-sample {lc['name']}: rule={lr['status']} native={ln['status']}",
                    flush=True,
                )

        report["nonfinite"] = _run_nonfinite_checks(torch, gpu)
        nf_pass = sum(1 for r in report["nonfinite"] if r["status"] == "pass")
        print(
            f"[composed {gpu}] nonfinite classification (vs Inductor+Triton): {nf_pass}/{len(report['nonfinite'])} pass",
            flush=True,
        )
        report["dynamic_transitions"] = _run_dynamic_transition_check(torch)
        print(
            f"[composed {gpu}] dynamic transitions: {report['dynamic_transitions']['status']}",
            flush=True,
        )

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


# ---------------------------------------------------------------------------
# Timing & ncu profiling (Task 4.2)
# ---------------------------------------------------------------------------


def _parse_ncu_row(r):
    def fval(k):
        raw = r.get(k, "0").replace(",", "").strip()
        return float(raw) if raw else 0.0

    def ival(k):
        return int(fval(k))

    return {
        "us": round(fval("gpu__time_duration.sum") / 1e3, 3),
        "grid": ival("launch__grid_size"),
        "block": ival("launch__block_size"),
        "regs": ival("launch__registers_per_thread"),
        "smem_static": ival("launch__shared_mem_per_block_static"),
        "smem_dynamic": ival("launch__shared_mem_per_block_dynamic"),
        "dram_pct": round(
            fval("dram__throughput.avg.pct_of_peak_sustained_elapsed"), 1
        ),
        "warps_pct": round(
            fval("sm__warps_active.avg.pct_of_peak_sustained_active"), 1
        ),
        "gld_sectors": ival("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"),
        "gld_reqs": ival("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"),
        "gld_spr": round(
            fval(
                "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio"
            ),
            2,
        ),
        "gst_sectors": ival("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"),
        "gst_reqs": ival("l1tex__t_requests_pipe_lsu_mem_global_op_st.sum"),
        "gst_spr": round(
            fval(
                "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_st.ratio"
            ),
            2,
        ),
        "local_ld_sectors": ival("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"),
        "local_st_sectors": ival("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"),
    }


def _ncu_worker(gpu, backend, payload_json):
    global torch
    payload = json.loads(payload_json)
    bridge_mod = None
    if backend == "cubecl":
        from cubecl_torch.runtime import bridge, guard

        guard.install()
        bridge_mod = bridge
        import torch

        import cubecl_torch.inductor as ci

        ci.install()
        from cubecl_torch.inductor import tuning

        compile_backend = ci.compile_backend
    else:
        import torch

        compile_backend = "inductor"

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)

    meta = {}
    for idx, item in enumerate(payload["items"]):
        case = item["case"]
        pin = item.get("pin")
        fn, _, _ = WORKLOAD_FUNCS[case["kind"]]
        args = tuple(a.cuda() for a in make_inputs(torch, case, batch_count=1)[0])
        torch._dynamo.reset()
        restore = None
        chosen_log = []
        if backend == "cubecl":
            tuning.CACHE.clear()
            restore, chosen_log = _pin_composed(pin, allow_qualification=True)
        try:
            compiled = torch.compile(
                fn, backend=compile_backend, dynamic=case["dynamic"]
            )
            for _ in range(3):
                compiled(*args)
            torch.cuda.synchronize()
            before = bridge_mod.launch_count() if bridge_mod is not None else 0
            torch.cuda.nvtx.range_push("target")
            torch.cuda.nvtx.range_push(f"item_{idx}")
            compiled(*args)
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            meta[f"item_{idx}"] = {
                "bridge_launches": (bridge_mod.launch_count() - before)
                if bridge_mod is not None
                else 0,
                "chosen": chosen_log,
            }
        finally:
            if restore is not None:
                restore()
    print("__EXEC_META__:" + json.dumps(meta), flush=True)


def _measure_ncu_items(gpu, backend, items, *, cache_dir=None, chunk_size=None):
    if chunk_size is None:
        chunk_size = 6 if backend == "cubecl" else 12
    if len(items) > chunk_size:
        merged = {}
        for start in range(0, len(items), chunk_size):
            merged.update(
                _measure_ncu_items(
                    gpu,
                    backend,
                    items[start : start + chunk_size],
                    cache_dir=cache_dir,
                    chunk_size=chunk_size,
                )
            )
        return merged
    payload = {"items": items}
    with tempfile.TemporaryDirectory() as scratch:
        log = Path(scratch) / "ncu.csv"
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        env["PYTHONPATH"] = str(REPO)
        if cache_dir is not None and backend == "cubecl":
            env["CUBECL_TORCH_CACHE_DIR"] = str(cache_dir)
        cmd = [
            "ncu",
            "--nvtx",
            "--nvtx-include",
            "target/",
            "--print-nvtx-rename",
            "kernel",
            "--metrics",
            ",".join(NCU_COMPOSE_METRICS),
            "--csv",
            "--page",
            "raw",
            "--log-file",
            str(log),
            PYTHON[backend],
            "-m",
            "cubecl_torch.testing.composed_qualify",
            "_ncu_worker",
            gpu,
            backend,
            json.dumps(payload),
        ]
        returncode = None
        stdout = ""
        stderr = ""
        for attempt in range(2):
            child = subprocess.Popen(
                cmd,
                cwd=REPO,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = child.communicate(timeout=420)
                returncode = child.returncode
                break
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.communicate()
                if attempt == 1:
                    return {
                        it["key"]: {
                            "status": "missing_measurement",
                            "error": "ncu timed out after retry",
                        }
                        for it in items
                    }
        if returncode != 0:
            err = (stderr or stdout)[-500:]
            return {
                it["key"]: {"status": "compile_failed", "error": err} for it in items
            }
        text = log.read_text() if log.exists() else ""
        if '"ID"' not in text:
            return {
                it["key"]: {"status": "missing_measurement", "error": "no ncu CSV"}
                for it in items
            }
        rows = list(csv.DictReader(io.StringIO(text[text.index('"ID"') :])))
        by_tag = {f"item_{i}": [] for i in range(len(items))}
        for r in rows[1:]:
            tag = r.get("Kernel Name", "").split("/", 1)[0]
            if tag in by_tag:
                by_tag[tag].append(_parse_ncu_row(r))
        exec_meta = {}
        for line in (stdout or "").splitlines():
            if line.startswith("__EXEC_META__:"):
                exec_meta = json.loads(line.split(":", 1)[1])

        out = {}
        for i, it in enumerate(items):
            tag = f"item_{i}"
            launches = by_tag[tag]
            m = exec_meta.get(tag, {})
            if not launches:
                out[it["key"]] = {
                    "status": "missing_measurement",
                    "error": "no ncu rows",
                }
                continue
            bl = m.get("bridge_launches", 0)
            pin = it.get("pin")
            ok = True
            err = None
            if backend == "cubecl":
                if pin == "__native_only__" and bl != 0:
                    ok, err = False, f"expected 0 bridge launches, got {bl}"
                elif pin != "__native_only__" and bl <= 0:
                    ok, err = False, f"expected >0 bridge launches, got {bl}"
            out[it["key"]] = {
                "status": "ok" if ok else "execution_mismatch",
                **({"error": err} if err else {}),
                "kernel_only_us": round(sum(x["us"] for x in launches), 3),
                "total_local_spill_sectors": sum(
                    x["local_ld_sectors"] + x["local_st_sectors"] for x in launches
                ),
                "launches": launches,
                "bridge_launches": bl,
                "chosen": m.get("chosen"),
            }
        return out


def _cupti_worker(gpu, backend, payload_json, repeats):
    global torch
    import time

    repeats = int(repeats)
    payload = json.loads(payload_json)
    bridge_mod = None
    if backend == "cubecl":
        from cubecl_torch.runtime import bridge, guard

        guard.install()
        bridge_mod = bridge
        import torch

        import cubecl_torch.inductor as ci

        ci.install()
        from cubecl_torch.inductor import tuning

        compile_backend = ci.compile_backend
    else:
        import torch

        compile_backend = "inductor"

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)

    out = {}
    for item in payload["items"]:
        case = item["case"]
        pin = item.get("pin")
        fn, _, _ = WORKLOAD_FUNCS[case["kind"]]
        args = tuple(a.cuda() for a in make_inputs(torch, case, batch_count=1)[0])
        torch._dynamo.reset()
        restore = None
        chosen_log = []
        if backend == "cubecl":
            tuning.CACHE.clear()
            restore, chosen_log = _pin_composed(pin, allow_qualification=True)
        try:
            compiled = torch.compile(
                fn, backend=compile_backend, dynamic=case["dynamic"]
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            compiled(*args)
            torch.cuda.synchronize()
            first_call_ms = (time.perf_counter() - t0) * 1000.0
            for _ in range(15):
                compiled(*args)
            torch.cuda.synchronize()
            before = bridge_mod.launch_count() if bridge_mod is not None else 0
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                for _ in range(repeats):
                    compiled(*args)
                torch.cuda.synchronize()
            bl = (bridge_mod.launch_count() - before) if bridge_mod is not None else 0
            kernel_us = memset_us = other_us = 0.0
            kernel_count = memset_count = 0
            kernel_names = set()
            for ev in prof.profiler.kineto_results.events():
                if ev.device_type() != torch.autograd.DeviceType.CUDA:
                    continue
                if ev.activity_type() == "gpu_user_annotation":
                    continue
                dur = ev.duration_ns() / 1e3
                ev_name = ev.name()
                if "Memset" in ev_name or "memset" in ev_name:
                    memset_us += dur
                    memset_count += 1
                elif "Memcpy" in ev_name or "memcpy" in ev_name:
                    other_us += dur
                else:
                    kernel_us += dur
                    kernel_count += 1
                    kernel_names.add(ev_name)
            host_samples = []
            for _ in range(7):
                t1 = time.perf_counter_ns()
                for _ in range(100):
                    compiled(*args)
                host_samples.append((time.perf_counter_ns() - t1) / 100.0 / 1e3)
                torch.cuda.synchronize()

            ok = True
            err = None
            if backend == "cubecl":
                if pin == "__native_only__" and bl != 0:
                    ok, err = False, f"expected 0 bridge launches, got {bl}"
                elif pin != "__native_only__" and bl <= 0:
                    ok, err = False, f"expected >0 bridge launches, got {bl}"
            elif not any("triton" in n.lower() for n in kernel_names):
                ok, err = False, f"expected triton kernel, got {sorted(kernel_names)}"

            out[item["key"]] = {
                "status": "ok" if ok else "execution_mismatch",
                **({"error": err} if err else {}),
                "first_call_ms": round(first_call_ms, 1),
                "complete_device_us": round(
                    (kernel_us + memset_us + other_us) / repeats, 3
                ),
                "cupti_kernel_us": round(kernel_us / repeats, 3),
                "cupti_memset_us": round(memset_us / repeats, 3),
                "kernels_per_call": round(kernel_count / repeats, 2),
                "memsets_per_call": round(memset_count / repeats, 2),
                "warm_host_us": round(statistics.median(host_samples), 2),
                "bridge_launches_per_call": round(bl / repeats, 2),
                "cuda_kernel_names": sorted(kernel_names),
                "chosen": chosen_log,
            }
        except Exception as exc:  # noqa: BLE001
            out[item["key"]] = {
                "status": "compile_failed",
                "error": f"{type(exc).__name__}: {exc}"[:400],
            }
        finally:
            if restore is not None:
                restore()
    print("__CUPTI_OUT__:" + json.dumps(out), flush=True)


def _measure_cupti_items(gpu, backend, items, repeats=40, *, cache_dir=None):
    payload = {"items": items}
    with tempfile.TemporaryDirectory() as tmp_cache:
        eff_cache = str(cache_dir) if cache_dir is not None else tmp_cache
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        env["PYTHONPATH"] = str(REPO)
        if backend == "cubecl":
            env["CUBECL_TORCH_CACHE_DIR"] = eff_cache
        else:
            env["TORCHINDUCTOR_CACHE_DIR"] = eff_cache
        proc = subprocess.run(
            [
                PYTHON[backend],
                "-m",
                "cubecl_torch.testing.composed_qualify",
                "_cupti_worker",
                gpu,
                backend,
                json.dumps(payload),
                str(repeats),
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout)[-500:]
            return {
                it["key"]: {"status": "compile_failed", "error": err} for it in items
            }
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith("__CUPTI_OUT__:"):
                return json.loads(line.split(":", 1)[1])
        return {
            it["key"]: {"status": "missing_measurement", "error": "no __CUPTI_OUT__"}
            for it in items
        }


def _measure_cold_one(gpu, backend, case, pin=None):
    """Measures true cold first-call compile time in a fresh cache directory."""
    res = _measure_cupti_items(
        gpu, backend, [{"key": "cold", "case": case, "pin": pin}], repeats=10
    )
    return res.get("cold", {})


def cmd_timing(gpu, case_names, out_path, *, include_cold=False):
    all_cases = [c for c in qualification_cases() if c["timing"]]
    if case_names:
        all_cases = [c for c in qualification_cases() if c["name"] in case_names]

    triton_items = [{"key": c["name"], "case": c} for c in all_cases]
    cubecl_items = []
    for c in all_cases:
        cubecl_items.append(
            {"key": f"{c['name']}::cubek_rule", "case": c, "pin": "__cubek_rule__"}
        )
        cubecl_items.append(
            {"key": f"{c['name']}::native_only", "case": c, "pin": "__native_only__"}
        )

    with tempfile.TemporaryDirectory() as shared_cubecl_cache:
        print(f"[timing {gpu}] CUPTI+host Triton...", flush=True)
        cupti_triton = _measure_cupti_items(gpu, "triton", triton_items)
        print(
            f"[timing {gpu}] CUPTI+host CubeCL ({len(cubecl_items)} items)...",
            flush=True,
        )
        cupti_cubecl = _measure_cupti_items(
            gpu, "cubecl", cubecl_items, cache_dir=shared_cubecl_cache
        )
        print(f"[timing {gpu}] ncu Triton ({len(triton_items)} cases)...", flush=True)
        ncu_triton = _measure_ncu_items(gpu, "triton", triton_items)
        print(f"[timing {gpu}] ncu CubeCL ({len(cubecl_items)} items)...", flush=True)
        ncu_cubecl = _measure_ncu_items(
            gpu, "cubecl", cubecl_items, cache_dir=shared_cubecl_cache
        )

    cold_cases = [
        "rmsnorm_fwd-float32-2048x4096-normal",
        "rmsnorm_fwd-bfloat16-2048x4096-normal",
        "rmsnorm_dx-bfloat16-2048x4096-normal",
        "row_center-float32-2048x4096-offset",
    ]
    cold = {}
    if include_cold:
        by_name = {c["name"]: c for c in all_cases}
        for cname in cold_cases:
            if cname not in by_name:
                continue
            c = by_name[cname]
            print(f"[timing {gpu}] cold 1st-call {cname}...", flush=True)
            cold[cname] = {
                "triton_ms": _measure_cold_one(gpu, "triton", c).get("first_call_ms"),
                "cubek_rule_ms": _measure_cold_one(
                    gpu, "cubecl", c, "__cubek_rule__"
                ).get("first_call_ms"),
                "native_only_ms": _measure_cold_one(
                    gpu, "cubecl", c, "__native_only__"
                ).get("first_call_ms"),
            }

    report = {"gpu": gpu, "device": DEVICES[gpu], "cases": {}, "cold_first_call": cold}
    for c in all_cases:
        n = c["name"]
        nt = ncu_triton.get(n, {})
        nc = ncu_cubecl.get(f"{n}::cubek_rule", {})
        nn = ncu_cubecl.get(f"{n}::native_only", {})
        ct = cupti_triton.get(n, {})
        cc = cupti_cubecl.get(f"{n}::cubek_rule", {})
        cn = cupti_cubecl.get(f"{n}::native_only", {})
        t_us = nt.get("kernel_only_us")
        c_us = nc.get("kernel_only_us")
        n_us = nn.get("kernel_only_us")
        ratio = round(c_us / t_us, 3) if (t_us and c_us) else None
        native_ratio = round(n_us / t_us, 3) if (t_us and n_us) else None
        c_l = (nc.get("launches") or [{}])[0]
        t_l = (nt.get("launches") or [{}])[0]
        sel = (nc.get("chosen") or [{}])[0].get("resolved")
        report["cases"][n] = {
            "case": c,
            "cubek_selected": sel,
            "ncu_triton": nt,
            "ncu_cubek_rule": nc,
            "ncu_native_only": nn,
            "cupti_triton": ct,
            "cupti_cubek_rule": cc,
            "cupti_native_only": cn,
            "ncu_ratio_vs_triton": ratio,
            "native_ratio_vs_triton": native_ratio,
        }
        print(
            f"[timing {gpu}] {n:42s} | Triton={t_us}us | CubeK={c_us}us ({ratio}x, {sel}) "
            f"| native={n_us}us ({native_ratio}x) | regs={c_l.get('regs')}/{t_l.get('regs')} "
            f"| spill={nc.get('total_local_spill_sectors')} "
            f"| dram={c_l.get('dram_pct')}%/{t_l.get('dram_pct')}% "
            f"| spr_ld={c_l.get('gld_spr')}/{t_l.get('gld_spr')} "
            f"spr_st={c_l.get('gst_spr')}/{t_l.get('gst_spr')}",
            flush=True,
        )

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_band = sub.add_parser("band")
    p_band.add_argument("--gpu", choices=list(DEVICES), default="3080")
    p_band.add_argument("--out", type=Path)
    p_band.add_argument("--sweep-all", action="store_true")
    p_band.add_argument("--skip-special", action="store_true")
    p_band.add_argument("cases", nargs="*")

    p_time = sub.add_parser("timing")
    p_time.add_argument("--gpu", choices=list(DEVICES), default="3080")
    p_time.add_argument("--out", type=Path)
    p_time.add_argument("--cold", action="store_true")
    p_time.add_argument("cases", nargs="*")

    p_tref = sub.add_parser("_triton_ref_worker")
    p_tref.add_argument("gpu")
    p_tref.add_argument("cases_json")
    p_tref.add_argument("out_pt")

    p_tnf = sub.add_parser("_triton_nonfinite_worker")
    p_tnf.add_argument("gpu")
    p_tnf.add_argument("out_pt")

    p_ncu = sub.add_parser("_ncu_worker")
    p_ncu.add_argument("gpu")
    p_ncu.add_argument("backend")
    p_ncu.add_argument("payload_json")

    p_cupti = sub.add_parser("_cupti_worker")
    p_cupti.add_argument("gpu")
    p_cupti.add_argument("backend")
    p_cupti.add_argument("payload_json")
    p_cupti.add_argument("repeats")

    args = parser.parse_args(argv)
    if args.cmd == "band":
        cmd_band(
            args.gpu,
            args.cases,
            args.out,
            sweep_all=args.sweep_all,
            skip_special=args.skip_special,
        )
    elif args.cmd == "timing":
        cmd_timing(args.gpu, args.cases, args.out, include_cold=args.cold)
    elif args.cmd == "_triton_ref_worker":
        _triton_ref_worker(args.gpu, args.cases_json, args.out_pt)
    elif args.cmd == "_triton_nonfinite_worker":
        _triton_nonfinite_worker(args.gpu, args.out_pt)
    elif args.cmd == "_ncu_worker":
        _ncu_worker(args.gpu, args.backend, args.payload_json)
    elif args.cmd == "_cupti_worker":
        _cupti_worker(args.gpu, args.backend, args.payload_json, args.repeats)


if __name__ == "__main__":
    main()
