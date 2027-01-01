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

Run with ``.venv/bin/python -m cubecl_torch.testing.harnesses.composed_qualify``.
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

from cubecl_torch.testing.harnesses.extrema_timing import (
    PYTHON,
    REPO,
    resolve_cuda_device,
    resolve_device_name,
)
from cubecl_torch.testing.harnesses.stage3_qualify import distinct_prepared
from cubecl_torch.testing.harnesses.welford_band import (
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


def _softmax_fwd(x):
    return torch.nn.functional.softmax(x, dim=-1)


def _softmax_fwd_fp64(x):
    return (torch.nn.functional.softmax(x.double(), dim=-1),)


def _log_softmax_fwd(x):
    return torch.nn.functional.log_softmax(x, dim=-1)


def _log_softmax_fwd_fp64(x):
    return (torch.nn.functional.log_softmax(x.double(), dim=-1),)


def _logsumexp(x):
    return torch.logsumexp(x, dim=-1)


def _logsumexp_fp64(x):
    return (torch.logsumexp(x.double(), dim=-1),)


def _layernorm_fwd(x, w, b):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, 1e-5)


def _layernorm_fwd_fp64(x, w, b):
    return (
        torch.nn.functional.layer_norm(
            x.double(), (x.shape[-1],), w.double(), b.double(), 1e-5
        ),
    )


def _layernorm_dx(x, dy, w, mean, rstd):
    xf = x.float()
    xhat = (xf - mean.float()) * rstd.float()
    dyw = dy.float() * w.float()
    c1 = dyw.mean(dim=-1, keepdim=True)
    c2 = (dyw * xhat).mean(dim=-1, keepdim=True)
    return (rstd.float() * (dyw - c1 - xhat * c2)).to(x.dtype)


def _layernorm_dx_fp64(x, dy, w, mean, rstd):
    xd = x.double()
    xhat = (xd - mean.double()) * rstd.double()
    dyw = dy.double() * w.double()
    c1 = dyw.mean(dim=-1, keepdim=True)
    c2 = (dyw * xhat).mean(dim=-1, keepdim=True)
    return (rstd.double() * (dyw - c1 - xhat * c2),)


def _minmax_norm(x):
    xf = x.float()
    lo = xf.amin(-1, keepdim=True)
    hi = xf.amax(-1, keepdim=True)
    return ((xf - lo) / (hi - lo + 1e-5)).to(x.dtype)


def _minmax_norm_fp64(x):
    xd = x.double()
    lo = xd.amin(-1, keepdim=True)
    hi = xd.amax(-1, keepdim=True)
    return ((xd - lo) / (hi - lo + 1e-5),)


def _two_sum_stats(x):
    xf = x.float()
    return xf.sum(-1), (xf * xf).sum(-1)


def _two_sum_stats_fp64(x):
    xd = x.double()
    return xd.sum(-1), (xd * xd).sum(-1)


def _dual_norm(a, b):
    af, bf = a.float(), b.float()
    return (
        af * torch.rsqrt((af * af).sum(-1, keepdim=True) + 1e-5)
        + bf * torch.rsqrt((bf * bf).sum(-1, keepdim=True) + 1e-5)
    ).to(a.dtype)


def _dual_norm_fp64(a, b):
    ad, bd = a.double(), b.double()
    return (
        ad * torch.rsqrt((ad * ad).sum(-1, keepdim=True) + 1e-5)
        + bd * torch.rsqrt((bd * bd).sum(-1, keepdim=True) + 1e-5),
    )


def _two_pass_zscore(x):
    xf = x.float()
    mu = xf.mean(-1, keepdim=True)
    d = xf - mu
    return (d * torch.rsqrt((d * d).mean(-1, keepdim=True) + 1e-5)).to(x.dtype)


def _two_pass_zscore_fp64(x):
    xd = x.double()
    mu = xd.mean(-1, keepdim=True)
    d = xd - mu
    return (d * torch.rsqrt((d * d).mean(-1, keepdim=True) + 1e-5),)


def _cosine_sim(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def _cosine_sim_fp64(a, b):
    return (torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1),)


def _var_mean(x):
    return torch.var_mean(x, dim=-1, correction=0)


def _var_mean_fp64(x):
    xd = x.double()
    mean = xd.mean(-1)
    diff = xd - mean.unsqueeze(-1)
    var = (diff * diff).mean(-1)
    return var, mean


def _high_live_softmax(x, a, b, c):
    xf, af, bf, cf = x.float(), a.float(), b.float(), c.float()
    s = torch.nn.functional.softmax(xf + af * 0.5 + bf * 0.25 + cf * 0.125, dim=-1)
    return (s * (xf * 0.5 + af * 0.25 - bf * 0.125 + cf * 0.0625)).to(x.dtype)


def _high_live_softmax_fp64(x, a, b, c):
    xd, ad, bd, cd = x.double(), a.double(), b.double(), c.double()
    s = torch.nn.functional.softmax(xd + ad * 0.5 + bd * 0.25 + cd * 0.125, dim=-1)
    return (s * (xd * 0.5 + ad * 0.25 - bd * 0.125 + cd * 0.0625),)


def _high_live9_softmax(x, t1, t2, t3, t4, t5, t6, t7, t8):
    xs = [t.float() for t in (x, t1, t2, t3, t4, t5, t6, t7, t8)]
    s = torch.nn.functional.softmax(sum(xs), dim=-1)
    out = s * (
        xs[0]
        + xs[1] * 0.9
        + xs[2] * 0.8
        + xs[3] * 0.7
        + xs[4] * 0.6
        + xs[5] * 0.5
        + xs[6] * 0.4
        + xs[7] * 0.3
        + xs[8] * 0.2
    )
    return out.to(x.dtype)


def _high_live9_softmax_fp64(x, t1, t2, t3, t4, t5, t6, t7, t8):
    xs = [t.double() for t in (x, t1, t2, t3, t4, t5, t6, t7, t8)]
    s = torch.nn.functional.softmax(sum(xs), dim=-1)
    out = s * (
        xs[0]
        + xs[1] * 0.9
        + xs[2] * 0.8
        + xs[3] * 0.7
        + xs[4] * 0.6
        + xs[5] * 0.5
        + xs[6] * 0.4
        + xs[7] * 0.3
        + xs[8] * 0.2
    )
    return (out,)


def _log_sum_outer(x):
    return torch.log(x.float().sum(-1))


def _log_sum_outer_fp64(x):
    return (torch.log(x.double().sum(-1)),)


def _native_ln_welford(x, w, b):
    return torch.ops.aten.native_layer_norm.default(x, [x.shape[-1]], w, b, 1e-5)


def _native_ln_welford_fp64(x, w, b):
    xd = x.double()
    mean = xd.mean(dim=-1, keepdim=True)
    var = ((xd - mean) ** 2).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + 1e-5)
    y = (xd - mean) * rstd * w.double() + b.double()
    return y, mean, rstd


def _welford_plus_sum(x):
    xf = x.float()
    s = xf.sum(dim=-1)
    var, mean = torch.var_mean(xf, dim=-1, correction=0)
    y = (xf - mean.unsqueeze(-1)) / (torch.sqrt(var).unsqueeze(-1) + 1e-5)
    return s, y.to(x.dtype)


def _welford_plus_sum_fp64(x):
    xd = x.double()
    s = xd.sum(dim=-1)
    mean = xd.mean(dim=-1, keepdim=True)
    var = ((xd - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (xd - mean) / (torch.sqrt(var) + 1e-5)
    return s, y


def _group_norm_e2e(x, w, b):
    c, hw = x.shape
    side = round(hw**0.5)
    return torch.nn.functional.group_norm(
        x.view(1, c, side, side), 32, w, b, 1e-5
    ).view(c, hw)


def _group_norm_e2e_fp64(x, w, b):
    c, hw = x.shape
    side = round(hw**0.5)
    return (
        torch.nn.functional.group_norm(
            x.double().view(1, c, side, side), 32, w.double(), b.double(), 1e-5
        ).view(c, hw),
    )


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
    # Milestone 2A multi-reduction workloads
    "softmax_fwd": (_softmax_fwd, _softmax_fwd_fp64, ("y",)),
    "log_softmax_fwd": (_log_softmax_fwd, _log_softmax_fwd_fp64, ("y",)),
    "logsumexp": (_logsumexp, _logsumexp_fp64, ("y",)),
    "layernorm_fwd": (_layernorm_fwd, _layernorm_fwd_fp64, ("y",)),
    "layernorm_dx": (_layernorm_dx, _layernorm_dx_fp64, ("dx",)),
    "minmax_norm": (_minmax_norm, _minmax_norm_fp64, ("y",)),
    "two_sum_stats": (_two_sum_stats, _two_sum_stats_fp64, ("sum_x", "sum_x2")),
    "dual_norm": (_dual_norm, _dual_norm_fp64, ("y",)),
    "two_pass_zscore": (_two_pass_zscore, _two_pass_zscore_fp64, ("y",)),
    "cosine_sim": (_cosine_sim, _cosine_sim_fp64, ("y",)),
    "var_mean": (_var_mean, _var_mean_fp64, ("var", "mean")),
    "high_live_softmax": (_high_live_softmax, _high_live_softmax_fp64, ("y",)),
    "high_live9_softmax": (_high_live9_softmax, _high_live9_softmax_fp64, ("y",)),
    "log_sum_outer": (_log_sum_outer, _log_sum_outer_fp64, ("y",)),
    # Milestone 2B coupled Welford workloads
    "native_ln_welford": (
        _native_ln_welford,
        _native_ln_welford_fp64,
        ("y", "mean", "rstd"),
    ),
    "welford_plus_sum": (_welford_plus_sum, _welford_plus_sum_fp64, ("sum_x", "y")),
    "group_norm_e2e": (_group_norm_e2e, _group_norm_e2e_fp64, ("y",)),
}


def qualification_cases(suite="all"):
    """Returns the Section 4 composed-reduction qualification matrix.

    ``suite`` selects:
    - ``"m1"``: Milestone 1 single-reduction cases (76 cases).
    - ``"m2a"``: Milestone 2A multi-reduction cases plus core Milestone 1 reference
      workloads.
    - ``"m2b"``: Milestone 2B coupled Welford cases (LayerNorm Welford, unsplit
      ``var_mean``, mixed ``welford_reduce + sum``, and split GroupNorm /
      ``var_mean`` stages).
    - ``"all"``: All Milestone 1 + Milestone 2A + Milestone 2B cases.
    """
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
        milestone="m1",
        m1_ref=False,
        multi_stage=False,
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
                "milestone": milestone,
                "m1_ref": m1_ref,
                "multi_stage": multi_stage,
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

    # Mark core Milestone 1 reference workloads for matched inclusion in M2A suites.
    m1_ref_names = {
        "rmsnorm_fwd-float32-65536x8-normal",
        "rmsnorm_fwd-float32-2048x1024-normal",
        "rmsnorm_fwd-float32-2048x4096-normal",
        "rmsnorm_fwd-bfloat16-2048x4096-normal",
        "rmsnorm_fwd-float32-256x16384-normal",
        "rmsnorm_dx-bfloat16-2048x4096-normal",
        "row_center-float32-2048x4096-offset",
        "high_live_norm-float32-2048x4096-normal",
        "high_live9-bfloat16-32768x32-normal",
    }
    for c in cases:
        if c["name"] in m1_ref_names:
            c["m1_ref"] = True

    # -----------------------------------------------------------------------
    # 5. Milestone 2A multi-reduction workloads
    # -----------------------------------------------------------------------
    def add_m2a(kind, dtype, shape, *, dist="normal", sweep=False, timing=False):
        add(
            kind,
            dtype,
            shape,
            dist=dist,
            sweep=sweep,
            timing=timing,
            milestone="m2a",
        )

    # 5a. Dependent max -> sum: softmax_fwd (f32/bf16/f16, short/medium/long/offset)
    add_m2a("softmax_fwd", "float32", (65536, 8), timing=True)  # UnitHeld
    add_m2a("softmax_fwd", "float32", (65536, 16), timing=True)  # CubeGroupsHeld
    add_m2a("softmax_fwd", "float32", (4096, 37), sweep=True, timing=True)
    add_m2a("softmax_fwd", "float32", (4096, 64), timing=True)
    add_m2a("softmax_fwd", "float32", (2048, 773), timing=True)
    add_m2a("softmax_fwd", "float32", (2048, 1024), timing=True)
    add_m2a("softmax_fwd", "float32", (2048, 4096), sweep=True, timing=True)
    add_m2a("softmax_fwd", "float32", (2048, 4096), dist="offset", timing=True)
    add_m2a("softmax_fwd", "float32", (512, 8192), timing=True)
    add_m2a("softmax_fwd", "float32", (256, 16384), sweep=True, timing=True)
    add_m2a("softmax_fwd", "bfloat16", (65536, 32), timing=True)
    add_m2a("softmax_fwd", "bfloat16", (2048, 773), sweep=True, timing=True)
    add_m2a("softmax_fwd", "bfloat16", (2048, 1024), timing=True)
    add_m2a("softmax_fwd", "bfloat16", (2048, 4096), timing=True)
    add_m2a("softmax_fwd", "bfloat16", (512, 8192), sweep=True, timing=True)
    add_m2a("softmax_fwd", "bfloat16", (256, 16384), timing=True)
    add_m2a("softmax_fwd", "float16", (2048, 1024))
    add_m2a("softmax_fwd", "float16", (2048, 4096), timing=True)
    add_m2a("softmax_fwd", "float16", (256, 16384))

    # 5b. Dependent max -> sum + log: log_softmax_fwd
    add_m2a("log_softmax_fwd", "float32", (4096, 64), timing=True)
    add_m2a("log_softmax_fwd", "float32", (2048, 773), sweep=True, timing=True)
    add_m2a("log_softmax_fwd", "float32", (2048, 4096), timing=True)
    add_m2a("log_softmax_fwd", "float32", (256, 16384), sweep=True, timing=True)
    add_m2a("log_softmax_fwd", "bfloat16", (2048, 1024), timing=True)
    add_m2a("log_softmax_fwd", "bfloat16", (2048, 4096), timing=True)
    add_m2a("log_softmax_fwd", "float16", (2048, 4096))

    # 5c. Dependent outer-only max -> sum + log: logsumexp
    add_m2a("logsumexp", "float32", (65536, 16), timing=True)
    add_m2a("logsumexp", "float32", (4096, 37), sweep=True)
    add_m2a("logsumexp", "float32", (2048, 1024), timing=True)
    add_m2a("logsumexp", "float32", (2048, 4096), sweep=True, timing=True)
    add_m2a("logsumexp", "float32", (256, 16384), timing=True)
    add_m2a("logsumexp", "bfloat16", (2048, 1024), timing=True)
    add_m2a("logsumexp", "bfloat16", (512, 8192), timing=True)
    add_m2a("logsumexp", "float16", (2048, 1024))

    # 5d. Dependent sum -> div_rn -> sum (D <= 1024): layernorm_fwd
    add_m2a("layernorm_fwd", "float32", (4096, 64), timing=True)
    add_m2a("layernorm_fwd", "float32", (2048, 307), sweep=True, timing=True)
    add_m2a("layernorm_fwd", "float32", (2048, 768), timing=True)
    add_m2a("layernorm_fwd", "float32", (2048, 1024), sweep=True, timing=True)
    add_m2a("layernorm_fwd", "float32", (2048, 1024), dist="offset", timing=True)
    add_m2a("layernorm_fwd", "bfloat16", (2048, 307), timing=True)
    add_m2a("layernorm_fwd", "bfloat16", (2048, 768), timing=True)
    add_m2a("layernorm_fwd", "bfloat16", (2048, 1024), sweep=True, timing=True)
    add_m2a("layernorm_fwd", "float16", (2048, 1024), timing=True)

    # 5e. Independent M=2 parallel sums: layernorm_dx
    add_m2a("layernorm_dx", "float32", (32768, 32), timing=True)
    add_m2a("layernorm_dx", "float32", (2048, 773), sweep=True, timing=True)
    add_m2a("layernorm_dx", "float32", (2048, 1024), timing=True)
    add_m2a("layernorm_dx", "float32", (2048, 4096), timing=True)
    add_m2a("layernorm_dx", "float32", (256, 16384), sweep=True, timing=True)
    add_m2a("layernorm_dx", "bfloat16", (2048, 1024), timing=True)
    add_m2a("layernorm_dx", "bfloat16", (2048, 4096), sweep=True, timing=True)
    add_m2a("layernorm_dx", "bfloat16", (512, 8192), timing=True)
    add_m2a("layernorm_dx", "bfloat16", (256, 16384), timing=True)
    add_m2a("layernorm_dx", "float16", (2048, 4096))

    # 5f. Independent min + max: minmax_norm
    add_m2a("minmax_norm", "float32", (4096, 64), timing=True)
    add_m2a("minmax_norm", "float32", (2048, 1024), sweep=True, timing=True)
    add_m2a("minmax_norm", "float32", (2048, 4096), timing=True)
    add_m2a("minmax_norm", "float32", (256, 16384), sweep=True, timing=True)
    add_m2a("minmax_norm", "bfloat16", (2048, 1024), timing=True)
    add_m2a("minmax_norm", "bfloat16", (2048, 4096), timing=True)

    # 5g. Independent M=2 outer-only: two_sum_stats
    add_m2a("two_sum_stats", "float32", (65536, 16), timing=True)
    add_m2a("two_sum_stats", "float32", (2048, 1024), sweep=True, timing=True)
    add_m2a("two_sum_stats", "float32", (2048, 4096), timing=True)
    add_m2a("two_sum_stats", "float32", (256, 16384), timing=True)
    add_m2a("two_sum_stats", "bfloat16", (2048, 1024), timing=True)

    # 5h. Independent M=2 dual-input: dual_norm
    add_m2a("dual_norm", "float32", (2048, 1024), sweep=True, timing=True)
    add_m2a("dual_norm", "float32", (2048, 4096), timing=True)
    add_m2a("dual_norm", "float32", (256, 16384), timing=True)
    add_m2a("dual_norm", "bfloat16", (2048, 4096), timing=True)

    # 5i. Dependent sum -> sum (arbitrary D): two_pass_zscore
    add_m2a("two_pass_zscore", "float32", (4096, 64), timing=True)
    add_m2a("two_pass_zscore", "float32", (2048, 773))
    add_m2a("two_pass_zscore", "float32", (2048, 4096), sweep=True, timing=True)
    add_m2a("two_pass_zscore", "float32", (2048, 4096), dist="offset", timing=True)
    add_m2a("two_pass_zscore", "float32", (256, 16384), sweep=True, timing=True)
    add_m2a("two_pass_zscore", "bfloat16", (2048, 4096), timing=True)

    # 5j. Mixed parallel+dependent outer-only: cosine_sim
    add_m2a("cosine_sim", "float32", (65536, 16), timing=True)
    add_m2a("cosine_sim", "float32", (2048, 1024), sweep=True, timing=True)
    add_m2a("cosine_sim", "float32", (2048, 4096), timing=True)
    add_m2a("cosine_sim", "float32", (256, 16384), sweep=True, timing=True)
    add_m2a("cosine_sim", "bfloat16", (2048, 1024), timing=True)
    add_m2a("cosine_sim", "bfloat16", (512, 8192), timing=True)

    # 5k. Dependent sum -> div_rn -> sum outer-only (D <= 1024): var_mean
    add_m2a("var_mean", "float32", (4096, 64), timing=True)
    add_m2a("var_mean", "float32", (2048, 307), sweep=True, timing=True)
    add_m2a("var_mean", "float32", (2048, 1024), timing=True)
    add_m2a("var_mean", "float32", (2048, 1024), dist="offset", timing=True)
    add_m2a("var_mean", "bfloat16", (2048, 1024), timing=True)

    # 5l. Unseen high-live multi-barrier & narrow-Streaming multi-barrier cases
    add_m2a("high_live_softmax", "float32", (32768, 32), timing=True)
    add_m2a("high_live_softmax", "float32", (16384, 128), timing=True)
    add_m2a("high_live_softmax", "float32", (2048, 4096), timing=True)
    add_m2a("high_live_softmax", "float32", (512, 8192), timing=True)
    add_m2a("high_live_softmax", "bfloat16", (512, 8192), timing=True)
    add_m2a("high_live9_softmax", "bfloat16", (65536, 16), timing=True)
    add_m2a("high_live9_softmax", "bfloat16", (32768, 32), timing=True)
    add_m2a("high_live9_softmax", "bfloat16", (16384, 128), timing=True)
    add_m2a("high_live9_softmax", "bfloat16", (8192, 256), timing=True)

    # -----------------------------------------------------------------------
    # 6. Milestone 2B coupled Welford workloads
    # -----------------------------------------------------------------------
    def add_m2b(
        kind,
        dtype,
        shape,
        *,
        dist="normal",
        sweep=False,
        timing=False,
        multi_stage=False,
    ):
        add(
            kind,
            dtype,
            shape,
            dist=dist,
            sweep=sweep,
            timing=timing,
            milestone="m2b",
            multi_stage=multi_stage,
        )

    # 6a. native_layer_norm (training mode -> welford_reduce, D = 1280..16384, normal & offset)
    add_m2b("native_ln_welford", "float32", (512, 1280), sweep=True, timing=True)
    add_m2b("native_ln_welford", "float32", (512, 1280), dist="offset", timing=True)
    add_m2b("native_ln_welford", "float32", (2048, 4096), sweep=True, timing=True)
    add_m2b("native_ln_welford", "float32", (2048, 4096), dist="offset", timing=True)
    add_m2b("native_ln_welford", "float32", (512, 8192), timing=True)
    add_m2b("native_ln_welford", "float32", (256, 16384), sweep=True, timing=True)
    add_m2b("native_ln_welford", "float32", (256, 16384), dist="offset")
    add_m2b("native_ln_welford", "bfloat16", (512, 1280), sweep=True, timing=True)
    add_m2b("native_ln_welford", "bfloat16", (2048, 4096), sweep=True, timing=True)
    add_m2b("native_ln_welford", "bfloat16", (512, 8192), timing=True)
    add_m2b("native_ln_welford", "bfloat16", (256, 16384), timing=True)
    add_m2b("native_ln_welford", "float16", (512, 1280))
    add_m2b("native_ln_welford", "float16", (2048, 4096), timing=True)
    add_m2b("native_ln_welford", "float16", (256, 16384))

    # 6b. Unsplit var_mean (welford_reduce) + independent GroupNorm stage 0 geometry (160x8192)
    add_m2b("var_mean", "float32", (300, 4096), sweep=True, timing=True)
    add_m2b("var_mean", "float32", (300, 4096), dist="offset", timing=True)
    add_m2b("var_mean", "float32", (2048, 8192), sweep=True, timing=True)
    add_m2b("var_mean", "bfloat16", (2048, 8192), timing=True)
    add_m2b("var_mean", "float16", (2048, 8192))
    add_m2b("var_mean", "float32", (160, 8192), sweep=True, timing=True)
    add_m2b("var_mean", "bfloat16", (160, 8192), timing=True)

    # 6c. Mixed welford_reduce + sum in a single cooperative barrier
    add_m2b("welford_plus_sum", "float32", (300, 4096), sweep=True, timing=True)
    add_m2b("welford_plus_sum", "float32", (2048, 4096), dist="offset", timing=True)
    add_m2b("welford_plus_sum", "bfloat16", (300, 4096), timing=True)

    # 6d. Split Welford end-to-end: unmasked 2-stage GroupNorm 1x320x64x64 (320x4096),
    #     plus mixed native masked-producer + ecosystem welford_combine end-to-end
    #     (GroupNorm 1x640x32x32 -> 640x1024, var_mean 8x300000, var_mean 2x1048579).
    add_m2b("group_norm_e2e", "float32", (320, 4096), timing=True, multi_stage=True)
    add_m2b("group_norm_e2e", "bfloat16", (320, 4096), timing=True, multi_stage=True)
    add_m2b("group_norm_e2e", "float32", (640, 1024), timing=True, multi_stage=True)
    add_m2b("group_norm_e2e", "bfloat16", (640, 1024), timing=True, multi_stage=True)
    add_m2b("var_mean", "float32", (8, 300000), timing=True, multi_stage=True)
    add_m2b("var_mean", "float32", (2, 1048579), timing=True, multi_stage=True)

    if suite == "m1":
        return [c for c in cases if c["milestone"] == "m1"]
    if suite == "m2a":
        return [c for c in cases if c["milestone"] == "m2a" or c["m1_ref"]]
    if suite == "m2b":
        return [c for c in cases if c["milestone"] == "m2b"]
    if suite == "all":
        return cases
    raise ValueError(f"unknown suite {suite!r}")


def _gpu_index(torch_mod, gpu):
    return resolve_cuda_device(torch_mod, gpu)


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
        elif kind in ("high_live9", "high_live9_softmax"):
            extra = [
                torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                    dtype
                )
                for _ in range(8)
            ]
            batches.append((x, *extra))
        elif kind in ("layernorm_fwd", "native_ln_welford"):
            w = (
                torch_mod.randn((cols,), generator=g, dtype=torch_mod.float32) * 0.5
                + 1.0
            ).to(dtype)
            b_ = (
                torch_mod.randn((cols,), generator=g, dtype=torch_mod.float32) * 0.2
            ).to(dtype)
            batches.append((x, w, b_))
        elif kind == "group_norm_e2e":
            w = (
                torch_mod.randn((rows,), generator=g, dtype=torch_mod.float32) * 0.5
                + 1.0
            ).to(dtype)
            b_ = (
                torch_mod.randn((rows,), generator=g, dtype=torch_mod.float32) * 0.2
            ).to(dtype)
            batches.append((x, w, b_))
        elif kind == "layernorm_dx":
            dy = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                dtype
            )
            w = (
                torch_mod.randn((cols,), generator=g, dtype=torch_mod.float32) * 0.5
                + 1.0
            ).to(dtype)
            mean = (
                torch_mod.randn((rows, 1), generator=g, dtype=torch_mod.float32) * 0.5
            ).to(dtype)
            rstd = (
                torch_mod.rand((rows, 1), generator=g, dtype=torch_mod.float32) * 0.8
                + 0.4
            ).to(dtype)
            batches.append((x, dy, w, mean, rstd))
        elif kind in ("dual_norm", "cosine_sim"):
            y_ = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                dtype
            )
            batches.append((x, y_))
        elif kind == "high_live_softmax":
            a = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                dtype
            )
            b_ = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                dtype
            )
            c_ = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
                dtype
            )
            batches.append((x, a, b_, c_))
        elif kind in (
            "row_center",
            "l2_norm",
            "softmax_fwd",
            "log_softmax_fwd",
            "logsumexp",
            "minmax_norm",
            "two_sum_stats",
            "two_pass_zscore",
            "var_mean",
            "log_sum_outer",
            "welford_plus_sum",
        ):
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
            "cubecl_torch.testing.harnesses.composed_qualify",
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
        timeout=1200,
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
                    "semantic": semantic if case.get("multi_stage") else None,
                    "layouts": kwargs.get("layouts")
                    if case.get("multi_stage")
                    else None,
                }
            )
            if not case.get("multi_stage"):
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


def evaluate_independent_fp64_contract(
    *,
    dtype_name: str,
    dist: str,
    mean_rms_eps: float,
    max_rms_eps: float,
    nonfinite: int = 0,
) -> str:
    """Evaluate the magnitude-invariant independent FP64 numerical contract.

    Uses RMS/epsilon-normalized mean and maximum error
    (``err / (eps(dtype) * max(rms(ref), 1.0))``) so both unit-scale normalized
    outputs (``y``, ``rstd``) and large-magnitude unnormalized reductions
    (e.g., ``sum_x`` at ~4.1e5 under ``+100`` offset) retain meaningful mean and
    maximum bounds without conflating RMS-scaled error with per-element ULPs.
    """
    if nonfinite > 0:
        return "fail"
    if dtype_name == "float32":
        if dist == "offset":
            ok = mean_rms_eps <= 64.0 and max_rms_eps <= 512.0
        else:
            ok = mean_rms_eps <= 4.0 and max_rms_eps <= 64.0
    elif dtype_name in ("float16", "bfloat16"):
        if dist == "offset":
            ok = mean_rms_eps <= 32.0 and max_rms_eps <= 256.0
        else:
            ok = mean_rms_eps <= 4.0 and max_rms_eps <= 32.0
    else:
        ok = mean_rms_eps <= 4.0 and max_rms_eps <= 64.0
    return "pass" if ok else "fail"


def _independent_fp64_metrics(value, reference, dtype_name, dist):
    """Independent fp64 accuracy metrics and contract.

    Never weakens the Triton-relative band; provides an architecture- and
    Triton-independent numerical contract for distinguishing genuine arithmetic
    errors from 1-3% Triton schedule shifts across SM generations.

    Distinguishes:
    - ``mean_rms_eps`` / ``max_rms_eps``: error normalized by
      ``eps(dtype) * max(rms(reference), 1.0)`` (magnitude-invariant, safe on
      both zero-crossing outputs and large-magnitude sums).
    - ``median_ulp``: actual per-element IEEE ULP distance via ``nextafter``
      over elements away from zero (``|ref| >= 1e-3 * rms_scale``).
    """
    import torch

    finite = reference.isfinite()
    if not bool(finite.any()):
        return {
            "max_abs": 0.0,
            "rms_scale": 1.0,
            "mean_rms_eps": 0.0,
            "max_rms_eps": 0.0,
            "median_ulp": 0.0,
            "fp64_contract": "pass",
        }
    val_d = value.double()[finite]
    ref_d = reference.double()[finite]
    nonfinite = int((~val_d.isfinite()).sum().item())
    abs_err = (val_d - ref_d).abs()
    mean_abs_v = float(abs_err.mean().item())
    max_abs_v = float(abs_err.max().item())

    finfo = torch.finfo(value.dtype)
    rms_scale = max(float(ref_d.pow(2).mean().sqrt().item()), 1.0)
    scale_unit = float(finfo.eps) * rms_scale
    mean_rms_eps = mean_abs_v / scale_unit
    max_rms_eps = max_abs_v / scale_unit

    # Actual per-element IEEE ULP distance on elements away from zero-crossings.
    nz = ref_d.abs() >= (1e-3 * rms_scale)
    if bool(nz.any()):
        ref_cast = ref_d[nz].to(value.dtype)
        inf_like = torch.full_like(ref_cast, float("inf"))
        ulp_step = (
            (torch.nextafter(ref_cast, inf_like).double() - ref_cast.double())
            .abs()
            .clamp_min(float(finfo.tiny))
        )
        median_ulp = float((abs_err[nz] / ulp_step).median().item())
    else:
        median_ulp = 0.0

    verdict = evaluate_independent_fp64_contract(
        dtype_name=dtype_name,
        dist=dist,
        mean_rms_eps=mean_rms_eps,
        max_rms_eps=max_rms_eps,
        nonfinite=nonfinite,
    )

    return {
        "max_abs": max_abs_v,
        "rms_scale": rms_scale,
        "mean_rms_eps": round(mean_rms_eps, 4),
        "max_rms_eps": round(max_rms_eps, 4),
        "median_ulp": round(median_ulp, 4),
        "fp64_contract": verdict,
    }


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
    fp64_failed_outs = []
    for oi, oname in enumerate(out_names):
        c_rows = []
        t_rows = []
        c_means = []
        t_means = []
        c_max_abs = 0.0
        c_rms_scales = []
        c_mean_rms_eps = []
        c_max_rms_eps = 0.0
        c_median_ulps = []
        c_fp64_ok = True
        for args, got_list, t_batch in zip(
            batches, outputs, triton_rec["batches"], strict=True
        ):
            r64 = fn64(*args)[oi]
            g_cpu = got_list[oi]
            c_means.append(mean_abs(g_cpu, r64))
            t_means.append(t_batch[oname]["mean_abs"])
            c_rows.extend(row_errors(g_cpu, r64).tolist())
            t_rows.extend(t_batch[oname]["row_err"].tolist())
            ind = _independent_fp64_metrics(g_cpu, r64, case["dtype"], case["dist"])
            c_max_abs = max(c_max_abs, ind["max_abs"])
            c_rms_scales.append(ind["rms_scale"])
            c_mean_rms_eps.append(ind["mean_rms_eps"])
            c_max_rms_eps = max(c_max_rms_eps, ind["max_rms_eps"])
            c_median_ulps.append(ind["median_ulp"])
            if ind["fp64_contract"] != "pass":
                c_fp64_ok = False
        st = sign_test(c_rows, t_rows)
        st["p_mean"] = mean_difference(c_rows, t_rows)
        is_out = outside(st)
        if is_out:
            outside_outs.append(oname)
        if not c_fp64_ok:
            fp64_failed_outs.append(oname)
        c_m = statistics.mean(c_means)
        t_m = statistics.mean(t_means)
        ratio = round(c_m / t_m, 4) if t_m > 0 else (1.0 if c_m == 0.0 else None)
        per_out[oname] = {
            "outside": is_out,
            "mean_ratio": ratio,
            "cubecl_mean": c_m,
            "triton_mean": t_m,
            "cubecl_max_abs": c_max_abs,
            "cubecl_rms_scale": round(statistics.mean(c_rms_scales), 4),
            "cubecl_mean_rms_eps": round(statistics.mean(c_mean_rms_eps), 4),
            "cubecl_max_rms_eps": round(c_max_rms_eps, 4),
            "cubecl_median_ulp": round(statistics.mean(c_median_ulps), 4),
            "fp64_contract": "pass" if c_fp64_ok else "fail",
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
        "fp64_contract_status": "fail" if fp64_failed_outs else "pass",
        "fp64_contract_failed": fp64_failed_outs,
        "bridge_launches": launches,
        "outputs": per_out,
        "chosen": chosen_log,
    }


NONFINITE_SPECS = (
    # Milestone 1 single-reduction nonfinite specs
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
    # Milestone 2A multi-reduction nonfinite / -0.0 / log(<=0) / div_rn specs
    ("softmax_fwd", "float32", (16, 64)),
    ("softmax_fwd", "bfloat16", (16, 773)),
    ("softmax_fwd", "float32", (256, 16384)),
    ("log_softmax_fwd", "float32", (16, 64)),
    ("log_softmax_fwd", "bfloat16", (16, 773)),
    ("log_softmax_fwd", "float32", (256, 16384)),
    ("logsumexp", "float32", (16, 64)),
    ("logsumexp", "float32", (256, 16384)),
    ("minmax_norm", "float32", (16, 64)),
    ("minmax_norm", "float32", (256, 16384)),
    ("layernorm_fwd", "float32", (16, 307)),
    ("layernorm_fwd", "bfloat16", (16, 307)),
    ("var_mean", "float32", (16, 307)),
    ("layernorm_dx", "float32", (16, 64)),
    ("layernorm_dx", "bfloat16", (256, 16384)),
    ("cosine_sim", "float32", (16, 64)),
    ("cosine_sim", "float32", (256, 16384)),
    ("log_sum_outer", "float32", (16, 64)),
)


NONFINITE_SPECS_M2B = (
    ("native_ln_welford", "float32", (16, 1280)),
    ("native_ln_welford", "bfloat16", (16, 1280)),
    ("native_ln_welford", "float32", (64, 16384)),
    ("var_mean", "float32", (16, 4096)),
    ("welford_plus_sum", "float32", (16, 4096)),
)


def _nonfinite_specs_for_suite(suite):
    if suite == "m2b":
        return NONFINITE_SPECS_M2B
    if suite == "all":
        return NONFINITE_SPECS + NONFINITE_SPECS_M2B
    return NONFINITE_SPECS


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
    x[5, :] = -0.0
    x[6, :] = float("-inf")
    x[7, :] = 1.0  # exact div_rn constant row (especially D=307) & zero-range row
    x[8, :] = -1.0  # negative sum for log(<0)
    if dt_name == "float32":
        # Large finite value whose square overflows f32 to +inf.
        x[9, 0] = 1e30
    if kind == "rmsnorm_fwd":
        w = torch_mod.ones((cols,), dtype=dtype)
        return (x, w)
    if kind in ("layernorm_fwd", "native_ln_welford"):
        w = torch_mod.ones((cols,), dtype=dtype)
        b = (torch_mod.arange(cols, dtype=torch_mod.float32) * 0.01 - 0.5).to(dtype)
        return (x, w, b)
    if kind == "rmsnorm_dx":
        dy = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
            dtype
        )
        dy[10, 0] = float("nan")
        dy[11, 0] = float("inf")
        w = torch_mod.ones((cols,), dtype=dtype)
        rstd = torch_mod.ones((rows, 1), dtype=dtype)
        rstd[12, 0] = float("inf")
        return (x, dy, w, rstd)
    if kind == "layernorm_dx":
        dy = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
            dtype
        )
        dy[10, 0] = float("nan")
        dy[11, 0] = float("inf")
        w = torch_mod.ones((cols,), dtype=dtype)
        mean = torch_mod.zeros((rows, 1), dtype=dtype)
        rstd = torch_mod.ones((rows, 1), dtype=dtype)
        rstd[12, 0] = float("inf")
        return (x, dy, w, mean, rstd)
    if kind == "cosine_sim":
        y = torch_mod.randn((rows, cols), generator=g, dtype=torch_mod.float32).to(
            dtype
        )
        y[3, :] = 0.0
        y[10, 0] = float("nan")
        y[11, 0] = float("inf")
        return (x, y)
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


def _triton_nonfinite_worker(gpu, out_pt, suite="all"):
    global torch
    import torch

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)
    saved = {"gpu": gpu, "device": torch.cuda.get_device_name(dev), "cases": {}}
    for kind, dt_name, (rows, cols) in _nonfinite_specs_for_suite(suite):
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


def capture_triton_nonfinite(gpu, out_pt, suite="all"):
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run(
        [
            PYTHON["triton"],
            "-m",
            "cubecl_torch.testing.harnesses.composed_qualify",
            "_triton_nonfinite_worker",
            gpu,
            str(out_pt),
            suite,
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
            f"Triton nonfinite capture failed ({proc.returncode}):\n"
            f"{proc.stdout[-800:]}\n{proc.stderr[-800:]}"
        )


def _run_nonfinite_checks(torch_mod, gpu, suite="all"):
    """Nonfinite classification checks (NaN, +inf, -inf, finite, overflow, zero)
    directly comparing Inductor+Triton and ``cubecl_torch`` (``cubek_rule``)
    element-by-element on identical inputs across HeldRow and Streaming regimes."""
    import cubecl_torch.inductor as ci
    from cubecl_torch.inductor import tuning
    from cubecl_torch.runtime import bridge

    specs = _nonfinite_specs_for_suite(suite)
    with tempfile.TemporaryDirectory() as scratch:
        nf_pt = Path(scratch) / f"triton-nonfinite-{gpu}.pt"
        capture_triton_nonfinite(gpu, nf_pt, suite=suite)
        triton_nf = torch_mod.load(nf_pt, weights_only=False)["cases"]

    results = []
    for kind, dt_name, (rows, cols) in specs:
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
        eager_raw = fn(*(a.cuda() for a in args))
        torch_mod.cuda.synchronize()
        eager_t = eager_raw if isinstance(eager_raw, tuple) else (eager_raw,)
        ref64_t = fn64(*args)

        mismatches = []
        per_out = {}
        for oname, gv, ev, r64 in zip(out_names, got_t, eager_t, ref64_t, strict=True):
            g_cpu = gv.detach().cpu()
            e_cpu = ev.detach().cpu()
            g_cls = _classify_nonfinite(torch_mod, g_cpu)
            e_cls = _classify_nonfinite(torch_mod, e_cpu)
            t_cls = t_rec["outputs"][oname]["cls"]
            t_counts = t_rec["outputs"][oname]["counts"]
            e_counts = _class_counts(e_cls)
            g_counts = _class_counts(g_cls)
            triton_exact = bool(torch_mod.equal(g_cls, t_cls))
            eager_exact = bool(torch_mod.equal(g_cls, e_cls))
            n_diff = int((g_cls != t_cls).sum().item())
            # On rows 0..8 (explicit NaN/+inf/-inf/0/-0/all-(-inf)/1/-1), fp64 finite/nonfinite
            # boundary must match; for Welford kernels, ±inf rows intentionally yield NaN in both
            # PyTorch eager Welford and CubeCL whereas naive sum/N fp64 yields ±inf, so matching
            # Inductor+Triton OR PyTorch eager CUDA + `r64_fin_ok` + `r64_nan_ok` is authoritative.
            # (On sm_120, Inductor+Triton has been observed to emit finite `rstd` on `-inf` rows
            # where both fp64 and PyTorch eager CUDA emit `NaN`.)
            r64_cls = _classify_nonfinite(torch_mod, r64[:9])
            is_welford_out = kind == "native_ln_welford" or (
                kind == "var_mean" and cols > 1024
            )
            is_welford_mean = oname == "mean" and is_welford_out
            r64_nan_ok = (
                bool(torch_mod.equal((g_cls[:9] == 3) & (r64_cls == 3), r64_cls == 3))
                if is_welford_mean
                else bool(torch_mod.equal(g_cls[:9] == 3, r64_cls == 3))
            )
            r64_fin_ok = bool(torch_mod.equal(g_cls[:9] == 0, r64_cls == 0))
            div_rn_ok = True
            if (kind == "layernorm_fwd" and cols == 307) or (
                kind == "native_ln_welford" and oname == "y"
            ):
                div_rn_ok = bool(torch_mod.equal(g_cpu[7], args[2]))
            elif kind == "var_mean" and cols in (307, 4096):
                if oname == "var":
                    div_rn_ok = g_cpu[7].item() == 0.0
                elif oname == "mean":
                    div_rn_ok = g_cpu[7].item() == 1.0
            # On masked 1-pass Welford rows (`all -inf`, e.g. D=1280 with R0_BLOCK=2048),
            # Triton's unguarded `welford_combine` turns `(-inf, 0, 1) + (0, 0, 0)` into NaN
            # via `inf * 0 = NaN`, whereas our exact zero-weight partial contract preserves
            # `-inf` (matching the float64 reference `r64_cls`) while `rstd` and `y` remain
            # exact `NaN` matching both Triton and float64.
            triton_or_exact_welford = (
                triton_exact
                or (is_welford_out and eager_exact)
                or (
                    is_welford_mean
                    and bool(torch_mod.equal(g_cls == 0, t_cls == 0))
                    and bool(
                        torch_mod.all(
                            (g_cls[:9] == t_cls[:9]) | (g_cls[:9] == r64_cls)
                        ).item()
                    )
                    and bool(torch_mod.equal(g_cls[9:], t_cls[9:]))
                )
            )
            per_out[oname] = {
                "elements": int(g_cls.numel()),
                "triton_counts": t_counts,
                "eager_counts": e_counts,
                "cubecl_counts": g_counts,
                "diff_elements": n_diff,
                "triton_exact": triton_exact,
                "eager_exact": eager_exact,
                "triton_or_r64_welford_mean": triton_or_exact_welford,
                "r64_nan_ok": r64_nan_ok,
                "r64_fin_ok": r64_fin_ok,
                "div_rn_ok": div_rn_ok,
            }
            if not (
                triton_or_exact_welford and r64_nan_ok and r64_fin_ok and div_rn_ok
            ):
                mismatches.append({"out": oname, **per_out[oname]})
        composed_ok = (
            launches >= 1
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
    global torch
    torch = torch_mod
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

        # Part C (Milestone 2A): dynamic multi-barrier softmax (K=2) crossing
        # HeldRow (64) -> CubeHeld (2048) -> CubeStreaming (32768) -> HeldRow (64)
        # on ONE AutotunedKernel under default admission (no override).
        # Use 512 outer rows (>= 2 * SM count through 256 SMs) so Inductor keeps
        # the reduction single-stage across Ampere/Ada/Hopper/Blackwell while
        # still transitioning into CubeStreaming at D=32768.
        if True:
            torch_mod._dynamo.reset()
            tuning.CACHE.clear()
            compiled_sm = torch_mod.compile(
                _softmax_fwd, backend=ci.compile_backend, dynamic=True
            )
            sm_transitions = []
            for rows, cols in [(512, 64), (512, 2048), (512, 32768), (512, 64)]:
                g = torch_mod.Generator(device="cpu").manual_seed(700 + rows + cols)
                x = torch_mod.randn(
                    (rows, cols), generator=g, dtype=torch_mod.float32
                ).cuda()
                before = bridge.launch_count()
                y = compiled_sm(x)
                torch_mod.cuda.synchronize()
                launches = bridge.launch_count() - before
                ref = _softmax_fwd_fp64(x.cpu())[0]
                max_err = (y.cpu().double() - ref).abs().max().item()
                k = next(
                    v for v in tuning.CACHE.values() if v.semantic.get("schema") == 3
                )
                resolved = {}
                if k.last is not None and hasattr(k.last.kernel, "_resolved"):
                    resolved = {
                        str(kk): vv[0] for kk, vv in k.last.kernel._resolved.items()
                    }
                sm_transitions.append(
                    {
                        "shape": [rows, cols],
                        "bridge_launches": launches,
                        "max_err": max_err,
                        "plan": k.last.plan.to_dict() if k.last else None,
                        "resolved_cache": resolved,
                        "kernel_count": len(tuning.CACHE),
                    }
                )

            # Part D (Milestone 2A): outer-only K=2 logsumexp symbolic-stride
            # supported -> unsupported (noncontig) -> supported fallback.
            sym_lse = {
                "schema": 3,
                "numel": s0,
                "index_dtype": "int64",
                "outer": s0,
                "reduction_extent": s1,
                "scalars": sym_desc["scalars"],
                "buffers": [
                    sym_desc["buffers"][0],
                    {
                        "access": "write",
                        "dtype": "float32",
                        "size": [s0],
                        "stride": [{"op": "constant", "value": 1}],
                        "offset": c0,
                    },
                ],
                "ops": [
                    sym_desc["ops"][0],
                    {
                        "id": "m",
                        "op": "reduction",
                        "reduction_type": "max",
                        "args": ["x"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                        "source_dtype": "float32",
                        "accumulator_dtype": "float32",
                    },
                    {
                        "id": "d",
                        "op": "sub",
                        "args": ["x", "m"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                    },
                    {
                        "id": "e",
                        "op": "exp",
                        "args": ["d"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                    },
                    {
                        "id": "s",
                        "op": "reduction",
                        "reduction_type": "sum",
                        "args": ["e"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                        "source_dtype": "float32",
                        "accumulator_dtype": "float32",
                    },
                    {
                        "id": "ls",
                        "op": "log",
                        "args": ["s"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                    },
                    {
                        "id": "out",
                        "op": "add",
                        "args": ["m", "ls"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                    },
                    {
                        "op": "store",
                        "buffer": 1,
                        "args": ["out"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                        "index": {"op": "linear"},
                        "iteration_scope": "outer",
                    },
                ],
            }
            ak_lse = tuning.AutotunedKernel(
                sym_lse,
                torch_mod.device(f"cuda:{torch_mod.cuda.current_device()}"),
                "first_use",
                layouts={"x": sym_layout},
            )
            lse_seq = []
            for label, (m, n, os_, rs_) in [
                ("supported_contig_1", (16, 64, 64, 1)),
                ("unsupported_noncontig", (16, 64, 1, 16)),
                ("supported_extent1", (16, 1, 1, 1)),
                ("supported_contig_2", (16, 64, 64, 1)),
            ]:
                x_flat = torch_mod.randn(
                    (m * n,), device="cuda", dtype=torch_mod.float32
                )
                x_view = x_flat.as_strided((m, n), (os_, rs_))
                y_out = torch_mod.empty((m,), device="cuda", dtype=torch_mod.float32)
                before = bridge.launch_count()
                ak_lse((m, n, os_, rs_), x_view, y_out)
                torch_mod.cuda.synchronize()
                launches = bridge.launch_count() - before
                ref_out = torch_mod.logsumexp(x_view.double(), dim=-1)
                max_err = (y_out.double() - ref_out).abs().max().item()
                lse_seq.append(
                    {
                        "step": label,
                        "scalars": [m, n, os_, rs_],
                        "bridge_launches": launches,
                        "selected_strategy": ak_lse.last.plan.strategy,
                        "selected_candidate": ak_lse.last.plan.candidate,
                        "max_err": max_err,
                    }
                )

        # Part E (Milestone 2B): dynamic native_layer_norm (welford_reduce) crossing
        # HeldRow (64) -> CubeHeld (2048) -> CubeStreaming (32768) -> HeldRow (64)
        # on ONE AutotunedKernel under pinned M2B admission.
        welf_transitions = []
        welf_seq = []
        restore_m2b, _ = _pin_composed("__cubek_rule__", allow_qualification=True)
        try:
            torch_mod._dynamo.reset()
            tuning.CACHE.clear()

            def _ln_dyn(x):
                return torch_mod.ops.aten.native_layer_norm.default(
                    x, [x.shape[-1]], None, None, 1e-5
                )

            compiled_ln = torch_mod.compile(
                _ln_dyn, backend=ci.compile_backend, dynamic=True
            )
            for rows, cols in [(256, 64), (256, 2048), (256, 32768), (256, 64)]:
                g = torch_mod.Generator(device="cpu").manual_seed(900 + rows + cols)
                x = torch_mod.randn(
                    (rows, cols), generator=g, dtype=torch_mod.float32
                ).cuda()
                before = bridge.launch_count()
                y, m, r = compiled_ln(x)
                torch_mod.cuda.synchronize()
                launches = bridge.launch_count() - before
                xd = x.cpu().double()
                rm = xd.mean(-1, keepdim=True)
                rr = torch_mod.rsqrt(((xd - rm) ** 2).mean(-1, keepdim=True) + 1e-5)
                ry = (xd - rm) * rr
                max_err = max(
                    (y.cpu().double() - ry).abs().max().item(),
                    (m.cpu().double() - rm).abs().max().item(),
                    (r.cpu().double() - rr).abs().max().item(),
                )
                k = next(
                    v for v in tuning.CACHE.values() if v.semantic.get("schema") == 3
                )
                resolved = {}
                if k.last is not None and hasattr(k.last.kernel, "_resolved"):
                    resolved = {
                        str(kk): vv[0] for kk, vv in k.last.kernel._resolved.items()
                    }
                welf_transitions.append(
                    {
                        "shape": [rows, cols],
                        "bridge_launches": launches,
                        "max_err": max_err,
                        "plan": k.last.plan.to_dict() if k.last else None,
                        "resolved_cache": resolved,
                        "kernel_count": len(tuning.CACHE),
                    }
                )

            # Part F (Milestone 2B): symbolic-stride Welford AutotunedKernel transitioning
            # contiguous -> noncontiguous (native fallback) -> extent-1 -> contiguous.
            sym_welf = {
                "schema": 3,
                "numel": s0,
                "index_dtype": "int64",
                "outer": s0,
                "reduction_extent": s1,
                "scalars": sym_desc["scalars"],
                "buffers": [
                    sym_desc["buffers"][0],
                    {
                        "access": "write",
                        "dtype": "float32",
                        "size": [s0],
                        "stride": [{"op": "constant", "value": 1}],
                        "offset": c0,
                    },
                    {
                        "access": "write",
                        "dtype": "float32",
                        "size": [s0],
                        "stride": [{"op": "constant", "value": 1}],
                        "offset": c0,
                    },
                ],
                "ops": [
                    sym_desc["ops"][0],
                    {
                        "id": "w",
                        "op": "reduction",
                        "reduction_type": "welford_reduce",
                        "args": ["x"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                        "source_dtype": "float32",
                        "accumulator_dtype": "float32",
                    },
                    {
                        "id": "m",
                        "op": "reduction_component",
                        "args": ["w"],
                        "index": 0,
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                    },
                    {
                        "id": "q",
                        "op": "reduction_component",
                        "args": ["w"],
                        "index": 1,
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                    },
                    {
                        "op": "store",
                        "buffer": 1,
                        "args": ["m"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                        "index": {"op": "linear"},
                        "iteration_scope": "outer",
                    },
                    {
                        "op": "store",
                        "buffer": 2,
                        "args": ["q"],
                        "dtype": "float32",
                        "semantic_dtype": "float32",
                        "index": {"op": "linear"},
                        "iteration_scope": "outer",
                    },
                ],
            }
            ak_w = tuning.AutotunedKernel(
                sym_welf,
                torch_mod.device(f"cuda:{torch_mod.cuda.current_device()}"),
                "first_use",
                layouts={"x": sym_layout},
            )
            for label, (m, n, os_, rs_) in [
                ("supported_contig_1", (16, 64, 64, 1)),
                ("unsupported_noncontig", (16, 64, 1, 16)),
                ("supported_extent1", (16, 1, 1, 1)),
                ("supported_contig_2", (16, 64, 64, 1)),
            ]:
                x_flat = torch_mod.randn(
                    (m * n,), device="cuda", dtype=torch_mod.float32
                )
                x_view = x_flat.as_strided((m, n), (os_, rs_))
                m_out = torch_mod.empty((m,), device="cuda", dtype=torch_mod.float32)
                q_out = torch_mod.empty((m,), device="cuda", dtype=torch_mod.float32)
                before = bridge.launch_count()
                ak_w((m, n, os_, rs_), x_view, m_out, q_out)
                torch_mod.cuda.synchronize()
                launches = bridge.launch_count() - before
                xd = x_view.double()
                rm = xd.mean(-1)
                rq = ((xd - rm.unsqueeze(-1)) ** 2).sum(-1)
                max_err = max(
                    (m_out.double() - rm).abs().max().item(),
                    (q_out.double() - rq).abs().max().item(),
                )
                welf_seq.append(
                    {
                        "step": label,
                        "scalars": [m, n, os_, rs_],
                        "bridge_launches": launches,
                        "selected_strategy": ak_w.last.plan.strategy,
                        "selected_candidate": ak_w.last.plan.candidate,
                        "max_err": max_err,
                    }
                )
        finally:
            restore_m2b()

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
        sm_resolved = set(sm_transitions[-1]["resolved_cache"].values())
        ok_c = (
            all(
                t["bridge_launches"] == 1
                and t["max_err"] < 1e-4
                and t["kernel_count"] == 1
                for t in sm_transitions
            )
            and all(
                t["plan"]["strategy"] == COMPOSED_REDUCE
                and t["plan"]["candidate"] == CUBEK_RULE
                for t in sm_transitions
            )
            and any("-held" in c for c in sm_resolved)
            and any("-streaming" in c for c in sm_resolved)
            and len(sm_transitions[-1]["resolved_cache"]) >= 3
        )
        ok_d = (
            lse_seq[0]["selected_strategy"] == COMPOSED_REDUCE
            and lse_seq[0]["bridge_launches"] == 1
            and lse_seq[1]["selected_strategy"] != COMPOSED_REDUCE
            and lse_seq[1]["bridge_launches"] == 0
            and lse_seq[2]["selected_strategy"] == COMPOSED_REDUCE
            and lse_seq[2]["bridge_launches"] == 1
            and lse_seq[3]["selected_strategy"] == COMPOSED_REDUCE
            and lse_seq[3]["bridge_launches"] == 1
            and all(s["max_err"] < 1e-4 for s in lse_seq)
        )
        welf_resolved = set(welf_transitions[-1]["resolved_cache"].values())
        ok_e = (
            all(
                t["bridge_launches"] == 1
                and t["max_err"] < 1e-3
                and t["kernel_count"] == 1
                for t in welf_transitions
            )
            and all(
                t["plan"]["strategy"] == COMPOSED_REDUCE
                and t["plan"]["candidate"] == CUBEK_RULE
                for t in welf_transitions
            )
            and any("-held" in c for c in welf_resolved)
            and any("-streaming" in c for c in welf_resolved)
            and len(welf_transitions[-1]["resolved_cache"]) >= 3
        )
        ok_f = (
            welf_seq[0]["selected_strategy"] == COMPOSED_REDUCE
            and welf_seq[0]["bridge_launches"] == 1
            and welf_seq[1]["selected_strategy"] != COMPOSED_REDUCE
            and welf_seq[1]["bridge_launches"] == 0
            and welf_seq[2]["selected_strategy"] == COMPOSED_REDUCE
            and welf_seq[2]["bridge_launches"] == 1
            and welf_seq[3]["selected_strategy"] == COMPOSED_REDUCE
            and welf_seq[3]["bridge_launches"] == 1
            and all(s["max_err"] < 1e-2 for s in welf_seq)
        )
        return {
            "status": "pass"
            if (ok_a and ok_b and ok_c and ok_d and ok_e and ok_f)
            else "failed",
            "realization_transitions": transitions,
            "layout_fallback_sequence": layout_seq,
            "m2a_softmax_transitions": sm_transitions,
            "m2a_logsumexp_layout_fallback": lse_seq,
            "m2b_welford_transitions": welf_transitions,
            "m2b_welford_layout_fallback": welf_seq,
        }


def _run_m2b_standalone_stage1_checks(torch_mod, dev):
    """Independently qualifies real Inductor Stage-1 ``welford_combine`` kernels
    (from GroupNorm 1x320x64x64, GroupNorm 1x640x32x32, var_mean 8x300000, and
    var_mean 2x1048579) across every distinct ``prepared_group`` candidate and
    ``CUBEK_RULE``, including dirty zero-weight partials in both operand
    positions, singleton nonempty NaN propagation into both mean and m2/var,
    singleton ±inf preservation, constant rows, and D=1 singleton NaN."""
    from cubecl_torch.compiler.plan import CUBEK_RULE
    from cubecl_torch.runtime import bridge

    specs = [
        ("group_norm_1x320x64x64_stage1", "group_norm_e2e", "float32", [320, 4096]),
        ("group_norm_1x640x32x32_stage1", "group_norm_e2e", "float32", [640, 1024]),
        ("var_mean_8x300000_stage1", "var_mean", "float32", [8, 300000]),
        ("var_mean_2x1048579_stage1", "var_mean", "float32", [2, 1048579]),
    ]
    results = {}
    for label, kind, dtype, shape in specs:
        case = {
            "name": label,
            "kind": kind,
            "dtype": dtype,
            "shape": shape,
            "dist": "normal",
            "sweep": False,
            "timing": False,
            "dynamic": False,
            "multi_stage": True,
        }
        captured = _capture_composed_info(torch_mod, dev, case)
        stage1 = next(
            (
                s
                for s in captured
                if s["info"] is not None
                and s["semantic"] is not None
                and any(
                    op.get("op") == "reduction"
                    and op.get("reduction_type") == "welford_combine"
                    for op in s["semantic"]["ops"]
                )
            ),
            None,
        )
        if stage1 is None:
            # On SM100+/Blackwell (`major >= 10`), Inductor raises its inner
            # no-split threshold from 8192 to 32768 (for xnumel < num_sm), so
            # GroupNorm 1x640x32x32 (reduction_numel=20480) intentionally lowers
            # as a single-stage kernel without a `welford_combine` split stage.
            from torch._inductor.choices import InductorChoices
            from torch._inductor.runtime.hints import DeviceProperties

            props = DeviceProperties.create(torch_mod.device("cuda", dev))
            if kind == "group_norm_e2e":
                x_numel = 32
                r_numel = (shape[0] // 32) * shape[1]
            else:
                x_numel = shape[0]
                r_numel = shape[1]
            expected_splits = InductorChoices().reduction_split_factor(
                torch_mod.device("cuda", dev), r_numel, x_numel, inner_reduction=True
            )
            if expected_splits <= 1:
                results[label] = {
                    "status": "not_applicable_single_stage",
                    "reason": (
                        f"Inductor reduction_split_factor={expected_splits} "
                        f"(xnumel={x_numel}, rnumel={r_numel}, cc={props.cc})"
                    ),
                }
            else:
                results[label] = {
                    "status": "missing_measurement",
                    "error": f"no welford_combine stage captured (expected_splits={expected_splits})",
                }
            continue
        sem = stage1["semantic"]
        agreed = stage1["agreed"]
        info = stage1["info"]
        distinct, declined, _ = distinct_prepared(info)
        rows = int(agreed["outer"]["dims"][0])
        splits = int(agreed["reduction"]["dims"][0])

        def _make_buf(decl):
            sz = tuple(int(v["value"]) for v in decl["size"])
            st = tuple(int(v["value"]) for v in decl["stride"])
            n = 1
            for d in sz:
                n *= d
            raw = torch_mod.zeros((n,), device="cuda", dtype=torch_mod.float32)
            return raw, torch_mod.as_strided(raw, sz, st)

        # Build structured test partials over (rows, splits):
        # row 0: dirty zero-weight last split + valid prefix (tests RHS empty identity)
        # row 1: dirty zero-weight first split + singleton NaN partial (NaN, 0.0, 1.0)
        #        (tests LHS empty + singleton nonempty NaN -> BOTH mean & m2/var NaN)
        # row 2 (if rows > 2): singleton +inf + dirty zero-weight elsewhere -> +inf (NOT NaN!)
        # row 3 (if rows > 3): constant 1.25 + dirty empty -> exact (1.25, 0.0)
        # remaining rows: finite splits
        g = torch_mod.Generator(device="cpu").manual_seed(777 + rows + splits)
        pm_2d = (
            torch_mod.randn((rows, splits), generator=g, dtype=torch_mod.float32) * 2.0
            + 5.0
        )
        pq_2d = (
            torch_mod.rand((rows, splits), generator=g, dtype=torch_mod.float32) * 40.0
            + 1.0
        )
        pw_2d = torch_mod.full((rows, splits), 64.0, dtype=torch_mod.float32)

        # Row 0: dirty RHS empty at last split
        pm_2d[0, -1] = float("nan")
        pq_2d[0, -1] = float("inf")
        pw_2d[0, -1] = 0.0
        # Row 1: dirty LHS empty at split 0 + singleton NaN partial at split 1 + empty rest
        pm_2d[1, :] = float("inf")
        pq_2d[1, :] = 1e38
        pw_2d[1, :] = 0.0
        pm_2d[1, 1] = float("nan")
        pq_2d[1, 1] = 0.0
        pw_2d[1, 1] = 1.0
        if rows > 2:
            # Row 2: singleton +inf at split 0 + dirty zero-weight elsewhere
            pm_2d[2, :] = float("nan")
            pq_2d[2, :] = float("-inf")
            pw_2d[2, :] = 0.0
            pm_2d[2, 0] = float("inf")
            pq_2d[2, 0] = 0.0
            pw_2d[2, 0] = 1.0
        if rows > 3:
            # Row 3: dirty LHS empty + constant 1.25 RHS
            pm_2d[3, 0] = float("nan")
            pq_2d[3, 0] = 1e38
            pw_2d[3, 0] = 0.0
            pm_2d[3, 1:] = 1.25
            pq_2d[3, 1:] = 0.0
            pw_2d[3, 1:] = 32.0

        raw_pm, pm_t = _make_buf(sem["buffers"][0])
        raw_pq, pq_t = _make_buf(sem["buffers"][1])
        raw_pw, pw_t = _make_buf(sem["buffers"][2])
        raw_pm.copy_(pm_2d.reshape(-1).cuda())
        raw_pq.copy_(pq_2d.reshape(-1).cuda())
        raw_pw.copy_(pw_2d.reshape(-1).cuda())

        # fp64 reference for row 0 (ignoring zero-weight last split)
        pm0 = pm_2d[0, :-1].double()
        pq0 = pq_2d[0, :-1].double()
        pw0 = pw_2d[0, :-1].double()
        ref_m0 = (pm0 * pw0).sum() / pw0.sum()
        ref_q0 = pq0.sum() + (pw0 * (pm0 - ref_m0) ** 2).sum()

        cand_names = [e["name"] for e in distinct] + [CUBEK_RULE]
        cand_res = {}
        all_ok = True
        for cname in cand_names:
            raw_o0, o0_t = _make_buf(sem["buffers"][3])
            raw_o1, o1_t = _make_buf(sem["buffers"][4])
            bridge.composed_reduce_launch(
                sem,
                agreed,
                (pm_t, pq_t, pw_t, o0_t, o1_t),
                cname,
                static_sizes=True,
            )
            torch_mod.cuda.synchronize()
            m_got = raw_o0.cpu()
            q_got = raw_o1.cpu()
            # Note: var_mean_stage1 divides m2 by total extent; group_norm_stage1 outputs raw m2.
            denom = float(shape[1]) if kind == "var_mean" else 1.0
            r0_ok = (
                abs(m_got[0].item() - ref_m0.item()) < 1e-4
                and abs(q_got[0].item() - (ref_q0.item() / denom))
                / max(ref_q0.item() / denom, 1.0)
                < 1e-4
            )
            r1_nan_ok = bool(torch_mod.isnan(m_got[1]) and torch_mod.isnan(q_got[1]))
            r2_inf_ok = (
                True
                if rows <= 2
                else (m_got[2].item() == float("inf") and q_got[2].item() == 0.0)
            )
            r3_const_ok = (
                True
                if rows <= 3
                else (m_got[3].item() == 1.25 and q_got[3].item() == 0.0)
            )
            ok = r0_ok and r1_nan_ok and r2_inf_ok and r3_const_ok
            all_ok = all_ok and ok
            cand_res[cname] = {
                "status": "pass" if ok else "numerical_failed",
                "r0_finite_ok": r0_ok,
                "r1_singleton_nan_ok": r1_nan_ok,
                "r2_singleton_inf_ok": r2_inf_ok,
                "r3_const_zero_m2_ok": r3_const_ok,
            }
        results[label] = {
            "status": "pass" if all_ok else "numerical_failed",
            "shape": [rows, splits],
            "cubek_selected": info.get("cubek_selected"),
            "distinct_count": len(distinct),
            "declined_count": len(declined),
            "masked_producer_refusals": [
                s["why"] for s in captured if s["why"] is not None
            ],
            "candidates": cand_res,
        }
    return results


LARGE_SAMPLE_CASES = [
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
    {
        "name": "row_center-float32-2048x773-normal-large10",
        "kind": "row_center",
        "dtype": "float32",
        "shape": [2048, 773],
        "dist": "normal",
        "sweep": False,
        "timing": False,
        "dynamic": False,
        "seed": 200,
        "batch_count": 10,
    },
    {
        "name": "two_sum_stats-float32-2048x1024-normal-large10",
        "kind": "two_sum_stats",
        "dtype": "float32",
        "shape": [2048, 1024],
        "dist": "normal",
        "sweep": False,
        "timing": False,
        "dynamic": False,
        "seed": 200,
        "batch_count": 10,
    },
    {
        "name": "var_mean-float32-2048x1024-normal-large10",
        "kind": "var_mean",
        "dtype": "float32",
        "shape": [2048, 1024],
        "dist": "normal",
        "sweep": False,
        "timing": False,
        "dynamic": False,
        "seed": 200,
        "batch_count": 10,
    },
    {
        "name": "layernorm_dx-float32-2048x773-normal-large10",
        "kind": "layernorm_dx",
        "dtype": "float32",
        "shape": [2048, 773],
        "dist": "normal",
        "sweep": False,
        "timing": False,
        "dynamic": False,
        "seed": 200,
        "batch_count": 10,
    },
]

M2B_LARGE_SAMPLE_CASES = [
    {
        "name": "native_ln_welford-float32-512x1280-normal-large10",
        "kind": "native_ln_welford",
        "dtype": "float32",
        "shape": [512, 1280],
        "dist": "normal",
        "sweep": False,
        "timing": False,
        "dynamic": False,
        "seed": 200,
        "batch_count": 10,
    },
    {
        "name": "native_ln_welford-float32-2048x4096-offset-large10",
        "kind": "native_ln_welford",
        "dtype": "float32",
        "shape": [2048, 4096],
        "dist": "offset",
        "sweep": False,
        "timing": False,
        "dynamic": False,
        "seed": 200,
        "batch_count": 10,
    },
    {
        "name": "native_ln_welford-float16-256x16384-normal-large10",
        "kind": "native_ln_welford",
        "dtype": "float16",
        "shape": [256, 16384],
        "dist": "normal",
        "sweep": False,
        "timing": False,
        "dynamic": False,
        "seed": 200,
        "batch_count": 10,
    },
    {
        "name": "group_norm_e2e-float32-320x4096-normal-large10",
        "kind": "group_norm_e2e",
        "dtype": "float32",
        "shape": [320, 4096],
        "dist": "normal",
        "sweep": False,
        "timing": False,
        "dynamic": False,
        "seed": 200,
        "batch_count": 10,
        "multi_stage": True,
    },
]


def _run_large_sample_checks(torch, gpu, *, suite="all"):
    """Independent larger-sample (10-batch, seed=200) verification for cases
    that draw a 1-in-100 binomial coin-flip outlier on the 3-batch seed,
    separating finite-sample noise from systematic bias."""
    if suite == "m2b":
        lg_cases = list(M2B_LARGE_SAMPLE_CASES)
    elif suite == "all":
        lg_cases = list(LARGE_SAMPLE_CASES) + list(M2B_LARGE_SAMPLE_CASES)
    else:
        lg_cases = list(LARGE_SAMPLE_CASES)
    checks = {}
    with tempfile.TemporaryDirectory() as scratch_lg:
        lg_pt = Path(scratch_lg) / f"triton-large-{gpu}.pt"
        capture_triton_reference(gpu, lg_cases, lg_pt)
        lg_triton = torch.load(lg_pt, weights_only=False)["cases"]
        for lc in lg_cases:
            lr = _eval_band_one(torch, lc, lg_triton[lc["name"]], "__cubek_rule__")
            ln = _eval_band_one(torch, lc, lg_triton[lc["name"]], "__native_only__")
            checks[lc["name"]] = {
                "case": lc,
                "rows_evaluated": lc["shape"][0] * lc["batch_count"],
                "cubek_rule": lr,
                "native_only": ln,
            }
            print(
                f"[composed {gpu}] large-sample {lc['name']}: rule={lr['status']} native={ln['status']}",
                flush=True,
            )
    return checks


def cmd_band(
    gpu,
    case_names,
    out_path,
    *,
    suite="all",
    sweep_all=False,
    skip_special=False,
    large_sample_only=False,
):
    global torch
    from cubecl_torch.runtime import guard

    guard.install()
    import torch

    import cubecl_torch.inductor as ci

    ci.install()

    dev = _gpu_index(torch, gpu)
    torch.cuda.set_device(dev)

    all_cases = qualification_cases(suite=suite)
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

    if large_sample_only:
        report = (
            json.loads(out_path.read_text())
            if out_path and out_path.exists()
            else {
                "gpu": gpu,
                "device": torch.cuda.get_device_name(dev),
                "alpha": ALPHA,
                "cases": {},
                "large_sample_checks": {},
                "nonfinite": [],
                "dynamic_transitions": None,
            }
        )
        report["large_sample_checks"] = _run_large_sample_checks(
            torch, gpu, suite=suite
        )
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return report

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
        report["large_sample_checks"] = _run_large_sample_checks(
            torch, gpu, suite=suite
        )
        report["nonfinite"] = _run_nonfinite_checks(torch, gpu, suite=suite)
        nf_pass = sum(1 for r in report["nonfinite"] if r["status"] == "pass")
        print(
            f"[composed {gpu}] nonfinite classification (vs Inductor+Triton): {nf_pass}/{len(report['nonfinite'])} pass",
            flush=True,
        )
        if suite in ("m2b", "all"):
            report["welford_standalone_stage1"] = _run_m2b_standalone_stage1_checks(
                torch, dev
            )
            s1_pass = sum(
                1
                for r in report["welford_standalone_stage1"].values()
                if r["status"] == "pass"
            )
            print(
                f"[composed {gpu}] standalone Stage-1 welford_combine: "
                f"{s1_pass}/{len(report['welford_standalone_stage1'])} pass",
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
        chunk_size = 10 if backend == "cubecl" else 16
    if len(items) > chunk_size:
        merged = {}
        total_chunks = (len(items) + chunk_size - 1) // chunk_size
        for ci_idx, start in enumerate(range(0, len(items), chunk_size), 1):
            chunk = items[start : start + chunk_size]
            print(
                f"  [ncu {gpu} {backend}] chunk {ci_idx}/{total_chunks} ({chunk[0]['key']}..{chunk[-1]['key']})",
                flush=True,
            )
            merged.update(
                _measure_ncu_items(
                    gpu,
                    backend,
                    chunk,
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
            "cubecl_torch.testing.harnesses.composed_qualify",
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
                stdout, stderr = child.communicate(timeout=180)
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


def _measure_cupti_items(
    gpu, backend, items, repeats=40, *, cache_dir=None, chunk_size=None
):
    if chunk_size is None:
        chunk_size = 24 if backend == "cubecl" else 40
    if len(items) > chunk_size:
        merged = {}
        for start in range(0, len(items), chunk_size):
            merged.update(
                _measure_cupti_items(
                    gpu,
                    backend,
                    items[start : start + chunk_size],
                    repeats=repeats,
                    cache_dir=cache_dir,
                    chunk_size=chunk_size,
                )
            )
        return merged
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
                "cubecl_torch.testing.harnesses.composed_qualify",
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
            timeout=900,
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


def cmd_timing(
    gpu, case_names, out_path, *, suite="all", include_cold=False, skip_ncu=False
):
    all_cases = [c for c in qualification_cases(suite=suite) if c["timing"]]
    if case_names:
        all_cases = [c for c in qualification_cases("all") if c["name"] in case_names]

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
        if skip_ncu:
            ncu_triton = {}
            ncu_cubecl = {}
        else:
            print(
                f"[timing {gpu}] ncu Triton ({len(triton_items)} cases)...", flush=True
            )
            ncu_triton = _measure_ncu_items(gpu, "triton", triton_items)
            print(
                f"[timing {gpu}] ncu CubeCL ({len(cubecl_items)} items)...", flush=True
            )
            ncu_cubecl = _measure_ncu_items(
                gpu, "cubecl", cubecl_items, cache_dir=shared_cubecl_cache
            )

    cold_cases = [
        "rmsnorm_fwd-float32-2048x4096-normal",
        "rmsnorm_fwd-bfloat16-2048x4096-normal",
        "rmsnorm_dx-bfloat16-2048x4096-normal",
        "row_center-float32-2048x4096-offset",
        "softmax_fwd-float32-2048x4096-normal",
        "softmax_fwd-bfloat16-2048x4096-normal",
        "layernorm_fwd-float32-2048x1024-normal",
        "layernorm_dx-bfloat16-2048x4096-normal",
        "cosine_sim-float32-2048x4096-normal",
        "native_ln_welford-float32-2048x4096-normal",
        "native_ln_welford-bfloat16-2048x4096-normal",
        "var_mean-float32-2048x8192-normal",
        "welford_plus_sum-float32-300x4096-normal",
        "group_norm_e2e-float32-320x4096-normal",
        "group_norm_e2e-float32-640x1024-normal",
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

    report = {
        "gpu": gpu,
        "device": resolve_device_name(gpu),
        "cases": {},
        "cold_first_call": cold,
    }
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
        sel = (nc.get("chosen") or cc.get("chosen") or [{}])[0].get("resolved")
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
    p_band.add_argument("--gpu", default="3080")
    p_band.add_argument("--suite", choices=("all", "m1", "m2a", "m2b"), default="all")
    p_band.add_argument("--out", type=Path)
    p_band.add_argument("--sweep-all", action="store_true")
    p_band.add_argument("--skip-special", action="store_true")
    p_band.add_argument("--large-sample-only", action="store_true")
    p_band.add_argument("cases", nargs="*")

    p_time = sub.add_parser("timing")
    p_time.add_argument("--gpu", default="3080")
    p_time.add_argument("--suite", choices=("all", "m1", "m2a", "m2b"), default="m2a")
    p_time.add_argument("--out", type=Path)
    p_time.add_argument("--cold", action="store_true")
    p_time.add_argument("--skip-ncu", action="store_true")
    p_time.add_argument("cases", nargs="*")

    p_tref = sub.add_parser("_triton_ref_worker")
    p_tref.add_argument("gpu")
    p_tref.add_argument("cases_json")
    p_tref.add_argument("out_pt")

    p_tnf = sub.add_parser("_triton_nonfinite_worker")
    p_tnf.add_argument("gpu")
    p_tnf.add_argument("out_pt")
    p_tnf.add_argument("suite", nargs="?", default="all")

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
            suite=args.suite,
            sweep_all=args.sweep_all,
            skip_special=args.skip_special,
            large_sample_only=args.large_sample_only,
        )
    elif args.cmd == "timing":
        cmd_timing(
            args.gpu,
            args.cases,
            args.out,
            suite=args.suite,
            include_cold=args.cold,
            skip_ncu=args.skip_ncu,
        )
    elif args.cmd == "_triton_ref_worker":
        _triton_ref_worker(args.gpu, args.cases_json, args.out_pt)
    elif args.cmd == "_triton_nonfinite_worker":
        _triton_nonfinite_worker(args.gpu, args.out_pt, args.suite)
    elif args.cmd == "_ncu_worker":
        _ncu_worker(args.gpu, args.backend, args.payload_json)
    elif args.cmd == "_cupti_worker":
        _cupti_worker(args.gpu, args.backend, args.payload_json, args.repeats)


if __name__ == "__main__":
    main()
