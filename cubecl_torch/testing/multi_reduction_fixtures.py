"""Capture and load reproducible schema-3 Inductor descriptor fixtures for
Milestone 2A/2B (`multi-reduction-compose` and `welford-compose-carrier`).

Run with the isolated CubeCL venv on a CUDA GPU to regenerate::

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
        stage0/.venv/bin/python -m cubecl_torch.testing.multi_reduction_fixtures

Each fixture records the exact schema-3 semantic descriptor, resolved load/store
layouts, runtime scalar values, and expected structural properties emitted by
Inductor for real multi-reduction workloads and negative layout/coupled cases.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

DATA = Path(__file__).resolve().parent / "data" / "multi_reduction_fixtures.json"


def load(path: Path = DATA) -> dict:
    """Return the parsed fixture bundle from ``path``."""
    return json.loads(path.read_text())


def barrier_structure(descriptor: dict) -> list[list[str]]:
    """Compute barrier layers ``[[reduction_type, ...], ...]`` from SSA dataflow."""
    depth: dict[str, int] = {}
    layers: dict[int, list[str]] = {}
    for op in descriptor["ops"]:
        kind = op["op"]
        if kind == "store":
            continue
        arg_depth = max((depth.get(a, 0) for a in op.get("args", ())), default=0)
        if kind == "reduction":
            layers.setdefault(arg_depth, []).append(op["reduction_type"])
            depth[op["id"]] = arg_depth + 1
        elif "id" in op:
            depth[op["id"]] = arg_depth
    return [layers[k] for k in sorted(layers)]


def store_scopes(descriptor: dict) -> list[str]:
    """Return the ``iteration_scope`` of every store op in program order."""
    return [
        op.get("iteration_scope", "outer")
        for op in descriptor["ops"]
        if op["op"] == "store"
    ]


class _ScalarRecordingKernel:
    """Callable proxy around a compiled kernel that captures its first runtime scalars."""

    def __init__(self, inner, entry: dict):
        self._inner = inner
        self._entry = entry

    def __call__(self, *call_args, **call_kwargs):
        if not self._entry["scalars"] and call_args:
            first = call_args[0]
            if isinstance(first, (tuple, list)):
                self._entry["scalars"] = [
                    int(v) if isinstance(v, int) else float(v) for v in first
                ]
        return self._inner(*call_args, **call_kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def _capture_kernels(fn, args_fn, *, backward: bool = False) -> list[dict]:
    import cubecl_torch.inductor as ci

    ci.install()
    from cubecl_torch.inductor import tuning

    torch._dynamo.reset()
    tuning.CACHE.clear()
    captured: list[dict] = []
    orig_compile = tuning.compile_kernel

    def spy(
        semantic,
        device,
        policy="first_use",
        reduction_context=None,
        numerics=tuning.DEFAULT,
        layouts=None,
    ):
        kernel = orig_compile(
            semantic,
            device,
            policy=policy,
            reduction_context=reduction_context,
            numerics=numerics,
            layouts=layouts,
        )
        if semantic.get("schema") == 3:
            entry = {
                "descriptor": json.loads(json.dumps(semantic, sort_keys=True)),
                "layouts": json.loads(json.dumps(layouts, sort_keys=True))
                if layouts is not None
                else None,
                "scalars": [],
            }
            captured.append(entry)
            return _ScalarRecordingKernel(kernel, entry)
        return kernel

    tuning.compile_kernel = spy
    try:
        args = args_fn()
        compiled = torch.compile(fn, backend=ci.compile_backend, dynamic=False)
        out = compiled(*args)
        if backward:
            (out if isinstance(out, torch.Tensor) else out[0]).sum().backward()
    finally:
        tuning.compile_kernel = orig_compile
    return captured


def _record(
    entry: dict,
    *,
    category: str,
    expected_admitted_m2a: bool,
    expected_admitted_m2b: bool | None = None,
    expected_barriers: list[list[str]],
    expected_store_scopes: list[str],
    expected_layout: str,
    description: str,
) -> dict:
    desc = entry["descriptor"]
    actual_barriers = barrier_structure(desc)
    actual_scopes = store_scopes(desc)
    if actual_barriers != expected_barriers:
        raise AssertionError(
            f"{description}: expected barriers {expected_barriers}, got {actual_barriers}"
        )
    if actual_scopes != expected_store_scopes:
        raise AssertionError(
            f"{description}: expected store scopes {expected_store_scopes}, got {actual_scopes}"
        )
    if expected_admitted_m2b is None:
        expected_admitted_m2b = expected_admitted_m2a
    return {
        "category": category,
        "description": description,
        "expected_admitted_m2a": expected_admitted_m2a,
        "expected_admitted_m2b": expected_admitted_m2b,
        "expected_barriers": actual_barriers,
        "expected_store_scopes": actual_scopes,
        "expected_layout": expected_layout,
        "scalars": entry["scalars"],
        "layouts": entry["layouts"],
        "descriptor": desc,
    }


def capture_all() -> dict:
    """Compile every Milestone 2A/2B fixture workload and return the JSON payload."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to capture Inductor descriptors")

    from cubecl_torch.runtime import cache

    with tempfile.TemporaryDirectory(prefix="m2a-fixtures-") as td:
        old_configured = cache._configured
        cache.configure(td)
        try:
            fixtures: dict[str, dict] = {}
            g = torch.Generator(device="cuda").manual_seed(0)
            x512 = torch.randn(64, 512, device="cuda", generator=g)
            x512_bf16 = x512.to(torch.bfloat16)
            y512 = torch.randn(64, 512, device="cuda", generator=g)
            x1280 = torch.randn(64, 1280, device="cuda", generator=g)
            w1280 = torch.randn(1280, device="cuda", generator=g)
            b1280 = torch.randn(1280, device="cuda", generator=g)

            fixtures["softmax_fwd"] = _record(
                _capture_kernels(lambda x: F.softmax(x, dim=-1), lambda: (x512,))[0],
                category="dependent",
                expected_admitted_m2a=True,
                expected_barriers=[["max"], ["sum"]],
                expected_store_scopes=["reduction"],
                expected_layout="contiguous_row",
                description="F.softmax(float32[64, 512], dim=-1)",
            )
            fixtures["softmax_fwd_bf16"] = _record(
                _capture_kernels(lambda x: F.softmax(x, dim=-1), lambda: (x512_bf16,))[
                    0
                ],
                category="dependent",
                expected_admitted_m2a=True,
                expected_barriers=[["max"], ["sum"]],
                expected_store_scopes=["reduction"],
                expected_layout="contiguous_row",
                description="F.softmax(bfloat16[64, 512], dim=-1) with mixed-precision casts",
            )
            fixtures["log_softmax_fwd"] = _record(
                _capture_kernels(lambda x: F.log_softmax(x, dim=-1), lambda: (x512,))[
                    0
                ],
                category="dependent",
                expected_admitted_m2a=True,
                expected_barriers=[["max"], ["sum"]],
                expected_store_scopes=["reduction"],
                expected_layout="contiguous_row",
                description="F.log_softmax(float32[64, 512], dim=-1) using generic log",
            )
            fixtures["logsumexp"] = _record(
                _capture_kernels(lambda x: torch.logsumexp(x, dim=-1), lambda: (x512,))[
                    0
                ],
                category="dependent_outer_only",
                expected_admitted_m2a=True,
                expected_barriers=[["max"], ["sum"]],
                expected_store_scopes=["outer"],
                expected_layout="contiguous_row",
                description="torch.logsumexp(float32[64, 512], dim=-1) outer-only using log",
            )

            # LayerNorm forward (D=1024, training saving mean/rstd/y) + backward K1 (dw+db) & K3 (dx).
            def _ln_args():
                gl = torch.Generator(device="cuda").manual_seed(1)
                return (
                    torch.randn(2048, 1024, device="cuda", generator=gl).requires_grad_(
                        True
                    ),
                    torch.randn(1024, device="cuda", generator=gl).requires_grad_(True),
                    torch.randn(1024, device="cuda", generator=gl).requires_grad_(True),
                )

            ln_kernels = _capture_kernels(
                lambda x, w, b: F.layer_norm(x, (1024,), w, b, 1e-5),
                _ln_args,
                backward=True,
            )
            ln_fwd_k = next(
                k
                for k in ln_kernels
                if barrier_structure(k["descriptor"]) == [["sum"], ["sum"]]
                and store_scopes(k["descriptor"]) == ["outer", "outer", "reduction"]
            )
            ln_bwd_k1 = next(
                k
                for k in ln_kernels
                if barrier_structure(k["descriptor"]) == [["sum", "sum"]]
                and store_scopes(k["descriptor"]) == ["outer", "outer"]
            )
            ln_bwd_k3 = next(
                k
                for k in ln_kernels
                if barrier_structure(k["descriptor"]) == [["sum", "sum"]]
                and store_scopes(k["descriptor"]) == ["reduction"]
            )
            fixtures["layernorm_fwd"] = _record(
                ln_fwd_k,
                category="dependent",
                expected_admitted_m2a=True,
                expected_barriers=[["sum"], ["sum"]],
                expected_store_scopes=["outer", "outer", "reduction"],
                expected_layout="contiguous_row",
                description="F.layer_norm training forward (float32[2048, 1024], D<=1024, div_rn + dual-scope stores)",
            )
            fixtures["layernorm_bwd_dx"] = _record(
                ln_bwd_k3,
                category="independent",
                expected_admitted_m2a=True,
                expected_barriers=[["sum", "sum"]],
                expected_store_scopes=["reduction"],
                expected_layout="contiguous_row",
                description="F.layer_norm backward K3 dx (float32[2048, 1024], 2 parallel sums)",
            )
            fixtures["minmax_norm"] = _record(
                _capture_kernels(
                    lambda x: (
                        (x - x.amin(-1, keepdim=True))
                        / (x.amax(-1, keepdim=True) - x.amin(-1, keepdim=True) + 1e-5)
                    ),
                    lambda: (x512,),
                )[0],
                category="independent",
                expected_admitted_m2a=True,
                expected_barriers=[["min", "max"]],
                expected_store_scopes=["reduction"],
                expected_layout="contiguous_row",
                description="Min/max row normalization (float32[64, 512], parallel min + max)",
            )
            fixtures["two_sum_stats"] = _record(
                _capture_kernels(
                    lambda x: (x.sum(-1), (x * x).sum(-1)),
                    lambda: (x512,),
                )[0],
                category="independent_outer_only",
                expected_admitted_m2a=True,
                expected_barriers=[["sum", "sum"]],
                expected_store_scopes=["outer", "outer"],
                expected_layout="contiguous_row",
                description="Parallel two-sum outer statistics (sum(x), sum(x*x)) on float32[64, 512]",
            )
            fixtures["dual_norm"] = _record(
                _capture_kernels(
                    lambda a, b: (
                        a * torch.rsqrt((a * a).sum(-1, keepdim=True) + 1e-5)
                        + b * torch.rsqrt((b * b).sum(-1, keepdim=True) + 1e-5)
                    ),
                    lambda: (x512, y512),
                )[0],
                category="independent",
                expected_admitted_m2a=True,
                expected_barriers=[["sum", "sum"]],
                expected_store_scopes=["reduction"],
                expected_layout="contiguous_row",
                description="Dual-input parallel L2 normalization on float32[64, 512]",
            )
            fixtures["two_pass_zscore"] = _record(
                _capture_kernels(
                    lambda x: (
                        (x - x.mean(-1, keepdim=True))
                        * torch.rsqrt(
                            ((x - x.mean(-1, keepdim=True)) ** 2).mean(-1, keepdim=True)
                            + 1e-5
                        )
                    ),
                    lambda: (x512,),
                )[0],
                category="dependent",
                expected_admitted_m2a=True,
                expected_barriers=[["sum"], ["sum"]],
                expected_store_scopes=["reduction"],
                expected_layout="contiguous_row",
                description="Two-pass z-score normalization (sum -> sum) on float32[64, 512]",
            )
            fixtures["cosine_sim"] = _record(
                _capture_kernels(
                    lambda a, b: F.cosine_similarity(a, b, dim=-1),
                    lambda: (x512, y512),
                )[0],
                category="mixed_outer_only",
                expected_admitted_m2a=True,
                expected_barriers=[["sum", "sum"], ["sum"]],
                expected_store_scopes=["outer"],
                expected_layout="contiguous_row",
                description="F.cosine_similarity(float32[64, 512], dim=-1): 2 parallel sums -> 1 dependent sum, outer-only",
            )
            fixtures["var_mean"] = _record(
                _capture_kernels(
                    lambda x: torch.var_mean(x, dim=-1, correction=0),
                    lambda: (x512,),
                )[0],
                category="dependent_outer_only",
                expected_admitted_m2a=True,
                expected_barriers=[["sum"], ["sum"]],
                expected_store_scopes=["outer", "outer"],
                expected_layout="contiguous_row",
                description="torch.var_mean(float32[64, 512], dim=-1, correction=0): div_rn + outer-only",
            )
            # Negative Milestone 2A fixtures: strided-column multi-reduction (still refused in 2B)
            # and coupled Welford (admitted in Milestone 2B unless masked).
            fixtures["layernorm_bwd_k1_strided"] = _record(
                ln_bwd_k1,
                category="negative_layout",
                expected_admitted_m2a=False,
                expected_admitted_m2b=False,
                expected_barriers=[["sum", "sum"]],
                expected_store_scopes=["outer", "outer"],
                expected_layout="strided_column",
                description="F.layer_norm backward K1 dw+db split stage 1 (strided column stride=1024, refused in 2A/2B)",
            )
            fixtures["layernorm_fwd_welford"] = _record(
                _capture_kernels(
                    lambda x, w, b: F.layer_norm(x, (1280,), w, b, 1e-5),
                    lambda: (x1280, w1280, b1280),
                )[0],
                category="welford",
                expected_admitted_m2a=False,
                expected_admitted_m2b=True,
                expected_barriers=[["welford_reduce"]],
                expected_store_scopes=["reduction"],
                expected_layout="contiguous_row",
                description="F.layer_norm inference forward (float32[64, 1280], D>=1280): coupled welford_reduce",
            )

            # Milestone 2B coupled Welford fixtures: training LayerNorm (f32/bf16, dual-scope),
            # unsplit var_mean, mixed welford_reduce + sum, unmasked split GroupNorm stage 0 & 1,
            # unmasked split var_mean stage 1, and negative masked split GroupNorm stage 0.
            def _ln1280_train_args(dtype):
                gl = torch.Generator(device="cuda").manual_seed(2)
                return (
                    torch.randn(
                        64, 1280, device="cuda", dtype=dtype, generator=gl
                    ).requires_grad_(True),
                    torch.randn(
                        1280, device="cuda", dtype=dtype, generator=gl
                    ).requires_grad_(True),
                    torch.randn(
                        1280, device="cuda", dtype=dtype, generator=gl
                    ).requires_grad_(True),
                )

            ln1280_f32_ks = _capture_kernels(
                lambda x, w, b: F.layer_norm(x, (1280,), w, b, 1e-5),
                lambda: _ln1280_train_args(torch.float32),
                backward=True,
            )
            fixtures["layernorm_fwd_welford_train_f32"] = _record(
                next(
                    k
                    for k in ln1280_f32_ks
                    if barrier_structure(k["descriptor"]) == [["welford_reduce"]]
                    and store_scopes(k["descriptor"]) == ["outer", "outer", "reduction"]
                ),
                category="welford",
                expected_admitted_m2a=False,
                expected_admitted_m2b=True,
                expected_barriers=[["welford_reduce"]],
                expected_store_scopes=["outer", "outer", "reduction"],
                expected_layout="contiguous_row",
                description="F.layer_norm training forward (float32[64, 1280], welford_reduce + dual-scope stores)",
            )
            ln1280_bf16_ks = _capture_kernels(
                lambda x, w, b: F.layer_norm(x, (1280,), w, b, 1e-5),
                lambda: _ln1280_train_args(torch.bfloat16),
                backward=True,
            )
            fixtures["layernorm_fwd_welford_train_bf16"] = _record(
                next(
                    k
                    for k in ln1280_bf16_ks
                    if barrier_structure(k["descriptor"]) == [["welford_reduce"]]
                    and store_scopes(k["descriptor"]) == ["outer", "outer", "reduction"]
                ),
                category="welford",
                expected_admitted_m2a=False,
                expected_admitted_m2b=True,
                expected_barriers=[["welford_reduce"]],
                expected_store_scopes=["outer", "outer", "reduction"],
                expected_layout="contiguous_row",
                description="F.layer_norm training forward (bfloat16[64, 1280], welford_reduce + mixed-precision casts + dual-scope stores)",
            )

            x4096 = torch.randn(300, 4096, device="cuda", generator=g)
            fixtures["var_mean_welford"] = _record(
                _capture_kernels(
                    lambda x: torch.var_mean(x, dim=-1, correction=0),
                    lambda: (x4096,),
                )[0],
                category="welford_outer_only",
                expected_admitted_m2a=False,
                expected_admitted_m2b=True,
                expected_barriers=[["welford_reduce"]],
                expected_store_scopes=["outer", "outer"],
                expected_layout="contiguous_row",
                description="torch.var_mean(float32[300, 4096], dim=-1, correction=0): unsplit welford_reduce outer-only",
            )
            fixtures["welford_plus_sum"] = _record(
                _capture_kernels(
                    lambda x: (
                        (x - x.mean(-1, keepdim=True))
                        / (x.std(-1, correction=0, keepdim=True) + 1e-5),
                        x.sum(-1),
                    ),
                    lambda: (x4096,),
                )[0],
                category="welford_mixed",
                expected_admitted_m2a=False,
                expected_admitted_m2b=True,
                expected_barriers=[["sum", "welford_reduce"]],
                expected_store_scopes=["outer", "reduction"],
                expected_layout="contiguous_row",
                description="Mixed sum + welford_reduce barrier on float32[300, 4096] with dual-scope stores",
            )

            gn320_x = torch.randn(1, 320, 64, 64, device="cuda", generator=g)
            gn320_w = torch.randn(320, device="cuda", generator=g)
            gn320_b = torch.randn(320, device="cuda", generator=g)
            gn320_ks = _capture_kernels(
                lambda x, w, b: F.group_norm(x, 32, w, b, 1e-5),
                lambda: (gn320_x, gn320_w, gn320_b),
            )
            fixtures["group_norm_stage0"] = _record(
                next(
                    k
                    for k in gn320_ks
                    if barrier_structure(k["descriptor"]) == [["welford_reduce"]]
                ),
                category="welford_split_stage0",
                expected_admitted_m2a=False,
                expected_admitted_m2b=True,
                expected_barriers=[["welford_reduce"]],
                expected_store_scopes=["outer", "outer", "outer"],
                expected_layout="contiguous_row",
                description="F.group_norm(float32[1, 320, 64, 64], 32) unmasked split stage 0 (welford_reduce 160x8192)",
            )
            fixtures["group_norm_stage1"] = _record(
                next(
                    k
                    for k in gn320_ks
                    if barrier_structure(k["descriptor"]) == [["welford_combine"]]
                ),
                category="welford_split_stage1",
                expected_admitted_m2a=False,
                expected_admitted_m2b=True,
                expected_barriers=[["welford_combine"]],
                expected_store_scopes=["outer", "outer"],
                expected_layout="contiguous_row",
                description="F.group_norm(float32[1, 320, 64, 64], 32) unmasked split stage 1 (welford_combine 32x5)",
            )

            x300k = torch.randn(8, 300000, device="cuda", generator=g)
            vm300k_ks = _capture_kernels(
                lambda x: torch.var_mean(x, dim=-1, correction=0),
                lambda: (x300k,),
            )
            fixtures["var_mean_stage1"] = _record(
                next(
                    k
                    for k in vm300k_ks
                    if barrier_structure(k["descriptor"]) == [["welford_combine"]]
                    and not any(op["op"] == "masked" for op in k["descriptor"]["ops"])
                ),
                category="welford_split_stage1",
                expected_admitted_m2a=False,
                expected_admitted_m2b=True,
                expected_barriers=[["welford_combine"]],
                expected_store_scopes=["outer", "outer"],
                expected_layout="contiguous_row",
                description="torch.var_mean(float32[8, 300000], dim=-1, correction=0) unmasked split stage 1 (welford_combine 8x37)",
            )

            gn640_x = torch.randn(1, 640, 32, 32, device="cuda", generator=g)
            gn640_w = torch.randn(640, device="cuda", generator=g)
            gn640_b = torch.randn(640, device="cuda", generator=g)
            gn640_ks = _capture_kernels(
                lambda x, w, b: F.group_norm(x, 32, w, b, 1e-5),
                lambda: (gn640_x, gn640_w, gn640_b),
            )
            fixtures["group_norm_masked_stage0"] = _record(
                next(
                    k
                    for k in gn640_ks
                    if barrier_structure(k["descriptor"]) == [["welford_combine"]]
                    and any(op["op"] == "masked" for op in k["descriptor"]["ops"])
                ),
                category="negative_masked",
                expected_admitted_m2a=False,
                expected_admitted_m2b=False,
                expected_barriers=[["welford_combine"]],
                expected_store_scopes=["outer", "outer", "outer"],
                expected_layout="masked",
                description="F.group_norm(float32[1, 640, 32, 32], 32) ragged masked split stage 0 (refused in 2B, tracked on 4z8.25)",
            )
            return {
                "schema_version": 1,
                "torch": str(torch.__version__),
                "fixtures": fixtures,
            }
        finally:
            cache.configure(old_configured)


def write(path: Path = DATA) -> Path:
    payload = capture_all()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    return path


if __name__ == "__main__":
    written = write()
    sys.stdout.write(f"wrote {written}\n")
