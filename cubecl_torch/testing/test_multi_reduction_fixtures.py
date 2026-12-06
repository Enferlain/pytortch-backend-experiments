"""Schema validity and round-trip replay tests for Milestone 2A multi-reduction
Inductor descriptor fixtures (cubecl_torch/testing/data/multi_reduction_fixtures.json).
"""

from __future__ import annotations

import json
import subprocess

import pytest
import torch
import torch.nn.functional as F

from cubecl_torch.compiler import descriptor
from cubecl_torch.compiler.build import compiler_path
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor.kernels import CompiledKernel
from cubecl_torch.runtime.cache import ArtifactCache
from cubecl_torch.testing import multi_reduction_fixtures as mf

REQUIRED_FIXTURES = {
    "softmax_fwd",
    "softmax_fwd_bf16",
    "log_softmax_fwd",
    "logsumexp",
    "layernorm_fwd",
    "layernorm_bwd_dx",
    "minmax_norm",
    "two_sum_stats",
    "dual_norm",
    "two_pass_zscore",
    "cosine_sim",
    "var_mean",
    "layernorm_bwd_k1_strided",
    "layernorm_fwd_welford",
}


def _native_plan_for(fixture: dict) -> PhysicalCandidate:
    """Choose a valid native schema-5 reduction plan for validating/replaying a fixture."""
    return PhysicalCandidate(
        "plane_shared",
        (256, 1, 1),
        plane_width=32,
    )


def _has_index_op(node, op_name: str) -> bool:
    if isinstance(node, dict):
        if node.get("op") == op_name:
            return True
        return any(_has_index_op(v, op_name) for v in node.values())
    if isinstance(node, list):
        return any(_has_index_op(v, op_name) for v in node)
    return False


def test_fixture_bundle_completeness_and_schema():
    bundle = mf.load()
    assert bundle["schema_version"] == 1
    fixtures = bundle["fixtures"]
    assert set(fixtures) >= REQUIRED_FIXTURES, sorted(REQUIRED_FIXTURES - set(fixtures))

    for name, fx in fixtures.items():
        desc = fx["descriptor"]
        assert desc["schema"] == 3, name
        descriptor.validate(desc)
        # Canonical JSON serialization round-trip preserves descriptor identically.
        assert json.loads(descriptor.canonical(desc)) == desc, name
        assert mf.barrier_structure(desc) == fx["expected_barriers"], name
        assert mf.store_scopes(desc) == fx["expected_store_scopes"], name
        assert len(fx["scalars"]) == len(desc["scalars"]), name
        assert isinstance(fx["layouts"], dict) and fx["layouts"], name

    # Specific semantic / layout contract checks for key fixtures.
    for name in ("log_softmax_fwd", "logsumexp"):
        ops = {op["op"] for op in fixtures[name]["descriptor"]["ops"]}
        assert "log" in ops, name
    for name in ("layernorm_fwd", "var_mean"):
        ops = {op["op"] for op in fixtures[name]["descriptor"]["ops"]}
        assert "div_rn" in ops, name

    bf16_bufs = fixtures["softmax_fwd_bf16"]["descriptor"]["buffers"]
    assert [b["dtype"] for b in bf16_bufs] == ["bfloat16", "bfloat16"]

    assert fixtures["cosine_sim"]["expected_barriers"] == [["sum", "sum"], ["sum"]]
    assert fixtures["cosine_sim"]["expected_store_scopes"] == ["outer"]

    # Negative layout fixture: strided column (stride > 1 + floor_div/mod).
    k1 = fixtures["layernorm_bwd_k1_strided"]
    assert not k1["expected_admitted_m2a"]
    assert any(lay["reduction"]["strides"] != [1] for lay in k1["layouts"].values()), (
        k1["layouts"]
    )
    assert any(
        _has_index_op(op["index"], "floor_div") and _has_index_op(op["index"], "mod")
        for op in k1["descriptor"]["ops"]
        if op["op"] == "load"
    )

    # Negative coupled fixture: welford_reduce.
    welford = fixtures["layernorm_fwd_welford"]
    assert not welford["expected_admitted_m2a"]
    assert welford["expected_barriers"] == [["welford_reduce"]]


def test_fixture_native_compiler_validation(tmp_path):
    """Every captured schema-3 fixture passes Rust analysis::validate_description
    and compiles through cubecl-stage0 to CubeCL IR and CUDA C++."""
    fixtures = mf.load()["fixtures"]
    for name, fx in fixtures.items():
        plan = _native_plan_for(fx)
        packet = {
            "schema": 5,
            "semantic": fx["descriptor"],
            "physical_plan": plan.to_dict(),
            "entrypoint": f"cubecl5_fixture_{name}",
        }
        out_dir = tmp_path / name
        out_dir.mkdir()
        desc_path = out_dir / "descriptor.json"
        desc_path.write_text(json.dumps(packet))
        proc = subprocess.run(
            [str(compiler_path()), str(out_dir), "cpp", str(desc_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{name}: {proc.stderr}"
        assert (out_dir / "cubecl.ir").exists(), name
        assert (out_dir / "kernel.cu").exists(), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fixture_gpu_replay_matches_eager(tmp_path):
    """Round-trip compile and execute every committed schema-3 fixture
    descriptor on CUDA, verifying numerical agreement with PyTorch eager."""
    fixtures = mf.load()["fixtures"]
    device_index = torch.cuda.current_device()
    artifact_cache = ArtifactCache(tmp_path)
    replayed: set[str] = set()
    g = torch.Generator(device="cuda").manual_seed(42)
    x512 = torch.randn(64, 512, device="cuda", generator=g)
    x512_bf16 = x512.to(torch.bfloat16)
    y512 = torch.randn(64, 512, device="cuda", generator=g)

    def _run_fixture(name: str, inputs: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
        replayed.add(name)
        fx = fixtures[name]
        desc = fx["descriptor"]
        plan = _native_plan_for(fx)
        kernel = CompiledKernel(
            desc, device_index, plan.to_dict(), cache=artifact_cache
        )
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bool": torch.bool,
            "int64": torch.int64,
        }
        outputs = []
        for buf in desc["buffers"]:
            if buf["access"] == "write":
                shape = tuple(dim["value"] for dim in buf["size"])
                stride = tuple(s["value"] for s in buf["stride"])
                outputs.append(
                    torch.empty_strided(
                        shape, stride, device="cuda", dtype=dtype_map[buf["dtype"]]
                    )
                )
        kernel(tuple(fx["scalars"]), *inputs, *outputs)
        return outputs

    # Dependent reduction-scope + mixed-precision + log + outer-only
    (out,) = _run_fixture("softmax_fwd", (x512,))
    assert torch.allclose(out, F.softmax(x512, dim=-1), rtol=1e-5, atol=1e-5)

    (out_bf16,) = _run_fixture("softmax_fwd_bf16", (x512_bf16,))
    assert torch.allclose(
        out_bf16.float(), F.softmax(x512_bf16, dim=-1).float(), rtol=1e-2, atol=1e-2
    )

    (out_lsm,) = _run_fixture("log_softmax_fwd", (x512,))
    assert torch.allclose(out_lsm, F.log_softmax(x512, dim=-1), rtol=1e-5, atol=1e-5)

    (out_lse,) = _run_fixture("logsumexp", (x512,))
    assert torch.allclose(out_lse, torch.logsumexp(x512, dim=-1), rtol=1e-5, atol=1e-5)

    # Independent parallel (min/max, dual_norm, two_sum_stats)
    (out_mm,) = _run_fixture("minmax_norm", (x512,))
    want_mm = (x512 - x512.amin(-1, keepdim=True)) / (
        x512.amax(-1, keepdim=True) - x512.amin(-1, keepdim=True) + 1e-5
    )
    assert torch.allclose(out_mm, want_mm, rtol=1e-5, atol=1e-5)

    s1, s2 = _run_fixture("two_sum_stats", (x512,))
    assert torch.allclose(s1, x512.sum(-1), rtol=1e-4, atol=1e-4)
    assert torch.allclose(s2, (x512 * x512).sum(-1), rtol=1e-4, atol=1e-4)

    (out_dn,) = _run_fixture("dual_norm", (x512, y512))
    want_dn = x512 * torch.rsqrt((x512 * x512).sum(-1, keepdim=True) + 1e-5) + (
        y512 * torch.rsqrt((y512 * y512).sum(-1, keepdim=True) + 1e-5)
    )
    assert torch.allclose(out_dn, want_dn, rtol=1e-5, atol=1e-5)

    # Dependent sum -> sum (two_pass_zscore, var_mean) and mixed outer-only (cosine_sim)
    (out_zs,) = _run_fixture("two_pass_zscore", (x512,))
    m = x512.mean(-1, keepdim=True)
    want_zs = (x512 - m) * torch.rsqrt(((x512 - m) ** 2).mean(-1, keepdim=True) + 1e-5)
    assert torch.allclose(out_zs, want_zs, rtol=1e-5, atol=1e-5)

    (out_cos,) = _run_fixture("cosine_sim", (x512, y512))
    assert torch.allclose(
        out_cos, F.cosine_similarity(x512, y512, dim=-1), rtol=1e-5, atol=1e-5
    )

    # Inductor's two-pass var_mean stores mean first (after barrier 0), then var (after barrier 1).
    mean_out, var_out = _run_fixture("var_mean", (x512,))
    want_var, want_mean = torch.var_mean(x512, dim=-1, correction=0)
    assert torch.allclose(var_out, want_var, rtol=1e-5, atol=1e-5)
    assert torch.allclose(mean_out, want_mean, rtol=1e-5, atol=1e-5)

    # LayerNorm forward (D=1024, dual-scope mean/rstd/y), backward K3 (dx),
    # backward K1 (strided dw+db split stage 1), and Welford negative fixture (D=1280).
    x1024 = torch.randn(2048, 1024, device="cuda", generator=g)
    w1024 = torch.randn(1024, device="cuda", generator=g)
    b1024 = torch.randn(1024, device="cuda", generator=g)
    ln_mean, ln_rstd, ln_y = _run_fixture("layernorm_fwd", (x1024, w1024, b1024))
    assert torch.allclose(
        ln_y, F.layer_norm(x1024, (1024,), w1024, b1024, 1e-5), rtol=1e-4, atol=1e-4
    )
    assert torch.allclose(ln_mean.squeeze(-1), x1024.mean(-1), rtol=1e-5, atol=1e-5)
    assert torch.allclose(
        ln_rstd.squeeze(-1),
        torch.rsqrt(x1024.var(-1, correction=0) + 1e-5),
        rtol=1e-5,
        atol=1e-5,
    )

    dy1024 = torch.randn(2048, 1024, device="cuda", generator=g)
    x_req = x1024.detach().clone().requires_grad_(True)
    w_req = w1024.detach().clone().requires_grad_(True)
    b_req = b1024.detach().clone().requires_grad_(True)
    y_ref = F.layer_norm(x_req, (1024,), w_req, b_req, 1e-5)
    want_dx, want_dw, want_db = torch.autograd.grad(
        y_ref, (x_req, w_req, b_req), dy1024
    )

    (dx_out,) = _run_fixture(
        "layernorm_bwd_dx", (dy1024, w1024, x1024, ln_mean, ln_rstd)
    )
    assert torch.allclose(dx_out, want_dx, rtol=1e-4, atol=1e-4)

    dw_partial, db_partial = _run_fixture(
        "layernorm_bwd_k1_strided", (dy1024, x1024, ln_mean, ln_rstd)
    )
    assert torch.allclose(dw_partial.sum(dim=1), want_dw, rtol=1e-3, atol=1e-3)
    assert torch.allclose(db_partial.sum(dim=1), want_db, rtol=1e-3, atol=1e-3)

    x1280 = torch.randn(64, 1280, device="cuda", generator=g)
    w1280 = torch.randn(1280, device="cuda", generator=g)
    b1280 = torch.randn(1280, device="cuda", generator=g)
    (ln_welford_y,) = _run_fixture("layernorm_fwd_welford", (x1280, w1280, b1280))
    assert torch.allclose(
        ln_welford_y,
        F.layer_norm(x1280, (1280,), w1280, b1280, 1e-5),
        rtol=1e-4,
        atol=1e-4,
    )
    assert replayed == REQUIRED_FIXTURES
