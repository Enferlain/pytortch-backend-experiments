"""Schema validity and round-trip replay tests for Milestone 2A/2B multi-reduction
and Welford Inductor descriptor fixtures
(cubecl_torch/testing/data/multi_reduction_fixtures.json).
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
    "layernorm_fwd_welford_train_f32",
    "layernorm_fwd_welford_train_bf16",
    "var_mean_welford",
    "welford_plus_sum",
    "group_norm_stage0",
    "group_norm_stage1",
    "var_mean_stage1",
    "group_norm_masked_stage0",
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
        assert isinstance(fx["expected_admitted_m2b"], bool), name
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

    # Milestone 2B coupled Welford fixtures (unmasked admitted in 2B; masked split stage 0 refused).
    welford = fixtures["layernorm_fwd_welford"]
    assert not welford["expected_admitted_m2a"]
    assert welford["expected_admitted_m2b"]
    assert welford["expected_barriers"] == [["welford_reduce"]]

    for name in (
        "layernorm_fwd_welford_train_f32",
        "layernorm_fwd_welford_train_bf16",
        "var_mean_welford",
        "welford_plus_sum",
        "group_norm_stage0",
        "group_norm_stage1",
        "var_mean_stage1",
    ):
        fx = fixtures[name]
        assert not fx["expected_admitted_m2a"], name
        assert fx["expected_admitted_m2b"], name
        ops = {op["op"] for op in fx["descriptor"]["ops"]}
        assert "reduction_component" in ops, name
        assert "masked" not in ops, name

    assert (
        fixtures["layernorm_fwd_welford_train_bf16"]["descriptor"]["buffers"][0][
            "dtype"
        ]
        == "bfloat16"
    )
    assert fixtures["welford_plus_sum"]["expected_barriers"] == [
        ["sum", "welford_reduce"]
    ]
    assert fixtures["group_norm_stage1"]["expected_barriers"] == [["welford_combine"]]
    assert fixtures["var_mean_stage1"]["expected_barriers"] == [["welford_combine"]]

    masked_gn = fixtures["group_norm_masked_stage0"]
    assert not masked_gn["expected_admitted_m2a"]
    assert not masked_gn["expected_admitted_m2b"]
    assert any(op["op"] == "masked" for op in masked_gn["descriptor"]["ops"])


def test_fixture_native_compiler_validation(tmp_path):
    """Every captured schema-3 fixture passes Rust analysis::validate_description
    and compiles through cubecl-torch-compiler to CubeCL IR and CUDA C++."""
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

    # Milestone 2B Welford fixtures: training LayerNorm (f32/bf16), unsplit var_mean,
    # mixed welford_reduce + sum, unmasked split GroupNorm (stage 0 -> stage 1),
    # unmasked split var_mean stage 1, and masked split GroupNorm stage 0.
    ln_w_mean, ln_w_rstd, ln_w_y = _run_fixture(
        "layernorm_fwd_welford_train_f32", (x1280, w1280, b1280)
    )
    assert torch.allclose(
        ln_w_y, F.layer_norm(x1280, (1280,), w1280, b1280, 1e-5), rtol=1e-4, atol=1e-4
    )
    assert torch.allclose(ln_w_mean.squeeze(-1), x1280.mean(-1), rtol=1e-5, atol=1e-5)
    assert torch.allclose(
        ln_w_rstd.squeeze(-1),
        torch.rsqrt(x1280.var(-1, correction=0) + 1e-5),
        rtol=1e-5,
        atol=1e-5,
    )

    x1280_bf16 = x1280.to(torch.bfloat16)
    w1280_bf16 = w1280.to(torch.bfloat16)
    b1280_bf16 = b1280.to(torch.bfloat16)
    ln_b_mean, ln_b_rstd, ln_b_y = _run_fixture(
        "layernorm_fwd_welford_train_bf16", (x1280_bf16, w1280_bf16, b1280_bf16)
    )
    assert torch.allclose(
        ln_b_y.float(),
        F.layer_norm(x1280_bf16, (1280,), w1280_bf16, b1280_bf16, 1e-5).float(),
        rtol=2e-2,
        atol=2e-2,
    )
    assert torch.allclose(
        ln_b_mean.squeeze(-1), x1280_bf16.float().mean(-1), rtol=1e-4, atol=1e-4
    )
    assert torch.allclose(
        ln_b_rstd.squeeze(-1),
        torch.rsqrt(x1280_bf16.float().var(-1, correction=0) + 1e-5),
        rtol=1e-4,
        atol=1e-4,
    )

    x4096 = torch.randn(300, 4096, device="cuda", generator=g)
    vm_mean, vm_var = _run_fixture("var_mean_welford", (x4096,))
    want_vm_var, want_vm_mean = torch.var_mean(x4096, dim=-1, correction=0)
    assert torch.allclose(vm_mean, want_vm_mean, rtol=1e-5, atol=1e-5)
    assert torch.allclose(vm_var, want_vm_var, rtol=1e-5, atol=1e-5)

    wps_sum, wps_norm = _run_fixture("welford_plus_sum", (x4096,))
    want_wps_norm = (x4096 - x4096.mean(-1, keepdim=True)) / (
        x4096.std(-1, correction=0, keepdim=True) + 1e-5
    )
    assert torch.allclose(wps_sum, x4096.sum(-1), rtol=1e-4, atol=1e-4)
    assert torch.allclose(wps_norm, want_wps_norm, rtol=1e-4, atol=1e-4)

    gn320_x = torch.randn(1, 320, 64, 64, device="cuda", generator=g)
    gn_pm, gn_pq, gn_pw = _run_fixture("group_norm_stage0", (gn320_x,))
    assert torch.equal(gn_pw, torch.full_like(gn_pw, 8192.0))
    gn_mean, gn_m2 = _run_fixture("group_norm_stage1", (gn_pm, gn_pq, gn_pw))
    gn320_groups = gn320_x.view(1, 32, -1)
    assert torch.allclose(
        gn_mean.view(32), gn320_groups.mean(-1).view(32), rtol=1e-5, atol=1e-5
    )
    assert torch.allclose(
        gn_m2.view(32) / gn320_groups.shape[-1],
        gn320_groups.var(-1, correction=0).view(32),
        rtol=1e-5,
        atol=1e-5,
    )

    # Split var_mean stage 1 (8x37) on controlled partials with a ragged weight and zero-weight tail.
    vm_pw = torch.full((8, 37), 8571.0, device="cuda")
    vm_pw[:, -2] = 300000.0 - 35.0 * 8571.0
    vm_pw[:, -1] = 0.0
    vm_pm = torch.randn(8, 37, device="cuda", generator=g)
    vm_pm[:, -1] = 0.0
    vm_pq = torch.rand(8, 37, device="cuda", generator=g) * 1000.0
    vm_pq[:, -1] = 0.0
    vm1_mean, vm1_var = _run_fixture("var_mean_stage1", (vm_pm, vm_pq, vm_pw))
    total_w = vm_pw.double().sum(-1)
    want_m = (vm_pw.double() * vm_pm.double()).sum(-1) / total_w
    want_v = (
        vm_pq.double().sum(-1)
        + (vm_pw.double() * (vm_pm.double() - want_m[:, None]) ** 2).sum(-1)
    ) / total_w
    assert torch.allclose(vm1_mean.double(), want_m, rtol=1e-5, atol=1e-5)
    assert torch.allclose(vm1_var.double(), want_v, rtol=1e-5, atol=1e-5)

    # Masked split GroupNorm stage 0 (1x640x32x32, 32 groups, 3 splits of 6827 -> total 20480/group).
    gn640_x = torch.randn(1, 640, 32, 32, device="cuda", generator=g)
    gnm_pm, gnm_pq, gnm_pw = _run_fixture("group_norm_masked_stage0", (gn640_x,))
    assert torch.equal(
        gnm_pw.view(32, 3).sum(-1), torch.full((32,), 20480.0, device="cuda")
    )
    gn640_groups = gn640_x.view(32, -1).double()
    gnm_w = gnm_pw.view(32, 3).double()
    gnm_m = gnm_pm.view(32, 3).double()
    gnm_q = gnm_pq.view(32, 3).double()
    comb_m = (gnm_w * gnm_m).sum(-1) / 20480.0
    comb_v = (
        gnm_q.sum(-1) + (gnm_w * (gnm_m - comb_m[:, None]) ** 2).sum(-1)
    ) / 20480.0
    assert torch.allclose(comb_m, gn640_groups.mean(-1), rtol=1e-5, atol=1e-5)
    assert torch.allclose(
        comb_v, gn640_groups.var(-1, correction=0), rtol=1e-5, atol=1e-5
    )
    assert replayed == REQUIRED_FIXTURES
