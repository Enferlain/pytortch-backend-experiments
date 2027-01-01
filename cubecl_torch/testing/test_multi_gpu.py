"""Stage-1 local multi-GPU & distributed contract tests (e3f).

Exercises genuine two-GPU execution (e.g. ``cuda:0`` + ``cuda:1``):
  1. Simultaneous dual-GPU free-threaded dispatch + concurrent per-device CUDA
     graph replay across all warm families, plus cross-device calling-thread
     device restoration.
  2. Simultaneous dual-GPU cold compilation against a shared fresh artifact cache.
  3. Single-graph cross-GPU ``DeviceCopy`` (``cuda:0`` <-> ``cuda:1``, fwd+bwd)
     across ``strict``, ``graceful``, and ``mode="reduce-overhead"``, verifying
     CUDA-to-CUDA ``DeviceCopy`` provenance classifies as ``inductor_extern``
     (not ``cpu_execution``).
  4. 2-rank ``torch.distributed`` (NCCL) DDP (``strict``, ``graceful``, and
     ``mode="reduce-overhead"``), FSDP2 (``fully_shard``), and
     ``_c10d_functional`` collectives (``all_reduce``, ``all_gather_single``,
     ``reduce_scatter_single``, ``reorder_for_compute_comm_overlap``, and
     ``mode="reduce-overhead"``), all with ``gil_enabled == False`` and
     ``triton`` unimported.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.distributed as dist

from cubecl_torch.testing.fixtures import REPO, run_python

pytestmark = [
    pytest.mark.multi_gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="needs at least 2 CUDA devices",
    ),
]


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("multi-gpu-cache")


def test_dual_gpu_free_threaded_concurrent_dispatch_and_cuda_graphs(cache_dir):
    """Two GIL-free threads hammer cuda:0 and cuda:1 concurrently across all warm families + CUDA graphs."""
    code = """
import sys
import threading
import traceback
import torch
import torch.nn.functional as F
from cubecl_torch.inductor.templates import (
    force_cubecl_conv_template,
    force_cubecl_matmul_template,
)

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules
assert torch.cuda.device_count() >= 2

def work_fn(x, w, b, bm_a, bm_b, cx, cw, cb):
    y = F.layer_norm(x * 1.25 + 0.5, (x.shape[-1],), w, b)
    s = torch.softmax(y, dim=-1)
    cs = torch.cumsum(s[:, :128], dim=-1)
    sr = torch.sort(s[:, :128], dim=-1, stable=True)[0]
    mm = F.silu(torch.bmm(bm_a, bm_b))
    cv = F.silu(F.conv2d(cx, cw, cb, padding=1))
    return y.sum() + cs.sum() + sr.sum() + mm.sum() + cv.sum()

compiled_by_dev = {}
inputs_by_dev = {}
refs_by_dev = {}
graphs_by_dev = {}
streams_by_dev = {}

for dev_idx in (0, 1):
    dev = torch.device(f"cuda:{dev_idx}")
    torch.cuda.set_device(dev_idx)
    gen = torch.Generator(device=dev).manual_seed(1000 + dev_idx)
    x = torch.randn(32, 256, device=dev, generator=gen)
    w = torch.randn(256, device=dev, generator=gen)
    b = torch.randn(256, device=dev, generator=gen)
    bm_a = torch.randn(4, 64, 64, device=dev, dtype=torch.bfloat16, generator=gen)
    bm_b = torch.randn(4, 64, 64, device=dev, dtype=torch.bfloat16, generator=gen)
    cx = torch.randn(1, 4, 32, 32, device=dev, dtype=torch.bfloat16, generator=gen).to(
        memory_format=torch.channels_last
    )
    cw = torch.randn(32, 4, 3, 3, device=dev, dtype=torch.bfloat16, generator=gen).to(
        memory_format=torch.channels_last
    )
    cb = torch.randn(32, device=dev, dtype=torch.bfloat16, generator=gen)
    args = (x, w, b, bm_a, bm_b, cx, cw, cb)
    with force_cubecl_matmul_template(True), force_cubecl_conv_template(True):
        c = torch.compile(work_fn, backend=ci.compile_backend)
        for _ in range(3):
            out = c(*args)
        torch.cuda.synchronize(dev_idx)
    ref = work_fn(*args)
    torch.cuda.synchronize(dev_idx)
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
    compiled_by_dev[dev_idx] = c
    inputs_by_dev[dev_idx] = args
    refs_by_dev[dev_idx] = ref

    s = torch.cuda.Stream(device=dev)
    g = torch.cuda.CUDAGraph()
    x_g = x.clone()
    with torch.cuda.graph(g, stream=s):
        y_g = c(x_g, w, b, bm_a, bm_b, cx, cw, cb)
    torch.cuda.synchronize(dev_idx)
    graphs_by_dev[dev_idx] = (g, x_g, y_g)
    streams_by_dev[dev_idx] = s

barrier = threading.Barrier(2)
errors = []

def thread_worker(dev_idx: int):
    try:
        torch.cuda.set_device(dev_idx)
        s = streams_by_dev[dev_idx]
        c = compiled_by_dev[dev_idx]
        args = inputs_by_dev[dev_idx]
        ref = refs_by_dev[dev_idx]
        g, _x_g, y_g = graphs_by_dev[dev_idx]
        barrier.wait(timeout=10.0)
        with torch.cuda.stream(s):
            for step in range(12):
                out = c(*args)
                g.replay()
                s.synchronize()
                if not torch.allclose(out, ref, atol=1e-2, rtol=1e-2):
                    errors.append(f"cuda:{dev_idx} live step {step}: {out} vs {ref}")
                    return
                if not torch.allclose(y_g, ref, atol=1e-2, rtol=1e-2):
                    errors.append(f"cuda:{dev_idx} graph step {step}: {y_g} vs {ref}")
                    return
        if torch.cuda.current_device() != dev_idx:
            errors.append(f"cuda:{dev_idx}: current_device drifted to {torch.cuda.current_device()}")
    except Exception:
        errors.append(f"cuda:{dev_idx}:\\n{traceback.format_exc()}")

threads = [threading.Thread(target=thread_worker, args=(i,)) for i in (0, 1)]
for t in threads:
    t.start()
for t in threads:
    t.join(timeout=60.0)
    assert not t.is_alive(), "dual-GPU worker thread hung"

# Cross-device calling-thread restoration: invoke cuda:1 compiled callable while pinned to cuda:0.
torch.cuda.set_device(0)
out1 = compiled_by_dev[1](*inputs_by_dev[1])
cur_after_1 = torch.cuda.current_device()
torch.cuda.synchronize(1)

print(json.dumps({
    "errors": errors,
    "cross_ok": bool(torch.allclose(out1, refs_by_dev[1], atol=1e-2, rtol=1e-2)) and cur_after_1 == 0,
    "gil": sys._is_gil_enabled(),
    "triton": "triton" in sys.modules,
}))
"""
    res = run_python(code, cache_dir)
    assert res["errors"] == []
    assert res["cross_ok"] is True
    assert res["gil"] is False
    assert res["triton"] is False


def test_dual_gpu_concurrent_cold_compilation(tmp_path):
    """Two threads cold-compiling on cuda:0 and cuda:1 simultaneously share a fresh artifact cache safely."""
    code = """
import sys
import threading
import traceback
import torch
import torch.nn.functional as F

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

barrier = threading.Barrier(2)
errors = []

def worker(dev_idx: int):
    try:
        dev = torch.device(f"cuda:{dev_idx}")
        torch.cuda.set_device(dev_idx)
        gen = torch.Generator(device=dev).manual_seed(2000 + dev_idx)
        x = torch.randn(32, 512, device=dev, generator=gen)
        w = torch.randn(512, device=dev, generator=gen)

        def fn(a, b):
            h = a * (1.5 + 0.1 * dev_idx) + 0.25
            return F.layer_norm(h, (512,), b) + torch.softmax(h, dim=-1)

        barrier.wait(timeout=10.0)
        c = torch.compile(fn, backend=ci.compile_backend)
        out = c(x, w)
        torch.cuda.synchronize(dev_idx)
        ref = fn(x, w)
        torch.cuda.synchronize(dev_idx)
        if not torch.allclose(out, ref, atol=1e-4, rtol=1e-4):
            errors.append(f"cuda:{dev_idx}: output mismatch")
    except Exception:
        errors.append(f"cuda:{dev_idx}:\\n{traceback.format_exc()}")

threads = [threading.Thread(target=worker, args=(i,)) for i in (0, 1)]
for t in threads:
    t.start()
for t in threads:
    t.join(timeout=90.0)
    assert not t.is_alive(), "dual-GPU cold-compile thread hung"

print(json.dumps({
    "errors": errors,
    "gil": sys._is_gil_enabled(),
    "triton": "triton" in sys.modules,
}))
"""
    res = run_python(code, tmp_path)
    assert res["errors"] == []
    assert res["gil"] is False
    assert res["triton"] is False


def test_single_graph_cross_gpu_device_copy_and_provenance(cache_dir):
    """Single compiled graph copying cuda:0 <-> cuda:1 works fwd+bwd and classifies DeviceCopy as inductor_extern."""
    code = """
import sys
import torch
import torch.nn.functional as F
from cubecl_torch.inductor.fallback import FallbackRecorder

assert sys._is_gil_enabled() is False
assert "triton" not in sys.modules

def cross_gpu_fn(x0, w1):
    h0 = (x0 * 1.5 + 0.25).relu()
    h1 = h0.to("cuda:1")
    n1 = F.layer_norm(h1, (h1.shape[-1],), w1)
    out0 = n1.to("cuda:0")
    return (out0 * 2.0).sum(dim=-1)

x0_base = torch.randn(32, 256, device="cuda:0")
w1_base = torch.randn(256, device="cuda:1")
ref_x0 = x0_base.clone().requires_grad_(True)
ref_w1 = w1_base.clone().requires_grad_(True)
ref_out = cross_gpu_fn(ref_x0, ref_w1)
ref_out.sum().backward()
torch.cuda.synchronize(0)
torch.cuda.synchronize(1)

results = {}
for label, fb, cp, mode in (
    ("strict_cpu_strict", "strict", "strict", "default"),
    ("graceful_default", "graceful", "auto", "default"),
    ("graceful_reduce_overhead", "graceful", "auto", "reduce-overhead"),
):
    torch._dynamo.reset()
    rec = FallbackRecorder()
    bk = ci.configure_backend(fallback=fb, cpu_policy=cp, provenance=rec)
    x0 = x0_base.clone().requires_grad_(True)
    w1 = w1_base.clone().requires_grad_(True)
    c = torch.compile(cross_gpu_fn, backend=bk, mode=mode)
    for _ in range(3):
        x0.grad = None
        w1.grad = None
        out = c(x0, w1)
        out.sum().backward()
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    events = rec.accepted_events()
    results[label] = {
        "out_ok": bool(torch.allclose(out, ref_out, atol=1e-4, rtol=1e-4)),
        "gx0_ok": bool(torch.allclose(x0.grad, ref_x0.grad, atol=1e-4, rtol=1e-4)),
        "gw1_ok": bool(torch.allclose(w1.grad, ref_w1.grad, atol=1e-4, rtol=1e-4)),
        "categories": sorted({e.category for e in events}),
        "device_copy_categories": sorted(
            {e.category for e in events if e.target == "DeviceCopy"}
        ),
    }

print(json.dumps({
    "results": results,
    "gil": sys._is_gil_enabled(),
    "triton": "triton" in sys.modules,
}))
"""
    res = run_python(code, cache_dir)
    assert res["gil"] is False
    assert res["triton"] is False
    for label, entry in res["results"].items():
        assert entry["out_ok"] is True, label
        assert entry["gx0_ok"] is True, label
        assert entry["gw1_ok"] is True, label
        assert "cpu_execution" not in entry["categories"], (label, entry)
        assert "node_fallback" not in entry["categories"], (label, entry)
        assert "region_fallback" not in entry["categories"], (label, entry)
    # In graceful mode, CUDA-to-CUDA DeviceCopy is classified as inductor_extern.
    for label in ("graceful_default", "graceful_reduce_overhead"):
        assert res["results"][label]["device_copy_categories"] == ["inductor_extern"]


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_nccl_available(),
    reason="needs torch.distributed with NCCL",
)
def test_two_rank_distributed_ddp_fsdp2_and_functional_collectives(cache_dir):
    """2-rank NCCL DDP, FSDP2 (fully_shard), and _c10d_functional collectives under CubeCL, GIL-free."""
    script = """
import datetime
import json
import os
import sys
import tempfile
import traceback
import torch.multiprocessing as mp


def _worker(rank, world_size, init_file, out_dir):
    from cubecl_torch.runtime import guard

    guard.install()
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc
    import torch.nn as nn
    import torch.nn.functional as F
    import cubecl_torch.inductor as ci

    ci.install()
    from torch._inductor import config as ind_config
    from cubecl_torch.inductor.fallback import FallbackRecorder

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    report = {"rank": rank}
    try:
        dist.init_process_group(
            backend="nccl",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=60),
        )

        class TinyBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(128, 128)
                self.ln = nn.LayerNorm(128)
                self.fc2 = nn.Linear(128, 64)

            def forward(self, x):
                return self.fc2(F.silu(self.ln(self.fc1(x))))

        # 1. DDP: strict, graceful, and mode="reduce-overhead"
        for label, fb, mode in (
            ("ddp_strict", "strict", "default"),
            ("ddp_graceful", "graceful", "default"),
            ("ddp_reduce_overhead", "strict", "reduce-overhead"),
        ):
            torch._dynamo.reset()
            torch.manual_seed(42)
            m_e = TinyBlock().to(dev)
            torch.manual_seed(42)
            m_c = TinyBlock().to(dev)
            ddp_e = nn.parallel.DistributedDataParallel(m_e, device_ids=[rank])
            ddp_c = nn.parallel.DistributedDataParallel(m_c, device_ids=[rank])
            x = torch.randn(
                16, 128, device=dev, generator=torch.Generator(device=dev).manual_seed(700 + rank)
            )
            ye = ddp_e(x)
            ye.sum().backward()
            torch.cuda.synchronize(rank)

            rec = FallbackRecorder()
            bk = ci.configure_backend(fallback=fb, provenance=rec)
            compiled = torch.compile(ddp_c, backend=bk, mode=mode)
            iters = 3 if mode == "reduce-overhead" else 1
            for _ in range(iters):
                for p in m_c.parameters():
                    p.grad = None
                yc = compiled(x)
                yc.sum().backward()
            torch.cuda.synchronize(rank)

            grads_ok = all(
                torch.allclose(pe.grad, pc.grad, atol=1e-4, rtol=1e-4)
                for pe, pc in zip(m_e.parameters(), m_c.parameters())
            )
            g0 = m_c.fc1.weight.grad.detach().clone()
            g_sum = g0.clone()
            dist.all_reduce(g_sum, op=dist.ReduceOp.SUM)
            ranks_synced = bool(torch.allclose(g0 * world_size, g_sum, atol=1e-4, rtol=1e-4))
            report[label] = {
                "out_ok": bool(torch.allclose(yc, ye, atol=1e-4, rtol=1e-4)),
                "grads_ok": grads_ok,
                "ranks_synced": ranks_synced,
                "non_extern_cats": sorted(
                    {e.category for e in rec.accepted_events() if e.category != "inductor_extern"}
                ),
            }

        # 2. _c10d_functional collectives: all_reduce, all_gather_single + reduce_scatter_single,
        #    mode="reduce-overhead", and reorder_for_compute_comm_overlap=True.
        def c10d_ar_fn(x):
            h = x * 2.0 + 1.0
            reduced = fc.all_reduce(h, "sum", group=dist.group.WORLD)
            return reduced.sin() + reduced.mean(dim=-1, keepdim=True)

        x_ar = torch.full((16, 128), float(rank + 1), device=dev)
        ref_ar = c10d_ar_fn(x_ar)
        torch.cuda.synchronize(rank)

        torch._dynamo.reset()
        rec_ar = FallbackRecorder()
        c_ar = torch.compile(
            c10d_ar_fn,
            backend=ci.configure_backend(fallback="graceful", provenance=rec_ar),
            mode="reduce-overhead",
            fullgraph=True,
        )
        for _ in range(3):
            out_ar = c_ar(x_ar)
        torch.cuda.synchronize(rank)
        ar_events = rec_ar.accepted_events()
        report["c10d_ar_reduce_overhead"] = {
            "out_ok": bool(torch.allclose(out_ar, ref_ar, atol=1e-4, rtol=1e-4)),
            "cats": sorted({e.category for e in ar_events}),
            "has_c10d_extern": any(
                e.category == "inductor_extern" and "_c10d_functional" in e.target
                for e in ar_events
            ),
        }

        def ag_rs_fn(x, y):
            gathered = fc.all_gather_single(x * 1.5, gather_dim=0, group=dist.group.WORLD)
            h = F.layer_norm(gathered, (gathered.shape[-1],))
            scattered = fc.reduce_scatter_single(h, "sum", scatter_dim=0, group=dist.group.WORLD)
            return scattered + F.layer_norm(y, (y.shape[-1],))

        x_ag = torch.randn(
            16, 256, device=dev, generator=torch.Generator(device=dev).manual_seed(900 + rank)
        )
        y_ag = torch.randn(
            16, 256, device=dev, generator=torch.Generator(device=dev).manual_seed(950 + rank)
        )
        ref_ag = ag_rs_fn(x_ag, y_ag)
        torch.cuda.synchronize(rank)

        torch._dynamo.reset()
        with ind_config.patch({"reorder_for_compute_comm_overlap": True}):
            c_ag = torch.compile(ag_rs_fn, backend=ci.compile_backend, fullgraph=True)
            out_ag = c_ag(x_ag, y_ag)
        torch.cuda.synchronize(rank)
        report["c10d_ag_rs_overlap"] = {
            "out_ok": bool(torch.allclose(out_ag, ref_ag, atol=1e-4, rtol=1e-4)),
        }

        # 3. FSDP2 (fully_shard) in strict mode
        from torch.distributed.fsdp import fully_shard

        torch._dynamo.reset()
        torch.manual_seed(123)
        f_e = TinyBlock().to(dev)
        fully_shard(f_e)
        torch.manual_seed(123)
        f_c = TinyBlock().to(dev)
        fully_shard(f_c)
        x_f = torch.randn(
            16, 128, device=dev, generator=torch.Generator(device=dev).manual_seed(500 + rank)
        )
        yfe = f_e(x_f)
        yfe.sum().backward()
        torch.cuda.synchronize(rank)

        c_fsdp = torch.compile(f_c, backend=ci.compile_backend)
        yfc = c_fsdp(x_f)
        yfc.sum().backward()
        torch.cuda.synchronize(rank)
        fsdp_grads_ok = all(
            torch.allclose(pe.grad.to_local(), pc.grad.to_local(), atol=1e-4, rtol=1e-4)
            for pe, pc in zip(f_e.parameters(), f_c.parameters())
        )
        report["fsdp2_strict"] = {
            "out_ok": bool(torch.allclose(yfc, yfe, atol=1e-4, rtol=1e-4)),
            "grads_ok": fsdp_grads_ok,
        }

        report["gil"] = sys._is_gil_enabled()
        report["triton"] = "triton" in sys.modules
    except Exception:
        report["fatal"] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass

    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(report, f)


if __name__ == "__main__":
    out_dir = sys.argv[1]
    init_file = os.path.join(out_dir, "init")
    mp.spawn(_worker, args=(2, init_file, out_dir), nprocs=2, join=True)
"""
    raw_timeout = os.environ.get("CUBECL_TORCH_SUBPROCESS_TIMEOUT", "150")
    eff_timeout = (
        float(raw_timeout) if raw_timeout and float(raw_timeout) > 0 else 150.0
    )

    with tempfile.TemporaryDirectory() as tmp:
        script_path = os.path.join(tmp, "dist_driver.py")
        with open(script_path, "w") as f:
            f.write(script)
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PYTHON_GIL", "CUBECL_TORCH_TRACE")
        }
        env["CUBECL_TORCH_CACHE_DIR"] = str(cache_dir)
        env["PYTHONPATH"] = str(REPO)
        # Safe NCCL transport defaults for heterogeneous / WSL2 local 2-GPU hosts.
        env.setdefault("NCCL_P2P_DISABLE", "1")
        env.setdefault("NCCL_IB_DISABLE", "1")
        env.setdefault("NCCL_SHM_DISABLE", "1")

        with (
            tempfile.TemporaryFile(
                mode="w+", encoding="utf-8", errors="replace"
            ) as out_f,
            tempfile.TemporaryFile(
                mode="w+", encoding="utf-8", errors="replace"
            ) as err_f,
        ):
            proc = subprocess.Popen(
                [sys.executable, script_path, tmp],
                cwd=REPO,
                env=env,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            timed_out = False
            try:
                proc.wait(timeout=eff_timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            out_f.seek(0)
            err_f.seek(0)
            stdout = out_f.read()
            stderr = err_f.read()

        assert not timed_out, (
            f"2-rank NCCL worker timed out after {eff_timeout:.0f}s "
            f"(killed process group):\nSTDOUT:\n{stdout[-4000:]}\nSTDERR:\n{stderr[-4000:]}"
        )
        assert proc.returncode == 0, (
            f"2-rank NCCL worker failed ({proc.returncode}):\n"
            f"STDOUT:\n{stdout[-4000:]}\nSTDERR:\n{stderr[-4000:]}"
        )

        for rank in (0, 1):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                rep = json.load(f)
            assert "fatal" not in rep, f"rank {rank} fatal:\n{rep.get('fatal')}"
            assert rep["gil"] is False
            assert rep["triton"] is False
            for key in ("ddp_strict", "ddp_graceful", "ddp_reduce_overhead"):
                assert rep[key]["out_ok"] is True, (rank, key, rep[key])
                assert rep[key]["grads_ok"] is True, (rank, key, rep[key])
                assert rep[key]["ranks_synced"] is True, (rank, key, rep[key])
                assert rep[key]["non_extern_cats"] == [], (rank, key, rep[key])
            assert rep["c10d_ar_reduce_overhead"]["out_ok"] is True
            assert rep["c10d_ar_reduce_overhead"]["cats"] == ["inductor_extern"]
            assert rep["c10d_ar_reduce_overhead"]["has_c10d_extern"] is True
            assert rep["c10d_ag_rs_overlap"]["out_ok"] is True
            assert rep["fsdp2_strict"]["out_ok"] is True
            assert rep["fsdp2_strict"]["grads_ok"] is True
