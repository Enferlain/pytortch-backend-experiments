"""Checkpoint 1 qualification tests for native PEP 590 vectorcall fast dispatch.

Covers:
  - Layer independence, GIL-off import, and CUBECL_TORCH_FAST_DISPATCH=0 kill-switch.
  - Steady-state native hits on LoadedKernel and AutotunedKernel (static, vector
    pointwise with _launch_check, repeated dynamic, baseline/effect bypass).
  - F01: Canonical packed scalar bit keys (+0.0 vs -0.0 FP64 sign distinction).
  - Differential contract parity (FAST_DISPATCH=1 vs 0) across all
    LaunchContractError categories, size-1 stride wildcards, periodic strided
    outputs, custom Tensor subclasses, and external launch_check hooks.
  - F02: Generation-checked publication under invalidation, zero user-tensor
    retention, and zero Python reference cycles (gc.collect()).
  - Strict non-retried post-submission EXEC_ERROR handling.
  - F04: LoadedKernel.prepared()/batch() bookkeeping and cross-device calling-
    thread CUDA device restoration on success, fallback, and execution error.
  - Metadata eviction lifetime, tracing toggle, opt-in record_stream, CUDA graph
    capture/replay, and 4-thread GIL-off concurrent launch + invalidation stress.
"""

from cubecl_torch.testing.fixtures import run_python

RUNTIME_PRELUDE = "import json, os, sys\nfrom cubecl_torch.runtime import guard\nguard.install()\nimport torch\n"


def test_fast_dispatch_layer_independence_and_kill_switch(tmp_path):
    code_on = """
from cubecl_torch.runtime import fast_dispatch, launch
assert not sys._is_gil_enabled()
assert fast_dispatch.AVAILABLE
bad = [
    m for m in sys.modules
    if m.startswith((
        "torch._inductor",
        "torch._dynamo",
        "cubecl_torch.inductor",
        "cubecl_torch.compiler",
    ))
]
assert not bad, f"layer leak: {bad}"
print(json.dumps({"available": fast_dispatch.AVAILABLE, "gil": sys._is_gil_enabled()}))
"""
    res_on = run_python(code_on, tmp_path, prelude=RUNTIME_PRELUDE)
    assert res_on == {"available": True, "gil": False}

    code_off = """
from cubecl_torch.runtime import fast_dispatch
assert not fast_dispatch.AVAILABLE
print(json.dumps({"available": fast_dispatch.AVAILABLE, "gil": sys._is_gil_enabled()}))
"""
    res_off = run_python(
        code_off,
        tmp_path,
        prelude=RUNTIME_PRELUDE,
        env={"CUBECL_TORCH_FAST_DISPATCH": "0"},
    )
    assert res_off == {"available": False, "gil": False}


def test_native_fast_hits_static_vector_dynamic_and_baseline(tmp_path):
    code = """
import torch
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

dev = torch.device("cuda")

# 1. BF16 vector pointwise (attaches CompiledKernel._launch_check with vector_width > 1)
a = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
b = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
c_vec, ak_vec = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x + y, (a, b), device=dev
)
for _ in range(5):
    out = c_vec(a, b)
torch.cuda.synchronize()
torch.testing.assert_close(out, a + b, rtol=0, atol=0)
hits_before, _, fb_before, tbl_vec = ak_vec._fast_stats()
lk_before = ak_vec.last.kernel.launch_count
for _ in range(10):
    out = c_vec(a, b)
torch.cuda.synchronize()
hits_after, _, fb_after, _ = ak_vec._fast_stats()
lk_after = ak_vec.last.kernel.launch_count
assert tbl_vec >= 1, f"expected vector kernel registered, stats={ak_vec._fast_stats()}"
assert hits_after - hits_before == 10, f"expected 10 fast hits, got {hits_after - hits_before}"
assert fb_after == fb_before, f"unexpected slow fallback: {fb_after - fb_before}"
assert lk_after - lk_before == 10, f"LoadedKernel.launch_count mismatch: {lk_after - lk_before}"

# 2. Repeated dynamic pointwise across two distinct geometries
x0, y0 = torch.randn(32, 256, device=dev), torch.randn(32, 256, device=dev)
c_dyn, ak_dyn = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x * 2.0 + y, (x0, y0),
    device=dev, dynamic=True,
)
x1, y1 = torch.randn(64, 256, device=dev), torch.randn(64, 256, device=dev)
x2, y2 = torch.randn(128, 256, device=dev), torch.randn(128, 256, device=dev)
for _ in range(4):
    o1 = c_dyn(x1, y1)
    o2 = c_dyn(x2, y2)
torch.cuda.synchronize()
torch.testing.assert_close(o1, x1 * 2.0 + y1)
torch.testing.assert_close(o2, x2 * 2.0 + y2)
dh0, _, df0, dtbl = ak_dyn._fast_stats()
for _ in range(5):
    o1 = c_dyn(x1, y1)
    o2 = c_dyn(x2, y2)
torch.cuda.synchronize()
dh1, _, df1, _ = ak_dyn._fast_stats()
assert dtbl >= 2
assert dh1 - dh0 == 10 and df1 == df0

# 3. Baseline policy: fast path runs, updates launch_count & last, does NOT bump selection_hits
ak_vec.policy = "baseline"
sh0 = ak_vec.selection_hits
for _ in range(4):
    out_b = c_vec(a, b)
torch.cuda.synchronize()
torch.testing.assert_close(out_b, a + b, rtol=0, atol=0)
lc0 = ak_vec.last.kernel.launch_count
_, _, bfb0, btbl = ak_vec._fast_stats()
for _ in range(5):
    out_b = c_vec(a, b)
torch.cuda.synchronize()
_, _, bfb1, _ = ak_vec._fast_stats()
assert btbl >= 1 and bfb1 == bfb0
assert ak_vec.selection_hits == sh0, "baseline policy must not increment selection_hits"
assert ak_vec.last.kernel.launch_count - lc0 == 5

print(json.dumps({"ok": True, "vec_plan": ak_vec.last.plan.strategy}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_f01_signed_fp64_zero_canonical_bit_keys(tmp_path):
    """F01: +0.0 and -0.0 float64 operand scalars have distinct IEEE-754 bit
    patterns and must never alias in resolved native contracts."""
    code = """
import torch
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

dev = torch.device("cuda")
# IEEE-754: (-0.0) + (+0.0) == +0.0 (sign bit 0); (-0.0) + (-0.0) == -0.0 (sign bit 1)
x = torch.full((32, 256), -0.0, device=dev, dtype=torch.float32)

c_fn, ak = _compile_and_capture(
    torch, ci.compile_backend, lambda a, s: a + s, (x, 0.0), device=dev, dynamic=True
)
# Warm both +0.0 and -0.0 into fast contracts; synchronize after the initial
# pair so both metadata copy events retire before the promotion launches (even
# under heavy -n 4 GPU contention).
c_fn(x, 0.0)
c_fn(x, -0.0)
torch.cuda.synchronize()
for _ in range(2):
    op = c_fn(x, 0.0)
    on = c_fn(x, -0.0)
torch.cuda.synchronize()
assert (op.view(torch.int32) == 0).all().item()
assert (on.view(torch.int32) == -2147483648).all().item()

hits0, _, fb0, tbl = ak._fast_stats()
for _ in range(6):
    op = c_fn(x, 0.0)
    on = c_fn(x, -0.0)
torch.cuda.synchronize()
hits1, _, fb1, _ = ak._fast_stats()

assert tbl >= 2, f"expected distinct +0.0/-0.0 entries, got table_size={tbl}"
assert hits1 - hits0 == 12 and fb1 == fb0
assert (op.view(torch.int32) == 0).all().item(), "+0.0 sign bit corrupted"
assert (on.view(torch.int32) == -2147483648).all().item(), "-0.0 sign bit corrupted"

print(json.dumps({"ok": True, "tbl": tbl, "fast_hits": hits1 - hits0}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_differential_contract_parity_fast_vs_python(tmp_path):
    """Compare FAST_DISPATCH=1 vs FAST_DISPATCH=0 across all LaunchContractError
    categories, custom Tensor subclasses, external launch_check, size-1 stride
    wildcards, and periodic strided-view multi-output disjointness."""
    code = """
import torch
from cubecl_torch.runtime.launch import LaunchContractError
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

dev = torch.device("cuda")
a = torch.randn(32, 64, device=dev, dtype=torch.float32)
b = torch.randn(32, 64, device=dev, dtype=torch.float32)

# Single-output vector/pointwise kernel
c_add, ak = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x + y, (a, b), device=dev
)
for _ in range(4):
    _ = c_add(a, b)
torch.cuda.synchronize()
out = torch.empty_like(a)
for _ in range(3):
    ak((), a, b, out)
torch.cuda.synchronize()

lk = ak.last.kernel
from cubecl_torch.runtime import fast_dispatch as _fd
if _fd.AVAILABLE:
    assert ak._fast_stats()[3] >= 1

class SubTensor(torch.Tensor):
    pass

sub_a = a.as_subclass(SubTensor)
# Subclass must succeed via pre-submission fallback
out.zero_()
ak((), sub_a, b, out)
torch.cuda.synchronize()
torch.testing.assert_close(out, a + b)

def run_neg(fn):
    try:
        fn()
        return ("ok", None)
    except LaunchContractError as exc:
        return ("contract", exc.kind)
    except ValueError as exc:
        return ("value", str(exc)[:32])

# Storage too small for layout (strided view backed by truncated storage impossible
# directly, so use misaligned slice / wrong shape / wrong stride / device / dtype / alias)
misaligned = torch.empty(32 * 64 + 1, device=dev, dtype=torch.float32)[1:].view(32, 64)
neg = {
    "wrong_args": run_neg(lambda: ak((), a, b)),
    "wrong_scalars": run_neg(lambda: ak((1,), a, b, out)),
    "wrong_device": run_neg(lambda: ak((), a.cpu(), b, out)),
    "wrong_dtype": run_neg(lambda: ak((), a.half(), b, out)),
    "wrong_shape": run_neg(lambda: ak((), a[:16], b, out)),
    "wrong_stride": run_neg(lambda: ak((), a.t().contiguous().t(), b, out)),
    "alias_same": run_neg(lambda: ak((), a, b, a)),
    "alias_view": run_neg(lambda: ak((), a, b, a.view_as(out))),
    "misaligned": run_neg(lambda: ak((), misaligned, b, out)),
}

# Dynamic scalar domain errors (bool, negative positive-slot, overflow)
c_dyn, ak_dyn = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x + y, (a, b), device=dev, dynamic=True
)
for _ in range(4):
    _ = c_dyn(a, b)
torch.cuda.synchronize()
neg["bool_scalar"] = run_neg(lambda: ak_dyn((True, 64), a, b, out))
neg["neg_positive_scalar"] = run_neg(lambda: ak_dyn((-1, 64), a, b, out))
neg["overflow_scalar"] = run_neg(lambda: ak_dyn((1 << 70, 64), a, b, out))
neg["int64_min_scalar"] = run_neg(lambda: ak_dyn((-(1 << 63), 64), a, b, out))

# External custom launch_check must run on every call even after fast registration,
# including when invoked via AutotunedKernel (cross-instance bypass check).
seen = [0]
def custom_check(sc, ts):
    seen[0] += 1
    if seen[0] == 3:
        raise ValueError("custom check refused")

orig_hook = lk.launch_check
lk.launch_check = custom_check
try:
    lk((), a, b, out)
    ak((), a, b, out)
    try:
        ak((), a, b, out)
        ext_res = "missed"
    except ValueError as exc:
        ext_res = str(exc)
finally:
    lk.launch_check = orig_hook

# Periodic strided-view disjoint multi-output (cat along dim=-1)
c_cat, ak_cat = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: torch.cat([x + 1.0, y + 2.0], dim=-1), (a, b), device=dev
)
for _ in range(4):
    cat_out = c_cat(a, b)
torch.cuda.synchronize()
torch.testing.assert_close(cat_out, torch.cat([a + 1.0, b + 2.0], dim=-1))

# Size-1 stride wildcard check
s1_a = torch.randn(1, 64, device=dev)
s1_b = torch.randn(1, 64, device=dev)
c_s1, ak_s1 = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x + y, (s1_a, s1_b), device=dev
)
for _ in range(4):
    _ = c_s1(s1_a, s1_b)
torch.cuda.synchronize()
s1_wild = torch.empty_strided((1, 64), (999, 1), device=dev).copy_(s1_a)
s1_out = torch.empty_like(s1_a)
ak_s1((), s1_wild, s1_b, s1_out)
torch.cuda.synchronize()
torch.testing.assert_close(s1_out, s1_a + s1_b)

print(json.dumps({"neg": neg, "ext_res": ext_res, "seen": seen[0]}))
"""
    res_fast = run_python(code, tmp_path, env={"CUBECL_TORCH_FAST_DISPATCH": "1"})
    res_py = run_python(code, tmp_path, env={"CUBECL_TORCH_FAST_DISPATCH": "0"})
    assert res_fast == res_py, f"parity mismatch:\nfast={res_fast}\npy={res_py}"
    assert res_fast["neg"]["wrong_device"] == ["contract", "device"]
    assert res_fast["neg"]["wrong_dtype"] == ["contract", "dtype"]
    assert res_fast["neg"]["alias_same"] == ["contract", "alias"]
    assert res_fast["neg"]["bool_scalar"] == ["contract", "scalar"]
    assert res_fast["ext_res"] == "custom check refused"


def test_f02_generation_checked_pub_no_cycles_and_no_exec_retry(tmp_path):
    """F02: Stale-generation publication is rejected, zero Python reference cycles
    or caller tensor refs are retained, and post-submission EXEC_ERROR never retries."""
    code = """
import gc
import weakref
import torch
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

dev = torch.device("cuda")
a = torch.randn(64, 64, device=dev)
b = torch.randn(64, 64, device=dev)
c_fn, ak = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x + y, (a, b), device=dev
)
for _ in range(4):
    _ = c_fn(a, b)
torch.cuda.synchronize()
lk = ak.last.kernel

# 1. Zero caller tensor retention
ta, tb, to = torch.randn_like(a), torch.randn_like(b), torch.empty_like(a)
wra, wrb, wro = weakref.ref(ta), weakref.ref(tb), weakref.ref(to)
ak((), ta, tb, to)
lk((), ta, tb, to)
torch.cuda.synchronize()
del ta, tb, to
gc.collect()
assert wra() is None and wrb() is None and wro() is None, "caller tensor leaked!"

# 2. Generation-checked publication + direct FastDispatcher bogus-target safety
from cubecl_torch.runtime import _fast_dispatch as _raw_fd
raw_d = _raw_fd.FastDispatcher()
assert raw_d._fast_init(0, 3, 0, (), (), ()) is True
assert raw_d._fast_init(0, 3, 0, (), (), ()) is False  # single-init guard
old_ver = ak._selection_version
ak._on_selection_mutate()
assert ak._selection_version == old_ver + 1
assert ak._fast_stats()[3] == 0
packed = ()
entry = next(iter(lk._metadata_snap.values()))
built = lk._build_native_contract(packed, entry)
assert built is not None
(ln, specs, hval, s5ptr, grid, blk, sh, mt, rec) = built
# Bogus non-FastDispatcher target_kernel_obj must be safely rejected (no type confusion)
assert raw_d._fast_register_native(
    0, 1, ln, (), (16, 16, 16), specs, hval, s5ptr, grid, blk, sh, mt, rec, 1, object()
) is False
# Zero launch_fn_ptr must be rejected
assert raw_d._fast_register_native(
    0, 1, ln, (), (16, 16, 16), specs, hval, 0, grid, blk, sh, mt, rec, 1, None
) is False
published_stale = ak._fast_register_native(
    old_ver, 1, ln, (), (16, 16, 16), specs, hval, s5ptr, grid, blk, sh, mt, rec, 1, lk
)
assert published_stale is False, "stale-generation publication succeeded!"
assert ak._fast_stats()[3] == 0

# 3. Post-submission EXEC_ERROR (null handle -> cuda_ptx_launch returns -1) must
#    raise RuntimeError immediately with ZERO fallback retry to _call_slow.
cur_ver = ak._selection_version
ok_bad = ak._fast_register_native(
    cur_ver, 1, ln, (), (16, 16, 16), specs, 0, s5ptr, grid, blk, sh, mt, rec, 1, lk
)
assert ok_bad is True
fb_before = ak._fast_stats()[2]
out_err = torch.empty_like(a)
try:
    ak((), a, b, out_err)
    raise AssertionError("expected RuntimeError on null handle")
except RuntimeError as exc:
    assert "null kernel handle" in str(exc)
fb_after = ak._fast_stats()[2]
assert fb_after == fb_before, "post-submission execution error retried through Python!"
ak._on_selection_mutate()

# 4. Zero invisible C++ reference cycles on AutotunedKernel & LoadedKernel
import copy
from cubecl_torch.inductor import tuning as _tuning
from cubecl_torch.runtime.launch import LoadedKernel
sem = copy.deepcopy(ak.semantic)
ak2 = _tuning.AutotunedKernel(sem, dev, policy="baseline")
x2 = torch.randn_like(a)
y2 = torch.randn_like(b)
z2 = torch.empty_like(a)
ak2((), x2, y2, z2)
torch.cuda.synchronize()
ak2((), x2, y2, z2)
torch.cuda.synchronize()
assert ak2._fast_stats()[3] >= 1
lk2 = ak2.last.kernel
assert lk2._fast_stats()[3] >= 1
art = lk2.artifact
wr_ak2 = weakref.ref(ak2)
wr_lk2 = weakref.ref(lk2)
del ak2, lk2
gc.collect()
assert wr_ak2() is None and wr_lk2() is None, "AutotunedKernel/LoadedKernel leaked after gc.collect()!"

# Standalone LoadedKernel must be strictly acyclic (reaches refcount 0 with gc disabled)
lk_solo = LoadedKernel(art, dev)
lk_solo((), x2, y2, z2)
torch.cuda.synchronize()
lk_solo((), x2, y2, z2)
torch.cuda.synchronize()
assert lk_solo._fast_stats()[3] >= 1
wr_solo = weakref.ref(lk_solo)
gc.disable()
try:
    del lk_solo
    solo_dead = wr_solo() is None
finally:
    gc.enable()
assert solo_dead, "LoadedKernel has a reference cycle!"

print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_f04_prepared_batch_and_cross_device_restoration(tmp_path):
    """F04: LoadedKernel.prepared()/batch() works after fast activation, and
    calling-thread CUDA device is restored on success, fallback, and exec error."""
    code = """
import torch
from cubecl_torch.runtime.launch import LaunchContractError
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

n_devs = torch.cuda.device_count()
target_idx = 1 if n_devs >= 2 else 0
other_idx = 0 if target_idx == 1 else 0
target_dev = torch.device(f"cuda:{target_idx}")

torch.cuda.set_device(target_idx)
a = torch.randn(64, 128, device=target_dev)
b = torch.randn(64, 128, device=target_dev)
c_fn, ak = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x + y, (a, b), device=target_dev
)
for _ in range(4):
    _ = c_fn(a, b)
torch.cuda.synchronize()
out = torch.empty_like(a)
lk = ak.last.kernel
for _ in range(4):
    lk((), a, b, out)
torch.cuda.synchronize()
assert lk._fast_stats()[3] >= 1

# 1. LoadedKernel.prepared() + batch() after fast path is populated
out.zero_()
with lk.prepared((), a, b, out):
    assert lk._prepared is not None
    lk.batch(5)
torch.cuda.synchronize()
torch.testing.assert_close(out, a + b)
# Fast path must resume cleanly after exiting prepared()
lc0 = lk._fast_launch_count()
fb0 = lk._fast_stats()[2]
lk((), a, b, out)
torch.cuda.synchronize()
assert lk._fast_launch_count() == lc0 + 1 and lk._fast_stats()[2] == fb0

# 2. Cross-device calling-thread CUDA device restoration (success, fallback, exec error)
torch.cuda.set_device(other_idx)
# 2a. Fast-path success
out.zero_()
ak((), a, b, out)
assert torch.cuda.current_device() == other_idx, "device not restored on fast success"
torch.cuda.synchronize(target_dev)
torch.testing.assert_close(out, a + b)

# 2b. Pre-submission fallback (validation error)
try:
    ak((), a.cpu(), b, out)
    raise AssertionError("expected LaunchContractError")
except LaunchContractError:
    pass
assert torch.cuda.current_device() == other_idx, "device not restored on fallback"

# 2c. Post-submission execution error (null handle)
entry = next(iter(lk._metadata_snap.values()))
built = lk._build_native_contract((), entry)
(ln, specs, _h, s5ptr, grid, blk, sh, mt, rec) = built
ak._fast_register_native(
    ak._selection_version, 1, ln, (), (16, 16, 16), specs, 0, s5ptr, grid, blk, sh, mt, rec, 1, lk
)
try:
    ak((), a, b, out)
    raise AssertionError("expected RuntimeError")
except RuntimeError:
    pass
assert torch.cuda.current_device() == other_idx, "device not restored on exec error"

# 2d. Fresh thread with unbound CUDA context (tls_bound_device_mask == 0):
# re-register valid contract first, then enter fast path directly on brand-new thread!
ak._on_selection_mutate()
for _ in range(4):
    ak((), a, b, out)
torch.cuda.synchronize(target_dev)
assert ak._fast_stats()[3] >= 1
import threading
fresh_err = []
def fresh_thread_fn():
    try:
        out_f = torch.empty_like(a)
        # Brand-new thread enters fast path directly without prior set_device on target_idx
        out_f.zero_()
        fb0 = ak._fast_stats()[2]
        ak((), a, b, out_f)
        assert ak._fast_stats()[2] == fb0, "fresh thread missed fast path"
        torch.cuda.synchronize(target_dev)
        torch.testing.assert_close(out_f, a + b)
    except Exception as exc:
        fresh_err.append(repr(exc))
th = threading.Thread(target=fresh_thread_fn)
th.start()
th.join()
assert not fresh_err, f"fresh thread failed: {fresh_err}"

print(json.dumps({"ok": True, "n_devs": n_devs, "target_idx": target_idx, "other_idx": other_idx}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_metadata_eviction_tracing_capture_and_4thread_stress(tmp_path):
    """Verify metadata eviction safety, tracing toggle parity, CUDA graph capture
    + replay, and 4-thread GIL-off concurrent launch + invalidation stress."""
    code = """
import threading
import torch
from cubecl_torch.runtime import fast_dispatch, trace
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

dev = torch.device("cuda")
a = torch.randn(128, 256, device=dev)
b = torch.randn(128, 256, device=dev)
c_fn, ak = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x + y, (a, b), device=dev
)
for _ in range(4):
    _ = c_fn(a, b)
torch.cuda.synchronize()
lk = ak.last.kernel
out = torch.empty_like(a)
for _ in range(3):
    ak((), a, b, out)
torch.cuda.synchronize()
assert ak._fast_stats()[3] >= 1

# 1. Metadata cache eviction safety under side-stream allocator pressure
lk._metadata.clear()
lk._metadata_order.clear()
lk._metadata_snap = {}
side = torch.cuda.Stream(device=dev)
with torch.cuda.stream(side):
    out.zero_()
    ak((), a, b, out)
    # Allocate churn on default stream to pressure allocator
_churn = [torch.empty(1024 * 1024, device=dev) for _ in range(8)]
del _churn
side.synchronize()
torch.testing.assert_close(out, a + b)

# 2. Tracing scope forces pre-submission fallback and records events, then resumes
trace.EVENTS.clear()
assert fast_dispatch.tracing_active() == 0
with trace.scoped(True):
    assert fast_dispatch.tracing_active() >= 1
    ak((), a, b, out)
torch.cuda.synchronize()
assert fast_dispatch.tracing_active() == 0
ev_types = {e.get("event") for e in trace.EVENTS}
assert "selection_hit" in ev_types and "launch" in ev_types
hits0 = ak._fast_stats()[0]
fb0 = ak._fast_stats()[2]
ak((), a, b, out)
torch.cuda.synchronize()
assert ak._fast_stats()[0] == hits0 + 1 and ak._fast_stats()[2] == fb0

# 3. CUDA graph capture + replay through fast-dispatched AutotunedKernel
ga, gb, go = torch.randn_like(a), torch.randn_like(b), torch.empty_like(a)
s_cap = torch.cuda.Stream(device=dev)
with torch.cuda.stream(s_cap):
    ak((), ga, gb, go)
s_cap.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=s_cap):
    ak((), ga, gb, go)
ga.fill_(2.5)
gb.fill_(4.25)
g.replay()
torch.cuda.synchronize()
torch.testing.assert_close(go, ga + gb)

# 4. 4-thread GIL-off concurrent launch + concurrent invalidation stress
errors = []
stop = threading.Event()
barrier = threading.Barrier(5)

def launcher(tid):
    try:
        st = torch.cuda.Stream(device=dev)
        la = torch.randn(128, 256, device=dev)
        lb = torch.randn(128, 256, device=dev)
        lo = torch.empty_like(la)
        barrier.wait()
        with torch.cuda.stream(st):
            for _ in range(120):
                ak((), la, lb, lo)
        st.synchronize()
        torch.testing.assert_close(lo, la + lb)
    except Exception as exc:
        errors.append((tid, repr(exc)))

def invalidator():
    try:
        barrier.wait()
        entry = next(iter(lk._metadata_snap.values()), None)
        built = lk._build_native_contract((), entry) if entry is not None else None
        for _ in range(15):
            if stop.is_set():
                break
            stale_v = ak._selection_version
            ak._on_selection_mutate()
            if built is not None:
                (ln, specs, hval, s5ptr, grid, blk, sh, mt, rec) = built
                ok_stale = ak._fast_register_native(
                    stale_v, 1, ln, (), (16, 16, 16), specs, hval, s5ptr, grid, blk, sh, mt, rec, 1, lk
                )
                assert ok_stale is False, "stale version published concurrently!"
    except Exception as exc:
        errors.append(("inv", repr(exc)))

workers = [threading.Thread(target=launcher, args=(i,)) for i in range(4)]
inv = threading.Thread(target=invalidator)
for t in workers:
    t.start()
inv.start()
for t in workers:
    t.join()
stop.set()
inv.join()
assert not errors, f"concurrent errors: {errors}"
assert not sys._is_gil_enabled()

print(json.dumps({"ok": True, "gil": sys._is_gil_enabled()}))
"""
    res = run_python(code, tmp_path)
    assert res == {"ok": True, "gil": False}


def test_optin_record_stream_on_fast_path(tmp_path):
    """Opt-in CUBECL_RECORD_STREAM=1 records caller tensors on the fast path."""
    code = """
import torch
from cubecl_torch.runtime import launch
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

assert launch.RECORD_STREAM is True
dev = torch.device("cuda")
a = torch.randn(512, 512, device=dev)
b = torch.randn(512, 512, device=dev)
c_fn, ak = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x + y, (a, b), device=dev
)
for _ in range(4):
    _ = c_fn(a, b)
torch.cuda.synchronize()
out = torch.empty_like(a)
for _ in range(3):
    ak((), a, b, out)
torch.cuda.synchronize()
assert ak._fast_stats()[3] >= 1

side = torch.cuda.Stream(device=dev)
tmp_a = torch.full((512, 512), 1.5, device=dev)
tmp_b = torch.full((512, 512), 2.25, device=dev)
expected = tmp_a + tmp_b
with torch.cuda.stream(side):
    # Delay side stream slightly, launch fast path, drop tmp_a/tmp_b without caller record_stream
    _ = torch.mm(torch.randn(512, 512, device=dev), torch.randn(512, 512, device=dev))
    ak((), tmp_a, tmp_b, out)
del tmp_a, tmp_b
# Aggressive default-stream reuse pressure
for _ in range(16):
    z = torch.empty((512, 512), device=dev)
    z.fill_(999.0)
    del z
side.synchronize()
torch.testing.assert_close(out, expected)
print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path, env={"CUBECL_RECORD_STREAM": "1"})
    assert res == {"ok": True}


# ---------------------------------------------------------------------------
# Checkpoint 2: Bridged, Fused, Composed Reductions, ScanKernel, and SortKernel
# ---------------------------------------------------------------------------


def test_bridged_fused_composed_fast_hits_and_operand_scalars(tmp_path):
    """Checkpoint 2: BridgedKernel, FusedKernel, and ComposedKernel (static,
    repeated dynamic, and changing float64 operand scalars including +0.0/-0.0)
    hit C++ fast dispatch with exact bridge.launch_count(), zero table growth on
    operand scalar variation, prepared()/batch() parity, and zero ref leaks."""
    code = """
import gc
import weakref
import torch
from cubecl_torch.inductor import bridged
from cubecl_torch.runtime import bridge
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

dev = torch.device("cuda")

# 1. BridgedKernel (row_sum) via AutotunedKernel & direct bk + prepared()/batch()
x_sum = torch.randn((32, 1024), device=dev, dtype=torch.float32)
c_sum, ak_sum = _compile_and_capture(
    torch, ci.compile_backend, lambda a: a.sum(dim=-1), (x_sum,), device=dev
)
for _ in range(4):
    o_sum = c_sum(x_sum)
torch.cuda.synchronize()
torch.testing.assert_close(o_sum, x_sum.sum(dim=-1), rtol=1e-4, atol=1e-4)
bk = ak_sum.last.kernel
assert type(bk) is bridged.BridgedKernel, type(bk)
assert ak_sum._fast_stats()[3] >= 1 and bk._fast_stats()[3] >= 1

sh0, _, fb0, _ = ak_sum._fast_stats()
lc0 = bk.launch_count
bc0 = bridge.launch_count()
for _ in range(8):
    o_sum = c_sum(x_sum)
torch.cuda.synchronize()
sh1, _, fb1, _ = ak_sum._fast_stats()
assert sh1 - sh0 == 8 and fb1 == fb0
assert bk.launch_count - lc0 == 8
assert bridge.launch_count() - bc0 == 8
torch.testing.assert_close(o_sum, x_sum.sum(dim=-1), rtol=1e-4, atol=1e-4)

# F04: BridgedKernel.prepared()/batch() after fast activation, then resume fast path
y_sum = torch.empty((32,), device=dev, dtype=torch.float32)
with bk.prepared((), x_sum, y_sum):
    assert bk._prepared is not None
    bk.batch(4)
torch.cuda.synchronize()
torch.testing.assert_close(y_sum, x_sum.sum(dim=-1), rtol=1e-4, atol=1e-4)
bk_lc0 = bk._fast_launch_count()
bk_fb0 = bk._fast_stats()[2]
bk((), x_sum, y_sum)
torch.cuda.synchronize()
assert bk._fast_launch_count() == bk_lc0 + 1 and bk._fast_stats()[2] == bk_fb0

# 2. FusedKernel (strided column reduction: dim=0)
x_col = torch.randn((128, 64), device=dev, dtype=torch.float32)
c_col, ak_col = _compile_and_capture(
    torch, ci.compile_backend, lambda a: (a * a).sum(dim=0) + 1.0, (x_col,), device=dev
)
for _ in range(4):
    o_col = c_col(x_col)
torch.cuda.synchronize()
fk = ak_col.last.kernel
assert type(fk) is bridged.FusedKernel, type(fk)
assert ak_col._fast_stats()[3] >= 1
fsh0, _, ffb0, _ = ak_col._fast_stats()
fbc0 = bridge.launch_count()
for _ in range(6):
    o_col = c_col(x_col)
torch.cuda.synchronize()
fsh1, _, ffb1, _ = ak_col._fast_stats()
assert fsh1 - fsh0 == 6 and ffb1 == ffb0
assert bridge.launch_count() - fbc0 == 6
torch.testing.assert_close(o_col, (x_col * x_col).sum(dim=0) + 1.0, rtol=1e-4, atol=1e-4)

# 3. ComposedKernel (softmax static + ln_welford dynamic repeated + operand scalar)
x_sm = torch.randn((32, 512), device=dev, dtype=torch.float32)
c_sm, ak_sm = _compile_and_capture(
    torch, ci.compile_backend, lambda a: torch.softmax(a, dim=-1), (x_sm,), device=dev
)
for _ in range(4):
    o_sm = c_sm(x_sm)
torch.cuda.synchronize()
assert isinstance(ak_sm.last.kernel, bridged.ComposedKernel)
ssh0, _, sfb0, stbl = ak_sm._fast_stats()
assert stbl >= 1
for _ in range(6):
    o_sm = c_sm(x_sm)
torch.cuda.synchronize()
ssh1, _, sfb1, _ = ak_sm._fast_stats()
assert ssh1 - ssh0 == 6 and sfb1 == sfb0
torch.testing.assert_close(o_sm, torch.softmax(x_sm, dim=-1), rtol=1e-4, atol=1e-5)

# Dynamic repeated LayerNorm across two shapes M=32, M=64
w = torch.randn((512,), device=dev, dtype=torch.float32)
b = torch.randn((512,), device=dev, dtype=torch.float32)
def ln_fn(inp, weight, bias):
    return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)
c_ln, ak_ln = _compile_and_capture(
    torch, ci.compile_backend, ln_fn, (x_sm, w, b), device=dev, dynamic_dims=((0, 0),)
)
x_ln2 = torch.randn((64, 512), device=dev, dtype=torch.float32)
for _ in range(4):
    o_ln1 = c_ln(x_sm, w, b)
    o_ln2 = c_ln(x_ln2, w, b)
torch.cuda.synchronize()
assert isinstance(ak_ln.last.kernel, bridged.ComposedKernel)
lsh0, _, lfb0, ltbl = ak_ln._fast_stats()
assert ltbl >= 2
for _ in range(5):
    o_ln1 = c_ln(x_sm, w, b)
    o_ln2 = c_ln(x_ln2, w, b)
torch.cuda.synchronize()
lsh1, _, lfb1, _ = ak_ln._fast_stats()
assert lsh1 - lsh0 == 10 and lfb1 == lfb0
torch.testing.assert_close(o_ln1, ln_fn(x_sm, w, b), rtol=2e-4, atol=2e-4)
torch.testing.assert_close(o_ln2, ln_fn(x_ln2, w, b), rtol=2e-4, atol=2e-4)

# Changing ordinary float64 operand scalar on ComposedKernel hits SAME fast contract
# with ZERO table growth and forwards exact live scalar bits (+0.0/-0.0/etc.)
torch._dynamo.config.specialize_float = False
def scaled_center(inp, alpha: float):
    return (inp - inp.mean(dim=-1, keepdim=True)) * alpha
x_sc = torch.randn((16, 256), device=dev, dtype=torch.float32)
c_sc, ak_sc = _compile_and_capture(
    torch, ci.compile_backend, scaled_center, (x_sc, 1.5), device=dev, dynamic=True
)
for _ in range(4):
    _ = c_sc(x_sc, 1.5)
torch.cuda.synchronize()
ck_sc = ak_sc.last.kernel
assert isinstance(ck_sc, bridged.ComposedKernel)
sc_sh0, _, sc_fb0, sc_tbl0 = ak_sc._fast_stats()
assert sc_tbl0 >= 1
for alpha in (0.5, -2.0, 3.25, 0.0, -0.0, 7.5):
    got = c_sc(x_sc, alpha)
    torch.cuda.synchronize()
    torch.testing.assert_close(got, scaled_center(x_sc, alpha), rtol=1e-4, atol=1e-5)
sc_sh1, _, sc_fb1, sc_tbl1 = ak_sc._fast_stats()
assert sc_sh1 - sc_sh0 == 6, f"operand scalar missed fast path: {sc_sh1 - sc_sh0}"
assert sc_fb1 == sc_fb0, f"unexpected fallback on operand scalar: {sc_fb1 - sc_fb0}"
assert sc_tbl1 == sc_tbl0, f"table grew on operand scalar: {sc_tbl0} -> {sc_tbl1}"

# Zero caller-tensor retention & zero ref-cycle leak on bridged kernels
tx = torch.randn_like(x_sum)
ty = torch.empty((32,), device=dev, dtype=torch.float32)
wrx, wry = weakref.ref(tx), weakref.ref(ty)
ak_sum((), tx, ty)
torch.cuda.synchronize()
del tx, ty
gc.collect()
assert wrx() is None and wry() is None, "bridged caller tensor leaked!"

print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_scan_and_sort_fast_hits_splitscan_fallback_and_parity(tmp_path):
    """Checkpoint 2: BridgedScanKernel (SingleCube fast hit + SplitScan ws_words>0
    conservative F03 Python fallback) and BridgedSortKernel (static & dynamic fast
    hits), plus differential contract parity (FAST_DISPATCH=1 vs 0)."""
    code = """
import torch
from cubecl_torch.inductor import bridged, tuning
from cubecl_torch.runtime import bridge, fast_dispatch

dev = torch.device("cuda")

def capture_scan_or_sort(fn, args, dynamic=False):
    torch._dynamo.reset()
    before = set(tuning.CACHE.keys())
    backend = ci.configure_backend(fallback="graceful")
    compiled = torch.compile(fn, backend=backend, dynamic=dynamic)
    out = compiled(*args)
    torch.cuda.synchronize()
    new_ks = [
        tuning.CACHE[k]
        for k in tuning.CACHE
        if k not in before and isinstance(tuning.CACHE[k], (bridged.BridgedScanKernel, bridged.BridgedSortKernel))
    ]
    assert len(new_ks) == 1, f"expected 1 scan/sort kernel, got {len(new_ks)}"
    return compiled, new_ks[0], out

# 1. SingleCube BridgedScanKernel (ws_words == 0 -> fast dispatch)
x_sc = torch.randn((16, 256), device=dev, dtype=torch.float32)
c_scan, sk, o_sc = capture_scan_or_sort(lambda t: t.cumsum(dim=-1), (x_sc,))
torch.testing.assert_close(o_sc, x_sc.cumsum(dim=-1), rtol=1e-4, atol=1e-4)
for _ in range(3):
    o_sc = c_scan(x_sc)
torch.cuda.synchronize()
if fast_dispatch.AVAILABLE:
    _, slc0, sfb0, stbl = sk._fast_stats()
    assert stbl >= 1, f"SingleCube scan did not register fast contract: {sk._fast_stats()}"
    bc0 = bridge.launch_count()
    for _ in range(6):
        o_sc = c_scan(x_sc)
    torch.cuda.synchronize()
    _, slc1, sfb1, _ = sk._fast_stats()
    assert slc1 - slc0 == 6 and sfb1 == sfb0
    assert bridge.launch_count() - bc0 == 6
    torch.testing.assert_close(o_sc, x_sc.cumsum(dim=-1), rtol=1e-4, atol=1e-4)

# 2. SplitScan (M=65536 -> ws_words > 0 -> F03 conservative Python fallback)
x_big = torch.randn((65536,), device=dev, dtype=torch.float32) * 0.01
c_split, sk_split, o_big = capture_scan_or_sort(lambda t: t.cumsum(dim=0), (x_big,))
torch.testing.assert_close(o_big, x_big.cumsum(dim=0), rtol=1e-3, atol=1e-3)
ws_vals = [v[1] for v in sk_split._prepared_handles._snap.values()]
assert any(w > 0 for w in ws_vals), f"expected SplitScan ws_words > 0, got {ws_vals}"
for _ in range(3):
    o_big = c_split(x_big)
torch.cuda.synchronize()
assert sk_split._fast_stats()[3] == 0, "SplitScan (ws_words>0) must stay on Python fallback (F03)"
torch.testing.assert_close(o_big, x_big.cumsum(dim=0), rtol=1e-3, atol=1e-3)

# 3. BridgedSortKernel (static & dynamic repeated fast hits)
x_sort = torch.randn((16, 128), device=dev, dtype=torch.float32)
c_sort, sort_k, o_sort = capture_scan_or_sort(lambda t: torch.sort(t, dim=-1).values, (x_sort,))
torch.testing.assert_close(o_sort, torch.sort(x_sort, dim=-1).values, rtol=0, atol=0)
for _ in range(3):
    o_sort = c_sort(x_sort)
torch.cuda.synchronize()
if fast_dispatch.AVAILABLE:
    _, klc0, kfb0, ktbl = sort_k._fast_stats()
    assert ktbl >= 1, f"BridgedSortKernel did not register fast contract: {sort_k._fast_stats()}"
    bc0 = bridge.launch_count()
    for _ in range(6):
        o_sort = c_sort(x_sort)
    torch.cuda.synchronize()
    _, klc1, kfb1, _ = sort_k._fast_stats()
    assert klc1 - klc0 == 6 and kfb1 == kfb0
    assert bridge.launch_count() - bc0 == 6
    torch.testing.assert_close(o_sort, torch.sort(x_sort, dim=-1).values, rtol=0, atol=0)

# Dynamic repeated BridgedSortKernel across two dynamic shapes
x_sd1 = torch.randn((16, 100), device=dev, dtype=torch.float32)
torch._dynamo.mark_dynamic(x_sd1, 0)
torch._dynamo.mark_dynamic(x_sd1, 1, min=2, max=512)
x_sd2 = torch.randn((32, 200), device=dev, dtype=torch.float32)
c_sort_dyn, sort_dyn_k, o_sd1 = capture_scan_or_sort(
    lambda t: torch.sort(t, dim=-1).values, (x_sd1,)
)
torch.testing.assert_close(o_sd1, torch.sort(x_sd1, dim=-1).values, rtol=0, atol=0)
for _ in range(3):
    o_sd1 = c_sort_dyn(x_sd1)
    o_sd2 = c_sort_dyn(x_sd2)
torch.cuda.synchronize()
if fast_dispatch.AVAILABLE:
    _, dlc0, dfb0, dtbl = sort_dyn_k._fast_stats()
    assert dtbl >= 2, f"dynamic sort expected >=2 contracts, got {sort_dyn_k._fast_stats()}"
    for _ in range(4):
        o_sd1 = c_sort_dyn(x_sd1)
        o_sd2 = c_sort_dyn(x_sd2)
    torch.cuda.synchronize()
    _, dlc1, dfb1, _ = sort_dyn_k._fast_stats()
    assert dlc1 - dlc0 == 8 and dfb1 == dfb0
    torch.testing.assert_close(o_sd1, torch.sort(x_sd1, dim=-1).values, rtol=0, atol=0)
    torch.testing.assert_close(o_sd2, torch.sort(x_sd2, dim=-1).values, rtol=0, atol=0)

# 4. Differential contract parity for scan and sort negative inputs
def run_neg(fn):
    try:
        fn()
        return ("ok", None)
    except ValueError as exc:
        return ("value", type(exc).__name__)

out_sc = torch.empty_like(x_sc)
out_so = torch.empty_like(x_sort)
neg = {
    "scan_wrong_bufs": run_neg(lambda: sk((), x_sc)),
    "scan_wrong_scalars": run_neg(lambda: sk((1,), x_sc, out_sc)),
    "scan_wrong_device": run_neg(lambda: sk((), x_sc.cpu(), out_sc)),
    "scan_wrong_dtype": run_neg(lambda: sk((), x_sc.half(), out_sc)),
    "scan_wrong_shape": run_neg(lambda: sk((), x_sc[:4], out_sc)),
    "scan_wrong_stride": run_neg(lambda: sk((), x_sc.t().contiguous().t(), out_sc)),
    "scan_alias": run_neg(lambda: sk((), x_sc, x_sc)),
    "sort_wrong_bufs": run_neg(lambda: sort_k((), x_sort)),
    "sort_wrong_device": run_neg(lambda: sort_k((), x_sort.cpu(), out_so)),
    "sort_wrong_dtype": run_neg(lambda: sort_k((), x_sort.half(), out_so)),
    "sort_wrong_shape": run_neg(lambda: sort_k((), x_sort[:4], out_so)),
    "sort_alias": run_neg(lambda: sort_k((), x_sort, x_sort)),
}
print(json.dumps({"neg": neg}))
"""
    res_fast = run_python(code, tmp_path, env={"CUBECL_TORCH_FAST_DISPATCH": "1"})
    res_py = run_python(code, tmp_path, env={"CUBECL_TORCH_FAST_DISPATCH": "0"})
    assert res_fast == res_py, (
        f"scan/sort parity mismatch:\nfast={res_fast}\npy={res_py}"
    )
    assert all(v[0] == "value" for v in res_fast["neg"].values()), res_fast["neg"]


def test_bridged_differential_contract_parity_and_cross_device(tmp_path):
    """Differential contract parity (FAST_DISPATCH=1 vs 0) for BridgedKernel
    and ComposedKernel (including 16B misalignment, aliasing, custom subclass,
    and external launch_check via AutotunedKernel), plus F04 cross-device
    calling-thread CUDA device restoration."""
    code = """
import torch
from cubecl_torch.runtime.launch import LaunchContractError
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

n_devs = torch.cuda.device_count()
target_idx = 1 if n_devs >= 2 else 0
other_idx = 0 if target_idx == 1 else 0
target_dev = torch.device(f"cuda:{target_idx}")
torch.cuda.set_device(target_idx)

x = torch.randn((32, 256), device=target_dev, dtype=torch.float32)
c_sum, ak_sum = _compile_and_capture(
    torch, ci.compile_backend, lambda a: a.sum(dim=-1), (x,), device=target_dev
)
for _ in range(4):
    _ = c_sum(x)
torch.cuda.synchronize()
bk = ak_sum.last.kernel
y = torch.empty((32,), device=target_dev, dtype=torch.float32)
for _ in range(3):
    ak_sum((), x, y)
torch.cuda.synchronize()

class SubTensor(torch.Tensor):
    pass

# Subclass must succeed cleanly via pre-submission fallback
y.zero_()
ak_sum((), x.as_subclass(SubTensor), y)
torch.cuda.synchronize()
torch.testing.assert_close(y, x.sum(dim=-1), rtol=1e-4, atol=1e-4)

def run_neg(fn):
    try:
        fn()
        return ("ok", None)
    except LaunchContractError as exc:
        return ("contract", exc.kind)
    except ValueError as exc:
        return ("value", type(exc).__name__)

misaligned_x = torch.empty(32 * 256 + 1, device=target_dev, dtype=torch.float32)[1:].view(32, 256)
misaligned_y = torch.empty(33, device=target_dev, dtype=torch.float32)[1:]
neg = {
    "wrong_device": run_neg(lambda: ak_sum((), x.cpu(), y)),
    "wrong_dtype": run_neg(lambda: ak_sum((), x.half(), y)),
    "wrong_shape": run_neg(lambda: ak_sum((), x[:16], y)),
    "wrong_stride": run_neg(lambda: ak_sum((), x.t().contiguous().t(), y)),
    "alias_in_out": run_neg(lambda: ak_sum((), x, x.view(-1)[:32])),
    "bk_misaligned_in": run_neg(lambda: bk((), misaligned_x, y)),
    "bk_misaligned_out": run_neg(lambda: bk((), x, misaligned_y)),
}

# External launch_check on BridgedKernel must immediately bypass AutotunedKernel fast path
seen = [0]
def ext_hook(sc, ts):
    seen[0] += 1
    if seen[0] == 2:
        raise ValueError("bridged hook refused")
bk.launch_check = ext_hook
try:
    ak_sum((), x, y)
    try:
        ak_sum((), x, y)
        hook_res = "missed"
    except ValueError as exc:
        hook_res = str(exc)
finally:
    bk.launch_check = None

# ComposedKernel (softmax) differential contract parity
c_sm, ak_sm = _compile_and_capture(
    torch, ci.compile_backend, lambda a: torch.softmax(a, dim=-1), (x,), device=target_dev
)
for _ in range(4):
    _ = c_sm(x)
torch.cuda.synchronize()
y_sm = torch.empty_like(x)
for _ in range(3):
    ak_sm((), x, y_sm)
torch.cuda.synchronize()
neg["sm_wrong_device"] = run_neg(lambda: ak_sm((), x.cpu(), y_sm))
neg["sm_wrong_dtype"] = run_neg(lambda: ak_sm((), x.half(), y_sm))
neg["sm_wrong_shape"] = run_neg(lambda: ak_sm((), x[:16], y_sm))
neg["sm_alias_in_out"] = run_neg(lambda: ak_sm((), x, x))

# Re-warm fast path and verify F04 cross-device calling-thread CUDA device restoration
for _ in range(3):
    ak_sum((), x, y)
    ak_sm((), x, y_sm)
torch.cuda.synchronize(target_dev)
torch.cuda.set_device(other_idx)
y.zero_()
y_sm.zero_()
ak_sum((), x, y)
assert torch.cuda.current_device() == other_idx, "device not restored on bridged fast hit"
ak_sm((), x, y_sm)
assert torch.cuda.current_device() == other_idx, "device not restored on composed fast hit"
torch.cuda.synchronize(target_dev)
torch.testing.assert_close(y, x.sum(dim=-1), rtol=1e-4, atol=1e-4)
torch.testing.assert_close(y_sm, torch.softmax(x, dim=-1), rtol=1e-4, atol=1e-5)

try:
    ak_sum((), x.cpu(), y)
except LaunchContractError:
    pass
assert torch.cuda.current_device() == other_idx, "device not restored on bridged fallback"

# F04 cross-device calling-thread CUDA device restoration on non-stale BridgeError
from cubecl_torch.runtime import bridge as _bridge
from cubecl_torch.runtime import fast_dispatch as _fd
if _fd.AVAILABLE:
    ptrs = (x.data_ptr(), y.data_ptr())
    span_bytes = (x.numel() * 4, y.numel() * 4)
    built = bk._build_bridged_fast_contract((), (x, y), ptrs, span_bytes)
    assert built is not None
    (ln, specs, hid, lptr, eptr, ecls, lidx, _lspans, psc, rec) = built
    ak_sum._fast_register_bridged(
        ak_sum._selection_version, ak_sum._winner_id(ak_sum.last),
        ln, (), (16, 16), specs, hid, lptr, eptr, ecls, lidx, (0, 0), psc, rec, 1, bk
    )
    torch.cuda.set_device(other_idx)
    try:
        ak_sum((), x, y)
        raise AssertionError("expected BridgeError on cross-device non-stale failure")
    except _bridge.BridgeError:
        pass
    assert torch.cuda.current_device() == other_idx, "device not restored on BridgeError"

print(json.dumps({"neg": neg, "hook_res": hook_res, "seen": seen[0]}))
"""
    res_fast = run_python(code, tmp_path, env={"CUBECL_TORCH_FAST_DISPATCH": "1"})
    res_py = run_python(code, tmp_path, env={"CUBECL_TORCH_FAST_DISPATCH": "0"})
    assert res_fast == res_py, f"bridged parity mismatch:\nfast={res_fast}\npy={res_py}"
    assert res_fast["neg"]["bk_misaligned_in"] == ["contract", "layout"]
    assert res_fast["neg"]["bk_misaligned_out"] == ["contract", "layout"]
    assert res_fast["hook_res"] == "bridged hook refused"


def test_bridged_stale_handle_recovery_and_non_stale_no_retry(tmp_path):
    """Pre-enqueue STALE_HANDLE_ERROR (bridge.release_prepared) evicts and
    re-prepares exactly once with zero duplicate submission across BridgedKernel,
    FusedKernel, ComposedKernel, BridgedScanKernel, and BridgedSortKernel.
    Non-stale BridgeError (rc == 1) raises immediately with zero retry."""
    code = """
import torch
from cubecl_torch.inductor import bridged, tuning
from cubecl_torch.runtime import bridge
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

dev = torch.device("cuda")
dev_idx = torch.cuda.current_device()

# 1. BridgedKernel stale-handle recovery via AutotunedKernel
x_sum = torch.randn((32, 1024), device=dev, dtype=torch.float32)
c_sum, ak_sum = _compile_and_capture(
    torch, ci.compile_backend, lambda a: a.sum(dim=-1), (x_sum,), device=dev
)
for _ in range(4):
    _ = c_sum(x_sum)
torch.cuda.synchronize()
bk = ak_sum.last.kernel
assert ak_sum._fast_stats()[3] >= 1 and bk._fast_stats()[3] >= 1
pkey, (old_hid, _) = next(iter(bk._prepared_handles._snap.items()))
bridge.release_prepared(dev_idx, old_hid)
bc0 = bridge.launch_count()
got = c_sum(x_sum)
torch.cuda.synchronize()
assert bridge.launch_count() - bc0 == 1, "stale recovery must launch exactly once"
torch.testing.assert_close(got, x_sum.sum(dim=-1), rtol=1e-4, atol=1e-4)
new_hid = bk._prepared_handles.get(pkey)[0]
assert new_hid > old_hid
# Next call must hit NEW handle on C++ fast path with zero fallback
sh0, _, fb0, _ = ak_sum._fast_stats()
got2 = c_sum(x_sum)
torch.cuda.synchronize()
sh1, _, fb1, _ = ak_sum._fast_stats()
assert sh1 - sh0 == 1 and fb1 == fb0
torch.testing.assert_close(got2, x_sum.sum(dim=-1), rtol=1e-4, atol=1e-4)

# 1b. FusedKernel stale-handle recovery via AutotunedKernel
x_col = torch.randn((128, 64), device=dev, dtype=torch.float32)
c_col, ak_col = _compile_and_capture(
    torch, ci.compile_backend, lambda a: (a * a).sum(dim=0) + 1.0, (x_col,), device=dev
)
for _ in range(4):
    _ = c_col(x_col)
torch.cuda.synchronize()
fk = ak_col.last.kernel
assert type(fk) is bridged.FusedKernel, type(fk)
assert ak_col._fast_stats()[3] >= 1 and fk._fast_stats()[3] >= 1
fkey, (old_fhid, _) = next(iter(fk._prepared_handles._snap.items()))
bridge.release_prepared(dev_idx, old_fhid)
bc0 = bridge.launch_count()
got_col = c_col(x_col)
torch.cuda.synchronize()
assert bridge.launch_count() - bc0 == 1
torch.testing.assert_close(got_col, (x_col * x_col).sum(dim=0) + 1.0, rtol=1e-4, atol=1e-4)
assert fk._prepared_handles.get(fkey)[0] > old_fhid
fsh0, _, ffb0, _ = ak_col._fast_stats()
got_col2 = c_col(x_col)
torch.cuda.synchronize()
fsh1, _, ffb1, _ = ak_col._fast_stats()
assert fsh1 - fsh0 == 1 and ffb1 == ffb0
torch.testing.assert_close(got_col2, (x_col * x_col).sum(dim=0) + 1.0, rtol=1e-4, atol=1e-4)

# 2. ComposedKernel stale-handle recovery via AutotunedKernel
x_sm = torch.randn((32, 512), device=dev, dtype=torch.float32)
c_sm, ak_sm = _compile_and_capture(
    torch, ci.compile_backend, lambda a: torch.softmax(a, dim=-1), (x_sm,), device=dev
)
for _ in range(4):
    _ = c_sm(x_sm)
torch.cuda.synchronize()
ck = ak_sm.last.kernel
ckey, (old_chid, _) = next(iter(ck._prepared_handles._snap.items()))
bridge.release_prepared(dev_idx, old_chid)
bc0 = bridge.launch_count()
got_sm = c_sm(x_sm)
torch.cuda.synchronize()
assert bridge.launch_count() - bc0 == 1
torch.testing.assert_close(got_sm, torch.softmax(x_sm, dim=-1), rtol=1e-4, atol=1e-5)
assert ck._prepared_handles.get(ckey)[0] > old_chid
csh0, _, cfb0, _ = ak_sm._fast_stats()
got_sm2 = c_sm(x_sm)
torch.cuda.synchronize()
csh1, _, cfb1, _ = ak_sm._fast_stats()
assert csh1 - csh0 == 1 and cfb1 == cfb0

# 3. BridgedScanKernel & BridgedSortKernel stale-handle recovery
def cap_ss(fn, arg):
    torch._dynamo.reset()
    before = set(tuning.CACHE.keys())
    compiled = torch.compile(fn, backend=ci.configure_backend(fallback="graceful"))
    for _ in range(4):
        out = compiled(arg)
    torch.cuda.synchronize()
    k = next(
        tuning.CACHE[key]
        for key in tuning.CACHE
        if key not in before and isinstance(tuning.CACHE[key], (bridged.BridgedScanKernel, bridged.BridgedSortKernel))
    )
    return compiled, k

c_scan, sk = cap_ss(lambda t: t.cumsum(dim=-1), torch.randn((16, 256), device=dev))
skey, (old_shid, _) = next(iter(sk._prepared_handles._snap.items()))
bridge.release_prepared(dev_idx, old_shid)
x_s2 = torch.randn((16, 256), device=dev)
bc0 = bridge.launch_count()
got_sc = c_scan(x_s2)
torch.cuda.synchronize()
assert bridge.launch_count() - bc0 == 1
torch.testing.assert_close(got_sc, x_s2.cumsum(dim=-1), rtol=1e-4, atol=1e-4)
assert sk._prepared_handles.get(skey)[0] > old_shid
_, slc0, sfb0, _ = sk._fast_stats()
_ = c_scan(x_s2)
torch.cuda.synchronize()
_, slc1, sfb1, _ = sk._fast_stats()
assert slc1 - slc0 == 1 and sfb1 == sfb0

c_sort, sort_k = cap_ss(lambda t: torch.sort(t, dim=-1).values, torch.randn((16, 128), device=dev))
okey, (old_ohid, _) = next(iter(sort_k._prepared_handles._snap.items()))
bridge.release_prepared(dev_idx, old_ohid)
x_o2 = torch.randn((16, 128), device=dev)
bc0 = bridge.launch_count()
got_so = c_sort(x_o2)
torch.cuda.synchronize()
assert bridge.launch_count() - bc0 == 1
torch.testing.assert_close(got_so, torch.sort(x_o2, dim=-1).values, rtol=0, atol=0)
assert sort_k._prepared_handles.get(okey)[0] > old_ohid
_, olc0, ofb0, _ = sort_k._fast_stats()
_ = c_sort(x_o2)
torch.cuda.synchronize()
_, olc1, ofb1, _ = sort_k._fast_stats()
assert olc1 - olc0 == 1 and ofb1 == ofb0

# 4. Non-stale BridgeError (rc == 1) in C++ fast path MUST raise BridgeError
#    immediately with ZERO fallback retry and ZERO re-prepare!
y_sum = torch.empty((32,), device=dev, dtype=torch.float32)
ptrs = (x_sum.data_ptr(), y_sum.data_ptr())
span_bytes = (x_sum.numel() * 4, y_sum.numel() * 4)
built = bk._build_bridged_fast_contract((), (x_sum, y_sum), ptrs, span_bytes)
assert built is not None
(ln, specs, hid, lptr, eptr, ecls, lidx, _lspans, psc, rec) = built
# Inject undersized launch_spans=(0, 0) with a LIVE handle -> Rust returns
# BridgeStatus::Error (code == 1, NOT STALE_HANDLE_ERROR == 2) after handle lookup.
ok_bad = ak_sum._fast_register_bridged(
    ak_sum._selection_version,
    ak_sum._winner_id(ak_sum.last),
    ln,
    (),
    (16, 16),
    specs,
    hid,
    lptr,
    eptr,
    ecls,
    lidx,
    (0, 0),
    psc,
    rec,
    1,
    bk,
)
assert ok_bad is True
fb_before = ak_sum._fast_stats()[2]
bc_before = bridge.launch_count()
try:
    ak_sum((), x_sum, y_sum)
    raise AssertionError("expected BridgeError on non-stale rc == 1")
except bridge.BridgeError as exc:
    assert "smaller than prepared" in str(exc), str(exc)
assert ak_sum._fast_stats()[2] == fb_before, "non-stale BridgeError retried through Python!"
assert bridge.launch_count() == bc_before, "failed launch must not increment bridge.launch_count()"

print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_bridged_scan_sort_cuda_graph_and_4thread_stress(tmp_path):
    """CUDA graph capture + interleaved replay and 4-thread GIL-off concurrent
    launch + stale-handle release + selection invalidation stress across
    BridgedKernel, ComposedKernel (dynamic repeated), BridgedScanKernel, and
    BridgedSortKernel."""
    code = """
import threading
import torch
from cubecl_torch.inductor import bridged, tuning
from cubecl_torch.runtime import bridge
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture, _ordered_ln_tensors

dev = torch.device("cuda")
dev_idx = torch.cuda.current_device()

# Compile all five Checkpoint 2 kernel families
x_sum = torch.randn((32, 512), device=dev, dtype=torch.float32)
c_sum, ak_sum = _compile_and_capture(
    torch, ci.compile_backend, lambda a: a.sum(dim=-1), (x_sum,), device=dev
)
x_col = torch.randn((128, 64), device=dev, dtype=torch.float32)
c_col, ak_col = _compile_and_capture(
    torch, ci.compile_backend, lambda a: (a * a).sum(dim=0) + 1.0, (x_col,), device=dev
)
w = torch.randn((512,), device=dev, dtype=torch.float32)
b = torch.randn((512,), device=dev, dtype=torch.float32)
def ln_fn(inp, weight, bias):
    return torch.nn.functional.layer_norm(inp, (inp.shape[-1],), weight, bias, 1e-5)
c_ln, ak_ln = _compile_and_capture(
    torch, ci.compile_backend, ln_fn, (x_sum, w, b), device=dev, dynamic_dims=((0, 0),)
)

def cap_ss(fn, arg):
    torch._dynamo.reset()
    before = set(tuning.CACHE.keys())
    compiled = torch.compile(fn, backend=ci.configure_backend(fallback="graceful"))
    for _ in range(4):
        _ = compiled(arg)
    torch.cuda.synchronize()
    k = next(
        tuning.CACHE[key]
        for key in tuning.CACHE
        if key not in before and isinstance(tuning.CACHE[key], (bridged.BridgedScanKernel, bridged.BridgedSortKernel))
    )
    return compiled, k

x_scan = torch.randn((16, 256), device=dev, dtype=torch.float32)
c_scan, sk = cap_ss(lambda t: t.cumsum(dim=-1), x_scan)
x_sort = torch.randn((16, 128), device=dev, dtype=torch.float32)
c_sort, sort_k = cap_ss(lambda t: torch.sort(t, dim=-1).values, x_sort)

for _ in range(4):
    _ = c_sum(x_sum)
    _ = c_col(x_col)
    _ = c_ln(x_sum, w, b)
torch.cuda.synchronize()
assert ak_sum._fast_stats()[3] >= 1
assert ak_col._fast_stats()[3] >= 1
assert ak_ln._fast_stats()[3] >= 1
assert sk._fast_stats()[3] >= 1
assert sort_k._fast_stats()[3] >= 1

# 1. CUDA graph capture + interleaved replay across all five families
g_sum_x = torch.randn((32, 512), device=dev)
g_sum_y = torch.empty((32,), device=dev)
g_col_x = torch.randn((128, 64), device=dev)
g_col_y = torch.empty((64,), device=dev)
g_ln_x = torch.randn((32, 512), device=dev)
g_ln_y = torch.empty_like(g_ln_x)
g_ln_m = torch.empty((32, 1), device=dev)
g_ln_r = torch.empty((32, 1), device=dev)
g_ln_ts = _ordered_ln_tensors(ak_ln.semantic, g_ln_x, w, b, g_ln_y, g_ln_m, g_ln_r)
g_sc_x = torch.randn((16, 256), device=dev)
g_sc_y = torch.empty_like(g_sc_x)
g_so_x = torch.randn((16, 128), device=dev)
g_so_y = torch.empty_like(g_so_x)

s_cap = torch.cuda.Stream(device=dev)
with torch.cuda.stream(s_cap):
    ak_sum((), g_sum_x, g_sum_y)
    ak_col((), g_col_x, g_col_y)
    ak_ln((32,), *g_ln_ts)
    sk((), g_sc_x, g_sc_y)
    sort_k((), g_so_x, g_so_y)
s_cap.synchronize()

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=s_cap):
    ak_sum((), g_sum_x, g_sum_y)
    ak_col((), g_col_x, g_col_y)
    ak_ln((32,), *g_ln_ts)
    sk((), g_sc_x, g_sc_y)
    sort_k((), g_so_x, g_so_y)

for step in range(4):
    g_sum_x.normal_()
    g_col_x.normal_()
    g_ln_x.normal_()
    g_sc_x.normal_()
    g_so_x.normal_()
    g.replay()
    # Interleave eager fast-path launches between replays
    e_out = c_sum(x_sum)
    torch.cuda.synchronize()
    torch.testing.assert_close(g_sum_y, g_sum_x.sum(dim=-1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(g_col_y, (g_col_x * g_col_x).sum(dim=0) + 1.0, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(g_ln_y, ln_fn(g_ln_x, w, b), rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(g_sc_y, g_sc_x.cumsum(dim=-1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(g_so_y, torch.sort(g_so_x, dim=-1).values, rtol=0, atol=0)
    torch.testing.assert_close(e_out, x_sum.sum(dim=-1), rtol=1e-4, atol=1e-4)

# 2. 4-thread GIL-off concurrent launch + concurrent stale release + selection clear
errors = []
stop = threading.Event()
barrier = threading.Barrier(5)

def worker(tid):
    try:
        st = torch.cuda.Stream(device=dev)
        lx = torch.randn((32, 512), device=dev)
        ly = torch.empty((32,), device=dev)
        lcx = torch.randn((128, 64), device=dev)
        lcy = torch.empty((64,), device=dev)
        l_ln_x = torch.randn((32, 512), device=dev)
        l_ln_y = torch.empty_like(l_ln_x)
        l_ln_m = torch.empty((32, 1), device=dev)
        l_ln_r = torch.empty((32, 1), device=dev)
        l_ln_ts = _ordered_ln_tensors(ak_ln.semantic, l_ln_x, w, b, l_ln_y, l_ln_m, l_ln_r)
        l_sc_x = torch.randn((16, 256), device=dev)
        l_sc_y = torch.empty_like(l_sc_x)
        l_so_x = torch.randn((16, 128), device=dev)
        l_so_y = torch.empty_like(l_so_x)
        barrier.wait()
        with torch.cuda.stream(st):
            for _ in range(40):
                ak_sum((), lx, ly)
                ak_col((), lcx, lcy)
                ak_ln((32,), *l_ln_ts)
                sk((), l_sc_x, l_sc_y)
                sort_k((), l_so_x, l_so_y)
        st.synchronize()
        torch.testing.assert_close(ly, lx.sum(dim=-1), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(lcy, (lcx * lcx).sum(dim=0) + 1.0, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(l_ln_y, ln_fn(l_ln_x, w, b), rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(l_sc_y, l_sc_x.cumsum(dim=-1), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(l_so_y, torch.sort(l_so_x, dim=-1).values, rtol=0, atol=0)
    except Exception as exc:
        errors.append((tid, repr(exc)))

def disruptor():
    try:
        barrier.wait()
        bk = ak_sum.last.kernel
        fk = ak_col.last.kernel
        ck = ak_ln.last.kernel
        for step in range(8):
            if stop.is_set():
                break
            if step % 2 == 0:
                ak_sum._on_selection_mutate()
                ak_col._on_selection_mutate()
                ak_ln._on_selection_mutate()
            else:
                for hcache in (
                    bk._prepared_handles,
                    fk._prepared_handles,
                    ck._prepared_handles,
                    sk._prepared_handles,
                    sort_k._prepared_handles,
                ):
                    snap = hcache._snap
                    if snap:
                        _, (hid, _) = next(iter(snap.items()))
                        bridge.release_prepared(dev_idx, hid)
    except Exception as exc:
        errors.append(("disruptor", repr(exc)))

threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
dis = threading.Thread(target=disruptor)
for t in threads:
    t.start()
dis.start()
for t in threads:
    t.join()
stop.set()
dis.join()
assert not errors, f"concurrent bridged/scan/sort errors: {errors}"
assert not sys._is_gil_enabled()

print(json.dumps({"ok": True, "gil": sys._is_gil_enabled()}))
"""
    res = run_python(code, tmp_path)
    assert res == {"ok": True, "gil": False}


# ---------------------------------------------------------------------------
# Checkpoint 3: Matmul and Convolution Prepared Templates
# ---------------------------------------------------------------------------


def test_matmul_fast_dispatch_standalone_fused_splitk_zerok_and_stale(tmp_path):
    """Checkpoint 3: standalone & fused matmul fast-dispatch hits, non-capture-safe
    layout fallback, K==0/zero-extent semantics, split-K F03 conservative fallback,
    clear_matmul_caches epoch invalidation, stale-handle recovery, non-stale
    BridgeError non-retry, and cross-device restoration."""
    code = """
import torch
import torch.nn.functional as F
from cubecl_torch.inductor import matmul_runtime as mr
from cubecl_torch.inductor.templates import force_cubecl_matmul_template
from cubecl_torch.runtime import bridge, fast_dispatch

n_devs = torch.cuda.device_count()
target_idx = 1 if n_devs >= 2 else 0
other_idx = 0 if target_idx == 1 else 0
dev = torch.device(f"cuda:{target_idx}")
torch.cuda.set_device(target_idx)
mr.clear_matmul_caches()

# 1. Standalone matmul fast hits, zero-extent/K==0, non-capture-safe layout,
#    epoch invalidation, stale-handle recovery, non-stale BridgeError, cross-device
a = torch.randn((64, 128), device=dev, dtype=torch.bfloat16) * 0.1
b = torch.randn((128, 96), device=dev, dtype=torch.bfloat16) * 0.1
out = torch.empty((64, 96), device=dev, dtype=torch.bfloat16)
runner = mr.compile_matmul_template(
    op_name="mm", device_index=target_idx, out_dtype=torch.bfloat16
)
runner(a, b, out)
torch.cuda.synchronize(dev)
torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)

assert fast_dispatch.AVAILABLE
lc0, fb0, tbl0 = runner._fast_stats()
assert tbl0 >= 1, f"standalone matmul did not register fast contract: {runner._fast_stats()}"
bc0 = bridge.launch_count()
for _ in range(6):
    runner(a, b, out)
torch.cuda.synchronize(dev)
lc1, fb1, _ = runner._fast_stats()
assert lc1 - lc0 == 6 and fb1 == fb0, f"expected 6 fast hits, stats={(lc0, fb0)} -> {(lc1, fb1)}"
assert bridge.launch_count() - bc0 == 6
torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)

# 1b. Non-capture-safe layout fallback (strided non-contiguous copyback out)
out_bad = torch.empty((64, 96 * 2), device=dev, dtype=torch.bfloat16)[:, ::2]
fb_before = runner._fast_stats()[1]
runner(a, b, out_bad)
torch.cuda.synchronize(dev)
assert runner._fast_stats()[1] == fb_before + 1
torch.testing.assert_close(out_bad, torch.mm(a, b), atol=2e-2, rtol=2e-2)

# 1c. Zero-extent & K == 0 semantics
a_k0 = torch.empty((64, 0), device=dev, dtype=torch.bfloat16)
b_k0 = torch.empty((0, 96), device=dev, dtype=torch.bfloat16)
out_k0 = torch.ones((64, 96), device=dev, dtype=torch.bfloat16)
runner(a_k0, b_k0, out_k0)
torch.cuda.synchronize(dev)
assert torch.equal(out_k0, torch.zeros_like(out_k0))
runner(
    torch.empty((0, 128), device=dev, dtype=torch.bfloat16),
    b,
    torch.empty((0, 96), device=dev, dtype=torch.bfloat16),
)

# 1d. Cross-device calling-thread CUDA device restoration (F04)
torch.cuda.set_device(other_idx)
out.zero_()
lc_cd0, fb_cd0, _ = runner._fast_stats()
runner(a, b, out)
assert torch.cuda.current_device() == other_idx, "device not restored on matmul fast hit"
assert runner._fast_stats()[0] == lc_cd0 + 1 and runner._fast_stats()[1] == fb_cd0
torch.cuda.synchronize(dev)
torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)
torch.cuda.set_device(target_idx)

# 1e. clear_matmul_caches() epoch invalidation
mr.clear_matmul_caches()
assert runner._fast_stats()[2] == 0, "clear_matmul_caches must invalidate active table"
runner(a, b, out)
torch.cuda.synchronize(dev)
assert runner._fast_stats()[2] >= 1, "runner must re-register after clear_matmul_caches"

# 1f. Stale-handle recovery via bridge.release_prepared
hid_old = next(iter(mr._STANDALONE_HANDLE_CACHE._snap.values()))[0]
bridge.release_prepared(target_idx, hid_old)
bc_st = bridge.launch_count()
runner(a, b, out)
torch.cuda.synchronize(dev)
assert bridge.launch_count() - bc_st == 1, "stale matmul recovery must launch once"
hid_new = next(iter(mr._STANDALONE_HANDLE_CACHE._snap.values()))[0]
assert hid_new > hid_old
lc_s0, fb_s0, _ = runner._fast_stats()
runner(a, b, out)
torch.cuda.synchronize(dev)
assert runner._fast_stats()[0] == lc_s0 + 1 and runner._fast_stats()[1] == fb_s0

# 2. Split-K F03 conservative Python fallback + non-stale BridgeError (rc == 1)
cands_sk = bridge.matmul.matmul_candidates(
    target_idx, (16, 4096), (4096, 1), (4096, 16), (16, 1),
    torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32,
    reading_tf32=False, has_sink=False, budget=0,
)
sk_cand = next(
    (c for c in cands_sk if int(c["partials_bytes"]) > 0 or int(c["arrivals_bytes"]) > 0),
    None,
)
assert sk_cand is not None, "expected a split-K candidate for (16, 4096) @ (4096, 16)"

a_sk = torch.randn((16, 4096), device=dev, dtype=torch.bfloat16) * 0.05
b_sk = torch.randn((4096, 16), device=dev, dtype=torch.bfloat16) * 0.05
o_sk = torch.empty((16, 16), device=dev, dtype=torch.bfloat16)
runner_sk = mr.compile_matmul_template(
    op_name="mm", device_index=target_idx, out_dtype=torch.bfloat16, candidate_name=sk_cand["name"]
)
for _ in range(3):
    runner_sk(a_sk, b_sk, o_sk)
torch.cuda.synchronize(dev)
assert runner_sk._fast_stats()[2] == 0, "split-K workspace path must stay on Python (F03)"
torch.testing.assert_close(o_sk, torch.mm(a_sk, b_sk), atol=5e-2, rtol=5e-2)

# Non-stale BridgeError (rc == 1): split-K handle invoked with ws=0 must raise
# BridgeError immediately with ZERO retry and restore calling-thread CUDA device.
lptr, eptr = mr._matmul_launch_ptrs()
sk_hid = next(
    v[0] for k, v in mr._STANDALONE_HANDLE_CACHE._snap.items()
    if k[1] == (16, 4096) and k[3] == (4096, 16)
)
bad_runner = mr.compile_matmul_template(
    op_name="mm", device_index=target_idx, out_dtype=torch.bfloat16
)
assert bad_runner._template_register(
    fast_dispatch.matmul_cache_epoch(), sk_hid, lptr, eptr, bridge.BridgeError,
    (), (a_sk, b_sk, o_sk), (), 0
) is True
fb_err0 = bad_runner._fast_stats()[1]
bc_err0 = bridge.launch_count()
torch.cuda.set_device(other_idx)
try:
    bad_runner(a_sk, b_sk, o_sk)
    raise AssertionError("expected BridgeError on split-K handle with ws=0")
except bridge.BridgeError as exc:
    assert "workspace" in str(exc).lower(), str(exc)
assert torch.cuda.current_device() == other_idx, "device not restored on matmul BridgeError"
assert bad_runner._fast_stats()[1] == fb_err0, "non-stale BridgeError retried through Python!"
assert bridge.launch_count() == bc_err0
torch.cuda.set_device(target_idx)

# 3. Fused-epilogue matmul via Inductor (addmm + silu + residual), fast hits,
#    alias topology distinction, and stale-handle recovery
captured_fused = []
orig_compile_mm = mr.compile_matmul_template
def spy_compile_mm(*args, **kwargs):
    r = orig_compile_mm(*args, **kwargs)
    if kwargs.get("epilogue_descriptor") is not None:
        captured_fused.append(r)
    return r
mr.compile_matmul_template = spy_compile_mm
try:
    bias = torch.randn((96,), device=dev, dtype=torch.bfloat16) * 0.1
    res = torch.randn((64, 96), device=dev, dtype=torch.bfloat16) * 0.1
    def fused_fn(bi, x, y, r):
        return F.silu(torch.addmm(bi, x, y)) + r
    with force_cubecl_matmul_template(True):
        c_fused = torch.compile(fused_fn, backend=ci.compile_backend)
        got_f = c_fused(bias, a, b, res)
    torch.cuda.synchronize(dev)
finally:
    mr.compile_matmul_template = orig_compile_mm

torch.testing.assert_close(got_f, fused_fn(bias, a, b, res), atol=2e-2, rtol=2e-2)
assert len(captured_fused) == 1, f"expected 1 fused matmul runner, got {len(captured_fused)}"
f_runner = captured_fused[0]
assert f_runner._fast_stats()[2] >= 1, f"fused matmul did not register fast contract: {f_runner._fast_stats()}"

flc0, ffb0, _ = f_runner._fast_stats()
fbc0 = bridge.launch_count()
for _ in range(6):
    got_f = c_fused(bias, a, b, res)
torch.cuda.synchronize(dev)
flc1, ffb1, _ = f_runner._fast_stats()
assert flc1 - flc0 == 6 and ffb1 == ffb0, f"fused matmul fast hits: {(flc0, ffb0)} -> {(flc1, ffb1)}"
assert bridge.launch_count() - fbc0 == 6
torch.testing.assert_close(got_f, fused_fn(bias, a, b, res), atol=2e-2, rtol=2e-2)

# Stale-handle recovery on fused matmul
f_hid_old = next(iter(mr._FUSED_HANDLE_CACHE._snap.values()))[0]
bridge.release_prepared(target_idx, f_hid_old)
fbc_st = bridge.launch_count()
got_f2 = c_fused(bias, a, b, res)
torch.cuda.synchronize(dev)
assert bridge.launch_count() - fbc_st == 1
torch.testing.assert_close(got_f2, fused_fn(bias, a, b, res), atol=2e-2, rtol=2e-2)
flc2, ffb2, _ = f_runner._fast_stats()
got_f3 = c_fused(bias, a, b, res)
torch.cuda.synchronize(dev)
assert f_runner._fast_stats()[0] == flc2 + 1 and f_runner._fast_stats()[1] == ffb2

print(json.dumps({"ok": True, "sk_cand": sk_cand["name"]}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_conv_fast_dispatch_standalone_fused_layout_zerok_and_stale(tmp_path):
    """Checkpoint 3: standalone & fused Conv2d fast-dispatch hits (zero-copy
    channels-last), contiguous NCHW copyback fallback, empty contraction/zero
    extent, clear_conv_caches epoch invalidation, stale-handle recovery, and
    cross-device CUDA device restoration."""
    code = """
import torch
import torch.nn.functional as F
from cubecl_torch.inductor import conv_runtime as cr
from cubecl_torch.inductor.templates import force_cubecl_conv_template
from cubecl_torch.runtime import bridge, fast_dispatch

n_devs = torch.cuda.device_count()
target_idx = 1 if n_devs >= 2 else 0
other_idx = 0 if target_idx == 1 else 0
dev = torch.device(f"cuda:{target_idx}")
torch.cuda.set_device(target_idx)
cr.clear_conv_caches()

# 1. Standalone Conv2d fast hits on channels-last tensors
x = (torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
w = (torch.randn((32, 32, 3, 3), device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
out = torch.empty(
    (2, 32, 16, 16), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last
)
runner = cr.compile_conv_template(
    op_name="conv2d",
    device_index=target_idx,
    stride=(1, 1),
    padding=(1, 1),
    dilation=(1, 1),
    groups=1,
    out_dtype="bfloat16",
)
runner(x, w, out)
torch.cuda.synchronize(dev)
ref = F.conv2d(x, w, padding=1)
torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)

assert fast_dispatch.AVAILABLE
lc0, fb0, tbl0 = runner._fast_stats()
assert tbl0 >= 1, f"standalone conv did not register fast contract: {runner._fast_stats()}"
bc0 = bridge.launch_count()
for _ in range(6):
    runner(x, w, out)
torch.cuda.synchronize(dev)
lc1, fb1, _ = runner._fast_stats()
assert lc1 - lc0 == 6 and fb1 == fb0
assert bridge.launch_count() - bc0 == 6
torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)

# 1b. Contiguous NCHW (non-channels-last) fallback & copyback
x_nchw = x.contiguous()
w_nchw = w.contiguous()
out_nchw = torch.empty((2, 32, 16, 16), device=dev, dtype=torch.bfloat16)
fb_nchw = runner._fast_stats()[1]
runner(x_nchw, w_nchw, out_nchw)
torch.cuda.synchronize(dev)
assert runner._fast_stats()[1] == fb_nchw + 1
torch.testing.assert_close(out_nchw, ref, atol=3e-2, rtol=3e-2)

# 1c. Zero-extent & empty contraction semantics
x_c0 = torch.empty((2, 0, 16, 16), device=dev, dtype=torch.bfloat16)
w_c0 = torch.empty((32, 0, 3, 3), device=dev, dtype=torch.bfloat16)
out_c0 = torch.ones((2, 32, 16, 16), device=dev, dtype=torch.bfloat16)
runner(x_c0, w_c0, out_c0)
torch.cuda.synchronize(dev)
assert torch.equal(out_c0, torch.zeros_like(out_c0))

# 1d. Cross-device calling-thread CUDA device restoration (F04)
torch.cuda.set_device(other_idx)
out.zero_()
lc_cd0, fb_cd0, _ = runner._fast_stats()
runner(x, w, out)
assert torch.cuda.current_device() == other_idx, "device not restored on conv fast hit"
assert runner._fast_stats()[0] == lc_cd0 + 1 and runner._fast_stats()[1] == fb_cd0
torch.cuda.synchronize(dev)
torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
torch.cuda.set_device(target_idx)

# 1e. clear_conv_caches() epoch invalidation
cr.clear_conv_caches()
assert runner._fast_stats()[2] == 0
runner(x, w, out)
torch.cuda.synchronize(dev)
assert runner._fast_stats()[2] >= 1

# 1f. Stale-handle recovery via bridge.release_prepared
hid_old = next(iter(cr._STANDALONE_CONV_HANDLE_CACHE._snap.values()))
bridge.release_prepared(target_idx, hid_old)
bc_st = bridge.launch_count()
runner(x, w, out)
torch.cuda.synchronize(dev)
assert bridge.launch_count() - bc_st == 1
assert next(iter(cr._STANDALONE_CONV_HANDLE_CACHE._snap.values())) > hid_old
lc_s0, fb_s0, _ = runner._fast_stats()
runner(x, w, out)
torch.cuda.synchronize(dev)
assert runner._fast_stats()[0] == lc_s0 + 1 and runner._fast_stats()[1] == fb_s0

# 2. Fused-epilogue Conv2d via Inductor (conv2d + bias + silu + residual)
captured_fused = []
orig_compile_conv = cr.compile_conv_template
def spy_compile_conv(*args, **kwargs):
    r = orig_compile_conv(*args, **kwargs)
    if kwargs.get("epilogue_descriptor") is not None:
        captured_fused.append(r)
    return r
cr.compile_conv_template = spy_compile_conv
try:
    bias = torch.randn((32,), device=dev, dtype=torch.bfloat16) * 0.1
    res = (torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16) * 0.1).to(
        memory_format=torch.channels_last
    )
    def fused_conv(inp, wt, bi, r):
        return F.silu(F.conv2d(inp, wt, bi, padding=1)) + r
    with force_cubecl_conv_template(True):
        c_conv = torch.compile(fused_conv, backend=ci.compile_backend)
        got_fc = c_conv(x, w, bias, res)
    torch.cuda.synchronize(dev)
finally:
    cr.compile_conv_template = orig_compile_conv

torch.testing.assert_close(got_fc, fused_conv(x, w, bias, res), atol=3e-2, rtol=3e-2)
assert len(captured_fused) == 1, f"expected 1 fused conv runner, got {len(captured_fused)}"
fc_runner = captured_fused[0]
assert fc_runner._fast_stats()[2] >= 1, f"fused conv did not register fast contract: {fc_runner._fast_stats()}"

flc0, ffb0, _ = fc_runner._fast_stats()
fbc0 = bridge.launch_count()
for _ in range(6):
    got_fc = c_conv(x, w, bias, res)
torch.cuda.synchronize(dev)
flc1, ffb1, _ = fc_runner._fast_stats()
assert flc1 - flc0 == 6 and ffb1 == ffb0
assert bridge.launch_count() - fbc0 == 6
torch.testing.assert_close(got_fc, fused_conv(x, w, bias, res), atol=3e-2, rtol=3e-2)

# Stale-handle recovery on fused conv
f_hid_old = next(iter(cr._FUSED_CONV_HANDLE_CACHE._snap.values()))
bridge.release_prepared(target_idx, f_hid_old)
fbc_st = bridge.launch_count()
got_fc2 = c_conv(x, w, bias, res)
torch.cuda.synchronize(dev)
assert bridge.launch_count() - fbc_st == 1
torch.testing.assert_close(got_fc2, fused_conv(x, w, bias, res), atol=3e-2, rtol=3e-2)
flc2, ffb2, _ = fc_runner._fast_stats()
got_fc3 = c_conv(x, w, bias, res)
torch.cuda.synchronize(dev)
assert fc_runner._fast_stats()[0] == flc2 + 1 and fc_runner._fast_stats()[1] == ffb2

print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res["ok"] is True


def test_matmul_conv_cuda_graph_and_4thread_gil_off_stress(tmp_path):
    """Checkpoint 3: CUDA graph capture + interleaved replay and 4-thread GIL-off
    concurrent launch + cache-clear + stale-release stress across standalone &
    fused matmul and standalone & fused conv."""
    code = """
import threading
import torch
import torch.nn.functional as F
from cubecl_torch.inductor import conv_runtime as cr
from cubecl_torch.inductor import matmul_runtime as mr
from cubecl_torch.inductor.templates import (
    force_cubecl_conv_template,
    force_cubecl_matmul_template,
)
from cubecl_torch.runtime import bridge

dev = torch.device("cuda")
dev_idx = torch.cuda.current_device()
mr.clear_matmul_caches()
cr.clear_conv_caches()

# Prepare all 4 template runners (standalone & fused matmul, standalone & fused conv)
a = torch.randn((64, 128), device=dev, dtype=torch.bfloat16) * 0.1
b = torch.randn((128, 96), device=dev, dtype=torch.bfloat16) * 0.1
o_mm = torch.empty((64, 96), device=dev, dtype=torch.bfloat16)
mm_runner = mr.compile_matmul_template(
    op_name="mm", device_index=dev_idx, out_dtype=torch.bfloat16
)
mm_runner(a, b, o_mm)

bias_mm = torch.randn((96,), device=dev, dtype=torch.bfloat16) * 0.1
res_mm = torch.randn((64, 96), device=dev, dtype=torch.bfloat16) * 0.1
def fused_mm_fn(bi, x, y, r):
    return F.silu(torch.addmm(bi, x, y)) + r
with force_cubecl_matmul_template(True):
    c_fmm = torch.compile(fused_mm_fn, backend=ci.compile_backend)
    _ = c_fmm(bias_mm, a, b, res_mm)

cx = (torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
cw = (torch.randn((32, 32, 3, 3), device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
co = torch.empty(
    (2, 32, 16, 16), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last
)
conv_runner = cr.compile_conv_template(
    op_name="conv2d",
    device_index=dev_idx,
    stride=(1, 1),
    padding=(1, 1),
    dilation=(1, 1),
    groups=1,
    out_dtype="bfloat16",
)
conv_runner(cx, cw, co)

bias_c = torch.randn((32,), device=dev, dtype=torch.bfloat16) * 0.1
res_c = (torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
def fused_conv_fn(inp, wt, bi, r):
    return F.silu(F.conv2d(inp, wt, bi, padding=1)) + r
with force_cubecl_conv_template(True):
    c_fconv = torch.compile(fused_conv_fn, backend=ci.compile_backend)
    _ = c_fconv(cx, cw, bias_c, res_c)

torch.cuda.synchronize(dev)
assert mm_runner._fast_stats()[2] >= 1
assert conv_runner._fast_stats()[2] >= 1

# 1. CUDA graph capture + interleaved replay across all 4 template kinds
ga = a.clone()
gb = b.clone()
go_mm = torch.empty_like(o_mm)
gres_mm = res_mm.clone()
gcx = cx.clone()
gcw = cw.clone()
gco = torch.empty_like(co)
gres_c = res_c.clone()

s_cap = torch.cuda.Stream(device=dev)
with torch.cuda.stream(s_cap):
    mm_runner(ga, gb, go_mm)
    _ = c_fmm(bias_mm, ga, gb, gres_mm)
    conv_runner(gcx, gcw, gco)
    _ = c_fconv(gcx, gcw, bias_c, gres_c)
s_cap.synchronize()

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=s_cap):
    mm_runner(ga, gb, go_mm)
    go_fmm = c_fmm(bias_mm, ga, gb, gres_mm)
    conv_runner(gcx, gcw, gco)
    go_fconv = c_fconv(gcx, gcw, bias_c, gres_c)

for _ in range(4):
    ga.normal_(0, 0.1)
    gcx.normal_(0, 0.1)
    g.replay()
    # Interleave eager fast-path launches between replays
    mm_runner(a, b, o_mm)
    conv_runner(cx, cw, co)
    torch.cuda.synchronize(dev)
    torch.testing.assert_close(go_mm, torch.mm(ga, gb), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(go_fmm, fused_mm_fn(bias_mm, ga, gb, gres_mm), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gco, F.conv2d(gcx, gcw, padding=1), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(go_fconv, fused_conv_fn(gcx, gcw, bias_c, gres_c), atol=3e-2, rtol=3e-2)

# 2. 4-thread GIL-off concurrent launch + cache-clear + stale-handle release stress
errors = []
stop = threading.Event()
barrier = threading.Barrier(5)

def worker(tid):
    try:
        st = torch.cuda.Stream(device=dev)
        la = torch.randn((64, 128), device=dev, dtype=torch.bfloat16) * 0.1
        lb = torch.randn((128, 96), device=dev, dtype=torch.bfloat16) * 0.1
        lo = torch.empty((64, 96), device=dev, dtype=torch.bfloat16)
        lr = torch.randn((64, 96), device=dev, dtype=torch.bfloat16) * 0.1
        lcx = (torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16) * 0.1).to(
            memory_format=torch.channels_last
        )
        lcw = (torch.randn((32, 32, 3, 3), device=dev, dtype=torch.bfloat16) * 0.1).to(
            memory_format=torch.channels_last
        )
        lco = torch.empty(
            (2, 32, 16, 16), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        lcr = (torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16) * 0.1).to(
            memory_format=torch.channels_last
        )
        barrier.wait()
        with torch.cuda.stream(st):
            for _ in range(30):
                mm_runner(la, lb, lo)
                out_fm = c_fmm(bias_mm, la, lb, lr)
                conv_runner(lcx, lcw, lco)
                out_fc = c_fconv(lcx, lcw, bias_c, lcr)
        st.synchronize()
        torch.testing.assert_close(lo, torch.mm(la, lb), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_fm, fused_mm_fn(bias_mm, la, lb, lr), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lco, F.conv2d(lcx, lcw, padding=1), atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(out_fc, fused_conv_fn(lcx, lcw, bias_c, lcr), atol=3e-2, rtol=3e-2)
    except Exception as exc:
        errors.append((tid, repr(exc)))

def disruptor():
    try:
        barrier.wait()
        for step in range(6):
            if stop.is_set():
                break
            if step % 2 == 0:
                mr.clear_matmul_caches()
                cr.clear_conv_caches()
            else:
                for snap in (
                    mr._STANDALONE_HANDLE_CACHE._snap,
                    mr._FUSED_HANDLE_CACHE._snap,
                ):
                    if snap:
                        v = next(iter(snap.values()))
                        bridge.release_prepared(dev_idx, v[0])
                for snap in (
                    cr._STANDALONE_CONV_HANDLE_CACHE._snap,
                    cr._FUSED_CONV_HANDLE_CACHE._snap,
                ):
                    if snap:
                        hid = next(iter(snap.values()))
                        bridge.release_prepared(dev_idx, hid)
    except Exception as exc:
        errors.append(("disruptor", repr(exc)))

threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
dis = threading.Thread(target=disruptor)
for t in threads:
    t.start()
dis.start()
for t in threads:
    t.join()
stop.set()
dis.join()
assert not errors, f"concurrent matmul/conv errors: {errors}"
assert not sys._is_gil_enabled()

print(json.dumps({"ok": True, "gil": sys._is_gil_enabled()}))
"""
    res = run_python(code, tmp_path)
    assert res == {"ok": True, "gil": False}


def test_warm_cache_unsupported_tensor_representations_exception_safety(tmp_path):
    """External review regression: unsupported exact torch.Tensor representations
    (CUDA sparse COO, sparse CSR, meta, nested, lazy neg view) on warm caches for
    BOTH FastDispatcher and TemplateDispatcher must never escape C++ exceptions
    or abort CPython, must delegate pre-submission to Python raising ordinary
    Python exceptions with zero user-operation submission, and must leave warm
    fast paths healthy for subsequent normal calls."""
    code = """
import torch
import torch.nn.functional as F
from cubecl_torch.inductor import conv_runtime as cr
from cubecl_torch.inductor import matmul_runtime as mr
from cubecl_torch.inductor.templates import force_cubecl_matmul_template
from cubecl_torch.runtime import bridge, fast_dispatch
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture

assert fast_dispatch.AVAILABLE
dev = torch.device("cuda")
dev_idx = torch.cuda.current_device()
mr.clear_matmul_caches()
cr.clear_conv_caches()

# ---- 1. FastDispatcher (native PTX AutotunedKernel/LoadedKernel + BridgedKernel) ----
a = torch.randn((32, 64), device=dev, dtype=torch.float32)
b = torch.randn((32, 64), device=dev, dtype=torch.float32)
out = torch.empty_like(a)
c_add, ak_add = _compile_and_capture(
    torch, ci.compile_backend, lambda x, y: x + y, (a, b), device=dev
)
c_add(a, b)
torch.cuda.synchronize(dev)
ak_add((), a, b, out)
torch.cuda.synchronize(dev)
lk_add = ak_add.last.kernel
lk_add((), a, b, out)
torch.cuda.synchronize(dev)
assert ak_add._fast_stats()[3] >= 1 and lk_add._fast_stats()[3] >= 1

x_sum = torch.randn((32, 256), device=dev, dtype=torch.float32)
y_sum = torch.empty((32,), device=dev, dtype=torch.float32)
c_sum, ak_sum = _compile_and_capture(
    torch, ci.compile_backend, lambda x: x.sum(dim=-1), (x_sum,), device=dev
)
for _ in range(3):
    _ = c_sum(x_sum)
torch.cuda.synchronize(dev)
ak_sum((), x_sum, y_sum)
torch.cuda.synchronize(dev)
bk_sum = ak_sum.last.kernel
assert ak_sum._fast_stats()[3] >= 1 and bk_sum._fast_stats()[3] >= 1

# Construct unsupported exact torch.Tensor representations (all type(t) is torch.Tensor)
sparse_coo = torch.sparse_coo_tensor(
    torch.tensor([[0, 1], [0, 1]], device=dev),
    torch.tensor([1.0, 2.0], device=dev, dtype=torch.float32),
    size=(32, 64),
    device=dev,
)
sparse_csr = a.to_sparse_csr()
meta_t = torch.empty((32, 64), device="meta", dtype=torch.float32)
nested_t = torch.nested.nested_tensor(
    [torch.randn(64, device=dev), torch.randn(32, device=dev)],
    device=dev,
    dtype=torch.float32,
)
neg_view = torch._neg_view(a)
neg_sum = torch._neg_view(x_sum)
for label, bad_add, bad_sum in [
    ("sparse_coo", sparse_coo, sparse_coo),
    ("sparse_csr", sparse_csr, sparse_csr),
    ("meta", meta_t, meta_t),
    ("nested", nested_t, nested_t),
    ("neg_view", neg_view, neg_sum),
]:
    assert type(bad_add) is torch.Tensor, f"{label} expected exact torch.Tensor"
    for disp_name, disp, call_fn, lc_fn in [
        ("ak_add", ak_add, lambda t=bad_add: ak_add((), t, b, out), lambda: lk_add.launch_count),
        ("lk_add", lk_add, lambda t=bad_add: lk_add((), t, b, out), lambda: lk_add.launch_count),
        ("ak_sum", ak_sum, lambda t=bad_sum: ak_sum((), t, y_sum), lambda: bk_sum.launch_count),
        ("bk_sum", bk_sum, lambda t=bad_sum: bk_sum((), t, y_sum), lambda: bk_sum.launch_count),
    ]:
        fb0 = disp._fast_stats()[2]
        lc0 = lc_fn()
        bc0 = bridge.launch_count()
        raised = None
        try:
            call_fn()
        except Exception as exc:
            raised = type(exc).__name__
        assert raised is not None, f"{disp_name} unexpectedly accepted {label}"
        assert disp._fast_stats()[2] == fb0 + 1, f"{disp_name} did not fallback pre-submission on {label}"
        assert lc_fn() == lc0, f"{disp_name} submitted kernel on {label}!"
        assert bridge.launch_count() == bc0, f"{disp_name} submitted bridged launch on {label}!"

# Subsequent normal calls still hit FastDispatcher fast path with 0 fallback
sh0, _, fb0, _ = ak_add._fast_stats()
out.zero_()
ak_add((), a, b, out)
torch.cuda.synchronize(dev)
assert ak_add._fast_stats()[0] == sh0 + 1 and ak_add._fast_stats()[2] == fb0
torch.testing.assert_close(out, a + b)

bsh0, _, bfb0, _ = ak_sum._fast_stats()
y_sum.zero_()
ak_sum((), x_sum, y_sum)
torch.cuda.synchronize(dev)
assert ak_sum._fast_stats()[0] == bsh0 + 1 and ak_sum._fast_stats()[2] == bfb0
torch.testing.assert_close(y_sum, x_sum.sum(dim=-1), rtol=1e-4, atol=1e-4)

# ---- 2. TemplateDispatcher (MatmulStandalone, MatmulFused, ConvStandalone) ----
ma = torch.randn((64, 128), device=dev, dtype=torch.bfloat16) * 0.1
mb = torch.randn((128, 96), device=dev, dtype=torch.bfloat16) * 0.1
mo = torch.empty((64, 96), device=dev, dtype=torch.bfloat16)
mm_runner = mr.compile_matmul_template(
    op_name="mm", device_index=dev_idx, out_dtype=torch.bfloat16
)
mm_runner(ma, mb, mo)
torch.cuda.synchronize(dev)
assert mm_runner._fast_stats()[2] >= 1

captured_fmm = []
orig_cm = mr.compile_matmul_template
def spy_cm(*args, **kwargs):
    r = orig_cm(*args, **kwargs)
    if kwargs.get("epilogue_descriptor") is not None:
        captured_fmm.append(r)
    return r
mr.compile_matmul_template = spy_cm
try:
    mbias = torch.randn((96,), device=dev, dtype=torch.bfloat16) * 0.1
    mres = torch.randn((64, 96), device=dev, dtype=torch.bfloat16) * 0.1
    with force_cubecl_matmul_template(True):
        c_fmm = torch.compile(
            lambda bi, x, y, r: F.silu(torch.addmm(bi, x, y)) + r,
            backend=ci.compile_backend,
        )
        _ = c_fmm(mbias, ma, mb, mres)
    torch.cuda.synchronize(dev)
finally:
    mr.compile_matmul_template = orig_cm
assert len(captured_fmm) == 1
fmm_runner = captured_fmm[0]
assert fmm_runner._fast_stats()[2] >= 1

cx = (torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
cw = (torch.randn((32, 32, 3, 3), device=dev, dtype=torch.bfloat16) * 0.1).to(
    memory_format=torch.channels_last
)
co = torch.empty(
    (2, 32, 16, 16), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last
)
conv_runner = cr.compile_conv_template(
    op_name="conv2d",
    device_index=dev_idx,
    stride=(1, 1),
    padding=(1, 1),
    dilation=(1, 1),
    groups=1,
    out_dtype="bfloat16",
)
conv_runner(cx, cw, co)
torch.cuda.synchronize(dev)
assert conv_runner._fast_stats()[2] >= 1

sparse_mm = torch.sparse_coo_tensor(
    torch.tensor([[0, 1], [0, 1]], device=dev),
    torch.tensor([1.0, 2.0], device=dev, dtype=torch.bfloat16),
    size=(64, 128),
    device=dev,
)
sparse_mm_csr = ma.to_sparse_csr()
meta_mm = torch.empty((64, 128), device="meta", dtype=torch.bfloat16)
nested_mm = torch.nested.nested_tensor(
    [torch.randn(128, device=dev, dtype=torch.bfloat16)],
    device=dev,
    dtype=torch.bfloat16,
)
sparse_cv = torch.sparse_coo_tensor(
    torch.tensor([[0], [0], [0], [0]], device=dev),
    torch.tensor([1.0], device=dev, dtype=torch.bfloat16),
    size=(2, 32, 16, 16),
    device=dev,
)
meta_cv = torch.empty((2, 32, 16, 16), device="meta", dtype=torch.bfloat16)
neg_mm = torch._neg_view(ma)
neg_cv = torch._neg_view(cx)

for label, disp, call_fn in [
    ("mm_sparse_coo", mm_runner, lambda: mm_runner(sparse_mm, mb, mo)),
    ("mm_sparse_csr", mm_runner, lambda: mm_runner(sparse_mm_csr, mb, mo)),
    ("mm_meta", mm_runner, lambda: mm_runner(meta_mm, mb, mo)),
    ("mm_nested", mm_runner, lambda: mm_runner(nested_mm, mb, mo)),
    ("mm_neg_view", mm_runner, lambda: mm_runner(neg_mm, mb, mo)),
    ("fmm_sparse_coo", fmm_runner, lambda: fmm_runner(sparse_mm, mb, (), mbias, mres, mo)),
    ("fmm_ep_sparse_coo", fmm_runner, lambda: fmm_runner(ma, mb, (), sparse_mm, mres, mo)),
    ("fmm_meta", fmm_runner, lambda: fmm_runner(meta_mm, mb, (), mbias, mres, mo)),
    ("fmm_neg_view", fmm_runner, lambda: fmm_runner(neg_mm, mb, (), mbias, mres, mo)),
    ("conv_sparse_coo", conv_runner, lambda: conv_runner(sparse_cv, cw, co)),
    ("conv_meta", conv_runner, lambda: conv_runner(meta_cv, cw, co)),
    ("conv_nested", conv_runner, lambda: conv_runner(nested_mm, cw, co)),
    ("conv_neg_view", conv_runner, lambda: conv_runner(neg_cv, cw, co)),
]:
    lc0, fb0, _ = disp._fast_stats()
    bc0 = bridge.launch_count()
    raised = None
    try:
        call_fn()
    except Exception as exc:
        raised = type(exc).__name__
    assert raised is not None, f"{label} unexpectedly succeeded"
    lc1, fb1, _ = disp._fast_stats()
    assert fb1 == fb0 + 1, f"{label} did not delegate pre-submission"
    assert lc1 == lc0, f"{label} incremented fast launch_count!"
    assert bridge.launch_count() == bc0, f"{label} submitted GPU bridge launch!"

# Subsequent normal TemplateDispatcher calls still hit fast path with 0 fallback
lc_m0, fb_m0, _ = mm_runner._fast_stats()
mo.zero_()
mm_runner(ma, mb, mo)
torch.cuda.synchronize(dev)
assert mm_runner._fast_stats()[0] == lc_m0 + 1 and mm_runner._fast_stats()[1] == fb_m0
torch.testing.assert_close(mo, torch.mm(ma, mb), atol=2e-2, rtol=2e-2)

lc_c0, fb_c0, _ = conv_runner._fast_stats()
co.zero_()
conv_runner(cx, cw, co)
torch.cuda.synchronize(dev)
assert conv_runner._fast_stats()[0] == lc_c0 + 1 and conv_runner._fast_stats()[1] == fb_c0
torch.testing.assert_close(co, F.conv2d(cx, cw, padding=1), atol=3e-2, rtol=3e-2)

print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res == {"ok": True}


def test_zah3_concurrent_multi_stream_bridged_families_and_dynamic_registration(
    tmp_path,
):
    """Per-stream CubeCL server locking (zah.3): 4 GIL-free threads on distinct
    CUDA streams concurrently launch bridged reductions, composed LayerNorm,
    scan, and sort while a 5th thread registers unseen external buffers on its
    own stream, verifying exact numerical accuracy and zero fast-path fallbacks
    on warm threads."""
    code = """
import sys, threading
import torch
import torch.nn.functional as F
import cubecl_torch.inductor as ci
from cubecl_torch.testing.harnesses.dispatch_benchmark import _compile_and_capture, _ordered_ln_tensors

assert not sys._is_gil_enabled(), "expected free-threaded PYTHON_GIL=0"
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)

# Compile and warm up one representative per bridged family.
x = torch.randn((32, 1024), device=dev, dtype=torch.float32)
w = torch.randn((1024,), device=dev, dtype=torch.float32)
b = torch.randn((1024,), device=dev, dtype=torch.float32)

_, ak_sum = _compile_and_capture(torch, ci.compile_backend, lambda a: a.sum(dim=-1), (x,), device=dev)
_, ak_ln = _compile_and_capture(
    torch, ci.compile_backend,
    lambda a, wt, bs: F.layer_norm(a, (a.shape[-1],), wt, bs, 1e-5),
    (x, w, b), device=dev,
)
_, ak_scan = _compile_and_capture(torch, ci.compile_backend, lambda a: torch.cumsum(a, dim=-1), (x,), device=dev)
_, ak_sort = _compile_and_capture(torch, ci.compile_backend, lambda a: torch.sort(a, dim=-1).values, (x[:, :256].contiguous(),), device=dev)

# Pre-warm once on default stream.
ak_sum((), x, torch.empty((32,), device=dev))
ak_ln((), *_ordered_ln_tensors(ak_ln.semantic, x, w, b, torch.empty_like(x), torch.empty((32, 1), device=dev), torch.empty((32, 1), device=dev)))
ak_scan((), x, torch.empty_like(x))
ak_sort((), x[:, :256].contiguous(), torch.empty((32, 256), device=dev))
torch.cuda.synchronize(dev)

streams = [torch.cuda.Stream(device=dev) for _ in range(5)]
xs = [torch.randn((32, 1024), device=dev, dtype=torch.float32) for _ in range(4)]
xs_sort = [torch.randn((32, 256), device=dev, dtype=torch.float32) for _ in range(4)]
outs_sum = [torch.empty((32,), device=dev) for _ in range(4)]
outs_ln = [
    (torch.empty_like(xs[i]), torch.empty((32, 1), device=dev), torch.empty((32, 1), device=dev))
    for i in range(4)
]
outs_scan = [torch.empty_like(xs[i]) for i in range(4)]
outs_sort = [torch.empty((32, 256), device=dev) for _ in range(4)]

# Bind each worker stream and warm its external handles once.
for i in range(4):
    with torch.cuda.stream(streams[i]):
        ak_sum((), xs[i], outs_sum[i])
        ak_ln((), *_ordered_ln_tensors(ak_ln.semantic, xs[i], w, b, *outs_ln[i]))
        ak_scan((), xs[i], outs_scan[i])
        ak_sort((), xs_sort[i], outs_sort[i])
torch.cuda.synchronize(dev)

fb_before = {
    "sum": ak_sum._fast_stats()[2],
    "ln": ak_ln._fast_stats()[2],
    "scan": ak_scan._fast_stats()[2],
    "sort": ak_sort._fast_stats()[2],
}

barrier = threading.Barrier(5)
errors = []

def warm_worker(i):
    try:
        torch.cuda.set_device(dev)
        with torch.cuda.stream(streams[i]):
            ln_args = _ordered_ln_tensors(ak_ln.semantic, xs[i], w, b, *outs_ln[i])
            barrier.wait()
            for _ in range(60):
                ak_sum((), xs[i], outs_sum[i])
                ak_ln((), *ln_args)
                ak_scan((), xs[i], outs_scan[i])
                ak_sort((), xs_sort[i], outs_sort[i])
    except BaseException as exc:
        errors.append(exc)
        barrier.abort()

def registrar_worker():
    try:
        torch.cuda.set_device(dev)
        with torch.cuda.stream(streams[4]):
            barrier.wait()
            # Hold live references across iterations so PyTorch's caching
            # allocator hands out distinct device pointers every step,
            # continuously exercising external-handle registration on stream 4
            # while streams 0..3 hammer warm paths.
            kept = []
            for _ in range(40):
                fresh_x = torch.randn((32, 1024), device=dev, dtype=torch.float32)
                fresh_o = torch.empty((32,), device=dev, dtype=torch.float32)
                ak_sum((), fresh_x, fresh_o)
                kept.append((fresh_x, fresh_o))
            streams[4].synchronize()
            for fresh_x, fresh_o in kept:
                torch.testing.assert_close(
                    fresh_o, fresh_x.sum(dim=-1), rtol=1e-4, atol=1e-4
                )
            kept.clear()
    except BaseException as exc:
        errors.append(exc)
        barrier.abort()

pool = [threading.Thread(target=warm_worker, args=(i,)) for i in range(4)]
pool.append(threading.Thread(target=registrar_worker))
for t in pool:
    t.start()
for t in pool:
    t.join()
if errors:
    raise errors[0]
torch.cuda.synchronize(dev)

for i in range(4):
    torch.testing.assert_close(outs_sum[i], xs[i].sum(dim=-1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        outs_ln[i][0], F.layer_norm(xs[i], (1024,), w, b, 1e-5), rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(outs_scan[i], torch.cumsum(xs[i], dim=-1), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(outs_sort[i], torch.sort(xs_sort[i], dim=-1).values, rtol=0, atol=0)

assert ak_sum._fast_stats()[2] == fb_before["sum"]
assert ak_ln._fast_stats()[2] == fb_before["ln"]
assert ak_scan._fast_stats()[2] == fb_before["scan"]
assert ak_sort._fast_stats()[2] == fb_before["sort"]

print(json.dumps({"ok": True}))
"""
    res = run_python(code, tmp_path)
    assert res == {"ok": True}
