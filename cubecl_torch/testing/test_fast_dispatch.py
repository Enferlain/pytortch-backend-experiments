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
from cubecl_torch.testing.dispatch_benchmark import _compile_and_capture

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
from cubecl_torch.testing.dispatch_benchmark import _compile_and_capture

dev = torch.device("cuda")
# IEEE-754: (-0.0) + (+0.0) == +0.0 (sign bit 0); (-0.0) + (-0.0) == -0.0 (sign bit 1)
x = torch.full((32, 256), -0.0, device=dev, dtype=torch.float32)

c_fn, ak = _compile_and_capture(
    torch, ci.compile_backend, lambda a, s: a + s, (x, 0.0), device=dev, dynamic=True
)
# Warm both +0.0 and -0.0 into fast contracts
for _ in range(4):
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
from cubecl_torch.testing.dispatch_benchmark import _compile_and_capture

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
from cubecl_torch.testing.dispatch_benchmark import _compile_and_capture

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
# Zero stage5_fn_ptr must be rejected
assert raw_d._fast_register_native(
    0, 1, ln, (), (16, 16, 16), specs, hval, 0, grid, blk, sh, mt, rec, 1, None
) is False
published_stale = ak._fast_register_native(
    old_ver, 1, ln, (), (16, 16, 16), specs, hval, s5ptr, grid, blk, sh, mt, rec, 1, lk
)
assert published_stale is False, "stale-generation publication succeeded!"
assert ak._fast_stats()[3] == 0

# 3. Post-submission EXEC_ERROR (null handle -> stage5_launch returns -1) must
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
for _ in range(4):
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
for _ in range(4):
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
from cubecl_torch.testing.dispatch_benchmark import _compile_and_capture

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
from cubecl_torch.testing.dispatch_benchmark import _compile_and_capture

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
from cubecl_torch.testing.dispatch_benchmark import _compile_and_capture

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
