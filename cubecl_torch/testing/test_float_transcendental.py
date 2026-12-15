"""Transcendental float math tests (OpenSpec transcendental-float-math,
spec float-transcendental, bead 4x9.3).

Qualifies all 23 newly supported transcendental operations across float32,
float16, and bfloat16:
- Bit-exact parity with eager CUDA on every non-NaN element (including sigmoid,
  subnormals where Triton's FTZ is wrong, exp2 subnormal outputs, erfc tails,
  lgamma poles/subnormals, pow C99 identities, atan2 quadrant cuts, hypot
  overflow-safe scaling) and exact NaN classification agreement.
- Paired accuracy against float64 truth matching or beating Inductor+Triton.
- Sigmoid semantic dtype preservation with zero intermediate FP16/BF16 rounding
  inside fused computation chains (verified in generated CUDA source and bits).
- Constant-folded versus actual GPU runtime evaluation across signed zeros,
  subnormals, infinities, NaNs, domain boundaries, and unfolded erf/erfc/erfinv/lgamma.
- Shared semantic replay across pointwise, fused reduction, composed reduction,
  RNG, and indirect kernels, plus composite activations and non-float/float64 rejection.
"""

import pytest
import torch

from cubecl_torch.testing import transcendental_reference as ref
from cubecl_torch.testing.fixtures import run_python

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

CASES = ref.cases()


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    """Compile and run all 69 cases through CubeCL in one subprocess."""
    tmp = tmp_path_factory.mktemp("transcendental")
    out = tmp / "ours.pt"
    run_python(ref.compile_code([c["name"] for c in CASES], out), tmp)
    ours = torch.load(out)
    data = torch.load(ref.DATA)["cases"]
    rows = {}
    for case in CASES:
        assert ours[case["name"]] is not None, f"{case['name']}: input digest changed"
        rows[case["name"]] = (
            ref.case_inputs(case),
            ours[case["name"]],
            data[case["name"]],
        )
    return rows


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_bit_exact_eager_and_no_worse_than_triton_vs_f64(compiled, case):
    """Every op matches eager CUDA bit for bit on non-NaN elements, agrees on
    NaN classification, and matches or beats Inductor+Triton against float64."""
    name = case["name"]
    _, ours, record = compiled[name]
    eager = record["eager"]
    triton_out = record["output"]
    truth = record["truth"]

    # 1. Bit-exact parity with eager CUDA (NaN payload left open).
    eager_diff = ref.differences(ours, eager)
    assert eager_diff["nan_mismatch"] == [], f"{name}: NaN mismatch vs eager"
    assert eager_diff["values"] == [], (
        f"{name}: {len(eager_diff['values'])} bit diffs vs eager "
        f"(first indices: {eager_diff['values'][:5]})"
    )

    # 2. Paired ULP accuracy against float64 truth on finite values.
    finite = ours.isfinite() & triton_out.isfinite() & truth.isfinite()
    if finite.any():
        ours_ulp = ref.ulp_distance(ours[finite], truth[finite])
        trit_ulp = ref.ulp_distance(triton_out[finite], truth[finite])
        # Paired check: CubeCL's mean and max ULP error must not exceed Triton's
        # beyond 1 ULP library noise, and strictly beat Triton on FTZ/sigmoid cases.
        ours_mean = float(ours_ulp.double().mean().item())
        trit_mean = float(trit_ulp.double().mean().item())
        ours_max = int(ours_ulp.max().item())
        trit_max = int(trit_ulp.max().item())
        assert ours_mean <= trit_mean + 0.05, (
            f"{name}: CubeCL mean ULP ({ours_mean:.4f}) worse than Triton ({trit_mean:.4f})"
        )
        assert ours_max <= trit_max + 1, (
            f"{name}: CubeCL max ULP ({ours_max}) worse than Triton ({trit_max})"
        )
        if case["op"] == "sigmoid" and case["dtype"] == torch.float32:
            assert ours_mean < trit_mean, (
                f"{name}: expected CubeCL sigmoid ({ours_mean:.4f}) to beat Triton ({trit_mean:.4f})"
            )
            assert int((ours_ulp > 1).sum().item()) < int((trit_ulp > 1).sum().item())

    # 3. Verify subnormal preservation on float32 where Triton's FTZ is wrong.
    if case["dtype"] == torch.float32 and case["op"] in (
        "exp2",
        "expm1",
        "log1p",
        "tan",
        "tanh",
        "sinh",
        "asin",
        "asinh",
        "atanh",
        "erf",
        "lgamma",
        "pow",
        "atan2",
    ):
        trit_vs_eager = ref.differences(triton_out, eager)["values"]
        assert trit_vs_eager, f"{name}: expected recorded Triton FTZ/libdevice diffs"


def test_sigmoid_fused_fp16_bf16_has_no_intermediate_rounding(tmp_path):
    """Verify CubeCLOps.sigmoid keeps float32 compute inside fused fp16/bf16
    chains with zero intermediate half/bf16 narrowing in generated CUDA and outputs."""
    code = """
import pathlib

out = {}
for dt_name in ("float16", "bfloat16"):
    dt = getattr(torch, dt_name)
    # Construct values where intermediate rounding of sigmoid(x) to fp16/bf16
    # changes the rounded result of `sigmoid(x) * y + z` and `F.silu(x)`.
    x = torch.linspace(-4.0, 4.0, 1024, device="cuda", dtype=dt)
    y = torch.full_like(x, 3.0)
    z = torch.full_like(x, -0.5)

    def fused_chain(x, y, z):
        return torch.sigmoid(x) * y + z

    torch._dynamo.reset()
    before_files = set(pathlib.Path(os.environ["CUBECL_TORCH_CACHE_DIR"]).rglob("*.cu"))
    got_chain = torch.compile(fused_chain, backend=ci.compile_backend)(x, y, z)
    after_files = set(pathlib.Path(os.environ["CUBECL_TORCH_CACHE_DIR"]).rglob("*.cu"))
    new_cu = sorted(after_files - before_files)
    cu_src = "\\n".join(p.read_text() for p in new_cu)

    # Exact single-rounding reference: compute sigmoid and affine op in float32,
    # round once at store.
    sig_f32 = torch.sigmoid(x.float())
    want_single_round = (sig_f32 * y.float() + z.float()).to(dt)
    double_rounded = (sig_f32.to(dt).float() * y.float() + z.float()).to(dt)
    differs_if_narrowed = int((want_single_round != double_rounded).sum().item())

    # Also verify F.silu in fused chain matches single-rounded float32 compute.
    torch._dynamo.reset()
    got_silu = torch.compile(torch.nn.functional.silu, backend=ci.compile_backend)(x)
    want_silu = (x.float() * sig_f32).to(dt)

    # Inspect the semantic descriptor directly: verify zero intermediate cast to
    # float16/bfloat16 before the final store, and verify scalar baseline CUDA
    # has __fdiv_rn + exp and only the final store cast.
    sem = json.loads((new_cu[0].parent / "semantic.json").read_text())
    narrow_ops = [
        op for op in sem["ops"]
        if op["op"] == "cast" and op["dtype"] == dt_name
    ]
    # The only narrowing cast must be the single cast immediately feeding the final store.
    store_op = [op for op in sem["ops"] if op["op"] == "store"][0]
    only_store_cast = (
        len(narrow_ops) == 1 and store_op["args"] == [narrow_ops[0]["id"]]
    )
    out[dt_name] = {
        "matches_single_round": bool(torch.equal(got_chain, want_single_round)),
        "differs_if_narrowed": differs_if_narrowed,
        "silu_matches_single_round": bool(torch.equal(got_silu, want_silu)),
        "has_div_rn": "__fdiv_rn(" in cu_src,
        "has_exp": "exp(" in cu_src,
        "only_store_cast": only_store_cast,
        "narrow_cast_ops": len(narrow_ops),
        "cu_files": len(new_cu),
    }
print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    for dt_name in ("float16", "bfloat16"):
        row = result[dt_name]
        assert row["cu_files"] >= 1, row
        assert row["differs_if_narrowed"] > 0, (
            f"{dt_name}: test inputs failed to distinguish single vs double rounding"
        )
        assert row["matches_single_round"] is True, row
        assert row["silu_matches_single_round"] is True, row
        assert row["has_div_rn"] is True, row
        assert row["has_exp"] is True, row
        assert row["only_store_cast"] is True, row


def test_constant_folded_vs_gpu_runtime_evaluation(tmp_path):
    """Compare cubecl-ir constant folding against actual GPU runtime execution
    through the descriptor compiler across specials, signed zeros, subnormals,
    infinities, NaNs, domain boundaries, and unfolded erf/erfc/erfinv/lgamma."""
    code = """
import math, struct
from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.runtime.launch import LoadedKernel

def jval(x):
    if math.isnan(x): return "nan"
    if math.isinf(x): return "inf" if x > 0 else "-inf"
    return float(x)

def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]

def make_desc(op, const_vals=None):
    # If const_vals is provided, emit constant operand(s); otherwise load from input buffer(s).
    arity = 2 if op in ("pow", "atan2", "hypot") else 1
    buffers = []
    ops = []
    if const_vals is None:
        for i in range(arity):
            buffers.append({"dtype": "float32", "access": "read", "size": [{"op": "constant", "value": 1}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}})
            ops.append({"id": f"x{i}", "op": "load", "args": [], "buffer": i, "index": {"op": "linear"}, "dtype": "float32", "semantic_dtype": "float32"})
    else:
        for i, v in enumerate(const_vals):
            ops.append({"id": f"x{i}", "op": "constant", "args": [], "value": jval(v), "dtype": "float32", "semantic_dtype": "float32"})
    out_buf = len(buffers)
    buffers.append({"dtype": "float32", "access": "write", "size": [{"op": "constant", "value": 1}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}})
    ops.append({"id": "y", "op": op, "args": [f"x{i}" for i in range(arity)], "dtype": "float32", "semantic_dtype": "float32"})
    ops.append({"op": "store", "args": ["y"], "buffer": out_buf, "index": {"op": "linear"}, "dtype": "float32", "semantic_dtype": "float32"})
    return {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": {"op": "constant", "value": 1},
        "scalars": [],
        "buffers": buffers,
        "ops": ops,
    }

plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
tiny_sub = struct.unpack("<f", struct.pack("<I", 1))[0]

def run_desc(desc, inputs):
    comp = compile_descriptor(desc, plan)
    kern = LoadedKernel(comp.artifact)
    out_t = torch.empty(1, device="cuda", dtype=torch.float32)
    kern((), *inputs, out_t)
    torch.cuda.synchronize()
    return out_t.item(), (comp.directory / "kernel.cu").read_text()

unary_cases = [
    ("exp2", [-0.0, 0.0, -130.0, -149.0, -150.0, float("-inf"), float("inf"), float("nan"), 0.5]),
    ("expm1", [-0.0, 0.0, -tiny_sub, tiny_sub, float("-inf"), float("inf"), float("nan"), 0.5]),
    ("log2", [0.0, -0.0, -1.0, 1.0, tiny_sub, float("inf"), float("nan"), 2.5]),
    ("log10", [0.0, -0.0, -1.0, 1.0, 1000.0, tiny_sub, float("inf"), float("nan"), 2.5]),
    ("log1p", [-0.0, 0.0, -tiny_sub, tiny_sub, -1.0, -2.0, float("inf"), float("nan"), 0.5]),
    ("tan", [-0.0, 0.0, -tiny_sub, tiny_sub, float("inf"), float("nan"), 1.0]),
    ("tanh", [-0.0, 0.0, -tiny_sub, tiny_sub, float("-inf"), float("inf"), float("nan"), 0.5]),
    ("sinh", [-0.0, 0.0, -tiny_sub, tiny_sub, float("-inf"), float("inf"), float("nan"), 1.0]),
    ("cosh", [-0.0, 0.0, float("-inf"), float("inf"), float("nan"), 1.0]),
    ("asin", [-0.0, 0.0, -tiny_sub, tiny_sub, -1.0, 1.0, 2.0, float("nan"), 0.5]),
    ("acos", [-1.0, 1.0, 2.0, float("nan"), 0.5]),
    ("atan", [-0.0, 0.0, -tiny_sub, tiny_sub, float("-inf"), float("inf"), float("nan"), 1.5]),
    ("asinh", [-0.0, 0.0, -tiny_sub, tiny_sub, float("-inf"), float("inf"), float("nan"), 1.0]),
    ("acosh", [1.0, 0.5, float("inf"), float("nan"), 1.5]),
    ("atanh", [-0.0, 0.0, -tiny_sub, tiny_sub, -1.0, 1.0, 2.0, float("nan"), 0.5]),
    ("erf", [-0.0, 0.0, -tiny_sub, tiny_sub, float("-inf"), float("inf"), float("nan"), 0.5]),
    ("erfc", [0.0, 6.0, float("-inf"), float("inf"), float("nan"), 0.5]),
    ("erfinv", [-0.0, 0.0, -1.0, 1.0, 2.0, float("nan"), 0.5]),
    ("lgamma", [0.0, -1.0, -2.0, tiny_sub, float("-inf"), float("inf"), float("nan"), 0.5]),
]

mismatches = []
unfolded_checks = {}
folded_checks = {}
for op, vals in unary_cases:
    rt_desc = make_desc(op, None)
    rt_comp = compile_descriptor(rt_desc, plan)
    rt_kern = LoadedKernel(rt_comp.artifact)
    for v in vals:
        inp = torch.tensor([v], device="cuda", dtype=torch.float32)
        rt_out = torch.empty(1, device="cuda", dtype=torch.float32)
        rt_kern((), inp, rt_out)
        torch.cuda.synchronize()
        rv = rt_out.item()

        cv, cu = run_desc(make_desc(op, [v]), [])
        if op in ("erf", "erfc", "erfinv", "lgamma") and v == 0.5:
            unfolded_checks[op] = f"{op}(" in cu
        elif op not in ("erf", "erfc", "erfinv", "lgamma") and v == vals[-1]:
            folded_checks[op] = f"{op}(" not in cu

        if math.isnan(rv) and math.isnan(cv):
            continue
        rb, cb = f32_bits(rv), f32_bits(cv)
        exact_point = (
            not math.isfinite(rv)
            or rv == 0.0
            or abs(v) <= tiny_sub
            or (op == "exp2" and v in (-130.0, -149.0, -150.0))
            or (op == "log10" and v == 1000.0)
            or (
                op in ("log2", "log10", "log1p", "asin", "acos", "acosh", "atanh", "erfinv", "lgamma")
                and v in (-1.0, 1.0)
            )
        )
        if exact_point:
            if rb != cb:
                mismatches.append((op, v, hex(rb), hex(cb)))
        else:
            # Finite glibc const_eval vs CUDA libm: <= 1 ULP.
            if abs(rb - cb) > 1:
                mismatches.append((op, v, hex(rb), hex(cb)))

binary_cases = [
    ("pow", [(1.0, float("nan")), (float("nan"), 0.0), (float("nan"), -0.0), (-1.0, float("inf")), (-2.0, 0.5), (-0.0, -3.0), (-0.0, -2.0), (2.5, 1.5)]),
    ("atan2", [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0), (float("inf"), float("inf")), (-2.0, 1.0)]),
    ("hypot", [(float("inf"), float("nan")), (float("-inf"), float("nan")), (-0.0, -0.0), (3.0, 4.0)]),
]
for op, pairs in binary_cases:
    rt_desc = make_desc(op, None)
    rt_comp = compile_descriptor(rt_desc, plan)
    rt_kern = LoadedKernel(rt_comp.artifact)
    for a, b in pairs:
        ta = torch.tensor([a], device="cuda", dtype=torch.float32)
        tb = torch.tensor([b], device="cuda", dtype=torch.float32)
        rt_out = torch.empty(1, device="cuda", dtype=torch.float32)
        rt_kern((), ta, tb, rt_out)
        torch.cuda.synchronize()
        rv = rt_out.item()

        cv, cu = run_desc(make_desc(op, [a, b]), [])
        if (a, b) == pairs[-1]:
            folded_checks[op] = f"{op}(" not in cu and (op != "pow" or "powf(" not in cu)
        if math.isnan(rv) and math.isnan(cv):
            continue
        rb, cb = f32_bits(rv), f32_bits(cv)
        if not math.isfinite(rv) or rv == 0.0 or not (math.isfinite(a) and math.isfinite(b)):
            if rb != cb:
                mismatches.append((op, (a, b), hex(rb), hex(cb)))
        else:
            if abs(rb - cb) > 1:
                mismatches.append((op, (a, b), hex(rb), hex(cb)))

print(json.dumps({"mismatches": mismatches, "unfolded": unfolded_checks, "folded": folded_checks}))
"""
    result = run_python(code, tmp_path)
    assert result["mismatches"] == [], result["mismatches"]
    assert result["unfolded"] == {
        "erf": True,
        "erfc": True,
        "erfinv": True,
        "lgamma": True,
    }, result["unfolded"]
    assert len(result["folded"]) == 18 and all(result["folded"].values()), result[
        "folded"
    ]


def test_shared_replay_across_all_kernel_classes_and_activations(tmp_path):
    """Verify transcendental ops execute through CubeCL via shared semantic
    replay across pointwise activations, CubeK fused reductions, CubeK composed
    reductions (epilogue and Stage-0 prologue), indirect gathers, and RNG."""
    code = """
import torch.nn.functional as F
from cubecl_torch.inductor import tuning
from cubecl_torch.runtime import bridge
from cubecl_torch.testing.fixtures import native_launches

seen_kernels = []
orig_call = tuning.AutotunedKernel.__call__
def track_call(self, scalars, *tensors):
    res = orig_call(self, scalars, *tensors)
    seen_kernels.append(type(self.last).__name__)
    return res
tuning.AutotunedKernel.__call__ = track_call

g = torch.Generator(device="cuda").manual_seed(42)
x = torch.randn(64, 512, device="cuda", generator=g)
w = torch.randn(512, device="cuda", generator=g)
gate = torch.randn(64, 512, device="cuda", generator=g)
bias = torch.randn(64, 512, device="cuda", generator=g)
idx = torch.randint(0, 64, (128,), device="cuda", generator=g)

def rms_gated(x, w, gate, bias):
    norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    return norm * torch.sigmoid(gate) + torch.tanh(bias)

def ln_tanh(x):
    m = x.mean(-1, keepdim=True)
    v = (x - m).pow(2).mean(-1, keepdim=True)
    return torch.tanh((x - m) * torch.rsqrt(v + 1e-5))

def tanh_ln(x):
    # Transcendental in Stage 0 prologue before multi-reduction barriers.
    y = torch.tanh(x)
    m = y.mean(-1, keepdim=True)
    v = (y - m).pow(2).mean(-1, keepdim=True)
    return (y - m) * torch.rsqrt(v + 1e-5)

cases = {
    "gelu_exact_f32": (lambda t: F.gelu(t, approximate="none"), (x,), 1e-6, 1e-6, 1),
    "gelu_tanh_f32": (lambda t: F.gelu(t, approximate="tanh"), (x,), 1e-6, 1e-6, 1),
    "silu_bf16": (F.silu, (x.bfloat16(),), 1e-2, 1e-2, 1),
    "softplus_f32": (F.softplus, (x,), 1e-6, 1e-6, 1),
    "fused_tanh_sum": (lambda t: torch.tanh(t).sum(-1), (x,), 1e-5, 1e-4, 1),
    "fused_sigmoid_sum": (lambda t: torch.sigmoid(t).sum(-1), (x,), 1e-5, 1e-4, 1),
    "fused_exp2_sum": (lambda t: torch.exp2(t).sum(-1), (x,), 1e-5, 1e-3, 1),
    "composed_exp2_amax": (lambda t: torch.exp2(t).amax(-1), (x,), 1e-6, 1e-6, 1),
    "composed_rms_gated": (rms_gated, (x, w, gate, bias), 1e-5, 1e-4, 1),
    "composed_ln_tanh": (ln_tanh, (x,), 1e-5, 1e-4, 1),
    "composed_tanh_ln": (tanh_ln, (x,), 1e-5, 1e-4, 1),
    "indirect_erf": (lambda t, i: torch.erf(t[i]), (x, idx), 0.0, 0.0, 1),
    "indirect_lgamma": (lambda t, i: torch.lgamma(t[i].abs() + 0.5), (x, idx), 0.0, 0.0, 1),
}

out = {}
for name, (fn, args, rtol, atol, min_launches) in cases.items():
    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=ci.compile_backend)
    compiled(*args)
    seen_kernels.clear()
    before_total = native_launches()
    before_bridge = bridge.launch_count()
    got = compiled(*args)
    launches = native_launches() - before_total
    bridge_launches = bridge.launch_count() - before_bridge
    want = fn(*args)
    ok = bool(torch.equal(got, want)) if (rtol == 0.0 and atol == 0.0) else bool(torch.allclose(got, want, rtol=rtol, atol=atol))
    out[name] = {
        "ok": ok,
        "launches": launches,
        "bridge_launches": bridge_launches,
        "kernels": list(seen_kernels),
        "min_launches": min_launches,
    }

# RNG kernel with transcendental consumer.
torch._dynamo.reset()
rng_fn = torch.compile(lambda t: torch.tanh(torch.rand_like(t)), backend=ci.compile_backend)
rng_fn(x)
seen_kernels.clear()
before_total = native_launches()
before_bridge = bridge.launch_count()
rng_out = rng_fn(x)
rng_launches = native_launches() - before_total
rng_bridge = bridge.launch_count() - before_bridge
out["rng_tanh"] = {
    "ok": bool(torch.isfinite(rng_out).all() and (rng_out >= 0.0).all() and (rng_out <= 1.0).all()),
    "launches": rng_launches,
    "bridge_launches": rng_bridge,
    "kernels": list(seen_kernels),
    "min_launches": 1,
}
print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    for name, row in result.items():
        assert row["ok"] is True, (name, row)
        assert row["launches"] >= row["min_launches"], (name, row)
        if name.startswith("fused_"):
            assert row["launches"] == 1 and row["bridge_launches"] == 1, (name, row)
            assert row["kernels"] == ["FusedCompiled"], (name, row)
        elif name.startswith("composed_"):
            assert row["launches"] == 1 and row["bridge_launches"] == 1, (name, row)
            assert row["kernels"] == ["ComposedCompiled"], (name, row)


def test_non_float_and_float64_rejected_with_clear_reason(tmp_path):
    """Non-float descriptor ops, Python admission, CubeCLOps.sigmoid, and
    float64 graphs are explicitly rejected naming the op and unsupported dtype."""
    code = """
import types
from dataclasses import dataclass
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V

from cubecl_torch.compiler.build import compile_descriptor
from cubecl_torch.compiler.plan import PhysicalCandidate
from cubecl_torch.inductor import UnsupportedCubeCL, admission
from cubecl_torch.inductor.codegen import CubeCLOps

out = {}
# 1. float64 graph rejected at admission.
x64 = torch.randn(32, device="cuda", dtype=torch.float64)
for op_name in ("tanh", "sigmoid", "erfinv", "pow"):
    torch._dynamo.reset()
    fn = (lambda a: torch.pow(a, a)) if op_name == "pow" else getattr(torch, op_name)
    try:
        torch.compile(fn, backend=ci.compile_backend)(x64)
        out[f"f64_{op_name}"] = "accepted"
    except Exception as err:
        found = err
        while found is not None and not isinstance(found, UnsupportedCubeCL):
            found = getattr(found, "inner_exception", None) or found.__cause__
        out[f"f64_{op_name}"] = str(found)

# 2. Python admission.body_reasons rejects non-float & float64 operands directly.
@dataclass(frozen=True)
class _Dep:
    name: str

class _FakeGraph:
    def __init__(self, dtype):
        self._dtype = dtype
    def get_dtype(self, name):
        return self._dtype if name == "arg0" else torch.float32
    def is_unspec_arg(self, name):
        return name == "arg0" and self._dtype == torch.float64
    def get_buffer(self, name):
        return types.SimpleNamespace(
            get_dtype=lambda: self.get_dtype(name),
            get_layout=lambda: types.SimpleNamespace(size=[16], stride=[1], offset=0),
        )

for op_name in ("sigmoid", "exp2"):
    for bad_dt in (torch.int64, torch.bool, torch.float64):
        graph = torch.fx.Graph()
        ops_arg = graph.placeholder("ops")
        idx = graph.call_module("get_index", args=("index0",))
        loaded = graph.call_method("load", args=(ops_arg, "arg0", idx))
        res = graph.call_method(op_name, args=(ops_arg, loaded))
        stored = graph.call_method("store", args=(ops_arg, "buf0", idx, res, None))
        graph.output(stored)
        fake_body = types.SimpleNamespace(
            indirect_vars=[],
            iter_vars=[],
            indexing_exprs={},
            root_block=types.SimpleNamespace(graph=graph),
            subblocks={},
        )
        fake_node = SchedulerNode.__new__(SchedulerNode)
        fake_node._body = fake_body
        fake_node.is_template = lambda: False
        fake_node.get_ranges = lambda: ([16], [])
        fake_node.read_writes = types.SimpleNamespace(
            reads={_Dep("arg0")}, writes={_Dep("buf0")}
        )
        with V.set_graph_handler(_FakeGraph(bad_dt)):
            reasons = list(admission.body_reasons(fake_node, admission.PATHS["pointwise"]))
        out[f"adm_{op_name}_{bad_dt}"] = reasons

# 3. CubeCLOps.sigmoid direct codegen check rejects non-float operands naming sigmoid & dtype.
for bad_dt in (torch.int32, torch.bool):
    try:
        CubeCLOps.sigmoid(types.SimpleNamespace(semantic_dtype=bad_dt))
        out[f"ops_sigmoid_{bad_dt}"] = "accepted"
    except UnsupportedCubeCL as err:
        out[f"ops_sigmoid_{bad_dt}"] = str(err)

# 4. Integer/bool descriptor ops rejected by semantic validation naming op & dtype.
plan = PhysicalCandidate("scalar_pointwise_baseline").to_dict()
for op_name, ty, val in [("exp2", "int32", 2), ("lgamma", "bool", True), ("hypot", "int64", 3)]:
    arity = 2 if op_name == "hypot" else 1
    desc = {
        "schema": 4,
        "index_dtype": "int64",
        "effects": {"rng": None, "mutation": False},
        "numel": {"op": "constant", "value": 1},
        "scalars": [],
        "buffers": [{"dtype": "int64", "access": "write", "size": [{"op": "constant", "value": 1}], "stride": [{"op": "constant", "value": 1}], "offset": {"op": "constant", "value": 0}}],
        "ops": [
            {"id": "a", "op": "constant", "args": [], "value": val, "dtype": ty, "semantic_dtype": ty},
            {"id": "y", "op": op_name, "args": ["a"] * arity, "dtype": ty, "semantic_dtype": ty},
            {"id": "z", "op": "cast", "args": ["y"], "dtype": "int64", "semantic_dtype": "int64"},
            {"op": "store", "args": ["z"], "buffer": 0, "index": {"op": "linear"}, "dtype": "int64", "semantic_dtype": "int64"},
        ],
    }
    try:
        compile_descriptor(desc, plan)
        out[f"desc_{op_name}_{ty}"] = "accepted"
    except Exception as err:
        out[f"desc_{op_name}_{ty}"] = str(err)

print(json.dumps(out))
"""
    result = run_python(code, tmp_path)
    for op_name in ("tanh", "sigmoid", "erfinv", "pow"):
        msg = result[f"f64_{op_name}"]
        assert "float64" in msg, (op_name, msg)
    for op_name in ("sigmoid", "exp2"):
        for bad_dt in ("torch.int64", "torch.bool", "torch.float64"):
            reasons = result[f"adm_{op_name}_{bad_dt}"]
            assert reasons and any(op_name in r and bad_dt in r for r in reasons), (
                op_name,
                bad_dt,
                reasons,
            )
    for bad_dt in ("torch.int32", "torch.bool"):
        msg = result[f"ops_sigmoid_{bad_dt}"]
        assert "sigmoid" in msg and bad_dt in msg, (bad_dt, msg)
    for op_name, ty in (("exp2", "int32"), ("lgamma", "bool"), ("hypot", "int64")):
        msg = result[f"desc_{op_name}_{ty}"]
        assert op_name in msg and ty in msg, (op_name, ty, msg)
