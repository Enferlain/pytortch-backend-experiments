"""Checkpoint 1 tests for OpenSpec `effects-mutation-scatter` (4z8.9, 4x9.12, MASKED_SCATTER_WITH_INDEX).

Covers:
1. Unified `read_write` / `partial_write` runtime & descriptor contracts:
   - Aliasing (`i != j` read-only refused, disjoint writable allowed, overlapping writable refused, self `read_write` allowed)
   - Warm `_fast_dispatch` hit re-validating aliased storage at identical pointer alignment
   - `layout_is_injective` rejecting broadcast (`stride == 0` with `size > 1`) and overlapping `as_strided`
   - `write_indices_injective_and_confined` rejecting colliding indices (`constant(0)`, `linear % 2`) and undersized targets (`numel = 8` on 4-element linear `read_write` / `partial_write` including `vector_pointwise`)
   - `artifact.repeatable == False` and `prepared()` refusal
   - CubeK bridge legality refusing `read_write` and `partial_write`
2. Extended PTX `atomic_add` dtypes (`f32`, `f64`, `f16`, `i32`, `i64`) + `sm_90` `bfloat16` capability gating before cache lookup + offline `compute_90` PTX emission (`red.relaxed.gpu.add.noftz.bf16`) + non-atomic partial-index scatters (`index_put_(accumulate=False)`, `scatter_(reduce=None)`, `scatter_reduce(sum, include_self=False)`).
3. User-visible mutations (`4z8.9`), functionalized intermediates (`rms_value.add_(1e-16)`), direct/sliced/transposed/out=/inplace=True (`F.relu`, `F.dropout`), fused AdamW (16B `vector_pointwise`, zero VRAM spike), 16-buffer all-`read_write` kernel, single-buffer & multi-buffer in-place reductions, aliased inputs `fn(t, t)`, unsafe copies (`flip`, `T`), and `x[1:].copy_(x[:-1])` strict refusal.
4. `BackendFeature.MASKED_SCATTER_WITH_INDEX` across partial, all-True, all-False empty-source, and dynamic masks.
"""

import pytest

from cubecl_torch.testing.fixtures import run_python


@pytest.fixture
def cache_dir(tmp_path):
    return tmp_path / "effects-mutation-scatter-cache"


def test_runtime_read_write_partial_write_aliasing_injectivity_and_confinement(
    cache_dir,
):
    code = """
import torch
from cubecl_torch.compiler import build, descriptor
from cubecl_torch.compiler.errors import MalformedDescriptor
from cubecl_torch.runtime import cache as artifact_cache
from cubecl_torch.runtime.launch import LaunchContractError, LoadedKernel
from cubecl_torch.runtime import validation

def _c(v):
    return {"op": "constant", "value": v}

def _s(slot):
    return {"op": "scalar", "slot": slot}

# 1. Pure-Python unit checks for layout_is_injective and write_indices_injective_and_confined.
assert validation.layout_is_injective((16, 64), (64, 1)) is True
assert validation.layout_is_injective((64, 16), (1, 64)) is True
assert validation.layout_is_injective((4, 4), (8, 1)) is True
assert validation.layout_is_injective((1, 64), (0, 1)) is True  # size-1 dim stride 0 ok
assert validation.layout_is_injective((0, 64), (0, 1)) is True  # empty ok
assert validation.layout_is_injective((4, 64), (0, 1)) is False  # broadcast rejected
assert validation.layout_is_injective((4, 4), (1, 1)) is False  # internal overlap rejected
assert validation.layout_is_injective((4, 4), (2, 1)) is False  # internal overlap rejected
assert validation.layout_is_injective((3, 2), (2, 3)) is False  # conservative interleaved rejected

lin = {"op": "linear"}
# Valid linear & sliced indices
assert validation.write_indices_injective_and_confined(
    [{"index": lin, "scope": "linear"}], (16,), (1,), 0, (), 16
) is True
sliced_idx = {
    "op": "add",
    "args": [
        _c(1),
        {"op": "mod", "args": [lin, _c(63)]},
        {"op": "mul", "args": [_c(64), {"op": "floor_div", "args": [lin, _c(63)]}]},
    ],
}
assert validation.write_indices_injective_and_confined(
    [{"index": sliced_idx, "scope": "linear"}], (16, 64), (64, 1), 0, (), 16 * 63
) is True
# Colliding index constant(0) with numel=8 rejected; with numel=1 accepted.
assert validation.write_indices_injective_and_confined(
    [{"index": _c(0), "scope": "linear"}], (8,), (1,), 0, (), 8
) is False
assert validation.write_indices_injective_and_confined(
    [{"index": _c(0), "scope": "linear"}], (), (), 0, (), 1
) is True
# Colliding index linear % 2 with numel=8 rejected.
assert validation.write_indices_injective_and_confined(
    [{"index": {"op": "mod", "args": [lin, _c(2)]}, "scope": "linear"}], (8,), (1,), 0, (), 8
) is False
# Undersized target: numel=8 on 4-element linear buffer rejected.
assert validation.write_indices_injective_and_confined(
    [{"index": lin, "scope": "linear"}], (4,), (1,), 0, (), 8
) is False
# Padding gap: numel=16 linear on (4, 4) stride (8, 1) rejected.
assert validation.write_indices_injective_and_confined(
    [{"index": lin, "scope": "linear"}], (4, 4), (8, 1), 0, (), 16
) is False
# Multiple distinct partial_write mappings (linear and linear + 1 over numel=4 into size 5)
# pass individually but race across threads -> must be rejected (F01); identical mappings ok.
lin_plus_1 = {"op": "add", "args": [lin, _c(1)]}
assert validation.write_indices_injective_and_confined(
    [{"index": lin, "scope": "linear"}, {"index": lin, "scope": "linear"}],
    (5,), (1,), 0, (), 4,
) is True
assert validation.write_indices_injective_and_confined(
    [{"index": lin, "scope": "linear"}, {"index": lin_plus_1, "scope": "linear"}],
    (5,), (1,), 0, (), 4,
) is False

# 2. Direct LoadedKernel GPU contract tests for read_write (vector_pointwise) and partial_write.
store = artifact_cache.ArtifactCache()
rw_desc = {
    "schema": 4,
    "index_dtype": "int64",
    "numel": _s(0),
    "effects": {"rng": None, "mutation": False},
    "scalars": [
        {"id": 0, "dtype": "int64", "positive": True},
        {"id": 1, "dtype": "int64", "positive": True},
    ],
    "buffers": [
        {"access": "read", "dtype": "float32", "size": [_s(0)], "stride": [_c(1)], "offset": _c(0)},
        {"access": "read_write", "dtype": "float32", "size": [_s(1)], "stride": [_c(1)], "offset": _c(0)},
    ],
    "ops": [
        {"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"id": "v1", "op": "load", "args": [], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"id": "v2", "op": "add", "args": ["v0", "v1"], "dtype": "float32", "semantic_dtype": "float32"},
        {"op": "store", "args": ["v2"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
    ],
}
vec_plan = {
    "version": 2,
    "strategy": "vector_pointwise",
    "workgroup": [256, 1, 1],
    "vector_width": 4,
    "elements_per_unit": 1,
    "outputs_per_workgroup": 1,
    "plane_width": 0,
}
compiled = build.compile_descriptor(rw_desc, vec_plan, device=0, cache=store)
assert compiled.artifact.repeatable is False
lk = LoadedKernel(compiled.artifact, device=0)

a = torch.arange(16, device="cuda", dtype=torch.float32)
b = torch.ones(16, device="cuda", dtype=torch.float32) * 3.0
# Valid launch mutates b in place.
lk((16, 16), a, b)
assert torch.equal(b, a + 3.0)

# prepared() refused when repeatable is False.
try:
    with lk.prepared((16, 16), a, b):
        pass
    raise AssertionError("prepared() should have raised for non-repeatable read_write kernel")
except ValueError as e:
    assert "pure" in str(e).lower()

# Aliasing between read buffer 0 and read_write buffer 1 refused.
try:
    lk((16, 16), b, b)
    raise AssertionError("aliased read + read_write launch should have raised")
except LaunchContractError as e:
    assert e.kind == "alias"

# Undersized read_write buffer (numel=16 > size=8) refused before GPU launch!
small_b = torch.ones(8, device="cuda", dtype=torch.float32)
try:
    lk((16, 8), a, small_b)
    raise AssertionError("undersized read_write target should have raised")
except LaunchContractError as e:
    assert e.kind == "layout"
    assert "injective and confined" in str(e), str(e)

# Direct LoadedKernel GPU test for undersized partial_write target (including vector_pointwise)!
pw_desc = {
    "schema": 4,
    "index_dtype": "int64",
    "numel": _s(0),
    "effects": {"rng": None, "mutation": False},
    "scalars": [
        {"id": 0, "dtype": "int64", "positive": True},
        {"id": 1, "dtype": "int64", "positive": True},
    ],
    "buffers": [
        {"access": "read", "dtype": "float32", "size": [_s(0)], "stride": [_c(1)], "offset": _c(0)},
        {"access": "write", "partial_write": True, "dtype": "float32", "size": [_s(1)], "stride": [_c(1)], "offset": _c(0)},
    ],
    "ops": [
        {"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"op": "store", "args": ["v0"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
    ],
}
compiled_pw = build.compile_descriptor(pw_desc, vec_plan, device=0, cache=store)
assert compiled_pw.artifact.repeatable is False
lk_pw = LoadedKernel(compiled_pw.artifact, device=0)
pw_dst = torch.zeros(24, device="cuda", dtype=torch.float32)
lk_pw((16, 24), a, pw_dst)
assert torch.equal(pw_dst[:16], a) and torch.equal(pw_dst[16:], torch.zeros(8, device="cuda"))
try:
    lk_pw((16, 8), a, small_b)
    raise AssertionError("undersized partial_write target should have raised")
except LaunchContractError as e:
    assert e.kind == "layout"
    assert "injective and confined" in str(e), str(e)

# Descriptor & runtime negative regression (F01): two distinct partial_write store
# mappings (`linear` and `linear + 1` over numel=4 into 5-element destination) are
# refused by both descriptor.validate and LoadedKernel runtime validation.
pw_race_desc = {
    "schema": 4,
    "index_dtype": "int64",
    "numel": _c(4),
    "effects": {"rng": None, "mutation": False},
    "scalars": [],
    "buffers": [
        {"access": "read", "dtype": "float32", "size": [_c(4)], "stride": [_c(1)], "offset": _c(0)},
        {"access": "write", "partial_write": True, "dtype": "float32", "size": [_c(5)], "stride": [_c(1)], "offset": _c(0)},
    ],
    "ops": [
        {"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"op": "store", "args": ["v0"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"op": "store", "args": ["v0"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": lin_plus_1},
    ],
}
try:
    descriptor.validate(pw_race_desc)
    raise AssertionError("distinct partial_write store mappings should fail descriptor.validate")
except MalformedDescriptor as e:
    assert "multiple distinct store index expressions" in str(e), str(e)

# Multi-output regression where the partial_write buffer is NOT last (buffer 1 of 3,
# followed by a plain write buffer 2): descriptor.validate must check buffers[i], not last b.
pw_nonlast_race_desc = {
    "schema": 4,
    "index_dtype": "int64",
    "numel": _c(4),
    "effects": {"rng": None, "mutation": False},
    "scalars": [],
    "buffers": [
        {"access": "read", "dtype": "float32", "size": [_c(4)], "stride": [_c(1)], "offset": _c(0)},
        {"access": "write", "partial_write": True, "dtype": "float32", "size": [_c(5)], "stride": [_c(1)], "offset": _c(0)},
        {"access": "write", "dtype": "float32", "size": [_c(4)], "stride": [_c(1)], "offset": _c(0)},
    ],
    "ops": [
        {"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"op": "store", "args": ["v0"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"op": "store", "args": ["v0"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": lin_plus_1},
        {"op": "store", "args": ["v0"], "buffer": 2, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
    ],
}
try:
    descriptor.validate(pw_nonlast_race_desc)
    raise AssertionError("non-last partial_write buffer with distinct store mappings should fail")
except MalformedDescriptor as e:
    assert "multiple distinct store index expressions on partial_write buffer 1" in str(e), str(e)

# Even with a hand-constructed artifact bypassing descriptor.validate, LoadedKernel refuses it.
from dataclasses import replace
art_pw_race = replace(
    compiled_pw.artifact,
    tensors=(
        compiled_pw.artifact.tensors[0],
        replace(
            compiled_pw.artifact.tensors[1],
            write_indices=(
                {"index": lin, "scope": "linear"},
                {"index": lin_plus_1, "scope": "linear"},
            ),
        ),
    ),
)
lk_pw_race = LoadedKernel(art_pw_race, device=0)
a4 = torch.arange(4, device="cuda", dtype=torch.float32)
d5 = torch.zeros(5, device="cuda", dtype=torch.float32)
try:
    lk_pw_race((4, 5), a4, d5)
    raise AssertionError("LoadedKernel should refuse multiple distinct partial_write mappings")
except LaunchContractError as e:
    assert e.kind == "layout"
    assert "injective and confined" in str(e), str(e)

# Broadcast / overlapping writable view refused before GPU launch!
rw_2d_desc = {
    "schema": 4,
    "index_dtype": "int64",
    "numel": _c(16),
    "effects": {"rng": None, "mutation": False},
    "scalars": [
        {"id": 0, "dtype": "int64", "positive": False},
        {"id": 1, "dtype": "int64", "positive": False},
    ],
    "buffers": [
        {"access": "read_write", "dtype": "float32", "size": [_c(4), _c(4)], "stride": [_s(0), _s(1)], "offset": _c(0)},
    ],
    "ops": [
        {"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"id": "c1", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0},
        {"id": "v1", "op": "add", "args": ["v0", "c1"], "dtype": "float32", "semantic_dtype": "float32"},
        {"op": "store", "args": ["v1"], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
    ],
}
scalar_plan = {
    "version": 2,
    "strategy": "scalar_pointwise_baseline",
    "workgroup": [256, 1, 1],
    "vector_width": 1,
    "elements_per_unit": 1,
    "outputs_per_workgroup": 1,
    "plane_width": 0,
}
lk_2d = LoadedKernel(build.compile_descriptor(rw_2d_desc, scalar_plan, device=0, cache=store).artifact, device=0)
bcast = torch.ones(4, device="cuda", dtype=torch.float32).expand(4, 4)
try:
    lk_2d((0, 1), bcast)
    raise AssertionError("broadcast read_write view should have raised")
except LaunchContractError as e:
    assert e.kind == "layout"
    assert "non-injective" in str(e), str(e)

overlap = torch.ones(16, device="cuda", dtype=torch.float32).as_strided((4, 4), (1, 1))
try:
    lk_2d((1, 1), overlap)
    raise AssertionError("overlapping as_strided read_write view should have raised")
except LaunchContractError as e:
    assert e.kind == "layout"

# Disjoint distinct read_write views over shared storage allowed; overlapping distinct read_write views refused.
rw_pair_desc = {
    "schema": 4,
    "index_dtype": "int64",
    "numel": _c(8),
    "effects": {"rng": None, "mutation": False},
    "scalars": [],
    "buffers": [
        {"access": "read_write", "dtype": "float32", "size": [_c(8)], "stride": [_c(1)], "offset": _c(0)},
        {"access": "read_write", "dtype": "float32", "size": [_c(8)], "stride": [_c(1)], "offset": _c(0)},
    ],
    "ops": [
        {"id": "v0", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"id": "v1", "op": "load", "args": [], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"id": "c1", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0},
        {"id": "o0", "op": "add", "args": ["v0", "c1"], "dtype": "float32", "semantic_dtype": "float32"},
        {"id": "o1", "op": "add", "args": ["v1", "c1"], "dtype": "float32", "semantic_dtype": "float32"},
        {"op": "store", "args": ["o0"], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
        {"op": "store", "args": ["o1"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "index": lin},
    ],
}
lk_pair = LoadedKernel(build.compile_descriptor(rw_pair_desc, scalar_plan, device=0, cache=store).artifact, device=0)
shared = torch.arange(16, device="cuda", dtype=torch.float32)
lk_pair((), shared[:8], shared[8:])
assert torch.equal(shared, torch.arange(16, device="cuda", dtype=torch.float32) + 1.0)
try:
    lk_pair((), shared[:8], shared[4:12])
    raise AssertionError("overlapping distinct read_write views should have raised")
except LaunchContractError as e:
    assert e.kind == "alias"

# 3. Warm fast-dispatch hit still enforces aliasing check at identical pointer alignment!
from cubecl_torch.inductor import tuning
ak = tuning.AutotunedKernel(rw_desc, 0, "first_use")
t_a = torch.arange(32, device="cuda", dtype=torch.float32)
t_b = torch.ones(32, device="cuda", dtype=torch.float32)
ak((32, 32), t_a, t_b)
ak((32, 32), t_a, t_b)  # warm fast-dispatch hit
assert ak.selection_hits >= 1
# Identical 16B alignment class, now aliased -> must still raise LaunchContractError("alias")!
try:
    ak((32, 32), t_b, t_b)
    raise AssertionError("warm fast-dispatch hit failed to reject aliased storage")
except LaunchContractError as e:
    assert e.kind == "alias"

# 4. CubeK bridge legality refuses read_write and partial_write descriptors.
from cubecl_torch.inductor import bridge_legality
r_idx = {"op": "add", "args": [{"op": "mul", "args": [lin, _c(64)]}, {"op": "reduction"}]}
rw_red_desc = {
    "schema": 3,
    "index_dtype": "int64",
    "numel": _c(8),
    "outer": _c(8),
    "reduction_extent": _c(64),
    "scalars": [],
    "buffers": [{"access": "read_write", "dtype": "float32", "size": [_c(8), _c(64)], "stride": [_c(64), _c(1)], "offset": _c(0)}],
    "ops": [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": r_idx},
        {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
        {"id": "y", "op": "add", "args": ["x", "s"], "dtype": "float32", "semantic_dtype": "float32"},
        {"op": "store", "args": ["y"], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "reduction", "index": r_idx},
    ],
}
t_rw_red = torch.randn(8, 64, device="cuda", dtype=torch.float32)
assert "read_write" in bridge_legality.cubek_reason(rw_red_desc, (), (t_rw_red,))
assert "read_write" in bridge_legality.fused_reduce_reason(rw_red_desc, {})
assert "read_write" in bridge_legality.composed_reduce_reason(rw_red_desc, {})

pw_red_desc = {
    "schema": 3,
    "index_dtype": "int64",
    "numel": _c(8),
    "outer": _c(8),
    "reduction_extent": _c(64),
    "scalars": [],
    "buffers": [
        {"access": "read", "dtype": "float32", "size": [_c(8), _c(64)], "stride": [_c(64), _c(1)], "offset": _c(0)},
        {"access": "write", "partial_write": True, "dtype": "float32", "size": [_c(16)], "stride": [_c(1)], "offset": _c(0)},
    ],
    "ops": [
        {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": r_idx},
        {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
        {"op": "store", "args": ["s"], "buffer": 1, "dtype": "float32", "semantic_dtype": "float32", "iteration_scope": "outer", "index": lin},
    ],
}
t_pw_out = torch.zeros(16, device="cuda", dtype=torch.float32)
assert "partial_write" in bridge_legality.cubek_reason(pw_red_desc, (), (t_rw_red, t_pw_out))
assert "partial_write" in bridge_legality.fused_reduce_reason(pw_red_desc, {})
assert "partial_write" in bridge_legality.composed_reduce_reason(pw_red_desc, {})

print(json.dumps({"ok": True}))
"""
    assert run_python(code, cache_dir) == {"ok": True}


def test_extended_atomic_add_capability_gate_and_non_atomic_scatters(cache_dir):
    code = """
import json
import subprocess
import tempfile
from pathlib import Path
import torch
from cubecl_torch.compiler import build, nvrtc
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor import kernels
from cubecl_torch.runtime import cache as artifact_cache
from cubecl_torch.runtime.launch import LoadedKernel

def _c(v):
    return {"op": "constant", "value": v}

# 1. Direct compile_descriptor GPU test for atomic_add across f32, f64, f16, i32, i64 (colliding indices!).
store = artifact_cache.ArtifactCache()
scalar_plan = {
    "version": 2,
    "strategy": "scalar_pointwise_baseline",
    "workgroup": [256, 1, 1],
    "vector_width": 1,
    "elements_per_unit": 1,
    "outputs_per_workgroup": 1,
    "plane_width": 0,
}

def make_atomic_desc(ty, n_src=128, n_dst=16):
    lin = {"op": "linear"}
    return {
        "schema": 4,
        "index_dtype": "int64",
        "numel": _c(n_src),
        "effects": {"rng": None, "mutation": True},
        "scalars": [],
        "buffers": [
            {"access": "read", "dtype": "int64", "size": [_c(n_src)], "stride": [_c(1)], "offset": _c(0)},
            {"access": "read", "dtype": ty, "size": [_c(n_src)], "stride": [_c(1)], "offset": _c(0)},
            {"access": "write", "dtype": ty, "size": [_c(n_dst)], "stride": [_c(1)], "offset": _c(0)},
        ],
        "ops": [
            {"id": "raw_idx", "op": "load", "args": [], "buffer": 0, "dtype": "int64", "semantic_dtype": "int64", "index": lin},
            {"id": "idx", "op": "indirect", "args": ["raw_idx"], "dtype": "int64", "semantic_dtype": "int64", "size": _c(n_dst), "bounds": "require_in_range"},
            {"id": "val", "op": "load", "args": [], "buffer": 1, "dtype": ty, "semantic_dtype": ty, "index": lin},
            {"op": "atomic_add", "args": ["val"], "buffer": 2, "dtype": ty, "semantic_dtype": ty, "index": {"op": "value", "id": "idx"}, "effect": "atomic_rmw"},
        ],
    }

idx = (torch.arange(128, device="cuda", dtype=torch.int64) * 7) % 16
for ty, dt in [
    ("float32", torch.float32),
    ("float64", torch.float64),
    ("float16", torch.float16),
    ("int32", torch.int32),
    ("int64", torch.int64),
]:
    c = build.compile_descriptor(make_atomic_desc(ty), scalar_plan, device=0, cache=store)
    assert c.artifact.repeatable is False
    lk = LoadedKernel(c.artifact, device=0)
    if dt.is_floating_point:
        vals = torch.linspace(-2.0, 2.0, 128, device="cuda", dtype=dt)
    else:
        vals = torch.arange(1, 129, device="cuda", dtype=dt)
    dst = torch.zeros(16, device="cuda", dtype=dt)
    lk((), idx, vals, dst)
    ref = torch.zeros(16, device="cuda", dtype=dt).scatter_add(0, idx, vals)
    if dt in (torch.int32, torch.int64):
        assert torch.equal(dst, ref), (ty, dst, ref)
    elif dt == torch.float16:
        torch.testing.assert_close(dst, ref, atol=2e-2, rtol=1e-2)
    else:
        torch.testing.assert_close(dst, ref, atol=1e-5, rtol=1e-5)

# 2. bfloat16 atomic_add capability gate on sm_86 (< sm_90) refuses before cache lookup/invocation!
cap = torch.cuda.get_device_capability(0)
if cap < (9, 0):
    before = build.COMPILER_INVOCATIONS
    try:
        build.compile_descriptor(make_atomic_desc("bfloat16"), scalar_plan, device=0, cache=store)
        raise AssertionError("bf16 atomic_add should be refused on cc < 9.0")
    except UnsupportedCubeCL as e:
        assert "sm_90" in str(e)
        assert build.COMPILER_INVOCATIONS == before

# 3. Offline sm_90 NVRTC PTX emission check for bfloat16 atomic_add.
with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    from cubecl_torch.compiler import descriptor as desc_mod
    pkt, _ = desc_mod.packet(make_atomic_desc("bfloat16"), scalar_plan)
    (td_path / "descriptor.json").write_text(json.dumps(pkt))
    proc = subprocess.run(
        [str(build.compiler_path()), str(td_path), "cpp", str(td_path / "descriptor.json"), str(td_path)],
        capture_output=True, text=True, check=True,
    )
    cuda_src = (td_path / "kernel.cu").read_text()
    assert "add.noftz.bf16" in cuda_src, cuda_src
    ptx = nvrtc.compile_ptx(cuda_src, td_path, (9, 0))
    assert (
        b"red.relaxed.gpu.global.add.noftz.bf16" in ptx
        or b"atom.relaxed.gpu.global.add.noftz.bf16" in ptx
    )

# 4. End-to-end Inductor scatter_add / scatter_reduce / index_put (atomic & non-atomic partial-index).
for dt in (torch.float32, torch.float64, torch.float16, torch.int32):
    torch._dynamo.reset()
    f_sa = torch.compile(lambda b, i, s: b.scatter_add(0, i, s), backend=ci.compile_backend)
    b0 = torch.zeros(16, 8, device="cuda", dtype=dt)
    ix = torch.randint(0, 16, (32, 8), device="cuda", dtype=torch.int64)
    src = (torch.randn(32, 8, device="cuda", dtype=dt) if dt.is_floating_point else torch.randint(-5, 6, (32, 8), device="cuda", dtype=dt))
    got = f_sa(b0, ix, src)
    ref = b0.scatter_add(0, ix, src)
    if dt == torch.int32:
        assert torch.equal(got, ref)
    elif dt == torch.float16:
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=1e-2)
    else:
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)

# scatter_reduce(reduce="sum", include_self=False) exercises zeroing pass + atomic_add!
for include_self in (True, False):
    torch._dynamo.reset()
    f_sr = torch.compile(
        lambda b, i, s, inc=include_self: b.scatter_reduce(0, i, s, reduce="sum", include_self=inc),
        backend=ci.compile_backend,
    )
    b0 = torch.full((16, 8), 5.0, device="cuda", dtype=torch.float32)
    ix = torch.randint(0, 16, (24, 8), device="cuda", dtype=torch.int64)
    src = torch.randn(24, 8, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(f_sr(b0, ix, src), b0.scatter_reduce(0, ix, src, reduce="sum", include_self=include_self), atol=1e-5, rtol=1e-5)

# Partial-index non-atomic index_put_(accumulate=False) and scatter_(reduce=None) (destination numel > index numel!).
for dt in (torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int8):
    torch._dynamo.reset()
    def fn_ip(base, ix, vals):
        base.index_put_((ix,), vals, accumulate=False)
        return base
    base_ref = torch.zeros(32, 16, device="cuda", dtype=dt)
    base_got = base_ref.clone()
    ix_u = torch.tensor([0, 3, 7, 15, 22, 31], device="cuda", dtype=torch.int64)
    vals = (torch.randn(6, 16, device="cuda", dtype=dt) if dt.is_floating_point else torch.randint(-10, 10, (6, 16), device="cuda", dtype=dt))
    f_ip = torch.compile(fn_ip, backend=ci.compile_backend, dynamic=True)
    out = f_ip(base_got, ix_u, vals)
    ref = fn_ip(base_ref, ix_u, vals)
    assert out.data_ptr() == base_got.data_ptr()
    assert torch.equal(base_got, ref)

# scatter_(reduce=None) with partial index shape
torch._dynamo.reset()
def fn_sc_put(base, ix, src):
    base.scatter_(0, ix, src)
    return base
b_ref = torch.zeros(32, 16, device="cuda", dtype=torch.float32)
b_got = b_ref.clone()
ix_sc = torch.arange(0, 16, 2, device="cuda", dtype=torch.int64).unsqueeze(1).expand(8, 16).contiguous()
src_sc = torch.randn(8, 16, device="cuda", dtype=torch.float32)
torch.compile(fn_sc_put, backend=ci.compile_backend)(b_got, ix_sc, src_sc)
fn_sc_put(b_ref, ix_sc, src_sc)
assert torch.equal(b_got, b_ref)

# Unsupported scatter_reduce modes (prod, amax, amin), int16/bool scatter_add, and deterministic mode.
import functools
from cubecl_torch.inductor.fallback import FallbackRecorder

for mode in ("prod", "amax", "amin"):
    torch._dynamo.reset()
    rec = FallbackRecorder()
    fb = functools.partial(ci.compile_backend, fallback="graceful", provenance=rec)
    b0 = torch.ones(16, 8, device="cuda", dtype=torch.float32)
    ix0 = torch.randint(0, 16, (24, 8), device="cuda", dtype=torch.int64)
    s0 = torch.rand(24, 8, device="cuda", dtype=torch.float32) + 0.5
    got_m = torch.compile(lambda b, i, s, m=mode: b.scatter_reduce(0, i, s, reduce=m, include_self=True), backend=fb)(b0, ix0, s0)
    torch.testing.assert_close(got_m, b0.scatter_reduce(0, ix0, s0, reduce=mode, include_self=True), atol=1e-5, rtol=1e-5)

# int16 scatter_add strictly refused (UnsupportedCubeCL) and gracefully recovered; bool runs via Inductor extern.
torch._dynamo.reset()
b_i16 = torch.zeros(16, device="cuda", dtype=torch.int16)
ix_i16 = torch.randint(0, 16, (32,), device="cuda", dtype=torch.int64)
s_i16 = torch.randint(-3, 4, (32,), device="cuda", dtype=torch.int16)
try:
    torch.compile(lambda b, i, s: b.scatter_add(0, i, s), backend=ci.compile_backend)(b_i16, ix_i16, s_i16)
    raise AssertionError("int16 scatter_add should be refused in strict mode")
except Exception as e:
    assert "unsupported" in str(e).lower(), str(e)
rec_i16 = FallbackRecorder()
fb_i16 = functools.partial(ci.compile_backend, fallback="graceful", provenance=rec_i16)
assert torch.equal(
    torch.compile(lambda b, i, s: b.scatter_add(0, i, s), backend=fb_i16)(b_i16, ix_i16, s_i16),
    b_i16.scatter_add(0, ix_i16, s_i16),
)

torch._dynamo.reset()
b_bool = torch.zeros(16, device="cuda", dtype=torch.bool)
s_bool = torch.randint(0, 2, (32,), device="cuda", dtype=torch.bool)
assert torch.equal(
    torch.compile(lambda b, i, s: b.scatter_add(0, i, s), backend=ci.compile_backend)(b_bool, ix_i16, s_bool),
    b_bool.scatter_add(0, ix_i16, s_bool),
)

# Deterministic scatter_add (f32, f16, i32), index_put(accumulate=True), and scatter_reduce(amax)
# route through Inductor's native extern fallbacks (zero node_fallback misattribution).
torch.use_deterministic_algorithms(True)
try:
    for dt in (torch.float32, torch.float16, torch.int32):
        torch._dynamo.reset()
        rec_det = FallbackRecorder()
        fb_det = functools.partial(ci.compile_backend, fallback="graceful", provenance=rec_det)
        bd = torch.zeros(16, device="cuda", dtype=dt)
        id_ = torch.randint(0, 16, (32,), device="cuda", dtype=torch.int64)
        sd = (torch.randn(32, device="cuda", dtype=dt) if dt.is_floating_point else torch.randint(-3, 4, (32,), device="cuda", dtype=dt))
        got_d = torch.compile(lambda b, i, s: b.scatter_add(0, i, s), backend=fb_det)(bd, id_, sd)
        ref_d = bd.scatter_add(0, id_, sd)
        if dt == torch.int32:
            assert torch.equal(got_d, ref_d)
        else:
            torch.testing.assert_close(got_d, ref_d, atol=2e-2, rtol=1e-2)
        assert not any(e.category == "node_fallback" for e in rec_det.accepted_events()), rec_det.accepted_events()

    torch._dynamo.reset()
    rec_ip = FallbackRecorder()
    fb_ip = functools.partial(ci.compile_backend, fallback="graceful", provenance=rec_ip)
    bd_ip = torch.zeros(16, device="cuda", dtype=torch.float32)
    id_ip = torch.randint(0, 16, (32,), device="cuda", dtype=torch.int64)
    sd_ip = torch.randn(32, device="cuda", dtype=torch.float32)
    got_ip = torch.compile(lambda b, i, s: b.index_put((i,), s, accumulate=True), backend=fb_ip)(bd_ip, id_ip, sd_ip)
    torch.testing.assert_close(got_ip, bd_ip.index_put((id_ip,), sd_ip, accumulate=True), atol=1e-5, rtol=1e-5)
    assert not any(e.category == "node_fallback" for e in rec_ip.accepted_events()), rec_ip.accepted_events()

    torch._dynamo.reset()
    rec_sr = FallbackRecorder()
    fb_sr = functools.partial(ci.compile_backend, fallback="graceful", provenance=rec_sr)
    got_sr = torch.compile(lambda b, i, s: b.scatter_reduce(0, i, s, reduce="amax", include_self=True), backend=fb_sr)(bd_ip, id_ip, sd_ip)
    torch.testing.assert_close(got_sr, bd_ip.scatter_reduce(0, id_ip, sd_ip, reduce="amax", include_self=True), atol=1e-5, rtol=1e-5)
    assert not any(e.category == "node_fallback" for e in rec_sr.accepted_events()), rec_sr.accepted_events()
finally:
    torch.use_deterministic_algorithms(False)

print(json.dumps({"ok": True}))
"""
    assert run_python(code, cache_dir) == {"ok": True}


def test_user_visible_mutations_adamw_inplace_reductions_and_masked_scatter(cache_dir):
    code = """
import torch
import torch.nn.functional as F
from cubecl_torch.inductor import diagnostics, kernels, tuning

# 1. Functionalized intermediate mutation (rms_value.add_(1e-16)).
def fn_rms_intermediate(x):
    rms = x.float().pow(2).mean(dim=-1, keepdim=True)
    rms.add_(1e-16)
    return x * torch.rsqrt(rms).to(x.dtype)

x = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
torch.testing.assert_close(
    torch.compile(fn_rms_intermediate, backend=ci.compile_backend)(x),
    fn_rms_intermediate(x),
    atol=1e-2, rtol=1e-2,
)

# 2. Direct, sliced, partial-write copy_/zero_, out=, F.relu(inplace=True), F.dropout(inplace=True).
def fn_sliced_add(a):
    a[:, 1:].add_(2.5)
    return a

a_ref = torch.randn(16, 64, device="cuda")
a_got = a_ref.clone()
torch.compile(fn_sliced_add, backend=ci.compile_backend, dynamic=True)(a_got)
fn_sliced_add(a_ref)
assert torch.equal(a_got, a_ref)

def fn_sliced_copy_zero(a, b):
    a[:, 1:33].copy_(b)
    a[:, 33:].zero_()
    return a

a_ref = torch.randn(16, 64, device="cuda")
a_got = a_ref.clone()
b_src = torch.randn(16, 32, device="cuda")
torch.compile(fn_sliced_copy_zero, backend=ci.compile_backend, dynamic=True)(a_got, b_src)
fn_sliced_copy_zero(a_ref, b_src)
assert torch.equal(a_got, a_ref)

def fn_out(a, b, out):
    torch.add(a, b, out=out)
    return out

out_ref = torch.empty(32, 64, device="cuda")
out_got = torch.empty_like(out_ref)
x1 = torch.randn(32, 64, device="cuda")
x2 = torch.randn(32, 64, device="cuda")
res = torch.compile(fn_out, backend=ci.compile_backend)(x1, x2, out_got)
assert res.data_ptr() == out_got.data_ptr()
assert torch.equal(out_got, fn_out(x1, x2, out_ref))

def fn_relu_inplace(a):
    return F.relu(a, inplace=True)

r_ref = torch.randn(32, 64, device="cuda")
r_got = r_ref.clone()
res_r = torch.compile(fn_relu_inplace, backend=ci.compile_backend)(r_got)
assert res_r.data_ptr() == r_got.data_ptr()
assert torch.equal(r_got, fn_relu_inplace(r_ref))

# F.dropout(..., inplace=True) composes read_write + pure_rng_deterministic + 16B vector_pointwise!
for dt, want_w in ((torch.float32, 4), (torch.float16, 8), (torch.bfloat16, 8)):
    torch._dynamo.reset()
    d_got = torch.ones(1024, device="cuda", dtype=dt)
    with diagnostics.detailed_trace():
        res_d = torch.compile(lambda t: F.dropout(t, 0.25, True, inplace=True), backend=ci.compile_backend)(d_got)
        d_winners = [e["winner"] for e in list(tuning.EVENTS) if e.get("event") == "tuning_bypass" and "winner" in e]
    assert res_d.data_ptr() == d_got.data_ptr()
    assert ((d_got == 0.0) | torch.isclose(d_got.float(), torch.full((1024,), 1.0 / 0.75, device="cuda"), atol=1e-2)).all()
    assert any(w["strategy"] == "vector_pointwise" and w["vector_width"] == want_w for w in d_winners), (dt, d_winners)

# 3. Fused AdamW step: single read_write kernel with 16B vector_pointwise (width=4 for f32)
#    and zero speculative scratch cloning (no VRAM spike on first-use compile+launch).
def adamw_step(p, g, m, v, lr, b1, b2, eps, wd, step_size, bc2_sqrt):
    p.mul_(1.0 - lr * wd)
    m.mul_(b1).add_(g, alpha=1.0 - b1)
    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
    denom = (v.sqrt() / bc2_sqrt).add_(eps)
    p.addcdiv_(m, denom, value=-step_size)

N = 262144  # 1 MiB per tensor so any speculative scratch clone of (p, m, v) would spike >= 3 MiB
p_ref = torch.randn(N, device="cuda")
g = torch.randn(N, device="cuda")
m_ref = torch.randn(N, device="cuda")
v_ref = torch.rand(N, device="cuda") + 0.01
p_got, m_got, v_got = p_ref.clone(), m_ref.clone(), v_ref.clone()
kwargs = dict(lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=1e-2, step_size=1e-2, bc2_sqrt=0.1)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
base_adam_mem = torch.cuda.memory_allocated()
with diagnostics.detailed_trace():
    f_adam = torch.compile(adamw_step, backend=ci.compile_backend)
    f_adam(p_got, g, m_got, v_got, **kwargs)
    winners = [e["winner"] for e in list(tuning.EVENTS) if e.get("event") == "tuning_bypass" and "winner" in e]
torch.cuda.synchronize()
adam_first_use_peak = torch.cuda.max_memory_allocated() - base_adam_mem
adamw_step(p_ref, g, m_ref, v_ref, **kwargs)
torch.testing.assert_close(p_got, p_ref, atol=1e-6, rtol=1e-6)
torch.testing.assert_close(m_got, m_ref, atol=1e-6, rtol=1e-6)
torch.testing.assert_close(v_got, v_ref, atol=1e-6, rtol=1e-6)
assert any(w["strategy"] == "vector_pointwise" and w["vector_width"] == 4 for w in winners), winners
assert adam_first_use_peak < p_got.nbytes, f"unexpected AdamW first-use VRAM spike: {adam_first_use_peak}"

# 4. 16-buffer all-read_write kernel (tests removal of supported_input_counts 0..15 cap).
def mutate_16(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15):
    for t in (t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15):
        t.add_(1.0)

ts_ref = [torch.randn(1024, device="cuda") for _ in range(16)]
ts_got = [t.clone() for t in ts_ref]
torch.compile(mutate_16, backend=ci.compile_backend)(*ts_got)
mutate_16(*ts_ref)
for a, b in zip(ts_got, ts_ref):
    assert torch.equal(a, b)

# 5. In-place reductions: single-buffer x.add_(x.sum(-1, keepdim=True)) and y.add_(x.sum(-1)),
#    including dynamic threshold switching across read_write_reduction_plan regimes.
def fn_red_self(a):
    a.add_(a.sum(dim=-1, keepdim=True))
    return a

torch._dynamo.reset()
f_red_self = torch.compile(fn_red_self, backend=ci.compile_backend, dynamic=True)
red_strategies = set()
for shape in ((2, 64), (16, 64), (32, 512), (8, 2048)):
    r_ref = torch.randn(shape, device="cuda")
    r_got = r_ref.clone()
    with diagnostics.detailed_trace():
        f_red_self(r_got)
        for e in list(tuning.EVENTS):
            if e.get("event") == "tuning_bypass" and "winner" in e:
                red_strategies.add(e["winner"]["strategy"])
    fn_red_self(r_ref)
    torch.testing.assert_close(r_got, r_ref, atol=1e-4, rtol=1e-4)
assert {"plane_shared", "shared_tree_compensated"} <= red_strategies, red_strategies

def fn_red_other(y, x):
    y.add_(x.sum(dim=-1))
    return y

torch._dynamo.reset()
f_red_other = torch.compile(fn_red_other, backend=ci.compile_backend, dynamic=True)
red_other_strategies = set()
for shape in ((16, 64), (16, 65), (8, 2048)):
    y_ref = torch.randn(shape[0], device="cuda")
    y_got = y_ref.clone()
    x_in = torch.randn(shape, device="cuda")
    with diagnostics.detailed_trace():
        f_red_other(y_got, x_in)
        for e in list(tuning.EVENTS):
            if e.get("event") == "tuning_bypass" and "winner" in e:
                red_other_strategies.add(e["winner"]["strategy"])
    fn_red_other(y_ref, x_in)
    torch.testing.assert_close(y_got, y_ref, atol=1e-4, rtol=1e-4)
assert {"plane_shared", "independent_planes", "shared_tree_compensated"} <= red_other_strategies, red_other_strategies

# 6. Aliased input pair fn(t, t) and unsafe self-overlapping copies (flip, T).
def fn_alias_pair(a, b):
    a.add_(b)
    return a

t_ref = torch.randn(64, device="cuda")
t_got = t_ref.clone()
torch.compile(fn_alias_pair, backend=ci.compile_backend)(t_got, t_got)
fn_alias_pair(t_ref, t_ref)
assert torch.equal(t_got, t_ref)

for name, fn, ref_fn in [
    ("flip", lambda a: a.copy_(a.flip(0)), lambda a: a.flip(0).clone()),
    ("transpose", lambda a: a.copy_(a.T), lambda a: a.T.clone()),
]:
    t_ref = torch.randn(16, 16, device="cuda")
    t_got = t_ref.clone()
    want = ref_fn(t_ref)
    torch.compile(fn, backend=ci.compile_backend)(t_got)
    assert torch.equal(t_got, want), name

# Explicit strict refusal (UnsupportedCubeCL, not MalformedDescriptor) + graceful recovery of x[1:].copy_(x[:-1]).
import functools
from cubecl_torch.compiler.errors import MalformedDescriptor, UnsupportedCubeCL
from cubecl_torch.inductor.fallback import (
    FallbackRecorder,
    classify_recoverable_exception,
    unwrap_inductor_exception,
)

def fn_shifted_overlap(a):
    a[1:].copy_(a[:-1])
    return a

t_ov_strict = torch.arange(64, device="cuda", dtype=torch.float32)
torch._dynamo.reset()
try:
    torch.compile(fn_shifted_overlap, backend=ci.compile_backend)(t_ov_strict)
    raise AssertionError("x[1:].copy_(x[:-1]) should raise UnsupportedCubeCL in strict mode")
except Exception as exc:
    unwrapped = unwrap_inductor_exception(exc)
    assert isinstance(unwrapped, UnsupportedCubeCL), unwrapped
    assert not isinstance(unwrapped, MalformedDescriptor), unwrapped
    classified = classify_recoverable_exception(exc)
    assert classified is not None and classified[0] == "unsupported_cubecl", classified

t_ov_ref = torch.arange(64, device="cuda", dtype=torch.float32)
t_ov_got = t_ov_ref.clone()
rec_ov = FallbackRecorder()
fb_ov = functools.partial(ci.compile_backend, fallback="graceful", provenance=rec_ov)
torch._dynamo.reset()
torch.compile(fn_shifted_overlap, backend=fb_ov)(t_ov_got)
t_ov_ref[1:].copy_(t_ov_ref[:-1].clone())
assert torch.equal(t_ov_got, t_ov_ref)
assert len(rec_ov.accepted_events()) >= 1

# 7. BackendFeature.MASKED_SCATTER_WITH_INDEX across partial, all-True, all-False empty-source, dynamic.
def fn_ms(dst, mask, src):
    return dst.masked_scatter(mask, src)

def fn_ms_inplace(dst, mask, src):
    dst.masked_scatter_(mask, src)
    return dst

f_ms = torch.compile(fn_ms, backend=ci.compile_backend, dynamic=True)
f_msi = torch.compile(fn_ms_inplace, backend=ci.compile_backend, dynamic=True)
for shape, mask_fn, src_len in [
    ((16, 32), lambda s: torch.rand(s, device="cuda") > 0.5, 512),
    ((16, 32), lambda s: torch.ones(s, device="cuda", dtype=torch.bool), 512),
    ((16, 32), lambda s: torch.zeros(s, device="cuda", dtype=torch.bool), 0),  # empty source + all-False!
    ((8, 17), lambda s: torch.rand(s, device="cuda") > 0.7, 256),
]:
    dst = torch.randn(shape, device="cuda")
    mask = mask_fn(shape)
    src = torch.randn(src_len, device="cuda")
    assert torch.equal(f_ms(dst, mask, src), dst.masked_scatter(mask, src))
    dst_ref = dst.clone()
    dst_got = dst.clone()
    out_i = f_msi(dst_got, mask, src)
    assert out_i.data_ptr() == dst_got.data_ptr()
    assert torch.equal(dst_got, dst_ref.masked_scatter_(mask, src))

print(json.dumps({"ok": True}))
"""
    assert run_python(code, cache_dir) == {"ok": True}


def test_inplace_buffers_dead_intermediate_reuse_vram_and_reduction_gate(cache_dir):
    """Checkpoint 2 (4z8.31): INPLACE_BUFFERS reuses dead pointwise intermediates in place,
    reduces peak VRAM, preserves multi-consumer liveness and dynamic shapes, and keeps
    reduction kernels gated so CubeK bridge plans are never displaced."""
    code = """
import json
import torch
import torch.nn.functional as F
from torch._inductor import config
from cubecl_torch.inductor import diagnostics, tuning

dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)

# 1. Multi-step chain across extern matmuls: dead intermediates reuse storage in place
#    and measurably reduce peak allocated VRAM compared to inplace_buffers=False.
def mlp_chain(x, w1, w2, w3):
    h1 = x @ w1
    h1 = F.silu(h1) + 0.5
    h2 = h1 @ w2
    h2 = F.gelu(h2) * 1.25
    h3 = h2 @ w3
    return torch.tanh(h3) - 0.25

x = torch.randn(1024, 1024, device=dev, dtype=torch.float32)
w1 = torch.randn(1024, 1024, device=dev, dtype=torch.float32) * 0.02
w2 = torch.randn(1024, 1024, device=dev, dtype=torch.float32) * 0.02
w3 = torch.randn(1024, 1024, device=dev, dtype=torch.float32) * 0.02

with diagnostics.detailed_trace():
    f_mlp = torch.compile(mlp_chain, backend=ci.compile_backend)
    out = f_mlp(x, w1, w2, w3)
    evs = list(tuning.EVENTS)
ref = mlp_chain(x, w1, w2, w3)
torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
rw_pointwise = [
    e["descriptor"]
    for e in evs
    if e.get("event") == "kernel"
    and e["descriptor"]["schema"] == 4
    and any(b["access"] == "read_write" for b in e["descriptor"]["buffers"])
]
assert len(rw_pointwise) >= 3, f"expected >= 3 in-place reused pointwise kernels, got {len(rw_pointwise)}"

# Measure peak allocation delta during warm call: must be <= 2 * tensor_bytes (no extra
# intermediate activation buffer alongside matmul input+output), vs 3 * tensor_bytes without reuse.
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats(dev)
base_mem = torch.cuda.memory_allocated(dev)
_ = f_mlp(x, w1, w2, w3)
torch.cuda.synchronize()
peak_delta = torch.cuda.max_memory_allocated(dev) - base_mem
tensor_bytes = x.numel() * x.element_size()  # 4 MB
assert peak_delta <= 2 * tensor_bytes + 65536, (peak_delta, tensor_bytes)

# 2. Multi-consumer liveness: an intermediate still needed by a later skip connection
#    must NOT be clobbered by in-place reuse.
def residual_skip(a, w1, w2):
    h0 = a @ w1
    h1 = F.silu(h0) + 0.5
    h2 = h1 @ w2
    return h2 + h0  # h0 is still live across h1!

torch._dynamo.reset()
f_res = torch.compile(residual_skip, backend=ci.compile_backend, dynamic=True)
for m in (128, 192):
    a_d = torch.randn(m, 128, device=dev)
    w_d1 = torch.randn(128, 128, device=dev) * 0.05
    w_d2 = torch.randn(128, 128, device=dev) * 0.05
    torch.testing.assert_close(f_res(a_d, w_d1, w_d2), residual_skip(a_d, w_d1, w_d2), atol=1e-4, rtol=1e-4)

# 3. Reduction gate: LayerNorm, Softmax, and var_mean after matmul keep schema-3
#    kernels free of decide_inplace_update read_write buffers (preserving CubeK bridge).
for name, fn, args in [
    ("layernorm", lambda a, w: F.layer_norm(a @ w, (256,)), (torch.randn(64, 256, device=dev), torch.randn(256, 256, device=dev) * 0.05)),
    ("softmax", lambda a, w: F.softmax(a @ w, dim=-1), (torch.randn(64, 256, device=dev), torch.randn(256, 256, device=dev) * 0.05)),
    ("var_mean", lambda a, w: torch.var_mean(a @ w, dim=-1), (torch.randn(64, 256, device=dev), torch.randn(256, 256, device=dev) * 0.05)),
]:
    torch._dynamo.reset()
    with diagnostics.detailed_trace():
        fc = torch.compile(fn, backend=ci.compile_backend)
        got = fc(*args)
        evs_r = list(tuning.EVENTS)
    want = fn(*args)
    if isinstance(got, tuple):
        for g, w_t in zip(got, want):
            torch.testing.assert_close(g, w_t, atol=1e-4, rtol=1e-4)
    else:
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
    red_rw = [
        e["descriptor"]
        for e in evs_r
        if e.get("event") == "kernel"
        and e["descriptor"]["schema"] == 3
        and any(b["access"] == "read_write" for b in e["descriptor"]["buffers"])
    ]
    assert len(red_rw) == 0, (name, red_rw)

# 4. Reshape reuse (16, 64) -> (1024,) / (4, 4, 64), 5% storage slack (1024 -> 1000),
#    and shifted/transposed patterns that must NOT corrupt data.
for name, fn in [
    ("reshape_1d", lambda a, w: F.silu((a @ w).reshape(-1)) + 1.0),
    ("reshape_3d", lambda a, w: F.silu((a @ w).reshape(4, 4, 64)) + 1.0),
    ("slack_5pct", lambda a, w: F.silu(((a @ w).reshape(-1))[:1000]) + 1.0),
    ("shifted_slice", lambda a, w: F.silu(((a @ w).reshape(-1))[24:1024]) + 1.0),
    ("transpose", lambda a, w: F.silu((a @ w).T.contiguous()) + 1.0),
]:
    torch._dynamo.reset()
    a_r = torch.randn(16, 64, device=dev)
    w_r = torch.randn(64, 64, device=dev) * 0.05
    got_r = torch.compile(fn, backend=ci.compile_backend)(a_r, w_r)
    torch.testing.assert_close(got_r, fn(a_r, w_r), atol=1e-4, rtol=1e-4)

# 5. Direct unit check of CubeCLKernel.codegen_kernel handling of 3-name chained
#    InplacedBuffer and RemovedArg entries in self.args.inplace_buffers.
from torch._inductor.codegen.common import InplacedBuffer, RemovedArg
from torch._inductor.codegen.simd import SIMDKernelFeatures
from torch._inductor.ir import FixedLayout
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V
from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor.codegen import CubeCLKernel
import sympy

class _DummyBuf:
    def __init__(self, layout):
        self._layout = layout
    def get_layout(self):
        return self._layout
    def get_dtype(self):
        return self._layout.dtype

class _DummySched:
    mutation_real_name = {}

class _DummyGraph:
    scheduler = _DummySched()
    mutated_inputs = set()
    mutated_buffers = set()
    graph_inputs = {}
    def __init__(self, bufs):
        self._bufs = bufs
        self.sizevars = SizeVarAllocator()
    def get_buffer(self, name):
        return self._bufs[name]
    def get_dtype(self, name):
        return self._bufs[name].get_dtype()

lay = FixedLayout(dev, torch.float32, size=[sympy.Integer(16)], stride=[sympy.Integer(1)])
dummy_graph = _DummyGraph({"buf0": _DummyBuf(lay), "buf1": _DummyBuf(lay), "buf2": _DummyBuf(lay)})
with V.set_graph_handler(dummy_graph):
    k = CubeCLKernel({"x": sympy.Integer(16)}, SIMDKernelFeatures([], sympy.Integer(16)))
    chained = InplacedBuffer("in_out_ptr0", ["buf0", "buf1", "buf2"])
    k.args.inplace_buffers["buf0"] = chained
    k.args.inplace_buffers["buf1"] = chained
    k.args.inplace_buffers["buf2"] = chained
    k.args.inplace_buffers["dead_buf"] = RemovedArg()
    k.args.input_buffers["buf0"] = RemovedArg()
    k.args.output_buffers["buf2"] = RemovedArg()
    k.operations = [
        {"id": "v0", "op": "load", "args": [], "buffer_name": "buf0", "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}},
        {"id": "v1", "op": "add", "args": ["v0", "v0"], "dtype": "float32", "semantic_dtype": "float32"},
        {"op": "store", "args": ["v1"], "buffer_name": "buf2", "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}},
    ]
    k.codegen_kernel()
    assert k.buffer_names == ["buf2"], k.buffer_names
    assert k.read_write_names == ["buf2"], k.read_write_names
    assert k.descriptor["buffers"][0]["access"] == "read_write"

# Incompatible base offset or non-zero-offset reshape in InplacedBuffer must raise UnsupportedCubeCL.
lay_off = FixedLayout(dev, torch.float32, size=[sympy.Integer(16)], stride=[sympy.Integer(1)], offset=sympy.Integer(4))
lay_off_2d = FixedLayout(dev, torch.float32, size=[sympy.Integer(4), sympy.Integer(4)], stride=[sympy.Integer(4), sympy.Integer(1)], offset=sympy.Integer(4))
for bufs in (
    {"buf0": _DummyBuf(lay_off), "buf1": _DummyBuf(lay)},
    {"buf0": _DummyBuf(lay_off), "buf1": _DummyBuf(lay_off_2d)},
):
    bad_graph = _DummyGraph(bufs)
    with V.set_graph_handler(bad_graph):
        k_bad = CubeCLKernel({"x": sympy.Integer(16)}, SIMDKernelFeatures([], sympy.Integer(16)))
        ib_bad = InplacedBuffer("in_out_ptr0", ["buf0", "buf1"])
        k_bad.args.inplace_buffers["buf0"] = ib_bad
        k_bad.args.inplace_buffers["buf1"] = ib_bad
        k_bad.operations = [
            {"id": "v0", "op": "load", "args": [], "buffer_name": "buf0", "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}},
            {"op": "store", "args": ["v0"], "buffer_name": "buf1", "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}},
        ]
        try:
            k_bad.codegen_kernel()
            raise AssertionError("incompatible InplacedBuffer layout should have raised UnsupportedCubeCL")
        except UnsupportedCubeCL as e:
            assert "incompatible in-place buffer reuse layout" in str(e)

print(json.dumps({"ok": True, "rw_pointwise": len(rw_pointwise), "peak_mb": round(peak_delta / (1024 * 1024), 2)}))
"""
    res = run_python(code, cache_dir)
    assert res["ok"] is True
    assert res["rw_pointwise"] >= 3


def test_masked_scatter_insufficient_source_traps_strict_and_graceful(cache_dir):
    """Insufficient source with True mask positions triggers the on-device bounds check
    in both strict and graceful modes (isolated subprocesses because __trap() poisons context)."""
    for mode in ("strict", "graceful"):
        code = f"""
import functools
import json
import torch

backend = functools.partial(ci.compile_backend, fallback={mode!r})
f = torch.compile(lambda d, m, s: d.masked_scatter(m, s), backend=backend)
dst = torch.zeros(16, device="cuda")
mask = torch.ones(16, device="cuda", dtype=torch.bool)
src = torch.ones(4, device="cuda")  # only 4 elements for 16 True mask positions!
trapped = False
try:
    out = f(dst, mask, src)
    torch.cuda.synchronize()
except RuntimeError:
    trapped = True
print(json.dumps({{"trapped": trapped}}))
"""
        res = run_python(code, cache_dir / mode)
        assert res["trapped"] is True, mode
