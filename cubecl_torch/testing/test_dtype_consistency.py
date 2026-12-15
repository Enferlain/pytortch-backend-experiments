"""Consistency tests between Python and Rust authoritative static dtype facts.

Verifies exact set equality over the complete declared shared dtype domain
(with explicit allowlists for intentionally language-specific entries), 1:1
agreement on canonical name, byte width, kind, signedness, and bit width,
runtime layer import independence, and downstream module table coherence.
"""

import subprocess
import sys

import pytest

from cubecl_torch.compiler import descriptor
from cubecl_torch.inductor import admission, codegen, legality
from cubecl_torch.runtime import artifact, bridge, dtypes, launch

# Intentionally language-specific entries in the declared static dtype tables.
# Any unlisted entry on either side fails CI rather than silently drifting.
PYTHON_ONLY_DTYPES: frozenset[str] = frozenset()
RUST_ONLY_DTYPES: frozenset[str] = frozenset()


def _python_facts_map() -> dict[str, dict]:
    return {
        spec.name: {
            "name": spec.name,
            "itemsize": spec.itemsize,
            "kind": spec.kind,
            "signed": spec.signed,
            "bits": spec.bits,
        }
        for spec in dtypes.SPECS
    }


def _rust_facts_map() -> dict[str, dict]:
    raw = bridge.dtype_facts()
    names = [entry["name"] for entry in raw]
    assert len(names) == len(set(names)), f"duplicate Rust dtype names: {names}"
    return {entry["name"]: entry for entry in raw}


def test_python_and_rust_dtype_domains_match_exactly():
    py_map = _python_facts_map()
    rs_map = _rust_facts_map()

    py_names = set(py_map)
    rs_names = set(rs_map)

    assert py_names >= PYTHON_ONLY_DTYPES, (
        f"stale PYTHON_ONLY_DTYPES allowlist entries: {PYTHON_ONLY_DTYPES - py_names}"
    )
    assert rs_names >= RUST_ONLY_DTYPES, (
        f"stale RUST_ONLY_DTYPES allowlist entries: {RUST_ONLY_DTYPES - rs_names}"
    )
    assert PYTHON_ONLY_DTYPES.isdisjoint(rs_names), (
        f"PYTHON_ONLY_DTYPES present in Rust: {PYTHON_ONLY_DTYPES & rs_names}"
    )
    assert RUST_ONLY_DTYPES.isdisjoint(py_names), (
        f"RUST_ONLY_DTYPES present in Python: {RUST_ONLY_DTYPES & py_names}"
    )

    py_shared = py_names - PYTHON_ONLY_DTYPES
    rs_shared = rs_names - RUST_ONLY_DTYPES
    assert py_shared == rs_shared, (
        f"Python/Rust shared dtype domain drift: "
        f"python_only={sorted(py_shared - rs_shared)}, "
        f"rust_only={sorted(rs_shared - py_shared)}"
    )

    for name in sorted(py_shared):
        assert py_map[name] == rs_map[name], (
            f"dtype fact mismatch for {name!r}: "
            f"python={py_map[name]} vs rust={rs_map[name]}"
        )


def test_python_internal_dtype_tables_are_coherent():
    assert len(dtypes.SPECS) == len(dtypes.BY_NAME) == len(dtypes.BY_TORCH)
    for spec in dtypes.SPECS:
        assert dtypes.BY_NAME[spec.name] is spec
        assert dtypes.BY_TORCH[spec.torch_dtype] is spec
        assert spec.torch_dtype.itemsize == spec.itemsize
        assert dtypes.DTYPE_INFO[spec.name] == (spec.name, spec.name.encode("ascii"))
        assert dtypes.DTYPE_INFO[spec.torch_dtype] == (
            spec.name,
            spec.name.encode("ascii"),
        )

    assert set(descriptor.DTYPES) <= set(dtypes.BY_NAME)
    assert set(artifact.DTYPES) <= set(dtypes.BY_NAME)
    assert set(launch.STORAGE_DTYPES) <= set(dtypes.BY_NAME)
    for name, torch_dtype in launch.STORAGE_DTYPES.items():
        spec = dtypes.BY_NAME[name]
        assert torch_dtype is spec.torch_dtype
        assert launch.DTYPE_ELEM_SIZES[torch_dtype] == spec.itemsize

    assert descriptor.INTEGERS == dtypes.INTEGERS
    assert set(admission.INTEGERS) == {
        dtypes.BY_NAME[name].torch_dtype for name in dtypes.INTEGERS
    }
    for torch_dtype, (signed, bits) in admission.INTEGERS.items():
        spec = dtypes.BY_TORCH[torch_dtype]
        assert (signed, bits) == (spec.signed, spec.bits)

    assert set(admission.STORAGE) <= set(dtypes.BY_TORCH)
    for torch_dtype, name in codegen.DTYPES.items():
        assert dtypes.BY_TORCH[torch_dtype].name == name
    for float_dtype, int_dtype in codegen.FLOAT_BITS.items():
        assert dtypes.BY_TORCH[float_dtype].bits == dtypes.BY_TORCH[int_dtype].bits
        assert dtypes.BY_TORCH[int_dtype].signed is True
        assert dtypes.BY_TORCH[int_dtype].kind == "int"

    assert set(legality.BRIDGE_FLOATS) <= set(dtypes.BY_NAME)
    assert set(legality.POINTWISE_VECTOR_DTYPES) <= set(dtypes.BY_NAME)
    assert set(legality.REDUCTION_VECTOR_DTYPES) <= set(dtypes.BY_NAME)


def test_runtime_dtypes_layer_independence():
    script = (
        "import sys; "
        "import cubecl_torch.runtime.dtypes as d; "
        "bad = [m for m in ('cubecl_torch.compiler', 'cubecl_torch.inductor', 'torch._inductor') "
        "if m in sys.modules]; "
        "assert not bad, f'unexpected modules imported: {bad}'; "
        "assert len(d.SPECS) > 0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"runtime.dtypes layer independence check failed:\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
