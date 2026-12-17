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
from cubecl_torch.runtime import artifact, bridge, dtypes, launch, native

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
    raw = native.dtype_facts()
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
    assert set(launch.DTYPE_ELEM_SIZES) == set(launch.STORAGE_DTYPES.values())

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

    # Cross-layer storage ABI and marshaling relationships (F04):
    # Every admitted Inductor storage dtype must be representable in compiler
    # descriptors, runtime artifacts, launcher buffer tables, codegen naming,
    # and bridge marshaling metadata, while preserving independent layer policies.
    admitted_storage_names = {dtypes.BY_TORCH[d].name for d in admission.STORAGE}
    descriptor_names = set(descriptor.DTYPES)
    artifact_names = set(artifact.DTYPES)
    launch_names = set(launch.STORAGE_DTYPES)

    assert admitted_storage_names <= descriptor_names
    assert descriptor_names <= artifact_names
    assert artifact_names <= launch_names
    assert set(admission.STORAGE) <= set(codegen.DTYPES)
    for path_name, path in admission.PATHS.items():
        assert set(path.storage) <= set(admission.STORAGE), (
            f"admission path {path_name!r} admits storage dtypes outside admission.STORAGE"
        )

    # Bridge marshaling metadata must cover every registered dtype (including all
    # descriptor/storage/bridge-float dtypes) under both torch.dtype and str keys.
    assert bridge._DTYPE_INFO is dtypes.DTYPE_INFO
    for spec in dtypes.SPECS:
        expected = (spec.name, spec.name.encode("ascii"))
        assert bridge._DTYPE_INFO[spec.name] == expected
        assert bridge._DTYPE_INFO[spec.torch_dtype] == expected
        assert bridge._dtype_name(spec.name) == spec.name
        assert bridge._dtype_name(spec.torch_dtype) == spec.name
        assert bridge._dtype_name_and_bytes(spec.name) == expected
        assert bridge._dtype_name_and_bytes(spec.torch_dtype) == expected

    # Legality vectorization and bridge subsets must lie within descriptor storage,
    # while preserving intentional policy differences (e.g. scalar-only bool,
    # extern-only complex inputs, pointwise-only FP8).
    bridge_floats = set(legality.BRIDGE_FLOATS)
    assert bridge_floats <= descriptor_names
    assert all(dtypes.BY_NAME[name].kind == "float" for name in bridge_floats)
    assert set(legality.REDUCTION_VECTOR_DTYPES) <= set(
        legality.POINTWISE_VECTOR_DTYPES
    )
    assert set(legality.POINTWISE_VECTOR_DTYPES) <= descriptor_names
    assert "bool" not in legality.POINTWISE_VECTOR_DTYPES
    assert "float64" in descriptor_names
    assert "float64" in artifact_names
    assert "float64" in launch_names
    assert "float64" in bridge_floats
    assert "float64" in legality.REDUCTION_VECTOR_DTYPES
    assert "float64" in legality.POINTWISE_VECTOR_DTYPES
    assert dtypes.BY_NAME["float64"].torch_dtype in bridge.SUPPORTED_FLOATS
    assert dtypes.BY_NAME["float64"].torch_dtype in admission.REDUCTION_STORAGE
    assert set(descriptor.SCALAR_DTYPES) <= set(dtypes.BY_NAME)
    assert set(admission.EXTERN_INPUT_DTYPES).isdisjoint(admission.STORAGE)

    # FP8 policy separation: static dtype registration and pointwise storage
    # admission must remain cleanly separated from FLOATS arithmetic/reductions.
    fp8_torch = set(admission.FP8)
    fp8_names = {dtypes.BY_TORCH[d].name for d in fp8_torch}
    assert fp8_names == {"float8_e4m3fn", "float8_e5m2"}
    assert fp8_torch.isdisjoint(admission.FLOATS)
    assert fp8_torch.isdisjoint(admission.VALUES)
    assert fp8_torch <= set(admission.STORAGE)
    assert fp8_torch.isdisjoint(admission.REDUCTION_STORAGE)
    assert set(admission.PATHS["reduction"].storage) == set(admission.REDUCTION_STORAGE)
    assert admission.PATHS["reduction"].allow_fp8 is False
    for path_name in ("pointwise", "indirect", "rng"):
        assert fp8_torch <= set(admission.PATHS[path_name].storage)
        assert admission.PATHS[path_name].allow_fp8 is True
    assert fp8_names <= set(legality.POINTWISE_VECTOR_DTYPES)
    assert fp8_names.isdisjoint(legality.BRIDGE_FLOATS)
    assert fp8_names.isdisjoint(legality.REDUCTION_VECTOR_DTYPES)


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


def test_native_dtype_facts_is_cpu_only_without_bridge_or_cuda():
    script = (
        "import sys, torch; "
        "from cubecl_torch.runtime import native; "
        "facts = native.dtype_facts(); "
        "assert len(facts) > 0; "
        "assert 'cubecl_torch.runtime.bridge' not in sys.modules, 'bridge loaded unexpectedly'; "
        "assert not torch.cuda.is_initialized(), 'CUDA initialized unexpectedly'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"native.dtype_facts CPU-only check failed:\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )


def test_fp8_round_to_odd_constant_materialization_vs_exact_math_and_torch(tmp_path):
    """Qualify round-to-odd JSON f64 -> FP8 constant materialization on CPU.

    Verifies that the Rust descriptor constant path matches exact mathematical
    RTNE rounding of f64 midpoints (avoiding double rounding through f32) and
    agrees with PyTorch's CPU scalar contract on representable, boundary,
    signed-zero, saturation/overflow, and infinity literals, without
    initializing CUDA.
    """
    import json
    import re
    import struct
    from fractions import Fraction

    import torch

    from cubecl_torch.compiler import build

    # Midpoint between e4m3fn 1.0 (0x38, even) and 1.125 (0x39, odd) is 1.0625.
    # 1.0625 + 2^-40 is strictly above the midpoint (exact RTNE -> 1.125 = 0x39),
    # whereas naive f64->f32 rounds down to 1.0625f32 and double-rounds to 1.0 (0x38).
    just_above = 1.0625 + 2.0**-40
    assert struct.unpack(">f", struct.pack(">f", just_above))[0] == 1.0625
    assert Fraction(just_above) > Fraction(17, 16)

    def _emitted_fp8_const(idx: int, dtype_name: str, literal) -> str:
        semantic = {
            "schema": 4,
            "index_dtype": "int64",
            "effects": {"rng": None, "mutation": False},
            "buffers": [
                {
                    "access": "write",
                    "dtype": dtype_name,
                    "offset": {"op": "constant", "value": 0},
                    "size": [{"op": "constant", "value": 4}],
                    "stride": [{"op": "constant", "value": 1}],
                }
            ],
            "numel": {"op": "constant", "value": 4},
            "scalars": [],
            "ops": [
                {
                    "id": "c",
                    "op": "constant",
                    "args": [],
                    "dtype": dtype_name,
                    "semantic_dtype": dtype_name,
                    "value": literal,
                },
                {
                    "op": "store",
                    "args": ["c"],
                    "buffer": 0,
                    "dtype": dtype_name,
                    "semantic_dtype": dtype_name,
                    "index": {"op": "linear"},
                },
            ],
        }
        plan = {
            "version": 2,
            "strategy": "scalar_pointwise_baseline",
            "workgroup": [256, 1, 1],
            "vector_width": 1,
            "elements_per_unit": 1,
            "outputs_per_workgroup": 1,
            "plane_width": 0,
        }
        packet, _ = descriptor.packet(semantic, plan)
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        desc_path = case_dir / "descriptor.json"
        desc_path.write_text(json.dumps(packet, sort_keys=True))
        proc = subprocess.run(
            [str(build.compiler_path()), str(case_dir), "cpp", str(desc_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"compiler failed: {proc.stderr}"
        return (case_dir / "kernel.cu").read_text()

    # Check exact raw byte emitted in generated CUDA for key FP8 literals.
    cases = [
        (
            "float8_e4m3fn",
            just_above,
            0x39,
            None,
        ),  # exact RTNE (avoids double rounding)
        ("float8_e4m3fn", 1.0625, 0x38, torch.float8_e4m3fn),
        ("float8_e4m3fn", -0.0, 0x80, torch.float8_e4m3fn),
        ("float8_e4m3fn", 500.0, 0x7E, torch.float8_e4m3fn),
        ("float8_e4m3fn", "-nan", 0xFF, None),
        ("float8_e4m3fn", "nan", 0x7F, None),
        ("float8_e5m2", -0.0, 0x80, torch.float8_e5m2),
        ("float8_e5m2", 61440.0, 0x7C, torch.float8_e5m2),
        ("float8_e5m2", "-inf", 0xFC, torch.float8_e5m2),
        ("float8_e5m2", "inf", 0x7C, torch.float8_e5m2),
        ("float8_e5m2", "-nan", 0xFE, None),
        ("float8_e5m2", "nan", 0x7E, None),
    ]
    for idx, (dtype_name, literal, expected_byte, torch_dtype) in enumerate(cases):
        cuda = _emitted_fp8_const(idx, dtype_name, literal)
        assert re.search(rf"=\s*{expected_byte}\s*;", cuda), (
            f"{dtype_name} literal {literal!r}: expected raw byte {expected_byte} in:\n{cuda}"
        )
        if torch_dtype is not None:
            val = float(literal) if isinstance(literal, str) else literal
            pt_byte = torch.tensor(val, dtype=torch_dtype).view(torch.uint8).item()
            assert pt_byte == expected_byte, (
                f"{dtype_name} literal {literal!r}: PyTorch={pt_byte:#x} vs expected={expected_byte:#x}"
            )
