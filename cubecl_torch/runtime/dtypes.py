"""Authoritative Python static dtype facts for ``cubecl_torch``.

This module records static type metadata only (canonical descriptor/runtime
name, ``torch.dtype``, byte width, kind, signedness, and bit width). Capability
policies — which dtypes a layer admits for storage, reductions, vectorization,
or bridge execution — remain explicitly owned by their respective modules so
declaring a static dtype fact never silently changes admission or ABI rules.

Mirrors ``cubecl_torch/native/src/ir.rs`` ``DTYPE_FACTS`` and is checked for
exact parity by ``cubecl_torch/testing/test_dtype_consistency.py``.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class DtypeSpec:
    """Static facts for one declared dtype."""

    name: str
    torch_dtype: torch.dtype
    itemsize: int
    kind: str  # "float", "int", or "bool"
    signed: bool
    bits: int

    def __post_init__(self):
        if self.kind not in ("float", "int", "bool"):
            raise ValueError(f"unknown dtype kind {self.kind!r} for {self.name}")
        if self.torch_dtype.itemsize != self.itemsize:
            raise ValueError(
                f"itemsize mismatch for {self.name}: "
                f"declared {self.itemsize}, torch reports {self.torch_dtype.itemsize}"
            )


SPECS: tuple[DtypeSpec, ...] = (
    DtypeSpec("float32", torch.float32, 4, "float", True, 32),
    DtypeSpec("float16", torch.float16, 2, "float", True, 16),
    DtypeSpec("bfloat16", torch.bfloat16, 2, "float", True, 16),
    DtypeSpec("float8_e4m3fn", torch.float8_e4m3fn, 1, "float", True, 8),
    DtypeSpec("float8_e5m2", torch.float8_e5m2, 1, "float", True, 8),
    DtypeSpec("float64", torch.float64, 8, "float", True, 64),
    DtypeSpec("bool", torch.bool, 1, "bool", False, 1),
    DtypeSpec("int8", torch.int8, 1, "int", True, 8),
    DtypeSpec("int16", torch.int16, 2, "int", True, 16),
    DtypeSpec("int32", torch.int32, 4, "int", True, 32),
    DtypeSpec("int64", torch.int64, 8, "int", True, 64),
    DtypeSpec("uint8", torch.uint8, 1, "int", False, 8),
)

BY_NAME: dict[str, DtypeSpec] = {spec.name: spec for spec in SPECS}
BY_TORCH: dict[torch.dtype, DtypeSpec] = {spec.torch_dtype: spec for spec in SPECS}

# Integer and bool value dtypes: canonical name -> (signed, width in bits; bool is 1).
INTEGERS: dict[str, tuple[bool, int]] = {
    spec.name: (spec.signed, spec.bits)
    for spec in SPECS
    if spec.kind in ("bool", "int")
}

# Pre-encoded ``(name, ascii_bytes)`` lookup for bridge FFI marshaling, keyed by
# both ``torch.dtype`` and canonical name.
DTYPE_INFO: dict[torch.dtype | str, tuple[str, bytes]] = {
    key: (spec.name, spec.name.encode("ascii"))
    for spec in SPECS
    for key in (spec.torch_dtype, spec.name)
}
