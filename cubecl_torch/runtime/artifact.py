"""The kernel artifact contract: everything needed to cache, validate and launch.

Deliberately minimal and shaped by one producer so far (the descriptor
compiler). Expect it to change when the first CubeK-produced kernel arrives.

Launch ABI: one ``u64`` device pointer per tensor parameter, in order, then one
pointer to CubeCL ``InfoBuilder`` metadata built from the tensors' element spans
and ``info_scalars``.
"""

import json
from dataclasses import dataclass, field

from cubecl_torch.runtime import dtypes, native

DTYPES = tuple(
    dtypes.BY_NAME[name].name
    for name in (
        "float32",
        "float64",
        "float16",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e5m2",
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
    )
)


class ProvenanceError(ValueError):
    """The artifact was not produced from the audited CubeCL source state."""


@dataclass(frozen=True)
class TensorParam:
    """A tensor pointer parameter and its guard: dtype plus exact layout rules."""

    dtype: str
    size: tuple
    stride: tuple
    offset: dict
    access: str = "read"
    write_indices: tuple = ()
    alignment: int = 1
    partial_write: bool = False

    def __post_init__(self):
        if self.dtype not in DTYPES or self.access not in (
            "read",
            "read_write",
            "write",
        ):
            raise ValueError(f"unsupported tensor parameter {self.dtype}/{self.access}")
        if type(self.partial_write) is not bool:
            raise ValueError(f"unsupported partial_write flag {self.partial_write!r}")
        if self.partial_write and self.access != "write":
            raise ValueError("partial_write is only valid on write buffers")
        if len(self.size) != len(self.stride):
            raise ValueError("tensor parameter size and stride ranks differ")
        if (
            type(self.alignment) is not int
            or self.alignment < 1
            or (self.alignment & (self.alignment - 1)) != 0
        ):
            raise ValueError(f"unsupported tensor alignment {self.alignment!r}")


@dataclass(frozen=True)
class ScalarParam:
    """A launch scalar in one signed-i64 metadata slot.

    ``int64`` scalars are shape values; ``positive`` ones must be > 0. A
    ``float64`` scalar is a runtime value passed as its IEEE bit pattern; layout
    rules never read it.
    """

    positive: bool = False
    dtype: str = "int64"

    def __post_init__(self):
        if self.dtype not in ("int64", "float64") or (
            self.dtype == "float64" and self.positive
        ):
            raise ValueError(
                f"unsupported scalar parameter {self.dtype}/{self.positive}"
            )


@dataclass(frozen=True)
class Guard:
    """A launch-scalar guard, reported as an extent mismatch.

    ``range``: ``minimum <= rules[0] <= maximum`` (either bound may be None).
    ``member``: the tuple of rule values is one of ``allowed``.
    ``output_numel``: tensor ``buffer``'s numel equals ``rules[0]``; ``buffer``
    None (the only form before multi-output kernels, serialized without the
    field) means the last tensor.
    ``storage_span``: ``0 <= rules[0] <= span_elems(buffer)`` and within the
    live tensor's accessible storage elements from ``data_ptr()``.
    ``stride_product``: ``rules[0] >= 0``, ``rules[1] >= 0``, and
    ``rules[0] <= 1 or (rules[0] - 1) * rules[1] <= maximum``.
    """

    kind: str
    rules: tuple
    message: str
    minimum: int | None = None
    maximum: int | None = None
    allowed: tuple = ()
    buffer: int | None = None

    def __post_init__(self):
        if self.kind not in (
            "range",
            "member",
            "output_numel",
            "storage_span",
            "stride_product",
        ):
            raise ValueError(f"unknown guard kind {self.kind!r}")


@dataclass(frozen=True)
class LaunchShape:
    grid: dict
    block: tuple
    shared_bytes: int = 0


@dataclass(frozen=True)
class KernelArtifact:
    ptx: bytes
    entry: str
    tensors: tuple
    scalars: tuple
    # Logical extent; zero means "no launch" and skips the alias check.
    extent: dict
    info_scalars: tuple
    metadata_words: int
    launch: LaunchShape
    guards: tuple = ()
    # Device requirements checked against driver queries at load time.
    threads: int = 256
    plane_width: int = 0
    # Pure kernels (no RNG or mutation) may be launched repeatedly for timing.
    repeatable: bool = True
    provenance: dict = field(default_factory=dict)
    # Optional loop-extent rules ({"linear": rule, "reduction": rule?}) used to
    # prove write indices stay confined to declared strided output footprints.
    loop_bounds: dict | None = None

    def contract(self):
        """JSON-serialisable contract without the PTX bytes."""
        return {
            "entry": self.entry,
            "tensors": [
                {
                    "dtype": t.dtype,
                    "size": list(t.size),
                    "stride": list(t.stride),
                    "offset": t.offset,
                    "access": t.access,
                    **(
                        {}
                        if not t.write_indices
                        else {"write_indices": list(t.write_indices)}
                    ),
                    **({} if t.alignment == 1 else {"alignment": t.alignment}),
                    **({} if not t.partial_write else {"partial_write": True}),
                }
                for t in self.tensors
            ],
            "scalars": [
                {"positive": s.positive, "dtype": s.dtype} for s in self.scalars
            ],
            "extent": self.extent,
            "info_scalars": list(self.info_scalars),
            "metadata_words": self.metadata_words,
            "launch": {
                "grid": self.launch.grid,
                "block": list(self.launch.block),
                "shared_bytes": self.launch.shared_bytes,
            },
            "guards": [
                {
                    "kind": g.kind,
                    "rules": list(g.rules),
                    "message": g.message,
                    "minimum": g.minimum,
                    "maximum": g.maximum,
                    "allowed": [list(a) for a in g.allowed],
                    **({} if g.buffer is None else {"buffer": g.buffer}),
                }
                for g in self.guards
            ],
            "threads": self.threads,
            "plane_width": self.plane_width,
            "repeatable": self.repeatable,
            "provenance": self.provenance,
            **({} if self.loop_bounds is None else {"loop_bounds": self.loop_bounds}),
        }

    @classmethod
    def from_contract(cls, contract, ptx):
        c = contract
        return cls(
            ptx=ptx,
            entry=c["entry"],
            tensors=tuple(
                TensorParam(
                    t["dtype"],
                    tuple(t["size"]),
                    tuple(t["stride"]),
                    t["offset"],
                    t["access"],
                    tuple(t.get("write_indices", ())),
                    t.get("alignment", 1),
                    t.get("partial_write", False),
                )
                for t in c["tensors"]
            ),
            scalars=tuple(
                ScalarParam(s["positive"], s.get("dtype", "int64"))
                for s in c["scalars"]
            ),
            extent=c["extent"],
            info_scalars=tuple(c["info_scalars"]),
            metadata_words=c["metadata_words"],
            launch=LaunchShape(
                c["launch"]["grid"],
                tuple(c["launch"]["block"]),
                c["launch"]["shared_bytes"],
            ),
            guards=tuple(
                Guard(
                    g["kind"],
                    tuple(g["rules"]),
                    g["message"],
                    g["minimum"],
                    g["maximum"],
                    tuple(tuple(a) for a in g["allowed"]),
                    g.get("buffer"),
                )
                for g in c["guards"]
            ),
            threads=c["threads"],
            plane_width=c["plane_width"],
            repeatable=c["repeatable"],
            provenance=c["provenance"],
            loop_bounds=c.get("loop_bounds"),
        )

    def contract_json(self):
        return json.dumps(self.contract(), indent=2, sort_keys=True)


def audited_provenance():
    """The provenance fields every loadable artifact must carry unchanged."""
    return {"sources": native.source_state()}


def check_provenance(provenance):
    for name, expected in audited_provenance().items():
        actual = provenance.get(name)
        if actual != expected:
            raise ProvenanceError(
                f"artifact provenance mismatch: {name} is {actual!r}, audited state is {expected!r}"
            )
