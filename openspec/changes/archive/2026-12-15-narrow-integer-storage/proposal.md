# Proposal

## Why

Integer value arithmetic (`int8`, `int16`, `int32`, `int64`, `uint8`) is already implemented and qualified (`4x9.1`), and `frexp` already produces `int32` exponents, yet tensor storage remains limited to `{float32, float16, bfloat16, bool, int64}`. Adding narrow integer storage (`int8`, `int16`, `int32`, `uint8`) — as Change A (`4x9.11.1`) of the three-way `4x9.11` split recorded in `docs/numerical-types-audit.md` — closes the integer storage gap across pointwise, indirect-indexing, multi-output, and reduction kernels while consolidating duplicated authoritative dtype facts before FP8 (`4x9.11.2`) and `float64` (`4x9.11.3`) follow.

## What Changes

- **Mechanical, behavior-preserving dtype-fact consolidation:**
  - Introduce one authoritative Python dtype-facts module in `cubecl_torch/runtime/` (preserving the `compiler -> runtime` layer boundary) and consolidate Rust static dtype facts in `cubecl_torch/native/src/ir.rs` (`elem`, `elem_name`, `elem_bytes`, `integer`).
  - Keep admission, descriptor schema, artifact ABI, physical legality/vectorization, and runtime/bridge execution policies independent in their own modules, deriving only static type facts from the shared tables.
  - Add an automated Python <-> Rust consistency test verifying exact set equality over the complete declared shared dtype domain (with an explicit allowlist for any intentionally language-specific entries) and agreement on names, byte sizes, signedness, and bit widths; verify zero IR/CUDA/PTX diffs plus unchanged admission/rejection decisions, descriptor/artifact identities, planning, and runtime validation before any new storage dtypes are admitted.
- **Core narrow-integer storage (`int8`, `int16`, `int32`, `uint8`):**
  - Admit `int8`, `int16`, `int32`, and `uint8` tensor storage across `admission`, `codegen`, `descriptor`, `artifact`, `launch`, `legality`, `plan.rs` (pointwise vector widths up to 16 B on existing catalog plans: `int32` up to 4, `int16` up to 8, `int8`/`uint8` up to 8), and `runtime/bridge.py`.
  - Qualify storage-boundary semantics: sign-extension vs. zero-extension on load, wrapping/narrowing on store, float-to-int and int-to-float at storage boundaries, `to_dtype_bitcast` between same-size narrow storage dtypes (e.g. `float32 <-> int32`, `float16/bfloat16 <-> int16`, `int8 <-> uint8`), masked fills (`F.pad`), `arange`/`full` outputs, mixed-width fusion, scalar-vs-vectorized equivalence, runtime ABI/alignment/misaligned-pointer guards, and dual-GPU RTX 3080/3090 timing against Inductor+Triton.
- **Separately scoped semantic extensions (each with its own acceptance criteria):**
  - **Auxiliary integer outputs (`frexp`):** Admit `torch.frexp(x)` returning `(mantissa, exponent_int32)` directly into `int32` storage in a single multi-output kernel without casting to `int64`.
  - **Narrow-integer indirect indexing and integer-output gathers:** Separate public PyTorch `int32` indexing ops (`x[idx]` preserving negative wrapping; `index_select`, `F.embedding`, and `gather` preserving non-wrapping bounds checks; never misrouting `uint8` mask semantics or requiring direct `int8`/`int16`/`uint8` indices where eager rejects them) from internal narrow-integer indirect/address expressions (`int8`/`int16`/`int32`/`uint8` widened to `int64` via sign/zero extension before the `0 <= idx < size` `RequireOp` bounds check), and admit direct non-atomic integer-storage outputs on indirect-read kernels (e.g., `int_table[idx]`) while keeping `atomic_add` restricted to `float32`.
  - **Direct (non-indirect) integer buffers in reductions and CubeK bridge:** Admit direct integer storage buffers (`int8`, `int16`, `int32`, `uint8`, `int64`) in reduction kernels (`PATHS["reduction"].storage`, `native/src/reduction/analysis.rs`, `runtime/bridge.py`, and fused/composed CubeK bridge paths) for float-accumulated reductions (e.g., `x_int8.float().sum(-1)`, `(x_uint8.float() * scale).sum(-1)`, or non-reduced integer outputs qualified by exact bit equality, mixed-width alignment, strided storage, and alias/store-footprint guarantees), while keeping indirect gather-then-reduce (`4z8.25`) and integer reduction combiners (`4x9.18`) explicitly refused.
- **Inventory & qualification updates:** Update `cubecl_torch/testing/coverage_inventory.py` and regenerated `coverage_inventory.md` (marking `int8/int16/int32/uint8 storage` implemented with its declared domain and updating the `frexp` note).

## Capabilities

### New Capabilities
- `narrow-integer-storage`: Authoritative dtype-fact consolidation with Python/Rust sync enforcement, `int8`/`int16`/`int32`/`uint8` tensor storage across pointwise, vectorized, indirect-indexing, and direct reduction/CubeK kernels, and storage-boundary numerical/ABI/timing qualification.

### Modified Capabilities
- `integer-arithmetic`: Narrow integer storage (`int8`, `int16`, `int32`, `uint8`) is admitted rather than rejected; integer reductions (`4x9.18`), unsigned integer widths beyond `uint8`, and op-level bool arithmetic remain rejected by name.
- `float-sign-exponent`: `torch.frexp(x)` directly produces `int32` stored exponent outputs without requiring a cast to `int64`.
- `composed-reductions`: Composed and fused CubeK reductions admit direct (non-indirect) integer storage buffers (`int8`, `int16`, `int32`, `uint8`, `int64`) feeding float-accumulated reductions, while continuing to refuse indirect indexing inside reductions (`4z8.25`) and integer reduction combiners (`4x9.18`).

## Impact

- **Python (`cubecl_torch`):** new `runtime/dtypes.py`, plus updates to `runtime/{artifact,launch,bridge}.py`, `compiler/descriptor.py`, `inductor/{admission,codegen,legality,tuning}.py`, and `testing/{coverage_inventory.py,coverage_inventory.md}` + new qualification/consistency/timing tests.
- **Rust (`cubecl_torch/native` & `cubecl_torch/native/bridge`):** `native/src/{ir,plan,effects}.rs`, `native/src/reduction/analysis.rs`, `native/bridge/src/{lib,composed,fused}.rs`.
- **Ecosystem (`sources/cubecl`, `sources/cubek`):** No planned changes unless Group 2/3 qualification uncovers a real C++ vector-struct or CubeK tile-vectorization issue on 1/2/4-byte integer buffers (in which case fixes go directly into `sources/` per `docs/architecture.md`).
- **Explicit non-goals (separate changes/beads):** FP8 storage & conversion contracts (`4x9.11.2`), `float64` storage/compute/reductions (`4x9.11.3`), `float64` index constants (`4z8.8`), `uint16`/`uint32`/`uint64` storage, integer reduction combiners (`4x9.18`), indirect gather-then-reduce (`4z8.25`), and `atomic_add` on integer dtypes.
