# Design

## Context

See `proposal.md` for motivation and `docs/numerical-types-audit.md` for the full cross-layer audit against `sources/cubecl @ 831ada82c` and `sources/cubek @ c43230fd4`.

Today, integer value arithmetic for `int8`, `int16`, `int32`, `int64`, and `uint8` is already implemented and qualified (`4x9.1`) in `cubecl_torch/inductor/admission.py`, `cubecl_torch/inductor/codegen.py`, `cubecl_torch/native/src/ir.rs`, and `cubecl_torch/native/src/semantic.rs`. However, tensor storage is restricted to `{float32, float16, bfloat16, bool, int64}` across ~13 duplicated tables and checks in Python and Rust, while `indirect_indexing` requires `int64` inputs, `indirect_reasons` refuses non-float outputs even on plain indirect reads, and reduction kernels restrict storage to `{float32, float16, bfloat16, bool}`.

### Alignment with `docs/architecture.md`

- **Moves toward the target architecture:**
  - Separates authoritative static type facts from layer-specific capability policies before adding more numerical formats (`4x9.11.2` FP8, `4x9.11.3` `float64`).
  - Admits direct integer buffers on the live CubeK fused/composed reduction bridge (`sources/cubek` + `native/bridge`) rather than adding any new physical strategies to the frozen native catalog.
  - Keeps the frozen legacy pointwise catalog (`vector_width in {1, 2, 4, 8}`) unchanged unless timing measurements prove a concrete gap that warrants an explicit ecosystem or catalog decision.
- **CubeCL / CubeK reuse check:** `sources/cubecl` (`cubecl-ir`, `cubecl-cpp`) already implements `I8`, `I16`, `I32`, `U8` scalar and generic aligned `T_N` vector structs (`DeclareVectorTypesPass`), small-int promotion guards (`is_small_int`), and `TypeUsage::all()` registration. `sources/cubek` (`cubek-reduce`, `compose`) already accepts arbitrary `ElemType` operands and `ComposedBody` already handles `i8..i64`/`u8..u64` in `outer_words_for_elem` and `pack`/`unpack_outer_scalar`. No new CubeCL/CubeK kernel strategies are needed unless qualification exposes an upstream/local bug (e.g., 1-byte vector alignment or C++ promotion).

## Goals / Non-Goals

**Goals:**
- Consolidate duplicated static dtype facts into one Python source of truth (`cubecl_torch/runtime/dtypes.py`) and one Rust source of truth (`cubecl_torch/native/src/ir.rs`), enforced by an automated Python <-> Rust consistency test, as a mechanical behavior-preserving first step (0 manifest IR/CUDA/PTX diffs).
- Admit `int8`, `int16`, `int32`, and `uint8` tensor storage across pointwise kernels (scalar and vectorized up to 16 B on existing catalog widths), runtime ABI/launch validation, `frexp` direct `int32` exponent storage, narrow-integer indirect indexing and integer-output gathers, and direct (non-indirect) integer buffers in reduction/CubeK kernels.
- Explicitly qualify storage-boundary semantics (sign/zero extension, wrapping/narrowing, float<->int, bitcasts, mixed-width fusion, scalar vs. vector equivalence, ABI guards) and dual-GPU RTX 3080/3090 performance against Inductor+Triton.

**Non-Goals:**
- No FP8 (`4x9.11.2`), `float64` (`4x9.11.3`), `float64` index constants (`4z8.8`), or `uint16`/`uint32`/`uint64` storage.
- No integer reduction combiners (`4x9.18`), no indirect indexing inside reductions (`4z8.25`), and no `atomic_add` on integer buffers.
- No new physical strategies added to the frozen native reduction catalog.
- No premature universal floating-point descriptor or generalized quantization type system (those belong to Track B, epic `uaj`).

## Decisions

### Decision 1: Authoritative dtype-facts placement and layer boundaries

**Choice:** Add `cubecl_torch/runtime/dtypes.py` as the single Python source of static dtype facts (`DtypeSpec(name, torch_dtype, itemsize, kind, signed, bits)` plus derived lookup maps `BY_NAME`, `BY_TORCH`, `INTEGERS`), and expand `cubecl_torch/native/src/ir.rs` as the single Rust source (`elem`, `elem_name`, `elem_bytes`, `integer`).

**Rationale:** `openspec/specs/descriptor-compiler/spec.md` requires `compiler` to depend only on `runtime` (never `inductor`), and `kernel-runtime/spec.md` requires `runtime` to import without `compiler` or `inductor`. Placing static dtype facts in `cubecl_torch/runtime/dtypes.py` lets `runtime/{artifact,launch,bridge}.py`, `compiler/descriptor.py`, and `inductor/{admission,codegen,legality}.py` all import static facts without violating layer boundaries. Meanwhile, *policy* sets (`STORAGE`, `PATHS["reduction"].storage`, `BRIDGE_FLOATS`, `OP_RULES`, vector width caps) stay explicitly defined in their owning layer so adding a dtype fact never silently admits it everywhere.

**Synchronization check:** Add a unit test (`test_dtype_consistency.py`) that queries Rust's authoritative table (via a read-only bridge inspection entry point) and asserts **exact set equality over the complete declared shared dtype domain** — not merely agreement over the intersection — plus 1:1 agreement on canonical name, byte width, signedness, and bit width. Any intentionally language-specific entry (such as Rust-only internal `uint16`/`uint32`/`uint64` mappings in `composed.rs` if kept, or Python-only runtime metadata) must be named in an explicit, documented allowlist asserted by the test so any unannounced addition on either side fails CI.

**Consolidation gate:** Group 1 is strictly mechanical and behavior-preserving: beyond zero IR, CUDA, and PTX diffs across the 336-case manifest, it must preserve exact manifest descriptor and artifact-key digests, admission/rejection decisions (including `rejections="all"`), physical plan selection, and runtime validation contracts before Group 2 admits any new storage dtypes.

**Alternative considered:** Generating Python from Rust (or vice versa) at build time. Rejected as unnecessary build complexity for a small static table when an automated runtime/unit test enforces exact parity cleanly.

### Decision 2: Pointwise vectorization widths for 1/2/4-byte integer storage

**Choice:** Allow `int32`, `int16`, `int8`, and `uint8` in pointwise `vector_pointwise` plans under the existing `width * bytes <= 16` rule and existing catalog widths (`width in {2, 4, 8}`):
- `int32` (4 B): `width in {2, 4}` (up to 16 B)
- `int16` (2 B): `width in {2, 4, 8}` (up to 16 B)
- `int8`, `uint8` (1 B): `width in {2, 4, 8}` (up to 8 B initially)

Both `inductor/legality.py` and `native/src/plan.rs` derive element byte widths from the authoritative tables (`runtime/dtypes.py` and `ir::elem_bytes`) instead of hardcoded `match` arms. Alignment check remains `tensor.data_ptr() % min(16, width * element_size()) == 0`.

**Rationale:** Preserves the frozen pointwise plan catalog without adding new plan names prematurely. During Group 2/4 timing on RTX 3080 and RTX 3090 at 4M elements, we will directly measure whether 8-byte transactions (`int8`/`uint8` `width = 8`) match Inductor+Triton's bandwidth or whether a 16-byte (`width = 16`) vector plan (or CubeCL ecosystem pointwise path) is needed; any measurable gap will be fixed in scope or tracked with SASS/bandwidth evidence.

**Alternative considered:** Immediately adding `width = 16` pointwise plans to the frozen catalog. Rejected before measuring because 8-byte coalesced warp loads (`32 * 8 B = 256 B` per warp = 8 cache sectors) often already saturate DRAM bandwidth on Ampere, and `docs/architecture.md` discourages growing the frozen catalog without measured need.

### Decision 3: Public `int32` indexing semantics vs. internal narrow-integer address expressions

**Verified pinned PyTorch CUDA (`2.14.1+cu130`, `cuda:1`) behavior:**
- `x[idx]` (advanced indexing): accepts `int64` and `int32` (wrapping negative indices `-1 -> N-1`); rejects `int16` and `int8` (`IndexError`); treats `uint8` as a deprecated **boolean mask** (NOT integer indices).
- `torch.index_select`, `F.embedding`, `torch.gather`: accept `int64` and `int32` with **non-wrapping** bounds checks (negative indices fail bounds checks); reject `int16`, `int8`, and `uint8` (`NotImplementedError` / `RuntimeError`).
- `torch.take`: accepts `int64` only (rejects `int32`/`int16`/`int8`/`uint8`).

**Choice:**
1. **Public PyTorch operators:** Qualify `int32` indices for `x[idx]` (preserving negative wrapping), `torch.index_select` (which eager CUDA bounds-checks without wrapping and PyTorch's own `torch._decomp` decomposes to `x[idx]` under `torch.compile`), `F.embedding`, and `torch.gather` (preserving non-wrapping bounds rejection). Do NOT require direct `int8`/`int16`/`uint8` indices on these public operators, and verify `uint8` advanced indexing is never misrouted as integer indexing.
2. **Internal `indirect_indexing` / address expressions:** In `inductor/codegen.py::indirect_indexing`, accept any non-bool integer IR value (`int8`, `int16`, `int32`, `uint8`, `int64`). If `value.dtype != torch.int64`, widen via `self.convert(value, torch.int64)` (sign-extending signed widths, zero-extending `uint8`) before emitting the existing `int64` `"indirect"` descriptor op and its `[0, size)` `RequireOp` check. Qualify narrow-integer internal indirect/address widening separately at the codegen/descriptor level.
3. **Direct integer-output gathers:** In `inductor/admission.py::indirect_reasons`, replace the blanket `writes not in FLOATS` refusal so direct (non-atomic) stores in indirect-read kernels admit any supported `STORAGE` dtype (enabling `int_table[idx]`), while keeping `atomic_add` restricted to `float32` and non-deterministic mode.

**Rationale:** Separating public PyTorch operator contracts from internal narrow-integer address widening respects PyTorch's actual semantics (especially `uint8` mask indexing and per-op negative-index wrapping) while still ensuring `CubeCLKernel.indirect_indexing` handles any non-bool integer IR value cleanly without schema changes to `"indirect"`.

**Alternative considered:** Supporting `int32` directly inside `"indirect"` in `effects.rs`, or testing `int8`/`int16`/`uint8` directly through public `embedding`/`x[idx]`. Rejected because schema-4 index arithmetic is `int64` and eager PyTorch either rejects `int8`/`int16`/`uint8` or gives `uint8` mask semantics.

### Decision 4: Direct (non-indirect) integer buffers in reductions and CubeK bridge

**Choice:**
1. Extend `PATHS["reduction"].storage` in `inductor/admission.py` and the buffer-dtype check in `native/src/reduction/analysis.rs` from `{float32, float16, bfloat16, bool}` to all admitted `STORAGE` dtypes (`float32`, `float16`, `bfloat16`, `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`).
2. Keep `reduction` op admission strictly float-accumulated (`sum`/`max`/`min` over floating values, Welford over `float32`) so integer reduction combiners (`4x9.18`) stay explicitly refused, and keep `indirect_reasons` / `effects` refusing indirect indexing inside reductions (`4z8.25`).
3. Extend `runtime/bridge.py::_DTYPE_INFO` to cover all authoritative dtypes from `runtime/dtypes.py` (so bridged launches marshal integer buffers without fallback string formatting), and verify/enable direct integer buffer handling across `inductor/legality.py` (`fused_operand`, `composed_reduce_reason`, `vector_element_stores`), `native/bridge/src/fused.rs`, and `native/bridge/src/composed.rs`.
4. Plain `cubek_reduce` (`legality.cubek_reason`) remains float-only (`BRIDGE_FLOATS`) because a plain reduction of an integer buffer without a cast would be an integer reduction (`4x9.18`); a reduction of `x_int8.float().sum(-1)` contains a cast op and routes through the fused/composed ecosystem paths (`FusedKernel` / `ComposedKernel`) or legacy native plans.

**Rationale:** Real workloads (quantized dequantize-then-reduce like `(x_int8.float() * scale).sum(-1)`, masks/auxiliary integer buffers in reduction bodies) have direct non-indirect integer buffers with float32 accumulators. Routing them through the live CubeK fused/composed bridge aligns with `docs/architecture.md`.

**Watchout:** In `native/bridge/src/composed.rs` (`ComposedBody::new`), verify `storage_elem` and per-buffer vector width calculation (`compute_stage_vec_widths`) when mixing 1-byte (`int8`/`uint8`), 2-byte (`int16`), 4-byte (`int32`/`float32`), and 8-byte (`int64`) buffers in the same kernel so each buffer's alignment and vector width stay legal (`width * elem_size <= 16` and pointer alignment satisfied). Explicitly qualify **non-reduced integer outputs** (both per-element and outer-scope) in composed reductions using **exact bit equality** (never float reduction tolerances), covering mixed-width alignment, strided integer output views, and existing alias/store-footprint (`g8b`) disjointness and confinement guarantees. Legacy native reduction vector plans keep float-only vectorization (falling back to scalar on integer buffers) while the CubeK bridge handles vectorized integer loads/stores.

### Decision 6: Float-to-integer exceptional conversion policy & exact bitcast qualification

**Choice:** Classify float-to-integer storage conversions explicitly into three buckets:
1. **Documented semantics:** finite in-range values truncate toward zero.
2. **Observed target-specific behavior:** `NaN`, `±inf`, and out-of-range values wrap via a wider integer on eager CUDA, whereas Triton saturates them.
3. **Intentional compatibility policy:** per `openspec/specs/integer-arithmetic/spec.md`, CubeCL follows eager CUDA on exceptional float-to-integer conversions where it costs nothing measurable (recording Triton differences explicitly in tests rather than claiming a universal cross-backend IEEE/PyTorch guarantee).

For `to_dtype_bitcast`, qualify exact encoded bit patterns on `float32 <-> int32`, `float16 <-> int16`, `bfloat16 <-> int16`, and `int8 <-> uint8` including `+0.0`, `-0.0`, subnormals, `±inf`, and relevant `NaN` encodings (noting the existing open bead `ddu` for half-precision `NaN` canonicalization through `f16`/`bf16 <-> f32` compute round-trips).

### Decision 5: `frexp` direct `int32` exponent storage

**Choice:** No new op lowering is needed — `CubeCLOps.frexp` already produces `(mantissa, exponent: int32)` and `admission.py::frexp_component` already types component `1` as `torch.int32`. Admitting `int32` storage in `STORAGE`, `codegen.check_buffer`, `descriptor`, `artifact`, and `launch` unlocks `torch.frexp(x)` returning `(mantissa, exponent_int32)` directly in a single multi-output kernel. Add dedicated acceptance tests covering `float32`/`float16`/`bfloat16` inputs (including subnormals, `±0.0`, `±inf`, `NaN`) and verifying single-kernel multi-output execution.

## Risks / Trade-offs

- **[Risk] C++ integer promotion or vector-struct codegen quirks for `int8`/`uint8`/`int16` in `cubecl-cpp`** → Mitigation: Group 2 explicitly tests `int8`, `int16`, `int32`, and `uint8` scalar AND vectorized kernels (`width = 2, 4, 8`) with boundary values (`MIN`, `MAX`, `-1`, `0`, `1`, `127`, `128`, `255`), inspecting generated CUDA/PTX if any discrepancy appears.
- **[Risk] 1-byte `int8`/`uint8` pointwise kernels limited to `width = 8` (8 B) may trail Triton's 16 B vector loads at 4M elements** → Mitigation: Measure on RTX 3080 & RTX 3090 in Group 2/4; if a real bandwidth gap exists, either add `width = 16` for 1-byte storage or record/fix per project standard.
- **[Risk] Mixed-size buffers (`int8` + `float32` or `int64` + `float32`) in CubeK fused/composed reductions could hit vector-width or alignment mismatches** → Mitigation: Audit `composed.rs::compute_stage_vec_widths` and `fused.rs` buffer vector widths in Group 3c and add explicit mixed-dtype reduction tests (including `int8`+`f32`, `uint8`+`bf16`, `int32`+`f32`, `int64`+`f32`, and unaligned sub-slice pointers).
- **[Risk] `tuning.py::compare()` handling of narrow integer dtypes** → Mitigation: Verify `tuning.py::compare()` compares non-float outputs (`int8`/`int16`/`int32`/`uint8`) bit-for-bit identically without relying on `BITS` float bitcast map (already checked: `compare()` falls through to exact equality when `dtype not in BITS` and not floating-point; confirm with tests).
- **[Risk] Descriptor/artifact key churn during Group 1 refactor** → Mitigation: Group 1 is strictly behavior-preserving; run the 336-case `manifest_check` right after Group 1 and require 0 IR/CUDA/PTX diffs before starting Group 2.

## Migration Plan

Execute in 4 checkpointed task groups (per `openspec-apply-checkpoints`: quality gates + fresh review + commit per group):
1. **Group 1:** Mechanical dtype-fact consolidation (`runtime/dtypes.py` + `native/src/ir.rs`) + Python/Rust consistency test + 0-diff manifest gate.
2. **Group 2:** Core narrow-integer storage (`int8`, `int16`, `int32`, `uint8`) across pointwise scalar/vectorized, ABI/launch guards, storage-boundary numerical qualification, and dual-GPU timing check.
3. **Group 3:** Separately verified semantic extensions — `3a` `frexp` direct `int32` output, `3b` narrow-int indirect indexing & integer-output gathers, `3c` direct non-indirect integer buffers in reduction & CubeK fused/composed kernels.
4. **Group 4:** Inventory update (`coverage_inventory.py`/`.md`), full dual-GPU timing & qualification report, full `pytest -n 4`, `manifest_check`, and `ruff`/`cargo fmt`/`clippy`.
