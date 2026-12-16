# Numerical Types, Precision & Representation Audit

Status: **baseline audit & dual-track charter** (2026-12-15).
Pinned ecosystem baseline: `sources/cubecl` @ `831ada82c` (`0.12.0-pre.3`), `sources/cubek` @ `c43230fd4` (`0.4.0-pre.3`), PyTorch `2.14.1+cu130` on CPython 3.14t (GIL disabled), local GPUs RTX 3080 / RTX 3090 (Ampere `sm_86`).

This document records the cross-layer audit of numerical types across `cubecl_torch`, `sources/cubecl`, and `sources/cubek`, and establishes the **dual-track structure** separating immediate Inductor backend contract coverage (**Track A — `4x9.11`**) from broader numerical-type and precision architecture research (**Track B — epic `uaj`**). Background exploration notes in [`docs/dtype-raw.md`](dtype-raw.md) are preserved as non-normative discussion material.

- **Track A is not blocked on Track B:** existing `4x9.11` coverage work proceeds cleanly in independently scoped changes without waiting for the broader research to finish.
- **Track B is not constrained to `coverage_inventory.md`:** it treats `cubecl_torch` + CubeCL/CubeK as a general PyTorch compute backend (covering framework promotion, compiler IR, physical storage/packing, conversion semantics, quantization, FP4/low-precision training, performance, interoperability, and qualification infrastructure), while ensuring Track A does not bake in assumptions that conflict with it.

---

## 1. Independent Capability & Qualification Dimensions

A dtype or operation is never simply "supported" or "unsupported", and its properties do **not** form a single linear ladder. Emulation, native acceleration, semantic qualification, and hardware testing are **independent dimensions** (for example, a software-emulated FP8 path on Ampere `sm_86` can be semantically qualified and hardware-tested locally without being natively accelerated; conversely, a natively accelerated instruction can be implemented without yet being semantically qualified):

| Dimension | Values / Questions Answered |
| --- | --- |
| **Representation** | Can IR types, storage layouts, or descriptor/ABI encodings name and carry the format? |
| **Backend implementation** | Does lowering/codegen exist for a given target backend (`cuda-cpp`, `hip`, `metal`, `llvm`, `wgpu`, `spirv`)? |
| **Execution mode** | Is execution **emulated** (software codec, upcast/downcast, unpacked arithmetic) or **natively accelerated** (native scalar, vector, atomic, or tensor-core MMA/scaled-MMA instructions)? |
| **Semantic qualification** | Has behavior been audited and verified against explicit contracts (rounding, saturation, overflow, underflow/subnormals, `±inf`, `NaN`, signed zero, bitcast, fusion/intermediate rounding, per-op index rules)? |
| **Hardware testing** | Has execution been verified on actual target silicon (vs. compile-only or host/unit-tested)? |
| **Longitudinal qualification (our implementation)** | Have our compiled kernels been qualified over repeated stateful updates (hundreds/thousands of optimizer steps) to catch update suppression and state-evolution drift? |

### Hardware Qualification Scope & External Evidence Distinction

Qualification records must state both the hardware scope tested on **our implementation** and keep **external feasibility evidence** strictly separate:

1. **Local native silicon (`sm_86`):** RTX 3080 (primary timing) and RTX 3090 (confirmation) native Ampere execution (`f32`, `f16`, `bf16`, `f64`, integers, `tf32`).
2. **Local software emulation (`sm_86`):** Formats without native Ampere instructions verified locally through software codecs/emulation (e.g., FP8 via `cuda_fp8.h` / `LowerMinifloatCastPass`, sub-byte packed formats).
3. **Cloud-native target silicon:** Ada (`sm_89`, `6uj`), Hopper (`sm_90`, `kg2`), Blackwell (`sm_100`/`sm_120`, `kg2`), plus future HIP/Metal/XPU hardware.
4. **Multi-GPU / distributed testing:** Cross-device numerical consistency, collective dtypes, and RNG/checkpointing consistency across replicas.
5. **Longitudinal testing of `cubecl_torch`:** Repeated training/optimizer-step state-evolution tests executed directly on our kernels.
6. **External large-scale convergence evidence (non-qualifying reference):** Published external studies (such as BluFlow-Trainer's 100-step MOSS runs or SDNQ benchmarks) provide feasibility evidence and failure-mode clues, **never** qualification of `cubecl_torch` itself.

---

## 2. Cross-Layer Dtype Audit (`cubecl_torch`)

Auditing all 13 dtype touchpoints across Python, the Rust descriptor compiler, and the Rust bridge reveals a mix of **duplicated authoritative type facts** and **legitimate layer-specific capability policies**:

| Layer / File | Duplicated Authoritative Facts | Legitimate Layer-Specific Policy |
| --- | --- | --- |
| `cubecl_torch/compiler/descriptor.py` | `DTYPES` (5 storage names), `INTEGERS` `(signed, width)` | Schema-level valid descriptor dtypes & scalar dtypes |
| `cubecl_torch/runtime/artifact.py` | `DTYPES` (copy of `descriptor.DTYPES`) | Artifact ABI validation |
| `cubecl_torch/runtime/launch.py` | `STORAGE_DTYPES` (`str -> torch.dtype`), `DTYPE_ELEM_SIZES` | Runtime launch contract checks |
| `cubecl_torch/runtime/bridge.py` | `_DTYPE_INFO` (`torch.dtype/str -> (str, bytes)`; currently only `f32`/`f16`/`bf16`) | Bridge FFI marshaling |
| `cubecl_torch/inductor/admission.py` | Rebuilds `INTEGERS` from `descriptor`, hardcodes `STORAGE` | `OP_RULES`, `PATHS["reduction"].storage`, `EXTERN_INPUT_DTYPES` |
| `cubecl_torch/inductor/codegen.py` (`DTYPES`, `FLOAT_BITS`) | `DTYPES` (`torch.dtype -> str`), `FLOAT_BITS` (`float -> int_bits`) | Compute dtype selection (`get_computation_dtype`), bit-level decompositions |
| `cubecl_torch/inductor/codegen.py` (`check_buffer`) | Hardcoded `(*FLOATS, torch.bool, torch.int64)` check | Kernel buffer storage admission guard |
| `cubecl_torch/inductor/legality.py` | Re-lists `floats` + `"int64"` | Vector transaction widths (`<= 16 B`), alignment, CubeK routing |
| `cubecl_torch/native/src/ir.rs` | `INTEGERS`, `elem(name) -> ElemType`, `constant_value` | Authoritative Rust dtype mapping |
| `cubecl_torch/native/src/plan.rs` | Hardcoded `match` for byte sizes (`f32=4`, `f16/bf16=2`, `i64=8`) | Legacy pointwise `width * bytes <= 16` |
| `cubecl_torch/native/src/effects.rs` | — | `atomic_add` (`f32`), `indirect` (`int64`), `rand` (`i64`/`i32 -> f32`) |
| `cubecl_torch/native/src/reduction/analysis.rs` | Hardcoded 4-dtype buffer list (`f32`/`f16`/`bf16`/`bool`) | Reduction buffer storage contract |
| `cubecl_torch/native/bridge/src/{lib,composed}.rs` | `elem_dtype_name` duplicates `ir.rs` in reverse (`parse_elem` already calls `ir::elem`) | `outer_words_for_elem` and `pack`/`unpack_outer_scalar` already handle `i8..i64`, `u8..u64`, `f16`/`bf16`/`f32`/`f64`, `bool`; composed reductions currently pin `accumulator_dtype == "float32"` |

### Architectural Principle for Consolidation

- **Consolidate authoritative facts** (canonical name, `torch.dtype` mapping, byte width, signedness, bit width, CubeCL `ElemType` mapping) into one authoritative Python module (`cubecl_torch/runtime/dtypes.py`, respecting `descriptor-compiler/spec.md`: `compiler` depends only on `runtime`, never `inductor`) and one authoritative Rust table in `cubecl_stage0::ir` (`elem`, `elem_name`, `elem_bytes`, `integer`).
- **Preserve independent layer policies:** admission, descriptor schema, artifact ABI, physical legality/vectorization, and runtime/bridge execution keep their own explicit capability gates.
- **Verify complete-domain synchronization automatically:** enforce exact set equality over the complete declared shared dtype domain (not merely agreement over the intersection), with an explicit checked allowlist for any intentionally language-specific entry.

---

## 3. Ecosystem Audit: CubeCL (`831ada82c`) & CubeK (`c43230fd4`)

### 3.1 Existing Type & Hardware Capability Abstractions

- **Element types (`sources/cubecl/crates/cubecl-ir/src/type.rs`):** `FloatKind::{E2M1, E2M1x2, E2M3, E3M2, E4M3, E5M2, UE8M0, F16, BF16, Flex32, F32, TF32, F64}`, `IntKind::{I8..I64}`, `UIntKind::{U8..U64}`, `ComplexKind::{C32, C64}`, `Bool`.
- **Capability model (`sources/cubecl/crates/cubecl-ir/src/features.rs`, `cubecl-cpp/src/shared/base.rs`, `cubecl-cuda/src/runtime.rs`):**
  - `TypeUsage::{Conversion, Arithmetic, DotProduct, Buffer}`
  - `ComplexUsage::{Core, Compare, Math}`
  - `AtomicUsage::{LoadStore, Exchange, Add, MinMax, Bitwise, CompareExchange}`
  - Separate `Cmma` / `ScaledCmma` / `Plane` capabilities.
  - **Open audit question (`uaj.1`):** `register_supported_types` registers `TypeUsage::all()` broadly across `I8..I64`, `U8..U64`, `F16`, `BF16`, `F32`, `Flex32`, `F64`, `Bool` for all `cubecl-cpp` targets, while registering `E4M3`, `E5M2`, `UE8M0` as `Conversion | Buffer`. Track B must audit what those registrations *actually guarantee* per target (CUDA, HIP, Metal, LLVM, wgpu) vs. what is merely declared, emulated, or missing (e.g., Metal `F64` arithmetic).
- **Vectorization (`cubecl-cpp/src/shared/{signature,ty}.rs`):** `DeclareVectorTypesPass` generates aligned `T_N` vector structs generically; `can_pack`/`packed_type` pairs 16-bit and minifloat vectors into `*x2` types; `is_small_int` tracks `< 4`-byte C++ integer promotion hazards.

### 3.2 Role Separation in CubeK

- **`cubek-matmul` (`sources/cubek/crates/cubek-matmul/src/definition/elems.rs`):** `MatmulElems` explicitly separates `{lhs, rhs, acc}_global` (storage), `{lhs, rhs, acc}_stage` (shared memory), and `{lhs, rhs, acc}_register` (compute/accumulator).
- **`cubek-quant` (`sources/cubek/crates/cubek-quant/` + `cubecl-common/src/quant/scheme/base.rs`):**
  - `QuantValue`: `Q8F`/`Q8S`/`Q4F`/`Q4S`/`Q2F`/`Q2S`, `E4M3`/`E5M2`/`E2M1`, `F32`/`F16`/`BF16`, and codebook lookup indices `Index8`/`Index4`/`Index2` (NF4 / K-quants).
  - `QuantStore`: `Native`, `PackedNative(dim)` (e.g., `e2m1x2`), `PackedU32(dim)`.
  - `ScaleDtype`: `F32`, `F16`, `BF16`, `UE8M0`, `UE4M3`.
  - Kernels: `quantize`, `dequantize`, `dequantize_tiled`, `layout`, `scale`, `tile_tensor`.
- **`cubek-reduce` & `compose`:** Separates per-buffer storage `ElemType`, held/line register representation, and reduction accumulator type (currently `cubecl_torch`'s `composed.rs` only wires `float32` accumulators).

### 3.3 Conversion Semantics — Concrete Discrepancy Found

`CastOp` currently carries no explicit rounding, saturation, or stochastic-rounding policy; semantics are embedded in compiler passes and emitters:

- **PyTorch eager CUDA (probed on RTX 3080, `cuda:1`):**
  - `float8_e4m3fn`: saturates `500.0 -> 448.0` and `±inf -> ±448.0`, `NaN -> NaN`.
  - `float8_e5m2`: overflows finite values `>= 61440.0` (including exact tie `61440.0`) **and** `±inf` to `±inf` (`0x7c`/`0xfc`, IEEE non-saturating `__NV_NOSAT`; `60000.0 -> 57344.0` is ordinary nearest rounding because `60000.0 < 61440.0`), `NaN -> NaN`.
- **CubeCL software FP8 codec (`cubecl-core/src/post_processing/minifloat.rs:182-241`, used by `LowerMinifloatCastPass` on HIP/Metal):** explicitly saturates *both* finite overflows and `±inf` to `±max_value` (`±57344.0` even for `E5M2`). See [`docs/research/fp8-conversion-contracts.md`](research/fp8-conversion-contracts.md) and [`cubecl_torch/testing/results/research/fp8-probe-results.json`](../cubecl_torch/testing/results/research/fp8-probe-results.json) for complete verified truth tables and revised Option A design.
- **CubeCL CUDA emitter (`cubecl-cpp/src/cuda/convert.rs:275-286`):** emits `__nv_cvt_*_to_fp8(..., __NV_SATFINITE, __NV_E4M3 / __NV_E5M2)` (using `cuda_fp8.h`, which carries its own software path below `sm_89`).
- **Next step before changing `CastOp` (`uaj.3`):** run a dedicated conversion-contract comparison across eager CUDA, Inductor+Triton (note Inductor's `use_uint8_triton_storage_for_cuda_float8_e4m3fn` path), native `sm_89+` hardware, and CubeCL's CUDA/software lowerings covering finite overflow, `±inf`, `NaN`, underflow/subnormals, signed zero, bitcasts, and rounding modes.
- **Wide-to-BF16 casts:** CubeCL already runs `LowerWideBf16CastPass` across CUDA/HIP/Metal to prevent double rounding from `f64`/`i64` to `bf16`.

### 3.4 FP32-Specialized Assumptions in `cubecl_torch`

`sources/cubecl` is **not** FP32-locked: `cubecl-cpp` already lowers `F64` across math functions (`no_half` promotes only 16-bit floats), and `FMulRnOp`/`FDivRnOp` (`cubecl-cpp/src/shared/binary.rs:154-165`) already dispatch `F64` to `__dmul_rn`/`__ddiv_rn`.

The FP32 specialization lives inside `cubecl_torch`:
- `inductor/codegen.py`: `FLOAT_BITS`, `compute_bits`, `copysign`/`signbit`/`nextafter`/`ldexp`/`frexp`/`sigmoid`/`int_truediv`, `emit()` default dtype, and `reduction()` (`accumulator_dtype="float32"`).
- `native/src/semantic.rs`: `NUMBER`, `VALUE_OPS`, `value_kind`, `to_dtype` restrict `float64` to pre-cast runtime scalar values.
- `native/bridge/src/composed.rs`: pins composed accumulators to `"float32"`.
- `native/src/effects.rs`: pins `atomic_add` to `"float32"` (whereas CubeCL CUDA registers `F64` `AtomicUsage::Add` on `sm_60+`).

When implementing `float64` (Change C), generalize existing conventional IEEE float operations (`f32`/`f64`, plus `f16`/`bf16` where shared) pragmatically without prematurely designing a universal floating-point descriptor.

---

## 4. Dual-Track Plan

### Track A — Inductor Contract Coverage (`4x9.11` in 3 Independently Scoped Changes)

`4x9.8` (`argmax`/`argmin`), `4x9.18` (integer reductions), `4z8.25` (indirect indexing in reductions), and `4z8.8` (float64 constants in index arithmetic) remain separately tracked; `4x9.11` splits into three independent changes:

| Change | Bead | Scope | Key Boundaries & Qualification Focus |
| --- | --- | --- | --- |
| **Change A — Narrow integer storage** | `4x9.11.1` | `int8`, `int16`, `int32`, `uint8` | (1) Mechanical, behavior-preserving dtype-fact consolidation + complete-domain Python/Rust consistency test (preserving admission/rejection, manifest descriptor digests and structural equivalence with 0 IR/CUDA/PTX diffs—cache artifact keys legitimately rotate with compiler provenance—planning, and runtime validation); (2) storage admission, ABI, 16 B vector widths, storage-boundary semantics (classified float-to-int policy & exact encoded-bit bitcasts); (3) separately verified criteria for `frexp` `int32` output, public `int32` indexing (respecting per-op negative wrapping & `uint8` mask semantics) vs. internal narrow-int address widening, and direct non-indirect integer buffers + exact-bit non-reduced integer outputs in reductions/CubeK. |
| **Change B — FP8 storage & conversion** | `4x9.11.2` | `float8_e4m3fn`, `float8_e5m2` | First case study for alternative float representations & conversion contracts; exhaustive 256-code decode/encode qualification across finite overflow, `±inf`, `NaN`, underflow, signed zero, rounding, and bitcast against eager CUDA & Triton; keep pointwise-only restriction scoped cleanly without precluding future FP8 matmul / scaled FP8. |
| **Change C — `float64` storage, compute & reductions** | `4x9.11.3` | `float64` pointwise + reductions | Generalize conventional IEEE float ops (`basic`, `extrema`, `transcendental`, `reduce`/`compose`/`Welford<f64>`) without duplicating the `f32` pipeline or over-engineering a universal float descriptor; keep `4z8.8` (float64 index-expression constants) separately identifiable. |

### Track B — Broader Numerical Types, Precision & Representation Research (Epic `uaj`)

Independent of Track A (does not block Change A/B/C) and not constrained to `coverage_inventory.md`. Preserves the full breadth of the numerical-architecture research charter:

| Area | Bead | Scope |
| --- | --- | --- |
| **1. Capability guarantees & independent dimensions** | `uaj.1` | Audit what CubeCL's `TypeUsage`, `AtomicUsage`, `ComplexUsage`, and `Cmma`/`ScaledCmma` registrations actually guarantee across CUDA, HIP, Metal, LLVM, and wgpu against the independent capability/qualification dimensions and hardware matrix (`6uj`, `kg2`, `20a`). |
| **2. Framework type, promotion & execution semantics** | `uaj.5` | Audit PyTorch `ScalarType`, `TensorIterator`, `OpMathType`, `AccumulateType`, ATen exceptions, prims/decompositions, autocast, autograd, explicit `dtype=`/`out=`/in-place rules, and where intermediate rounding in fused kernels is semantically required vs. elidable. |
| **3. Compiler IR, optimization & representation semantics** | `uaj.6` | Audit numerical type lifetimes across CubeCL frontend, IR, optimizer (constant folding, signedness, cast vs. bitcast, fast-math permissions), codegen, and compilation cache keys; compare against MLIR/LLVM where it illuminates missing distinctions. |
| **4. Conversion-contract investigation** | `uaj.3` | Compare eager CUDA, Inductor+Triton, native `sm_89+`, and CubeCL CUDA/software lowerings across finite overflow, `±inf`, `NaN`, underflow/subnormals, signed zero, bitcasts, and rounding modes (nearest-even, toward-zero, directed, stochastic) before deciding whether `CastOp` needs an extension. |
| **5. Physical storage, packing, memory safety & DLPack interop** | `uaj.7` | Audit logical vs. physical element size, bit/byte offsets, sub-byte packing (including 3/5/7-bit widths), strided packed views, read-modify-write races, alias/confinement proofs for packed & multi-buffer (values + scales + codebooks) tensors, and DLPack interoperability. |
| **6. CubeK mixed-type separation & `cubek-quant` vs. TorchAO, SDNQ & FP4** | `uaj.2` | Audit `cubek-matmul` (`MatmulElems` global/stage/register separation) and `cubek-quant` (`QuantValue`, `QuantStore`, `ScaleDtype`, codebooks, tiled dequant) against TorchAO, `Disty0/sdnq` (parameterized `(E, M)` minifloats, awkward bit packing, `SDNQTensor` subclass/mutation), MXFP4/MXFP8/NVFP4, and other quantization libraries — distinguishing missing first-class representations from functionality expressible via existing primitives. |
| **7. Numerical algorithms, accumulation & dtype performance** | `uaj.8` | Characterize accuracy/cost tradeoffs of accumulation algorithms (pairwise, Kahan/Neumaier, Welford, online LSE, compensated dot, split accumulation) and measure scalar/vector/conversion/dequant/register/occupancy/dispatch performance, including native low-precision arithmetic vs. upcast compute with low-precision storage. |
| **8. Complex, extended-precision & experimental numerical types** | `uaj.9` | Audit `complex32`/`64`/`128` component arithmetic/conjugation/storage, extended integer widths (`uint16`/`32`/`64`), double-double / compensated extended precision, and architecture extensibility without prematurely implementing exotic formats. |
| **9. Training precision, FP4/low-precision training, stochastic rounding & longitudinal qualification** | `uaj.4` | Investigate unbiased stochastic rounding (`q = floor(x + U(0,1))`) and RNG consistency across fusion/checkpointing/distributed replicas, quantized & FP4 training/parameter updates, optimizer-state precision, error feedback, distributed numerical consistency, and longitudinal state-evolution testing of `cubecl_torch` (treating `bluvoll/BluFlow-Trainer` as external reference/feasibility evidence, distinct from qualifying our implementation). |
| **10. General reusable numerical qualification infrastructure** | `uaj.10` | Design reusable qualification primitives across formats: exhaustive small-format sweeps (e.g., all 256 FP8 codes), exact bit/classification/ULP/band/state-evolution acceptance criteria, optimizer on/off checks, and hardware qualification matrix reporting. |
