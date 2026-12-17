# Design

## Context

See `proposal.md` (Why) and [`docs/research/fp8-conversion-contracts.md`](../../../docs/research/fp8-conversion-contracts.md) (external review of `44746f3c2` approved **Revised Option A**).

Current state in the pinned tree (`sources/cubecl @ 831ada82c`, `sources/cubek @ c43230fd4`, PyTorch `2.14.1+cu130`, CUDA `13.0` NVRTC, RTX 3080/3090 `sm_86`):
- `cubecl-ir` already defines `Float8E4M3Type` (`cube.e4m3`), `Float8E5M2Type` (`cube.e5m2`), and `Fp8Format::{E4M3, E5M2, UE8M0}`.
- `cubecl-core/src/post_processing/minifloat.rs` already implements `fp8_bits_to_f32`, `f32_to_fp8_bits` (currently `SaturateFinite` only), and `LowerMinifloatCastPass` (`Fp8Container::Bytes`).
- `cubecl-cpp/src/shared/base.rs:261-268` sets `native_fp8 = EnumSet::all()` on `Target::Cuda`, bypassing `LowerMinifloatCastPass` so CUDA emits `cuda_fp8.h` (`__nv_cvt_*_to_fp8(..., __NV_SATFINITE, ...)`), which saturates `E5M2`, strips `-NaN` sign, and emits `.f64` software emulation on `sm_86`.
- `cubecl-ir`'s `CastOp` has no overflow policy; `ConstantValue::cast_to` and `FloatAttr::from_f64` for `Float8E5M2Type` delegate to saturating `e5m2::from_f64` (`61440.0` / `±inf` → `0x7b`/`0xfb`), and `float8-0.7.0`'s `to_f32()` strips `-NaN` sign.
- On `sm_86`, PyTorch `get_computation_dtype(fp8) == fp8`, `torch.promote_types(fp8, other)` raises `RuntimeError` unless `other == fp8`, and CUDA `torch.isinf`/`torch.signbit` raise `NotImplementedError` on FP8 tensors.
- On `sm_86`, PyTorch eager CUDA `float16 -> float32` (`__half2float`) strips all 1,023 negative `float16` NaN signs to `+qNaN` (matching our `ddu` half widening), `bfloat16 -> float32` preserves all 127 negative `bfloat16` NaN signs, and `float32 -> float16/bfloat16` narrowing canonicalizes all NaNs to positive canonical NaN (`0x7fff` observed on eager CUDA `sm_86`, matching `ddu`).
- `cubecl-tile/src/tile/packing/decoder.rs:216-254` actively branches on `Types::emulated_conversion` (switching `E4M3` to `PlacedByte`, whose `fp8_words_to_f16_placed` maps E4M3 NaN to a finite value).

## Goals / Non-Goals

**Goals:**
- Represent deterministic RTNE FP8 conversion policy (`SaturateFinite` | `OverflowToInf` | `DecodePreserve`) as a first-class, fail-closed CubeCL IR op with a complete verifier-enforced `(src, dst, policy)` matrix participating in constant evaluation, CSE, simplification, cloning, unrolling, IR printing, and cache/artifact identity.
- Reuse CubeCL's `LowerMinifloatCastPass`, `Fp8Format`, `fp8_bits_to_f32`, and `f32_to_fp8_bits` for portable, exact Ampere (`sm_86`) FP8 lowering with zero backend-local encoder duplication, guarded subnormal `f32 -> u32` safety, and verified legacy software-codec/quantization compatibility.
- Admit `float8_e4m3fn` and `float8_e5m2` pointwise storage, bitcasts, same-dtype `where`/masked/sign-preserving constants, and explicit conversions across `cubecl_torch` while rejecting FP8 storage and transient FP8 SSA values in schema-3 reductions and keeping existing non-FP8 codegen (336-case manifest) and CUDA `CastOp` bit-identical.
- Establish reusable qualification infrastructure (`fp8_probe.py` with independent raw `u16` binary16/BF16 `Fraction` oracle + `test_fp8_storage.py` + `fp8_timing.py`) with reconciled oracle separation, fused conversion-chain tests, runtime ABI guards, and dual-GPU timing evidence separating pure storage from numerical conversion.

**Non-Goals:**
- Native `sm_89+` hardware FP8 conversion paths (`cvt.rn.satfinite.e5m2x2.f32` + fixup) — deferred as an unqualified optimization hypothesis until Ada/Hopper/Blackwell cloud hardware testing (`uaj.3`).
- Modifying `cubecl-cuda/src/runtime.rs` `emulated_conversion` registrations — deferred to separate quantized-tile audit (`uaj.1`).
- Resolving `ddu` half NaN-sign widening/narrowing globally (`ddu` stays tracked separately).
- FP8 arithmetic, comparisons, schema-3 reductions (buffers or transient values), `atomic_add`, `float64 <-> fp8`, matmul/scaled FP8, or directed/stochastic rounding (`uaj.2`, `uaj.3`, `uaj.4`, `4x9.11.3`).

## Decisions

### Decision 1: Dedicated fail-closed `FpCastOp` (`cube.fp_cast`) with complete IR verifier matrix

- **Choice:** Add `FloatOverflowPolicy { SaturateFinite, OverflowToInf, DecodePreserve }`, `#[pliron_attr(name = "cube.float_overflow", format = "$0", verifier = "succ")] pub struct FloatOverflowPolicyAttr(pub FloatOverflowPolicy)`, and `#[cube_op(name = "cube.fp_cast")] pub struct FpCastOp { pub input: Value, pub overflow: FloatOverflowPolicyAttr }` in `cubecl-ir/src/dialect/general.rs`.
- **Rationale (Fail-closed safety + unambiguous decode semantics + zero Burn/CubeK churn):**
  - `CastOp` has dozens of pass and backend matchers (`LowerOp<Cuda>` at `cuda/convert.rs:89` constructs fresh `CastOp::new(...)`, SPIR-V/WGSL/LLVM/HIP emitters print `CastOp` directly). An optional attribute on `CastOp` risks being silently dropped or ignored, miscompiling `OverflowToInf` as `SaturateFinite`.
  - A dedicated `FpCastOp` fails loudly if any pass or target forgets to lower it, leaves every existing `CastOp::new(...)` caller untouched, and automatically participates in `SimpleCSEPass` (`ExpressionKey` hashes `op_id` + `attributes`), `Operation::clone`, `TriviallyUnrollable` (`UnrollPass` clones `attributes`), `CppUnrollPass` (`unrolling!(FpCastOp)` clones `attributes`), `Pure`, `CanMaterialize`, `PropagatesUniformity`, and deterministic IR printing.
  - Using `DecodePreserve` (rather than overloading `SaturateFinite`) for FP8 decode makes explicit at the IR level that decoding `E5M2` `±inf` always preserves `±inf` and is never a request to clamp infinities.
- **Complete fail-closed `(src, dst, policy)` matrix enforced in `FpCastOp`'s CubeCL IR verifier (and checked in `LowerMinifloatCast`):**

  | Direction | Allowed `src` scalar types | Allowed `dst` scalar types | Allowed `FloatOverflowPolicy` | Rejected by IR Verifier |
  | --- | --- | --- | --- | --- |
  | **Encode to `E4M3`** | `F32, F16, BF16, I8, U8, I16, I32, I64, U32, U64, Bool, E5M2` | `E4M3` | `SaturateFinite` only | `OverflowToInf`, `DecodePreserve`, `src == E4M3`, `src == F64`, `UE8M0`, `FP6/FP4/TF32/Flex32/Complex/Index` |
  | **Encode to `E5M2`** | `F32, F16, BF16, I8, U8, I16, I32, I64, U32, U64, Bool, E4M3` | `E5M2` | `SaturateFinite`, `OverflowToInf` | `DecodePreserve`, `src == E5M2`, `src == F64`, `UE8M0`, `FP6/FP4/TF32/Flex32/Complex/Index` |
  | **Decode from FP8** | `E4M3, E5M2` | `F32, F16, BF16, I8, U8, I16, I32, I64, U32, U64, Bool` | `DecodePreserve` only | `SaturateFinite`, `OverflowToInf`, `dst == F64`, `dst == src`, `UE8M0`, `FP6/FP4/TF32/Flex32/Complex/Index` |
  | **All other pairs** | Any non-FP8 → non-FP8, same-format `E4M3->E4M3`/`E5M2->E5M2`, vector-width mismatch | — | — | **Always rejected** (same-format storage identity must use the value directly or `CopyOp`, never a policy-bearing cast; `F64 -> FP8` is refused at the IR boundary so runtime lowering can never double-round through `f32`) |

- **Constant evaluation (`const_eval!`) and simplification (`simplify!`):**
  - `FpCastOp` never collapses lossy chains (`f32 -> e5m2 -> f32`) in `simplify!`, and same-format `T -> T` is already forbidden by the verifier.
  - `FpCastOp`'s `const_eval!` explicitly handles `FloatOverflowPolicy` without calling saturating `e5m2::from_f64` or sign-stripping `float8-0.7.0` `to_f32()` / `ConstantAttr::as_const_val()`:
    - For `f32`-mediated scalar sources (`f32`, `f16`, `bf16`, `i8`, `u8`, `i16`, `bool`) targeting `E4M3` or `E5M2`, it computes exact policy-compliant `u8` bits via `Fp8Format::encode_f32_bits(val: f32, overflow: FloatOverflowPolicy) -> u8` and constructs `FloatAttr` from those exact `APFloat` bits (`FloatAttr::from_fp8_bits` using `IeeeFloat::<Float8E4M3FNS | Float8E5M2S>::from_bits`).
    - For `E4M3`/`E5M2` sources decoding to `f32`/`f16`/`bf16`, it decodes `FloatAttr.val.to_bits()` (and `ZeroAttr` → `0.0`) via a host helper `Fp8Format::decode_bits_to_f32(bits: u8) -> f32` matching `fp8_bits_to_f32` (preserving `sign << 31 | 0x7fc0_0000` for `-NaN`, unlike `float8-0.7.0::convert_fp8_to_fp16` which discards NaN sign).
    - For sources wider than `f32` (`i32`, `i64`, `u32`, `u64`) or decode to integers/bool, `const_eval!` returns `None` (declines folding) so host folding never diverges from runtime lowering (`LowerMinifloatCastPass`).
  - For `Float8E5M2` constants with `OverflowToInf`, `format_const` (`cubecl-cpp/src/shared/value.rs:144-146`) already prints raw `attr.val.to_bits()`, so `0x7c`/`0xfc` emits `124`/`252` directly into CUDA C++.
- **Alternative considered:** Adding an optional attribute to `CastOp`. Rejected because `CastOp` rewrites (`cuda/convert.rs:89`) and non-CUDA emitters could silently drop or ignore an optional attribute.

### Decision 2: Extend `LowerMinifloatCastPass` & `f32_to_fp8_bits` as the portable Ampere baseline

- **Choice:** Reuse `sources/cubecl/crates/cubecl-core/src/post_processing/minifloat.rs`:
  1. Add `overflow: FloatOverflowPolicy` parameter to `f32_to_fp8_bits<N: Size>(value: Vector<f32, N>, #[comptime] format: Fp8Format, #[comptime] overflow: FloatOverflowPolicy) -> Vector<u32, N>` (keeping existing `CastOp` callers on `FloatOverflowPolicy::SaturateFinite`).
  2. For `(Fp8Format::E5M2, FloatOverflowPolicy::OverflowToInf)`:
     - Overflow threshold is `0x4770_0000` (`61440.0`, exact midpoint between `57344` (`0x7b`, odd) and `65536` (`0x7c`, even) — verified exact across 65,536/65,536 `f16` & `bf16` patterns and 392/392 `f32` cases in `fp8-probe-results.json`).
     - Replace the saturation select (`magnitude > max_value -> max_code`) with `magnitude_bits >= 0x4770_0000 -> 0x7c` (`inf_code = max_code + 1`), followed by `magnitude_bits > F32_INFINITY_BITS -> nan_code` and `code | sign`.
  3. **Safety of discarded subnormal `f32 -> u32` cast:** In `f32_to_fp8_bits`, guard the subnormal input before scaling:
     `let sub_mag = select_many(magnitude.less_than(&Vector::new(min_normal)), magnitude, Vector::new(0.0f32));`
     `let steps = sub_mag * Vector::new(subnormal_scale);`
     Now `steps` is always finite in `[0.0, 2^mantissa_bits)` — guaranteed in-range for `u32` on every backend.
     - **Legacy consumer impact (F07):** Existing CUDA `CastOp` (`native_fp8 = EnumSet::all()`) stays completely unchanged (`cuda_fp8.h`). On software-emulated targets (HIP, Metal, WGSL, SPIR-V) that share `f32_to_fp8_bits`, the added `select_many` may change generated IR/code by one select while preserving bit-identical observable `SaturateFinite` semantics; we explicitly distinguish this permitted codegen change from regressions and qualify affected `cubecl-core` / `cubecl-cpp` / `cubek-quant` software-codec tests rather than relying solely on `cubecl_torch`'s non-FP8 manifest.
  4. In `LowerMinifloatCast::r#match` & `rewrite`:
     - Keep existing `CastOp` matching unchanged (only when `!self.native.contains(format)`).
     - Also match `FpCastOp`: verify the matrix invariants and lower through `decode` (`fp8_bits_to_f32`) and/or `encode` (`f32_to_fp8_bits(..., format, overflow)`) using `Fp8Container::Bytes`, regardless of `self.native` (portable Ampere baseline, avoiding `cuda_fp8.h` `.f64` emulation and `-NaN` sign stripping).
     - Because `LowerMinifloatCastPass` runs at `cubecl-cpp/src/shared/base.rs:265` — before `LowerOpsCppPass`, `PackOpsPass`, `CppUnrollPass`, `SCCPPass`, and `SimpleCSEPass` — every `FpCastOp` is lowered cleanly into standard byte/`u32`/`f32` ops before C++ codegen.
- **Alternative considered:** Emitting a custom bit encoder in `cubecl_torch/native/src/semantic.rs` (Option B). Rejected per external review of `44746f3c2`.

### Decision 3: `cubecl_torch` Descriptor, Admission, Codegen, Reduction Isolation, and Tuning Contracts

- **Static facts (`runtime/dtypes.py` & `native/src/ir.rs`):** Add `float8_e4m3fn` (`FloatKind::E4M3`) and `float8_e5m2` (`FloatKind::E5M2`) with `itemsize=1, kind="float", signed=True, bits=8`.
- **Policy sets & schema-3 reduction isolation (F05):**
  - `admission.FLOATS` remains `(float32, float16, bfloat16)`.
  - `admission.FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)`.
  - `admission.STORAGE` adds `*FP8` (so `check_inputs`, `pointwise`, `indirect` non-atomic, and `rng` accept FP8 buffers; `PATHS["reduction"]` explicitly sets `storage=REDUCTION_STORAGE` excluding `FP8` and rejects FP8 in `constant`/`to_dtype`/`to_dtype_bitcast`/`where` as well as buffer storage so transient `f32 -> fp8 -> f32` inside reductions is refused). In `admission.py::fusion_allowed`, when a fused group contains a reduction node, also require every member node to pass `PATHS["reduction"]` value/op rules so a pointwise producer with transient FP8 (`x.to(fp8).to(f32)`) stays unfused from a downstream reduction rather than failing later in `semantic.rs`.
  - In `native/src/semantic.rs`, parameterize `validate_ops(..., allow_fp8: bool)` (passing `allow_fp8 = true` ONLY from schema-4 pointwise validation and `allow_fp8 = false` from schema-3 `reduction/analysis.rs`, propagated recursively into `masked` subblocks), and admit FP8 buffers only in `schema == 4`. Add recursive negative descriptor tests (top-level and inside `masked` bodies) proving schema-3 rejects transient FP8 SSA values.
  - `admission.VALUES` stays `(*FLOATS, *INTEGERS)` so `OP_RULES` never admits arithmetic/comparisons/isnan/isinf on FP8. On non-reduction paths, `admission.py` admits `FP8` only in: `load`/`store` (in `path.storage`), `constant`/`to_dtype`/`to_dtype_bitcast` (narrowing `admission.py:540` so `ROUND_TO_INT`/`index_expr`/`value_expr` stay on `VALUES`), same-dtype `where(bool, a, b)` (guarded before `torch.promote_types` in both `admission.py:656-675` and `codegen.py:617-630`), `masked`, and `identity`.
- **Descriptor `"cast"` `"overflow"` field (`semantic.rs`, `codegen.py`):**
  - `codegen.py` attaches `overflow="saturate_finite"` when casting to `float8_e4m3fn`, `overflow="overflow_to_inf"` when casting to `float8_e5m2`, and omits `"overflow"` for all non-FP8 casts (preserving 336-case manifest digests).
  - `semantic.rs` validates `"overflow"` strictly: required `"saturate_finite"` for `float8_e4m3fn`, required `"saturate_finite" | "overflow_to_inf"` for `float8_e5m2`, rejected on all non-FP8 targets via `op.get("overflow").is_some()` (including `"overflow": null`), and unconditionally rejects same-format FP8 `"cast"` (matching `FpCastOp`'s verifier; `codegen.py` elides no-op same-format casts). Emits `FpCastOp(..., policy)` for FP8 targets and `FpCastOp(..., DecodePreserve)` for FP8 sources decoding to non-FP8.
- **`codegen.py` FP8 conversion & CSE special cases:**
  - `create_cse_var` (`codegen.py:573`) admits `(*VALUES, *FP8, torch.float64)`.
  - `operation("where", ...)` (`codegen.py:617-630`) checks same-dtype FP8 before `torch.promote_types` and raises `UnsupportedCubeCL` on mixed FP8 / FP8+non-FP8.
  - `to_dtype(x, torch.bool)` when `x.dtype in FP8`: cast `x` to `torch.float32` first, then `ne(x_f32, 0.0f32)` (ensures `-0.0 -> False`, `NaN -> True`).
  - `to_dtype(x, torch.uint8)` when `x.dtype in FP8`: cast `x` to `torch.float32`, then `torch.int64`, then `torch.uint8` (matching eager CUDA's `static_cast_with_inter_type`).
  - `to_dtype_bitcast`: allow 1-byte non-bool pairs including `FP8`; since `get_computation_dtype(fp8) == fp8`, `bitcast` emits a direct `ReinterpretCastOp` with zero float conversion.
- **Sign-preserving FP8 constants & masked fills (`codegen.py`, `native/src/ir.rs`, F04):**
  - Keep `json_float(value)` returning `"nan"` unchanged for non-FP8 dtypes (zero diff on existing 336-case manifest).
  - For FP8 constants and FP8 masked fills, emit `"-nan"` when `math.isnan(value) and math.copysign(1.0, value) < 0` and `"nan"` for positive NaN (while Python `json.dumps(-0.0)` already emits `"-0.0"`).
  - In `native/src/ir.rs`, parse `"-nan"` as `-f64::NAN` for FP8 constants, convert finite JSON `f64` literals via `f64_to_f32_round_to_odd` (reusing `cubecl-ir`'s round-to-odd helper to avoid double rounding near FP8 midpoint ties), and encode `"float8_e4m3fn"` (`SaturateFinite`) and `"float8_e5m2"` (`OverflowToInf`) into exact `APFloat` bits (`FloatAttr::from_fp8_bits`), preserving `0x80` (`-0.0`), `0x7f`/`0xff` (`e4m3fn` `±NaN`), `0x7e`/`0xfe` (`e5m2` IEEE canonical quiet `±NaN` from `Fp8Format::E5M2.nan_code()`), and `e5m2` `0x7c`/`0xfc` (`±inf`). Qualify constant materialization against both exact mathematics and PyTorch's scalar contract (`torch.full` / `F.pad`).
- **Vectorization & runtime ABI (`plan.rs`, `legality.py`, `artifact.py`, `launch.py`, `binding.py`):**
  - Add `"float8_e4m3fn"` and `"float8_e5m2"` to `POINTWISE_VECTOR_DTYPES` and `plan.rs` pointwise vector storage allowlist (1-byte element size → widths `2, 4, 8`, alignment `2, 4, 8` bytes bound into `TensorParam.alignment` and enforced pre-enqueue by `LoadedKernel._validate_core()`).
  - Add `"float8_e4m3fn"` and `"float8_e5m2"` to `descriptor.DTYPES`, `artifact.DTYPES`, `launch._STORAGE_DTYPE_NAMES`, and `codegen.DTYPES`.
- **Autotuner comparison (`inductor/tuning.py`):**
  - Track `_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)` and in `compare()` handle `dtype in _FP8_DTYPES` immediately after `not dtype.is_floating_point` via chunked `.contiguous().view(torch.uint8)` exact bit equality.
  - In `_max_finite_diff` (used by `exclusion()`), allocate `zero` as `torch.float32` when `actual.dtype in _FP8_DTYPES` and cast chunks per-iteration to `.float()`.

### Decision 4: Reconciled Oracle Policy, `ddu` NaN-Sign Boundaries, Independent 16-Bit Oracle, and Timing Policy (F01, F03, F06, F08, F10)

- **Independent raw 16-bit/32-bit oracle & expanded `f32` / fused-chain qualification (`fp8_probe.py`, `test_fp8_storage.py`):**
  - Decode raw `u16` `binary16` (`f16_bits_to_exact`) and `bfloat16` (`bf16_bits_to_exact`) directly into `(sign, kind, Fraction | None)` without calling PyTorch `to(torch.float32)`. Feed exact rationals directly into `encode_exact_to_fp8(sign, kind, mag, fmt, policy)`.
  - Separately qualify `f16 -> f32` and `bf16 -> f32` widening against the raw 16-bit oracle (explicitly documenting the 1,023 negative `f16` NaNs canonicalized by `float(__half)` vs. 0 non-NaN diffs and 127/127 `-NaN` sign preservation on `bf16`).
  - Mirror the full positive `f32` rounding-boundary suite into the negative domain, include all representable finite FP8 values as `f32` inputs, and add deterministic seeded randomized raw `u32` `f32` patterns.
  - Qualify fused conversion chains (`f32 -> fp8 -> f32`, `f32 -> f16 -> fp8`, `f32 -> bf16 -> fp8`, `fp8 -> f16/bf16 -> fp8`, `e4m3fn -> e5m2 -> e4m3fn`, `e5m2 -> e4m3fn -> e5m2`), verifying required explicit intermediate rounding barriers without indiscriminately imposing eager materialization semantics.
- **Four distinct oracle dimensions & per-direction NaN-sign contract (F01, F06):**
  1. **Cross-realization consistency (scalar vs. vector, constant-folded vs. runtime):** Exact bit-for-bit equality under our backend's declared policy across all inputs.
  2. **Storage identity & bitcasts (`clone`, `where`, `masked`, `to_dtype_bitcast`):** Exact 256-code encoded-bit preservation is mandatory.
  3. **Independent mathematical oracle (`Fraction`) & Eager CUDA comparison:**
     - **Finite, `±0.0`, and `±inf` outputs:** Exact bit-for-bit match against both the independent raw-bit `Fraction` oracle and eager CUDA on PyTorch-default modes (`e4m3fn` `saturate_finite`, `e5m2` `overflow_to_inf`). Explicit non-PyTorch `e5m2` `saturate_finite` (descriptor/IR API) is qualified against the `saturate_finite` `Fraction` oracle and cross-realization consistency, NOT against eager CUDA's default `overflow_to_inf`.
     - **NaN outputs per direction:**
       - `f32 -> fp8` and `bf16 -> fp8`: NaN sign preserved (`e4m3fn`: `+NaN -> 0x7f`, `-NaN -> 0xff`; `e5m2`: `+NaN -> 0x7e`, `-NaN -> 0xfe` IEEE canonical quiet NaN via `Fp8Format::E5M2.nan_code()`, matching `e5m2::from_f32(f32::NAN)` and distinguishing canonical quiet-NaN payload from eager CUDA's all-ones `0x7f`/`0xff` while preserving NaN classification and sign).
       - `fp8 -> f32`: Decodes to signed canonical quiet NaN (`0x7fc00000` / `0xffc00000`), verifying `isnan` + preserved sign while distinguishing intentional canonical quiet-NaN payload from eager's `0x7ff00000`/`0xfff00000` (`e4m3fn`) and `0x7fffffff`/`0xffffffff` (`e5m2`).
       - `f16 -> fp8`: `f16 -> f32` widening (`float(__half)`, tracked under `ddu`) canonicalizes all 1,023 negative `f16` NaNs to `+qNaN` before the FP8 codec, producing `0x7f` (`e4m3fn`, matching eager CUDA) and `0x7e` (`e5m2`, IEEE canonical quiet NaN via `Fp8Format::E5M2.nan_code()` vs. eager CUDA's all-ones `0x7f`) — explicitly separated from raw `binary16` NaN-sign preservation (cross-referenced to `ddu`, without expanding Change B).
       - `fp8 -> f16` / `fp8 -> bf16`: `f32 -> f16/bf16` narrowing (`ddu`) canonicalizes NaNs to positive canonical NaN — matching eager CUDA (`isnan == True`, positive sign; cross-referenced to `ddu`).
  4. **Triton comparison (F10):** Clarify that existing exhaustive 16-bit Triton probe results in `fp8_probe.py` / `docs/research/fp8-conversion-contracts.md` measure `f32 -> fp8` conversion of widened `f16`/`bf16` values (direct `f16`/`bf16` Triton conversion remains a separate qualification target). Never require matching upstream Triton `3.8.0` where Triton drops `e5m2` NaNs to `0x80` or misrounds 124 midpoint ties.
- **Timing obligation (F08):**
  - Dual-GPU timing on RTX 3080 and RTX 3090 is an **evidence-gathering and material-regression-tracking obligation**, NOT a blind parity gate against numerically incompatible Triton conversions (or Inductor's ATen `e4m3fn` fallback).
  - Pure storage kernels (`clone`, `where(bool, fp8, fp8)`, `to_dtype_bitcast` `fp8 <-> uint8`) are measured separately, MUST contain zero numerical conversion instructions, and are evaluated against 1-byte Triton storage baselines. Numerical conversion kernels are measured on common-semantics finite non-tie inputs; any material regression is tracked on a follow-up bead with PTX/SASS observations rather than relabeled as noise.

## Risks / Trade-offs

- **[Risk] `f32_to_fp8_bits` software lowering throughput vs. `cuda_fp8.h` / ATen eager on `sm_86`** → Mitigation: Measure 4M-element pure storage and numerical conversion kernels separately on RTX 3080 and RTX 3090; record PTX/SASS observations and track any material conversion gap on a follow-up bead while keeping native `sm_89+` acceleration deferred to cloud hardware qualification (`uaj.3`).
- **[Risk] Shared `f32_to_fp8_bits` subnormal safety guard altering legacy software-target IR/code** → Mitigation: Keep CUDA `CastOp` unchanged (`native_fp8 = EnumSet::all()`), verify bit-identical observable semantics across all 256/65,536/f32 inputs under `SaturateFinite`, and qualify default `cubecl-core`/`cubecl-cpp`/`cubek-quant` software-codec tests.
- **[Risk] `cubecl-cpp` `Float8E4M3Type`/`Float8E5M2Type` type headers (`cuda_fp8.h`)** → Mitigation: `Float8E4M3Type`/`Float8E5M2Type` currently map to `__nv_fp8_storage_t` (`typedef uint8_t`). Verify NVRTC compiles cleanly with `LowerMinifloatCastPass` emitting zero `__nv_cvt_*` calls and zero `.f64` PTX instructions.
- **[Risk] `serde_json` or Python JSON serialization losing `-0.0` or `-NaN` sign on FP8 constants** → Mitigation: Use FP8-scoped `"-nan"` token (leaving non-FP8 `"nan"` untouched) and verify `-0.0`, `"-nan"`, `"nan"`, and `e5m2` `±inf` constants and masked fills end-to-end.
- **[Risk] Transient FP8 values leaking into schema-3 reductions via shared `semantic::validate_ops`** → Mitigation: Gate FP8 SSA types with `allow_fp8: bool` (`false` in `reduction/analysis.rs`, propagated recursively into `masked` bodies) and add negative recursive descriptor tests.
