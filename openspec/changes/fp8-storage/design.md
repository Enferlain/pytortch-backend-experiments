# Design

## Context

See `proposal.md` (Why) and [`docs/research/fp8-conversion-contracts.md`](../../../docs/research/fp8-conversion-contracts.md) (external review of `44746f3c2` approved **Revised Option A**).

Current state in the pinned tree (`sources/cubecl @ 831ada82c`, `sources/cubek @ c43230fd4`, PyTorch `2.14.1+cu130`, CUDA `13.0` NVRTC, RTX 3080/3090 `sm_86`):
- `cubecl-ir` already defines `Float8E4M3Type` (`cube.e4m3`), `Float8E5M2Type` (`cube.e5m2`), and `Fp8Format::{E4M3, E5M2, UE8M0}`.
- `cubecl-core/src/post_processing/minifloat.rs` already implements `fp8_bits_to_f32`, `f32_to_fp8_bits` (currently `SaturateFinite` only), and `LowerMinifloatCastPass` (`Fp8Container::Bytes`).
- `cubecl-cpp/src/shared/base.rs:261-268` sets `native_fp8 = EnumSet::all()` on `Target::Cuda`, bypassing `LowerMinifloatCastPass` so CUDA emits `cuda_fp8.h` (`__nv_cvt_*_to_fp8(..., __NV_SATFINITE, ...)`), which saturates `E5M2`, strips `-NaN` sign, and emits `.f64` software emulation on `sm_86`.
- `cubecl-ir`'s `CastOp` has no overflow policy; `ConstantValue::cast_to` and `FloatAttr::from_f64` for `Float8E5M2Type` delegate to saturating `e5m2::from_f64` (`61440.0` / `±inf` → `0x7b`/`0xfb`).
- On `sm_86`, PyTorch `get_computation_dtype(fp8) == fp8`, `torch.promote_types(fp8, other)` raises `RuntimeError` unless `other == fp8`, and CUDA `torch.isinf`/`torch.signbit` raise `NotImplementedError` on FP8 tensors.
- `cubecl-tile/src/tile/packing/decoder.rs:216-254` actively branches on `Types::emulated_conversion` (switching `E4M3` to `PlacedByte`, whose `fp8_words_to_f16_placed` maps E4M3 NaN to a finite value).

## Goals / Non-Goals

**Goals:**
- Represent deterministic RTNE float overflow policy (`SaturateFinite` | `OverflowToInf`) as a first-class, fail-closed CubeCL IR concept participating in constant evaluation, CSE, simplification, cloning, unrolling, IR printing, and cache/artifact identity.
- Reuse CubeCL's `LowerMinifloatCastPass`, `Fp8Format`, `fp8_bits_to_f32`, and `f32_to_fp8_bits` for portable, exact Ampere (`sm_86`) FP8 lowering with zero backend-local encoder duplication and zero out-of-range float-to-uint conversion on normal/non-finite lanes.
- Admit `float8_e4m3fn` and `float8_e5m2` pointwise storage, bitcasts, same-dtype `where`/masked/constants, and explicit conversions across `cubecl_torch` while keeping existing non-FP8 codegen (336-case manifest) and Burn/CubeK `CastOp` bit-identical.
- Establish reusable qualification infrastructure (`fp8_probe.py` + `test_fp8_storage.py` + `fp8_timing.py`) covering exhaustive 256-code and 65,536-pattern domains, IR/pass invariants, runtime ABI guards, and dual-GPU timing with honest oracle separation.

**Non-Goals:**
- Native `sm_89+` hardware FP8 conversion paths (`cvt.rn.satfinite.e5m2x2.f32` + fixup) — deferred as an unqualified optimization hypothesis until Ada/Hopper/Blackwell cloud hardware testing (`uaj.3`).
- Modifying `cubecl-cuda/src/runtime.rs` `emulated_conversion` registrations — deferred to separate quantized-tile audit (`uaj.1`).
- FP8 arithmetic, comparisons, reductions (`PATHS["reduction"]`), `atomic_add`, `float64 -> fp8`, matmul/scaled FP8, or directed/stochastic rounding (`uaj.2`, `uaj.3`, `uaj.4`, `4x9.11.3`).

## Decisions

### Decision 1: Dedicated `FpCastOp` (`cube.fp_cast`) with `FloatOverflowPolicyAttr` instead of optional attribute on `CastOp`

- **Choice:** Add `FloatOverflowPolicy { SaturateFinite, OverflowToInf }`, `#[pliron_attr(name = "cube.float_overflow", format = "$0", verifier = "succ")] pub struct FloatOverflowPolicyAttr(pub FloatOverflowPolicy)`, and `#[cube_op(name = "cube.fp_cast")] pub struct FpCastOp { pub input: Value, pub overflow: FloatOverflowPolicyAttr }` in `cubecl-ir/src/dialect/general.rs`.
- **Rationale (Fail-closed safety + zero Burn/CubeK churn):**
  - `CastOp` has dozens of pass and backend matchers (`LowerOp<Cuda>` at `cuda/convert.rs:89` constructs fresh `CastOp::new(...)`, SPIR-V/WGSL/LLVM/HIP emitters print `CastOp` directly). An optional attribute on `CastOp` risks being silently dropped by an intermediate rewrite or ignored by another backend, silently miscompiling `OverflowToInf` as `SaturateFinite`.
  - A dedicated `FpCastOp` fails loudly if any pass or target forgets to lower it, uses standard `#[cube_op]` formatting/parsing with zero macro hacks, leaves every existing `CastOp::new(...)` caller in Burn/CubeK untouched, and automatically participates in `SimpleCSEPass` (`ExpressionKey` hashes both `op_id` and `attributes`), `Operation::clone`, `TriviallyUnrollable` (`UnrollPass` clones `attributes`), `CppUnrollPass` (`unrolling!(FpCastOp)` clones `attributes`), `Pure`, `CanMaterialize`, `PropagatesUniformity`, and deterministic IR printing.
- **Constant evaluation (`const_eval!`) and simplification (`simplify!`):**
  - `FpCastOp` implements `simplify!` for `T -> T` identity only (never collapsing lossy chains like `f32 -> e5m2 -> f32`).
  - `FpCastOp`'s `const_eval!` explicitly handles `FloatOverflowPolicy` without calling saturating `e5m2::from_f64` or sign-stripping `float8-0.7.0` `to_f32()` / `ConstantAttr::as_const_val()`:
    - For `f32`-mediated scalar sources (`f32`, `f16`, `bf16`, `i8`, `u8`, `i16`, `bool`) targeting `E4M3` or `E5M2`, it computes exact policy-compliant `u8` bits via `Fp8Format::encode_f32_bits(val: f32, overflow: FloatOverflowPolicy) -> u8` and constructs `FloatAttr` from those exact `APFloat` bits (`FloatAttr::from_fp8_bits` using `IeeeFloat::<Float8E4M3FNS | Float8E5M2S>::from_bits`).
    - For `E4M3`/`E5M2` sources decoding to `f32`/`f16`/`bf16`, it decodes `FloatAttr.val.to_bits()` (and `ZeroAttr` -> `0.0`) via a host helper `Fp8Format::decode_bits_to_f32(bits: u8) -> f32` matching `fp8_bits_to_f32` (preserving `sign << 31 | 0x7fc0_0000` for `-NaN`, unlike `float8-0.7.0::convert_fp8_to_fp16` which discards NaN sign).
    - For sources wider than `f32` (`f64`, `i32`, `i64`, `u32`, `u64`) or non-FP8 targets, `const_eval!` returns `None` (declines folding) so host folding never diverges from runtime lowering (`LowerMinifloatCastPass`).
  - `FpCastOp` verifier (and `LowerMinifloatCast`) explicitly rejects `UE8M0` and rejects `(E4M3, OverflowToInf)` so invalid Rust-constructed `FpCastOp`s fail closed rather than miscompiling.
  - For `Float8E5M2` constants with `OverflowToInf`, `format_const` (`cubecl-cpp/src/shared/value.rs:144-146`) already prints raw `attr.val.to_bits()`, so `0x7c`/`0xfc` emits `124`/`252` directly into CUDA C++!
- **Alternative considered:** Adding an optional attribute to `CastOp`. Rejected because `CastOp` rewrites (`cuda/convert.rs:89`) and non-CUDA emitters could silently drop or ignore an optional attribute.

### Decision 2: Extend `LowerMinifloatCastPass` & `f32_to_fp8_bits` as the portable Ampere baseline

- **Choice:** Reuse `sources/cubecl/crates/cubecl-core/src/post_processing/minifloat.rs`:
  1. Add `overflow: FloatOverflowPolicy` parameter to `f32_to_fp8_bits<N: Size>(value: Vector<f32, N>, #[comptime] format: Fp8Format, #[comptime] overflow: FloatOverflowPolicy) -> Vector<u32, N>` (keeping existing `CastOp` callers on `FloatOverflowPolicy::SaturateFinite`).
  2. For `(Fp8Format::E5M2, FloatOverflowPolicy::OverflowToInf)`:
     - Overflow threshold is `0x4770_0000` (`61440.0`, exact midpoint between `57344` (`0x7b`, odd) and `65536` (`0x7c`, even) — verified exact across 65,536/65,536 `f16` & `bf16` patterns and 392/392 `f32` cases in `fp8-probe-results.json`).
     - Replace the saturation select (`magnitude > max_value -> max_code`) with `magnitude_bits >= 0x4770_0000 -> 0x7c` (`inf_code = max_code + 1`), followed by the existing `magnitude_bits > F32_INFINITY_BITS -> nan_code` select and `code | sign`.
  3. **Safety of discarded subnormal `f32 -> u32` cast (F04):** In `f32_to_fp8_bits`, guard the subnormal input before scaling:
     `let sub_mag = select_many(magnitude.less_than(&Vector::new(min_normal)), magnitude, Vector::new(0.0f32));`
     `let steps = sub_mag * Vector::new(subnormal_scale);`
     Now `steps` is always finite in `[0.0, 2^mantissa_bits)` — guaranteed in-range for `u32` on EVERY backend (CUDA PTX, LLVM, SPIR-V, WGSL, Metal), eliminating any UB risk from out-of-range float-to-uint conversion for one predicated select (`selp`).
  4. In `LowerMinifloatCast::r#match` & `rewrite`:
     - Keep existing `CastOp` matching unchanged (only when `!self.native.contains(format)` — so existing Burn/CubeK CUDA `CastOp` behavior stays 100% identical).
     - Also match `FpCastOp` whenever its input or output is `E4M3` or `E5M2`: always lower through `decode` (`fp8_bits_to_f32`) and/or `encode` (`f32_to_fp8_bits(..., format, overflow)`) using `Fp8Container::Bytes`, regardless of `self.native` (establishing the portable Ampere baseline and avoiding `cuda_fp8.h` `.f64` emulation and `-NaN` sign stripping).
     - Because `LowerMinifloatCastPass` runs at `cubecl-cpp/src/shared/base.rs:265` — BEFORE `LowerOpsCppPass`, `PackOpsPass`, `CppUnrollPass`, `SCCPPass`, and `SimpleCSEPass` — every `FpCastOp` targeting/decoding FP8 is lowered cleanly into standard byte/u32/f32 ops before C++ codegen.
  5. Keep `source` domain explicit: `LowerMinifloatCast::encode` converts non-`f32` sources via `cast_value(scope, value, f32)` (exact for `f32`, `f16`, `bf16`, `bool`, `i8`, `u8`, `i16`, and matches PyTorch eager CUDA `int32`/`int64 -> fp8` verified `0` diffs in our eager probe). `float64 -> fp8` stays refused at admission & `semantic.rs` so single-rounding `f64 -> fp8` is never falsely claimed.
- **Alternative considered:** Emitting a custom bit encoder in `cubecl_torch/native/src/semantic.rs` (Option B). Rejected per external review of `44746f3c2` — duplicates CubeCL's existing tested `minifloat.rs` mechanism and bypasses CubeCL's IR/pass architecture.

### Decision 3: `cubecl_torch` Descriptor, Admission, Codegen, and Tuning Contracts

- **Static facts (`runtime/dtypes.py` & `native/src/ir.rs`):** Add `float8_e4m3fn` (`FloatKind::E4M3`) and `float8_e5m2` (`FloatKind::E5M2`) with `itemsize=1, kind="float", signed=True, bits=8`.
- **Policy sets (independent per layer):**
  - `admission.FLOATS` remains `(float32, float16, bfloat16)`.
  - `admission.FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)`.
  - `admission.STORAGE` adds `*FP8` (so `check_inputs`, `pointwise`, `indirect` non-atomic, and `rng` accept FP8 buffers; `PATHS["reduction"]` explicitly sets `storage=REDUCTION_STORAGE` excluding `FP8`, keeping Change B pointwise-only while not blocking extern ops in graphs with FP8 inputs).
  - `admission.VALUES` stays `(*FLOATS, *INTEGERS)` so `OP_RULES` never accidentally admits arithmetic/comparisons/isnan/isinf on FP8. Instead, `admission.py` explicitly admits `FP8` ONLY in:
    - `load` / `store` (when in `path.storage`),
    - `constant`, `to_dtype`, and `to_dtype_bitcast` (narrowing the `CONVERSIONS` check at `admission.py:540` so `ROUND_TO_INT`, `index_expr`, and `value_expr` stay restricted to `VALUES`),
    - `where(bool, a, b)` when `a == b` and `a in FP8` (guarded in both `admission.py:656-675` and `codegen.py:617-630` before calling `torch.promote_types`),
    - `masked` returning FP8 with scalar literal fill,
    - `identity` (if Inductor emits it on FP8).
- **Descriptor `"cast"` `"overflow"` field (`semantic.rs`, `codegen.py`):**
  - `codegen.py` attaches `overflow="saturate_finite"` when casting to `float8_e4m3fn`, `overflow="overflow_to_inf"` when casting to `float8_e5m2`, and omits `"overflow"` for all non-FP8 casts (preserving 336-case manifest digests).
  - `semantic.rs` admits FP8 buffers only in `schema == 4` (leaving schema 3 `reduction/analysis.rs` and `plan.rs` reduction paths unchanged), validates `"overflow"` strictly (required `"saturate_finite"` for `float8_e4m3fn`, required `"saturate_finite" | "overflow_to_inf"` for `float8_e5m2`, rejected on all non-FP8 targets via `op.get("overflow").is_some()` so even `"overflow": null` is refused), and emits `FpCastOp` whenever source or target is `float8_e4m3fn` or `float8_e5m2` (for FP8 decode to non-FP8, emits `FpCastOp(..., SaturateFinite)` so `LowerMinifloatCastPass` lowers decode via `fp8_bits_to_f32` instead of `cuda_fp8.h`).
- **`codegen.py` FP8 conversion & CSE special cases:**
  - `create_cse_var` (`codegen.py:573`) admits `(*VALUES, *FP8, torch.float64)`.
  - `operation("where", ...)` (`codegen.py:617-630`) checks same-dtype FP8 before `torch.promote_types` and raises `UnsupportedCubeCL` on mixed FP8 / FP8+non-FP8.
  - `to_dtype(x, torch.bool)` when `x.dtype in FP8`: cast `x` to `torch.float32` first, then `ne(x_f32, 0.0f32)` (ensures `-0.0 -> False`, `NaN -> True`).
  - `to_dtype(x, torch.uint8)` when `x.dtype in FP8`: cast `x` to `torch.float32`, then `torch.int64`, then `torch.uint8` (matching eager CUDA's `static_cast_with_inter_type`).
  - `to_dtype_bitcast`: allow 1-byte non-bool pairs including `FP8`; since `get_computation_dtype(fp8) == fp8`, `bitcast` emits a direct `ReinterpretCastOp` with zero float conversion.
- **FP8 constants (`native/src/ir.rs`):**
  - Convert JSON `f64` literals through `f64_to_f32_round_to_odd` (reusing `cubecl-ir`'s round-to-odd helper to avoid double rounding near FP8 midpoint ties), then encode `"float8_e4m3fn"` with `Fp8Format::E4M3` + `SaturateFinite` and `"float8_e5m2"` with `Fp8Format::E5M2` + `OverflowToInf` into exact `APFloat` bits (`FloatAttr::from_fp8_bits`), preserving `-0.0` (`0x80`), `NaN` (`0x7f`/`0xff`), and `e5m2` `±inf` (`0x7c`/`0xfc`).
- **Vectorization & runtime ABI (`plan.rs`, `legality.py`, `artifact.py`, `launch.py`, `binding.py`):**
  - Add `"float8_e4m3fn"` and `"float8_e5m2"` to `POINTWISE_VECTOR_DTYPES` and `plan.rs` pointwise vector storage allowlist (1-byte element size → widths `2, 4, 8`, alignment `2, 4, 8` bytes automatically bound into `TensorParam.alignment` and enforced pre-enqueue by `LoadedKernel._validate_core()`).
  - Add `"float8_e4m3fn"` and `"float8_e5m2"` to `descriptor.DTYPES`, `artifact.DTYPES`, `launch._STORAGE_DTYPE_NAMES`, and `codegen.DTYPES`.
- **Autotuner comparison (`inductor/tuning.py`):**
  - Add `torch.float8_e4m3fn: torch.uint8` and `torch.float8_e5m2: torch.uint8` to `BITS`.
  - In `compare()`, handle `dtype in (torch.float8_e4m3fn, torch.float8_e5m2)` via chunked `.contiguous().view(torch.uint8)` exact bit equality (avoiding CUDA FP8 `NotImplementedError` on `isinf`/`signbit`, safely handling strided/non-contiguous outputs, and verifying exact `-0.0`, `±inf`, and NaN bits across scalar vs. vectorized candidates).
  - In `_max_finite_diff` (used by `exclusion()`), allocate `zero` as `torch.float32` when `actual.dtype in FP8` and cast chunks per-iteration to `.float()` (avoiding both full-tensor VRAM copies and `torch.where` dtype mismatches).

### Decision 4: Independent NaN Handling & Oracle Policy

- **Storage identity & bitcasts (`clone`, `where`, `masked`, `to_dtype_bitcast`):** Exact 256-pattern encoded-bit preservation is mandatory.
- **Numerical conversions:**
  - `fp8 -> f32/f16/bf16`: All non-NaN bit patterns (254/256 for `e4m3fn`, 250/256 for `e5m2`) match both the exact `Fraction` oracle and eager CUDA bit-for-bit. NaN codes decode to signed quiet NaN (`0x7fc00000` for positive NaN, `0xffc00000` for negative NaN under `fp8_bits_to_f32`); tests assert `isnan` + preserved sign (noting explicitly that eager produces `0x7ff00000`/`0xfff00000` on `e4m3fn` and `0x7fffffff`/`0xffffffff` on `e5m2`).
  - `f32/f16/bf16 -> fp8`: All non-NaN inputs match the exact `Fraction` oracle and eager CUDA bit-for-bit; NaN inputs produce signed canonical FP8 NaN (`0x7f`/`0xff`), matching eager CUDA on 100% of all 65,536 `f16` and 65,536 `bf16` patterns.
  - **Triton comparison:** Compared where contracts agree (e.g., `e4m3fn` decode, `e5m2` finite non-tie inputs); never require matching upstream Triton `3.8.0` where Triton drops `e5m2` NaNs to `0x80` or misrounds 124 midpoint ties, and note Inductor's ATen fallback on `e4m3fn` encode on `sm_86`.

## Risks / Trade-offs

- **[Risk] `f32_to_fp8_bits` software lowering throughput vs. `cuda_fp8.h` / ATen eager on `sm_86`** → Mitigation: Benchmark 4M-element FP8 dequant/quant/round-trip/storage kernels on RTX 3080 and RTX 3090 against Inductor+Triton (and ATen fallback on `e4m3fn` encode); inspect generated PTX/SASS if any material gap appears, and keep native `sm_89+` acceleration cleanly separated for future cloud hardware qualification (`uaj.3`).
- **[Risk] `cubecl-cpp` `Float8E4M3Type`/`Float8E5M2Type` type headers (`cuda_fp8.h`)** → Mitigation: Check `cubecl-cpp/src/cuda/ty.rs:155,179-180` — `Float8E4M3Type`/`Float8E5M2Type` currently map to `__nv_fp8_storage_t` (which is `typedef uint8_t __nv_fp8_storage_t` in `cuda_fp8.h`). Verify NVRTC compiles cleanly with `LowerMinifloatCastPass` emitting zero `__nv_cvt_*` calls and zero `.f64` PTX instructions! (If `cuda_fp8.h` include overhead hurts compile time, note it as a measured observation without breaking upstream `cuda/ty.rs` conventions.)
- **[Risk] `serde_json` or Python JSON serialization losing `-0.0` sign on FP8 constants** → Mitigation: Explicitly test `-0.0` FP8 constants and masked fills end-to-end (`json.dumps(-0.0) == "-0.0"`, `serde_json` preserves `(-0.0_f64).is_sign_negative()`).
- **[Risk] `FpCastOp` reaching a backend pass without being lowered (e.g., non-FP8 `FpCastOp` in a unit test)** → Mitigation: Keep `FpCastOp` strictly for FP8 conversions (verified in `FpCastOp` / `LowerMinifloatCast` and `semantic.rs`), so any unlowered `FpCastOp` fails compilation loudly rather than silently miscompiling.
- **[Risk] `torch.compile` Inductor `where` / `constant` / `to_dtype` edge cases on FP8** → Mitigation: Qualify every admitted op (`clone`, `view`, `where`, `F.pad`, `full`, `to` across `f32`/`f16`/`bf16`/`bool`/`i8`/`u8`/`i16`/`i32`/`i64`/`other_fp8`, non-atomic `index_select`/`gather`/`embedding` into/out of FP8 value tables, and RNG -> FP8) in `test_fp8_storage.py`.
