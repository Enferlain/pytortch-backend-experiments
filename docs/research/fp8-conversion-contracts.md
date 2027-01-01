# FP8 Conversion Contracts & CubeCL Capability Registration Audit (`uaj.3`, `uaj.1`)

- **Status:** Research accepted; design revised per external review (`44746f3c2` F01–F08). **Revised Option A** (reusing CubeCL's `LowerMinifloatCastPass` / `Fp8Format` / `f32_to_fp8_bits` / `fp8_bits_to_f32` with explicit IR conversion policy) selected for Change B (`4x9.11.2`). Both `uaj.1` and `uaj.3` remain open for their broader cross-backend, native-hardware, and non-RNE research scope.
- **Executable probe & exact reference codec:** [`cubecl_torch/testing/harnesses/fp8_probe.py`](../../cubecl_torch/testing/harnesses/fp8_probe.py)
- **Complete raw probe results & provenance:** [`cubecl_torch/testing/results/research/fp8-probe-results.json`](../../cubecl_torch/testing/results/research/fp8-probe-results.json)
- **Measured baseline:** Repo `41425ff3e`, `sources/cubecl @ 831ada82c`, `sources/cubek @ c43230fd4`, PyTorch `2.14.1+cu130`, CUDA `13.0` NVRTC (`cuda_fp8.hpp`), Triton `3.8.0`, Driver `621.14`, NVIDIA GeForce RTX 3080 (`sm_86`, `GPU-510ddc27-95ac-c62f-d49b-242cc5183c72`).
- **Related:** [`docs/numerical-types-audit.md`](../numerical-types-audit.md), Track B beads `uaj.3`, `uaj.1`, `uaj.4`, Track A bead `4x9.11.2` (Change B: FP8 storage).

---

## 1. Executive Summary (`uaj.3` — FP8 Portable Baseline Scope)

Automated executable probing (`fp8_probe.py`) against an independent pure-Python `fractions.Fraction` IEEE/OCP reference codec across all 256 FP8 decode codes, all 65,536 `float16` and 65,536 `bfloat16` source patterns, and 404 (`e4m3fn`) / 392 (`e5m2`) programmatically generated `float32` midpoint/predecessor/successor/special cases established:

1. **PyTorch's two FP8 formats have distinct overflow/infinity contracts:**
   - **`float8_e4m3fn` (`Float8_e4m3fn.h`):** `has_infinity = false`. Finite overflow (`> 464.0`; exact tie `464.0` rounds to even `448.0`) **and** `±inf` **saturate** to `±448.0` (`0x7e` / `0xfe`). Matches exact `saturate_finite` RNE on **65,536/65,536** `f16` and `bf16` patterns and **404/404** `f32` test cases (0 non-NaN mismatches).
   - **`float8_e5m2` (`Float8_e5m2.h`):** `has_infinity = true`. Finite overflow (`>= 61440.0`, including exact tie `61440.0` halfway between `57344` (`0x7b`, odd) and `65536` (`0x7c`, even)) **and** `±inf` **overflow to `±inf`** (`0x7c` / `0xfc`). Matches exact `overflow_to_inf` RNE on **65,536/65,536** `f16` and `bf16` patterns and **392/392** `f32` test cases (0 non-NaN mismatches).
   - *(Note: `60000.0 -> 57344.0` is ordinary rounding because `60000.0 < 61440.0`, not saturation.)*

2. **CubeCL's current CUDA & software FP8 lowerings disagree with PyTorch on `e5m2`:**
   - `sources/cubecl/crates/cubecl-cpp/src/cuda/convert.rs:283-286` emits `__nv_cvt_{src}_to_fp8(x, __NV_SATFINITE, __NV_E5M2)` for `E5M2`, and `sources/cubecl/crates/cubecl-core/src/post_processing/minifloat.rs:185-241` (`f32_to_fp8_bits`) also saturates `magnitude > max_value` (`57344.0`) and `±inf` to `±57344.0` (`0x7b` / `0xfb`).
   - Extending CubeCL's existing `f32_to_fp8_bits` codec with an `overflow_to_inf` branch for `E5M2` (`mag_bits >= 0x47700000` → `0x7c`) matches our exact `Fraction` oracle and PyTorch eager CUDA on **65,536/65,536** `f16`, **65,536/65,536** `bf16`, and **392/392** `f32` non-NaN cases, while preserving NaN classification and sign (`e4m3fn`: `0x7f`/`0xff`; `e5m2`: IEEE canonical quiet NaN `0x7e`/`0xfe` via `Fp8Format::E5M2.nan_code()` in the implemented `fp8-storage` Group 1 codec, matching `e5m2::from_f32(f32::NAN)` vs. eager CUDA's all-ones `0x7f`/`0xff`).

3. **Inductor+Triton vs. standalone `@triton.jit` isolation on RTX 3080 (`sm_86`, Triton `3.8.0`):**
   - **`float8_e4m3fn`:** Standalone `@triton.jit` fails compilation on `sm_86` with `ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')")`. Inductor therefore falls back to ATen eager (`at::native::ConvertToFloat8E4M3fnOp<float>`) on encode, while Inductor's decode emits `triton_poi_fused__to_copy_0` matching eager bit-for-bit (including `0x7ff00000`/`0xfff00000` NaN payloads).
   - **`float8_e5m2`:** Inductor emits `triton_poi_fused__to_copy_0`, and **`inductor_equals_standalone == True`** across 100% of all 392 `f32` cases, all 65,536 `f16` cases, and all 65,536 `bf16` cases (`standalone_vs_inductor = 0`). This isolates the `sm_86` `e5m2` defects directly to **upstream Triton `3.8.0`'s `fp8e5` software conversion lowering**:
     - **NaN corruption:** Every `e5m2` NaN input (**all 2,046 `f16` NaNs, all 254 `bf16` NaNs, all 6 `f32` NaNs**) encodes to **`0x80` (`-0.0`)** instead of `NaN`.
     - **Ties-to-even failure:** **124 finite midpoint ties** (62 positive + 62 negative across `f16` and `bf16`, e.g., `2^-17` `0x37000000 -> 0x01`, `13 * 2^-11 = 0.00634765625` `0x3bd00000 -> 0x1f`, `1.125` `0x3f900000 -> 0x3d`) round away from even instead of to even.
     - **Negative NaN decode canonicalization:** `0xfd`, `0xfe`, `0xff` decode to `+qNaN` (`0x7fffffff`) rather than `-qNaN` (`0xffffffff`).

4. **CUDA 13.0 `cuda_fp8.hpp` on `sm_86`:**
   - Compiling `cuda_fp8.hpp` via NVRTC for `sm_86` emits `.f64` instructions (`nvrtc_ptx_contains_f64 = true`, via `__nv_cvt_double_to_fp8` software emulation) and strips `-NaN` sign (`-qNaN` `0xffc00000 -> 0x7f`; all **127** negative `bf16` NaNs canonicalize to `0x7f`). Note: actual hardware FP64 instruction cost is not assumed from the `.f64` presence alone and requires PTX/SASS + hardware profiling to quantify.

---

## 2. Verified FP8 Truth Tables (Generated from `fp8-probe-results.json`, RTX 3080 `sm_86`)

All hex values and decimal descriptions below are taken verbatim from `cubecl_torch/testing/results/research/fp8-probe-results.json`. *(Corrections from prior manual draft: `1.375` (`0x3fb00000`) encodes to `0x3e` (`1.5`, even) across every implementation — the earlier `0x3d` was a manual transcription error; `0x3bd00000` is `0.00634765625` (`13 * 2^-11`), distinct from `7.5 * 2^-9 = 0.0146484375` (`0x3c700000 -> 0x24`).)*

### 2.1 Exhaustive 16-Bit & Generated `float32` Encode Summary

> **Scope clarification (F10):** In the table below, the exhaustive 16-bit Inductor and standalone `@triton.jit` probe results measure `float32 -> fp8` conversion after Inductor/probe widening of `float16`/`bfloat16` source values (matching how Inductor widens 16-bit loads to `float32` compute). Direct native `float16 -> fp8` and `bfloat16 -> fp8` Triton conversions remain a separate qualification target.

| Source → Target | Cases | Eager vs. Ref | `minifloat.rs` (current `sat`) vs. Ref (`sat`) | `minifloat.rs` (proposed `OverflowToInf` for `e5m2`) vs. PyTorch Ref | `cuda_fp8.h` (`satfinite` / `nosat`) | Inductor vs. PyTorch Ref | Standalone Triton vs. Inductor |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `float16 -> e4m3fn` | 65,536 | 65,536 / 65,536 | 65,536 / 65,536 | 65,536 / 65,536 | `sat`: 65,536 / `nosat`: 50,816 (14,720 overflow→NaN) | 65,536 / 65,536 *(ATen fallback)* | N/A (`fp8e4nv` unsupported on `sm_86`) |
| `bfloat16 -> e4m3fn` | 65,536 | 65,536 / 65,536 | 65,536 / 65,536 | 65,536 / 65,536 | `sat`: 65,409 (127 `-NaN→+NaN`) / `nosat`: 34,897 | 65,536 / 65,536 *(ATen fallback)* | N/A (`fp8e4nv` unsupported on `sm_86`) |
| `float16 -> e5m2` | 65,536 | 65,536 / 65,536 | 65,536 / 65,536 | 65,536 / 65,536 | `sat`: 65,536 (vs sat) / `nosat`: 65,536 (vs PyTorch) | 63,366 / 65,536 (**124 ties, 2,046 NaNs**) | **0 diffs (identical)** |
| `bfloat16 -> e5m2` | 65,536 | 65,536 / 65,536 | 65,536 / 65,536 | 65,536 / 65,536 | `sat`: 65,409 (127 `-NaN`) / `nosat`: 65,409 (127 `-NaN`) | 65,158 / 65,536 (**124 ties, 254 NaNs**) | **0 diffs (identical)** |
| `float32 -> e4m3fn` | 404 | 404 / 404 | 404 / 404 | 404 / 404 | `sat`: `-NaN→+NaN` / `nosat`: overflow→NaN | 404 / 404 *(ATen fallback)* | N/A (`fp8e4nv` unsupported on `sm_86`) |
| `float32 -> e5m2` | 392 | 392 / 392 | 392 / 392 | 392 / 392 | `sat`: overflow→`0x7b` / `nosat`: `-NaN→+NaN` | 324 / 392 (**62 ties, 6 NaNs**) | **0 diffs (identical)** |

### 2.2 Selected Boundary Rows: `float32 -> float8_e4m3fn`

| Input value (`float32` bits) | Exact Ref (`sat`) | Eager CUDA | Inductor *(ATen fallback)* | `cuda_fp8.h` `__NV_SATFINITE` | `cuda_fp8.h` `__NV_NOSAT` | CubeCL `minifloat.rs` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `+0.0` (`0x00000000`) | `0x00` | `0x00` | `0x00` | `0x00` | `0x00` | `0x00` |
| `-0.0` (`0x80000000`) | `0x80` | `0x80` | `0x80` | `0x80` | `0x80` | `0x80` |
| `0.0009765625` (`2^-10`, `0x3a800000`) | `0x00` | `0x00` | `0x00` | `0x00` | `0x00` | `0x00` |
| `0.0009765626164` (`0x3a800001`) | `0x01` | `0x01` | `0x01` | `0x01` | `0x01` | `0x01` |
| `1.0625` (`0x3f880000`, tie down) | `0x38` | `0x38` | `0x38` | `0x38` | `0x38` | `0x38` |
| `1.1875` (`0x3f980000`, tie up) | `0x3a` | `0x3a` | `0x3a` | `0x3a` | `0x3a` | `0x3a` |
| `448` (`0x43e00000`, max finite) | `0x7e` | `0x7e` | `0x7e` | `0x7e` | `0x7e` | `0x7e` |
| `464` (`0x43e80000`, overflow tie) | `0x7e` | `0x7e` | `0x7e` | `0x7e` | `0x7e` | `0x7e` |
| `464.0000305` (`0x43e80001`) | `0x7e` | `0x7e` | `0x7e` | `0x7e` | **`0x7f` (NaN)** | `0x7e` |
| `500` / `-500` (`0x43fa0000` / `0xc3fa0000`) | `0x7e` / `0xfe` | `0x7e` / `0xfe` | `0x7e` / `0xfe` | `0x7e` / `0xfe` | **`0x7f` / `0xff`** | `0x7e` / `0xfe` |
| `+inf` / `-inf` (`0x7f800000` / `0xff800000`) | `0x7e` / `0xfe` | `0x7e` / `0xfe` | `0x7e` / `0xfe` | `0x7e` / `0xfe` | **`0x7f` / `0xff`** | `0x7e` / `0xfe` |
| `+qNaN` / `+qNaN(0x1234)` / `+sNaN(0x1)` | `0x7f` | `0x7f` | `0x7f` | `0x7f` | `0x7f` | `0x7f` |
| `-qNaN` (`0xffc00000`) | `0xff` | `0xff` | `0xff` | **`0x7f`** *(+NaN)* | **`0x7f`** *(+NaN)* | `0xff` |

### 2.3 Selected Boundary Rows: `float32 -> float8_e5m2`

| Input value (`float32` bits) | Exact Ref (`inf`) | Eager CUDA | Inductor & Standalone Triton (`sm_86`) | `cuda_fp8.h` `__NV_SATFINITE` | `cuda_fp8.h` `__NV_NOSAT` | CubeCL `minifloat.rs` (`sat`) | `minifloat.rs` (proposed `inf`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `+0.0` / `-0.0` (`0x00000000` / `0x80000000`) | `0x00` / `0x80` | `0x00` / `0x80` | `0x00` / `0x80` | `0x00` / `0x80` | `0x00` / `0x80` | `0x00` / `0x80` | `0x00` / `0x80` |
| `7.629394531e-06` (`2^-17`, `0x37000000`) | `0x00` | `0x00` | **`0x01`** *(Triton bug)* | `0x00` | `0x00` | `0x00` | `0x00` |
| `0.00634765625` (`13*2^-11`, `0x3bd00000`) | `0x1e` | `0x1e` | **`0x1f`** *(Triton bug)* | `0x1e` | `0x1e` | `0x1e` | `0x1e` |
| `0.0146484375` (`7.5*2^-9`, `0x3c700000`) | `0x24` | `0x24` | `0x24` | `0x24` | `0x24` | `0x24` | `0x24` |
| `1.125` (`0x3f900000`, tie down) | `0x3c` | `0x3c` | **`0x3d`** *(Triton bug)* | `0x3c` | `0x3c` | `0x3c` | `0x3c` |
| `1.375` (`0x3fb00000`, tie up) | `0x3e` | `0x3e` | `0x3e` | `0x3e` | `0x3e` | `0x3e` | `0x3e` |
| `57344` (`0x47600000`, max finite) | `0x7b` | `0x7b` | `0x7b` | `0x7b` | `0x7b` | `0x7b` | `0x7b` |
| `60000` (`0x476a6000`, rounds to `57344`) | `0x7b` | `0x7b` | `0x7b` | `0x7b` | `0x7b` | `0x7b` | `0x7b` |
| `61440` (`0x47700000`, overflow tie) | `0x7c` | `0x7c` | `0x7c` | **`0x7b`** *(sat)* | `0x7c` | **`0x7b`** *(sat)* | `0x7c` |
| `65536` / `1e6` / `-1e6` | `0x7c` / `0xfc` | `0x7c` / `0xfc` | `0x7c` / `0xfc` | **`0x7b` / `0xfb`** | `0x7c` / `0xfc` | **`0x7b` / `0xfb`** | `0x7c` / `0xfc` |
| `+inf` / `-inf` (`0x7f800000` / `0xff800000`) | `0x7c` / `0xfc` | `0x7c` / `0xfc` | `0x7c` / `0xfc` | **`0x7b` / `0xfb`** | `0x7c` / `0xfc` | **`0x7b` / `0xfb`** | `0x7c` / `0xfc` |
| `+qNaN` / `+qNaN(0x1234)` / `+sNaN(0x1)` | `0x7f` | `0x7f` | **`0x80`** *(`-0.0` bug)* | `0x7f` | `0x7f` | `0x7f` | `0x7f` |
| `-qNaN` (`0xffc00000`) | `0xff` | `0xff` | **`0x80`** *(`-0.0` bug)* | **`0x7f`** *(+NaN)* | **`0x7f`** *(+NaN)* | `0xff` | `0xff` |

### 2.4 Decode All 256 Bit Patterns (`fp8 -> float32`)

- **`e4m3fn -> float32`:** **254/256** non-NaN bit patterns are bit-identical across Eager CUDA, Inductor (`triton_poi_fused__to_copy_0`), `cuda_fp8.h`, `minifloat.rs::fp8_bits_to_f32`, and exact reference. The 2 NaN codes differ only in NaN encoding: `0x7f` → eager/Inductor `0x7ff00000`, `cuda_fp8.h` `0x7fffffff`, `minifloat.rs` `0x7fc00000`; `0xff` → eager/Inductor `0xfff00000`, `cuda_fp8.h` `0x7fffffff`, `minifloat.rs` `0xffc00000`.
- **`e5m2 -> float32`:** **250/256** non-NaN bit patterns (including `±0.0`, all subnormals, all normals, and `±inf` `0x7c`/`0xfc`) are bit-identical across all five paths. The 6 NaN codes differ only in NaN sign/payload: `0x7d..0x7f` → eager/Triton/`cuda_fp8.h` `0x7fffffff`, `minifloat.rs` `0x7fc00000`; `0xfd..0xff` → eager `0xffffffff`, Triton/`cuda_fp8.h` `0x7fffffff`, `minifloat.rs` `0xffc00000`.

---

## 3. Revised Option A Architecture for Change B (`4x9.11.2`)

### 3.1 Independent Policy Axes

| Axis | Policies & Applicability |
| --- | --- |
| **Overflow & infinity** | `SaturateFinite` (default for Burn/CubeK and PyTorch `e4m3fn`) · `OverflowToInf` (PyTorch `e5m2`, IEEE `f32->f16/bf16`) · `OverflowToNaN` (OCP `e4m3fn __NV_NOSAT`) · `WrapMod` (integers). Change B implements deterministic RNE `SaturateFinite` and `OverflowToInf` without prematurely building every possible mode. |
| **Rounding mode** | `RTNE` (default IEEE/PyTorch, Change B scope) · `RTZ` (float→int) · `PosInf` (`UE8M0` scales). **Stochastic rounding (`uaj.4`)** is NOT a pure cast attribute — it must eventually consume explicit random bits or model RNG effects cleanly. |
| **NaN handling (independent axis)** | **Storage identity & bitcasts (`uint8` / reinterpretation):** exact encoded-bit preservation is mandatory. **Numerical conversions:** NaN handling (`CanonicalPosNaN`, `PreserveNaNSign`, `PreservePayload`) must be declared explicitly; note neither `cuda_fp8.h` (strips `-NaN` sign) nor `fp8_bits_to_f32` (canonicalizes payload to `0x7fc00000 | sign`) automatically reproduces eager's exact NaN bit payloads (`0x7ff00000` / `0xffffffff`). |
| **Signed zero** | Preserved for signed IEEE/OCP formats (`f32`, `f16`, `bf16`, `e4m3fn`, `e5m2`). **Not universal** across unrelated numerical representations (e.g., `UE8M0` has no zero; `E4M3FNUZ` has no `-0.0`). |

### 3.2 IR Representation & Pass-Lifecycle Requirements (F03)

`sources/cubecl/crates/cubecl-ir/src/dialect/general.rs:141-169` defines `CastOp { pub input: Value }` with `const_eval!` calling `val.cast_to(elem)` without policy. An emitter-only hack is **insufficient**. Revised Option A must participate cleanly in every IR subsystem:

1. **IR Representation:** Either attach an optional conversion-policy attribute to `CastOp` (defaulting to current `SaturateFinite` semantics per type pair so existing Burn/CubeK callers remain bit-identical) **or** introduce a dedicated `FpCastOp` / `MinifloatCastOp` for explicit policy casts. Between the two, a dedicated optional attribute on `CastOp` (or a dedicated pure `ConvertOp` carrying `OverflowPolicy`) is evaluated cleanly during Change B's OpenSpec design against `pliron`'s op/attribute ergonomics:
   - **Constant evaluation (`const_eval!`):** MUST NOT fold `OverflowToInf` through saturating host `ConstantValue::cast_to`. Declining constant folding initially for non-default policy casts (just as `CastOp` already declines `is_tfloat32` at `general.rs:152-154`) — or implementing policy-aware host folding — guarantees constant-folded and runtime paths never diverge.
   - **CSE:** Policy MUST be part of operation identity (either via op opcode or pliron `Attribute` dictionary included in CSE hashing/equality) so a saturating cast and an `OverflowToInf` cast of the same SSA value in one kernel are **never** merged.
   - **Simplification (`simplify!`):** Same-type identity `T -> T` remains valid; lossy chains (`f32 -> e5m2 -> f32`) are never collapsed.
   - **Cloning, vector unrolling (`TriviallyUnrollable`), packing (`PackOpsPass`):** Attributes/ops MUST preserve policy across clone, scalarization/unrolling, and packed vector rewrites.
   - **IR serialization / printing & artifact identity:** Policy MUST print deterministically in `cubecl.ir` and feed into `cubecl_torch` descriptor/artifact keys and CubeCL kernel cache IDs.

### 3.3 Portable Software Lowering via `LowerMinifloatCastPass` (F04, F06)

- **Reuse CubeCL's existing codec and pass (`minifloat.rs` + `cubecl-cpp/src/shared/base.rs:265`):**
  - Do **not** duplicate a PyTorch-derived bit encoder inside `cubecl_torch/native/src/semantic.rs`.
  - Extend `f32_to_fp8_bits` (`minifloat.rs:185-241`) with the `OverflowToInf` overflow branch for `Fp8Format::E5M2` (`mag_bits >= 0x47700000` → `0x7c`, verified 65,536/65,536 exact on `f16`/`bf16` and 392/392 on `f32`), and run `LowerMinifloatCastPass` on CUDA (`Fp8Container::Bytes`) for local Ampere (`< sm_89`) and for `OverflowToInf` `E5M2` casts.
  - **Codec arithmetic & safety note:** `f32_to_fp8_bits` uses **both `u32` and `f32` arithmetic** (lines 207–215 compute subnormals in `f32` and cast `steps` to `u32`). During Change B, explicitly verify that the discarded `Vector::<u32>::cast_from(steps)` out-of-range intermediate (`minifloat.rs:205-208`) remains safe under CubeCL's optimizer passes, NVRTC, and PTX semantics.
  - **Source domain boundary:** `LowerMinifloatCastPass` converts via `f32` (`cast_value(scope, value, f32)`). This is exact (no double rounding) for `f32`, `f16`, `bf16`, `bool`, `int8`, `uint8`, and `int16` inputs; **do not** silently generalize it to claim correctly rounded single-rounding `float64 -> fp8` (which requires explicit round-to-odd widening like `LowerWideBf16CastPass` when Change C `float64` meets FP8).
- **Native `sm_89+` hardware acceleration (F06 — deferred, unqualified optimization hypothesis):**
  - Emitting `cvt.rn.satfinite.e5m2x2.f32` plus a post-conversion overflow fixup on `sm_89+` is a **promising future optimization hypothesis**, **not** a qualified implementation or established 2-instruction cost. Any native `sm_89+` path must be independently qualified on real Ada/Hopper/Blackwell cloud hardware across NaNs, signed overflow, subnormals, source formats, packed pairs, generated SASS, and benchmarks. Change B establishes the portable software baseline locally on Ampere (`sm_86`) first.

### 3.4 Reusable Change B Qualification Infrastructure

Before/during Change B (`4x9.11.2`), build on `fp8_probe.py` to establish reusable qualification covering:
1. Exhaustive **256-code** FP8 decode and exact encoded-bit storage identity / bitcast (`uint8 <-> fp8`).
2. Exhaustive **65,536-pattern** `float16 -> fp8` and `bfloat16 -> fp8` encode verification against the independent `Fraction` reference codec and eager CUDA.
3. Generated **`float32` midpoint / predecessor / successor / overflow / NaN / signed-zero** sweeps.
4. **Constant-folded vs. runtime** equivalence, **scalar vs. vectorized** (`width <= 8` / 16 B), **packed execution**, **policy-distinct ops in the same kernel** (proving CSE separation), and **fused low-precision round trips**.

---

## 4. CubeCL Capability Registration Audit (`uaj.1` — Ongoing Cross-Backend Scope)

Auditing `sources/cubecl/crates/cubecl-ir/src/features.rs`, `cubecl-cpp/src/shared/base.rs`, `cubecl-cuda/src/runtime.rs`, and `cubecl-tile/src/tile/packing/decoder.rs`:

| CubeCL Registration (`features.rs`) | What It Actually Guarantees | Limitations & Coupling Found |
| --- | --- | --- |
| `TypeUsage::{Conversion, Arithmetic, DotProduct, Buffer}` (`shared/base.rs:410-447`) | Codegen accepts the IR `ElemType` in buffers / casts / ops (`Conversion \| Buffer` for `E4M3`, `E5M2`, `UE8M0`). | Does **not** distinguish native hardware execution from software emulation, does **not** specify overflow/saturation/rounding/NaN semantics, and does **not** certify PyTorch/Inductor qualification or hardware testing. |
| `Types::emulated_conversion` (`features.rs:97`, `cuda/runtime.rs:436`, `tile/packing/decoder.rs:216-254`) | **Active codegen switch, NOT passive metadata!** `cubecl-tile`'s `DecodeFacts::decode()` switches `Field::Quant(QuantValue::E4M3 \| E5M2)` from `FieldDecode::Byte` to `FieldDecode::PlacedByte` (`fp8_words_to_f16_placed`) when `emulated_conversion` is registered. | **Critical caveat (F07):** `fp8_words_to_f16_placed` (`minifloat.rs:151-153`) explicitly notes that an `e4m3` NaN code reads as a **finite value** at that placement. Therefore, registering `emulated_conversion` for `E4M3`/`E5M2` in `cubecl-cuda/src/runtime.rs` alters packed quantized-matmul decoding semantics and MUST be audited/qualified against quantized workloads in a separate upstream patch — **not** bundled blindly into Change B! |
| `Types::emulated_arithmetic` (`features.rs:101`) | Signals arithmetic runs through a wider type (`cubecl-cpu` for `F16`/`BF16`). | Unused on CUDA/HIP; does not capture FP64 throughput ratio (`1:64` consumer vs `1:2` datacenter). |
| `AtomicUsage` (`shared/base.rs:428-458`) | Scopes global and shared atomics (`I32`/`U32` full; `I64`/`U64`/`F32` `Add \| LoadStore \| Exchange`). | Does not express determinism guarantees (`torch.are_deterministic_algorithms_enabled()`). |
| `ComplexUsage` (`features.rs:79`) | Exists in `Types::complex`. | Not registered by `cubecl-cpp`; Inductor falls back complex ops to ATen (`4z8.24`). |

### Actionable Takeaway & Track B Scope Continuity
- `cubecl_torch` MUST keep its own independent layer admission and qualification policies rather than deriving them from `DeviceProperties::type_usage`.
- **`uaj.1`** remains **open** for broader cross-backend capability registration research (HIP, Metal, LLVM, wgpu, `Cmma`/`ScaledCmma`, and quantized-tile `emulated_conversion` impact).
- **`uaj.3`** remains **open** for remaining conversion-contract research beyond the portable FP8 RNE baseline: native `sm_89+` hardware qualification, directed and stochastic rounding (`uaj.4`), and general cross-type conversion policies (`f64 -> fp8`, integer saturation).
