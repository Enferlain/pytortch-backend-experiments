# FP8 Conversion Contracts & CubeCL Capability Registration Audit (`uaj.3`, `uaj.1`)

- **Status:** Complete empirical & source audit; **Change B (`4x9.11.2`) design decision marked for External Review before implementation.**
- **Baseline:** `sources/cubecl @ 831ada82c`, `sources/cubek @ c43230fd4`, PyTorch `2.14.1+cu130`, CUDA 13.0 NVRTC (`cuda_fp8.hpp`), measured on NVIDIA GeForce RTX 3080 (`sm_86`).
- **Related:** [`docs/numerical-types-audit.md`](../numerical-types-audit.md), Track B beads `uaj.3` (conversion contracts) and `uaj.1` (capability registrations), Track A bead `4x9.11.2` (Change B: FP8 storage).

---

## 1. Executive Summary (`uaj.3`)

Empirical testing across all 256 FP8 bit patterns (decode) and 38 boundary/special `float32`/`float16`/`bfloat16` inputs (encode) on RTX 3080 (`sm_86`) established **four concrete facts** that directly determine Change B (`4x9.11.2`):

1. **PyTorch's two FP8 formats have opposite overflow/infinity contracts:**
   - **`float8_e4m3fn` (`Float8_e4m3fn.h`):** `has_infinity = false`. Finite overflow (`> 464.0`; exact tie `464.0` rounds to even `448.0`) **and** `±inf` **saturate** to `±448.0` (`0x7e` / `0xfe`). Matches CUDA `__NV_SATFINITE` and PTX `cvt.rn.satfinite.e4m3x2.f32`.
   - **`float8_e5m2` (`Float8_e5m2.h`):** `has_infinity = true`. Finite overflow (`>= 61440.0`, including exact tie `61440.0` halfway between `57344` and `65536`) **and** `±inf` **overflow to `±inf`** (`0x7c` / `0xfc`). Matches CUDA `__NV_NOSAT` (IEEE 754), **NOT** `__NV_SATFINITE`!
   - *(Correction to an earlier preliminary note: `60000.0 -> 57344.0` in eager CUDA was NOT finite saturation — `60000.0 < 61440.0`, so it rounded to nearest `57344.0`. Above `61440.0`, eager CUDA and Triton both overflow `e5m2` to `±inf`.)*

2. **CubeCL's current CUDA & software FP8 lowerings disagree with PyTorch on `e5m2`:**
   - `sources/cubecl/crates/cubecl-cpp/src/cuda/convert.rs:283-286` emits `__nv_cvt_{src}_to_fp8(x, __NV_SATFINITE, __NV_E5M2)` for `E5M2`, and `sources/cubecl/crates/cubecl-core/src/post_processing/minifloat.rs:185-241` (`f32_to_fp8_bits`) also saturates `magnitude > max_value` (`>= 57344.0` overflow and `±inf`) to `±57344.0` (`0x7b` / `0xfb`).
   - Hardware PTX `cvt.rn.satfinite.e5m2x2.f32` (`sm_89+`) **only exists in `.satfinite` form** and clamps both finite overflow and `±inf` to `±57344.0`.
   - In CUDA 13.0 `cuda_fp8.hpp`, calling `__nv_cvt_float_to_fp8(x, __NV_NOSAT, __NV_E5M2)` falls back to software `__nv_cvt_double_to_fp8` (64-bit `double` arithmetic — 1:64 rate on consumer Ampere/Ada/Blackwell!) even on `sm_89+`.

3. **Inductor+Triton on `sm_86` (`< sm_89`) falls back to eager for `e4m3fn` and has 3 real bugs on `e5m2`:**
   - On `sm_86`, Inductor does **not** emit a Triton kernel for `float8_e4m3fn` (falls back to ATen eager CUDA).
   - For `float8_e5m2`, Inductor emits `tmp0.to(tl.float8e5)`, whose `sm_86` software lowering has three bugs verified against eager CUDA:
     - **NaN corruption:** `+qNaN`, `-qNaN`, `qNaN` with payload, and `+sNaN` all encode to **`0x80` (`-0.0`)** instead of `NaN` (`0x7f`/`0xff`).
     - **Ties-to-even failure:** `1.125` (`0x3f900000`) encodes to `0x3d` (`1.25`) instead of `0x3c` (`1.0`); `2^-17` (`0x37000000`) encodes to `0x01` instead of `0x00`; `7.5 * 2^-9` (`0x3bd00000`) encodes to `0x1f` instead of `0x1e`.
     - **Negative NaN decode canonicalization:** `0xfd`, `0xfe`, `0xff` decode to `+qNaN` (`0x7fffffff`) instead of `-qNaN` (`0xffffffff`).

4. **CUDA `cuda_fp8.hpp` on `< sm_89` uses FP64 emulation (`__nv_cvt_double_to_fp8`) and strips `-NaN` sign:**
   - On `sm_86`, `__nv_cvt_float_to_fp8` casts `float -> double` (after canonicalizing all NaNs to `0x7FFFFFFF`, clearing `-NaN` sign) and runs `__nv_cvt_double_to_fp8`.
   - Pure 32-bit integer bit-level encoders (like PyTorch's `Float8_e4m3fn.h` / `Float8_e5m2.h` or CubeCL's `minifloat.rs`) avoid FP64 completely and preserve `-NaN` sign (`0xff`).

---

## 2. Complete Verified FP8 Truth Table (RTX 3080, `sm_86`, CUDA 13.0)

### 2.1 Encode `float32 -> float8_e4m3fn`

| Input case (`float32` bits) | Eager CUDA | Inductor+Triton (`sm_86`) | CUDA `cuda_fp8.h` `__NV_SATFINITE` | CUDA `cuda_fp8.h` `__NV_NOSAT` | CubeCL `minifloat.rs` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `+0.0` (`0x00000000`) | `0x00` | `0x00` *(ATen fallback)* | `0x00` | `0x00` | `0x00` |
| `-0.0` (`0x80000000`) | `0x80` | `0x80` | `0x80` | `0x80` | `0x80` |
| `2^-10` half min sub (`0x3a800000`) | `0x00` | `0x00` | `0x00` | `0x00` | `0x00` |
| `> 2^-10` (`0x3a800001`) | `0x01` | `0x01` | `0x01` | `0x01` | `0x01` |
| `1.0625` tie-even down (`0x3f880000`) | `0x38` | `0x38` | `0x38` | `0x38` | `0x38` |
| `1.1875` tie-even up (`0x3f980000`) | `0x3a` | `0x3a` | `0x3a` | `0x3a` | `0x3a` |
| `448.0` max finite (`0x43e00000`) | `0x7e` | `0x7e` | `0x7e` | `0x7e` | `0x7e` |
| `464.0` tie overflow (`0x43e80000`) | `0x7e` | `0x7e` | `0x7e` | `0x7e` | `0x7e` |
| `464.0 + ulp` (`0x43e80001`) | `0x7e` | `0x7e` | `0x7e` | **`0x7f` (NaN)** | `0x7e` |
| `500.0` / `-500.0` / `±1e6` | `0x7e` / `0xfe` | `0x7e` / `0xfe` | `0x7e` / `0xfe` | **`0x7f` / `0xff` (NaN)** | `0x7e` / `0xfe` |
| `+inf` / `-inf` | `0x7e` / `0xfe` | `0x7e` / `0xfe` | `0x7e` / `0xfe` | **`0x7f` / `0xff` (NaN)** | `0x7e` / `0xfe` |
| `+qNaN` / `+qNaN(payload)` / `+sNaN` | `0x7f` | `0x7f` | `0x7f` | `0x7f` | `0x7f` |
| `-qNaN` (`0xffc00000`) | `0xff` | `0xff` | **`0x7f`** *(canonicalized)* | **`0x7f`** | `0xff` |

### 2.2 Encode `float32 -> float8_e5m2`

| Input case (`float32` bits) | Eager CUDA | Inductor+Triton (`sm_86`) | CUDA `cuda_fp8.h` `__NV_SATFINITE` | CUDA `cuda_fp8.h` `__NV_NOSAT` | CubeCL `minifloat.rs` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `+0.0` / `-0.0` | `0x00` / `0x80` | `0x00` / `0x80` | `0x00` / `0x80` | `0x00` / `0x80` | `0x00` / `0x80` |
| `2^-17` half min sub (`0x37000000`) | `0x00` | **`0x01`** *(bug)* | `0x00` | `0x00` | `0x00` |
| `1.125` tie-even down (`0x3f900000`) | `0x3c` | **`0x3d`** *(bug)* | `0x3c` | `0x3c` | `0x3c` |
| `1.375` tie-even up (`0x3fb00000`) | `0x3d` | `0x3d` | `0x3d` | `0x3d` | `0x3d` |
| `57344.0` max finite (`0x47600000`) | `0x7b` | `0x7b` | `0x7b` | `0x7b` | `0x7b` |
| `61440.0` tie overflow (`0x47700000`) | `0x7c` (`+inf`) | `0x7c` | **`0x7b`** *(sat)* | `0x7c` | **`0x7b`** *(sat)* |
| `65536.0` / `1e6` / `-1e6` | `0x7c` / `0xfc` | `0x7c` / `0xfc` | **`0x7b` / `0xfb`** *(sat)* | `0x7c` / `0xfc` | **`0x7b` / `0xfb`** *(sat)* |
| `+inf` / `-inf` | `0x7c` / `0xfc` | `0x7c` / `0xfc` | **`0x7b` / `0xfb`** *(sat)* | `0x7c` / `0xfc` | **`0x7b` / `0xfb`** *(sat)* |
| `+qNaN` / `+sNaN` | `0x7f` | **`0x80` (`-0.0`, bug!)** | `0x7f` | `0x7f` | `0x7f` |
| `-qNaN` (`0xffc00000`) | `0xff` | **`0x80` (`-0.0`, bug!)** | **`0x7f`** *(canonicalized)* | **`0x7f`** | `0xff` |

### 2.3 Decode All 256 Bit Patterns (`fp8 -> float32`)

- **`e4m3fn -> float32`:** 254/256 non-NaN bit patterns are **100% bit-identical** across Eager CUDA, Triton, and `cuda_fp8.h` (`__nv_cvt_fp8_to_halfraw` -> `__half2float`). Only the 2 NaN codes differ in NaN payload/sign (`0x7f`: eager `0x7ff00000` vs `cuda_fp8.h` `0x7fffffff`; `0xff`: eager `0xfff00000` vs `cuda_fp8.h` `0x7fffffff`).
- **`e5m2 -> float32`:** 250/256 non-NaN bit patterns (including `±0.0`, all subnormals, all normals, and `±inf` `0x7c`/`0xfc`) are **100% bit-identical** across Eager CUDA, Triton, and `cuda_fp8.h`. Only the 3 negative NaN codes (`0xfd`, `0xfe`, `0xff`) canonicalize from `0xffffffff` (eager) to `0x7fffffff` (both Triton and `cuda_fp8.h`).
- **`f16` / `bf16` -> `fp8`:** Eager CUDA and `cuda_fp8.h` follow the exact same overflow/inf rules above; CubeCL's `cuda/convert.rs:171` already converts FP8 straight from `f16`/`bf16`/`f32` without a double-rounding `f16` detour (and `LowerWideBf16CastPass` handles wide->`bf16` via round-to-odd).

---

## 3. Orthogonal Conversion Policy Axes & `CastOp` Analysis (`uaj.3`)

`sources/cubecl/crates/cubecl-ir/src/dialect/general.rs:145` currently defines `CastOp { pub input: Value }` with **no conversion policy attributes**. Consequently, `cubecl-cpp/src/cuda/convert.rs` and `cubecl-core/src/post_processing/minifloat.rs` hardcode a single policy (`satfinite` + `rtne`) for all FP8 casts, which cannot simultaneously express:

| Axis | Policies Needed Across PyTorch & Quantization Ecosystem |
| --- | --- |
| **Overflow policy** | `SaturateFinite` (PyTorch `e4m3fn`, `cubek-quant`, `cvt.rn.satfinite`) · `OverflowToInf` (PyTorch `e5m2`, IEEE `f32->f16/bf16`) · `OverflowToNaN` (OCP `e4m3fn` `__NV_NOSAT`) · `WrapMod` (integers) |
| **Infinity input policy** | `SaturateToMaxFinite` (`__NV_SATFINITE`, `cvt.rn.satfinite`) · `PreserveInf` (PyTorch `e5m2`, IEEE) |
| **Rounding mode** | `RTNE` (default IEEE/PyTorch) · `RTZ` (float->int) · `PosInf` (`UE8M0` scale ceiling) · `Stochastic` (Track B `uaj.4` FP4/FP8/BF16 training) |
| **NaN / signed-zero** | Signed zero preserved everywhere; `NaN` sign/payload canonicalization (open `ddu` caveat on CUDA half/fp8 intrinsics vs. bit-level codecs that preserve `-NaN`) |

### Decision Needed for Change B (`4x9.11.2`) — **MARKED FOR EXTERNAL REVIEW**

Before implementing Change B (`4x9.11.2`: FP8 storage & conversion contracts), choose between:

- **Option A (Recommended — Extend CubeCL `CastOp` / add explicit FP8 overflow mode, with fast FP32-only lowering):**
  - Keep `CastOp`'s default lowering (`SaturateFinite`) unchanged so all existing Burn/CubeK callers remain untouched.
  - Add an optional conversion policy attribute (e.g. `CastOverflow::{SaturateFinite, OverflowToInf}` or a dedicated `OverflowToInf` path for `E5M2`) so `cubecl_torch` requests `SaturateFinite` for `float8_e4m3fn` and `OverflowToInf` for `float8_e5m2`.
  - **Avoid `cuda_fp8.hpp`'s `__NV_NOSAT` FP64 trap:** On `< sm_89`, emit pure 32-bit `u32` bit-level `f32_to_fp8` (like `minifloat.rs` / PyTorch `Float8_e4m3fn.h` & `Float8_e5m2.h`, zero FP64 instructions, fast on consumer RTX 3080/3090, and preserves `-NaN` sign!). On `sm_89+`, use `cvt.rn.satfinite.e4m3x2.f32` directly for `e4m3fn`, and `cvt.rn.satfinite.e5m2x2.f32` + a 2-instruction `abs(x) >= 61440.0f ? (sign | 0x7c)` select for `e5m2` `OverflowToInf`.
- **Option B (Backend-local `e5m2` lowering in `cubecl_torch/native/src/semantic.rs`):**
  - Keep `sources/cubecl` `CastOp` unchanged for now; lower `to_dtype(..., float8_e5m2)` in `cubecl_torch/native/src/semantic.rs` using CubeCL's integer bit-ops (exact port of `Float8_e5m2.h`), and use CubeCL's `CastOp` for `e4m3fn` and decodes.
  - Faster to ship Change B, deferring `CastOp` IR extension until stochastic rounding (`uaj.4`) and other rounding modes are also designed together.

---

## 4. CubeCL Capability Registration Audit (`uaj.1`)

Auditing `sources/cubecl/crates/cubecl-ir/src/features.rs`, `cubecl-cpp/src/shared/base.rs`, and `cubecl-cuda/src/runtime.rs` against the independent capability & qualification dimensions in `docs/numerical-types-audit.md`:

| CubeCL Registration (`features.rs`) | What It Actually Guarantees | What It Does **NOT** Guarantee (Gaps Found) |
| --- | --- | --- |
| `TypeUsage::{Conversion, Arithmetic, DotProduct, Buffer}` (`shared/base.rs:410-447`) | Codegen accepts the IR `ElemType` in buffers / casts / ops (broadly registers `TypeUsage::all()` for `I8..I64`, `U8..U64`, `F16`, `BF16`, `F32`, `Flex32`, `F64`, `Bool`; `Conversion \| Buffer` for `E4M3`, `E5M2`, `UE8M0`). | Does **not** distinguish native hardware execution from software emulation (e.g., `cuda_fp8.hpp` FP64 software path on `< sm_89`), does **not** specify overflow/saturation/rounding semantics (e.g., `E5M2` `satfinite` vs IEEE `±inf`), and does **not** certify PyTorch/Inductor semantic qualification or hardware testing. |
| `Types::emulated_conversion` (`features.rs:97`, `cuda/runtime.rs:436`) | Signals to callers like `cubecl-tile/src/tile/packing/decoder.rs:660` that conversion is software-emulated so packed decoders can decode directly from bits. | **Gap in `cubecl-cuda/src/runtime.rs:436`:** registers `emulated_conversion` only for `E2M1x2` (`< sm_100`), omitting `E4M3`, `E5M2` (`< sm_89`), and `UE8M0` (`< sm_100`) even though `cuda_fp8.hpp` emulates them via `double` on Ampere (`sm_80`/`sm_86`)! |
| `Types::emulated_arithmetic` (`features.rs:101`) | Signals arithmetic runs through a wider type (used by `cubecl-cpu` for `F16`/`BF16`). | Unused on CUDA/HIP; does not capture FP64 throughput ratio (`1:64` on consumer GeForce vs `1:2` on datacenter Hopper/Ampere A100). |
| `AtomicUsage` (`shared/base.rs:428-458`) | Scopes global and shared atomics cleanly (`I32`/`U32` full; `I64`/`U64`/`F32` `Add \| LoadStore \| Exchange`). | Does not express determinism guarantees or PyTorch's `torch.are_deterministic_algorithms_enabled()` policy. |
| `ComplexUsage` (`features.rs:79`) | Exists as an IR feature map in `Types::complex`. | Not registered by `cubecl-cpp` `register_supported_types`; PyTorch Inductor currently falls back complex ops to ATen (`4z8.24`). |

### Actionable Takeaway for `cubecl_torch`
`cubecl_torch` MUST continue keeping its own explicit layer admission and qualification policies (as consolidated in Group 1 of `narrow-integer-storage`) rather than deriving backend admission directly from `DeviceProperties::type_usage`. When Change B (`4x9.11.2`) lands, we should also register `emulated_conversion` for `E4M3`/`E5M2` (`< sm_89`) and `UE8M0` (`< sm_100`) in `sources/cubecl/crates/cubecl-cuda/src/runtime.rs` and avoid `cuda_fp8.hpp`'s FP64 fallback on `< sm_89`.
