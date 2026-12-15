# Transcendental Float Math Qualification (`transcendental-float-math`, bead `4x9.3`)

Qualification record for admitting and qualifying all 23 remaining `transcendental` float operations (`pow`, `exp2`, `expm1`, `log2`, `log10`, `log1p`, `tan`, `tanh`, `sigmoid`, `sinh`, `cosh`, `asin`, `acos`, `atan`, `atan2`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `erfinv`, `lgamma`, `hypot`), bringing the `transcendental` family in `cubecl_torch/testing/coverage_inventory.md` to **24/24** (including `log`).

Raw artifacts:
- Recorded Inductor+Triton, eager CUDA, and `float64` reference tensors: [`transcendental-reference.pt`](transcendental-reference.pt)
- Per-operation numerical metrics across all 69 cases: [`transcendental-numerical-summary.json`](transcendental-numerical-summary.json)
- Dual-GPU timing captures: [`transcendental-timing-3080.json`](transcendental-timing-3080.json), [`transcendental-timing-3090.json`](transcendental-timing-3090.json), [`transcendental-timing-3090-repeat.json`](transcendental-timing-3090-repeat.json)
- Strict MOSS Image & 10-workload coverage inventory JSON: [`transcendental-float-math.json`](transcendental-float-math.json)

---

## 1. Backend Lowering & Hardware Qualification Scope

- **Hardware-qualified target:** CUDA 13.0 NVRTC (`sm_86`: RTX 3080 and RTX 3090). All 23 operations execute via CUDA device math functions (`exp2`, `expm1`, `log2`, `log10`, `log1p`, `tan`, `tanh`, `sinh`, `cosh`, `asin`, `acos`, `atan`, `atan2`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `erfinv`, `lgamma`, `powf`, `hypotf`) and `CubeCLOps.sigmoid` (`div_rn(1.0, add(1.0, exp(neg(x))))`).
- **Implemented, unit-tested, but NOT hardware-qualified targets:**
  - **HIP (`cubecl-cpp`):** lowerings wired for all 6 new IR ops (`Exp2PreciseOp`, `Log2Op`, `Log10Op`, `ErfcOp`, `ErfinvOp`, `LgammaOp`); not hardware-tested here.
  - **Metal (`cubecl-cpp`):** `Log2Op`/`Log10Op` lowered; `Exp2PreciseOp`/`ErfcOp`/`ErfinvOp`/`LgammaOp` explicitly return `Err(CompilationError::Validation)`.
  - **LLVM (`cubecl-llvm`):** `Exp2PreciseOp`/`Log2Op`/`Log10Op` lower to `llvm.exp2`/`llvm.log2`/`llvm.log10`; `ErfcOp`/`ErfinvOp`/`LgammaOp` explicitly declined. Note that LLVM currently maps both approximate `Exp2Op` and `Exp2PreciseOp` to `llvm.exp2`, so the precise `exp2` accuracy contract is **not** hardware-qualified on LLVM backends.
  - **WGPU (`cubecl-wgpu`):** `Log2Op` lowered natively (note WGSL permits subnormal flush-to-zero, so subnormal preservation is not qualified on WGPU); the other 5 new IR ops eagerly return `Err(CompilationError::Validation)` during `WgslCompiler::compile_shader`.
  - **SPIR-V (`cubecl-spirv`):** `Log2Op` lowered to `gl::Log2Op`; the other 5 explicitly declined.

---

## 2. Numerical Qualification & Reference Limitations

**Important distinction — eager parity vs. absolute mathematical accuracy:**
1. **Bit-exact eager CUDA parity (69/69 cases):** Every one of the 23 operations across `float32`, `float16`, and `bfloat16` produced **0 bit differences** and **0 NaN classification mismatches** against PyTorch eager CUDA (with `native_launches() > 0` asserted on every case).
2. **Absolute accuracy vs. `float64` reference (known CUDA libm `float32` bounds):** Bit-exact parity with eager CUDA does *not* imply 0-ULP mathematical rounding everywhere. Known `float32` CUDA libm bounds recorded in `transcendental-numerical-summary.json` (all matched by eager CUDA and `<= Triton` max ULP):
   - `lgamma-float32`: max **41 ULP** near zeros/poles (CubeCL 41 vs. Triton 41, mean 0.5680 vs. 0.5680).
   - `sigmoid-float32`: max **2,097,151 ULP** on extreme negative tails (`x <= -88`, subnormal underflow boundary of `1 / (1 + exp(-x))`, identical to eager CUDA). On the sweep as a whole, CubeCL strictly beats pinned Triton `tl.sigmoid` (`ex2.approx.f32` + `div.full.f32`): **22 vs. 843** `>1 ULP` points and **0 vs. 920** diffs vs. eager CUDA.
   - `erfc-float32`: max **3 ULP** (identical to eager and Triton).
   - `exp2`, `tan`, `tanh`, `sinh`, `cosh`, `acosh`, `atanh`, `erfinv` (`float32`): max **2 ULP**. On `erfinv-float32`, CubeCL matches eager CUDA bit for bit (`0` diffs) with mean ULP `0.3404` vs. Triton's `0.3392` (7 vs. 6 `>1 ULP` points out of 1,804; 1-ULP CUDA libm vs. `libdevice` noise).
   - **Subnormal preservation vs. Triton FTZ:** Pinned Triton's `libdevice.10.bc` flushes subnormals to zero, producing large ULP errors on 13 `float32` ops (`exp2` 7.5M ULP, `expm1`/`log1p`/`tan`/`tanh`/`sinh`/`asin`/`asinh`/`atanh` 8.4M ULP, `erf` 9.5M ULP, `pow` 92M ULP, `atan2` 1.07B ULP, and `lgamma(±2^-149) -> +inf`). CubeCL preserves subnormals bit-for-bit with eager CUDA.
   - `float16` and `bfloat16`: max **0 ULP** vs. `float64` truth on nearly every op (max 1 ULP on `sinh-f16` and `erfc-f16`, matching Triton; max 24 ULP on `sigmoid-bf16` extreme negative tail, matching eager and Triton).
3. **Fused FP16/BF16 `sigmoid` precision:** Verified on `sigmoid(x) * y + z` and `F.silu(x)` for both `float16` and `bfloat16` that test inputs distinguish single- vs. double-rounding, `semantic.json` contains exactly **1** narrowing cast (feeding the final `store`), generated `kernel.cu` emits `__fdiv_rn(` and `exp(`, and outputs match single-rounded `float32`-intermediate reference bit for bit.
4. **Constant-folding vs. GPU runtime audit:** Verified 0 mismatches across signed zeros, subnormals, infinities, NaNs, domain boundaries, and finite sweeps (`<= 1 ULP` on irrational finite values between host glibc `const_eval!` and CUDA libm); verified `kernel.cu` folds all 18 `const_eval!` ops and leaves `erf`, `erfc`, `erfinv`, `lgamma` unfolded.
5. **Actual execution-path & CubeK bridge verification (`test_shared_replay_across_all_kernel_classes_and_activations`):**
   - Pointwise activations (`F.gelu` exact/tanh, `F.silu` bf16, `F.softplus`) and indirect gathers (`erf`, `lgamma`): all verified `native_launches() >= 1` and matching eager; RNG (`tanh(rand_like)`): verified `native_launches() >= 1` with finite `[0.0, 1.0]` outputs.
   - CubeK fused reductions (`fused_tanh_sum`, `fused_sigmoid_sum`, `fused_exp2_sum`): all verified `bridge.launch_count() == 1` and `AutotunedKernel.last == FusedCompiled` (0 legacy native fallback).
   - CubeK composed reductions (`composed_exp2_amax`, `composed_rms_gated`, `composed_ln_tanh`, `composed_tanh_ln` covering both Stage-0 prologue and post-reduction epilogue): all verified `bridge.launch_count() == 1` and `AutotunedKernel.last == ComposedCompiled` (0 legacy native fallback).

---

## 3. Dual-GPU Kernel Timing (4M `float32` elements, alternating rounds)

Primary measurements on non-display RTX 3080 (`transcendental-timing-3080.json`, 3 rounds), confirmation on display RTX 3090 (`transcendental-timing-3090.json`, 3 rounds), plus a quieter 5-round RTX 3090 repeat for the three cases affected by display compositor spikes (`transcendental-timing-3090-repeat.json`).

| Kernel | 3080 CubeCL (µs) | 3080 Triton (µs) | 3080 Ratio | 3090 CubeCL (µs) | 3090 Triton (µs) | 3090 Quiet 5-Round Repeat (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `exp2-large` | 50.51 | 50.38 | 1.003× | 47.46 (min 42.25) | 46.65 (min 42.06) | **42.27 vs 41.94** (`slower: False`) |
| `expm1-large` | 50.79 | 50.66 | 1.003× | 47.39 (min 42.36) | 42.08 | **42.33 vs 41.98** (`slower: False`) |
| `log2-large` | 50.80 | 51.37 | 0.989× | 42.54 | 42.23 | – |
| `log10-large` | 50.66 | 50.69 | 0.999× | 42.47 | 42.49 | – |
| `tanh-large` | 50.48 | 50.97 | 0.990× | 42.32 | 42.88 | – |
| `sigmoid-large` | 50.67 | 50.68 | 1.000× | 42.45 | 42.85 | – |
| `erf-large` | 50.63 | 51.34 | 0.986× | 42.43 | 42.08 | – |
| `erfc-large` | 50.88 | 51.31 | 0.992× | 42.55 | 42.39 | – |
| `erfinv-large` | 50.62 | 51.00 | 0.993× | 42.68 | 42.50 | – |
| `lgamma-large` | 53.34 | 53.67 | 0.994× | 44.93 | 43.53 | – |
| `pow-large` | 75.50 | 76.05 | 0.993× | 63.31 | 63.70 | – |
| `hypot-large` | 74.49 | 74.65 | 0.998× | 62.35 | 62.24 | – |
| `gelu-large` | 50.69 | 50.71 | 1.000× | 50.19 (min 42.60) | 42.37 | **42.38 vs 42.11** (`slower: False`) |
| `silu-large` | 50.51 | 50.59 | 0.998× | 42.35 | 42.76 | – |

- **RTX 3080:** 12/14 kernels are faster than Triton; `exp2-large` (`+0.13 µs` / `+0.26%`) and `expm1-large` (`+0.13 µs` / `+0.26%`) sit at the 32 MB memory-bandwidth floor (`exp2-large` trips the strict `"slower"` check only because both backends had ~0.16% run-to-run spread).
- **RTX 3090:** The 5-round repeat confirms `exp2-large`, `expm1-large`, and `gelu-large` all sit at the ~42.3 µs bandwidth floor with `slower: False`, confirming the earlier 50.19 µs `gelu-large` median was display-compositor interference.

---

## 4. Strict MOSS Image Qualification & Exposed Runtime Blocker (`g8b`)

Command: `stage0/.venv/bin/python scoreboard/run_all.py --workloads moss_image --paths eager,triton,cubecl` (strict mode, no `--on-reject record`, RTX 3090).

| Path | Status | GIL at end | Dynamo regions | Graph breaks | CubeCL regions | Step GPU ms (med) | Kernel sum ms | Generated ms (calls) | Vendor ms (calls) | Attention ms (calls) | ATen/other ms (calls) | Peak GiB | Output rel err | Grad-norm rel err (max) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eager` | ok | off | 0 | 0 | – | 194.5 | 232.0 | 0.0 (0) | 142.5 (73) | 43.2 (16) | 46.3 (509) | 4.1 | – | – |
| `triton` | ok | on | 1 | 0 | – | 162.8 | 147.5 | 6.8 (58) | 111.8 (73) | 25.3 (16) | 3.6 (285) | 4.1 | 0.00567 | 0.00107 |
| `cubecl` | **failed (bwd runtime)** | **off** | **1** | **0** | **`cubecl 1` (0 rejected)** | – | – | – | – | – | – | – | – | – |

### Exact cause of the exposed MOSS Image backward blocker (tracked on P1 bead `g8b`)
- **Compilation & forward pass:** With `tanh` and `sigmoid` admitted, MOSS Image compiled **100% of its Dynamo regions (`cubecl: 1`, 0 rejections, 0 graph breaks, GIL off throughout)** and completed the forward pass cleanly.
- **Backward runtime failure:** In backward, `cubecl_kernel_3((), buf4, mm_2, buf5, buf6)` raised:
  ```text
  cubecl_torch.runtime.launch.LaunchContractError: output must be disjoint [alias mismatch]
  ```
- **Root cause (`validation.check_output_aliasing` 1D bounding-box limitation):**
  - Inductor lowers SwiGLU/gated-MLP backward `cat([d_gate, d_up], dim=-1)` by allocating one parent buffer `buf7` (`shape=(1, 4296, 16384)`, `stride=(70385664, 16384, 1)`, `bfloat16`, `140,771,328` bytes) and passing two strided half-row views as outputs to a single multi-output kernel:
    - `buf5` (`t[2]`): `shape=(1, 4296, 8192)`, `stride=(70385664, 16384, 1)`, `storage_offset=8192` (`ptr = storage + 16384`, `span_bytes = 140,754,944`)
    - `buf6` (`t[3]`): `shape=(1, 4296, 8192)`, `stride=(70385664, 16384, 1)`, `storage_offset=0` (`ptr = storage + 0`, `span_bytes = 140,754,944`)
  - Element-wise, `buf6` writes `[r*16384 .. r*16384 + 8191]` and `buf5` writes `[r*16384 + 8192 .. r*16384 + 16383]` for each row `r in [0, 4296)`: **0 overlapping elements or bytes**.
  - However, `cubecl_torch/runtime/validation.py:check_output_aliasing` only tests 1D flat bounding boxes `[ptr, ptr + span_bytes)`, which overlap across rows (`('output_overlap', 2, 3)`).
- **Scope boundary:** Inspection of the full 22-kernel generated backward wrapper (`cubecl_kernel_0..21`) confirms `cubecl_kernel_3` is the **only** kernel with shared-storage strided outputs. Per Group 4 review guidance (*"If MOSS exposes additional blockers, document their exact causes before expanding scope"*), modifying the `kernel-runtime` aliasing contract is filed separately as P1 bead **`pytortch-backend-experiments-g8b`** rather than folded into `transcendental-float-math`.

---

## 5. Fresh 10-Workload Coverage Inventory (Before vs. After `4x9.3`)

Command: `stage0/.venv/bin/python scoreboard/run_all.py --workloads anima,cosyvoice3,kohaku_moss_ops,krea2,minimax_h3,moss_image,optimizer,qwen_image21,sdxl,wan22 --paths cubecl --on-reject record` (RTX 3090).

### Highlight delta vs. `post-warm-dispatch-inventory`
- **`transcendental` (`4x9.3`) rejections:** **9/10 workloads (27 rejected regions) -> 0/10 workloads (0 rejected regions)** — completely eliminated from "Families needed".
- **Accepted CubeCL regions:** **14 -> 19** across the 10 workloads (`cosyvoice3` `0->1`, `krea2` `3->5`, `moss_image` `0->1`, `wan22` `4->5`).

| Workload | Status | GIL | Dynamo regions | CubeCL regions (before -> after) | CubeCL calls (before -> after) | Output rel err | Grad-norm rel err (max) | Top remaining blocker |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `anima` | ok | off | 1 | `0 -> 0` (restarted 1, rejected 1) | `0 -> 0` | 0 | 0.00147 | `index`: `Max(1, ...)` (`4z8.18`), `ModularIndexing` (`4z8.22`) |
| `cosyvoice3` | ok | off | 11 | **`0 -> 1`** (rejected 10, cubecl 1) | **`0 -> 148`** (`1.3 ms`) | 0.000492 | 0.173 (median 0.00535, 0 nonfinite) | `index`: multi-dim reductions (`4z8.7`), `Abs` (`4z8.26`); `dtypes`/`effects`/`runtime`/`reduce` |
| `kohaku_moss_ops` | ok | off | 11 | `2 -> 2` (rejected 9, restarted 1) | `5 -> 5` (`0.7 ms`) | 1.39e-05 | – | `dtypes`: `int32` (`4x9.11`); `index` (`4z8.18`/`4z8.22`); `core` (`4z8.25`) |
| `krea2` | ok | off | 7 | **`3 -> 5`** (rejected 2, cubecl 5) | **`56 -> 74`** (`59.1 ms`) | 0.00365 | 0.00141 (0 nonfinite) | `dtypes`: `int32` (`4x9.11`) |
| `minimax_h3` | ok | off | 4 | `2 -> 2` (rejected 2, cubecl 2) | `40 -> 40` (`5.8 ms`) | 0.000735 | 0.00131 (0 nonfinite) | `effects`: mutation/alias (`4z8.9`) |
| `moss_image` | failed | off | 1 | **`0 -> 1`** (0 rejected) | `0 -> 0` (bwd runtime fail) | – | – | Runtime alias check on disjoint strided `cat(..., dim=-1)` outputs (`g8b`) |
| `optimizer` | ok | off | 5 | `3 -> 3` (rejected 2, cubecl 3) | `107 -> 107` (`4.5 ms`) | 3.1e-06 | – | `effects`: mutation/alias (`4z8.9`) |
| `qwen_image21` | ok | off | 1 | `0 -> 0` (rejected 1) | `0 -> 0` | 0 | 0.000149 | `core`: `complex64` (`4z8.24`) |
| `sdxl` | ok | off | 18 | `0 -> 0` (restarted 3, rejected 18) | `0 -> 0` | 0 | 0.00112 | `dtypes`: `float64` (`4x9.11`); `index`: multi-dim reductions (`4z8.7`), `Max`/`ModularIndexing` (`4z8.18`/`4z8.22`) |
| `wan22` | failed | off | 8 | **`4 -> 5`** (rejected 3, cubecl 5) | `0 -> 0` (first-step OOM) | – | – | `runtime`/`core`/`dtypes` + first-use `tuning.py:345` OOM (`zf1`) |

### Remaining families needed across all 10 workloads
| Family | Beads | Workloads (rejected regions) |
| --- | --- | --- |
| `dtypes` | `4x9.11` | `cosyvoice3` 1, `kohaku_moss_ops` 5, `krea2` 2, `sdxl` 16, `wan22` 1 |
| `core` | `4z8.24`, `4z8.25` | `cosyvoice3` 2, `kohaku_moss_ops` 3, `qwen_image21` 1, `wan22` 1 |
| `index` | `4z8.18`, `4z8.22`, `4z8.26`, `4z8.7` | `anima` 1, `cosyvoice3` 4, `kohaku_moss_ops` 4, `sdxl` 17 |
| `effects` | `4x9.12`, `4z8.9`, `fm5` | `cosyvoice3` 3, `minimax_h3` 2, `optimizer` 2 |
| `runtime` | `4z8.3` | `cosyvoice3` 3, `wan22` 2 |
| `reduce` | `4x9.18` | `cosyvoice3` 2 |

### Wan 2.2 (`zf1`) root cause confirmed
Reproduced in the fresh inventory (with Wan 2.2 now accepting 5/8 regions): `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 7.14 GiB` (`2.38 GiB` free, `18.79 GiB` allocated by PyTorch) at `cubecl_torch/inductor/tuning.py:345` inside `compare()` (`torch.signbit(actual[finite_zero]), torch.signbit(expected[finite_zero])`) during first-use tuning verification of backward `cubecl_kernel_1`. Recorded on bead `pytortch-backend-experiments-zf1`.

---

## 6. Final Regression Gates

- **336-case structural manifest (`manifest_check check --jobs 6`):** `PASS` (0 diffs).
- **Full Python test suite (`pytest -q -n 4 cubecl_torch/testing`):** **735 passed, 7 skipped, 0 failed** (including 73/73 in `test_float_transcendental.py` with `FusedCompiled`/`ComposedCompiled` CubeK bridge verification).
- **Rust unit tests (verified across Groups 1–3, unchanged since `ea23f757e`):**
  - `cubecl-ir`: 51 passed
  - `cubecl-cpp`: 42 passed
  - `cubecl-wgpu` (`compiler::wgsl`): 8 passed
  - `cubecl-llvm`, `cubecl-spirv`: passed
  - `cubecl-stage0` (`cubecl_torch/native`): 18 + 13 passed
  - `cubecl-torch-bridge` (`cubecl_torch/native/bridge`): 17 passed, 0 failed
- **Formatting & linting:**
  - `ruff format --check cubecl_torch/`: clean (163 files)
  - `ruff check cubecl_torch/`: clean
  - `cargo fmt --check` (`native`, `native/bridge`): clean
  - `cargo clippy --all-targets -- -D warnings` (`native`, `native/bridge`): clean
- **Temporary caches:** cleaned `/tmp/pytest-of-$USER`, `/tmp/torchinductor_$USER`, `/tmp/scoreboard-cubecl*`, `/tmp/transcendental-{moss-qual,inventory}`.
- **Hydrogen full-diff code review (`09bf8792`):** **PASS — 0 blocking findings** across `git diff 9a7f988a1~1` + working tree.
