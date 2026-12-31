# Empirical Probe: Upstream CubeK Matmul & Convolution on `cubek-compose` (`4x9.14` Pre-Design Research)

Pre-design empirical investigation for `pytortch-backend-experiments-4x9.14` (matmul and convolution templates with fused epilogues), executed against the upgraded matched upstream stack (`sources/cubecl` @ `56c1012c` / fork `a4096068`, `sources/cubek` @ `89e86be8` / fork `7f429a4a`) without modifying any ecosystem or production `cubecl_torch` APIs.

## Environment & Provenance

- **Primary GPU (timed):** NVIDIA GeForce RTX 3080 (`cuda:1`, headless, `sm_86`, 68 SMs, 20 GiB)
- **Secondary GPU (confirmation):** NVIDIA GeForce RTX 3090 (`cuda:0`, display, `sm_86`, 82 SMs, 24 GiB)
- **Host / Driver / Toolkit:** Linux (WSL2), NVIDIA driver `621.14`, CUDA `13.0` NVRTC (`libnvrtc.so.13`), cuDNN bundled with PyTorch `2.14.1+cu130`
- **Python Environments:**
  - `.venv/bin/python`: Python 3.14t (free-threaded, GIL disabled, no Triton), PyTorch `2.14.1+cu130` — cuBLAS, cuDNN, and FP64 references
  - `/home/imi/Projects/sd-scripts/.venv-wsl/bin/python`: Python 3.14t (GIL enabled for Triton), PyTorch `2.14.1+cu130`, Triton `3.8.0` — Inductor+Triton template references
- **Rust Probe:** `probe-rs/` compiled in `--release` linking local `sources/cubecl` (`features = ["cuda", "cuda-cpp", "tile"]`, matching production CUDA 13.0 NVRTC) and `sources/cubek` (`cubek-compose`, `cubek-matmul`, `cubek-convolution`, `cubek-std`, `cubek-microkernel`)
- **Methodology:**
  - Strictly one GPU job at a time.
  - Pre-allocated 2048×2048 BF16 boost-clock pulse immediately before every timed window to prevent P8 idle-clock drops (210 MHz) after CPU-bound NVRTC/Triton compilations.
  - Adaptive `inner_reps` targeting ≥ 4 ms of continuous GPU execution per timed round (7 rounds per measurement, raw rounds preserved).
  - Exact FP64 references checked for every matmul, fused epilogue, and forward convolution case (plus zero NaN/Inf scan across entire output buffers).
  - 4 Triton matmul cases on RTX 3080 that coincided with brief external inference interference (00:47–00:49) were cleanly re-measured on an idle GPU and patched into `rtx3080-triton.json`.

## Preserved Artifacts

| File | Contents |
| --- | --- |
| `probe-rs/` | Standalone Rust empirical probe crate (zero edits to `sources/` or `cubecl_torch/native/`) |
| `probe_pytorch.py` | Matching PyTorch cuBLAS/cuDNN/FP64 & Inductor+Triton template reference script |
| `rtx3080-cubek-matmul.json` | 28 scoreboard matmul geometries (heuristic, candidate sweep, workspace bytes, cold compile, FP64 errors) |
| `rtx3080-cubek-deep.json` | Exhaustive all-59-candidate sweep on 4 key BF16 shapes (`registers`, `spills`, `smem`, `cubes`, `predicted_ns`) |
| `rtx3080-cubek-epilogue.json` | 14 fused `MatmulSink` epilogue workloads (incl. semantic BF16 boundary vs unrounded FP32 accumulator) |
| `rtx3080-cubek-conv.json` | 15 scoreboard Conv2d geometries (NHWC base/best, NCHW zero-copy strided, NCHW explicit-transpose E2E, fwd/dX/dW) |
| `rtx3080-cubek-compiled.json` | Warm dispatch benchmark: `Matmul::execute` vs `PreparedLaunch` vs compiled `PreparedKernel` (`Cube`, `Plane`, `Hypercube`) |
| `rtx3080-cubek-edges.json` | Zero-sized dims, prime/misaligned offsets, stride-0 aliasing copies, 7 CUDA graph capture + 5× replay verifications |
| `rtx3080-cublas-cudnn.json` | cuBLAS, cuBLAS+eager epilogues, cuDNN NHWC/NCHW (`benchmark=False/True`), CUPTI census, FP64 errors |
| `rtx3080-triton.json` | Inductor+Triton (`TRITON` & `ATEN,TRITON`) matmuls, fused epilogues (`emulate_precision_casts=False/True`), conv2d, CUPTI census |
| `rtx3090-cubek-{compiled,deep,epilogue}.json`, `rtx3090-cublas-cudnn.json` | RTX 3090 confirmation captures |

## Headline Empirical Findings (RTX 3080 P0 Boost, Confirmed on RTX 3090)

### 1. Standalone Matmul (28 Scoreboard Geometries)

- **Geomean vs Inductor+Triton (`TRITON`-only, n=25):** **0.83×** (CubeK is **1.20× faster overall**; **1.15×** on BF16, **0.22×–0.47×** = **2.1×–4.5× faster** on FP32 IEEE & TF32).
- **Geomean vs cuBLAS (n=28):** **1.91×** overall (**1.77×** on BF16).
- **Standout CubeK wins:**
  - **Tiny-M / GEMV modulation (`FewRows`):** CubeK `PlaneShuffle` **beats cuBLAS by 1.6×–1.9×** (`krea2_tproj_m1_bf16`: CubeK `686.6 µs` vs Triton `659.8 µs` vs cuBLAS `1301.8 µs` = **0.53× cuBLAS**; `minimax_adaln_m2_bf16`: `217.3 µs` vs Triton `201.9 µs` vs cuBLAS `354.9 µs` = **0.61× cuBLAS**).
  - **FP32 IEEE & TF32:** CubeK `UnitRegisters` / `CubeStaged(RoundedTf32)` beats Triton by **2×–7.6×** across SDXL and `newton_schulz_6` shapes (`ns6_square_nn_f32_ieee`: `479 µs` vs Triton `2141 µs`; `ns6_square_nn_f32_tf32`: `208 µs` vs Triton `784 µs`).
  - **Skinny-M high-K `dW` (`qwen_patch_dw_skinny_tn_bf16`, `[64,4096,4096]`):** exhaustive sweep finds `units=2x4x1 planes=1x1 planes_along_k=4 stages_in_flight=2` at **`104.6 µs`** on 3080 (`108.9 µs` on 3090), beating Triton (`164.2 µs`) by **1.57×** (1.88× cuBLAS `55.7 µs`).
  - **Large BF16/FP16 forward (`moss_qkv_fwd_bf16` `[4352,9216,3072]`):** exhaustive sweep finds `units=4x4x2 planes=4x2 stages_in_flight=2` at **`4394.0 µs`** (1.03× Triton `4247.6 µs`, 1.62× cuBLAS `2708.0 µs`).
- **Remaining performance gap vs cuBLAS (~1.6–2.1× on large compute-bound BF16/FP16 GEMMs, ~3.1× on `sdxl_l1_dw_splitk_tn_bf16`):**
  - CubeCL's `cuda-cpp` + CubeK `size_rank` prefers `nvcuda::wmma` (16×16×16, draining through shared memory) over manual `mma.sync` + `ldmatrix` (16×8×16).
  - `Matmul::workspace_bytes_for_problem` requests **68 MiB (`69,632 KiB`)** even for 640×640 shapes because `HypercubeLastArrival` sizes worst-case partials across all SMs; workspace must only be allocated when a split-K candidate is actually selected.
- **Accuracy:** Zero NaN/Inf across all 28 cases; `max_abs_err` vs FP64 matches cuBLAS/Triton (`0.0000` FP32 IEEE, `0.0004–0.0010` TF32, `0.0002–0.0008` FP16, `0.0017–0.0152` BF16).

### 2. Candidate Selection & Analytical Cost Model Pathology

- **`MatmulStrategy::Heuristic` is insufficient:** 1.4×–4× slower than best candidate on many real shapes (`sdxl_l2_geglu_fwd_bf16` 2058 vs 578 µs; `moss_dx_nn_bf16` 17644 vs 5028 µs).
- **Pure CPU preparation + estimation is cheap:** ~4–5 ms total across all 59 deduplicated candidates (zero GPU allocations).
- **Two root causes broke upstream `TimePredictor` top-1 ranking (causing 12×–30× regressions when used raw):**
  1. **Per-block SM register file exhaustion (`planes=4x4`):** `units=4x4x1 planes=4x4` uses 512 threads × 160 regs/thread = **81,920 registers/block > 65,536 SM limit**. `UnitWork::spills()` only checks `registers > 256` (per-thread), so it reported `spills=False` while NVRTC/ptxas spilled catastrophically (`63.7 ms` vs `4.39 ms` on `moss_qkv_fwd_bf16` — **14.5× slower**!).
  2. **Missing SM wave-quantization modeling:** On `qwen_patch_dw_skinny_tn_bf16`, `TimePredictor` ranked `planes=2x4` #1 (`3094.5 µs`) over `planes=1x1 planes_along_k=4` (`104.6 µs` — **29.6× faster**) because it does not model `ceil(cubes / sm_count)` under-occupancy.
- **Cold NVRTC compile latency:** ~1.5–1.7 s per `CubeStaged` candidate (dominated by CCCL `<cuda/barrier>` + `<cooperative_groups>` header parsing) vs 35–67 ms for `PlaneShuffle` / `UnitRegisters`. Exhaustive runtime autotuning of 59 candidates at compile time is prohibitive (~90s/shape); **filtering `regs * units_per_cube <= 65536` + SM wave occupancy heuristic narrows to a top-4..6 shortlist** (~6–9 s cold, cached per `MatmulKey`).

### 3. Fused Matmul Epilogues & `RecordedWriteDestination` Rounding Contract

- **Semantic rounding empirically verified on `(a @ b).to(fp32) + res_fp32` (`sink_written_in(F32)`):**
  - Unrounded FP32 accumulator delivery: `max_abs_err = 9.5e-7` vs unrounded FP64, **diverging by `0.00239` (SDXL) / `0.01115` (Anima) from eager & Triton `store_output`**!
  - Explicit `bf16` round inside destination before FP32 residual: `max_abs_err = 5.96e-8` (1 FP32 ULP) vs eager & Triton `store_output` (exact match).
  - Triton (`select_algorithm.py:1683`) ALWAYS enforces `acc -> output_dtype -> acc` after `addmm` bias and before fused epilogues even with `emulate_precision_casts=False`.
- **Fused performance:**
  - On `sdxl_l1_attn_fwd_cast_f32_residual_rounded_bf16`: CubeK fused **`162.6 µs`** beats Triton (`165.2 µs`) on RTX 3080 and beats cuBLAS+eager (`113.4 µs` vs `116.7 µs`, **0.97×**) on RTX 3090!
  - On `anima_mlp_fwd`: CubeK fused (`1664–1747 µs`) beats Triton fused (`1940–2170 µs`) by **1.1×–1.3×**.
  - On `bias_silu` / `bias_gelu_tanh`, our prototype's per-lane `% cols` modulo + scalar tensor writes inside `store_fused_epilogue` added 4–15% overhead vs unfused (vectorized loads/stores in `RecordedWriteDestination` are required).

### 4. Convolution (15 Scoreboard Geometries)

- **NHWC vs cuDNN & Triton:** CubeK tiled conv matches/beats cuDNN on tiny-C stem (`sdxl_stem_c4_bf16`: `100.0 µs` vs cuDNN NHWC `195.4 µs`, Triton `128.3 µs`), and runs **1.2×–3.8× slower than cuDNN NHWC** (`1.5×–3.0×` vs Triton NHWC) across ResNet/Downsample/Upsample/CosyVoice shapes (`sdxl_l2_res_dx_bf16`: `588 vs 330 µs` = 1.78×; `sdxl_l0_res_nobias_bf16`: `790 vs 384 µs` = 2.06×).
- **Full NCHW execution:** Zero-copy NCHW strided-view (`CK-Str`) is **2×–11× slower** than NHWC (forced scalar I/O). Explicit NCHW→NHWC + conv + NHWC→NCHW (`CK-E2E`, ~105–215 µs transpose overhead) beats strided-view on every shape, but remains **2.2×–4× slower than cuDNN NCHW** (which also beats Triton NCHW by 1.5×–2.5× across SDXL).
- **Three concrete upstream `cubek-convolution` gaps found:**
  1. **Zero FP32 IEEE coverage** on Ampere (`sdxl_l0_res_f32_ieee`: 0 admitted `CubeStagedConvCandidate`s; only TF32 is admitted).
  2. **Per-channel `bias` forces `out_width = 1`** (`windowed.rs:485`), causing a **1.8×–4× slowdown** (`sdxl_l0_res` nobias `790 µs` vs bias `1429–3649 µs`).
  3. **No `Destination` / `PreparedSink` epilogue support** (`windowed.rs` hardcodes `MatmulDestination::Buffer` and `supports_sink: false`) and `CubeStagedConvPrepared` does not expose `PreparedLaunch`.

### 5. Generalizing Compiled `PreparedKernel` Across `cubek-compose`

Confirmed directly across `Cube`, `Plane`, and `Hypercube` scope kernels on both GPUs:

| Scope / Path | RTX 3080 host med (min) | RTX 3090 host med (min) | GPU / launch (3080 / 3090) |
| --- | --- | --- | --- |
| `CubeStaged` `MatmulPrepared::launch` (structural) | 22.48 µs (13.71 µs) | 19.25 µs (13.79 µs) | 40.52 / 40.52 µs |
| `CubeStaged` compiled `PreparedKernel` (`cube_composition_kernel`) | **16.90 µs (7.89 µs)** | (min **9.21 µs**) | **37.09** µs |
| `PlaneShuffle` `MatmulPrepared::launch` | 18.85 µs (13.41 µs) | 16.80 µs (12.09 µs) | 35.00 / 35.99 µs |
| `PlaneShuffle` compiled `PreparedKernel` (`plane_composition_kernel`) | **11.35 µs (9.29 µs)** | **10.63 µs (8.17 µs)** | **30.10 / 29.67 µs** |
| `HypercubeLastArrival` `MatmulPrepared::launch` (`into_zeroed_arg`) | 34.94 µs (25.24 µs) | 30.27 µs (23.61 µs) | 257.13 / 288.41 µs |
| `HypercubeLastArrival` compiled `PreparedKernel` + `ArrivalCounters::into_arg()` | **14.98 µs (11.75 µs)** | **13.68 µs (11.35 µs)** | **252.25 / 266.65 µs** |

- All 4 canonical scope kernels (`{unit,plane,cube,hypercube}_composition_kernel`) share the exact same `<EA, EL, ER, E, VO, O: Destination, I: TileOperand>` macro-generated `prepare_unchecked` / `launch_prepared_unchecked` ABI.
- Generalizing a single `CompiledComposeLaunch<O, I>` in `cubek-compose` (plus a `TileTensorTemplate::rebind_handle` helper in `cubecl-tile` and pre-zeroed `ArrivalCounters::into_arg()` on hypercube) cuts warm host dispatch **2×–2.3×** across reduce, matmul, conv, and fused sinks AND eliminates upstream's redundant per-launch `zero_counters` GPU kernel (-5 to -22 µs GPU time).

### 6. Packaging, Edge Cases & CUDA Graph Compatibility

- **Critical CUDA 13.0 packaging blocker (`cuda-cpp` / NVRTC):** PyTorch's bundled `.venv/python-deps/nvidia/cu13/include` ships `<cooperative_groups.h>` and `<mma.h>` **without** `include/cccl` (`<nv/target>`, `<cuda/barrier>`) or `include/crt/mma.h`. `CubeStaged` matmul/conv kernels fail NVRTC compilation unless full CCCL + `crt/mma.h` headers are available (or `cubecl-cpp` emits inline PTX for `cp.async`/`mbarrier`/WMMA, or `cubecl-llvm` is used).
- **Zero-sized dimensions:**
  - `client.create_from_slice(&[])` (called by `PlainTensor::zeros` on 0-element tensors) **hangs indefinitely** in CubeCL.
  - `Matmul::execute` is inconsistent across zero dims (`mm_m0`/`mm_k0`/`mm_b0` return `Ok(())` while `mm_n0` declines, AND one zero-dim case triggers an async compiler-thread panic `DimensionMap::get: the map should hold the dimension`). `ConvTensors` declines `C_in=0` and `CubeStagedConvCandidate::launch` returns `Err(NoCubes)` on `N=0`/`C_out=0`.
  - **Contract:** `cubecl_torch` MUST short-circuit `M*N*B == 0` (no-op) and `K == 0` (zero-fill + epilogue) BEFORE reaching CubeK.
- **Aliasing & alignment:** Prime `(13,19,37)` and `+2B` BF16 offset succeed (`Ok`). Non-overlapping strided views are 0-copy; stride-0 broadcast along M allocates a contiguous copy (~32 KiB) via `make_addressable` (must be surfaced or refused inside CUDA graph capture).
- **CUDA Graph capture & replay:** **7/7 PASSED bit-for-bit across 5 replays with 0 B memory delta** (`CubeStaged`, `PlaneShuffle`, `UnitRegisters`, `HypercubeLastArrival` default AND compiled self-resetting `ArrivalCounters::into_arg()`, `MatmulSink` fused `bias_silu`, and `CubeStagedConvCandidate` with bias).
