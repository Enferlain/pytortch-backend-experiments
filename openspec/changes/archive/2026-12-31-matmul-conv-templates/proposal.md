# Proposal: Matmul and Convolution Templates with Fused Epilogues

## Why

`cubecl_torch` currently delegates every matmul and convolution to unfused `ExternKernelOut` vendor calls (cuBLAS/cuDNN), preventing Inductor from fusing bias, activations, residuals, or precision casts into contractions and blocking `max_autotune` / `max_autotune_gemm` modes. Our pre-design empirical probe on the upgraded CubeCL `56c1012c` / CubeK `89e86be8` (`cubek-compose`) stack ([README.md](file:///home/imi/Projects/pytortch-backend-experiments/cubecl_torch/testing/results/research/matmul-conv-probe/README.md)) proved that CubeK already beats Inductor+Triton overall on standalone matmuls (`0.83×` geomean across 25 matched scoreboard shapes), beats cuBLAS by `1.6×–1.9×` on tiny-M modulation GEMVs, beats cuBLAS+eager on fused cast+residual workloads, captures cleanly into CUDA graphs, and supports a uniform compiled `PreparedKernel` fast path across all four `cubek-compose` scope kernels (`2.2×–2.3×` faster warm host dispatch). Closing `pytortch-backend-experiments-4x9.14` completes the final P2 Inductor backend contract family (`templates`).

## What Changes

- **Reproducible CUDA 13.0 header toolchain:** Add version-compatible CUDA 13.0 CCCL (`include/cccl`) and CRT (`include/crt/mma.h`) header discovery and environment setup so `cubecl-cpp` / NVRTC compiles `CubeStaged` matmul and convolution kernels cleanly inside `.venv` without relying on mismatched host toolkits.
- **General resource-aware occupancy and ranking model (`sources/cubecl`, `sources/cubek`):** Extend `HardwareProperties` with architecture-neutral SM resource limits (registers per SM/block, register allocation granularity, SM shared memory, max resident blocks/warps per SM) and upgrade `cubek-compose`'s `TimePredictor` to separate physical legality from estimated spilling and wave-aware occupancy. Qualify ranking accuracy (top-1 regret, top-K recall, shortlist regret, selection overhead, held-out generalization) against the 59-candidate exhaustive dataset.
- **Shared compiled `PreparedKernel` path across `cubek-compose` (`sources/cubecl`, `sources/cubek`):** Introduce `TileTensorTemplate` handle rebinding in `cubecl-tile` and a shared `CompiledComposeLaunch<O, I>` across all four canonical scope kernels (`unit`, `plane`, `cube`, `hypercube`), using pre-zeroed self-resetting `ArrivalCounters::into_arg()` for split-K and migrating `cubek-reduce`'s prepared path onto the shared mechanism.
- **Matmul templates with fused epilogues (`cubecl_torch` + `native/bridge`):** Wire `CubeCLTemplateBuffer`, `CubeCLTemplateCaller`, and `CubeCLScheduling.{can_fuse_vertical, codegen_template}` for `mm`, `addmm`, `bmm`, and `baddbmm` onto `cubek-matmul` and `RecordedWriteDestination` (receiving `acc_dtype` with explicit `acc -> output_dtype -> acc` boundary preserving Inductor's `store_output` contract and `emulate_precision_casts`), with matched IEEE/TF32/FP16/BF16 policies, operation-specific zero-extent handling (including `addmm`/`baddbmm` `alpha`/`beta` and `bias`), lazy split-K workspace allocation, and CUDA graph safety.
- **Deferred downstream-fusion-aware selection & `max_autotune` support (`cubecl_torch`):** Enable deferred realization selection so default mode (`max_autotune=False`) sees actual downstream fusion partners before choosing between ordinary vendor-library execution (`ExternKernelOut`, distinct from unsupported-capability fallback) and a fused CubeK template, and enable competitive `max_autotune` / `max_autotune_gemm` selection (comparing fused CubeK templates against both vendor GEMM + compiled CubeCL epilogue and Inductor+Triton).
- **Native NHWC Conv2d templates with generic destinations (`sources/cubek`, `cubecl_torch`):** Expose `PreparedLaunch` and generic `Destination` / `PreparedSink` epilogues on `cubek-convolution` (`WindowedContractPreparer`), remove the `bias` `out_width = 1` scalar-store penalty, and wire native NHWC Conv2d templates (forward, `dX`, `dW`) plus cost-gated layout conversions (retaining cuDNN as the valid vendor realization for general NCHW and FP32 IEEE conv).

### Non-Goals

- Native `ops.dot` (`reduction("dot")`, `config.triton.native_matmul`) — deferred.
- Quantized and block-scaled matmul formats (FP8, NVFP4, INT8) — deferred.
- Prologue fusion into matmul/convolution templates — deferred.
- `mm_plus_mm` dual-contraction template fusion (separate dual-contraction contract; ordinary `add(mm, mm)` remains supported and eligible for residual epilogue fusion on the second `mm`) — deferred.
- Manual Ampere `mma.sync` + `ldmatrix` microkernel tuning to close the remaining ~1.7× gap vs cuBLAS on large standalone BF16 GEMMs — deferred.
- General NCHW convolution performance parity against cuDNN — explicitly out of scope; initial conv scope is native NHWC plus cost-gated conversions.

## Capabilities

### New Capabilities

- `matmul-conv-templates`: Matmul (`mm`, `addmm`, `bmm`, `baddbmm`) and native NHWC Conv2d (forward, `dX`, `dW`) Inductor template lowering, fused epilogue codegen via `RecordedWriteDestination`, resource-aware CubeK candidate selection, deferred downstream-fusion-aware realization selection, and CUDA 13.0 header toolchain contract.

### Modified Capabilities

- `inductor-backend`: Enable `mode="max-autotune"` / `"max-autotune-no-cudagraphs"` and `options` (`max_autotune`, `max_autotune_gemm`, `max_autotune_conv_backends`, `max_autotune_gemm_backends`, `benchmark_epilogue_fusion`), and codify ordinary vendor-library execution (`inductor_extern`) as a valid realization distinct from unsupported-capability fallback.
- `runtime-bridge`: Extend the native runtime bridge with shared `CompiledComposeLaunch`-backed prepared matmul, fused-epilogue sink, and NHWC convolution launches, self-resetting arrival-counter concurrency/graph contracts, lazy split-K workspace allocation, and capture-safe `make_addressable` / zero-extent guarantees.

## Impact

- **Ecosystem forks (`sources/cubecl`, `sources/cubek`):** `cubecl-ir` (`HardwareProperties`), `cubecl-cuda` (SM occupancy queries & zero-byte slice safety), `cubecl-tile` (`TileTensorTemplate` handle rebinding), `cubek-compose` (`CompiledComposeLaunch`, resource-aware `TimePredictor`, `WindowedContractPreparer` generic sink & vectorized bias), `cubek-reduce` (migrate prepared launch onto shared `CompiledComposeLaunch`), `cubek-matmul`, `cubek-convolution`.
- **Native bridge (`cubecl_torch/native/bridge/`):** Add `matmul` and `conv` bridge modules, extend `RecordedWriteDestination` for vectorized matmul/conv epilogue replay, and link `cubek-matmul` + `cubek-convolution` + `cubek-compose`.
- **Inductor frontend (`cubecl_torch/inductor/`):** Add `templates.py` (`CubeCLTemplateBuffer`, `CubeCLTemplateCaller`, deferred realization), update `backend.py`, `choices.py`, `admission.py`, `codegen.py`, `overlay.py`, `runtime/toolkit.py`, and `scripts/isolate_python.py`.
- **Qualification & docs:** New unit, numerical, concurrency, CUDA graph, analytical-ranking, and dual-GPU (RTX 3080 & RTX 3090) qualification tests comparing against **vendor GEMM/conv + compiled CubeCL epilogue** and Inductor+Triton; live doc and coverage inventory updates.
